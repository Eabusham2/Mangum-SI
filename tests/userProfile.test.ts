import { mkdir, mkdtemp, readFile, readdir, rm, stat, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { UserProfileService } from "../src/main/userProfileService";
import { normalizeUserProfile, USER_PROFILE_TEXT_LIMIT } from "../src/shared/userProfile";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-user-profile-")); roots.push(root);
  const directory = join(root, "installation-profile");
  return { root, directory, service: new UserProfileService(directory, () => new Date("2026-10-25T12:00:00.000Z")) };
}
describe("optional explicitly entered installation profile", () => {
  it("returns no inferred fields and makes no directory or file when skipped", async () => {
    const f = await fixture();
    await expect(f.service.get()).resolves.toEqual({ revision: 0, fields: {} });
    await expect(f.service.getUserInfo()).resolves.toEqual({ revision: 0, fields: {}, source: "explicit-user-profile", scope: "this-installation" });
    expect(await readdir(f.root)).toEqual([]);
  });
  it("persists only explicit trimmed fields, reloads them, replaces empty values and clears by revision", async () => {
    const f = await fixture();
    const first = await f.service.save({ expectedRevision: 0, fields: { fullName: " Example Person ", preferredHandle: "  example ",
      preferredName: " Friend ", birthday: "2000-02-29", gender: " User's own wording " } });
    expect(first).toMatchObject({ revision: 1, fields: { fullName: "Example Person", preferredHandle: "example", preferredName: "Friend", birthday: "2000-02-29", gender: "User's own wording" } });
    await expect(new UserProfileService(f.directory).get()).resolves.toEqual(first);
    first.fields.fullName = "caller mutation";
    expect((await f.service.get()).fields.fullName).toBe("Example Person");
    const second = await f.service.save({ expectedRevision: 1, fields: { fullName: "", preferredName: "Friend", gender: "   " } });
    expect(second).toMatchObject({ revision: 2, fields: { preferredName: "Friend" } });
    await expect(f.service.clear({ expectedRevision: 2 })).resolves.toMatchObject({ revision: 3, fields: {} });
    const saved = await readFile(join(f.directory, "profile.json"), "utf8");
    expect(saved).not.toContain("Example Person"); expect(saved).not.toContain("User's own wording");
    expect(await readdir(f.directory)).toEqual(["profile.json"]);
    if (process.platform !== "win32") {
      expect((await stat(f.directory)).mode & 0o777).toBe(0o700);
      expect((await stat(join(f.directory, "profile.json"))).mode & 0o777).toBe(0o600);
    }
  });
  it("rejects stale saves and concurrent conflicting writes without losing the first committed edit", async () => {
    const f = await fixture();
    const results = await Promise.allSettled([
      f.service.save({ expectedRevision: 0, fields: { preferredName: "First" } }),
      f.service.save({ expectedRevision: 0, fields: { preferredName: "Second" } })
    ]);
    expect(results.map(result => result.status)).toEqual(["fulfilled", "rejected"]);
    await expect(f.service.clear({ expectedRevision: 0 })).rejects.toThrow(/changed elsewhere/);
    expect((await f.service.get()).fields).toEqual({ preferredName: "First" });
    await expect(f.service.clear({ expectedRevision: 1 })).resolves.toMatchObject({ revision: 2, fields: {} });
  });
  it("roundtrips pasted notes and memory exports verbatim without normalizing multiline Unicode or indentation", async () => {
    const f = await fixture();
    const notes = '\n  # Imported memories 🌌\r\n\t{"facts": ["引越し", "likes \\\"quotes\\\""], "raw": "\\n"}\n  trailing spaces  \n';
    expect(normalizeUserProfile({ preferredName: " Friend ", notes })).toEqual({ preferredName: "Friend", notes });
    const saved = await f.service.save({ expectedRevision: 0, fields: { notes } });
    expect(saved.fields).toEqual({ notes });
    await expect(new UserProfileService(f.directory).get()).resolves.toEqual(saved);
    await expect(f.service.getUserInfo()).resolves.toMatchObject({ fields: { notes }, source: "explicit-user-profile" });
    await expect(f.service.save({ expectedRevision: 0, fields: { notes: "stale replacement" } })).rejects.toThrow(/changed elsewhere/);
    expect((await f.service.get()).fields.notes).toBe(notes);
    await expect(f.service.save({ expectedRevision: 1, fields: { notes: " \n\t\r\n" } })).resolves.toMatchObject({ fields: {} });
    expect(() => normalizeUserProfile({ notes: false })).toThrow(/must be text/);
  });
  it("accepts notes beyond the former text/file ceilings when resource admission permits", async () => {
    const f = await fixture();
    const notes = "\ud800".repeat(1_100_000);
    const admitMemory = vi.fn(async (_bytes: number, _purpose: string, _retainedBytes?: number) => undefined), checkWrite = vi.fn(async (_bytes: number) => undefined);
    const service = new UserProfileService(f.directory, () => new Date("2026-10-25T12:00:00.000Z"), { admitMemory, checkWrite });
    const saved = await service.save({ expectedRevision: 0, fields: { notes, fullName: "Explicit name" } });
    const persisted = await readFile(join(f.directory, "profile.json"), "utf8");
    expect(Buffer.byteLength(persisted)).toBeGreaterThan(6_032_768);
    expect((await new UserProfileService(f.directory).get()).fields).toEqual(saved.fields);
    expect((await service.getUserInfo()).fields.notes).toBe(notes);
    expect((await f.service.get()).revision).toBe(1);
    expect(checkWrite).toHaveBeenCalledExactlyOnceWith(Buffer.byteLength(persisted, "utf8"));
    const purposes = admitMemory.mock.calls.map(([_bytes, purpose]) => purpose);
    for (const phase of ["serialize", "clone", "encode", "read", "parse"]) expect(purposes.some(purpose => purpose.startsWith(phase))).toBe(true);
    expect(admitMemory.mock.calls.every(([bytes]) => Number.isFinite(bytes) && bytes > 0)).toBe(true);
    expect(admitMemory.mock.calls.every(([bytes, _purpose, retained = 0]) => retained >= 0 && retained < bytes)).toBe(true);
    expect(admitMemory.mock.calls.filter(([_bytes, purpose]) => purpose.startsWith("serialize"))[0]?.[2]).toBeGreaterThan(2_000_000);
  });
  it("leaves saved data unchanged when RCC or disk admission refuses any new read/write work", async () => {
    const f = await fixture(); await f.service.save({ expectedRevision: 0, fields: { notes: "Saved original" } });
    const path = join(f.directory, "profile.json"), original = await readFile(path, "utf8");
    for (const phase of ["read", "parse", "serialize", "clone", "encode"]) {
      const service = new UserProfileService(f.directory, undefined, { admitMemory: async (_bytes, purpose) => {
        if (purpose.startsWith(phase)) throw new Error("Current RCC memory is unavailable.");
      } });
      await expect(service.save({ expectedRevision: 1, fields: { notes: "Uncommitted replacement" } })).rejects.toThrow(/RCC memory/);
      expect(await readFile(path, "utf8")).toBe(original);
      expect(await readdir(f.directory)).toEqual(["profile.json"]);
    }
    const deniedDisk = new UserProfileService(f.directory, undefined, { checkWrite: async () => { throw new Error("Not enough free storage."); } });
    await expect(deniedDisk.save({ expectedRevision: 1, fields: { notes: "Uncommitted replacement" } })).rejects.toThrow(/free storage/);
    expect(await readFile(path, "utf8")).toBe(original);
    expect(await readdir(f.directory)).toEqual(["profile.json"]);
    let reads = 0;
    const deniedCommitRead = new UserProfileService(f.directory, undefined, { admitMemory: async (_bytes, purpose) => {
      if (purpose.startsWith("read") && ++reads === 2) throw new Error("RCC changed before commit.");
    } });
    await expect(deniedCommitRead.save({ expectedRevision: 1, fields: { notes: "Uncommitted replacement" } })).rejects.toThrow(/RCC changed/);
    expect(await readFile(path, "utf8")).toBe(original);
    expect(await readdir(f.directory)).toEqual(["profile.json"]);
  });
  it("wraps each public read or queued write once so shared resource admission can serialize without nested runs", async () => {
    const f = await fixture(); let active = false, scopes = 0;
    const service = new UserProfileService(f.directory, undefined, {
      run: async work => {
        expect(active).toBe(false); active = true; scopes++;
        try { return await work(); } finally { active = false; }
      },
      admitMemory: async () => { expect(active).toBe(true); },
      checkWrite: async () => { expect(active).toBe(true); }
    });
    await service.get();
    await service.save({ expectedRevision: 0, fields: { notes: "Explicit notes" } });
    await expect(service.getUserInfo()).resolves.toMatchObject({ fields: { notes: "Explicit notes" } });
    await service.clear({ expectedRevision: 1 });
    expect(scopes).toBe(4); expect(active).toBe(false);
  });
  it("validates actual calendar dates without an arbitrary historical cutoff", () => {
    for (const birthday of ["0001-01-01", "1896-02-29", "2000-02-29", "2026-10-25"]) {
      expect(normalizeUserProfile({ birthday }, "2026-10-25")).toEqual({ birthday });
    }
    for (const birthday of ["0000-01-01", "1900-02-29", "2025-02-29", "2026-04-31", "2026-13-01", "2026-1-01", "2026-10-26", "tomorrow"]) {
      expect(() => normalizeUserProfile({ birthday }, "2026-10-25")).toThrow(/real YYYY-MM-DD/);
    }
  });
  it("accepts freeform gender without inference and refuses unknown, nontext or oversized input", async () => {
    const f = await fixture();
    expect(normalizeUserProfile({ gender: "Any self-description / prefer not to say" })).toEqual({ gender: "Any self-description / prefer not to say" });
    expect(() => f.service.save({ expectedRevision: 0, fields: { email: "not requested" } })).toThrow(/unknown field/);
    expect(() => f.service.save({ expectedRevision: 0, fields: { gender: false } })).toThrow(/must be text/);
    expect(() => f.service.save({ expectedRevision: 0, fields: { preferredName: "a\0b" } })).toThrow(/control characters/);
    expect(() => f.service.save({ expectedRevision: 0, fields: { fullName: "x".repeat(USER_PROFILE_TEXT_LIMIT + 1) } })).toThrow(/longer/);
    expect(() => f.service.save({ expectedRevision: -1, fields: {} })).toThrow(/revision/);
    expect(() => f.service.clear({ expectedRevision: 0, fields: {} })).toThrow(/unknown field/);
    expect(await readdir(f.root)).toEqual([]);
  });
  it("refuses malformed or redirected storage rather than replacing private user data", async () => {
    const f = await fixture(); await mkdir(f.directory);
    const path = join(f.directory, "profile.json"); await writeFile(path, "existing malformed content");
    await expect(f.service.get()).rejects.toThrow(/valid JSON/);
    await expect(f.service.save({ expectedRevision: 0, fields: {} })).rejects.toThrow(/valid JSON/);
    expect(await readFile(path, "utf8")).toBe("existing malformed content");
    await rm(path); const other = join(f.root, "other.json"); await writeFile(other, "foreign content"); await symlink(other, path);
    await expect(f.service.get()).rejects.toThrow(/owned file/);
    await expect(f.service.clear({ expectedRevision: 0 })).rejects.toThrow(/owned file/);
    expect(await readFile(other, "utf8")).toBe("foreign content");
  });
});
