import { createCipheriv, createDecipheriv, randomBytes, randomUUID } from "node:crypto";
import { link, mkdir, mkdtemp, readFile, readdir, rm, stat, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { RemoteHostProfiles, type RemoteHostSecretProtector } from "../src/main/remoteHostProfiles";

const roots: string[] = [];
afterEach(async () => { vi.restoreAllMocks(); for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-remote-profiles-")); roots.push(root);
  const directory = join(root, "device-hosts"), key = randomBytes(32);
  // Inert cryptography callback, not an assertion about OS safeStorage access.
  const protector: RemoteHostSecretProtector = {
    available: () => true,
    encrypt: text => {
      const nonce = randomBytes(12), cipher = createCipheriv("aes-256-gcm", key, nonce);
      const bytes = Buffer.concat([cipher.update(text, "utf8"), cipher.final()]);
      return Buffer.concat([nonce, cipher.getAuthTag(), bytes]);
    },
    decrypt: input => {
      const cipher = createDecipheriv("aes-256-gcm", key, input.subarray(0, 12)); cipher.setAuthTag(input.subarray(12, 28));
      return Buffer.concat([cipher.update(input.subarray(28)), cipher.final()]).toString("utf8");
    },
  };
  const service = new RemoteHostProfiles({ directory, crypto: protector });
  return { root, directory, protector, service, path: join(directory, "profiles.json") };
}
const token = "not-real-host-token-for-inert-unit-checks";
describe("installation-private remote host profiles", () => {
  it("does not infer a host, credential or local files when listing an empty store", async () => {
    const f = await fixture();
    expect(await f.service.list()).toEqual([]); expect(await readdir(f.root)).toEqual([]);
  });
  it("stores only encrypted credentials and returns redacted metadata through list/save", async () => {
    const f = await fixture();
    const first = await f.service.save({ name: " GPU server ", endpoint: "https://fixture.invalid/", token });
    expect(first).toEqual({ id: expect.any(String), revision: 1, name: "GPU server", endpoint: "https://fixture.invalid", hasCredential: true });
    expect(JSON.stringify(await f.service.list())).not.toContain(token);
    expect(JSON.stringify(first)).not.toContain(token);
    const raw = await readFile(f.path, "utf8");
    expect(raw).not.toContain(token); expect(raw).not.toContain(Buffer.from(token).toString("base64"));
    expect((await f.service.getWithToken(first.id)).token).toBe(token);
    expect(await new RemoteHostProfiles({ directory: f.directory, crypto: f.protector }).list()).toEqual([first]);
    if (process.platform !== "win32") {
      expect((await stat(f.directory)).mode & 0o777).toBe(0o700);
      expect((await stat(f.path)).mode & 0o777).toBe(0o600);
    }
    expect(await readdir(f.directory)).toEqual(["profiles.json"]);
  });
  it("requires secure OS encryption and never substitutes session/plaintext storage", async () => {
    const f = await fixture(); f.protector.available = () => false;
    await expect(f.service.save({ name: "host", endpoint: "https://fixture.invalid", token })).rejects.toThrow(/never saved as plain text/);
    expect(await f.service.list()).toEqual([]);
    expect(await readdir(f.directory)).toEqual([]);
    f.protector.available = () => true;
    const profile = await f.service.save({ name: "host", endpoint: "https://fixture.invalid", token });
    f.protector.available = () => false;
    await expect(f.service.getWithToken(profile.id)).rejects.toThrow(/secure OS/);
    await f.service.remove(profile.id, profile.revision); expect(await f.service.list()).toEqual([]);
  });
  it("updates by exact revision, retains credential for name edits, requires a new one for host changes", async () => {
    const f = await fixture(), first = await f.service.save({ name: "host", endpoint: "https://fixture.invalid", token });
    const second = await f.service.save({ id: first.id, expectedRevision: 1, name: "Renamed", endpoint: first.endpoint });
    expect(second.revision).toBe(2); expect((await f.service.getWithToken(first.id)).token).toBe(token);
    await expect(f.service.save({ id: first.id, expectedRevision: 1, name: "stale", endpoint: first.endpoint })).rejects.toThrow(/changed/);
    await expect(f.service.save({ id: first.id, expectedRevision: 2, name: "host", endpoint: "https://other.invalid" })).rejects.toThrow(/credential.*changing/);
    const third = await f.service.save({ id: first.id, expectedRevision: 2, name: "other", endpoint: "https://other.invalid", token: token + "-new" });
    expect((await f.service.getWithToken(third.id)).token).toBe(token + "-new");
    await expect(f.service.remove(first.id, 2)).rejects.toThrow(/changed/);
    await f.service.remove(first.id, 3);
    await expect(f.service.getWithToken(first.id)).rejects.toThrow(/no longer exists/);
    await expect(f.service.save({ id: first.id, expectedRevision: 0, name: "resurrect", endpoint: first.endpoint, token })).rejects.toThrow(/changed/);
  });
  it("serializes compare-and-swap across separate service objects without lost edits", async () => {
    const f = await fixture(), profile = await f.service.save({ name: "host", endpoint: "https://fixture.invalid", token });
    const another = new RemoteHostProfiles({ directory: f.directory, crypto: f.protector });
    const results = await Promise.allSettled([
      f.service.save({ id: profile.id, expectedRevision: 1, name: "first", endpoint: profile.endpoint }),
      another.save({ id: profile.id, expectedRevision: 1, name: "second", endpoint: profile.endpoint }),
    ]);
    expect(results.map(item => item.status)).toEqual(["fulfilled", "rejected"]);
    expect(await f.service.list()).toMatchObject([{ name: "first", revision: 2 }]);
  });
  it("rejects linked, hardlinked or malformed metadata without replacing other data", async () => {
    const f = await fixture(); await mkdir(f.directory);
    const other = join(f.root, "other.json"); await writeFile(other, "foreign content"); await symlink(other, f.path);
    await expect(f.service.list()).rejects.toThrow(/regular file/);
    await expect(f.service.save({ name: "host", endpoint: "https://fixture.invalid", token })).rejects.toThrow(/regular file/);
    expect(await readFile(other, "utf8")).toBe("foreign content");
    await rm(f.path); await link(other, f.path);
    await expect(f.service.list()).rejects.toThrow(/regular file/);
    await rm(f.path); await writeFile(f.path, "malformed metadata");
    await expect(f.service.save({ name: "host", endpoint: "https://fixture.invalid", token })).rejects.toThrow(/invalid JSON/);
    expect(await readFile(f.path, "utf8")).toBe("malformed metadata");
  });
  it("refuses a redirected directory and active/unknown external lock without overwriting", async () => {
    const f = await fixture();
    await mkdir(join(f.root, "elsewhere")); await symlink(join(f.root, "elsewhere"), f.directory);
    await expect(f.service.list()).rejects.toThrow(/private real directory/);
    await rm(f.directory); await mkdir(f.directory);
    const lock = join(f.directory, ".profiles.lock"), value = JSON.stringify({ pid: process.pid, id: randomUUID() });
    await writeFile(lock, value);
    await expect(f.service.save({ name: "host", endpoint: "https://fixture.invalid", token })).rejects.toThrow(/unresolved write lock/);
    expect(await readFile(lock, "utf8")).toBe(value);
    expect(await readdir(f.directory)).toEqual([".profiles.lock"]);
  });
  it("retires only a validated same-account lock whose recorded process is proven absent", async () => {
    const f = await fixture(); await mkdir(f.directory);
    const lock = join(f.directory, ".profiles.lock"); await writeFile(lock, JSON.stringify({ pid: 2147483647, id: randomUUID() }));
    vi.spyOn(process, "kill").mockImplementation((pid, signal) => {
      expect(pid).toBe(2147483647); expect(signal).toBe(0);
      throw Object.assign(new Error("absent inert owner"), { code: "ESRCH" });
    });
    await expect(f.service.save({ name: "host", endpoint: "https://fixture.invalid", token })).resolves.toMatchObject({ revision: 1 });
    expect(await readdir(f.directory)).toEqual(["profiles.json"]);
  });
  it("never leaks decrypt/encrypt errors or accepts invalid URL/token/revision fields", async () => {
    const f = await fixture();
    for (const input of [
      { name: "host", endpoint: "http://outside.example", token },
      { name: "host", endpoint: "https://fixture.invalid", token: "bad\nheader" },
      { name: "host", endpoint: "https://fixture.invalid", token, expectedRevision: -1 },
    ]) expect(() => f.service.save(input)).toThrow();
    f.protector.encrypt = () => { throw new Error("secret reflected " + token); };
    await expect(f.service.save({ name: "host", endpoint: "https://fixture.invalid", token })).rejects.toThrow("could not be encrypted");
    expect(await f.service.list()).toEqual([]);
  });
});
