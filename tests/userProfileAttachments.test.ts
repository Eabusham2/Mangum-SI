import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, readdir, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { extname, join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { UserProfileAttachmentStore } from "../src/main/userProfileAttachments";
import { UserProfileService, type UserProfileResourceAdmission } from "../src/main/userProfileService";
import { UserProfileResources } from "../src/main/userProfileResources";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function fixture(resources: UserProfileResourceAdmission = {}) {
  const root = await mkdtemp(join(tmpdir(), "omni-profile-material-")); roots.push(root);
  const directory = join(root, "profile"), source = join(root, "source"); await mkdir(source);
  const store = new UserProfileAttachmentStore(directory, resources);
  const profile = new UserProfileService(directory, () => new Date("2026-11-15T12:00:00Z"), resources, store);
  return { root, directory, source, store, profile };
}

describe("explicitly saved private personalization attachments", () => {
  it("stages regular files as private copies without changing profile, originals or learning", async () => {
    const f = await fixture(), source = join(f.source, "notes.jsonl"), bytes = Buffer.from('{"explicit":"facts 🌌"}\n');
    await writeFile(source, bytes);
    const staged = await f.store.stage([source], "files");
    expect(staged.skippedFileCount).toBe(0);
    expect(staged.attachments).toEqual([{ id: expect.any(String), name: "notes.jsonl", kind: "file", fileCount: 1, bytes: bytes.length }]);
    expect(await f.profile.get()).toEqual({ revision: 0, fields: {} });
    expect(await readFile(source)).toEqual(bytes);
    const snapshot = await f.profile.save({ expectedRevision: 0, fields: { notes: "Keep this exactly\n" }, attachmentIds: staged.attachments.map(item => item.id) });
    const visible = await f.profile.getUserInfo();
    expect(visible.attachments).toEqual(staged.attachments);
    expect(JSON.stringify(visible)).not.toContain(f.root);
    expect(JSON.stringify(visible)).not.toContain("sha256");
    const files = await f.profile.attachmentFiles(snapshot);
    expect(files).toHaveLength(1); expect(files[0]!.path).not.toBe(source);
    expect(extname(files[0]!.path)).toBe(".jsonl");
    expect(files[0]).toMatchObject({ attachmentId: staged.attachments[0]!.id, relativePath: "notes.jsonl", name: "notes.jsonl",
      bytes: bytes.length, sha256: createHash("sha256").update(bytes).digest("hex") });
    expect(await readFile(files[0]!.path)).toEqual(bytes);
    await f.profile.releaseAttachmentFiles(files);
  });

  it("copies folders including all regular binary/text/media types and deep paths, excluding links", async () => {
    const f = await fixture(), folder = join(f.source, "Material"); await mkdir(folder);
    for (const name of ["story.txt", "image.png", "audio.wav", "clip.mp4", "custom.xyz"]) await writeFile(join(folder, name), Buffer.from([0, 1, 2, 255]));
    let deep = folder;
    for (let index = 0; index < 40; index++) { deep = join(deep, `d${index}`); await mkdir(deep); }
    await writeFile(join(deep, "deep.md"), "kept");
    const outside = join(f.root, "outside.txt"); await writeFile(outside, "not in selected folder");
    await symlink(outside, join(folder, "redirect.txt"));
    const result = await f.store.stage([folder], "folders");
    expect(result.skippedFileCount).toBe(1);
    expect(result.attachments[0]).toMatchObject({ kind: "folder", name: "Material", fileCount: 6, bytes: 24 });
    const snapshot = await f.profile.save({ expectedRevision: 0, fields: {}, attachmentIds: result.attachments.map(row => row.id) });
    const files = await f.profile.attachmentFiles(snapshot);
    expect(files.map(row => row.relativePath)).toContain(Array.from({ length: 40 }, (_value, index) => `d${index}`).join("/") + "/deep.md");
    expect(files.some(row => row.name === "redirect.txt")).toBe(false);
    await f.profile.releaseAttachmentFiles(files);
  });

  it("preserves attachments for legacy omitted-ID saves and removes them only explicitly", async () => {
    const f = await fixture(), source = join(f.source, "fact.txt"); await writeFile(source, "original");
    const { attachments } = await f.store.stage([source], "files"), ids = attachments.map(row => row.id);
    await f.profile.save({ expectedRevision: 0, fields: { preferredName: "Friend" }, attachmentIds: ids });
    const legacy = await f.profile.save({ expectedRevision: 1, fields: { notes: "changed notes" } });
    expect(legacy.attachments).toEqual(attachments);
    await expect(f.profile.discardAttachments({ ids })).resolves.toBeUndefined();
    expect(await f.store.describe(ids)).toEqual(attachments);
    const cleared = await f.profile.save({ expectedRevision: 2, fields: { notes: "kept" }, attachmentIds: [] });
    expect(cleared.attachments).toBeUndefined();
    await expect(f.store.describe(ids)).rejects.toThrow();
    expect(await readFile(source, "utf8")).toBe("original");
  });

  it("Clear removes refs but protects a claimed source until its exact Main lease is released", async () => {
    const f = await fixture(), source = join(f.source, "source.md"); await writeFile(source, "stable source");
    const result = await f.store.stage([source], "files"), ids = result.attachments.map(row => row.id);
    const snapshot = await f.profile.save({ expectedRevision: 0, fields: { fullName: "Explicit" }, attachmentIds: ids });
    const files = await f.profile.attachmentFiles(snapshot);
    const cleared = await f.profile.clear({ expectedRevision: 1 });
    expect(cleared.fields).toEqual({}); expect(cleared.attachments).toBeUndefined();
    expect(await readFile(files[0]!.path, "utf8")).toBe("stable source");
    await f.profile.releaseAttachmentFiles([...files]); // A copied array cannot release somebody else's lease.
    expect(await readFile(files[0]!.path, "utf8")).toBe("stable source");
    await f.profile.releaseAttachmentFiles(files);
    await expect(readFile(files[0]!.path)).rejects.toThrow();
    expect(await readFile(source, "utf8")).toBe("stable source");
  });

  it("discards only newly staged IDs, validates Save IDs and rejects stale material snapshots", async () => {
    const f = await fixture(), first = join(f.source, "one.txt"), second = join(f.source, "two.txt");
    await writeFile(first, "one"); await writeFile(second, "two");
    const staged = await f.store.stage([first, second], "files"), ids = staged.attachments.map(row => row.id);
    expect(() => f.profile.save({ expectedRevision: 0, fields: {}, attachmentIds: [first] })).toThrow(/app-managed/);
    expect(() => f.profile.save({ expectedRevision: 0, fields: {}, attachmentIds: [ids[0], ids[0]] })).toThrow(/unique/);
    const snapshot = await f.profile.save({ expectedRevision: 0, fields: {}, attachmentIds: [ids[0]!] });
    await f.profile.discardAttachments({ ids });
    expect(await f.store.describe([ids[0]!])).toHaveLength(1);
    await expect(f.store.describe([ids[1]!])).rejects.toThrow();
    await f.profile.save({ expectedRevision: 1, fields: { notes: "new" } });
    await expect(f.profile.attachmentFiles(snapshot)).rejects.toThrow(/changed/);
  });

  it("rejects empty folders without returning an apparently learned or attached source", async () => {
    const f = await fixture(), folder = join(f.source, "empty"); await mkdir(folder);
    await expect(f.store.stage([folder], "folders")).rejects.toMatchObject({ name: "UserProfileAttachmentError", code: "empty" });
    expect(await readdir(join(f.directory, "profile.privateassets"))).toEqual([]);
    expect(await f.profile.get()).toEqual({ revision: 0, fields: {} });
  });

  it("aborts between chunks and reclaims every group created in that batch, not prior saved data", async () => {
    const controller = new AbortController(); let files = 0;
    const f = await fixture({ admitMemory: async (_bytes, purpose) => {
      if (purpose === "stream personal material bytes" && ++files === 2) controller.abort();
    } });
    await f.profile.save({ expectedRevision: 0, fields: { notes: "saved original" } });
    const before = await readFile(join(f.directory, "profile.json"), "utf8"), paths = [join(f.source, "one.bin"), join(f.source, "two.bin")];
    for (const path of paths) await writeFile(path, Buffer.alloc(128 * 1024, 7));
    await expect(f.store.stage(paths, "files", { signal: controller.signal })).rejects.toMatchObject({ name: "AbortError" });
    expect(await readdir(join(f.directory, "profile.privateassets"))).toEqual([]);
    expect(await readFile(join(f.directory, "profile.json"), "utf8")).toBe(before);
    expect((await readFile(paths[0]!)).length).toBe(128 * 1024);
  });

  it("fails closed on disk/resource refusal without truncating or changing the profile", async () => {
    let deny = false;
    const f = await fixture({ checkWrite: async () => { if (deny) throw new Error("Not enough disk room"); } });
    await f.profile.save({ expectedRevision: 0, fields: { notes: "saved original" } });
    const source = join(f.source, "large.bin"); await writeFile(source, Buffer.alloc(200_000));
    deny = true;
    await expect(f.store.stage([source], "files")).rejects.toThrow(/disk/);
    deny = false;
    expect((await f.profile.get()).fields).toEqual({ notes: "saved original" });
    expect(await readdir(join(f.directory, "profile.privateassets"))).toEqual([]);
  });

  it("rejects missing or corrupted saved copies on Get/Save, preserving refs, fields and draft authority", async () => {
    const f = await fixture(), source = join(f.source, "original.txt"); await writeFile(source, "material");
    const staged = await f.store.stage([source], "files");
    const snapshot = await f.profile.save({ expectedRevision: 0, fields: { notes: "saved" }, attachmentIds: staged.attachments.map(row => row.id) });
    const files = await f.profile.attachmentFiles(snapshot); await f.profile.releaseAttachmentFiles(files);
    const before = await readFile(join(f.directory, "profile.json"), "utf8");
    await rm(files[0]!.path);
    await expect(f.profile.get()).rejects.toThrow(/draft and profile are unchanged/);
    const error = await f.profile.get().catch(error => error as Error);
    expect(String(error)).not.toContain(f.root);
    await expect(f.profile.save({ expectedRevision: 1, fields: { notes: "draft" } })).rejects.toThrow();
    expect(await readFile(join(f.directory, "profile.json"), "utf8")).toBe(before);
    expect(await readFile(source, "utf8")).toBe("material");
  });

  it("successful Save is not reported as failure when obsolete-copy cleanup must retry", async () => {
    const f = await fixture(), source = join(f.source, "old.txt"); await writeFile(source, "old");
    const staged = await f.store.stage([source], "files"), ids = staged.attachments.map(row => row.id);
    await f.profile.save({ expectedRevision: 0, fields: {}, attachmentIds: ids });
    vi.spyOn(f.store, "discard").mockRejectedValueOnce(new Error("cleanup temporarily unavailable"));
    await expect(f.profile.clear({ expectedRevision: 1 })).resolves.toMatchObject({ revision: 2, fields: {} });
    expect((await f.profile.get()).attachments).toBeUndefined();
    await expect(f.store.describe(ids)).rejects.toThrow();
  });

  it("supports material-owned resource reentry while a queued Save waits, including release", async () => {
    const resources = new UserProfileResources(async () => undefined, async () => undefined), f = await fixture(resources);
    const source = join(f.source, "fact.txt"); await writeFile(source, "fact");
    const staged = await f.store.stage([source], "files");
    const snapshot = await f.profile.save({ expectedRevision: 0, fields: {}, attachmentIds: staged.attachments.map(row => row.id) });
    let entered!: () => void, proceed!: () => void;
    const ready = new Promise<void>(resolve => { entered = resolve; }), paused = new Promise<void>(resolve => { proceed = resolve; });
    const material = resources.run(async () => {
      entered(); await paused;
      const files = await f.profile.attachmentFiles(snapshot);
      await f.profile.releaseAttachmentFiles(files);
    });
    await ready;
    // This Save is created OUTSIDE the active AsyncLocalStorage owner. Its
    // queue entry really waits for material's resource scope, not reentry.
    const queued = f.profile.save({ expectedRevision: 1, fields: { notes: "next" } });
    await Promise.resolve(); await Promise.resolve(); proceed();
    await material;
    await expect(queued).resolves.toMatchObject({ revision: 2, fields: { notes: "next" } });
  });

  it("remeasures fixed-buffer copies on the first chunk and elapsed time, not every syscall", async () => {
    const f = await fixture(), source = join(f.source, "large.bin"), bytes = 3 * 1024 * 1024;
    await writeFile(source, Buffer.alloc(bytes, 3));
    const memory = vi.fn(async () => undefined), disk = vi.fn(async () => undefined);
    let ticks = -10;
    const store = new UserProfileAttachmentStore(f.directory, { admitMemory: memory, checkWrite: disk }, () => ticks += 10);
    await store.stage([source], "files");
    const ongoing = memory.mock.calls.filter(call => (call as unknown[])[1] === "continue streaming personal material");
    expect(ongoing).toHaveLength(5); // 48 chunks at 10ms, measurements at 0/100/200/300/400ms.
    const writes = disk.mock.calls.map(call => (call as unknown[])[0] as number).filter(value => value > 64 * 1024);
    expect(writes[0]).toBe(bytes + 8192); // Full-file preflight.
    expect(writes.slice(1)).toEqual([0, 10, 20, 30, 40].map(chunk => bytes - chunk * 64 * 1024 + 8192));
  });
});
