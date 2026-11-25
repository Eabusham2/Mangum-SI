/** Real private files/selections only. No brain, decoder, media inference or provider. */
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, readdir, rm, stat, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, extname, join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PersonalizedBuildMaterialService, type PersonalizedProfileAttachmentFile } from "../src/main/personalizedBuildMaterial";
import { BuildResourceSelectionStore } from "../src/main/buildResourceSelections";
import type { UserProfile, UserProfileSnapshot } from "../src/shared/userProfile";
import type { UserProfileResourceAdmission } from "../src/main/userProfileService";

const roots: string[] = [], hash = (value: Uint8Array | string) => createHash("sha256").update(value).digest("hex");
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function fixture(fields: UserProfile = {}, resources: UserProfileResourceAdmission = {}) {
  const root = await mkdtemp(join(tmpdir(), "omni-private-profile-media-")); roots.push(root);
  const assets = join(root, "saved-profile-assets"), directory = join(root, "build-snapshots"); await mkdir(assets, { mode: 0o700 });
  let snapshot: UserProfileSnapshot = { revision: 1, fields };
  let sourceSequence = 0;
  const files: PersonalizedProfileAttachmentFile[] = [];
  const profile = { get: vi.fn(async () => structuredClone(snapshot)), cacheIdentity: vi.fn(async () => String(snapshot.revision)),
    attachmentFiles: vi.fn(async () => structuredClone(files)) };
  const selections = new BuildResourceSelectionStore(join(root, "selections.json"));
  const materials = new PersonalizedBuildMaterialService({ profile, selections, directory, resources });
  async function add(relativePath: string, contents: Buffer, attachmentId = `asset-${files.length + 1}`) {
    const path = join(assets, `blob-${++sourceSequence}`); await writeFile(path, contents, { mode: 0o600 });
    const file = { attachmentId, relativePath, name: basename(relativePath), path, bytes: contents.length, sha256: hash(contents) };
    files.push(file); return file;
  }
  return { root, assets, directory, profile, files, selections, materials, add,
    save: (next: UserProfile = fields) => { snapshot = { revision: snapshot.revision + 1, fields: next }; } };
}
function leased(f: Awaited<ReturnType<typeof fixture>>) {
  const issued: PersonalizedProfileAttachmentFile[][] = [], active = new Set<readonly PersonalizedProfileAttachmentFile[]>();
  f.profile.attachmentFiles.mockImplementation(async () => {
    const files = structuredClone(f.files); issued.push(files); active.add(files); return files;
  });
  const release = vi.fn(async (files: readonly PersonalizedProfileAttachmentFile[]) => {
    expect(active.has(files)).toBe(true); active.delete(files);
  });
  Object.assign(f.profile, { releaseAttachmentFiles: release });
  return { issued, active, release };
}

describe("saved all-media personalization as independent ordinary learning sources", () => {
  it("releases the exact issued estimate lease once and does not acquire on a cached estimate", async () => {
    const f = await fixture(); await f.add("me.png", Buffer.from("saved media")); const lease = leased(f);
    const first = await f.materials.estimate(true);
    expect(lease.release).toHaveBeenCalledTimes(1); expect(lease.release.mock.calls[0]![0]).toBe(lease.issued[0]);
    expect(lease.active.size).toBe(0);
    expect(await f.materials.estimate(true)).toEqual(first);
    expect(lease.issued).toHaveLength(1); expect(lease.release).toHaveBeenCalledTimes(1);
    await f.materials.estimate(false); await f.materials.stage(false);
    expect(lease.issued).toHaveLength(1); expect(lease.release).toHaveBeenCalledTimes(1);
  });

  it("holds a source lease through the complete private copy before allowing Clear cleanup", async () => {
    let ready!: () => void, resume!: () => void;
    const entered = new Promise<void>(resolve => { ready = resolve; }), held = new Promise<void>(resolve => { resume = resolve; });
    let firstWrite = true;
    const f = await fixture({}, { checkWrite: async () => { if (firstWrite) { firstWrite = false; ready(); await held; } } });
    const file = await f.add("photos/me.png", Buffer.from("profile bytes protected during copy")), lease = leased(f);
    lease.release.mockImplementation(async files => {
      expect(files).toBe(lease.issued[0]); expect(lease.active.has(files)).toBe(true);
      const selection = (await f.selections.list())[0]!;
      expect(await readFile((await f.selections.get(selection.id))!.paths[0]!, "utf8")).toBe("profile bytes protected during copy");
      lease.active.delete(files); await rm(file.path);
    });
    const pending = f.materials.stage(true); await entered;
    expect(lease.active.size).toBe(1); expect(lease.release).not.toHaveBeenCalled();
    resume(); const material = (await pending)!;
    expect(lease.release).toHaveBeenCalledTimes(1); expect(lease.active.size).toBe(0);
    expect(await f.materials.validatePrepared({ personalized: true, initialResources: [{ kind: "selection", selectionId: material.selectionId }] })).toEqual(material);
  });

  it.each(["memory", "disk", "source", "metadata"] as const)("releases the exact source lease when %s preparation fails", async phase => {
    const f = await fixture({}, {
      admitMemory: async () => { if (phase === "memory") throw new Error("RCC memory refusal"); },
      checkWrite: async () => { if (phase === "disk") throw new Error("RCC disk refusal"); }
    });
    const file = await f.add("me.png", Buffer.from("saved media")), lease = leased(f);
    if (phase === "source") await rm(file.path);
    if (phase === "metadata") file.relativePath = "../outside.png";
    await expect(f.materials.stage(true)).rejects.toThrow();
    expect(lease.release).toHaveBeenCalledTimes(1); expect(lease.release.mock.calls[0]![0]).toBe(lease.issued[0]);
    expect(lease.active.size).toBe(0); expect(await f.selections.list()).toEqual([]);
  });

  it("releases an estimate's lease when the profile identity changes before its cached value is committed", async () => {
    const f = await fixture(); await f.add("me.png", Buffer.from("saved media")); const lease = leased(f);
    f.profile.cacheIdentity.mockResolvedValueOnce("old").mockResolvedValueOnce("new");
    await expect(f.materials.estimate(true)).rejects.toThrow("changed while planning");
    expect(lease.release).toHaveBeenCalledTimes(1); expect(lease.release.mock.calls[0]![0]).toBe(lease.issued[0]);
    expect(lease.active.size).toBe(0);
  });

  it("releases even an empty issued source array when there is no lesson", async () => {
    const f = await fixture(), lease = leased(f);
    expect(await f.materials.stage(true)).toBeNull();
    expect(lease.release).toHaveBeenCalledTimes(1); expect(lease.release.mock.calls[0]![0]).toBe(lease.issued[0]);
    expect(lease.active.size).toBe(0);
  });

  it("counts exact text and media bytes and stages real files retaining their formats, not filename prose", async () => {
    const f = await fixture({ preferredName: "Private user", notes: "Actual saved facts" });
    const content = [Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), Buffer.from("RIFF\0\0\0\0WAVE"), Buffer.from("synthetic-video-bytes")];
    await f.add("images/portrait.png", content[0]!, "my-vault");
    await f.add("audio/voice.wav", content[1]!, "my-vault");
    await f.add("clips/intro.mp4", content[2]!, "my-vault");
    const estimate = await f.materials.estimate(true), material = await f.materials.stage(true);
    expect(material).toMatchObject(estimate);
    const selection = (await f.selections.get(material!.selectionId))!;
    expect(selection).toMatchObject({ itemCount: 4, fileCount: 4, kind: "files", state: "selected" });
    const text = await readFile(selection.paths[0]!, "utf8");
    expect(text).toContain("Actual saved facts"); expect(text).not.toMatch(/portrait\.png|voice\.wav|intro\.mp4/);
    expect(material!.bytes).toBe(Buffer.byteLength(text) + content.reduce((sum, bytes) => sum + bytes.length, 0));
    expect(material!.sha256).not.toBe(hash(text));
    expect(selection.paths.map(extname)).toEqual([".txt", ".png", ".wav", ".mp4"]);
    for (let index = 0; index < content.length; index++) {
      expect(await readFile(selection.paths[index + 1]!)).toEqual(content[index]);
      expect(selection.paths[index + 1]).not.toBe(f.files[index]!.path);
      expect((await stat(selection.paths[index + 1]!)).ino).not.toBe((await stat(f.files[index]!.path)).ino);
    }
    const receipt = JSON.parse(await readFile(join(f.directory, `${material!.selectionId}.json`), "utf8"));
    expect(receipt).toMatchObject({ version: 2, textBytes: Buffer.byteLength(text), files: expect.any(Array) });
    expect(receipt.files).toHaveLength(3); expect(JSON.stringify(receipt)).not.toContain(f.assets);
    expect(JSON.stringify(estimate)).not.toMatch(/portrait|voice|intro|saved-profile-assets/);
    expect(await f.materials.validatePrepared({ personalized: true, initialResources: [{ kind: "selection", selectionId: material!.selectionId }] })).toEqual(material);
  });

  it("supports attachment-only personalization without manufacturing an empty facts lesson", async () => {
    const f = await fixture(), file = await f.add("about-me.pdf", Buffer.from("%PDF-synthetic-personal-information"));
    const estimate = await f.materials.estimate(true), material = await f.materials.stage(true);
    expect(estimate.bytes).toBe(file.bytes); expect(material).toMatchObject(estimate);
    const selected = (await f.selections.get(material!.selectionId))!;
    expect(selected.paths).toHaveLength(1); expect(extname(selected.paths[0]!)).toBe(".pdf");
    expect(await readdir(f.directory)).not.toContain(`${material!.selectionId}.txt`);
    expect(await f.materials.selectedSourceBytes([{ kind: "selection", selectionId: material!.selectionId }])).toBe(file.bytes);
  });

  it("never resolves or copies saved assets while personalization is disabled", async () => {
    const f = await fixture(); await f.add("portrait.png", Buffer.from("unchanged saved bytes"));
    expect(await f.materials.estimate(false)).toMatchObject({ bytes: 0 }); expect(await f.materials.stage(false)).toBeNull();
    expect(f.profile.get).not.toHaveBeenCalled(); expect(f.profile.attachmentFiles).not.toHaveBeenCalled();
    expect(await readdir(f.root)).toEqual(["saved-profile-assets"]);
  });

  it("gives separate brains independently owned copies and retires only the chosen Build", async () => {
    const f = await fixture(), file = await f.add("vault/photos/me.png", Buffer.from("immutable media"));
    const first = (await f.materials.stage(true))!, second = (await f.materials.stage(true))!;
    expect(first.selectionId).not.toBe(second.selectionId); expect(first.sha256).toBe(second.sha256);
    await f.materials.claim(first.selectionId, "brain-a"); await f.materials.claim(second.selectionId, "brain-b");
    const a = await f.materials.verifiedSource(first.selectionId, "brain-a"), b = await f.materials.verifiedSource(second.selectionId, "brain-b");
    expect(a.paths[0]).not.toBe(b.paths[0]);
    await f.materials.commitManifest(first.selectionId, "manifest-a"); await f.materials.completeSelection(first.selectionId);
    await f.materials.retire(first.selectionId); await f.materials.retire(first.selectionId);
    expect(await readFile(b.paths[0]!)).toEqual(Buffer.from("immutable media"));
    expect(await readFile(file.path)).toEqual(Buffer.from("immutable media"));
    expect((await f.materials.verifiedSource(second.selectionId, "brain-b")).material).toEqual(second);
  });

  it("changes the aggregate source hash for newly saved attachments while old retries keep their frozen bytes", async () => {
    const f = await fixture(), original = await f.add("same-name.png", Buffer.from("first saved photo"));
    const first = (await f.materials.stage(true))!; await f.materials.claim(first.selectionId, "brain-a");
    const oldPath = (await f.materials.verifiedSource(first.selectionId, "brain-a")).paths[0]!;
    const earlier = await f.materials.estimate(true);
    f.files.length = 0; await f.add("same-name.png", Buffer.from("newer saved photo"), "replacement-asset"); f.save();
    const changed = await f.materials.estimate(true);
    expect(changed.sha256).not.toBe(earlier.sha256); expect(changed.revision).toBe(2);
    expect(await readFile(oldPath)).toEqual(Buffer.from("first saved photo"));
    expect((await f.materials.verifiedSource(first.selectionId, "brain-a")).material.sha256).toBe(first.sha256);
    // The current profile asset's bytes are not an old Build's source lease.
    expect(oldPath).not.toBe(original.path);
  });

  it("rejects modified copied media and redirected source selections before ordinary ingestion", async () => {
    const f = await fixture(), file = await f.add("portrait.png", Buffer.from("saved profile media"));
    const material = (await f.materials.stage(true))!, selected = (await f.selections.get(material.selectionId))!;
    await writeFile(selected.paths[0]!, "tampered copy");
    await expect(f.materials.validatePrepared({ personalized: true, initialResources: [{ kind: "selection", selectionId: material.selectionId }] })).rejects.toThrow(/changed|unavailable/);
    await f.materials.retire(material.selectionId);
    expect(await readFile(file.path, "utf8")).toBe("saved profile media");
    const second = (await f.materials.stage(true))!, source = (await f.selections.get(second.selectionId))!;
    await f.selections.put({ ...source, paths: [file.path] });
    await expect(f.materials.validatePrepared({ personalized: true, initialResources: [{ kind: "selection", selectionId: second.selectionId }] })).rejects.toThrow(/changed|unavailable/);
  });

  it("never treats a private receipt's extra path field as a source grant", async () => {
    const f = await fixture(); await f.add("portrait.png", Buffer.from("saved media"));
    const material = (await f.materials.stage(true))!, path = join(f.directory, `${material.selectionId}.json`);
    const receipt = JSON.parse(await readFile(path, "utf8")); receipt.files[0].path = f.files[0]!.path;
    await writeFile(path, JSON.stringify(receipt));
    await expect(f.materials.validatePrepared({ personalized: true, initialResources: [{ kind: "selection", selectionId: material.selectionId }] })).rejects.toThrow(/unknown field/);
    expect(await readFile(f.files[0]!.path, "utf8")).toBe("saved media");
  });

  it("abandons only a verified idle retry's per-Build media copies", async () => {
    const f = await fixture(), file = await f.add("personal.wav", Buffer.from("saved original audio"));
    const material = (await f.materials.stage(true))!; await f.materials.claim(material.selectionId, "brain-a");
    await expect(f.materials.abandonRetry(material.selectionId, "brain-a")).rejects.toThrow("running personalized source");
    await f.materials.prepareRetry(material.selectionId, "brain-a");
    await f.materials.abandonRetry(material.selectionId, "brain-a");
    expect(await f.selections.get(material.selectionId)).toBeUndefined(); expect(await readdir(f.directory)).toEqual([]);
    expect(await readFile(file.path, "utf8")).toBe("saved original audio");
  });

  it("refuses traversal and invalid asset inventories without writing or altering source files", async () => {
    const f = await fixture(), file = await f.add("portrait.png", Buffer.from("user source untouched"));
    file.relativePath = "../escape.png";
    await expect(f.materials.stage(true)).rejects.toThrow(/changed|unavailable/);
    expect(await readFile(file.path, "utf8")).toBe("user source untouched");
    expect(await readdir(f.root)).toEqual(["saved-profile-assets"]);
  });

  it.skipIf(process.platform === "win32")("does not follow a saved asset symlink or a redirected private parent directory", async () => {
    const f = await fixture(), file = await f.add("folder/portrait.png", Buffer.from("real saved photo"));
    const outside = join(f.root, "outside.png"); await writeFile(outside, "real saved photo");
    await rm(file.path); await symlink(outside, file.path);
    await expect(f.materials.stage(true)).rejects.toThrow(/changed|unavailable/);
    expect(await readFile(outside, "utf8")).toBe("real saved photo");
    await rm(file.path); await writeFile(file.path, "real saved photo");
    const material = (await f.materials.stage(true))!, selected = (await f.selections.get(material.selectionId))!;
    const parent = join(f.directory, `${material.selectionId}-files`, file.attachmentId);
    await rm(parent, { recursive: true }); await symlink(f.assets, parent);
    await expect(f.materials.validatePrepared({ personalized: true, initialResources: [{ kind: "selection", selectionId: material.selectionId }] })).rejects.toThrow(/changed|unavailable/);
    expect(await readFile(outside, "utf8")).toBe("real saved photo"); expect(selected.paths).toHaveLength(1);
  });

  it("cleans partial copies on an RCC refusal without consuming the profile assets", async () => {
    let writes = 0;
    const f = await fixture({}, { checkWrite: async () => { if (++writes === 3) throw new Error("Current RCC storage unavailable"); } });
    const first = await f.add("one.wav", Buffer.from("first personal source")), second = await f.add("two.png", Buffer.from("second personal source"));
    await expect(f.materials.stage(true)).rejects.toThrow("RCC storage");
    expect(await f.selections.list()).toEqual([]); expect(await readdir(f.directory)).toEqual([]);
    expect(await readFile(first.path, "utf8")).toBe("first personal source"); expect(await readFile(second.path, "utf8")).toBe("second personal source");
  });
});
