import { createHash } from "node:crypto";
import { mkdtemp, readFile, readdir, rm, stat, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PersonalizedBuildMaterialService } from "../src/main/personalizedBuildMaterial";
import { UserProfileService, type UserProfileResourceAdmission } from "../src/main/userProfileService";
import { BuildResourceSelectionStore } from "../src/main/buildResourceSelections";
import type { UserProfile } from "../src/shared/userProfile";
import { zipSync, strToU8 } from "fflate";
import { readAiInterfaceExports } from "../src/main/aiInterfaceExportImport";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function fixture(fields: UserProfile = { preferredName: "Private label", notes: "\n  Explicit notes 🌌\r\n[[My idea]]\n" }, resources: UserProfileResourceAdmission = {}) {
  const root = await mkdtemp(join(tmpdir(), "omni-personalized-build-")); roots.push(root);
  const profile = new UserProfileService(join(root, "profile"));
  await profile.save({ expectedRevision: 0, fields });
  const read = vi.spyOn(profile, "get"), identity = vi.spyOn(profile, "cacheIdentity");
  const selections = new BuildResourceSelectionStore(join(root, "selections.json"));
  const directory = join(root, "private-build-facts");
  const materials = new PersonalizedBuildMaterialService({ profile, selections, directory, resources });
  return { root, profile, read, identity, selections, directory, materials };
}

describe("private consented user facts as ordinary initial-learning selections (no brain execution)", () => {
  it("includes saved AI export context in build estimates and the exact learning snapshot, never on import alone", async () => {
    const f = await fixture({}), path = join(f.root, "ChatGPT.zip");
    await writeFile(path, zipSync({ "conversations.json": strToU8(JSON.stringify([{ title: "Preferences", messages: [
      { role: "user", content: "I enjoy chess." }, { role: "assistant", content: "Try some puzzles." }
    ] }])) }));
    const imported = await readAiInterfaceExports([path]);
    expect((await f.profile.get()).fields).toEqual({});
    expect(await f.materials.estimate(true)).toMatchObject({ bytes: 0 });
    await f.profile.save({ expectedRevision: 1, fields: { notes: imported.text } });
    const estimate = await f.materials.estimate(true), staged = await f.materials.stage(true);
    expect(staged).toMatchObject(estimate);
    expect(estimate.bytes).toBeGreaterThanOrEqual(Buffer.byteLength(imported.text));
    const selected = await f.selections.get(staged!.selectionId), text = await readFile(selected!.paths[0]!, "utf8");
    expect(text).toContain(imported.text);
    expect(text).toContain('### "user"'); expect(text).toContain('### "assistant"');
    expect(staged!.bytes).toBe(Buffer.byteLength(text));
    expect(await f.materials.estimate(false)).toMatchObject({ bytes: 0 });
  });
  it("does not read, stage, estimate or teach user facts when personalization is off", async () => {
    const f = await fixture();
    expect(await f.materials.estimate(false)).toMatchObject({ bytes: 0, revision: 0 });
    expect(await f.materials.stage(false)).toBeNull();
    expect(await f.materials.validatePrepared({ personalized: false, initialResources: [] })).toBeNull();
    expect(await f.materials.claim("ordinary-selection", "brain-a")).toBeNull();
    await f.materials.retire("ordinary-selection");
    expect(f.read).not.toHaveBeenCalled(); expect(f.identity).not.toHaveBeenCalled();
    expect(await readdir(f.root)).toEqual(["profile"]);
  });
  it("stages a private frozen source, with exact bytes/revision/hash and no raw facts in its descriptor", async () => {
    const f = await fixture({ fullName: "Explicit Full Name", preferredName: "Private label", birthday: "2000-02-29", gender: "Self description",
      notes: "\n  # Vault import 🌌\r\n[[Idea]]\n" });
    const estimate = await f.materials.estimate(true), staged = await f.materials.stage(true);
    expect(staged).toMatchObject(estimate);
    expect(staged?.selectionId).toMatch(/^personalized-/);
    const selected = await f.selections.get(staged!.selectionId);
    expect(selected).toMatchObject({ state: "selected", kind: "files", fileCount: 1, itemCount: 1, bytes: staged!.bytes });
    const text = await readFile(selected!.paths[0]!, "utf8");
    expect(text).toContain("Full name: Explicit Full Name\n");
    expect(text).toContain("Birthday: 2000-02-29\n"); expect(text).toContain("Gender: Self description\n");
    expect(text).toContain("\n  # Vault import 🌌\r\n[[Idea]]\n");
    expect(staged!.bytes).toBe(Buffer.byteLength(text, "utf8"));
    expect(staged!.sha256).toBe(createHash("sha256").update(text, "utf8").digest("hex"));
    expect(JSON.stringify(staged).includes("Explicit Full Name")).toBe(false);
    expect(JSON.stringify(staged).includes(f.root)).toBe(false);
    expect(await f.materials.validatePrepared({ personalized: true, initialResources: [{ kind: "selection", selectionId: staged!.selectionId }] })).toEqual(staged);
    if (process.platform !== "win32") {
      expect((await stat(f.directory)).mode & 0o777).toBe(0o700);
      for (const name of await readdir(f.directory)) expect((await stat(join(f.directory, name))).mode & 0o777).toBe(0o600);
    }
  });
  it("caches only an estimate while profile identity is unchanged, and always stages fresh facts", async () => {
    const f = await fixture(); const first = await f.materials.estimate(true);
    expect(await f.materials.estimate(true)).toEqual(first); expect(f.read).toHaveBeenCalledTimes(1);
    await f.profile.save({ expectedRevision: 1, fields: { notes: "New saved facts, not the cached preview" } });
    const staged = await f.materials.stage(true); expect(f.read).toHaveBeenCalledTimes(2);
    expect(staged!.revision).toBe(2); expect(staged!.sha256).not.toBe(first.sha256);
    const next = await f.materials.estimate(true); expect(next).toMatchObject({ revision: 2, sha256: staged!.sha256 });
    expect(f.read).toHaveBeenCalledTimes(3);
  });
  it("counts each selected source once from Main metadata, never from renderer-provided text/bytes", async () => {
    const f = await fixture(); const staged = await f.materials.stage(true), now = new Date().toISOString();
    await f.selections.put({ id: "ordinary", kind: "files", label: "Selected material", itemCount: 1, fileCount: 1,
      bytes: 1234, paths: [join(f.root, "ordinary.txt")], state: "selected", createdAt: now, updatedAt: now });
    const refs = [{ kind: "selection" as const, selectionId: "ordinary" }, { kind: "selection" as const, selectionId: staged!.selectionId }];
    expect(await f.materials.selectedSourceBytes([...refs, ...refs, { kind: "web", url: "https://example.invalid" }])).toBe(1234 + staged!.bytes);
    await expect(f.materials.validatePrepared({ personalized: true, initialResources: [refs[1]!, refs[1]!] })).rejects.toThrow(/exactly once/);
    await expect(f.materials.selectedSourceBytes([{ kind: "selection", selectionId: "untrusted-renderer-id" }])).rejects.toThrow(/Main-owned byte inventory/);
  });
  it("requires a real managed snapshot when nonempty facts are enabled, and refuses it when disabled without reading the profile", async () => {
    const f = await fixture();
    await expect(f.materials.validatePrepared({ personalized: true })).rejects.toThrow(/Main-prepared/);
    const staged = await f.materials.stage(true); f.read.mockClear(); f.identity.mockClear();
    await expect(f.materials.validatePrepared({ personalized: false, initialResources: [{ kind: "selection", selectionId: staged!.selectionId }] })).rejects.toThrow(/is off/);
    expect(f.read).not.toHaveBeenCalled(); expect(f.identity).not.toHaveBeenCalled();
  });
  it("allows enabled empty profiles without a fake lesson, but requires staging if facts become available", async () => {
    const f = await fixture({});
    expect((await f.materials.estimate(true)).bytes).toBe(0); expect(await f.materials.stage(true)).toBeNull();
    expect(await f.materials.validatePrepared({ personalized: true })).toBeNull();
    expect(await readdir(f.root)).toEqual(["profile"]);
    await f.profile.save({ expectedRevision: 1, fields: { preferredName: "Newly supplied" } });
    await expect(f.materials.validatePrepared({ personalized: true })).rejects.toThrow(/Main-prepared/);
  });
  it("claims one brain only, keeps its frozen source across profile changes/retry, and retires only after completion", async () => {
    const f = await fixture(); const staged = await f.materials.stage(true);
    const original = await f.selections.get(staged!.selectionId), path = original!.paths[0]!, text = await readFile(path, "utf8");
    expect(await f.materials.claim(staged!.selectionId, "brain-a")).toEqual(staged);
    await expect(f.materials.claim(staged!.selectionId, "brain-b")).rejects.toThrow(/changed|unavailable/);
    await expect(f.materials.validatePrepared({ personalized: true, initialResources: [{ kind: "selection", selectionId: staged!.selectionId }] })).rejects.toThrow(/changed|unavailable/);
    await f.profile.save({ expectedRevision: 1, fields: { notes: "Later profile edits are not an owned Build's retry source" } });
    await f.selections.releaseForRetry(staged!.selectionId, "brain-a");
    await expect(f.materials.retire(staged!.selectionId)).rejects.toThrow(/owns.*retry/);
    expect(await readFile(path, "utf8")).toBe(text);
    await f.selections.put({ ...original!, state: "complete", brainId: "brain-a", manifestId: "manifest-a" });
    await f.materials.retire(staged!.selectionId); await f.materials.retire(staged!.selectionId);
    expect(await f.selections.get(staged!.selectionId)).toBeUndefined();
    expect(await readdir(f.directory)).toEqual([]);
  });
  it("rejects changed or redirected private snapshot bytes before they can become another learning source", async () => {
    const f = await fixture(); const staged = await f.materials.stage(true), selection = await f.selections.get(staged!.selectionId);
    await writeFile(selection!.paths[0]!, "tampered personal source");
    await expect(f.materials.validatePrepared({ personalized: true, initialResources: [{ kind: "selection", selectionId: staged!.selectionId }] })).rejects.toThrow(/changed|unavailable/);
    await f.materials.retire(staged!.selectionId);
  });
  it.skipIf(process.platform === "win32")("does not follow a private facts path redirected to another file", async () => {
    const f = await fixture(); const staged = await f.materials.stage(true), selection = await f.selections.get(staged!.selectionId);
    const outside = join(f.root, "outside.txt"); await writeFile(outside, "Do not read this outside content");
    await rm(selection!.paths[0]!); await symlink(outside, selection!.paths[0]!);
    await expect(f.materials.validatePrepared({ personalized: true, initialResources: [{ kind: "selection", selectionId: staged!.selectionId }] })).rejects.toThrow(/changed|unavailable/);
    expect(await readFile(outside, "utf8")).toBe("Do not read this outside content");
  });
  it("does not create a snapshot or initial selection when resources refuse private staging", async () => {
    const f = await fixture(undefined, { checkWrite: async () => { throw new Error("Current storage resources are unavailable."); } });
    await expect(f.materials.stage(true)).rejects.toThrow(/storage resources/);
    expect(await f.selections.list()).toEqual([]); expect(await readdir(f.root)).toEqual(["profile"]);
    expect((await f.profile.get()).fields.notes).toContain("Explicit notes");
  });
});
