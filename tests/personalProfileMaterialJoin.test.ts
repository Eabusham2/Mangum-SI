/** Real private file/profile/material stores; no user source, neural owner or training. */
import { mkdtemp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { UserProfileAttachmentStore } from "../src/main/userProfileAttachments";
import { UserProfileService } from "../src/main/userProfileService";
import { UserProfileResources } from "../src/main/userProfileResources";
import { PersonalizedBuildMaterialService } from "../src/main/personalizedBuildMaterial";
import { BuildResourceSelectionStore } from "../src/main/buildResourceSelections";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-personal-material-join-")); roots.push(root);
  const source = join(root, "My material"); await mkdir(source); await mkdir(join(source, "Photos"));
  const original = new Map([["bio.md", Buffer.from("I enjoy hiking.\n")], ["Photos/family.png", Buffer.from([137, 80, 78, 71, 13, 10, 26, 10, 0, 2, 7])]]);
  for (const [path, bytes] of original) await writeFile(join(source, path), bytes);
  const resources = new UserProfileResources(async () => undefined, async () => undefined);
  const profileDirectory = join(root, "private-profile"), attachments = new UserProfileAttachmentStore(profileDirectory, resources);
  const profile = new UserProfileService(profileDirectory, () => new Date("2030-01-01T00:00:00Z"), resources, attachments);
  const selections = new BuildResourceSelectionStore(join(root, "selected.json"));
  const materials = new PersonalizedBuildMaterialService({ profile, selections, directory: join(root, "build-material"), resources });
  return { root, source, original, attachments, profile, selections, materials };
}

describe("personal file/folder profile to ordinary learning material", () => {
  it("stages without saving, then includes exact copied media bytes in a personalized Build source", async () => {
    const f = await fixture(), chosen = await f.attachments.stage([f.source], "folders");
    expect((await f.profile.get()).attachments).toBeUndefined();
    expect(await f.materials.estimate(true)).toMatchObject({ bytes: 0 });
    const saved = await f.profile.save({ expectedRevision: 0, fields: { preferredName: "Friend" }, attachmentIds: chosen.attachments.map(item => item.id) });
    expect(saved.attachments).toMatchObject([{ name: "My material", kind: "folder", fileCount: 2 }]);
    expect(JSON.stringify(saved)).not.toContain(f.root); // no original/private paths cross the settings bridge
    const estimate = await f.materials.estimate(true), staged = (await f.materials.stage(true))!;
    expect(staged.bytes).toBe(estimate.bytes); expect(staged.sha256).toBe(estimate.sha256);
    expect(estimate.bytes).toBeGreaterThan([...f.original.values()].reduce((sum, bytes) => sum + bytes.length, 0));
    const source = await f.materials.verifiedSource(staged.selectionId);
    expect(source.paths).toHaveLength(3); // actual text source plus two actual raw files
    for (const [name, bytes] of f.original) {
      const copied = source.paths.find(path => path.endsWith(name))!;
      expect(copied).toBeTruthy(); expect(await readFile(copied)).toEqual(bytes);
      expect(await readFile(join(f.source, name))).toEqual(bytes);
    }
    expect(await f.materials.estimate(false)).toMatchObject({ bytes: 0 });
    await f.profile.save({ expectedRevision: saved.revision, fields: { notes: "Updated text" } });
    expect((await f.profile.get()).attachments).toHaveLength(1); // legacy text save cannot drop saved files
    await f.profile.clear({ expectedRevision: (await f.profile.get()).revision });
    expect((await f.profile.get()).attachments).toBeUndefined();
    for (const [name, bytes] of f.original) expect(await readFile(source.paths.find(path => path.endsWith(name))!)).toEqual(bytes); // Build snapshot survives profile cleanup
  });

  it("supports an attachment-only profile and keeps snapshot changes separate from the source folder", async () => {
    const f = await fixture(), chosen = await f.attachments.stage([join(f.source, "bio.md")], "files");
    const saved = await f.profile.save({ expectedRevision: 0, fields: {}, attachmentIds: chosen.attachments.map(item => item.id) });
    const before = await f.materials.estimate(true);
    expect(before.bytes).toBe(f.original.get("bio.md")!.length); expect(before.revision).toBe(saved.revision);
    await writeFile(join(f.source, "bio.md"), "An edited original; no live access was granted.");
    expect((await f.materials.estimate(true)).sha256).toBe(before.sha256);
    const staged = (await f.materials.stage(true))!, source = await f.materials.verifiedSource(staged.selectionId);
    expect(source.paths).toHaveLength(1); expect(await readFile(source.paths[0]!)).toEqual(f.original.get("bio.md"));
  });
});
