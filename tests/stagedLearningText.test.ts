import { lstat, mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BuildResourceSelectionStore } from "../src/main/buildResourceSelections";
import { StagedLearningTextService } from "../src/main/stagedLearningText";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-learning-text-")); roots.push(root);
  const directory = join(root, "staged"), selections = new BuildResourceSelectionStore(join(root, "selections.json"));
  const resources = { admitMemory: vi.fn(async () => undefined), checkWrite: vi.fn(async () => undefined) };
  return { root, directory, selections, resources, service: new StagedLearningTextService({ directory, selections, resources }) };
}

describe("pasted material shared by initial learning and Learn (no brain)", () => {
  it("stages all text with exact UTF8 planning bytes and preserves a surrogate pair across the I/O window", async () => {
    const f = await fixture(), text = "a".repeat(65_535) + "😀" + "long source 🌱\n".repeat(25_000);
    const selected = await f.service.stage(text), stored = await f.selections.get(selected.id);
    expect(selected).toMatchObject({ kind: "files", label: "Pasted text", itemCount: 1, fileCount: 1, bytes: Buffer.byteLength(text) });
    expect(selected).not.toHaveProperty("paths");
    expect(await readFile(stored!.paths[0]!, "utf8")).toBe(text);
    expect(f.resources.admitMemory).toHaveBeenCalled();
    expect(f.resources.checkWrite).toHaveBeenCalledWith(Buffer.byteLength(text) + 4096);
    expect(await f.selections.list()).toEqual([selected]);
    await f.selections.claim(selected.id, "initial-brain");
    await expect(f.service.discard(selected.id)).rejects.toThrow(/already|initial learning/i);
    expect(await readFile(stored!.paths[0]!, "utf8")).toBe(text);
  });
  it.each(["admitMemory", "checkWrite"] as const)("refuses %s before writing source material and preserves the draft", async phase => {
    const f = await fixture(), draft = "Keep this draft 🌱";
    f.resources[phase].mockRejectedValue(new Error("RCC unavailable"));
    await expect(f.service.stage(draft)).rejects.toThrow("RCC unavailable");
    expect(await f.selections.list()).toEqual([]);
    await expect(lstat(f.directory)).rejects.toMatchObject({ code: "ENOENT" });
    expect(draft).toBe("Keep this draft 🌱");
  });
  it("detaches only its own staged file, never the user's other source", async () => {
    const f = await fixture(), original = join(f.root, "user-note.md"); await writeFile(original, "Original note");
    const selected = await f.service.stage("Detachable lesson"), stored = await f.selections.get(selected.id);
    expect(await f.service.discard(selected.id)).toBe(true);
    await expect(lstat(stored!.paths[0]!)).rejects.toMatchObject({ code: "ENOENT" });
    expect(await readFile(original, "utf8")).toBe("Original note");
    expect(await f.service.discard(selected.id)).toBe(false);
  });
  it("refuses an index entry redirected to an original source", async () => {
    const f = await fixture(), original = join(f.root, "original.txt"); await writeFile(original, "Do not delete");
    const selected = await f.service.stage("Lesson"), stored = (await f.selections.get(selected.id))!;
    await f.selections.put({ ...stored, paths: [original] });
    await expect(f.service.discard(selected.id)).rejects.toThrow(/ownership/);
    expect(await readFile(original, "utf8")).toBe("Do not delete");
  });
  it.each(["", " \n", "bad\0text", "\ud800"])("rejects invalid text without saving a source", async text => {
    const f = await fixture(); await expect(f.service.stage(text)).rejects.toThrow();
    expect(await f.selections.list()).toEqual([]);
  });
  it("rejects a linked staging directory", async () => {
    const f = await fixture(); await symlink(f.root, f.directory, "dir");
    await expect(f.service.stage("No linked writes")).rejects.toThrow(/app-owned/);
    expect(await f.selections.list()).toEqual([]);
  });
});
