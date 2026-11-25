import { randomUUID } from "node:crypto";
import { mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { BrainCloneCustody } from "../src/main/brainCloneCustody";
import { BrainRepository, type BrainPluginPortabilityHooks } from "../src/main/brainRepository";

// These are custody/SQLite metadata fixtures, not created neural brains. No
// worker, model, inference, learning or engine operation is imported or run.
describe("repository incomplete-copy startup boundary", () => {
  let root: string;
  beforeEach(async () => { root = await mkdtemp(join(tmpdir(), "omni-copy-startup-")); });
  afterEach(async () => { vi.restoreAllMocks(); await rm(root, { recursive: true, force: true }); });

  it("recovers abandoned owned data at initialize and retires installation-private state once hooks exist", async () => {
    const target = randomUUID(), stalePid = 2_147_483_000;
    await new BrainCloneCustody(root, { ownerPid: stalePid }).begin("synthetic-source", target, "duplicate");
    await writeFile(join(root, target, "brain.json"), '{"fixture":"not a neural model"}');
    vi.spyOn(process, "kill").mockImplementation((pid, signal) => {
      expect(pid).toBe(stalePid); expect(signal).toBe(0);
      throw Object.assign(new Error("fixture owner exited"), { code: "ESRCH" });
    });
    const repository = new BrainRepository(root);
    await repository.initialize();
    expect(await readdir(root)).not.toContain(target);
    expect((await readdir(join(root, ".clone-operations"))).some(name => name.endsWith(".json"))).toBe(true);
    const removeBrain = vi.fn(async () => undefined);
    repository.configurePluginPortability({ removeBrain } as unknown as BrainPluginPortabilityHooks);
    await repository.recoverIncompleteClones();
    expect(removeBrain).toHaveBeenCalledExactlyOnceWith(target);
    expect(await readdir(join(root, ".clone-operations"))).toEqual([]);
  });

  it("refuses to expose a live partial copy through direct get or Home list", async () => {
    const target = randomUUID();
    await new BrainCloneCustody(root).begin("synthetic-source", target, "duplicate");
    await writeFile(join(root, target, "brain.json"), '{"fixture":"must not hydrate"}');
    const repository = new BrainRepository(root);
    await expect(repository.get(target)).rejects.toThrow("still being completed");
    expect(await repository.list()).toEqual([]);
    expect(await readFile(join(root, target, "brain.json"), "utf8")).toContain("must not hydrate");
  });

  it("runs the saved-data authority gate before probing pending-copy storage", async () => {
    const target = randomUUID();
    const repository = new BrainRepository(join(root, "uncreated"), undefined, {
      beforeSavedDataAccess: () => { throw new Error("saved-data access held"); }
    });
    await expect(repository.get(target)).rejects.toThrow("saved-data access held");
    expect(await readdir(root)).toEqual([]);
  });
});
