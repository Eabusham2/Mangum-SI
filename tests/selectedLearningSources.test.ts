import { mkdtemp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BuildResourceSelectionStore } from "../src/main/buildResourceSelections";
import { DatasetManifestStore } from "../src/main/dataIngestion";
import { LearningCoordinator, type LearningCoordinatorOptions } from "../src/main/learningCoordinator";
import { UserQuestionService } from "../src/main/userQuestions";
import { LearningTaskStore } from "../src/main/learningTaskStore";
import { snapshotLearningWorkspace, adoptLearningWorkspace } from "../src/main/learningWorkspacePortability";
import type { DatasetManifest, TrainingCoverage } from "../src/shared/types";

const roots: string[] = [], owners: LearningCoordinator[] = [], questions: UserQuestionService[] = [];
afterEach(async () => { for (const owner of owners.splice(0)) await owner.close(); for (const item of questions.splice(0)) item.close(); for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const coverage = (manifestId: string, complete = true): TrainingCoverage => ({ schemaVersion: 1, manifestId, discoveredFiles: 1,
  processedFiles: complete ? 1 : 0, rejectedFiles: 0, discoveredRecords: 1, processedRecords: complete ? 1 : 0,
  rejectedRecords: 0, discoveredBytes: 6, processedBytes: complete ? 6 : 0, shards: 1, modalityCounts: { text: 1 }, errors: [], complete, updatedAt: new Date().toISOString() });
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-selected-learn-")); roots.push(root); await mkdir(join(root, "brain"));
  const path = join(root, "starter.txt"); await writeFile(path, "Lesson");
  const selections = new BuildResourceSelectionStore(join(root, "selections.json")), now = new Date().toISOString();
  await selections.put({ id: "starter-selection", kind: "files", label: "Downloaded material", paths: [path], itemCount: 1, bytes: 6,
    starterMaterial: { id: "tiny-stories", tier: "small" }, state: "selected", createdAt: now, updatedAt: now });
  const datasets = new DatasetManifestStore(id => join(root, id)), question = new UserQuestionService({ brainDirectory: id => join(root, id) }); questions.push(question);
  const options: LearningCoordinatorOptions = { brainDirectory: id => join(root, id), requireLoaded: vi.fn(), reserveWrite: async () => undefined,
    selectedResources: selections, questions: question, manifest: (id, manifestId) => datasets.manifest(id, manifestId),
    prepare: vi.fn((id, paths, signal) => datasets.create(id, paths, { signal })),
    ingest: vi.fn(async (_id, manifestId) => ({ coverage: coverage(manifestId), paused: false })),
    crawl: async () => { throw new Error("No network in this fixture"); } };
  const coordinator = new LearningCoordinator(options); owners.push(coordinator);
  return { root, path, selections, options, coordinator };
}
const wait = async (coordinator: LearningCoordinator, id: string, state: string) => {
  await vi.waitFor(async () => expect((await coordinator.get("brain", id)).state).toBe(state)); return coordinator.get("brain", id);
};

describe("ordinary Learn accepts staged initial material (components only)", () => {
  it("uses the same committed dataset and retains source custody across idempotent retry", async () => {
    const f = await fixture(), request = { brainId: "brain", requestId: "selected-once", inputs: [{ kind: "selection" as const, selectionId: "starter-selection" }] };
    const task = await f.coordinator.start(request);
    expect(task.state).toBe("queued"); expect(JSON.stringify(task)).not.toContain(f.path);
    await expect(f.selections.deleteSelected("starter-selection")).rejects.toThrow(/already owns|Initial learning/i);
    await expect(f.selections.claim("starter-selection", "brain")).rejects.toThrow(/Learn task/);
    const done = await wait(f.coordinator, task.id, "complete");
    expect(done.sources[0]).toMatchObject({ kind: "selection", label: "Downloaded material", state: "complete" });
    expect(f.options.prepare).toHaveBeenCalledOnce(); expect(f.options.ingest).toHaveBeenCalledOnce();
    expect(await f.selections.get("starter-selection")).toMatchObject({ state: "complete", learningTaskId: task.id, manifestId: done.sources[0]!.manifestId });
    expect((await f.coordinator.start(request)).id).toBe(task.id); expect(f.options.ingest).toHaveBeenCalledOnce();
    expect(await readFile(f.path, "utf8")).toBe("Lesson");
    await expect(f.coordinator.start({ ...request, requestId: "another-owner" })).rejects.toThrow(/already owns/);
  });
  it("reopens a paused selected source without preparing another snapshot", async () => {
    const f = await fixture(); let count = 0;
    f.options.ingest = vi.fn(async (_id, manifestId) => ({ coverage: coverage(manifestId, ++count > 1), paused: count === 1 }));
    const task = await f.coordinator.start({ brainId: "brain", inputs: [{ kind: "selection", selectionId: "starter-selection" }] });
    const paused = await wait(f.coordinator, task.id, "paused"), manifestId = paused.sources[0]!.manifestId;
    await f.coordinator.close();
    const resumed = new LearningCoordinator({ ...f.options, selectedResources: new BuildResourceSelectionStore(join(f.root, "selections.json")) }); owners.push(resumed);
    await resumed.recover("brain"); await resumed.resume("brain", task.id); const done = await wait(resumed, task.id, "complete");
    expect(done.sources[0]!.manifestId).toBe(manifestId); expect(f.options.prepare).toHaveBeenCalledOnce();
    expect((f.options.ingest as ReturnType<typeof vi.fn>).mock.calls.map(call => call[1])).toEqual([manifestId, manifestId]);
  });
  it("rejects unknown and path-forged selections without neural work", async () => {
    const f = await fixture();
    await expect(f.coordinator.start({ brainId: "brain", inputs: [{ kind: "selection", selectionId: "missing" }] })).rejects.toThrow(/no longer available/);
    await expect(f.coordinator.start({ brainId: "brain", inputs: [{ kind: "selection", selectionId: "starter-selection", paths: [f.path] }] } as never)).rejects.toThrow(/raw file paths/);
    expect(f.options.ingest).not.toHaveBeenCalled(); expect(await f.selections.list()).toHaveLength(1);
  });
  it("keeps a failed preparation owned for retry rather than dropping the selected material", async () => {
    const f = await fixture(), prepare = f.options.prepare;
    f.options.prepare = vi.fn(async () => { throw new Error("RCC paused snapshot"); });
    const task = await f.coordinator.start({ brainId: "brain", inputs: [{ kind: "selection", selectionId: "starter-selection" }] });
    await wait(f.coordinator, task.id, "failed");
    expect(await f.selections.get("starter-selection")).toMatchObject({ learningTaskId: task.id, state: "preparing" });
    f.options.prepare = prepare; await f.coordinator.resume("brain", task.id); await wait(f.coordinator, task.id, "complete");
    expect(f.options.ingest).toHaveBeenCalledOnce(); expect(await readFile(f.path, "utf8")).toBe("Lesson");
  });
  it("copies prepared selected material as an independent dataset, never a parent installation grant", async () => {
    const f = await fixture(), task = await f.coordinator.start({ brainId: "brain", inputs: [{ kind: "selection", selectionId: "starter-selection" }] });
    const done = await wait(f.coordinator, task.id, "complete"); await f.coordinator.close();
    const archive = await snapshotLearningWorkspace(join(f.root, "brain"), join(f.root, "archive"), "brain");
    const target = join(f.root, "copied"); await mkdir(target);
    await adoptLearningWorkspace(archive!, target, "copied");
    const copied = await LearningTaskStore.open(target, "copied");
    try {
      const source = copied.sources(task.id)[0]!;
      expect(source).toMatchObject({ kind: "dataset", manifestId: done.sources[0]!.manifestId });
      expect(source.spec).not.toHaveProperty("selectionId");
    } finally { copied.close(); }
    expect(await f.selections.get("starter-selection")).toMatchObject({ brainId: "brain", learningTaskId: task.id, state: "complete" });
  });
  it("refuses to export a not-yet-prepared local selection instead of losing its source bytes", async () => {
    const f = await fixture();
    f.options.prepare = vi.fn(async (_id, _paths, signal) => new Promise<DatasetManifest>((_resolve, reject) => {
      signal.addEventListener("abort", () => reject(new Error("Preparation stopped at source boundary")), { once: true });
    }));
    const task = await f.coordinator.start({ brainId: "brain", inputs: [{ kind: "selection", selectionId: "starter-selection" }] });
    await vi.waitFor(() => expect(f.options.prepare).toHaveBeenCalledOnce());
    await f.coordinator.pause("brain", task.id);
    await expect(snapshotLearningWorkspace(join(f.root, "brain"), join(f.root, "pending-archive"), "brain")).rejects.toThrow(/Prepare the selected learning material/);
    expect(await f.selections.get("starter-selection")).toMatchObject({ learningTaskId: task.id, state: "preparing" });
    expect(await readFile(f.path, "utf8")).toBe("Lesson");
  });
});
