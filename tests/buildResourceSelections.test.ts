import { EventEmitter } from "node:events";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BuildResourceSelectionStore } from "../src/main/buildResourceSelections";
import { BrainService, RuntimeJobManager } from "../src/main/brainService";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import type { DatasetManifest } from "../src/shared/types";

describe("initial Build resource persistence", () => {
  const roots: string[] = [];

  afterEach(async () => {
    await Promise.all(roots.splice(0).map((root) => rm(root, { recursive: true, force: true })));
  });

  it("restores renderer-safe selections and persists the brain/job/manifest lifecycle", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-build-selection-"));
    roots.push(root);
    const source = join(root, "dataset");
    await mkdir(source);
    const index = join(root, "state", "pending-build-resources.json");
    const createdAt = new Date().toISOString();
    const first = new BuildResourceSelectionStore(index);
    await first.put({
      id: "selection-a",
      kind: "folder",
      label: "dataset",
      itemCount: 1,
      paths: [source],
      createdAt,
      updatedAt: createdAt,
      state: "selected"
    });

    const afterRendererReload = new BuildResourceSelectionStore(index);
    await expect(afterRendererReload.list()).resolves.toEqual([
      {
        id: "selection-a",
        kind: "folder",
        label: "dataset",
        itemCount: 1
      }
    ]);
    expect(JSON.stringify(await afterRendererReload.list())).not.toContain(source);

    await afterRendererReload.claim("selection-a", "brain-a");
    await afterRendererReload.attachRuntimeJob("selection-a", "job-a");
    await afterRendererReload.commitManifest("selection-a", "manifest-a");
    await afterRendererReload.complete("selection-a");

    const afterMainRestart = new BuildResourceSelectionStore(index);
    await expect(afterMainRestart.list()).resolves.toEqual([
      { id: "selection-a", kind: "folder", label: "dataset", itemCount: 1 }
    ]);
    await expect(afterMainRestart.listTasks("brain-a")).resolves.toMatchObject([
      {
        id: "selection-a",
        brainId: "brain-a",
        runtimeJobId: "job-a",
        manifestId: "manifest-a",
        state: "complete",
        paths: [source]
      }
    ]);
  });

  it("preserves retry material while clearing failed process-local job ownership", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-build-selection-retry-"));
    roots.push(root);
    const source = join(root, "validation.parquet");
    const index = join(root, "state", "pending-build-resources.json");
    const createdAt = new Date().toISOString();
    const store = new BuildResourceSelectionStore(index);
    await store.put({
      id: "selection-retry",
      kind: "files",
      label: "validation.parquet",
      itemCount: 1,
      paths: [source],
      createdAt,
      updatedAt: createdAt,
      state: "selected"
    });
    await store.claim("selection-retry", "brain-a");
    await store.commitManifest("selection-retry", "manifest-a");
    await store.attachRuntimeJob("selection-retry", "stale-job");

    await store.releaseForRetry("selection-retry", "brain-a");

    const restarted = new BuildResourceSelectionStore(index);
    await expect(restarted.get("selection-retry")).resolves.toMatchObject({
      state: "retryable",
      brainId: "brain-a",
      manifestId: "manifest-a",
      paths: [source]
    });
    expect((await restarted.get("selection-retry"))?.runtimeJobId).toBeUndefined();
    await restarted.attachRuntimeJob("selection-retry", "replacement-job");
    await expect(restarted.get("selection-retry")).resolves.toMatchObject({
      state: "training",
      runtimeJobId: "replacement-job",
      manifestId: "manifest-a"
    });
  });

  it("keeps phone selections outside the ordinary picker and Learn across Main restart", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-phone-build-selection-"));
    roots.push(root);
    const dir = join(root, ".mobile-build-material"), id = "mobile-build-selected";
    const index = join(root, "state.json"), paths = [join(dir, id, "notes.txt")];
    const createdAt = new Date().toISOString();
    const store = new BuildResourceSelectionStore(index, dir);
    await store.put({ id, kind: "files", label: "notes.txt", itemCount: 1, bytes: 9, paths, mobileDeviceId: "phone-a",
      createdAt, updatedAt: createdAt, state: "selected" });
    const restored = new BuildResourceSelectionStore(index, dir);
    await expect(restored.list()).resolves.toEqual([]);
    await expect(restored.listMobileSelections("phone-a")).resolves.toEqual([{ id, name: "notes.txt", bytes: 9 }]);
    await expect(restored.listMobileSelections("phone-b")).resolves.toEqual([]);
    await expect(restored.isMobileSelection(id)).resolves.toBe(true);
    await expect(restored.claimForLearning(id, "other-brain", "learn-job")).rejects.toThrow(/mobile/i);
    await expect(restored.deleteSelected(id, "phone-b")).rejects.toThrow(/mobile/i);
    await expect(restored.get(id)).resolves.toMatchObject({ mobileDeviceId: "phone-a", state: "selected" });
    await restored.claim(id, "original-build");
    await expect(restored.claim(id, "other-build")).rejects.toThrow(/another brain/i);
    await expect(restored.listMobileSelections("phone-a")).resolves.toEqual([]);
    await expect(restored.deleteSelected(id, "phone-a")).rejects.toThrow(/owns this material/);
    await restored.commitManifest(id, "original-dataset");
    await restored.complete(id);
    await expect(new BuildResourceSelectionStore(index, dir).get(id)).resolves.toMatchObject({
      state: "complete", brainId: "original-build", manifestId: "original-dataset", paths
    });
  });

  it("shares source bytes through independent durable consumer references without changing a failed original owner", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-shared-build-selection-"));
    roots.push(root);
    const index = join(root, "pending.json"), now = new Date().toISOString();
    const original = { id: "shared-source", kind: "files" as const, label: "Shared source", itemCount: 1,
      paths: [join(root, "source.txt")], createdAt: now, updatedAt: now,
      state: "retryable" as const, brainId: "failed-original", manifestId: "original-cursor" };
    const store = new BuildResourceSelectionStore(index);
    await store.put(original);

    const [first, same] = await Promise.all([store.claim(original.id, "new-build"), store.claim(original.id, "new-build")]);
    expect(first.id).toBe(same.id);
    expect(first.id).not.toBe(original.id);
    expect(first).toMatchObject({ sourceId: original.id, brainId: "new-build", state: "preparing", paths: original.paths });
    expect(first.manifestId).toBeUndefined();
    expect(first.runtimeJobId).toBeUndefined();
    await store.commitManifest(first.id, "new-cursor");
    await store.attachRuntimeJob(first.id, "new-job");
    await store.releaseForRetry(first.id, "new-build");

    const restarted = new BuildResourceSelectionStore(index);
    expect(await restarted.claim(original.id, "new-build")).toMatchObject({ id: first.id, state: "retryable", manifestId: "new-cursor" });
    expect((await restarted.get(first.id))?.runtimeJobId).toBeUndefined();
    expect(await restarted.claim(original.id, "failed-original")).toEqual(original);
    await expect(restarted.releaseForRetry(original.id, "new-build")).rejects.toThrow(/another brain/i);
    await expect(restarted.delete(original.id)).rejects.toThrow(/consumer|reference/i);
    await restarted.complete(first.id);
    expect(await restarted.get(original.id)).toEqual(original);
    expect(await restarted.list()).toEqual([{ id: original.id, kind: "files", label: "Shared source", itemCount: 1 }]);
    expect(JSON.stringify(await restarted.list())).not.toContain("sourceId");
    expect((await restarted.listTasks("new-build")).map(item => item.id)).toEqual([first.id]);
  });

  it("gives each Learn task its own cursor and only releases that task's provisional reference", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-shared-learning-selection-"));
    roots.push(root);
    const store = new BuildResourceSelectionStore(join(root, "pending.json")), now = new Date().toISOString();
    await store.put({ id: "material", kind: "files", label: "Material", itemCount: 1, paths: [join(root, "material.txt")],
      createdAt: now, updatedAt: now, state: "selected" });
    const build = await store.claim("material", "brain");
    await store.commitManifest(build.id, "build-cursor");
    const first = await store.claimForLearning("material", "brain", "learn-first");
    const second = await store.claimForLearning("material", "brain", "learn-second");
    expect(new Set([build.id, first.id, second.id]).size).toBe(3);
    expect(first.manifestId).toBeUndefined(); expect(second.manifestId).toBeUndefined();
    await store.commitManifest(first.id, "learn-cursor");
    await store.complete(first.id);
    expect(await store.claimForLearning("material", "brain", "learn-first")).toMatchObject({ id: first.id, state: "complete", manifestId: "learn-cursor" });
    await store.releaseLearningClaim(second.id, "brain", "learn-second");
    expect(await store.get(second.id)).toBeUndefined();
    expect(await store.claimForLearning("material", "brain", "learn-second")).toMatchObject({ id: second.id, state: "preparing" });
    expect(await store.get(build.id)).toMatchObject({ manifestId: "build-cursor", state: "training" });
    await expect(store.commitManifest(first.id, "replacement-cursor")).rejects.toThrow(/manifest/i);
    expect(await store.get(first.id)).toMatchObject({ manifestId: "learn-cursor", state: "complete" });
  });

  it("never shares private personalized selections or their ownership with Learn", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-private-build-selection-"));
    roots.push(root);
    const index = join(root, "pending.json"), store = new BuildResourceSelectionStore(index), now = new Date().toISOString();
    const id = "personalized-22222222-2222-4222-8222-222222222222";
    await store.put({ id, kind: "files", label: "Private profile", itemCount: 1, paths: [join(root, "private.txt")],
      createdAt: now, updatedAt: now, state: "selected" });
    expect(await store.list()).toEqual([]);
    await expect(store.claimForLearning(id, "brain-b", "learn-private")).rejects.toThrow(/private|personalized/i);
    await store.claim(id, "brain-a");
    await expect(new BuildResourceSelectionStore(index).claim(id, "brain-b")).rejects.toThrow(/another brain/i);
    expect(await store.get(id)).toMatchObject({ brainId: "brain-a", state: "preparing" });
  });

  it("keeps a source with another consumer even when its first provisional Learn admission is rolled back", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-shared-provisional-selection-"));
    roots.push(root);
    const index = join(root, "pending.json"), store = new BuildResourceSelectionStore(index), now = new Date().toISOString();
    await store.put({ id: "provisional-source", kind: "files", label: "Reading", itemCount: 1, paths: [join(root, "reading.txt")],
      createdAt: now, updatedAt: now, state: "selected" });
    const first = await store.claimForLearning("provisional-source", "brain-a", "learn-a");
    const second = await store.claimForLearning("provisional-source", "brain-b", "learn-b");
    await store.releaseLearningClaim(first.id, "brain-a", "learn-a");
    expect(await store.get("provisional-source")).toMatchObject({ state: "selected" });
    await expect(store.deleteSelected("provisional-source")).rejects.toThrow(/already owns/i);
    const restarted = new BuildResourceSelectionStore(index);
    expect(await restarted.get(second.id)).toMatchObject({ sourceId: "provisional-source", brainId: "brain-b", learningTaskId: "learn-b" });
    await restarted.releaseLearningClaim(second.id, "brain-b", "learn-b");
    expect(await restarted.deleteSelected("provisional-source")).toMatchObject({ id: "provisional-source" });
  });

  it("returns an observable job before hashing and transitions into training only after commit", async () => {
    let releaseManifest = (): void => undefined;
    const manifestReady = new Promise<void>((resolve) => {
      releaseManifest = resolve;
    });
    const manifest: DatasetManifest = {
      schemaVersion: 1,
      id: "manifest-a",
      brainId: "brain-a",
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      roots: ["/dataset"],
      entryFile: "entries.ndjson",
      discoveredFiles: 3,
      discoveredBytes: 12_345,
      manifestHash: "a".repeat(64)
    };
    const order: string[] = [];
    const service = {
      previewDataset: vi.fn(async (
        _brainId: string,
        _paths: string[],
        options: { onProgress?: (value: Record<string, unknown>) => void }
      ) => {
        options.onProgress?.({
          phase: "hashing",
          discoveredFiles: 1,
          discoveredBytes: 12_345,
          hashedFiles: 0,
          hashedBytes: 8_192,
          currentFile: "dataset/first.parquet",
          currentFileBytes: 12_345,
          currentFileHashedBytes: 8_192
        });
        order.push("hashing");
        await manifestReady;
        order.push("manifest");
        return manifest;
      }),
      ingestManifest: vi.fn(async () => {
        order.push("training");
        return {
          manifest,
          coverage: {
            schemaVersion: 1,
            manifestId: manifest.id,
            discoveredFiles: 3,
            processedFiles: 3,
            rejectedFiles: 0,
            discoveredRecords: 7,
            processedRecords: 7,
            rejectedRecords: 0,
            discoveredBytes: 12_345,
            processedBytes: 12_345,
            shards: 1,
            modalityCounts: { parquet: 7 },
            errors: [],
            complete: true,
            updatedAt: new Date().toISOString()
          },
          results: [],
          paused: false
        };
      })
    } as unknown as BrainService;
    const engine = Object.assign(new EventEmitter(), {
      interruptAndRestart: vi.fn()
    }) as unknown as EngineSupervisor;
    const jobs = new RuntimeJobManager(service, engine);
    const events: string[] = [];
    jobs.on("event", ({ job }) => events.push(`${job.state}:${job.label}`));

    const job = jobs.startBuildResource(
      {
        brainId: "brain-a",
        selectionId: "selection-a",
        policy: "pretrain"
      },
      ["/dataset"],
      async (manifestId) => {
        expect(manifestId).toBe(manifest.id);
        order.push("committed");
      },
      async () => {
        order.push("complete");
      }
    );

    expect(job.kind).toBe("ingestion");
    expect(["queued", "running"]).toContain(job.state);
    try {
      await vi.waitFor(() => expect(jobs.list("brain-a")[0]?.output).toMatchObject({
        phase: "snapshot",
        preview: { hashedBytes: 8_192 }
      }));
      expect(service.ingestManifest).not.toHaveBeenCalled();
    } finally {
      releaseManifest();
    }

    await expect(jobs.wait(job.id)).resolves.toMatchObject({ state: "complete" });
    expect(order).toEqual(["hashing", "manifest", "committed", "training", "complete"]);
    expect(events.some((value) => value.includes("Hashing initial source"))).toBe(true);
  });

  it("cancels snapshot hashing cooperatively without restarting unrelated neural work", async () => {
    const service = {
      previewDataset: vi.fn((
        _brainId: string,
        _paths: string[],
        options: { signal?: AbortSignal }
      ) => new Promise<never>((_resolve, reject) => {
        const abort = () => {
          const error = new Error("cancelled");
          error.name = "AbortError";
          reject(error);
        };
        if (options.signal?.aborted) abort();
        else options.signal?.addEventListener("abort", abort, { once: true });
      })),
      ingestManifest: vi.fn()
    } as unknown as BrainService;
    const engine = Object.assign(new EventEmitter(), {
      cancelRequest: vi.fn(),
      interruptAndRestart: vi.fn()
    }) as unknown as EngineSupervisor;
    const jobs = new RuntimeJobManager(service, engine);
    const job = jobs.startBuildResource(
      { brainId: "brain-a", selectionId: "selection-a" },
      ["/dataset"]
    );

    await vi.waitFor(() => expect(service.previewDataset).toHaveBeenCalledOnce());
    await expect(jobs.cancel(job.id)).resolves.toMatchObject({ state: "cancelled" });
    expect(engine.cancelRequest).not.toHaveBeenCalled();
    expect(engine.interruptAndRestart).not.toHaveBeenCalled();
    expect(service.ingestManifest).not.toHaveBeenCalled();
  });

  it("fails closed when resumable whole-dataset learning pauses before full coverage", async () => {
    const manifest: DatasetManifest = {
      schemaVersion: 1,
      id: "manifest-paused",
      brainId: "brain-paused",
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      roots: ["/dataset"],
      entryFile: "entries.ndjson",
      discoveredFiles: 1,
      discoveredBytes: 12_345,
      manifestHash: "b".repeat(64)
    };
    const pauseReason = "Paused before /dataset/part.parquet: worker lost";
    const onCompleted = vi.fn(async () => undefined);
    const service = {
      previewDataset: vi.fn(async () => manifest),
      ingestManifest: vi.fn(async () => ({
        manifest,
        coverage: {
          complete: false,
          discoveredFiles: 1,
          processedFiles: 0
        },
        results: [],
        paused: true,
        pauseReason
      }))
    } as unknown as BrainService;
    const engine = Object.assign(new EventEmitter(), {
      interruptAndRestart: vi.fn()
    }) as unknown as EngineSupervisor;
    const jobs = new RuntimeJobManager(service, engine);

    const job = jobs.startBuildResource(
      { brainId: "brain-paused", selectionId: "selection-paused" },
      ["/dataset"],
      async () => undefined,
      onCompleted
    );

    await expect(jobs.wait(job.id)).resolves.toMatchObject({
      state: "failed",
      progress: expect.any(Number),
      error: pauseReason,
      output: { paused: true, pauseReason }
    });
    expect(jobs.list("brain-paused")[0]!.progress).toBeLessThan(1);
    expect(onCompleted).not.toHaveBeenCalled();
  });

  it.each([
    ["missing", undefined, false],
    ["ambiguous", {}, false],
    ["missing with the entire worker output", undefined, true]
  ])("fails closed when the completion receipt is %s", async (_label, coverage, missingOutput) => {
    const manifest: DatasetManifest = {
      schemaVersion: 1,
      id: "manifest-no-receipt",
      brainId: "brain-no-receipt",
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      roots: ["/dataset"],
      entryFile: "entries.ndjson",
      discoveredFiles: 1,
      discoveredBytes: 10,
      manifestHash: "c".repeat(64)
    };
    const service = {
      previewDataset: vi.fn(async () => manifest),
      ingestManifest: vi.fn(async () => missingOutput
        ? undefined
        : {
            manifest,
            ...(coverage === undefined ? {} : { coverage }),
            results: [],
            paused: false
          })
    } as unknown as BrainService;
    const jobs = new RuntimeJobManager(
      service,
      Object.assign(new EventEmitter(), {
        interruptAndRestart: vi.fn()
      }) as unknown as EngineSupervisor
    );

    const job = jobs.startBuildResource(
      { brainId: "brain-no-receipt", selectionId: "selection-no-receipt" },
      ["/dataset"]
    );

    await expect(jobs.wait(job.id)).resolves.toMatchObject({
      state: "failed",
      error: missingOutput
        ? "Dataset learning ended without a complete manifest coverage receipt."
        : "Dataset learning ended before complete manifest coverage was committed."
    });
    expect(jobs.list("brain-no-receipt")[0]!.progress).toBeLessThan(1);
  });
});
