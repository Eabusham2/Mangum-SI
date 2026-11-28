import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { access, mkdir, mkdtemp, readFile, readdir, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join, resolve } from "node:path";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { ArtifactIndexStore } from "../src/main/artifactIndexStore";
import { BrainActivityLedger } from "../src/main/brainActivityLedger";
import { BrainRepository } from "../src/main/brainRepository";
import { BrainService } from "../src/main/brainService";
import type { BrainStorageOperationHooks } from "../src/main/brainStorageOperations";
import { ConversationLedger } from "../src/main/conversationLedger";
import { calculateDiskSpaceReport } from "../src/main/diskSpace";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import { readSavedMiniConnectedCheckpoint } from "../src/main/miniConnectedRuntimePlan";
import { classifyLocalMiniConnectedPause, requirePortableMiniConnectedPause } from "../src/main/miniConnectedHistoricalExecution";
import { UnlearningSourceFenceStore } from "../src/main/unlearningSourceFenceStore";
import { DEFAULT_CONFIG } from "../src/shared/types";

const python = process.env.OMNI_MINI_RCC_PYTHON;
const id = "saved-connected-mini", when = "2026-01-01T00:00:00.000Z";
const sha = (value: Buffer | string) => createHash("sha256").update(value).digest("hex");
const thumbnail = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aF1sAAAAASUVORK5CYII=", "base64");
const artifact = { id: sha("recovery-thumbnail"), relativePath: "artifacts/thumbnail.png", mimeType: "image/png", modality: "image" as const,
  sha256: sha(thumbnail), bytes: thumbnail.length, createdAt: when };

it("admits only an exact consumed read-only tool receipt to a local paused Mini recovery", () => {
  const turnId = "original-turn", actionId = "a".repeat(32), toolId = "utility.calculate", action = "evaluate";
  const format = "omni-chat-tool-observation-v1", executionId = "real-execution", actionEventId = "real-action-event";
  const payloadSha256 = sha("exact saved observation payload");
  const observationId = sha([format, id, turnId, actionId, actionEventId, executionId, toolId, action, when, payloadSha256].join("\0"));
  const receipt = { format, brainId: id, turnId, neuralActionId: actionId, actionEventId, executionId,
    toolId, action, completedAt: when, payloadSha256, observationId };
  const typedMap = (data: Record<string, unknown>) => ({ kind: "map", entries: Object.entries(data) });
  const fixture = (used: boolean) => {
    const proposal = { kind: "tool", actionId, toolId, action };
    const bindings = { kind: "list", items: [typedMap({ ...receipt, generationStep: 2, tokenOffset: 2, nativeDecodingUsed: used })] };
    return { phase: "single-pass", binding: {}, worker: { brainId: id, turnId, imaginationGrant: "off",
      actions: [proposal], inbox: { format: "omni-chat-observation-frontier", version: 2,
        brainId: id, turnId, expected: { [actionId]: [toolId, action] }, seen: [observationId],
        receipts: { [observationId]: { ...receipt } }, awaiting: [] as string[], pending: [] as unknown[], waitSeconds: 30 } },
      payload: typedMap({ context: typedMap({ normalized_tools: { kind: "list", items: [typedMap({ id: toolId, grant: "auto",
        actions: { kind: "list", items: [action] } })] } }), cursor: { kind: "generation", fields: typedMap({ metadata: typedMap({
        last_generation_tool_observations: bindings, last_generation_observations: bindings,
        last_generation_sensory_observations: { kind: "list", items: [] }
      }) }) }, continuation: typedMap({ phase: "single-pass",
        ledger: typedMap({ turnId, actions: typedMap({ original: typedMap(proposal) }) }),
        activity: typedMap({ cue: null, decisionIndex: 0 }), initialActions: { kind: "list", items: [] }
      }) }) };
  };
  const good = fixture(true);
  expect(classifyLocalMiniConnectedPause(good, id, turnId)).toBe("settled-readonly");
  expect(requirePortableMiniConnectedPause(good)).toBe("settled-readonly");
  expect(() => classifyLocalMiniConnectedPause(fixture(false), id, turnId)).toThrow(/tool activity/i);
  const pending = fixture(true); pending.worker.inbox.awaiting.push(actionId);
  expect(() => classifyLocalMiniConnectedPause(pending, id, turnId)).toThrow(/tool activity/i);
  const badHash = fixture(true); badHash.worker.inbox.receipts[observationId]!.payloadSha256 = sha("different");
  expect(() => classifyLocalMiniConnectedPause(badHash, id, turnId)).toThrow(/tool activity/i);
  const sideEffect = fixture(true); sideEffect.worker.actions[0]!.toolId = "system.shell";
  expect(() => classifyLocalMiniConnectedPause(sideEffect, id, turnId)).toThrow(/tool activity/i);
});

describe.skipIf(!python)("connected Mini desktop Recovery Point producer", () => {
  let root: string, storage: string, repo: BrainRepository, service: BrainService;
  const instanceStatus = vi.fn(async (brainId: string) => ({ brainId, learnedRuntimeResident: false }));
  const request = vi.fn(async () => { throw new Error("A cold Recovery Point may not start or load a neural owner."); });
  beforeAll(async () => {
    root = await realpath(await mkdtemp(join(tmpdir(), "mini-connected-recovery-point-")));
    const env: NodeJS.ProcessEnv = { ...process.env, OMNI_HOME: root, OMNI_SHARED_RESOURCE_LEDGER: join(root, "fixture-quota.sqlite3"),
      OMNI_UNLEARNING_SOURCE_FENCE_ROOT: join(root, "private-fences"), OMP_NUM_THREADS: "1", OPENBLAS_NUM_THREADS: "1",
      PYTHONPATH: [process.cwd(), join(process.cwd(), "engine"), ...(process.env.PYTHONPATH ?? "").split(delimiter).filter(Boolean).map(path => resolve(path))].join(delimiter) };
    for (const key of ["OMNI_MEMORY_OWNER_SCOPE", "OMNI_MEMORY_BRAIN_OWNER_ID", "OMNI_MEMORY_BRAIN_WORKER_PID", "OMNI_MEMORY_OWNER_SESSION", "OMNI_MEMORY_OWNER_PID"]) delete env[key];
    await promisify(execFile)(python!, ["-B", "tests/fixtures/miniConnectedRuntimePlanBridge.py", root], { env, timeout: 50_000 });
    storage = join(root, id);
    const nativeArchitecture = JSON.parse(await readFile(join(storage, "engine", "mini-connected-sources", "mini-connected-sources.json"), "utf8"));
    const name = "Actual joined Mini", data = JSON.stringify({ schemaVersion: 1, releaseFormat: "stable-1.0", id, name,
      createdAt: when, updatedAt: when, readiness: { state: "ready", startedAt: when, completedAt: when },
      lineage: { rootId: id, generation: 0 }, config: { ...DEFAULT_CONFIG, name, architectureChoice: "mini", nativeArchitecture,
        workingMemorySlots: 256, contextWindowTokens: 256 } });
    await writeFile(join(storage, "brain.json"), data);
    await writeFile(join(storage, "origin.json"), data);
    await writeFile(join(storage, "full-merge.json"), "outer provenance is not a Recovery Point payload");
    const artifacts = join(storage, "engine", "artifacts"); await mkdir(artifacts);
    await writeFile(join(artifacts, "thumbnail.png"), thumbnail);
    await ArtifactIndexStore.replace(artifacts, id, [artifact]);
    const conversation = await ConversationLedger.open(storage, id), activity = await BrainActivityLedger.open(storage, id);
    try {
      conversation.append([{ kind: "message", value: { id: "host-turn", role: "human", content: "real host row", createdAt: when } }]);
      activity.appendJournals([{ id: "host-activity", kind: "system", summary: "real host activity", createdAt: when }]);
    } finally { conversation.close(); activity.close(); }
    repo = new BrainRepository(root);
    service = new BrainService(repo, { claimForeground: async () => undefined, instanceStatus, request } as unknown as EngineSupervisor);
  }, 60_000);
  afterAll(async () => { if (root) await rm(root, { recursive: true, force: true }); });

  const hooks = (controller = new AbortController()): BrainStorageOperationHooks => ({ signal: controller.signal,
    checkpoint: async () => { controller.signal.throwIfAborted(); }, checkDisk: async (_path, bytes) => calculateDiskSpaceReport({
      diskTotalBytes: 64 * 1024 ** 3, diskFreeBytes: 32 * 1024 ** 3, components: { operationWriteBytes: bytes } }) });

  it("publishes the exact cold native generation and host ledgers through ordinary Recovery Point", async () => {
    const prior = await readSavedMiniConnectedCheckpoint(storage, id), live = await readFile(join(storage, "engine", "brain.json"));
    const outer = await readFile(join(storage, "origin.json")), merge = await readFile(join(storage, "full-merge.json"));
    const point = await service.createRecoveryPoint(id, "Joined state", "save-actual-joined", hooks());
    const base = join(storage, "snapshots", point.id), native = join(base, "mini-connected", id);
    const meta = JSON.parse(await readFile(`${base}.meta.json`, "utf8")), document = await readFile(`${base}.json`);
    expect(point).toMatchObject({ label: "Joined state", brainId: id, checksum: sha(document), durableState: {
      conversationLedger: true, activityLedger: true, neuralConversationLedger: true, artifactIndex: true } });
    expect(meta.connectedMini).toEqual({ version: 1, metadataSha256: prior.metadataSha256, architectureSha256: prior.connectedMini.architectureSha256 });
    expect(meta.engineChecksum).toBe(sha(meta.checkpointComponentSha256.join(":")));
    expect(meta.checkpointComponentSha256[0]).toBe(sha(live));
    expect(meta.savedContinuation.componentPaths).toContain(`mini-connected/${id}/engine/${prior.connectedMini.selectedLinkBank.path}`);
    expect(await readSavedMiniConnectedCheckpoint(native, id)).toEqual(prior);
    expect(await readFile(join(native, "engine", artifact.relativePath))).toEqual(thumbnail);
    expect(await ArtifactIndexStore.readCommitted(join(native, "engine", "artifacts"), id, artifact.id)).toMatchObject({ artifact });
    expect(JSON.parse(document.toString("utf8"))).toMatchObject({ config: { nativeArchitecture: { formatVersion: 9, sha256: prior.connectedMini.architectureSha256 } },
      conversation: { messageCount: 1 }, provenance: { originKind: "merged-native" } });
    await expect(access(join(base, "engine", "brain.json"))).rejects.toMatchObject({ code: "ENOENT" });
    await expect(access(join(base, "origin.json"))).rejects.toMatchObject({ code: "ENOENT" });
    expect(await readFile(join(storage, "engine", "brain.json"))).toEqual(live);
    expect(await readFile(join(storage, "origin.json"))).toEqual(outer);
    expect(await readFile(join(storage, "full-merge.json"))).toEqual(merge);
    expect(instanceStatus).toHaveBeenCalledTimes(2);
    expect(request).not.toHaveBeenCalled();
    await expect(repo.listSnapshots(id)).resolves.toEqual([expect.objectContaining({ id: point.id, label: point.label })]);
    await expect(repo.exportBundle(id, join(root, "still-unsupported.omni"))).rejects.toThrow(/Mini native runtime is not available/i);
  }, 60_000);

  it("does not publish or disturb previous snapshots when native staging is cancelled", async () => {
    const directory = join(storage, "snapshots"); await repo.listSnapshots(id);
    const before = (await readdir(directory)).sort(), controller = new AbortController(), operation = hooks(controller);
    await expect(service.createRecoveryPoint(id, "Cancelled fitted save", "cancel-connected-recovery", {
      ...operation, checkDisk: async (path, bytes) => {
        controller.abort(new Error("cancel during native Recovery Point staging"));
        return operation.checkDisk(path, bytes);
      }
    })).rejects.toThrow(/cancel during native Recovery Point staging/i);
    expect((await readdir(directory)).sort()).toEqual(before);
    expect(request).not.toHaveBeenCalled();
  }, 60_000);

  it("blocks publication when a retained parent awaits its current forgetting cleanup", async () => {
    const directory = join(storage, "snapshots"); await repo.listSnapshots(id);
    const before = (await readdir(directory)).sort(), fence = new UnlearningSourceFenceStore(join(root, "new-parent-fence"));
    await fence.begin("left-mini", "exact-retained-parent-cleanup");
    repo.setUnlearningSourceFenceStore(fence);
    await expect(service.createRecoveryPoint(id, "Not a stale snapshot", "save-after-forgetting", hooks()))
      .rejects.toThrow(/predates current forgetting cleanup/i);
    expect((await readdir(directory)).sort()).toEqual(before);
    expect(request).not.toHaveBeenCalled();
  }, 60_000);
});
