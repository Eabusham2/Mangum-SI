/** Fake host documents/services only: no brain creation, worker, model or merge. */
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ChatWorkspaceControlService } from "../src/main/chatWorkspaceControlService";
import { assertResourceConfiguration, resourceConfigurationHash, type ResourceConfigurationGuard } from "../src/main/resourceConfigurationGuard";
import { DEFAULT_CONFIG, type BrainConfig, type BrainDocument, type BrainSummary, type WorkingMemoryPlanRequest, type WorkingMemoryResourcePlan } from "../src/shared/types";
import type { ChatMergeParent, ChatMergeReceipt, ChatResourceOperation } from "../src/shared/chatWorkspaceControls";
import type { FullMergeProgress, FullMergeStartRequest } from "../src/shared/fullMerge";
import type { HostActionOriginAuthority } from "../src/shared/hostActionAuthority";
import type { BrainRepository } from "../src/main/brainRepository";
import type { BrainService } from "../src/main/brainService";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
function deferred() { let resolve!: () => void; const promise = new Promise<void>(done => { resolve = done; }); return { promise, resolve }; }
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-chat-control-inert-")); roots.push(root);
  const docs = new Map(["one", "two", "other"].map(id => [id, { id, name: id, createdAt: "2026-10-22T00:00:00Z",
    originChecksum: `origin-${id}`, readiness: { state: "ready" }, config: { ...structuredClone(DEFAULT_CONFIG), name: id,
      contextWindowTokens: 4096, workingMemoryMode: "manual", systemRamMode: "manual", systemRamSharePercent: 50 }
  } as BrainDocument]));
  const repository = { get: vi.fn(async (id: string) => structuredClone(docs.get(id)!)),
    list: vi.fn(async () => [...docs.values()].map(value => ({ id: value.id, name: value.name, runtime: "adaptive-core" } as BrainSummary))),
    prepareConfig: vi.fn((value: BrainConfig) => structuredClone(value)) } as unknown as Pick<BrainRepository, "get" | "list" | "prepareConfig">;
  let boundary = Promise.resolve(), resourceAllowed = true, current = true;
  const applied: BrainConfig[] = [], progresses = new Map<string, FullMergeProgress>();
  const planWorkingMemory = vi.fn(async (request: WorkingMemoryPlanRequest) => ({ schemaVersion: 1, allowed: resourceAllowed,
    blockers: resourceAllowed ? [] : ["actual combined budget does not fit"], warnings: [], mode: request.mode,
    context: { selectedTokens: Number(request.requestedContextTokens ?? 8192), evidence: { contextOffloadBudgetBytes: 0 } },
    resources: { configuredMemorySpillBytes: 0, storagePoolMode: "auto", sharedStoragePoolBytes: 0 },
    offload: { residentMemoryItems: 64, estimatedSlowdownPercent: 0, benchmark: { storageBytesPerSecond: 1234 } },
    deviceResources: { budgets: [{ deviceId: "ram:system", kind: "ram" }, { deviceId: "gpu:one", kind: "gpu" }, { deviceId: "storage:one", kind: "storage" }] }
  } as unknown as WorkingMemoryResourcePlan));
  const updateConfig = vi.fn(async (id: string, config: BrainConfig, guard?: ResourceConfigurationGuard) => {
    await boundary;
    await assertResourceConfiguration(docs.get(id)!.config, guard);
    await guard?.applying?.(); await assertResourceConfiguration(docs.get(id)!.config, guard);
    applied.push(structuredClone(config)); docs.get(id)!.config = structuredClone(config); return structuredClone(docs.get(id)!);
  });
  const startFullMerge = vi.fn(async (request: FullMergeStartRequest, guard?: () => Promise<void>) => {
    await guard?.();
    const progress: FullMergeProgress = { operationId: request.operationId, targetBrainId: "inert-target", name: request.name,
      state: "complete", filesDiscovered: 0, filesCopied: 0, logicalBytes: 0, copiedBytes: 0, uniqueBlobBytes: 0,
      parents: request.parentIds.map(brainId => ({ brainId, name: brainId, generationSha256: "c".repeat(64), ancestry: [] })) };
    progresses.set(request.operationId, progress); return progress;
  });
  const fullMergeStatus = vi.fn(async (id: string) => { const value = progresses.get(id); if (!value) throw new Error("not started"); return value; });
  const service = { planWorkingMemory, updateConfig, startFullMerge, fullMergeStatus } as Pick<BrainService, "planWorkingMemory" | "updateConfig" | "startFullMerge" | "fullMergeStatus">;
  const beforeMerge = vi.fn(async () => undefined);
  const source = new AbortController();
  const authority: HostActionOriginAuthority = { revision: "current-policy", signal: source.signal,
    assertCurrent: vi.fn(async () => { if (!current) throw new Error("permission revoked"); }) };
  const controls = new ChatWorkspaceControlService(root, repository, service, beforeMerge);
  const execute = (tool: string, action: string, args: Record<string, unknown> = {}, owner = "one") => controls.execute(tool, owner, action, args, source.signal, authority);
  const review = async (patch: Record<string, unknown>) => await execute("studio.resources", "review", {
    expectedConfigSha256: resourceConfigurationHash(docs.get("one")!.config), patch
  }) as { reviewId: string; expectedConfigSha256: string; allowed: boolean; after: { contextWindowTokens: number } };
  const prepare = async () => {
    const { parents } = await execute("studio.merge", "parents") as { parents: ChatMergeParent[] };
    return execute("studio.merge", "prepare", { name: "Reviewed merge", parents: parents.slice(0, 2).map(({ name: _name, ...value }) => value) }) as Promise<ChatMergeReceipt>;
  };
  return { root, docs, repository, service, controls, execute, review, prepare, beforeMerge, authority, source, applied,
    planWorkingMemory, updateConfig, startFullMerge, fullMergeStatus, progresses,
    setBoundary: (value: Promise<void>) => { boundary = value; }, revoke: () => { current = false; },
    denyResources: () => { resourceAllowed = false; } };
}

describe("chat RAM/context controls", () => {
  it("reviews only RAM/context, keeps an unrequested exact context and sends no effect during review", async () => {
    const f = await fixture(); const review = await f.review({ systemRamSharePercent: 60 });
    expect(review.allowed).toBe(true); expect(review.after.contextWindowTokens).toBe(4096);
    expect(f.planWorkingMemory).toHaveBeenCalledWith(expect.objectContaining({ brainId: "one", requestedContextTokens: "4096" }), { brainId: "one" });
    expect(f.updateConfig).not.toHaveBeenCalled(); expect(f.startFullMerge).not.toHaveBeenCalled();
    for (const patch of [{ name: "rename" }, { storagePoolBytes: 100 }, { onlineLearning: false }, { nativeArchitecture: {} }, { deviceResources: {} }, { contextWindowTokens: 2 }]) {
      await expect(f.review(patch)).rejects.toThrow();
    }
    await expect(f.execute("studio.resources", "delete", {})).rejects.toThrow("Unknown RAM");
  });

  it("returns queued before a held writer and applies once through exact guarded settings", async () => {
    const f = await fixture(), gate = deferred(); f.setBoundary(gate.promise);
    const review = await f.review({ contextWindowTokens: 8192 });
    const operation = await f.execute("studio.resources", "apply", { reviewId: review.reviewId, expectedConfigSha256: review.expectedConfigSha256 }) as ChatResourceOperation;
    expect(operation.state).toBe("queued"); expect(f.applied).toHaveLength(0);
    expect((await f.execute("studio.resources", "apply", { reviewId: review.reviewId, expectedConfigSha256: review.expectedConfigSha256 }) as ChatResourceOperation).id).toBe(operation.id);
    gate.resolve();
    await vi.waitFor(async () => expect((await f.controls.resourceStatus("one", operation.id)).state).toBe("applied"));
    expect(f.applied).toHaveLength(1); expect(f.applied[0]!.contextWindowTokens).toBe(8192);
    expect(f.docs.get("two")!.config.contextWindowTokens).toBe(4096);
    await expect(f.controls.resourceStatus("two", operation.id)).rejects.toThrow("owner");
  });

  it.each(["settings", "permission", "cancel"])("rejects a queued change when %s changes at the safe boundary", async change => {
    const f = await fixture(), gate = deferred(); f.setBoundary(gate.promise);
    const review = await f.review({ systemRamSharePercent: 60 });
    const operation = await f.execute("studio.resources", "apply", { reviewId: review.reviewId, expectedConfigSha256: review.expectedConfigSha256 }) as ChatResourceOperation;
    if (change === "settings") f.docs.get("one")!.config.systemRamSharePercent = 70;
    else if (change === "permission") f.revoke();
    else await f.execute("studio.resources", "cancel", { operationId: operation.id });
    gate.resolve();
    await vi.waitFor(async () => expect(["failed", "cancelled"]).toContain((await f.controls.resourceStatus("one", operation.id)).state));
    expect(f.applied).toHaveLength(0);
  });

  it("does not queue blocked resources or allow storage allocation/automatic cropping through chat", async () => {
    const f = await fixture(); f.denyResources();
    expect(await f.review({ contextWindowTokens: 8192 })).toMatchObject({ allowed: false, applied: false });
    expect(f.updateConfig).not.toHaveBeenCalled();
    await expect(f.review({ workingMemoryMode: "auto", contextWindowTokens: 4096 })).rejects.toThrow("exact context");
    await expect(f.review({ ramAllocations: [{ deviceId: "storage:one", enabled: true, mode: "manual", percent: 99, autoIncrease: false }] })).rejects.toThrow("not storage");
  });

  it("preserves existing storage selections when changing one RAM device", async () => {
    const f = await fixture(); f.docs.get("one")!.config.deviceResources = { version: 1, allocations: [
      { deviceId: "storage:one", enabled: true, mode: "manual", percent: 40, autoIncrease: false }
    ], storageDirectories: ["/user-selected-existing-drive"], allowStorageSpill: true, autoIncreaseStorage: false };
    await f.review({ ramAllocations: [{ deviceId: "gpu:one", enabled: true, mode: "manual", percent: 70, autoIncrease: false }] });
    expect(f.planWorkingMemory.mock.calls[0]![0].deviceResources).toMatchObject({ storageDirectories: ["/user-selected-existing-drive"], allocations: expect.arrayContaining([
      expect.objectContaining({ deviceId: "storage:one", percent: 40 }), expect.objectContaining({ deviceId: "gpu:one", percent: 70 })
    ]) });
  });

  it("keeps a system-RAM allocation and the legacy whole-app percentage as one exact selected ceiling", async () => {
    const f = await fixture();
    const allocation = { deviceId: "ram:system", enabled: true, mode: "manual", percent: 70, autoIncrease: false };
    expect(await f.review({ ramAllocations: [allocation] })).toMatchObject({ after: { systemRamSharePercent: 70 } });
    expect(f.planWorkingMemory.mock.calls[0]![0]).toMatchObject({ systemRamMode: "manual", systemRamSharePercent: 70 });
    await expect(f.review({ systemRamSharePercent: 60, ramAllocations: [allocation] })).rejects.toThrow("disagree");
  });

  it("reports interrupted pending receipts after restart and never replays authority", async () => {
    const f = await fixture(), gate = deferred(); f.setBoundary(gate.promise);
    const review = await f.review({ contextWindowTokens: 8192 });
    const operation = await f.execute("studio.resources", "apply", { reviewId: review.reviewId, expectedConfigSha256: review.expectedConfigSha256 }) as ChatResourceOperation;
    const restarted = new ChatWorkspaceControlService(f.root, f.repository, f.service, f.beforeMerge);
    expect(await restarted.resourceStatus("one", operation.id)).toMatchObject({ state: "interrupted" });
    expect(f.applied).toHaveLength(0);
    f.source.abort(); gate.resolve(); await f.controls.close();
  });
});

describe("chat whole-brain merge confirmation", () => {
  it("prepares exact parents without starting a merge and has no model-confirm/catalog mutation action", async () => {
    const f = await fixture(), receipt = await f.prepare();
    expect(receipt.state).toBe("awaiting-human-confirmation"); expect(f.startFullMerge).not.toHaveBeenCalled();
    const review = await f.controls.mergeReview("one", receipt.id);
    expect(review.config.idleCognition).toBe(false); expect(review.config).not.toHaveProperty("nativeArchitecture");
    expect(review.config).not.toHaveProperty("deviceResources");
    for (const action of ["confirm", "start", "import", "export", "duplicate", "delete"]) await expect(f.execute("studio.merge", action)).rejects.toThrow("confirmation is a human");
    await expect(f.controls.mergeReview("other", receipt.id)).rejects.toThrow("unavailable");
  });

  it("uses the complete native merge and binds its actual receipt to the human-confirmed settings", async () => {
    const f = await fixture(), receipt = await f.prepare(), review = await f.controls.mergeReview("one", receipt.id);
    const request: FullMergeStartRequest = { operationId: review.operationId, parentIds: receipt.parentIds, name: "Human-selected name",
      config: { ...review.config, name: "Human-selected name", contextWindowTokens: 8192 }, hardwareTier: "personal",
      accessPolicy: { credentials: "none", mcp: "disabled", toolPermissions: [{ toolId: "web.search", level: "ask" }] } };
    const actual = await f.controls.confirmMerge("one", receipt.id, request);
    expect(actual.state).toBe("complete"); expect(actual.progress?.targetBrainId).toBe("inert-target");
    expect(f.beforeMerge).toHaveBeenCalledWith(request);
    expect(f.startFullMerge).toHaveBeenCalledWith(request, expect.any(Function));
    expect(await f.controls.confirmMerge("one", receipt.id, request)).toMatchObject({ state: "complete" });
    expect(f.startFullMerge).toHaveBeenCalledOnce();
    await expect(f.controls.confirmMerge("one", receipt.id, { ...request, name: "other", config: { ...request.config, name: "other" } })).rejects.toThrow("different settings");
    expect(f.docs.size).toBe(3); // Fake merge did not create/alter a real or fixture parent.
  });

  it.each(["identity", "settings", "permission"])("rejects stale merge %s before any destination starts", async change => {
    const f = await fixture(), receipt = await f.prepare(), review = await f.controls.mergeReview("one", receipt.id);
    if (change === "identity") f.docs.get("two")!.originChecksum = "replaced-origin";
    else if (change === "settings") f.docs.get("two")!.config.contextWindowTokens += 8;
    else f.revoke();
    await expect(f.controls.confirmMerge("one", receipt.id, { operationId: receipt.operationId, parentIds: receipt.parentIds,
      name: review.config.name, config: review.config, hardwareTier: "personal", accessPolicy: { credentials: "none", mcp: "disabled", toolPermissions: [] } })).rejects.toThrow();
    expect(f.startFullMerge).not.toHaveBeenCalled();
  });

  it("checks exact parent settings again under the production freeze callback and preserves failed receipts", async () => {
    const f = await fixture(), receipt = await f.prepare(), review = await f.controls.mergeReview("one", receipt.id);
    f.beforeMerge.mockImplementation(async () => { f.docs.get("two")!.config.contextWindowTokens += 8; });
    const actual = await f.controls.confirmMerge("one", receipt.id, { operationId: receipt.operationId, parentIds: receipt.parentIds,
      name: review.config.name, config: review.config, hardwareTier: "personal", accessPolicy: { credentials: "none", mcp: "disabled", toolPermissions: [] } });
    expect(actual).toMatchObject({ state: "failed", error: expect.stringContaining("frozen boundary") });
    expect(f.progresses.size).toBe(0);
  });

  it("does not revive a human review after restart", async () => {
    const f = await fixture(), receipt = await f.prepare();
    const restarted = new ChatWorkspaceControlService(f.root, f.repository, f.service, f.beforeMerge);
    expect(await restarted.mergeStatus("one", receipt.id)).toMatchObject({ state: "expired" });
    await expect(restarted.mergeReview("one", receipt.id)).rejects.toThrow("unavailable");
    expect(f.startFullMerge).not.toHaveBeenCalled();
  });

  it("rejects substituted parent ids, operation ids and inherited authority at confirmation", async () => {
    const f = await fixture(), receipt = await f.prepare(), review = await f.controls.mergeReview("one", receipt.id);
    const request: FullMergeStartRequest = { operationId: receipt.operationId, parentIds: receipt.parentIds,
      name: review.config.name, config: review.config, hardwareTier: "personal", accessPolicy: { credentials: "none", mcp: "disabled", toolPermissions: [] } };
    for (const changed of [{ ...request, operationId: "unbound" }, { ...request, parentIds: ["one", "other"] },
      { ...request, config: { ...request.config, idleCognition: true } },
      { ...request, accessPolicy: { ...request.accessPolicy, credentials: "inherited" } }]) {
      await expect(f.controls.confirmMerge("one", receipt.id, changed as FullMergeStartRequest)).rejects.toThrow();
    }
    expect(f.startFullMerge).not.toHaveBeenCalled();
  });

  it("does not coalesce racing confirmations with different settings into the same accepted operation", async () => {
    const f = await fixture(), receipt = await f.prepare(), review = await f.controls.mergeReview("one", receipt.id), gate = deferred();
    f.beforeMerge.mockImplementation(async () => { await gate.promise; });
    const request: FullMergeStartRequest = { operationId: receipt.operationId, parentIds: receipt.parentIds,
      name: review.config.name, config: review.config, hardwareTier: "personal", accessPolicy: { credentials: "none", mcp: "disabled", toolPermissions: [] } };
    const first = f.controls.confirmMerge("one", receipt.id, request);
    const second = f.controls.confirmMerge("one", receipt.id, { ...request, config: { ...request.config, contextWindowTokens: 8192 } });
    const settled = Promise.allSettled([first, second]);
    await vi.waitFor(() => expect(f.beforeMerge).toHaveBeenCalledTimes(2)); gate.resolve();
    const results = await settled;
    expect(results.filter(result => result.status === "fulfilled")).toHaveLength(1);
    expect(results.filter(result => result.status === "rejected")).toHaveLength(1);
    expect(f.startFullMerge).toHaveBeenCalledOnce();
  });
});
