/** Metadata/documents, inert planner and real writer/receipt queues only.
 * No brain/model constructors, native worker, training, provider or plugin code. */
import { mkdtemp, readFile, rm, writeFile, mkdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BrainSettingsBridge } from "../src/main/brainSettingsBridge";
import { ChatWorkspaceControlService } from "../src/main/chatWorkspaceControlService";
import { BrainRepository } from "../src/main/brainRepository";
import { BrainService } from "../src/main/brainService";
import { InstanceLifecycleController } from "../src/main/instanceLifecycleController";
import { withBrainWrite } from "../src/main/brainWriteCoordinator";
import { assertResourceConfiguration, resourceConfigurationHash, type ResourceConfigurationGuard } from "../src/main/resourceConfigurationGuard";
import { DEFAULT_CONFIG, type BrainConfig, type BrainDocument, type WorkingMemoryPlanRequest, type WorkingMemoryResourcePlan } from "../src/shared/types";
import type { ChatResourceOperation } from "../src/shared/chatWorkspaceControls";
import type { AgentForkService } from "../src/main/agentForkService";
import type { HostActionOriginAuthority } from "../src/shared/hostActionAuthority";

function deferred() { let resolve!: () => void; const promise = new Promise<void>(done => { resolve = done; }); return { promise, resolve }; }
const roots: string[] = [], controls: ChatWorkspaceControlService[] = [], releases: Array<() => void> = [];
afterEach(async () => { for (const release of releases.splice(0)) release(); await Promise.all(controls.splice(0).map(value => value.close()));
  for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-settings-bridge-")); roots.push(root);
  const docs = new Map(["one", "peer"].map(id => [id, { schemaVersion: 1, id, name: id, createdAt: "2026-11-18T00:00:00Z", updatedAt: "2026-11-18T00:00:00Z",
    readiness: { state: "ready", startedAt: "2026-11-18T00:00:00Z" }, lineage: { rootId: id, generation: 0 }, concepts: {}, synapses: {}, ideas: [], workingMemory: [],
    liquidState: { values: [], timeConstants: [], lastUpdatedAt: "2026-11-18T00:00:00Z" }, messages: [], traces: [], trainingSources: [],
    counters: { plasticityEvents: 0, inferenceCount: 0, consolidationCycles: 0 },
    config: { ...structuredClone(DEFAULT_CONFIG), name: id, contextWindowTokens: 4096, workingMemoryMode: "manual", systemRamMode: "manual", systemRamSharePercent: 50,
      deviceResources: { version: 1, allocations: [], storageDirectories: ["/already-selected/private-drive"], allowStorageSpill: true, autoIncreaseStorage: false } }
  } as BrainDocument]));
  const committed: BrainConfig[] = [];
  const commit = async (id: string, config: BrainConfig) => { docs.get(id)!.config = structuredClone(config); docs.get(id)!.name = config.name; committed.push(structuredClone(config)); return structuredClone(docs.get(id)!); };
  const repository = Object.assign(Object.create(BrainRepository.prototype), {
    initialize: vi.fn(async () => undefined), get: vi.fn(async (id: string) => structuredClone(docs.get(id)!)),
    list: vi.fn(async () => [...docs.values()]), prepareConfig: vi.fn((config: BrainConfig) => structuredClone(config)),
    save: vi.fn(async (brain: BrainDocument) => commit(brain.id, brain.config)), updateConfigUnlocked: vi.fn(commit),
    migrateIndependentActiveMode: vi.fn(async () => { throw new Error("No installation-wide migration is allowed in this fixture"); })
  }) as BrainRepository;
  const forbidden = vi.fn(async () => { throw new Error("No native lifecycle operation permitted"); });
  const lifecycle = new InstanceLifecycleController(root, { inspect: forbidden, fit: forbidden, load: forbidden, suspend: forbidden });
  let resourceAllowed = true, current = true;
  const plan = vi.fn(async (request: WorkingMemoryPlanRequest) => ({ schemaVersion: 1, mode: request.mode, allowed: resourceAllowed,
    blockers: resourceAllowed ? [] : ["Selected allocation does not fit"], warnings: [],
    context: { selectedTokens: Number(request.requestedContextTokens ?? 8192), evidence: { contextOffloadBudgetBytes: 0 } },
    resources: { configuredMemorySpillBytes: 0, storagePoolMode: request.storagePoolMode ?? "auto", sharedStoragePoolBytes: Number(request.storagePoolBytes ?? 0) },
    offload: { residentMemoryItems: 64, estimatedSlowdownPercent: 0, benchmark: { storageBytesPerSecond: 1 } },
    deviceResources: { budgets: [{ deviceId: "ram:system", kind: "ram" }, { deviceId: "gpu:one", kind: "gpu" }, { deviceId: "storage:one", kind: "storage" }] }
  } as unknown as WorkingMemoryResourcePlan));
  const service = Object.assign(Object.create(BrainService.prototype), { repository, instanceLifecycle: lifecycle, planWorkingMemory: plan,
    requireRuntimeAdmissionOpen: vi.fn(), pausedChatLearning: new Set(), chatSlowLearningTimers: new Map(), chatSlowLearning: new Set(),
    engine: { cancelBackgroundRequest: vi.fn(() => false) }, updateChatParameterLearningRuntime: vi.fn(), selectCompletedActionLearningOwner: vi.fn(),
    updateConfig: vi.fn(async (id: string, config: BrainConfig, guard?: ResourceConfigurationGuard) => withBrainWrite(repository, id, async () => {
      await assertResourceConfiguration(docs.get(id)!.config, guard); await guard?.applying?.(); await assertResourceConfiguration(docs.get(id)!.config, guard);
      return commit(id, config);
    }, guard?.signal)), startFullMerge: forbidden, fullMergeStatus: forbidden
  }) as BrainService;
  const source = new AbortController(), authority: HostActionOriginAuthority = { revision: "current-setting-policy", signal: source.signal,
    assertCurrent: vi.fn(async () => { if (!current) throw new Error("Authority revoked"); }) };
  const quiescent = deferred(); quiescent.resolve();
  const applied = vi.fn(), workspace = new ChatWorkspaceControlService(join(root, "receipts"), repository, service, forbidden, Date.now,
    { waitForQuiescent: vi.fn(async () => quiescent.promise), onSettingsApplied: applied }); controls.push(workspace);
  const forks = { rootFor: vi.fn((id: string) => id), check: vi.fn(async () => undefined) } as unknown as Pick<AgentForkService, "rootFor" | "check">;
  const cancelOptional = vi.fn(async () => undefined), bridge = new BrainSettingsBridge({ repository, service, workspaceControls: workspace, agentForks: forks, cancelOptionalCycle: cancelOptional });
  const expected = () => resourceConfigurationHash(docs.get("one")!.config);
  const execute = (operation: string, args: unknown = {}) => bridge.execute("one", operation, args, "request", source.signal, authority);
  async function holdWriter() { const gate = deferred(), ready = deferred(); releases.push(gate.resolve);
    const done = withBrainWrite(repository, "one", async () => { ready.resolve(); await gate.promise; }); await ready.promise; return { release: gate.resolve, done }; }
  async function finish(receipt: ChatResourceOperation) { await vi.waitFor(async () => expect(["applied", "failed", "cancelled"]).toContain((await workspace.resourceStatus("one", receipt.id)).state)); return workspace.resourceStatus("one", receipt.id); }
  return { root, docs, repository, service, workspace, bridge, source, authority, forks, cancelOptional, plan, applied, committed, lifecycle, forbidden, expected, execute, holdWriter, finish,
    revoke: () => { current = false; }, deny: () => { resourceAllowed = false; } };
}

describe("queued one-brain configuration adapters", () => {
  it("describes real editable operations and inspects metadata without paths, Load or peer reads", async () => {
    const f = await fixture(), result = await f.execute("brain.inspect");
    expect(result).toMatchObject({ brainId: "one", expectedConfigSha256: f.expected(), autoLoad: { enabled: false, revision: 0 }, modelLoadedByAction: false });
    expect(JSON.stringify(result)).not.toContain("/already-selected/private-drive"); expect(f.forbidden).not.toHaveBeenCalled();
    expect(f.repository.get).not.toHaveBeenCalledWith("peer", expect.anything());
    expect(f.bridge.operations().filter(value => value.requiresHumanReview).map(value => value.id)).toEqual(["brain.active-mode", "brain.auto-load", "brain.agents"]);
  });
  it("returns queued while its native writer is busy, then changes only the reviewed brain", async () => {
    const f = await fixture(), hold = await f.holdWriter();
    const receipt = await f.execute("brain.configure", { expectedConfigSha256: f.expected(), patch: { name: "Reviewed title", bestWorkEnabled: true } }) as ChatResourceOperation;
    expect(receipt.state).toBe("queued"); expect(f.committed).toHaveLength(0); expect(f.applied).not.toHaveBeenCalled();
    hold.release(); await hold.done;
    expect(await f.finish(receipt)).toMatchObject({ state: "applied", settingOperation: "brain.configure" });
    expect(f.docs.get("one")!.config.name).toBe("Reviewed title"); expect(f.docs.get("peer")!.config.name).toBe("peer");
    expect(f.applied).toHaveBeenCalledTimes(1); expect(f.forbidden).not.toHaveBeenCalled();
  });
  it.each(["stale", "revoked", "cancelled"] as const)("does not overwrite at the guarded boundary after %s", async cause => {
    const f = await fixture(), hold = await f.holdWriter();
    const receipt = await f.execute("brain.configure", { expectedConfigSha256: f.expected(), patch: { description: "Reviewed description" } }) as ChatResourceOperation;
    if (cause === "stale") f.docs.get("one")!.config.name = "Newer human choice";
    if (cause === "revoked") f.revoke();
    if (cause === "cancelled") await f.execute("brain.operation-cancel", { operationId: receipt.id });
    hold.release(); await hold.done;
    expect((await f.finish(receipt)).state).toBe(cause === "cancelled" ? "cancelled" : "failed");
    expect(f.committed).toHaveLength(0); expect(f.applied).not.toHaveBeenCalled();
  });
  it("preflights storage/accelerator allocations without inventing paths or changing geometry", async () => {
    const f = await fixture();
    const receipt = await f.execute("brain.configure", { expectedConfigSha256: f.expected(), patch: { storagePoolMode: "manual", storagePoolBytes: 4096,
      deviceResources: { allocations: [{ deviceId: "storage:one", enabled: true, mode: "manual", percent: 50, autoIncrease: false }] } } }) as ChatResourceOperation;
    expect((await f.finish(receipt)).state).toBe("applied");
    expect(f.docs.get("one")!.config).toMatchObject({ storagePoolMode: "manual", storagePoolBytes: 4096, contextWindowTokens: 4096,
      deviceResources: { storageDirectories: ["/already-selected/private-drive"] } });
    expect(f.plan.mock.calls[0]![0]).toMatchObject({ requestedContextTokens: "4096", storagePoolBytes: "4096" });
  });
  it("returns a blocked preflight without queuing or changing allocations", async () => {
    const f = await fixture(); f.deny();
    expect(await f.execute("brain.configure", { expectedConfigSha256: f.expected(), patch: { contextWindowTokens: 8192 } })).toMatchObject({ allowed: false, state: "blocked", applied: false });
    expect(f.committed).toHaveLength(0); expect(f.applied).not.toHaveBeenCalled();
  });
  it("rejects immutable/derived/private fields, new paths and contradictory resource choices", async () => {
    const f = await fixture();
    for (const patch of [{ nativeArchitecture: {} }, { architectureChoice: "basic" }, { runtime: "other" }, { workingMemorySlots: 1 }, { memoryResidentItems: 1 },
      { onlineLearning: false }, { idleCognition: true }, { agentForkEnabled: true }, { personalized: false },
      { deviceResources: { storageDirectories: ["/unselected/path"] } }, { contextWindowTokens: 8192, workingMemoryMode: "auto" },
      { systemRamMode: "manual", systemRamSharePercent: 60, deviceResources: { allocations: [{ deviceId: "ram:system", enabled: true, mode: "manual", percent: 70, autoIncrease: false }] } }])
      await expect(f.execute("brain.configure", { expectedConfigSha256: f.expected(), patch })).rejects.toThrow();
    expect(f.committed).toHaveLength(0);
  });
  it("uses the dedicated guarded online-learning setter and its ordinary pause hooks", async () => {
    const f = await fixture(), hold = await f.holdWriter();
    const receipt = await f.execute("brain.online-learning", { expectedConfigSha256: f.expected(), enabled: false }) as ChatResourceOperation;
    expect(f.docs.get("one")!.config.onlineLearning).toBe(true); hold.release(); await hold.done;
    expect((await f.finish(receipt)).state).toBe("applied"); expect(f.docs.get("one")!.config.onlineLearning).toBe(false);
    expect(f.service.engine.cancelBackgroundRequest).toHaveBeenCalledWith("one", "consolidate_chat_learning");
    expect(f.docs.get("peer")!.config.onlineLearning).toBe(true);
  });
  it("uses guarded owner-only Active mode and agent setters, not broad updateConfig", async () => {
    const f = await fixture(); f.docs.get("one")!.config.idleCognition = true;
    const active = await f.execute("brain.active-mode", { expectedConfigSha256: f.expected(), enabled: false }) as ChatResourceOperation;
    expect((await f.finish(active)).state).toBe("applied"); expect(f.cancelOptional).toHaveBeenCalledExactlyOnceWith("one");
    const inspected = await f.execute("brain.inspect") as { agents: { revision: string } };
    const agents = await f.execute("brain.agents", { expectedConfigSha256: f.expected(), expectedRevision: inspected.agents.revision,
      settings: { agentForkEnabled: true, agentMaxConcurrent: 3, agentBranchOverrideEnabled: false } }) as ChatResourceOperation;
    expect((await f.finish(agents)).state).toBe("applied"); expect(f.docs.get("one")!.config.agentMaxConcurrent).toBe(3);
    expect(f.repository.migrateIndependentActiveMode).not.toHaveBeenCalled(); expect(f.service.updateConfig).not.toHaveBeenCalled();
  });
  it("never alters a different main brain through a child-agent request", async () => {
    const f = await fixture(); vi.mocked(f.forks.rootFor).mockReturnValue("peer");
    const inspected = await f.execute("brain.inspect") as { agents: { revision: string } };
    await expect(f.execute("brain.agents", { expectedConfigSha256: f.expected(), expectedRevision: inspected.agents.revision,
      settings: { agentForkEnabled: true, agentMaxConcurrent: 1, agentBranchOverrideEnabled: false } })).rejects.toThrow("main brain");
    expect(f.committed).toHaveLength(0);
  });
  it("uses a persisted auto-load revision without Load, and rejects a stale ABA toggle", async () => {
    const f = await fixture();
    const receipt = await f.execute("brain.auto-load", { expectedConfigSha256: f.expected(), enabled: true, expectedAutoLoadRevision: 0 }) as ChatResourceOperation;
    expect((await f.finish(receipt)).state).toBe("applied");
    expect(await f.lifecycle.autoLoadPreferences("one")).toMatchObject({ enabled: true, revision: 1 });
    await f.lifecycle.setAutoLoad("one", false); await f.lifecycle.setAutoLoad("one", true);
    await expect(f.execute("brain.auto-load", { expectedConfigSha256: f.expected(), enabled: false, expectedAutoLoadRevision: 1 })).rejects.toThrow("changed");
    expect(await f.lifecycle.autoLoadPreferences("one")).toMatchObject({ enabled: true, revision: 3 }); expect(f.forbidden).not.toHaveBeenCalled();
  });
  it("upgrades legacy auto-load metadata while preserving its choice and checks guarded writes", async () => {
    const f = await fixture(), directory = join(f.root, ".instance-lifecycle"); await mkdir(directory);
    await writeFile(join(directory, "one.json"), JSON.stringify({ version: 1, brainId: "one", autoLoad: true }));
    expect(await f.lifecycle.autoLoadPreferences("one")).toMatchObject({ enabled: true, revision: 0 });
    const source = new AbortController(); source.abort();
    await expect(f.lifecycle.setAutoLoad("one", false, { expectedRevision: 0, signal: source.signal, assertCurrent: async () => undefined })).rejects.toThrow();
    expect(JSON.parse(await readFile(join(directory, "one.json"), "utf8")).autoLoad).toBe(true);
  });
  it("defers a public-result API until quiescence, releasing the writer before its own lock", async () => {
    const f = await fixture(), gate = deferred(), ready = vi.fn(async () => gate.promise), applied = vi.fn(() => { throw new Error("UI hook failure is not a failed mutation"); });
    releases.push(gate.resolve);
    const queue = new ChatWorkspaceControlService(join(f.root, "deferred"), f.repository, f.service, f.forbidden, Date.now,
      { waitForQuiescent: ready, onSettingsApplied: applied }); controls.push(queue);
    const effect = vi.fn(async (guard: ResourceConfigurationGuard) => withBrainWrite(f.repository, "one", async () => {
      await assertResourceConfiguration(f.docs.get("one")!.config, guard); await guard.applying?.(); return { configured: true, authorityGranted: false };
    }, guard.signal));
    const receipt = await queue.queueDeferredSettingsOperation("one", { expectedConfigSha256: f.expected(), settingOperation: "plugins.backend.configure" }, f.source.signal, f.authority, effect);
    expect(receipt.state).toBe("queued"); expect(effect).not.toHaveBeenCalled(); gate.resolve();
    await vi.waitFor(async () => expect((await queue.resourceStatus("one", receipt.id)).state).toBe("applied"));
    expect(await queue.resourceStatus("one", receipt.id)).toMatchObject({ result: { configured: true, authorityGranted: false } });
    expect(effect).toHaveBeenCalledTimes(1); expect(applied).toHaveBeenCalledTimes(1);
  });
});
