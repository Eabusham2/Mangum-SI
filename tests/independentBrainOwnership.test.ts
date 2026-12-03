/** Protocol-only owners: no native worker, saved brain, model or OS memory operation. */
import { EventEmitter } from "node:events";
import { describe, expect, it, vi } from "vitest";
import { BrainService } from "../src/main/brainService";
import type { BrainRepository } from "../src/main/brainRepository";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import type { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { DEFAULT_CONFIG, type WorkingMemoryResourcePlan } from "../src/shared/types";

function fixture() {
  let epoch = 7;
  const pids = new Map<string, number>();
  const engine = Object.assign(new EventEmitter(), {
    independentBrainWorkers: true,
    pidForBrain: vi.fn((id: string) => pids.get(id)),
    prepareBrainOwner: vi.fn(), cancelBackgroundRequest: vi.fn(),
    healthForBrain: vi.fn(async (id: string) => ({ ready: pids.has(id), worker: "python", detail: id }))
  });
  const registry = {
    activeRuntimeEpoch: vi.fn(() => epoch), releaseActiveRuntime: vi.fn(),
    admitRuntime: vi.fn(async () => ({ epoch, previousBytes: null, selectedBytes: 1000 }))
  };
  const repository = { root: "/inert-no-brain", configureUltraPortability: vi.fn(), brainDirectory: (id: string) => `/inert-no-brain/${id}`,
    get: vi.fn(async (id: string) => ({ id, config: DEFAULT_CONFIG })) };
  const service = new BrainService(repository as unknown as BrainRepository, engine as unknown as EngineSupervisor,
    undefined, undefined, registry as unknown as SharedResourceRegistry);
  return { service, engine, pids, registry, setEpoch: (next: number) => { epoch = next; } };
}

describe("independent brain host ownership", () => {
  it("keeps both opened brains eligible for their own replay without cancelling a sibling", () => {
    const f = fixture();
    const evidence = vi.spyOn(f.service, "resumeCompletedActionLearning").mockImplementation(() => undefined);
    const replay = vi.spyOn(f.service, "resumePendingChatLearning").mockImplementation(() => undefined);
    f.service.selectCompletedActionLearningOwner("a"); f.service.selectCompletedActionLearningOwner("b");
    const owns = (f.service as unknown as { ownsCompletedActionLearning(id: string): boolean }).ownsCompletedActionLearning.bind(f.service);
    expect(owns("a")).toBe(true); expect(owns("b")).toBe(true); expect(owns("unopened")).toBe(false);
    expect(evidence.mock.calls).toEqual([["a"], ["b"]]); expect(replay.mock.calls).toEqual([["a"], ["b"]]);
    expect(f.engine.cancelBackgroundRequest).not.toHaveBeenCalled();
  });
  it("does not let metadata exit or an old process invalidate another current owner", () => {
    const f = fixture(), closed = vi.spyOn(f.service.instanceLifecycle, "workerClosed");
    f.engine.emit("worker-closed", { pid: 11 }); expect(closed).not.toHaveBeenCalled();
    f.engine.emit("worker-started", { brainId: "a", pid: 11 });
    f.setEpoch(8); f.pids.set("a", 12);
    f.engine.emit("worker-closed", { brainId: "a", pid: 11 }); expect(closed).not.toHaveBeenCalled();
    f.engine.emit("worker-started", { brainId: "a", pid: 12 }); f.pids.delete("a");
    f.engine.emit("worker-closed", { brainId: "a", pid: 12 });
    expect(closed).toHaveBeenCalledExactlyOnceWith("a");
    expect(f.registry.releaseActiveRuntime).toHaveBeenCalledExactlyOnceWith("a", 8);
  });
  it("captures admission epoch at worker birth, not whichever admission exists at late exit", () => {
    const f = fixture(); f.engine.emit("worker-started", { brainId: "a", pid: 11 }); f.setEpoch(8);
    f.engine.emit("worker-closed", { brainId: "a", pid: 11 });
    expect(f.registry.releaseActiveRuntime).toHaveBeenCalledExactlyOnceWith("a", 7);
  });
  it("adopts a warm worker's new cap only when that owner reaches actual dispatch", () => {
    const f = fixture(); f.pids.set("a", 11);
    f.engine.emit("worker-started", { brainId: "a", pid: 11 }); f.setEpoch(8);
    f.engine.emit("activity", { brainId: "a", state: "queued" });
    f.engine.emit("activity", { brainId: "a", state: "running" }); f.pids.delete("a");
    f.engine.emit("worker-closed", { brainId: "a", pid: 11 });
    expect(f.registry.releaseActiveRuntime).toHaveBeenCalledExactlyOnceWith("a", 8);
  });
  it("publishes an exact per-brain measured policy before any owned request", async () => {
    const f = fixture(), plan = { context: { evidence: { selectedContextResidentBytes: 20 } }, resources: {
      systemRamMode: "auto", systemRamBudgetBytes: 1000, safeRamPoolBytes: 2000,
      availableSafeRamBytes: 900, runtimeOverheadBytes: 100, minimumLayerResidencyBytes: 30, fullFoundationRuntimeBytes: 500
    } } as unknown as WorkingMemoryResourcePlan;
    await (f.service as unknown as { admitRuntimePlan(id: string, config: typeof DEFAULT_CONFIG, plan: WorkingMemoryResourcePlan): Promise<unknown> })
      .admitRuntimePlan("a", { ...DEFAULT_CONFIG, storagePoolBytes: 5000 }, plan);
    expect(f.engine.prepareBrainOwner).toHaveBeenCalledExactlyOnceWith("a");
    expect(f.registry.admitRuntime).toHaveBeenCalledWith("a", 5000, 1000, { mode: "auto", physicalCeilingBytes: 2000,
      availableRamBytes: 900, minimumAdditionalBytes: 150, minimumBudgetBytes: 150, demandBytes: 520 }, undefined, undefined);
    expect(f.engine.prepareBrainOwner.mock.invocationCallOrder[0]).toBeLessThan(f.registry.admitRuntime.mock.invocationCallOrder[0]!);
  });
  it("reads runtime health only from the requested brain, never the metadata worker", async () => {
    const f = fixture(); f.pids.set("b", 12);
    expect(await f.service.runtimeHealth("a")).toMatchObject({ ready: false, detail: "a" });
    expect(await f.service.runtimeHealth("b")).toMatchObject({ ready: true, detail: "b" });
    expect(f.engine.healthForBrain.mock.calls).toEqual([["a"], ["b"]]);
  });
  it("requires explicit target Load before retained fork preview or overlay mutation", async () => {
    const f = fixture(), preflight = vi.spyOn(f.service, "preflightStart");
    await expect(f.service.previewMerge("source", "target")).rejects.toThrow(/Load this instance/);
    await expect(f.service.merge("source", "target", "review")).rejects.toThrow(/Load this instance/);
    expect(preflight).not.toHaveBeenCalled(); expect(f.engine.prepareBrainOwner).not.toHaveBeenCalled();
  });
  it("preflights an explicitly loaded retained-overlay target before reading the source", async () => {
    const f = fixture(); vi.spyOn(f.service, "requireInstanceLoaded").mockImplementation(() => undefined);
    const preflight = vi.spyOn(f.service, "preflightStart").mockRejectedValue(new Error("Waiting for target RAM"));
    const build = (f.service as unknown as { buildMergePlan(source: string, target: string): Promise<unknown> }).buildMergePlan.bind(f.service);
    await expect(build("source", "target")).rejects.toThrow("Waiting for target RAM");
    expect(preflight).toHaveBeenCalledExactlyOnceWith("target"); expect(f.engine.prepareBrainOwner).not.toHaveBeenCalled();
  });
});
