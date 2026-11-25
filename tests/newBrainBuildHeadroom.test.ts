/** Pure sizing and inert planner wrappers only: no brain, tensor or worker. */
import { describe, expect, it, vi } from "vitest";
import type { WorkingMemoryResourcePlan } from "../src/shared/types";
import { ResourcePlanner } from "../src/main/resourcePlanner";
import { demandAllocationIncrease } from "../src/main/demandAllocation";
import { applyNewBrainBuildHeadroom, evaluateNewBrainBuildHeadroom,
  newBuildRequiredCapacity, requireNewBrainBuildHeadroom } from "../src/main/newBrainBuildHeadroom";

function fixture(): WorkingMemoryResourcePlan {
  return {
    allowed: true, blockers: [], warnings: [],
    resources: { residentFoundationBytes: 40, systemRamBudgetBytes: 110, currentOmniAvailableBytes: 110, requiredStoragePoolBytes: 100,
      sharedStoragePoolBytes: 100, maximumStoragePoolBytes: 1000, storagePoolMode: "auto",
      modelParameterCount: 12345, systemRamPlannedDemandBytes: 0 },
    context: { selectedTokens: 2048, evidence: { selectedContextResidentBytes: 20,
      estimatedResidentMemoryItemBytes: 5, reservedTrainingTransferBytes: 10 } },
    offload: { residentMemoryItems: 6 },
    diskSpace: { diskFreeBytes: 150, mandatoryReserveBytes: 0, modelBytes: 20, checkpointBytes: 40,
      maximumWorkingMemorySpillBytes: 10, futureGrowthBytes: 20, operationWriteBytes: 10 }
  } as unknown as WorkingMemoryResourcePlan;
}
const pool = (plan: WorkingMemoryResourcePlan, kind: "ram" | "storage" | "primary-storage") =>
  evaluateNewBrainBuildHeadroom(plan).pools.find(value => value.kind === kind)!;

describe("new-build complete requirement plus ten percent", () => {
  it("uses exact ceiling arithmetic, including single bytes and unsafe inputs", () => {
    for (const [estimate, expected] of [[0, 0], [1, 2], [9, 10], [10, 11], [100, 110], [101, 112]])
      expect(newBuildRequiredCapacity(estimate!)).toBe(expected);
    for (const invalid of [-1, 0.5, Infinity, NaN]) expect(() => newBuildRequiredCapacity(invalid)).toThrow("exact");
    expect(() => newBuildRequiredCapacity(Number.MAX_SAFE_INTEGER)).toThrow("representable");
  });

  it("raises only the Auto storage reservation, not geometry, context, RAM or raw cost", () => {
    const plan = fixture();
    expect(applyNewBrainBuildHeadroom(plan)).toBe(plan);
    expect(plan.allowed).toBe(true);
    expect(plan.resources.sharedStoragePoolBytes).toBe(110);
    expect(plan.resources.requiredStoragePoolBytes).toBe(100);
    expect(plan.resources.modelParameterCount).toBe(12345);
    expect(plan.resources.systemRamBudgetBytes).toBe(110);
    expect(plan.context.selectedTokens).toBe(2048);
    expect(plan.buildHeadroom?.pools.map(value => value.estimatedBytes)).toEqual([100, 100, 100]);
  });

  it("rejects insufficient manual allocation without silently increasing it", () => {
    const plan = fixture();
    plan.resources.storagePoolMode = "manual";
    plan.resources.sharedStoragePoolBytes = 109;
    applyNewBrainBuildHeadroom(plan);
    expect(plan.allowed).toBe(false);
    expect(plan.resources.sharedStoragePoolBytes).toBe(109);
    expect(plan.buildHeadroom?.pools.find(value => value.kind === "storage")).toMatchObject({ requiredCapacityBytes: 110, fits: false });
  });

  it("does not borrow excess drive capacity to cover RAM or vice versa", () => {
    const plan = fixture();
    plan.resources.systemRamBudgetBytes = 109;
    expect(pool(plan, "ram").fits).toBe(false);
    expect(pool(plan, "storage").fits).toBe(true);
    plan.resources.systemRamBudgetBytes = 10000;
    plan.resources.maximumStoragePoolBytes = 109;
    expect(pool(plan, "ram").fits).toBe(true);
    expect(pool(plan, "storage").fits).toBe(false);
  });

  it("rejects currently available RAM below110% despite a much larger configured allocation", () => {
    const plan = fixture();
    plan.resources.systemRamBudgetBytes = 1000;
    plan.resources.currentOmniAvailableBytes = 109;
    expect(pool(plan, "ram")).toMatchObject({ estimatedBytes: 100, requiredCapacityBytes: 110, selectedCapacityBytes: 109, fits: false });
    applyNewBrainBuildHeadroom(plan);
    expect(plan.allowed).toBe(false);
    expect(plan.resources.systemRamBudgetBytes).toBe(1000);
    expect(plan.resources.modelParameterCount).toBe(12345);
  });

  it("accepts exactly110% currently available RAM without lowering the larger configured allocation", () => {
    const plan = fixture();
    plan.resources.systemRamBudgetBytes = 1000;
    plan.resources.currentOmniAvailableBytes = 110;
    expect(pool(plan, "ram")).toMatchObject({ estimatedBytes: 100, requiredCapacityBytes: 110, selectedCapacityBytes: 110, fits: true });
    applyNewBrainBuildHeadroom(plan);
    expect(plan.allowed).toBe(true);
    expect(plan.resources.systemRamBudgetBytes).toBe(1000);
  });

  it("requires primary-volume headroom even when an external shared pool is large", () => {
    const plan = fixture();
    plan.diskSpace.diskFreeBytes = 109;
    expect(pool(plan, "storage").fits).toBe(true);
    expect(pool(plan, "primary-storage")).toMatchObject({ estimatedBytes: 100, requiredCapacityBytes: 110, selectedCapacityBytes: 109, fits: false });
    expect(evaluateNewBrainBuildHeadroom(plan).allowed).toBe(false);
  });

  it("does not compound the margin or erase pre-existing ordinary fit failures", () => {
    const plan = fixture();
    applyNewBrainBuildHeadroom(plan);
    const report = structuredClone(plan.buildHeadroom);
    applyNewBrainBuildHeadroom(plan);
    expect(plan.buildHeadroom).toEqual(report);
    expect(plan.resources.sharedStoragePoolBytes).toBe(110);
    const blocked = fixture();
    blocked.allowed = false; blocked.blockers = ["Existing selected-device blocker"];
    applyNewBrainBuildHeadroom(blocked);
    expect(blocked.allowed).toBe(false);
    expect(blocked.blockers).toEqual(["Existing selected-device blocker"]);
  });

  it("intersects with the stricter runtime90% lock instead of inflating its threshold again", () => {
    const plan = fixture();
    plan.resources.systemRamPlannedDemandBytes = 112; // Already90%-derived sizing, not a raw estimate.
    expect(pool(plan, "ram").requiredCapacityBytes).toBe(110);
    const runtime = demandAllocationIncrease({ currentCeilingBytes: 110, capacityBytes: 1000,
      authorizedMaximumBytes: 110, requiredBytes: 100, enabled: true, autoIncrease: false });
    expect(evaluateNewBrainBuildHeadroom(plan).allowed).toBe(true);
    expect(runtime.fitsSelectedMargin).toBe(false);
    expect(runtime.recommendedCeilingBytes).toBe(112);
    plan.resources.systemRamBudgetBytes = 112;
    expect(pool(plan, "ram").requiredCapacityBytes).toBe(110);
  });

  it("the persistence guard requires the actual Auto reservation, not a proposed increase/report", () => {
    const plan = fixture();
    expect(evaluateNewBrainBuildHeadroom(plan).allowed).toBe(true);
    expect(() => requireNewBrainBuildHeadroom(plan)).toThrow("10% headroom");
    applyNewBrainBuildHeadroom(plan);
    expect(() => requireNewBrainBuildHeadroom(plan)).not.toThrow();
  });
});

describe("authoritative Main plan boundary", () => {
  it("admits an actual Standard sizing-only Auto preview with sufficient fresh capacity", async () => {
    const gib = 1024 ** 3;
    const planner = new ResourcePlanner("/inert/no-files", {
      readResources: async () => ({ totalMemoryBytes: 64 * gib, availableMemoryBytes: 56 * gib,
        diskTotalBytes: 1024 * gib, diskFreeBytes: 800 * gib }),
      benchmark: async () => ({ measuredAt: "2026-11-08T00:00:00.000Z", sampleBytes: 65536,
        memoryBytesPerSecond: 20 * gib, storageBytesPerSecond: gib, cacheHit: true })
    });
    const plan = await planner.plan({ mode: "auto", architectureChoice: "standard", hardwareTier: "personal" });
    expect(plan.buildHeadroom?.allowed, plan.buildHeadroom?.blockers.join(" ")).toBe(true);
    expect(plan.resources.sharedStoragePoolBytes).toBe(newBuildRequiredCapacity(plan.resources.requiredStoragePoolBytes));
    expect(plan.buildHeadroom?.pools.every(value => value.selectedCapacityBytes >= value.requiredCapacityBytes)).toBe(true);
  });

  it("annotates the same new-build object and retains its Main-owned device declaration identity", async () => {
    const planner = new ResourcePlanner("/inert/no-files");
    const plan = fixture();
    plan.deviceResources = { appliedStorage: { largestSharedPoolBytes: 100 } } as WorkingMemoryResourcePlan["deviceResources"];
    const internal = planner as unknown as {
      planWithoutBuildHeadroom(): Promise<WorkingMemoryResourcePlan>;
      runtimeDevicePlans: WeakMap<object, { signature: string; declarations: [] }>;
    };
    vi.spyOn(internal, "planWithoutBuildHeadroom").mockResolvedValue(plan);
    internal.runtimeDevicePlans.set(plan, { signature: JSON.stringify(plan.deviceResources), declarations: [] });
    const returned = await planner.plan({ mode: "auto" });
    expect(returned).toBe(plan);
    expect(returned.buildHeadroom?.allowed).toBe(true);
    expect(returned.resources.sharedStoragePoolBytes).toBe(110);
    expect(returned.deviceResources?.appliedStorage?.largestSharedPoolBytes).toBe(110);
    expect(planner.runtimeDeviceDeclarations(returned)).toEqual([]);
  });

  it("does not add new-build headroom rules to saved runtime, settings or merge plans", async () => {
    const exclusions: Array<[Parameters<ResourcePlanner["plan"]>[0], Parameters<ResourcePlanner["plan"]>[1]]> = [
      [{ mode: "auto", brainId: "existing" }, {}],
      [{ mode: "auto" }, { config: {} as NonNullable<Parameters<ResourcePlanner["plan"]>[1]>["config"] }],
      [{ mode: "auto" }, { brainDirectory: "/inert/saved-brain" }],
      [{ mode: "auto" }, { admissionScope: "existing-runtime" }]
    ];
    for (const [request, options] of exclusions) {
      const planner = new ResourcePlanner("/inert/no-files"), plan = fixture();
      plan.resources.systemRamBudgetBytes = 1;
      vi.spyOn(planner as unknown as { planWithoutBuildHeadroom(): Promise<WorkingMemoryResourcePlan> }, "planWithoutBuildHeadroom").mockResolvedValue(plan);
      expect(await planner.plan(request, options)).toBe(plan);
      expect(plan.allowed).toBe(true);
      expect(plan.buildHeadroom).toBeUndefined();
      expect(plan.resources.sharedStoragePoolBytes).toBe(100);
    }
  });
});
