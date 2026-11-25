import { expect, it } from "vitest";
import { GIB, MIB, planWorkingMemory, type PlanWorkingMemoryInput } from "../src/main/resourcePlanner";

/** Sizing DATA only: no descriptor, model, probe, filesystem or engine. */
function input(diskFreeBytes: number): PlanWorkingMemoryInput {
  return {
    request: { mode: "auto" },
    hardwareTier: "personal",
    resources: { totalMemoryBytes: 16 * GIB, availableMemoryBytes: 14 * GIB,
      diskTotalBytes: 256 * GIB, diskFreeBytes },
    benchmark: { measuredAt: "2026-11-07T00:00:00.000Z", sampleBytes: 4 * MIB,
      memoryBytesPerSecond: 12 * GIB, storageBytesPerSecond: 300 * MIB, cacheHit: true },
    modelBytes: 128 * MIB,
    modelHiddenSize: 64,
    modelLayers: 2
  };
}

it("admits a real nonzero Auto context with eight GiB free instead of reserving twenty GiB", () => {
  const plan = planWorkingMemory(input(8 * GIB));
  expect(plan.allowed, plan.blockers.join("; ")).toBe(true);
  expect(plan.resources.mandatoryFreeDiskBytes).toBe(0);
  expect(plan.diskSpace.mandatoryReserveBytes).toBe(0);
  expect(plan.diskSpace.paused).toBe(false);
  expect(plan.selectedItems).toBeGreaterThan(0);
  expect(plan.context.floorTokens).toBe(2_048);
  expect(plan.context.selectedTokens).toBeGreaterThanOrEqual(2_048);
  expect(plan.context.maximumTokens).toBeGreaterThanOrEqual(plan.context.selectedTokens);
  expect(plan.resources.requiredStoragePoolBytes).toBeGreaterThan(0);
  expect(plan.resources.requiredStoragePoolBytes).toBeLessThanOrEqual(8 * GIB);
});

it("still refuses genuinely insufficient projected checkpoint and scratch writes without a hidden reserve", () => {
  const plan = planWorkingMemory(input(MIB));
  expect(plan.allowed).toBe(false);
  expect(plan.resources.mandatoryFreeDiskBytes).toBe(0);
  expect(plan.diskSpace.mandatoryReserveBytes).toBe(0);
  expect(plan.diskSpace.paused).toBe(true);
  expect(plan.diskSpace.projectedRemainingBytes).toBe(0);
  expect(plan.diskSpace.checkpointBytes).toBeGreaterThan(MIB);
  expect(plan.blockers.length).toBeGreaterThan(0);
});
