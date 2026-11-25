/** Pure actual planner arithmetic. No weights, model, process-memory or
 * physical-capacity claim is created by this fixed constructor-valid shape. */
import { describe, expect, it } from "vitest";
import { legacyNativeArchitectureDescriptor } from "../src/main/omniArchitectureProfile";
import { nativeCoreInventory, sealNativeArchitecture, validateNativeArchitectureDescriptor } from "../src/main/nativeCoreInventory";
import { GIB, planWorkingMemory, type ResourceSnapshot, type StorageBenchmark } from "../src/main/resourcePlanner";

describe("new-build Auto resident context floor", () => {
  it("refuses a sub-2048 Auto or Extended selection even when optional storage has room for the baseline", () => {
    const original = legacyNativeArchitectureDescriptor("personal", 32);
    const shape = { ...original.shape, dModel: 2_048, nHeads: 16, layers: 24, feedForward: 4_096 };
    const descriptor = validateNativeArchitectureDescriptor(sealNativeArchitecture({ ...original,
      shape, inventory: nativeCoreInventory(shape) }));
    const resources: ResourceSnapshot = { totalMemoryBytes: 2 * GIB, availableMemoryBytes: 2 * GIB,
      diskTotalBytes: 500 * GIB, diskFreeBytes: 200 * GIB };
    const benchmark: StorageBenchmark = { measuredAt: "2026-10-31T00:00:00.000Z", sampleBytes: 4 * 1024 ** 2,
      memoryBytesPerSecond: 20 * GIB, storageBytesPerSecond: GIB, cacheHit: true };
    const input = { resources, benchmark, hardwareTier: descriptor.hardwareTier,
      modelBytes: descriptor.inventory.packedLearnedStateBytes! + descriptor.inventory.staticNonweightTensorBytes,
      modelHiddenSize: shape.dModel, modelLayers: shape.layers, modelWorkspaceSlots: shape.workspaceLatents,
      maximumPackedOwnerBytes: descriptor.inventory.maximumProjectionBytes,
      modelUpdateScratchBytes: descriptor.inventory.maximumUpdateScratchBytes,
      nonpackedControlBytes: descriptor.inventory.routerNonweightTensorBytes + descriptor.inventory.freshRouteControlBytes
        + descriptor.inventory.liquidStateBytes, allowStorageSpill: true };

    for (const mode of ["auto", "extended"] as const) {
      const fresh = planWorkingMemory({ ...input, request: { mode } });
      process.stderr.write(`Auto floor evidence ${mode}: ${JSON.stringify({ selected: fresh.context.selectedTokens,
        residentMaximum: fresh.context.evidence.residentContextMaximumTokens, maximum: fresh.context.maximumTokens,
        allowed: fresh.allowed, blockers: fresh.blockers })}\n`);
      expect(fresh.context.evidence.residentContextMaximumTokens).toBeLessThan(2_048);
      expect(fresh.context.maximumTokens).toBeGreaterThanOrEqual(2_048);
      expect(fresh.context.selectedTokens).toBeLessThan(2_048);
      expect(fresh.allowed).toBe(false);
      expect(fresh.blockers).toHaveLength(1);
      expect(fresh.blockers[0]).toMatch(/below the 2,048-token device baseline/);
      // Compatibility does not silently increase a saved context or newly
      // authorize disk spill. It retains this exact smaller selection.
      const saved = planWorkingMemory({ ...input, request: { mode }, enforceContextFloor: false });
      expect(saved.context.selectedTokens).toBe(fresh.context.selectedTokens);
      expect(saved.context.evidence.selectedContextSpillBytes).toBe(fresh.context.evidence.selectedContextSpillBytes);
      expect(saved.allowed).toBe(true);
      expect(saved.warnings.join(" ")).toMatch(/checkpoint compatibility/);
    }
  });
});
