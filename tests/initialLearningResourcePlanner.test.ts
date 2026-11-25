import { describe, expect, it } from "vitest";
import { ResourcePlanner, GIB } from "../src/main/resourcePlanner";
import { initialLearningMaterialsSummary } from "../src/main/initialLearningMaterialInventory";

const MIB = 1024 ** 2;
function planner(ram: number) {
  return new ResourcePlanner("/initial-materials-data-only-no-brain", {
    readResources: async () => ({ totalMemoryBytes: ram, availableMemoryBytes: ram,
      diskTotalBytes: 2 * 1024 * GIB, diskFreeBytes: 1536 * GIB }),
    benchmark: async () => ({ measuredAt: "2026-11-07T00:00:00Z", sampleBytes: MIB,
      memoryBytesPerSecond: 12 * GIB, storageBytesPerSecond: 40 * MIB, cacheHit: true }),
    measurementCollector: async () => { throw new Error("Developmental seed planning must not benchmark model geometry."); }
  });
}
const request = { mode: "manual" as const, requestedContextTokens: "2048", trainingSourceBytes: MIB };

describe("initial-material seed joined to actual Main resource planning (no brain)", () => {
  it("counts the shipped baking set and fixes Standard learned geometry independently of RCC", async () => {
    const low = await planner(8 * GIB).plan({ ...request, architectureChoice: "standard", hardwareTier: "micro" });
    const high = await planner(64 * GIB).plan({ ...request, architectureChoice: "standard", hardwareTier: "workstation",
      requestedContextTokens: "4096" });
    expect(low.nativeArchitecture?.formatVersion).toBe(5);
    expect(high.nativeArchitecture?.formatVersion).toBe(5);
    if (low.nativeArchitecture?.formatVersion !== 5 || high.nativeArchitecture?.formatVersion !== 5) throw new Error("Standard birth descriptor missing");
    expect(high.nativeArchitecture.shape).toEqual(low.nativeArchitecture.shape);
    expect(high.architecture?.exactLogicalParameterCount).toBe(low.architecture?.exactLogicalParameterCount);
    expect(low.selectedItems).toBe(low.nativeArchitecture.shape.workingMemoryItems);
    expect(high.selectedItems).toBe(high.nativeArchitecture.shape.workingMemoryItems);
    expect(low.nativeArchitecture.sizing.initialLearningBakedBytes).toBe(initialLearningMaterialsSummary(MIB).bakedBytes);
    expect(Number(low.nativeArchitecture.sizing.initialLearningBakedBytes)).toBeGreaterThan(0);
    expect(low.nativeArchitecture.sizing.initialLearningSelectedBytes).toBe(MIB);
    expect(low.nativeArchitecture.sizing.desiredBirthGeometryUsesRcc).toBe(false);
  });

  it("preserves the entire Ultra seed through context and manual-storage shortfalls", async () => {
    const regular = await planner(16 * GIB).planUltra({ ...request, hardwareTier: "ultra-workstation" });
    const capped = await planner(64 * GIB).planUltra({ ...request, hardwareTier: "ultra-workstation",
      requestedContextTokens: "8192", storagePoolMode: "manual", storagePoolBytes: "1" });
    expect(capped.nativeArchitecture.shape).toEqual(regular.nativeArchitecture.shape);
    expect(capped.architecture.exactLogicalParameterCount).toBe(regular.architecture.exactLogicalParameterCount);
    expect(capped.allowed).toBe(false);
    expect(capped.selectedItems).toBe(capped.nativeArchitecture.shape.workingMemoryItems);
    expect(capped.blockers.join(" ")).toMatch(/allocation|storage/i);
  });

  it("uses selected material in the seed rather than only the scratch-space budget", async () => {
    const small = await planner(32 * GIB).plan({ ...request, architectureChoice: "standard" });
    const large = await planner(32 * GIB).plan({ ...request, architectureChoice: "standard", trainingSourceBytes: 4 * GIB });
    expect(Number.isSafeInteger(small.architecture!.exactLogicalParameterCount)).toBe(true);
    expect(large.architecture!.exactLogicalParameterCount!).toBeGreaterThan(small.architecture!.exactLogicalParameterCount!);
    expect(large.nativeArchitecture!.sizing.initialLearningSelectedBytes).toBe(4 * GIB);
    expect(large.nativeArchitecture!.sizing.desiredBirthGeometryUsesRcc).toBe(false);
  });

  it("keeps the existing device Auto context baseline rather than spending the small seed's growth room", async () => {
    for (const architectureChoice of ["standard", "ultra"] as const) {
      const auto = await planner(32 * GIB).plan({ mode: "auto", architectureChoice,
        hardwareTier: architectureChoice === "ultra" ? "ultra-workstation" : "personal", trainingSourceBytes: MIB });
      const baseline = Number(auto.nativeArchitecture!.sizing.baselineContextTokens);
      expect(baseline).toBeGreaterThanOrEqual(2048);
      expect(auto.context.autoTokens).toBeLessThanOrEqual(baseline);
      expect(auto.context.selectedTokens).toBeGreaterThanOrEqual(2048);
      expect(auto.context.maximumTokens).toBeGreaterThan(auto.context.autoTokens);
    }
  });

  it("still permits manual context above that Auto baseline without changing the seed", async () => {
    const auto = await planner(32 * GIB).planUltra({ mode: "auto", hardwareTier: "ultra-workstation", trainingSourceBytes: MIB });
    const selected = auto.context.autoTokens * 2;
    const manual = await planner(32 * GIB).planUltra({ mode: "manual", hardwareTier: "ultra-workstation",
      requestedContextTokens: String(selected), trainingSourceBytes: MIB });
    expect(manual.allowed, manual.blockers.join("; ")).toBe(true);
    expect(manual.context.selectedTokens).toBe(selected);
    expect(manual.nativeArchitecture.shape).toEqual(auto.nativeArchitecture.shape);
  });
});
