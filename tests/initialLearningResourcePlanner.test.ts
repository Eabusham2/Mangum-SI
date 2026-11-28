import { describe, expect, it } from "vitest";
import { ResourcePlanner, GIB, type ResourcePlannerDependencies } from "../src/main/resourcePlanner";
import { initialLearningMaterialsSummary } from "../src/main/initialLearningMaterialInventory";
import { basicNativeArchitectureSha256, validateBasicNativeArchitectureDescriptor } from "../src/main/basicNativeArchitecture";
import { DEFAULT_CONFIG } from "../src/shared/types";

const MIB = 1024 ** 2;
function planner(ram: number, measuredRamDevice = false, spillCapacity?: ResourcePlannerDependencies["spillCapacity"]) {
  return new ResourcePlanner("/initial-materials-data-only-no-brain", {
    readResources: async () => ({ totalMemoryBytes: ram, availableMemoryBytes: ram,
      diskTotalBytes: 2 * 1024 * GIB, diskFreeBytes: 1536 * GIB }),
    benchmark: async () => ({ measuredAt: "2026-11-07T00:00:00Z", sampleBytes: MIB,
      memoryBytesPerSecond: 12 * GIB, storageBytesPerSecond: 40 * MIB, cacheHit: true }),
    ...(measuredRamDevice ? { deviceTopology: async () => ({ format: "omni-device-resource-topology" as const, version: 1 as const,
      measuredAt: new Date().toISOString(), platform: "fixture", architecture: "arm64", links: [],
      measurementRequested: false as const, neuralModelConstructed: false as const, warnings: [],
      devices: [{ id: "ram:system", label: "RAM", kind: "ram" as const, backend: "cpu" as const, executionDevice: "cpu",
        memoryGroupId: "ram:system", totalBytes: ram, availableBytes: ram, allocatedBytes: 0, reservedBytes: 0,
        unifiedMemory: true, nativeComputeSupported: true }] }) } : {}),
    ...(spillCapacity ? { spillCapacity } : {}),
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

  it("gives Basic the same material-based birth size across hardware and RCC modes", async () => {
    const low = await planner(8 * GIB).plan({ ...request, architectureChoice: "basic", hardwareTier: "micro",
      systemRamMode: "manual", systemRamSharePercent: 50 });
    const high = await planner(64 * GIB).plan({ ...request, architectureChoice: "basic", hardwareTier: "workstation",
      requestedContextTokens: "4096" });
    expect(high.allowed, high.blockers.join(" ")).toBe(true);
    for (const plan of [low, high]) expect(plan.nativeArchitecture).toMatchObject({
      formatVersion: 6, architectureChoice: "basic",
      shape: { dModel: 96, layers: 2 },
      sizing: { initialLearningSelectedBytes: MIB, desiredBirthGeometryUsesRcc: false }
    });
    expect(high.nativeArchitecture?.hardwareTier).toBe(low.nativeArchitecture?.hardwareTier);
    expect(high.context.selectedTokens).toBe(4096);
  });

  it("refuses a Basic allocation shortfall without shrinking the material target", async () => {
    const requestForCorpus = { ...request, architectureChoice: "basic", trainingSourceBytes: 16 * MIB } as const;
    const selected = await planner(32 * GIB).plan(requestForCorpus);
    const constrained = await planner(32 * GIB).plan({ ...requestForCorpus,
      storagePoolMode: "manual", storagePoolBytes: "1" });
    expect(selected.allowed, selected.blockers.join(" ")).toBe(true);
    expect(constrained.allowed).toBe(false);
    for (const plan of [selected, constrained]) expect(plan.nativeArchitecture).toMatchObject({
      formatVersion: 6, architectureChoice: "basic",
      shape: { dModel: 192, layers: 3 },
      sizing: { initialLearningSelectedBytes: 16 * MIB }
    });
  });

  it("rejects a rehashed Basic descriptor whose declared material no longer matches its shape", async () => {
    const plan = await planner(32 * GIB).plan({ ...request, architectureChoice: "basic" });
    const descriptor = validateBasicNativeArchitectureDescriptor(plan.nativeArchitecture);
    const changed = { ...descriptor, sizing: { ...descriptor.sizing, initialLearningSelectedBytes: 16 * MIB } };
    expect(() => validateBasicNativeArchitectureDescriptor({ ...changed, sha256: basicNativeArchitectureSha256(changed) }))
      .toThrow(/Basic.*material.*(proof|geometry)/i);
  });

  it("re-prices a pending Basic birth without taking later material estimates as a new seed", async () => {
    const selected = await planner(16 * GIB).plan({ ...request, architectureChoice: "basic" });
    const descriptor = validateBasicNativeArchitectureDescriptor(selected.nativeArchitecture);
    const config = { ...DEFAULT_CONFIG, architectureChoice: "basic" as const, nativeArchitecture: descriptor,
      workingMemoryMode: "manual" as const, workingMemorySlots: descriptor.shape.workingMemoryItems,
      contextWindowTokens: descriptor.shape.maxSequenceLength, storagePoolMode: "manual" as const,
      storagePoolBytes: selected.resources.sharedStoragePoolBytes };
    const retry = await planner(32 * GIB).planPendingBasicBuild(config, 16 * MIB);
    expect(retry).toMatchObject({ allowed: true, nativeArchitecture: descriptor,
      selectedItems: descriptor.shape.workingMemoryItems, context: { selectedTokens: descriptor.shape.maxSequenceLength } });
  });

  it("preserves the measured device receipt when retry restores Basic's original birth descriptor", async () => {
    const system = planner(32 * GIB, true);
    const deviceResources = { version: 1 as const, allowStorageSpill: true,
      autoIncreaseStorage: false, storageDirectories: [], allocations: [
        { deviceId: "ram:system", enabled: true, mode: "manual" as const, percent: 50, autoIncrease: false }
      ] };
    const selection = await system.plan({ ...request, architectureChoice: "basic", deviceResources });
    const original = validateBasicNativeArchitectureDescriptor(selection.nativeArchitecture);
    const retry = await system.planPendingBasicBuild({ ...DEFAULT_CONFIG, architectureChoice: "basic",
      workingMemoryMode: "manual", nativeArchitecture: original, workingMemorySlots: original.shape.workingMemoryItems,
      contextWindowTokens: original.shape.maxSequenceLength, storagePoolMode: "manual",
      storagePoolBytes: selection.resources.sharedStoragePoolBytes, deviceResources }, MIB);
    expect(retry.allowed, retry.blockers.join(" ")).toBe(true);
    expect(retry.nativeArchitecture?.sha256).toBe(original.sha256);
    expect(system.runtimeDeviceDeclarations(retry)).toEqual([]);
  });

  it("rechecks Basic retry spill capacity against its saved owner, not a fresh picker token", async () => {
    const seen: Array<{ brainId?: string; selectionId?: string }> = [];
    const system = planner(32 * GIB, true, async (_settings, _topology, context) => {
      seen.push(context);
      throw new Error("The saved spill folder is absent.");
    });
    const initial = await system.plan({ ...request, architectureChoice: "basic" });
    const descriptor = validateBasicNativeArchitectureDescriptor(initial.nativeArchitecture);
    const retry = await system.planPendingBasicBuild({ ...DEFAULT_CONFIG, architectureChoice: "basic",
      workingMemoryMode: "manual", nativeArchitecture: descriptor, workingMemorySlots: descriptor.shape.workingMemoryItems,
      contextWindowTokens: descriptor.shape.maxSequenceLength, storagePoolMode: "manual",
      storagePoolBytes: initial.resources.sharedStoragePoolBytes,
      deviceResources: { version: 1, allowStorageSpill: true, autoIncreaseStorage: false,
        storageDirectories: ["/fixture-external-drive"], allocations: [] } }, MIB, "saved-basic-owner");
    expect(seen).toEqual([{ brainId: "saved-basic-owner", selectionId: undefined }]);
    expect(retry.allowed).toBe(false);
    expect(retry.blockers.join(" ")).toMatch(/saved spill folder is absent/i);
    expect(retry.nativeArchitecture?.sha256).toBe(descriptor.sha256);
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
