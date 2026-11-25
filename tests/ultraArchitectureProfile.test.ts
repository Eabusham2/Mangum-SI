/** Pure internal preflight fixtures: no native worker/model construction. */
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { GIB, MIB, ResourcePlanner, planWorkingMemory, type ResourceSnapshot, type StorageBenchmark } from "../src/main/resourcePlanner";
import { ultraArchitectureProfile, ultraContextGeometry, ULTRA_CHECKPOINT_READ_WINDOW_BYTES, type UltraSizingInput } from "../src/main/ultraArchitectureProfile";
import { makeUltraNativeArchitecture, ultraFreshInventory, validateUltraNativeArchitectureDescriptor, type UltraNativeArchitectureDescriptor } from "../src/main/ultraNativeArchitecture";
import type { DeviceResourceSettings, DeviceResourceTopology } from "../src/shared/deviceResources";

const saved = JSON.parse(readFileSync(new URL("./fixtures/ultra/native-architecture-v3.json", import.meta.url), "utf8"))[0] as UltraNativeArchitectureDescriptor;
const resources: ResourceSnapshot = { totalMemoryBytes: 32 * GIB, availableMemoryBytes: 24 * GIB,
  diskTotalBytes: 500 * GIB, diskFreeBytes: 200 * GIB };
const benchmark: StorageBenchmark = { measuredAt: "2026-10-26T12:00:00Z", sampleBytes: 4096,
  memoryBytesPerSecond: 20 * GIB, storageBytesPerSecond: GIB, cacheHit: true };
const sizing: UltraSizingInput = { hardwareTier: "ultra-workstation", workingMemoryItems: saved.shape.workingMemoryItems,
  selectedSystemRamBudgetBytes: 24 * GIB, runtimeBaselineReserveBytes: 256 * MIB, selectedStoragePoolBytes: 100 * GIB,
  measuredStorageBytesPerSecond: GIB, estimatedTrainingSourceBytes: 0, acceleratorAvailable: false,
  storagePoolMayGrow: true, baselineContextTokens: 16384 };
const settings: DeviceResourceSettings = { version: 1, allocations: [
  { deviceId: "ram:system", enabled: true, mode: "manual", percent: 47, autoIncrease: false }
], allowStorageSpill: true, autoIncreaseStorage: false, storageDirectories: [] };
function topology(gpu?: "mps" | "cuda"): DeviceResourceTopology {
  return { format: "omni-device-resource-topology", version: 1, measuredAt: benchmark.measuredAt, platform: "fixture", architecture: "fixture",
    links: [], measurementRequested: false, neuralModelConstructed: false, warnings: [], devices: [
      { id: "ram:system", label: "RAM", kind: "ram", backend: "cpu", executionDevice: "cpu", memoryGroupId: "ram:system",
        totalBytes: resources.totalMemoryBytes, availableBytes: resources.availableMemoryBytes, allocatedBytes: 0, reservedBytes: 0,
        unifiedMemory: false, nativeComputeSupported: true },
      ...(gpu ? [{ id: gpu === "mps" ? "mps:0" : "cuda:0", label: "GPU", kind: "gpu" as const, backend: gpu,
        executionDevice: gpu === "mps" ? "mps" : "cuda:0", memoryGroupId: gpu === "mps" ? "ram:system" : "cuda:0",
        totalBytes: gpu === "mps" ? resources.totalMemoryBytes : 80 * GIB,
        availableBytes: gpu === "mps" ? resources.availableMemoryBytes : 72 * GIB,
        allocatedBytes: 0, reservedBytes: 0, unifiedMemory: gpu === "mps", nativeComputeSupported: true }] : [])
    ] };
}
function planner(overrides: { resources?: ResourceSnapshot; benchmark?: StorageBenchmark; topology?: DeviceResourceTopology } = {}) {
  return new ResourcePlanner("/inert-ultra-preflight", { readResources: async () => overrides.resources ?? resources,
    benchmark: async () => overrides.benchmark ?? benchmark, deviceTopology: async () => overrides.topology ?? topology() });
}

describe("internal Ultra26 architecture/resource profile", () => {
  it("uses the complete real fresh inventory and preserves an existing descriptor byte-for-byte", () => {
    const source = structuredClone(saved), profile = ultraArchitectureProfile(sizing, source), value = ultraFreshInventory(saved.shape);
    expect(profile.nativeArchitecture).toEqual(saved); expect(profile.existingShapePreserved).toBe(true);
    source.shape.dModel = 128; source.sizing.changed = true;
    expect(profile.nativeArchitecture).toEqual(saved);
    expect(profile.packedTernaryWeightBytes).toBe(value.packedSignBytes);
    expect(profile.connectionStateBytes).toBe(value.packedStrengthBytes + value.packedResistanceBytes);
    expect(profile.packedLearnedStateBytes).toBe(value.packedLearnedStateBytes);
    expect(profile.exactLogicalParameterCount).toBe(value.logicalParameters + value.learnedCellControlCount);
    expect(profile.packedMetaplasticityReserveBytes).toBe(value.creditRemainderBytes + value.rowStabilityBytes
      + value.corticalCreditRemainderBytes + 16 * value.projectionOwners);
    expect(profile.pythonOwnerMetadataReserveBytes).toBeGreaterThan(value.ownerMetadataReserveBytes);
    expect(profile.packedPageMetadataReserveBytes).toBeGreaterThan(0);
    expect(profile.automaticTierRecommendation).toBe(false);
  });

  it("budgets actual tiled read/checkpoint windows separately from the whole largest owner", () => {
    const profile = ultraArchitectureProfile(sizing, saved);
    const plan = planWorkingMemory({ request: { mode: "manual", requestedItems: String(saved.shape.workingMemoryItems) },
      resources, benchmark, hardwareTier: "workstation", modelBytes: profile.checkpointTensorBytes,
      architectureProfile: profile, modelHiddenSize: profile.dModel, modelLayers: profile.layers,
      modelContextGeometry: ultraContextGeometry(saved.shape), maximumPackedOwnerBytes: profile.maximumProjectionBytes });
    expect(profile.checkpointReadWindowBytes).toBe(ULTRA_CHECKPOINT_READ_WINDOW_BYTES);
    expect(profile.minimumReadTileResidencyBytes).toBeGreaterThan(ULTRA_CHECKPOINT_READ_WINDOW_BYTES);
    expect(plan.resources.minimumLayerResidencyBytes).toBe(profile.minimumReadTileResidencyBytes);
    expect(plan.context.evidence.maximumPackedOwnerBytes).toBe(saved.inventory.maximumPackedOwnerBytes);
    expect(saved.inventory.maximumPackedOwnerBytes).toBeGreaterThan(saved.inventory.minimumPackedTileBytes);
    expect(plan.context.evidence.modelLayers).toBe(saved.shape.layers);
    expect(plan.context.evidence.estimatedKvActivationBytesPerToken).toBe(8 * saved.shape.layers * saved.shape.dModel
      + saved.inventory.corticalReadoutBytesPerToken);
  });

  it("sizes only explicit Ultra geometry within the same55/30/15 post-runtime envelope", () => {
    const profile = ultraArchitectureProfile({ ...sizing, workingMemoryItems: 64 });
    const value = profile.nativeArchitecture;
    expect(validateUltraNativeArchitectureDescriptor(value)).toEqual(value);
    expect(value.inventory).toEqual(ultraFreshInventory(value.shape));
    expect(value.inventory.regionalHeadOwners).toBe(14);
    expect(value.sizing.strengthLevels).toBe(26); expect(value.sizing.strengthBits).toBe(5);
    expect(value.sizing.corePartitionBytes).toBe(Math.floor((24 * GIB - 256 * MIB) * .55));
    expect(value.sizing.activityPartitionBytes).toBe(Math.floor((24 * GIB - 256 * MIB) * .30));
    expect(Number(value.sizing.corePartitionBytes) + Number(value.sizing.activityPartitionBytes)
      + Number(value.sizing.transferPartitionBytes)).toBe(24 * GIB - 256 * MIB);
    expect(profile.allocationFits).toBe(true);
    expect(value.sizing.isAutomaticTierRecommendation).toBe(false);
    expect(value.qualityEvidence).toBe("unmeasured-native-quality-deferred");
  });

  it("rejects invalid budgets/shape bindings instead of coercing or resizing them", () => {
    expect(() => ultraArchitectureProfile({ ...sizing, selectedSystemRamBudgetBytes: -1 })).toThrow("safe integer");
    expect(() => ultraArchitectureProfile({ ...sizing, workingMemoryItems: 1.5 })).toThrow("safe integer");
    expect(() => ultraArchitectureProfile({ ...sizing, workingMemoryItems: saved.shape.workingMemoryItems + 1 }, saved)).toThrow("geometry");
    expect(() => ultraArchitectureProfile(sizing, { ...saved, sha256: "0".repeat(64) })).toThrow("hash");
    const small = ultraArchitectureProfile({ ...sizing, selectedSystemRamBudgetBytes: 64 * MIB });
    expect(small.allocationFits).toBe(false);
  });

  it("returns a typed Ultra plan with the shared capacity-based RAM policy, not a legacy16 descriptor", async () => {
    const plan = await planner().planUltra({ hardwareTier: "ultra-workstation", mode: "auto" });
    expect(plan.allowed, plan.blockers.join("\n")).toBe(true);
    expect(plan.hardwareTier).toBe("ultra-workstation"); expect(plan.architecture.hardwareTier).toBe("ultra-workstation");
    expect(plan.nativeArchitecture.formatVersion).toBe(3);
    expect(plan.nativeArchitecture).toEqual(validateUltraNativeArchitectureDescriptor(plan.nativeArchitecture));
    expect(plan.resources.systemRamSharePercent).toBe(45);
    expect(plan.resources.systemRamBudgetBytes).toBe((32 * GIB - 2 * GIB) * .45);
    expect(plan.context.floorTokens).toBe(2_048);
    expect(plan.nativeArchitecture.shape.workingMemoryItems).toBe(plan.selectedItems);
    expect(plan.resources.minimumLayerResidencyBytes).toBe(plan.architecture.minimumReadTileResidencyBytes);
    expect(plan.context.evidence.maximumPackedOwnerBytes).toBe(plan.nativeArchitecture.inventory.maximumPackedOwnerBytes);
    expect(plan.runtimeQualificationIncomplete).toBe(false);
  });

  it("preserves existing learned geometry across new context/RAM settings and external pressure", async () => {
    const plan = await planner({ resources: { ...resources, availableMemoryBytes: 0 } }).planUltra({ hardwareTier: "ultra-workstation",
      mode: "manual", requestedItems: "1", requestedContextTokens: "16384", systemRamMode: "manual", systemRamSharePercent: 47 },
    { nativeArchitecture: saved, admissionScope: "existing-runtime" });
    expect(plan.allowed, plan.blockers.join("\n")).toBe(true);
    expect(plan.nativeArchitecture).toEqual(saved); expect(plan.selectedItems).toBe(saved.shape.workingMemoryItems);
    expect(plan.architecture.existingShapePreserved).toBe(true);
    expect(plan.context.selectedTokens).toBe(16384);
    expect(plan.resources.systemRamSharePercent).toBe(47);
    expect(plan.resources.currentOmniShortfallBytes).toBe(plan.resources.systemRamBudgetBytes);
  });

  it("blocks a physical/manual pool shortfall without shrinking a saved owner", async () => {
    const plan = await planner().planUltra({ hardwareTier: "ultra-workstation", mode: "manual", requestedItems: "1",
      storagePoolMode: "manual", storagePoolBytes: "1" }, { nativeArchitecture: saved });
    expect(plan.allowed).toBe(false); expect(plan.nativeArchitecture).toEqual(saved);
    expect(plan.blockers.some(value => /storage|pool/i.test(value))).toBe(true);
    await expect(planner().planUltra({ hardwareTier: "ultra-workstation", mode: "auto" },
      { nativeArchitecture: { ...saved, sha256: "0".repeat(64) } })).rejects.toThrow("hash");
  });

  it("does not impose fresh construction copies/future growth on an existing runtime", async () => {
    const plan = await planner().planUltra({ hardwareTier: "ultra-workstation", mode: "manual", requestedItems: "1",
      requestedContextTokens: "16384", storagePoolMode: "manual", storagePoolBytes: String(GIB) },
    { nativeArchitecture: saved, admissionScope: "existing-runtime" });
    expect(plan.allowed, plan.blockers.join("\n")).toBe(true);
    expect(plan.nativeArchitecture).toEqual(saved); expect(plan.resources.sharedStoragePoolBytes).toBe(GIB);
  });

  it("retains exact main-owned device-plan custody and selected RAM overrides", async () => {
    const host = planner(), result = await host.planUltra({ hardwareTier: "ultra-workstation", mode: "auto", deviceResources: settings });
    expect(result.allowed, result.blockers.join("\n")).toBe(true);
    expect(result.resources.systemRamSharePercent).toBe(47);
    expect(host.runtimeDeviceDeclarations(result)).toEqual([]);
    expect(() => host.runtimeDeviceDeclarations({ ...result })).toThrow("unchanged main-measured");
    result.deviceResources!.budgets[0]!.ceilingBytes += 1;
    expect(() => host.runtimeDeviceDeclarations(result)).toThrow("unchanged main-measured");
  });

  it("admits measured MPS without the retired development-policy block or double-counting unified memory", async () => {
    const host = planner({ topology: topology("mps") });
    const plan = await host.planUltra({ hardwareTier: "ultra-workstation", mode: "auto", deviceResources: settings });
    expect(plan.deviceResources!.physicalMemoryCapacityBytes).toBe(32 * GIB);
    expect(plan.deviceResources!.selectedMemoryCapacityBytes).toBe(plan.resources.systemRamBudgetBytes);
    expect(plan.context.evidence.retainedDeviceContextBytes).toBe(0);
    expect(plan.runtimeQualificationIncomplete).toBe(false); expect(plan.allowed, plan.blockers.join("\n")).toBe(true);
    expect(plan.blockers.some(value => /MPS operators.*host/.test(value))).toBe(false);
    expect(host.runtimeDeviceDeclarations(plan)).toEqual([{ deviceId: "mps:0", executionDevice: "mps",
      memoryGroupId: "ram:system", ceilingBytes: plan.deviceResources!.budgets.find(budget => budget.deviceId === "mps:0")!.ceilingBytes,
      sharedWithRam: true }]);
  });

  it("blocks enabled CUDA rather than authorizing legacy fallback or projected context capacity", async () => {
    const host = planner({ topology: topology("cuda") });
    const plan = await host.planUltra({ hardwareTier: "ultra-workstation", mode: "auto", deviceResources: settings });
    expect(plan.allowed).toBe(false); expect(plan.runtimeQualificationIncomplete).toBe(true);
    expect(plan.context.evidence.retainedDeviceContextBytes).toBe(0);
    expect(plan.blockers.some(value => /no verified Ultra operation transport/.test(value))).toBe(true);
    expect(() => host.runtimeDeviceDeclarations(plan)).toThrow("blocked");
  });

  it("issues default-enabled verified CUDA operation grants without native-home or retained-context credit", async () => {
    const observed = topology("cuda"), accelerator = observed.devices[1]!;
    accelerator.nativeComputeSupported = false;
    accelerator.tensorStorageSupported = true;
    const host = planner({ topology: observed });
    const plan = await host.planUltra({ hardwareTier: "ultra-workstation", mode: "auto", deviceResources: settings });
    expect(plan.allowed, plan.blockers.join("\n")).toBe(true);
    expect(plan.runtimeQualificationIncomplete).toBe(false);
    expect(plan.context.evidence.retainedDeviceContextBytes).toBe(0);
    expect(plan.deviceResources!.projectedContextMaximumTokens).toBeLessThanOrEqual(plan.context.maximumTokens);
    expect(host.runtimeDeviceDeclarations(plan)).toEqual([expect.objectContaining({ deviceId: "cuda:0",
      executionDevice: "cuda:0", memoryGroupId: "cuda:0", sharedWithRam: false })]);
    expect(accelerator.nativeComputeSupported).toBe(false);
  });

  it("fails selected-device measurement closed and never grants from an unmeasured plan", async () => {
    const host = new ResourcePlanner("/inert-ultra-preflight", { readResources: async () => resources, benchmark: async () => benchmark });
    const plan = await host.planUltra({ hardwareTier: "ultra-workstation", mode: "auto", deviceResources: settings });
    expect(plan.allowed).toBe(false); expect(plan.blockers.some(value => /hardware discovery/.test(value))).toBe(true);
    expect(() => host.runtimeDeviceDeclarations(plan)).toThrow("blocked");
  });

  it("keeps ordinary default policy out of the Ultra path", async () => {
    const host = planner();
    const old = await host.plan({ mode: "auto" }, { hardwareTier: "workstation", modelBytes: GIB });
    expect(old.hardwareTier).toBe("workstation"); expect(old.architecture).toBeUndefined();
    expect(old).not.toHaveProperty("runtimeQualificationIncomplete");
    const tiny = makeUltraNativeArchitecture(saved.shape, { inertTest: true });
    expect(tiny.runtimeProfile).toBe("native-ultra26-overlapping-cortex-v1");
  });
});
