import { expect, it } from "vitest";
import { makeMiniNativeArchitecture, validateMiniNativeArchitectureDescriptor, type MiniRuntimeProfile } from "../src/main/miniNativeArchitecture";
import { requireWorkingMemoryPlanRequest } from "../src/main/resourcePlanRequest";
import { GIB, MIB, ResourcePlanner } from "../src/main/resourcePlanner";
import { runtimeRamAdmission } from "../src/main/runtimeRamAdmission";
import { DEFAULT_CONFIG, type BrainConfig } from "../src/shared/types";
import type { DeviceResourceTopology } from "../src/shared/deviceResources";
import { commonMiniBpwForRegions, miniArchitectureLabel, miniBpwPresetsForRegions } from "../src/shared/miniBpw";

const shape = { dModel: 192, layers: 6, feedForward: 576, nHeads: 8, vsaDimensions: 768, routerNeurons: 192,
  modalityChannels: 24, imageSize: 16, audioSamples: 1024, videoFrames: 4, workingMemoryItems: 32,
  workspaceLatents: 8, vocabSize: 261, maxSequenceLength: 2048, liquidSteps: 3, liquidMode: "cfc" };
const current = "native-mini-littlebit-f16-pooled-v1";
const compact = "native-mini-littlebit-f16-transformer-010-v1" as MiniRuntimeProfile;
const precise = "native-mini-littlebit-f16-transformer-055-v1" as MiniRuntimeProfile;

it("shows the known presets on a merged card without implying one combined BPW", () => {
  const low = makeMiniNativeArchitecture(shape, "workstation", 7, compact);
  const high = makeMiniNativeArchitecture(shape, "workstation", 7, precise);
  expect(miniArchitectureLabel(commonMiniBpwForRegions([low, low]))).toBe("Mini · 0.10 BPW");
  expect(miniArchitectureLabel(commonMiniBpwForRegions([high, high, high]))).toBe("Mini · 0.55 BPW");
  expect(commonMiniBpwForRegions([low, high])).toBeUndefined();
  const mixed = miniBpwPresetsForRegions([high, low, high]);
  expect(mixed).toEqual(["0.10", "0.55"]);
  expect(miniArchitectureLabel(undefined, mixed)).toBe("Mini · 0.10 / 0.55 BPW");
  expect(miniArchitectureLabel(undefined, miniBpwPresetsForRegions([low, undefined]))).toBe("Mini");
});

it("keeps the existing packed birth and physically prices both new transformer targets", () => {
  const center = makeMiniNativeArchitecture(shape, "workstation", 7, current);
  expect(center.sizing.artifactPayloadBytes).toBe(238_213);
  expect(center.sizing.transformerPackedBytes).toBeUndefined();
  const low = validateMiniNativeArchitectureDescriptor(makeMiniNativeArchitecture(shape, "workstation", 7, compact));
  expect(low.sizing).toMatchObject({ referenceBitsPerWeightNumerator: 1, referenceBitsPerWeightDenominator: 10,
    transformerLogicalWeightCount: 2_875_392, referenceBudgetBytes: 35_942 });
  expect(low.sizing.transformerPackedBytes).toBeGreaterThan(35_000);
  expect(low.sizing.transformerPackedBytes).toBeLessThanOrEqual(35_942);
  expect(low.sizing.artifactPayloadBytes).toBeLessThan(center.sizing.artifactPayloadBytes);
  const high = validateMiniNativeArchitectureDescriptor(makeMiniNativeArchitecture(shape, "workstation", 7, precise));
  expect(high.sizing).toMatchObject({ referenceBitsPerWeightNumerator: 11, referenceBitsPerWeightDenominator: 20,
    transformerLogicalWeightCount: 2_875_392, transformerPackedBytes: 197_592 });
  expect(high.sizing.artifactPayloadBytes).toBeGreaterThan(center.sizing.artifactPayloadBytes);
});

it("carries the Mini preset through the authoritative request parser and rejects other architectures", () => {
  expect(requireWorkingMemoryPlanRequest({ mode: "auto", architectureChoice: "mini", miniBpw: "0.10" }))
    .toMatchObject({ architectureChoice: "mini", miniBpw: "0.10" });
  expect(() => requireWorkingMemoryPlanRequest({ mode: "auto", architectureChoice: "mini", miniBpw: 0.10 })).toThrow();
  expect(() => requireWorkingMemoryPlanRequest({ mode: "auto", architectureChoice: "basic", miniBpw: "0.55" })).toThrow();
});

it("rejects a stored Mini BPW that disagrees with the sealed profile for Saved and pending Build planning", async () => {
  const planner = new ResourcePlanner("/unused-mini-bpw-planner", {
    readResources: async () => { throw new Error("Unexpected resource probe"); }
  });
  const config: BrainConfig = { ...DEFAULT_CONFIG, architectureChoice: "mini", miniBpw: "0.55",
    nativeArchitecture: makeMiniNativeArchitecture(shape, "workstation", 7, compact),
    workingMemorySlots: shape.workingMemoryItems, contextWindowTokens: shape.maxSequenceLength, storagePoolBytes: 3 * GIB };
  await Promise.all([
    expect(planner.plan({ mode: "auto", brainId: "saved-mini" },
      { config, brainDirectory: "/unused-mini-bpw-planner/saved-mini", admissionScope: "existing-runtime" }))
      .rejects.toThrow(/BPW profile/),
    expect(planner.planPendingMiniBuild(config, 0)).rejects.toThrow(/BPW profile/)
  ]);
});

it("prices the selected Mini preset without changing the born geometry or claiming device placement", async () => {
  const planner = new ResourcePlanner("/unused-mini-bpw-planner", {
    readResources: async () => ({ totalMemoryBytes: 16 * GIB, availableMemoryBytes: 14 * GIB,
      diskTotalBytes: 256 * GIB, diskFreeBytes: 24 * GIB }),
    benchmark: async () => ({ measuredAt: "2026-11-27T00:00:00Z", sampleBytes: 4 * MIB,
      memoryBytesPerSecond: 12 * GIB, storageBytesPerSecond: 300 * MIB, cacheHit: true })
  });
  for (const [miniBpw, runtimeProfile, bytes] of [
    ["0.10", compact, 185_525], ["0.30", current, 238_213], ["0.55", precise, 347_215]
  ] as const) {
    const request = requireWorkingMemoryPlanRequest({ mode: "manual", architectureChoice: "mini", miniBpw,
      requestedItems: "32", requestedContextTokens: "2048", storagePoolMode: "manual", storagePoolBytes: String(3 * GIB) });
    const plan = await planner.plan(request, { enforceContextFloor: true });
    expect(plan.allowed).toBe(true);
    expect(plan.nativeArchitecture).toMatchObject({ runtimeProfile, shape: { dModel: 192, layers: 6 },
      sizing: { artifactPayloadBytes: bytes } });
    expect(plan.context.evidence.acceleratorAvailable).toBe(false);
  }
});

it("prices a fixed Mini Build and retry with an opted-in Main RAM ceiling", async () => {
  const planner = new ResourcePlanner("/unused-mini-ram-planner", {
    readResources: async () => ({ totalMemoryBytes: 2 * GIB, availableMemoryBytes: 2 * GIB,
      diskTotalBytes: 256 * GIB, diskFreeBytes: 24 * GIB }),
    benchmark: async () => ({ measuredAt: "2026-11-27T00:00:00Z", sampleBytes: 4 * MIB,
      memoryBytesPerSecond: 12 * GIB, storageBytesPerSecond: 300 * MIB, cacheHit: true })
  });
  const deviceResources = (autoIncrease: boolean) => ({ version: 1 as const, allowStorageSpill: false,
    autoIncreaseStorage: false, storageDirectories: [], allocations: [
      { deviceId: "ram:system", enabled: true, mode: "manual" as const, percent: 30, autoIncrease }
    ] });
  const request = { mode: "manual" as const, architectureChoice: "mini" as const, requestedItems: "32",
    requestedContextTokens: "8192", storagePoolMode: "manual" as const, storagePoolBytes: String(4 * GIB) };
  const baseline = await planner.plan({ ...request, deviceResources: deviceResources(false) });
  expect(baseline.allowed).toBe(false);
  const plan = await planner.plan({ ...request, deviceResources: deviceResources(true) });
  expect(plan.blockers).toEqual([]);
  expect(plan.nativeArchitecture?.shape).toMatchObject({ dModel: 192, layers: 6, workingMemoryItems: 32, maxSequenceLength: 8192 });
  expect(plan.resources.systemRamSharePercent).toBe(30);
  expect(plan.resources.systemRamBudgetBytes).toBeGreaterThan(baseline.resources.systemRamBudgetBytes);
  expect(runtimeRamAdmission(plan)).toMatchObject({ autoIncrease: true, mode: "auto", maximumBytes: plan.resources.safeRamPoolBytes,
    minimumBytes: plan.resources.systemRamBudgetBytes });
  expect(planner.runtimeDeviceDeclarations(plan)).toEqual([]);
  const retry = await planner.planPendingMiniBuild({ ...DEFAULT_CONFIG, architectureChoice: "mini", workingMemoryMode: "manual",
    storagePoolMode: "manual", storagePoolBytes: plan.resources.sharedStoragePoolBytes, nativeArchitecture: plan.nativeArchitecture,
    workingMemorySlots: 32, contextWindowTokens: 8192, deviceResources: deviceResources(true) }, 0);
  expect(retry.allowed).toBe(true);
  expect(retry.nativeArchitecture?.sha256).toBe(plan.nativeArchitecture?.sha256);
  expect(runtimeRamAdmission(retry)).toEqual(runtimeRamAdmission(plan));
});

it("prices an authorized Mini Extended Build drive and rechecks the claimed owner on retry", async () => {
  const deviceResources = { version: 1 as const, allowStorageSpill: true,
    autoIncreaseStorage: true, storageDirectories: ["/reviewed-drive"], allocations: [] };
  const selected = "trusted-picker-selection", owner = "claimed-fixture-owner";
  const topology: DeviceResourceTopology = { format: "omni-device-resource-topology", version: 1, measuredAt: new Date(0).toISOString(),
    platform: "fixture", architecture: "fixture", measurementRequested: false, neuralModelConstructed: false, devices: [], links: [], warnings: [] };
  let granted = true;
  const planner = new ResourcePlanner("/unused-mini-drive-planner", {
    readResources: async () => ({ totalMemoryBytes: 16 * GIB, availableMemoryBytes: 14 * GIB,
      diskTotalBytes: 256 * GIB, diskFreeBytes: 24 * GIB }),
    benchmark: async () => ({ measuredAt: "2026-11-27T00:00:00Z", sampleBytes: 4 * MIB,
      memoryBytesPerSecond: 12 * GIB, storageBytesPerSecond: 768 * MIB, cacheHit: true }),
    deviceTopology: async () => topology,
    spillCapacity: async (_settings, _topology, scope) => {
      if (!granted || (scope.selectionId !== selected && scope.brainId !== owner)) throw new Error("Selected drive authorization is missing.");
      return { authorized: true, groups: [{ physicalGroup: "reviewed-external", ceilingBytes: 24 * GIB, availableBytes: 24 * GIB,
        allocationUnitBytes: 4096, allocatedBytes: 0, unmaterializedPromiseBytes: 0, pendingBytes: 0, ownerBytes: 0, primaryVolume: false }],
        largestSharedPoolBytes: 0, sharedUsedBytes: 0, sharedPendingBytes: 0, ownerBytes: 0 };
    }
  });
  const request = { mode: "extended" as const, architectureChoice: "mini" as const,
    systemRamMode: "manual" as const, systemRamSharePercent: 30, deviceResources };
  await expect(planner.plan(request)).resolves.toMatchObject({ allowed: false });
  const plan = await planner.plan({ ...request, spillPoolSelectionId: selected });
  expect(plan.blockers).toEqual([]);
  const training = planner.requireMiniTrainingSpillPlan(plan)!;
  expect(training).toBeDefined();
  expect(training.activationStorageBytes).toBeGreaterThan(0);
  expect(plan.offload.modelOffloadScratchBytes).toBe(training.modelStorageBytes + training.privateStorageBytes + training.activationStorageBytes);
  expect(plan).toMatchObject({ allowed: true, diskSpace: { maximumWorkingMemorySpillBytes: 0 },
    offload: { modelSpillBytes: 0, pagedMemoryItems: 0 }, deviceResources: { appliedStorage: { groups: [{ memoryGroupId: "reviewed-external" }] } } });
  const config: BrainConfig = { ...DEFAULT_CONFIG, architectureChoice: "mini", workingMemoryMode: "extended", extendedWorkingMemory: true,
    systemRamMode: "manual", systemRamSharePercent: 30, deviceResources, nativeArchitecture: plan.nativeArchitecture,
    workingMemorySlots: plan.selectedItems, contextWindowTokens: plan.context.selectedTokens, storagePoolBytes: plan.resources.sharedStoragePoolBytes,
    memoryOffloadBytes: plan.resources.configuredMemorySpillBytes, contextOffloadBudgetBytes: plan.context.evidence.contextOffloadBudgetBytes };
  const retry = await planner.planPendingMiniBuild(config, 0, owner);
  expect(retry).toMatchObject({ allowed: true, nativeArchitecture: plan.nativeArchitecture, resources: { sharedStoragePoolBytes: config.storagePoolBytes } });
  granted = false;
  await expect(planner.planPendingMiniBuild(config, 0, owner)).rejects.toThrow(/authorization is missing/i);
});
