import { expect, it } from "vitest";
import { GIB, MIB, ResourcePlanner, planWorkingMemory } from "../src/main/resourcePlanner";
import { ultraArchitectureProfile, ultraContextGeometry } from "../src/main/ultraArchitectureProfile";

it("keeps a valid resident Ultra Auto window valid when only that same context is selected manually", async () => {
  const planner = new ResourcePlanner("/unused-in-pure-context-placement-check", {
    readResources: async () => ({ totalMemoryBytes: 16 * GIB, availableMemoryBytes: 14 * GIB,
      diskTotalBytes: 256 * GIB, diskFreeBytes: 18 * GIB }),
    benchmark: async () => ({ measuredAt: "2026-11-07T00:00:00.000Z", sampleBytes: 4 * MIB,
      memoryBytesPerSecond: 12 * GIB, storageBytesPerSecond: 300 * MIB, cacheHit: true }),
    measurementCollector: async () => { throw new Error("No device/primitive probe is allowed"); }
  });
  const request = { mode: "auto" as const, architectureChoice: "ultra" as const, hardwareTier: "ultra-workstation" as const,
    acceleratorAvailable: true, systemRamMode: "auto" as const, storagePoolMode: "auto" as const, trainingSourceBytes: 0 };
  const auto = await planner.plan(request);
  const manual = await planner.plan({ ...request, mode: "manual", requestedContextTokens: String(auto.context.selectedTokens) });
  const summary = (plan: typeof auto) => ({ allowed: plan.allowed, blockers: plan.blockers,
    shape: plan.nativeArchitecture?.shape, count: plan.resources.modelParameterCount, items: plan.selectedItems,
    selected: plan.context.selectedTokens, maximum: plan.context.maximumTokens,
    evidence: plan.context.evidence });
  console.log("CONTEXT_PLACEMENT_REGRESSION", JSON.stringify({ auto: summary(auto), manual: summary(manual) }));
  expect(auto.allowed, auto.blockers.join(" ")).toBe(true);
  expect(auto.context.selectedTokens).toBeGreaterThan(0);
  expect(manual.allowed, manual.blockers.join(" ")).toBe(true);
  expect(manual.context.selectedTokens).toBe(auto.context.selectedTokens);
  expect(manual.context.maximumTokens).toBeGreaterThanOrEqual(auto.context.selectedTokens);
  expect(manual.nativeArchitecture?.formatVersion).toBe(3);
  expect(manual.nativeArchitecture?.shape).toEqual(auto.nativeArchitecture?.shape);
  expect(manual.selectedItems).toBe(auto.selectedItems);
  expect(manual.resources.modelParameterCount).toBe(auto.resources.modelParameterCount);
  expect(manual.context.evidence.manualCoreRebalance).toBe(false);
});

it("retains the minimum-core paging fallback when useful and still refuses an insufficient physical drive", () => {
  // Genuine constructor-inventory DATA from its real pure factory, not a
  // saved descriptor, Source or neural model. Large scalar drive capacity
  // isolates the RAM-index bound; no corresponding allocation occurs.
  const profile = ultraArchitectureProfile({ hardwareTier: "ultra-workstation", workingMemoryItems: 32,
    selectedSystemRamBudgetBytes: 8 * GIB, runtimeBaselineReserveBytes: 256 * MIB,
    selectedStoragePoolBytes: 32768 * GIB, measuredStorageBytesPerSecond: 300 * MIB,
    estimatedTrainingSourceBytes: 0, acceleratorAvailable: true, baselineContextTokens: 2048 });
  const input = { request: { mode: "auto" as const, systemRamMode: "manual" as const, systemRamSharePercent: 85,
      storagePoolMode: "auto" as const, acceleratorAvailable: true }, hardwareTier: "workstation" as const,
    resources: { totalMemoryBytes: 16 * GIB, availableMemoryBytes: 14 * GIB,
      diskTotalBytes: 65536 * GIB, diskFreeBytes: 32768 * GIB },
    benchmark: { measuredAt: "2026-11-07T00:00:00Z", sampleBytes: 4 * MIB,
      memoryBytesPerSecond: 12 * GIB, storageBytesPerSecond: 300 * MIB, cacheHit: true },
    architectureProfile: profile, modelBytes: profile.checkpointTensorBytes, modelHiddenSize: profile.dModel,
    modelLayers: profile.layers, modelContextGeometry: ultraContextGeometry(profile.nativeArchitecture.shape),
    modelWorkspaceSlots: profile.workspaceLatents, maximumPackedOwnerBytes: profile.maximumProjectionBytes,
    nonpackedControlBytes: profile.nonpackedControlBytes, modelUpdateScratchBytes: profile.packedUpdateScratchBytes };
  const balanced = planWorkingMemory(input);
  const requested = balanced.context.maximumTokens + 256;
  const manualInput = { ...input, request: { ...input.request, mode: "manual" as const, requestedContextTokens: String(requested) } };
  const paged = planWorkingMemory(manualInput);
  const blocked = planWorkingMemory({ ...manualInput, resources: { ...input.resources, diskFreeBytes: 4 * GIB } });
  console.log("CONTEXT_FALLBACK_REGRESSION", JSON.stringify({ requested, balancedMaximum: balanced.context.maximumTokens,
    paged: { allowed: paged.allowed, maximum: paged.context.maximumTokens, selected: paged.context.selectedTokens,
      minimumCore: paged.context.evidence.manualCoreRebalance, blockers: paged.blockers },
    blocked: { allowed: blocked.allowed, maximum: blocked.context.maximumTokens, blockers: blocked.blockers } }));
  expect(balanced.allowed, balanced.blockers.join(" ")).toBe(true);
  expect(paged.allowed, paged.blockers.join(" ")).toBe(true);
  expect(paged.context.evidence.manualCoreRebalance).toBe(true);
  expect(paged.context.selectedTokens).toBe(requested);
  expect(paged.context.maximumTokens).toBeGreaterThan(balanced.context.maximumTokens);
  expect(blocked.allowed).toBe(false);
  expect(blocked.context.maximumTokens).toBeLessThan(requested);
});
