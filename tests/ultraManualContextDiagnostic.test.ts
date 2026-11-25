/** One diagnostic over real planner arithmetic; no models, probes or saved Source. */
import { expect, it } from "vitest";
import { GIB, MIB, ResourcePlanner } from "../src/main/resourcePlanner";
import type { WorkingMemoryResourcePlan } from "../src/shared/types";

it("reports Auto versus Manual at the same Ultra context without a requested workspace size", async () => {
  const planner = new ResourcePlanner("/unused-in-pure-context-diagnostic", {
    readResources: async () => ({ totalMemoryBytes: 16 * GIB, availableMemoryBytes: 14 * GIB,
      diskTotalBytes: 256 * GIB, diskFreeBytes: 18 * GIB }),
    benchmark: async () => ({ measuredAt: "2026-11-07T00:00:00.000Z", sampleBytes: 4 * MIB,
      memoryBytesPerSecond: 12 * GIB, storageBytesPerSecond: 300 * MIB, cacheHit: true }),
    measurementCollector: async () => { throw new Error("No device/primitive probe is permitted in this DATA diagnostic"); }
  });
  const request = { mode: "auto" as const, architectureChoice: "ultra" as const, hardwareTier: "ultra-workstation" as const,
    acceleratorAvailable: true, systemRamMode: "auto" as const, storagePoolMode: "auto" as const, trainingSourceBytes: 0 };
  const auto = await planner.plan(request);
  const manualRequest = { ...request, mode: "manual" as const, requestedContextTokens: String(auto.context.selectedTokens) };
  const manual = await planner.plan(manualRequest);
  const summarize = (plan: WorkingMemoryResourcePlan) => ({ allowed: plan.allowed, blockers: plan.blockers,
    shape: plan.nativeArchitecture?.shape, sizing: plan.nativeArchitecture?.sizing,
    parameters: plan.resources.modelParameterCount, selectedItems: plan.selectedItems,
    context: plan.context, resources: plan.resources });
  console.log("ULTRA_CONTEXT_DIAGNOSTIC", JSON.stringify({ inputs: { ramGiB: 16, availableRamGiB: 14, freeDiskGiB: 18,
    request, manualRequest }, auto: summarize(auto), manual: summarize(manual) }));
  expect(auto.nativeArchitecture?.formatVersion).toBe(3);
  expect(manual.nativeArchitecture?.formatVersion).toBe(3);
  expect(manualRequest.requestedContextTokens).toBe(String(auto.context.selectedTokens));
  // This diagnostic does NOT assert equivalence or claim a corrected behavior.
});
