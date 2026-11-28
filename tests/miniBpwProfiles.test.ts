import { expect, it } from "vitest";
import { makeMiniNativeArchitecture, validateMiniNativeArchitectureDescriptor, type MiniRuntimeProfile } from "../src/main/miniNativeArchitecture";
import { requireWorkingMemoryPlanRequest } from "../src/main/resourcePlanRequest";
import { GIB, MIB, ResourcePlanner } from "../src/main/resourcePlanner";
import { DEFAULT_CONFIG, type BrainConfig } from "../src/shared/types";

const shape = { dModel: 192, layers: 6, feedForward: 576, nHeads: 8, vsaDimensions: 768, routerNeurons: 192,
  modalityChannels: 24, imageSize: 16, audioSamples: 1024, videoFrames: 4, workingMemoryItems: 32,
  workspaceLatents: 8, vocabSize: 261, maxSequenceLength: 2048, liquidSteps: 3, liquidMode: "cfc" };
const current = "native-mini-littlebit-f16-pooled-v1";
const compact = "native-mini-littlebit-f16-transformer-010-v1" as MiniRuntimeProfile;
const precise = "native-mini-littlebit-f16-transformer-055-v1" as MiniRuntimeProfile;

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
