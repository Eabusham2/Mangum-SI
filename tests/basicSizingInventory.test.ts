import { describe, expect, it } from "vitest";
import { basicRamFirstNativeArchitectureProfile } from "../src/main/omniArchitectureProfile";
import { basicSizingInventory } from "../src/main/basicSizingInventory";

const gib = 1024 ** 3;
const input = { architectureChoice: "basic" as const, hardwareTier: "personal" as const,
  workingMemoryItems: 2048, selectedSystemRamBudgetBytes: 8 * gib, runtimeBaselineReserveBytes: 256 * 1024 ** 2,
  selectedStoragePoolBytes: 32 * gib, measuredStorageBytesPerSecond: gib,
  estimatedTrainingSourceBytes: 0, acceleratorAvailable: false, seed: 11 };

describe("NEW Basic Auto sizing DATA only; no neural model or device proof", () => {
  it("keeps the explicit Basic choice and a new 2048-token minimum", () => {
    const profile = basicRamFirstNativeArchitectureProfile({ ...input, baselineContextTokens: 1 });
    expect(profile.architectureChoice).toBe("basic");
    expect(profile.nativeArchitecture.formatVersion).toBe(6);
    expect(profile.nativeArchitecture.shape.maxSequenceLength).toBe(2048);
    expect(profile.nativeArchitecture.sizing.baselineContextTokens).toBe(2048);
    expect(profile.nativeArchitecture.sizing.fitsPhysicalTarget).toBe(true);
  });
  it("charges actual radix3 codes plus independent shared scales and separate convolution bias owners", () => {
    const profile = basicRamFirstNativeArchitectureProfile(input), plan = profile.nativeArchitecture.constructorPlan;
    expect(profile.packedTernaryWeightBytes).toBe(plan.counts.packedCodeBytes);
    expect(profile.sharedScaleBytes).toBe(plan.counts.sharedScaleBytes);
    expect(profile.packedLearnedStateBytes).toBe(plan.counts.packedLearnedPayloadBytes);
    expect(profile.packedLearnedStateBytes).toBe(profile.packedTernaryWeightBytes + profile.sharedScaleBytes);
    expect(plan.owners.filter(owner => owner.qualifiedName.endsWith(".bias_values.owner"))).toHaveLength(18);
    expect(profile.connectionStateBytes).toBe(0); expect(profile.packedMetaplasticityReserveBytes).toBe(0);
  });
  it("includes real per-owner windows/control, domain framing and empty plain-memory metadata reservations", () => {
    const profile = basicRamFirstNativeArchitectureProfile(input), plan = profile.nativeArchitecture.constructorPlan;
    const expected = plan.counts.packedOwners * plan.scratch.ownerControlReservationBytes
      + plan.scratch.domainBaseControlReservationBytes + plan.scratch.nonweightConstructorReservationBytes
      + plan.scratch.nonModuleMemoryControlReservationBytes;
    expect(profile.pythonOwnerMetadataReserveBytes).toBe(expected);
    expect(profile.nativeArchitecture.sizing.ownerReadWindowReservationBytes).toBe(plan.counts.packedOwners * 65536);
    expect(profile.workspaceConnectionStateBytes).toBe(0);
    expect(profile.nativeArchitecture.sizing.freshRecurrentLearnedBlocks).toBe(0);
    expect(profile.residentInferenceStateBytes).toBeGreaterThan(profile.packedLearnedStateBytes + expected);
  });
  it("prices LTC and CfC from their actual finite constructor plans", () => {
    for (const liquidMode of ["cfc", "ltc"] as const) {
      const profile = basicRamFirstNativeArchitectureProfile({ ...input, liquidMode, liquidSteps: 5 });
      const plan = profile.nativeArchitecture.constructorPlan;
      expect(plan.counts.packedOwners).toBe((liquidMode === "cfc" ? 110 : 112) + 6 * profile.layers);
      expect(profile.nativeArchitecture.shape.liquidSteps).toBe(5);
      expect(basicSizingInventory(profile.nativeArchitecture.shape, 11).inventory.packedLearnedStateBytes)
        .toBe(profile.packedLearnedStateBytes);
    }
  });
  it("uses the same headroom search for a larger explicit context without borrowing legacy timing/device evidence", () => {
    const normal = basicRamFirstNativeArchitectureProfile(input);
    const longer = basicRamFirstNativeArchitectureProfile({ ...input, baselineContextTokens: 16384 });
    expect(longer.nativeArchitecture.shape.maxSequenceLength).toBe(16384);
    expect(longer.dModel).toBeLessThanOrEqual(normal.dModel);
    const sizing = longer.nativeArchitecture.sizing;
    expect(sizing.legacyPrimitiveTimingReused).toBe(false);
    expect(sizing.packedForwardIntegerResultDtype).toBe("not-used-native-f32-output");
    expect(sizing.fullIntegrationVerified).toBe(false); expect(sizing.deviceFitVerified).toBe(false);
    expect(sizing.publicArchitectureAvailable).toBe(false); expect(sizing.workingSetIsOsRssGuarantee).toBe(false);
  });
  it("refuses an impossible Basic baseline and never substitutes another chosen architecture", () => {
    expect(() => basicRamFirstNativeArchitectureProfile({ ...input, selectedSystemRamBudgetBytes: 1024 ** 2,
      runtimeBaselineReserveBytes: 0 })).toThrow(/2048-context minimum/);
    expect(() => basicRamFirstNativeArchitectureProfile({ ...input, architectureChoice: "standard" } as never))
      .toThrow(/explicit architecture choice/);
  });
});
