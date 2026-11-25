import { describe, expect, it } from "vitest";
import { initialLearningDevelopment, INITIAL_LEARNING_SEED_POLICY } from "../src/main/initialLearningDevelopment";
import { basicRamFirstNativeArchitectureProfile, standardRamFirstNativeArchitectureProfile,
  type NativeSizingInput } from "../src/main/omniArchitectureProfile";
import { ultraArchitectureProfile, type UltraSizingInput } from "../src/main/ultraArchitectureProfile";
import { ultraProjectionInventory } from "../src/main/ultraNativeInventory";

const MIB = 1024 ** 2, GIB = 1024 ** 3;
const material = { bakedBytes: 2 * MIB, selectedBytes: 64 * MIB, completeness: "complete" as const };
const input: NativeSizingInput = {
  hardwareTier: "personal", workingMemoryItems: 4096,
  selectedSystemRamBudgetBytes: 32 * GIB, runtimeBaselineReserveBytes: 512 * MIB,
  selectedStoragePoolBytes: 256 * GIB, measuredStorageBytesPerSecond: GIB,
  estimatedTrainingSourceBytes: material.selectedBytes, acceleratorAvailable: false,
  baselineContextTokens: 2048, initialLearningMaterials: material
};
const ultra = (overrides: Partial<UltraSizingInput> = {}): UltraSizingInput => ({
  ...input, hardwareTier: "ultra-workstation", storagePoolMayGrow: true, ...overrides
});
const counts = (profile: ReturnType<typeof standardRamFirstNativeArchitectureProfile> | ReturnType<typeof ultraArchitectureProfile>) => [
  profile.exactLogicalParameterCount, profile.exactPackedProjectionParameterCount,
  profile.exactPackedTableParameterCount, profile.exactPackedTernaryParameterCount,
  profile.packedLearnedStateBytes, profile.workspaceLatents
];

describe("initial material developmental seed (data-only arithmetic)", () => {
  it("uses a nonzero engineering scaffold and discloses what corpus bytes do not prove", () => {
    const empty = initialLearningDevelopment({ bakedBytes: 0, selectedBytes: 0, completeness: "complete" });
    expect(empty.shape).toMatchObject({ dModel: 64, layers: 2, workspaceLatents: 8, workingMemoryItems: 32, vocabSize: 261 });
    expect(empty.provenance).toMatchObject({ initialLearningSeedPolicy: INITIAL_LEARNING_SEED_POLICY,
      desiredBirthGeometryUsesRcc: false, semanticCapacityRequirementKnown: false,
      futureGrowthRequirementKnown: false, initialLearningSeedIsHumanExact: false });
    expect(empty.provenance.initialLearningSeedUncertainty).toContain("engineering-heuristic");
  });

  it("uses both baked and selected material and preserves exact workload-band boundaries", () => {
    const before = initialLearningDevelopment({ bakedBytes: MIB - 1, selectedBytes: 0, completeness: "complete" });
    const at = initialLearningDevelopment({ bakedBytes: MIB - 1, selectedBytes: 1, completeness: "complete" });
    expect(before.provenance.initialLearningWorkloadBand).toBe(0);
    expect(at.provenance.initialLearningWorkloadBand).toBe(1);
    expect(at.shape.dModel).toBe(96);
    expect(at.shape).toEqual(initialLearningDevelopment({ bakedBytes: 0, selectedBytes: MIB, completeness: "complete" }).shape);
    const larger = initialLearningDevelopment({ bakedBytes: 2 * MIB, selectedBytes: 4 * GIB, completeness: "estimated" });
    expect(larger.shape.dModel).toBeGreaterThan(at.shape.dModel);
    expect(larger.shape.layers).toBeGreaterThan(at.shape.layers);
    expect(larger.shape.workspaceLatents).toBeGreaterThan(at.shape.workspaceLatents);
    expect(larger.provenance.initialLearningInventoryCompleteness).toBe("estimated");
  });

  it("keeps Standard shape and exact inventory fixed across RCC, context, hardware and device changes", () => {
    const baseline = standardRamFirstNativeArchitectureProfile(input);
    for (const change of [
      { hardwareTier: "micro" as const, workingMemoryItems: 1, selectedSystemRamBudgetBytes: MIB,
        runtimeBaselineReserveBytes: MIB, selectedStoragePoolBytes: 0, baselineContextTokens: 65_536 },
      { hardwareTier: "workstation" as const, workingMemoryItems: 1_000_000,
        selectedSystemRamBudgetBytes: 512 * GIB, selectedStoragePoolBytes: 16 * 1024 * GIB,
        measuredStorageBytesPerSecond: 10 * GIB, acceleratorAvailable: true, baselineContextTokens: 8192 }
    ]) {
      const next = standardRamFirstNativeArchitectureProfile({ ...input, ...change });
      expect(next.nativeArchitecture.shape).toEqual(baseline.nativeArchitecture.shape);
      expect(counts(next)).toEqual(counts(baseline));
    }
    expect(baseline.workingMemoryItems).toBe(baseline.workspaceLatents * 4);
    expect(baseline.workingMemoryItems).not.toBe(input.workingMemoryItems);
  });

  it("keeps complete Ultra shape and inventory fixed across resource and context changes", () => {
    const baseline = ultraArchitectureProfile(ultra());
    for (const change of [
      { workingMemoryItems: 1, selectedSystemRamBudgetBytes: MIB, runtimeBaselineReserveBytes: MIB,
        selectedStoragePoolBytes: 0, storagePoolMayGrow: false, baselineContextTokens: 65_536 },
      { workingMemoryItems: 1_000_000, selectedSystemRamBudgetBytes: 512 * GIB,
        selectedStoragePoolBytes: 16 * 1024 * GIB, measuredStorageBytesPerSecond: 10 * GIB,
        acceleratorAvailable: true, baselineContextTokens: 8192 }
    ]) {
      const next = ultraArchitectureProfile(ultra(change));
      expect(next.nativeArchitecture.shape).toEqual(baseline.nativeArchitecture.shape);
      expect(counts(next)).toEqual(counts(baseline));
    }
    expect(baseline.nativeArchitecture.sizing.strengthLevels).toBe(26);
    expect(baseline.nativeArchitecture.inventory.projectionOwners
      - ultraProjectionInventory(baseline.nativeArchitecture.shape).projectionOwners
      - baseline.nativeArchitecture.inventory.regionalHeadOwners).toBe(36);
  });

  it("reports insufficient allocation instead of shrinking the desired seed", () => {
    const standard = standardRamFirstNativeArchitectureProfile({ ...input,
      selectedSystemRamBudgetBytes: 0, runtimeBaselineReserveBytes: 0, selectedStoragePoolBytes: 0 });
    expect(standard.nativeArchitecture.sizing.fitsPhysicalTarget).toBe(false);
    expect(standard.nativeArchitecture.sizing.coreAdmissionShortfallBytes).toBeGreaterThan(0);
    expect(standard.nativeArchitecture.shape).toEqual(standardRamFirstNativeArchitectureProfile(input).nativeArchitecture.shape);
    const tinyUltra = ultraArchitectureProfile(ultra({ selectedSystemRamBudgetBytes: 0,
      runtimeBaselineReserveBytes: 0, selectedStoragePoolBytes: 0, storagePoolMayGrow: false }));
    expect(tinyUltra.allocationFits).toBe(false);
    expect(tinyUltra.nativeArchitecture.sizing.coreAdmissionShortfallBytes).toBeGreaterThan(0);
    expect(tinyUltra.nativeArchitecture.shape).toEqual(ultraArchitectureProfile(ultra()).nativeArchitecture.shape);
  });

  it("changes Standard and Ultra desired inventory when the initial workload changes", () => {
    const changed = { bakedBytes: material.bakedBytes, selectedBytes: 4 * GIB, completeness: "complete" as const };
    for (const [before, after] of [
      [standardRamFirstNativeArchitectureProfile(input), standardRamFirstNativeArchitectureProfile({ ...input, initialLearningMaterials: changed })],
      [ultraArchitectureProfile(ultra()), ultraArchitectureProfile(ultra({ initialLearningMaterials: changed }))]
    ] as const) {
      expect(after.exactLogicalParameterCount).toBeGreaterThan(before.exactLogicalParameterCount);
      expect(after.workspaceLatents).toBeGreaterThan(before.workspaceLatents);
      expect(after.layers).toBeGreaterThan(before.layers);
    }
  });

  it("admits manual storage separately without resizing Standard or changing Basic policy", () => {
    const standard = standardRamFirstNativeArchitectureProfile(input);
    const capped = standardRamFirstNativeArchitectureProfile({ ...input, selectedStoragePoolBytes: 0, storagePoolMayGrow: false });
    expect(capped.nativeArchitecture.shape).toEqual(standard.nativeArchitecture.shape);
    expect(capped.exactLogicalParameterCount).toBe(standard.exactLogicalParameterCount);
    expect(capped.nativeArchitecture.sizing.fitsPhysicalTarget).toBe(false);
    expect(capped.nativeArchitecture.sizing.storageAdmissionShortfallBytes).toBeGreaterThan(0);
    expect(capped.nativeArchitecture.sizing.autoStoragePoolMayGrowForSelectedShape).toBe(false);
    const basic = { ...input, architectureChoice: "basic" as const };
    expect(basicRamFirstNativeArchitectureProfile({ ...basic, storagePoolMayGrow: false }).nativeArchitecture)
      .toEqual(basicRamFirstNativeArchitectureProfile(basic).nativeArchitecture);
  });

  it("keeps Basic's existing resource-derived shape and format unchanged by this new summary", () => {
    const basic = { ...input, architectureChoice: "basic" as const };
    const before = basicRamFirstNativeArchitectureProfile(basic);
    const after = basicRamFirstNativeArchitectureProfile({ ...basic,
      initialLearningMaterials: { bakedBytes: 0, selectedBytes: Number.MAX_SAFE_INTEGER, completeness: "estimated" } });
    expect(after.nativeArchitecture).toEqual(before.nativeArchitecture);
    expect(after.exactLogicalParameterCount).toBe(before.exactLogicalParameterCount);
    expect(after.connectionStateBytes).toBe(0);
    expect(after.nativeArchitecture.sizing).not.toHaveProperty("initialLearningSeedPolicy");
  });

  it("preserves saved Ultra geometry and original descriptor rather than reseeding", () => {
    const born = ultraArchitectureProfile(ultra());
    const saved = ultraArchitectureProfile(ultra({ workingMemoryItems: born.workingMemoryItems,
      selectedSystemRamBudgetBytes: GIB, initialLearningMaterials: { bakedBytes: 0, selectedBytes: 4 * GIB, completeness: "complete" } }), born.nativeArchitecture);
    expect(saved.nativeArchitecture).toEqual(born.nativeArchitecture);
    expect(saved.nativeArchitecture.shape).toEqual(born.nativeArchitecture.shape);
    expect(saved.existingShapePreserved).toBe(true);
  });

  it("keeps near-MAX_SAFE inventories bounded and exact without overflow or artificial device caps", () => {
    const high = initialLearningDevelopment({ bakedBytes: Number.MAX_SAFE_INTEGER - 1,
      selectedBytes: 1, completeness: "estimated" });
    expect(high.provenance.initialLearningTotalBytes).toBe(Number.MAX_SAFE_INTEGER);
    expect(high.provenance.initialLearningWorkloadBand).toBe(33);
    expect(Object.values(high.shape).every(Number.isSafeInteger)).toBe(true);
    expect(high.shape.dModel).toBe(1120);
    expect(() => initialLearningDevelopment({ bakedBytes: Number.MAX_SAFE_INTEGER, selectedBytes: 1,
      completeness: "estimated" })).toThrow(/combined inventory/);
    for (const invalid of [-1, NaN, Infinity, 0.5, Number.MAX_SAFE_INTEGER + 1]) {
      expect(() => initialLearningDevelopment({ bakedBytes: 0, selectedBytes: invalid,
        completeness: "estimated" })).toThrow(/safe byte count/);
    }
  });
});
