import type { NativeArchitectureShape } from "./nativeCoreInventory";

/** Material inventory, not a claim that corpus bytes measure knowledge. */
export interface InitialLearningMaterialsSummary {
  bakedBytes: number;
  selectedBytes: number;
  completeness: "complete" | "estimated";
}

export const INITIAL_LEARNING_SEED_POLICY = "initial-material-volume-developmental-seed-v1";
const MIB = 1024 ** 2;

function bytes(value: number, name: string): number {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new Error(`Initial learning ${name} must be an exact nonnegative safe byte count.`);
  }
  return value;
}

/**
 * A deliberately modest, nonzero engineering scaffold. Each doubling of the
 * combined initial workload adds one 32-channel increment; four bands add a
 * decoder layer. These are versioned construction choices, NOT a learned or
 * scientifically optimal conversion from bytes to neurons/parameters. Actual
 * learning and subsequent growth remain responsible for demonstrated capacity.
 * No device, RCC, working-context or storage input is accepted here.
 */
export function initialLearningDevelopment(input: InitialLearningMaterialsSummary) {
  const bakedBytes = bytes(input.bakedBytes, "baked material"), selectedBytes = bytes(input.selectedBytes, "selected material");
  if (input.completeness !== "complete" && input.completeness !== "estimated") {
    throw new Error("Initial learning inventory completeness must be explicit.");
  }
  const total = BigInt(bakedBytes) + BigInt(selectedBytes);
  if (total > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new Error("Initial learning combined inventory exceeds exact safe byte accounting.");
  }
  // Integer arithmetic preserves bin boundaries, including near MAX_SAFE.
  let units = (total + BigInt(MIB)) / BigInt(MIB), workloadBand = 0;
  while (units >= 2n) { units >>= 1n; workloadBand += 1; }
  const width = 64 + 32 * workloadBand;
  const workspaceLatents = 8 + 4 * workloadBand;
  const shape: Omit<NativeArchitectureShape, "liquidMode"> = {
    dModel: width, layers: 2 + Math.floor(workloadBand / 4), feedForward: width * 3,
    nHeads: width >= 1024 && width % 16 === 0 ? 16 : width <= 64 ? 4 : 8,
    vsaDimensions: Math.max(128, width * 4), routerNeurons: Math.max(128, Math.floor(width / 32) * 8),
    modalityChannels: Math.max(32, Math.floor(width / 32) * 8),
    // Complete existing codecs, fixed independently of the device preset.
    imageSize: 32, audioSamples: 1024, videoFrames: 8, vocabSize: 261,
    workspaceLatents, workingMemoryItems: 4 * workspaceLatents
  };
  return {
    shape,
    // Flat primitives are part of the canonical native descriptor contract.
    provenance: {
      initialLearningSeedPolicy: INITIAL_LEARNING_SEED_POLICY,
      initialLearningSeedPolicyVersion: 1,
      initialLearningBakedBytes: bakedBytes, initialLearningSelectedBytes: selectedBytes,
      initialLearningTotalBytes: Number(total), initialLearningInventoryCompleteness: input.completeness,
      initialLearningWorkloadBand: workloadBand, initialLearningBandUnitBytes: MIB,
      initialLearningSeedBaseWidth: 64, initialLearningSeedWidthPerBand: 32,
      initialLearningBandsPerLayer: 4, initialLearningSeedWorkspaceBaseRows: 8,
      initialLearningSeedWorkspaceRowsPerBand: 4,
      desiredBirthGeometryUsesRcc: false, initialLearningSeedIsHumanExact: false,
      semanticCapacityRequirementKnown: false, futureGrowthRequirementKnown: false,
      initialLearningSeedUncertainty: "byte-volume-engineering-heuristic-not-semantic-demand-quality-or-optimal-capacity-proof",
      initialLearningGrowthBasis: "runtime-learning-evidence-and-explicit-evolution-not-a-fixed-final-parameter-cap"
    }
  };
}
