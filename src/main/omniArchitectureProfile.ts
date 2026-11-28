import rawArchitecture from "../../architecture/omnicortex-ground-up-v1.json";
import type { StandardHardwareTier as HardwareTier, WorkingMemoryMode } from "../shared/types";
import {
  nativeCoreInventory, packedOwnerMetadataReserve, sealNativeArchitecture,
  type NativeArchitectureDescriptor, type NativeArchitectureShape
} from "./nativeCoreInventory";
import { nativeProjectionTensorBudget, validateNativeProjectionComputeProfile, type NativeProjectionComputeProfile } from "./nativeComputeMeasurement";
import { makeStandardNativeArchitecture, standardFreshInventory, type StandardNativeArchitectureDescriptor } from "./standardNativeArchitecture";
import { standardSensoryLayout } from "./standardSensoryInventory";
import { standardRegionalInventory } from "./standardRegionalInventory";
import { standardArchitectureLifecycleVerified } from "../shared/standardReadiness";
import { basicArchitecturePublicReady } from "../shared/basicReadiness";
import { basicSizingInventory } from "./basicSizingInventory";
import { BASIC_MATERIAL_BIRTH_POLICY, makeBasicNativeArchitecture, type BasicNativeArchitectureDescriptor, type BasicBrainShape } from "./basicNativeArchitecture";
import { initialLearningDevelopment, type InitialLearningMaterialsSummary } from "./initialLearningDevelopment";

const MIB = 1024 ** 2;

export interface GroundUpArchitectureProfile {
  format: "omni-ground-up-architecture-profile";
  formatVersion: 1;
  architecture: "OmniCortex";
  origin: "ground-up-random-initialization";
  externalPretrainedWeights: false;
  hardwareTier: HardwareTier;
  dModel: number;
  layers: number;
  feedForward: number;
  vsaDimensions: number;
  routerNeurons: number;
  workingMemoryItems: number;
  workspaceLatents: number;
  exactLogicalParameterCount: number;
  exactPackedProjectionParameterCount: number;
  exactPackedTableParameterCount: number;
  exactPackedTernaryParameterCount: number;
  packedTernaryWeightBytes: number;
  connectionStateBytes: number;
  packedLearnedStateBytes: number;
  packedWorkspaceTableBytes: number;
  workspaceConnectionStateBytes: number;
  maximumProjectionBytes: number;
  pythonOwnerMetadataReserveBytes: number;
  packedMetaplasticityReserveBytes: number;
  fixedControlBufferReserveBytes: number;
  packedUpdateScratchBytes: number;
  /** Known base-weighted forward buffers, not exact RSS or learned-repeat timing. */
  packedForwardTensorReserveBytes?: number;
  residentInferenceStateBytes: number;
  minimumTrainingStateBytes: number;
  checkpointTensorBytes: number;
  parameterCountBasis: "architecture-logical-neural-elements";
  checkpointByteBasis: "packed-weights-plus-nonweight-state-reserve";
  nativeArchitecture?: NativeArchitectureDescriptor;
}

/** Main-only development sizer. It does not open the new Standard runtime gate. */
export type NewStandardArchitectureProfile = Omit<GroundUpArchitectureProfile, "nativeArchitecture"> & {
  nativeArchitecture: StandardNativeArchitectureDescriptor;
};

export type NewBasicArchitectureProfile = Omit<GroundUpArchitectureProfile, "nativeArchitecture"> & {
  architectureChoice: "basic";
  sharedScaleBytes: number;
  nativeArchitecture: BasicNativeArchitectureDescriptor;
};

type RawTier = {
  dModel: number;
  layers: number;
  feedForward: number;
  vsaDimensions: number;
  routerNeurons: number;
  autoWorkingMemoryItems: number;
  baseParametersExcludingWorkspaceLatents: number;
  exactPackedProjectionParameters: number;
  exactPackedTableParametersExcludingWorkspaceLatents: number;
  packedControlParameters: number;
  packedControlBytes: number;
  packedBytesExcludingWorkspaceLatents: number;
};

type RawArchitecture = {
  format: string;
  formatVersion: number;
  architecture: string;
  origin: string;
  externalPretrainedWeights: boolean;
  workspaceLatentRule: {
    minimumLatents: number;
    workingMemoryItemsPerLatent: number;
  };
  storageAccounting: {
    packedTernaryBitsPerWeight: number;
    routerEligibilityBytesPerSynapse: number;
    routerStabilityAndUsageBytesPerSynapse: number;
    fixedControlBufferReserveBytes: number;
    packedProjectionUpdateRowBlock: number;
    packedProjectionScratchBytesPerBlockElement: number;
  };
  profiles: Record<HardwareTier, RawTier>;
};

const architecture = rawArchitecture as RawArchitecture;

function positiveSafeInteger(value: number, label: string): number {
  if (!Number.isSafeInteger(value) || value < 1) {
    throw new Error(`OmniCortex architecture ${label} is invalid.`);
  }
  return value;
}

function validateArchitecture(): void {
  if (
    architecture.format !== "omni-ground-up-architecture-profile" ||
    architecture.formatVersion !== 1 ||
    architecture.architecture !== "OmniCortex" ||
    architecture.origin !== "ground-up-random-initialization" ||
    architecture.externalPretrainedWeights !== false ||
    architecture.storageAccounting.packedTernaryBitsPerWeight !== 2
  ) {
    throw new Error("OmniCortex architecture identity is invalid.");
  }
  positiveSafeInteger(
    architecture.workspaceLatentRule.minimumLatents,
    "minimum workspace latent count"
  );
  positiveSafeInteger(
    architecture.workspaceLatentRule.workingMemoryItemsPerLatent,
    "workspace divisor"
  );
  for (const [key, value] of Object.entries(architecture.storageAccounting)) {
    positiveSafeInteger(value, `storageAccounting.${key}`);
  }
  for (const tier of ["micro", "personal", "gpu", "workstation"] as const) {
    const profile = architecture.profiles[tier];
    if (!profile) throw new Error(`OmniCortex architecture has no ${tier} profile.`);
    for (const [key, value] of Object.entries(profile)) {
      positiveSafeInteger(value, `${tier}.${key}`);
    }
    const basePackedCount =
      profile.exactPackedProjectionParameters +
      profile.exactPackedTableParametersExcludingWorkspaceLatents +
      profile.routerNeurons ** 2;
    // The initial decoder has one packed RMSNorm gain per channel in the
    // global workspace, two action heads, final norm, and two per block.
    // Two 16-digit packed scalar gains add 32 logical ternary values. Fresh
    // expert-route count is zero; grown routes enter runtime counts later.
    const normCount = 2 * profile.layers + 4;
    const expectedControlParameters = normCount * profile.dModel + 32;
    const expectedControlBytes =
      normCount * Math.ceil(profile.dModel / 4) + 8;
    if (
      basePackedCount !==
        profile.baseParametersExcludingWorkspaceLatents ||
      profile.packedControlParameters !== expectedControlParameters ||
      profile.packedControlBytes !== expectedControlBytes ||
      profile.exactPackedTableParametersExcludingWorkspaceLatents <
        profile.packedControlParameters ||
      profile.packedBytesExcludingWorkspaceLatents <
        Math.ceil(basePackedCount *
          architecture.storageAccounting.packedTernaryBitsPerWeight / 8)
    ) {
      throw new Error(`OmniCortex architecture ${tier} logical and packed counts disagree.`);
    }
  }
}

validateArchitecture();

export function defaultGroundUpWorkingMemoryItems(
  hardwareTier: HardwareTier,
  mode: WorkingMemoryMode = "auto"
): number {
  const auto = architecture.profiles[hardwareTier].autoWorkingMemoryItems;
  return mode === "extended" ? auto * 4 : auto;
}

function fixedTierNativeShape(hardwareTier: HardwareTier, items: number): NativeArchitectureShape {
  const source = architecture.profiles[hardwareTier];
  const media = { micro: [8, 64, 2, 8], personal: [16, 256, 4, 16],
    gpu: [32, 512, 6, 24], workstation: [32, 1024, 8, 32] }[hardwareTier]!;
  return {
    dModel: source.dModel, layers: source.layers, feedForward: source.feedForward,
    nHeads: source.dModel <= 64 ? 4 : 8, vsaDimensions: source.vsaDimensions,
    routerNeurons: source.routerNeurons, modalityChannels: media[3]!, imageSize: media[0]!,
    audioSamples: media[1]!, videoFrames: media[2]!, workingMemoryItems: items,
    workspaceLatents: Math.max(8, Math.floor(items / 4)), vocabSize: 261, liquidMode: "cfc"
  };
}

export function groundUpArchitectureProfile(
  hardwareTier: HardwareTier,
  workingMemoryItems = defaultGroundUpWorkingMemoryItems(hardwareTier)
): GroundUpArchitectureProfile {
  const selectedItems = positiveSafeInteger(
    Math.floor(workingMemoryItems),
    "working-memory item count"
  );
  const source = architecture.profiles[hardwareTier];
  const workspaceLatents = Math.max(
    architecture.workspaceLatentRule.minimumLatents,
    Math.floor(
      selectedItems /
        architecture.workspaceLatentRule.workingMemoryItemsPerLatent
    )
  );
  const exactLogicalParameterCount = positiveSafeInteger(
    source.baseParametersExcludingWorkspaceLatents +
      workspaceLatents * source.dModel,
    "logical neural parameter count"
  );
  const exactPackedProjectionParameterCount =
    source.exactPackedProjectionParameters;
  const exactPackedTableParameterCount =
    source.exactPackedTableParametersExcludingWorkspaceLatents +
      workspaceLatents * source.dModel;
  const routerSynapses = source.routerNeurons * source.routerNeurons;
  const exactPackedTernaryParameterCount =
    exactPackedProjectionParameterCount +
    exactPackedTableParameterCount + routerSynapses;
  const accounting = architecture.storageAccounting;
  if (exactPackedTernaryParameterCount !== exactLogicalParameterCount) {
    throw new Error("OmniCortex learned weights must all be packed ternary.");
  }
  // The measured base includes row padding and packed biases. Workspace
  // rows are derived from the selected working-memory capacity, rather than
  // charging a floating table for every learned latent slot.
  const packedWorkspaceTableBytes = positiveSafeInteger(
    workspaceLatents * Math.ceil(
      source.dModel * accounting.packedTernaryBitsPerWeight / 8
    ),
    "packed workspace table byte count"
  );
  const packedTernaryWeightBytes = positiveSafeInteger(
    source.packedBytesExcludingWorkspaceLatents +
      packedWorkspaceTableBytes,
    "packed ternary weight byte count"
  );
  const connectionStateBytes = exactPackedTernaryParameterCount;
  const packedLearnedStateBytes = packedTernaryWeightBytes + connectionStateBytes;
  const workspaceConnectionStateBytes = workspaceLatents * source.dModel;
  const baselineShape = fixedTierNativeShape(hardwareTier, selectedItems);
  const baselineForward = inventoryWithForwardReserve(baselineShape);
  const baselineInventory = baselineForward.inventory;
  const maximumProjectionBytes = baselineInventory.maximumProjectionBytes;
  const pythonOwnerMetadataReserveBytes = packedOwnerMetadataReserve(baselineInventory.packedOwners);
  // The worker checkpoints one uint8 resistance per packed output row, not
  // per learned weight. A static profile cannot list each modality/module
  // row here, so budget the known workspace rows plus conservative estimates
  // for narrower projection/table rows and 16 KiB for skinny/bias rows. This
  // is non-weight headroom, not an exact row inventory or an extra parameter.
  const conservativeRowWidth = Math.max(4, Math.floor(source.dModel / 4));
  const packedMetaplasticityReserveBytes =
    workspaceLatents +
    Math.ceil(source.exactPackedProjectionParameters / conservativeRowWidth) +
    Math.ceil(source.exactPackedTableParametersExcludingWorkspaceLatents /
      conservativeRowWidth) +
    16 * 1024;
  const fixedControlBufferReserveBytes =
    accounting.fixedControlBufferReserveBytes + baselineInventory.parallelTopologyControlBytes!;
  const routerPlasticityBytes = routerSynapses * (
    accounting.routerEligibilityBytesPerSynapse +
    accounting.routerStabilityAndUsageBytesPerSynapse
  );
  // The packed gradient learner decodes only bounded row blocks. This is
  // transient scratch, not another resident dense projection master or Adam
  // state. The general activation budget is added by ResourcePlanner.
  const packedUpdateScratchBytes = Math.max(
    4 * MIB,
    baselineInventory.maximumUpdateScratchBytes!
  );
  const residentInferenceStateBytes = positiveSafeInteger(
    packedLearnedStateBytes +
      packedMetaplasticityReserveBytes +
      fixedControlBufferReserveBytes + routerPlasticityBytes + pythonOwnerMetadataReserveBytes,
    "resident inference-state byte count"
  );
  // Bounded packed-update scratch is transient training RAM, not a resident
  // dense master, dense gradient, or optimizer moment for learned weights.
  const minimumTrainingStateBytes = positiveSafeInteger(
    residentInferenceStateBytes + packedUpdateScratchBytes + baselineForward.forwardReserveBytes,
    "minimum training-state byte count"
  );
  // Durable generations contain packed learned weights plus non-weight
  // metaplastic/router/control state. Scratch and activations do not enter.
  const checkpointTensorBytes = Math.max(
    MIB,
    positiveSafeInteger(
      residentInferenceStateBytes - pythonOwnerMetadataReserveBytes + MIB,
      "checkpoint tensor byte count"
    )
  );

  return {
    format: "omni-ground-up-architecture-profile",
    formatVersion: 1,
    architecture: "OmniCortex",
    origin: "ground-up-random-initialization",
    externalPretrainedWeights: false,
    hardwareTier,
    dModel: source.dModel,
    layers: source.layers,
    feedForward: source.feedForward,
    vsaDimensions: source.vsaDimensions,
    routerNeurons: source.routerNeurons,
    workingMemoryItems: selectedItems,
    workspaceLatents,
    exactLogicalParameterCount,
    exactPackedProjectionParameterCount,
    exactPackedTableParameterCount,
    exactPackedTernaryParameterCount,
    packedTernaryWeightBytes,
    connectionStateBytes,
    packedLearnedStateBytes,
    packedWorkspaceTableBytes,
    workspaceConnectionStateBytes,
    maximumProjectionBytes,
    pythonOwnerMetadataReserveBytes,
    packedMetaplasticityReserveBytes,
    fixedControlBufferReserveBytes,
    packedUpdateScratchBytes,
    packedForwardTensorReserveBytes: baselineForward.forwardReserveBytes,
    residentInferenceStateBytes,
    minimumTrainingStateBytes,
    checkpointTensorBytes,
    parameterCountBasis: "architecture-logical-neural-elements",
    checkpointByteBasis: "packed-weights-plus-nonweight-state-reserve"
  };
}

/** Preserve the current shipped policy while a NEW sizing policy is unselected. */
export function legacyNativeArchitectureDescriptor(hardwareTier: HardwareTier, items: number): NativeArchitectureDescriptor {
  const shape = fixedTierNativeShape(hardwareTier, items);
  return sealNativeArchitecture({
    format: "omni-main-selected-native-architecture", formatVersion: 2, architecture: "OmniCortex",
    externalPretrainedWeights: false, hardwareTier, shape, inventory: nativeCoreInventory(shape),
    sizing: { policy: "existing-profile-preserved-new-sizing-policy-unpromoted",
      isNewCapacityPolicy: false, throughputMeasured: false },
    qualityEvidence: "unmeasured-native-quality-deferred"
  });
}

/** Inputs are main-process measurements/plan commitments, not renderer shapes. */
export interface NativeSizingInput {
  hardwareTier: HardwareTier;
  workingMemoryItems: number;
  selectedSystemRamBudgetBytes: number;
  runtimeBaselineReserveBytes: number;
  selectedStoragePoolBytes: number;
  /** False keeps a manually selected pool as an admission ceiling, not a size target. */
  storagePoolMayGrow?: boolean;
  measuredStorageBytesPerSecond: number;
  estimatedTrainingSourceBytes: number;
  /** Fresh Standard/Ultra birth workload; independent from execution admission. */
  initialLearningMaterials?: InitialLearningMaterialsSummary;
  acceleratorAvailable: boolean;
  liquidMode?: "cfc" | "ltc";
  estimatedNeuralGrowthReserveBytes?: number;
  trainingScratchReserveBytes?: number;
  /** Resident device-derived context commitment; never a context upper cap. */
  baselineContextTokens?: number;
  baselineResidentWorkingMemoryItems?: number;
}

/** Default new-brain policy: total selected RAM, resident activity and slack. */
export function ramFirstNativeArchitectureProfile(input: NativeSizingInput): GroundUpArchitectureProfile {
  const baselineContextTokens = positiveSafeInteger(Math.floor(input.baselineContextTokens ?? 1), "resident baseline context");
  return deriveNativeArchitectureProfile(input, undefined, { baselineContextTokens });
}

/** Preserve Standard's actual owners; initial material selects its birth seed.
 * RCC admits that desired seed without silently changing its learned geometry.
 */
export function standardRamFirstNativeArchitectureProfile(input: NativeSizingInput,
  regional = { regions: 2, revisits: 2 }): NewStandardArchitectureProfile {
  const baselineContextTokens = positiveSafeInteger(Math.floor(input.baselineContextTokens ?? 1), "resident baseline context");
  standardRegionalInventory(1, regional.regions, regional.revisits);
  return deriveNativeArchitectureProfile(input, undefined, { baselineContextTokens }, regional);
}

/** Explicit Basic selection; Auto sizes this architecture but never chooses
 * it instead of Standard/Ultra. Public availability remains separately gated.
 */
export function basicRamFirstNativeArchitectureProfile(input: NativeSizingInput & {
  architectureChoice: "basic"; seed?: number; liquidSteps?: number;
}, birthMaterials?: InitialLearningMaterialsSummary): NewBasicArchitectureProfile {
  if (input.architectureChoice !== "basic") throw new Error("Basic sizing requires an explicit architecture choice.");
  for (const [name, value] of Object.entries({ ram: input.selectedSystemRamBudgetBytes, baseline: input.runtimeBaselineReserveBytes,
    storage: input.selectedStoragePoolBytes, source: input.estimatedTrainingSourceBytes })) {
    if (!Number.isSafeInteger(value) || value < 0) throw new Error(`Basic ${name} budget needs an exact safe nonnegative byte count.`);
  }
  const baselineContextTokens = Math.max(2048,
    positiveSafeInteger(Math.floor(input.baselineContextTokens ?? 2048), "Basic resident baseline context"));
  const liquidSteps = positiveSafeInteger(input.liquidSteps ?? 3, "Basic solver steps");
  const seed = input.seed ?? 7;
  if (!Number.isSafeInteger(seed) || seed < 0) throw new Error("Basic initialization seed must be an exact safe nonnegative integer.");
  return deriveNativeArchitectureProfile(input, undefined, { baselineContextTokens }, undefined, { seed, liquidSteps, birthMaterials });
}

export function capacityDerivedNativeArchitectureProfile(input: NativeSizingInput): GroundUpArchitectureProfile {
  return deriveNativeArchitectureProfile(input);
}

/** Internal candidate only. The work budget must be chosen by trusted main. */
export function balancedMeasuredNativeArchitectureProfile(
  input: NativeSizingInput,
  measurement: NativeProjectionComputeProfile,
  primitiveWorkBudgetMicroseconds: number
): GroundUpArchitectureProfile {
  const profile = validateNativeProjectionComputeProfile(measurement);
  positiveSafeInteger(primitiveWorkBudgetMicroseconds, "primitive proxy work budget");
  const budget = BigInt(profile.projectionMacsPerSecond) * BigInt(primitiveWorkBudgetMicroseconds) / 1_000_000n;
  return deriveNativeArchitectureProfile(input, { profile, primitiveWorkBudgetMicroseconds,
    maximumTraversalMacsProxy: Number(budget > BigInt(Number.MAX_SAFE_INTEGER) ? BigInt(Number.MAX_SAFE_INTEGER) : budget) });
}

function inventoryWithForwardReserve(shape: NativeArchitectureShape, routerStorageLayout?: "block-sparse-v1",
  standard?: { regions: number; revisits: number }) {
  let forwardReserveBytes = 0;
  const inventory = nativeCoreInventory(shape, routerStorageLayout, 2, layout => {
    // Embedding/norm tables do not multiply every stored row on lookup.
    // Visit declared projection geometries, including modality output heads.
    if (!layout.table) forwardReserveBytes = Math.max(forwardReserveBytes,
      nativeProjectionTensorBudget(8, layout.inputFeatures, layout.outputFeatures).forwardTensorReserveBytes);
  });
  if (!standard) return { inventory, forwardReserveBytes };
  forwardReserveBytes = Math.max(forwardReserveBytes,
    nativeProjectionTensorBudget(8, shape.dModel, shape.dModel).forwardTensorReserveBytes);
  for (const spec of standardSensoryLayout(shape.dModel, shape.modalityChannels)) {
    forwardReserveBytes = Math.max(forwardReserveBytes,
      nativeProjectionTensorBudget(8, spec.inputFeatures, spec.outputFeatures).forwardTensorReserveBytes);
  }
  return { inventory: standardFreshInventory(shape, standard.regions, standard.revisits), forwardReserveBytes };
}

type NativeComputeSizing = {
  profile: NativeProjectionComputeProfile;
  primitiveWorkBudgetMicroseconds: number;
  maximumTraversalMacsProxy: number;
};
type BasicBirthRecipe = { seed: number; liquidSteps: number; birthMaterials?: InitialLearningMaterialsSummary };
function deriveNativeArchitectureProfile(input: NativeSizingInput, compute?: NativeComputeSizing,
  ramFirst?: { baselineContextTokens: number }): GroundUpArchitectureProfile;
function deriveNativeArchitectureProfile(input: NativeSizingInput, compute: NativeComputeSizing | undefined,
  ramFirst: { baselineContextTokens: number }, standard: { regions: number; revisits: number }): NewStandardArchitectureProfile;
function deriveNativeArchitectureProfile(input: NativeSizingInput, compute: undefined,
  ramFirst: { baselineContextTokens: number }, standard: undefined, basic: BasicBirthRecipe): NewBasicArchitectureProfile;
function deriveNativeArchitectureProfile(input: NativeSizingInput, compute?: NativeComputeSizing,
  ramFirst?: { baselineContextTokens: number }, standard?: { regions: number; revisits: number },
  basic?: BasicBirthRecipe): GroundUpArchitectureProfile | NewStandardArchitectureProfile | NewBasicArchitectureProfile {
  if (basic && (standard || compute)) throw new Error("Basic cannot inherit another architecture's inventory or measured primitive proof.");
  const tier = input.hardwareTier;
  const base = architecture.profiles[tier];
  const requestedItems = positiveSafeInteger(Math.floor(input.workingMemoryItems), "working memory");
  const materials = basic?.birthMaterials ?? (standard ? input.initialLearningMaterials ?? {
    bakedBytes: 0, selectedBytes: input.estimatedTrainingSourceBytes, completeness: "estimated"
  } : undefined);
  const development = materials ? initialLearningDevelopment(materials) : undefined;
  const items = development?.shape.workingMemoryItems ?? requestedItems;
  const residual = Math.max(0, Math.floor(input.selectedSystemRamBudgetBytes) - Math.floor(input.runtimeBaselineReserveBytes));
  const corePartition = Math.floor(residual * 0.55);
  const sourceBytes = Math.max(0, Math.floor(input.estimatedTrainingSourceBytes));
  const transferPartition = residual - corePartition - Math.floor(residual * 0.30);
  const activityPartition = Math.floor(residual * 0.30);
  const estimatedNeuralGrowthReserve = Math.max(0, Math.floor(input.estimatedNeuralGrowthReserveBytes ?? 0));
  const trainingScratchReserve = Math.max(0, Math.floor(input.trainingScratchReserveBytes ?? 0));
  const checkpointCopiesReserve = 8;
  const storageTarget = Math.max(0, Math.floor(
    (input.selectedStoragePoolBytes - estimatedNeuralGrowthReserve - trainingScratchReserve) / checkpointCopiesReserve));
  // Auto's pool grows to publish the selected RAM baseline. A tiny bootstrap
  // pool (or temporary busy-app free RAM) must not choose a tiny cortex.
  const target = development && input.storagePoolMayGrow === false ? Math.max(0, Math.min(corePartition, storageTarget))
    : ramFirst ? corePartition : Math.max(0, Math.min(corePartition, storageTarget));
  let layers = development?.shape.layers ?? (ramFirst
    ? Math.max(2, 2 + Math.floor(Math.log2(1 + residual / (256 * MIB))))
    : Math.max(base.layers, base.layers + Math.floor(Math.log2(1 + target / Math.max(MIB, base.packedBytesExcludingWorkspaceLatents)))));
  const media = {
    micro: { image: 8, audio: 64, frames: 2, channels: 8 },
    personal: { image: 16, audio: 256, frames: 4, channels: 16 },
    gpu: { image: 32, audio: 512, frames: 6, channels: 24 },
    workstation: { image: 32, audio: 1024, frames: 8, channels: 32 }
  }[tier];
  function shapeForWidth(width: number): NativeArchitectureShape {
    if (development) return { ...development.shape, liquidMode: input.liquidMode ?? "cfc" };
    let heads = width <= 64 ? 4 : 8;
    if (width >= 1024 && width % 16 === 0) heads = 16;
    return {
      dModel: width, layers, feedForward: width * 3, nHeads: heads,
      vsaDimensions: Math.max(128, width * 4),
      routerNeurons: Math.max(base.routerNeurons, Math.floor(width / 4 / 8) * 8),
      modalityChannels: Math.max(media.channels, Math.floor(width / 4 / 8) * 8),
      imageSize: media.image, audioSamples: media.audio, videoFrames: media.frames,
      workingMemoryItems: items, workspaceLatents: Math.max(8, Math.floor(items / 4)),
      vocabSize: 261, liquidMode: input.liquidMode ?? "cfc"
    };
  }
  function cost(shape: NativeArchitectureShape) {
    const basicShape: BasicBrainShape = { ...shape, maxSequenceLength: Math.max(2048, ramFirst?.baselineContextTokens ?? 2048),
      liquidSteps: basic?.liquidSteps ?? 3 };
    const basicCost = basic ? basicSizingInventory(basicShape, basic.seed) : undefined;
    const forward = basicCost ?? inventoryWithForwardReserve(shape, "block-sparse-v1", standard);
    const inventory = forward.inventory, maximumPackedForwardTensorReserve = forward.forwardReserveBytes;
    const regional = standard ? standardRegionalInventory(shape.dModel, standard.regions, standard.revisits,
      { sequenceTokens: ramFirst?.baselineContextTokens ?? 1, bestPick: true }) : undefined;
    const derivedControlBytes = basic ? 0 : 4 * inventory.packedOwners + 8 * (2 * shape.layers + 6)
      + 2 * (shape.dModel / shape.nHeads) * shape.layers;
    const residentTensorAndStateReserve = inventory.packedLearnedStateBytes! + inventory.staticNonweightTensorBytes
      + derivedControlBytes + (basicCost?.ownerReadWindows ?? 16 * 1024);
    const pythonOwnerMetadataReserveBytes = basicCost?.pythonOwnerMetadataReserveBytes ?? packedOwnerMetadataReserve(inventory.packedOwners);
    const checkpointReserve = basicCost?.checkpointReserve ?? residentTensorAndStateReserve + MIB;
    const workspaceBytes = basicCost?.workspaceBytes ?? shape.workspaceLatents * (Math.ceil(shape.dModel / 4) + shape.dModel);
    const packedRowScratchReserve = Math.max(4 * MIB, inventory.maximumUpdateScratchBytes!);
    // Same one-query/one-key conservative first-order tile geometry as the
    // activity pager, plus a bounded transfer chunk. Not a neural benchmark.
    const minimumAttentionTileBytes = 80 * shape.dModel + 73 * shape.nHeads;
    const regionalTransitionScratchReserve = regional?.transitionScratchReserveBytes ?? 0;
    const minimumTransferComputeReserve = packedRowScratchReserve + minimumAttentionTileBytes + 4 * MIB
      + maximumPackedForwardTensorReserve + regionalTransitionScratchReserve;
    const minimumReturnedOutputReserve = 4 * 8 * (shape.dModel * (3 * shape.layers + 12) + 6 * shape.feedForward + shape.vocabSize);
    const residentModelWithHeadroomReserve = Math.max(Math.ceil((residentTensorAndStateReserve + pythonOwnerMetadataReserveBytes) * 1.2), residentTensorAndStateReserve + pythonOwnerMetadataReserveBytes + packedRowScratchReserve);
    const residentItemBytesEstimate = Math.max(4096, 4 * shape.dModel + 512);
    const baselineItems = Math.min(shape.workingMemoryItems, input.baselineResidentWorkingMemoryItems ?? shape.workingMemoryItems);
    const baselineLatents = Math.max(8, Math.floor(baselineItems / 4));
    const baselineWorkspaceRuntimeReserve = 4 * baselineLatents * (2 * shape.dModel + 1)
      + Math.ceil(baselineLatents / 256) * 8192 + 4096 * shape.layers;
    const baselineKvAndIndexReserve = (ramFirst?.baselineContextTokens ?? 0) * (8 * shape.layers * shape.dModel + 96 + 16 * shape.layers);
    const baselineFastItemReserve = baselineItems * residentItemBytesEstimate;
    // Original-source identity/history and one independent candidate/fork are
    // retained separately from disposable KV; do not price only its weights.
    const regionalActivityReserve = regional ? regional.regionalStateBytes + regional.regionalCandidateBytes
      + regional.retainedPredecessorBytes + regional.retainedReadoutBytes + regional.prefixMetadataReserveBytes
      + regional.sourceIdentityReserveBytes + regional.historyRootReserveBytes + regional.generationForkReserveBytes
      + regional.sourceValidationScratchReserveBytes : 0;
    const baselineActivityWithHeadroomReserve = Math.ceil((baselineWorkspaceRuntimeReserve + baselineKvAndIndexReserve
      + baselineFastItemReserve + regionalActivityReserve) * 1.2);
    // Timing/STDP transient arrays are not a floating learned-weight master.
    // Cross-backend allocator/graph costs remain an explicit estimate.
    const boundedTrainingWithHeadroomReserve = Math.ceil((minimumTransferComputeReserve + minimumReturnedOutputReserve
      + (basic ? 16 * shape.routerNeurons + 65536 + 2208 : 32 * Math.min(64, shape.routerNeurons) ** 2 + 16 * shape.routerNeurons) + 4 * MIB) * 1.2);
    // This is a declared work *proxy*, not actual chat execution work. It
    // counts all projection entries plus one recurrent traversal, even though
    // an ordinary text turn does not execute every modality or every owner.
    const traversalMacsProxy = inventory.projectionParameters + (basic ? 0 : Math.min(64, shape.routerNeurons) ** 2);
    return { inventory, checkpointReserve, nativeKernelReserve: checkpointReserve - workspaceBytes + pythonOwnerMetadataReserveBytes
      + (basicCost?.ownerReadWindows ?? 0), traversalMacsProxy,
      residentTensorAndStateReserve, residentModelWithHeadroomReserve, baselineActivityWithHeadroomReserve,
      pythonOwnerMetadataReserveBytes,
      baselineWorkspaceRuntimeReserve, baselineKvAndIndexReserve, baselineFastItemReserve, residentItemBytesEstimate,
      boundedTrainingWithHeadroomReserve,
      packedRowScratchReserve, minimumAttentionTileBytes, minimumTransferComputeReserve, minimumReturnedOutputReserve,
      maximumPackedForwardTensorReserve, regionalActivityReserve, regionalTransitionScratchReserve, basicCost };
  }
  function fitsPhysical(shape: NativeArchitectureShape): boolean {
    let value: ReturnType<typeof cost>;
    try { value = cost(shape); }
    catch (error) {
      if (basic && error instanceof Error && /safe (?:byte |integer |nonnegative )?|exceeds exact safe/i.test(error.message)) return false;
      throw error;
    }
    return Object.values(value.inventory).every(Number.isSafeInteger)
      && (!development || input.storagePoolMayGrow !== false || value.checkpointReserve <= storageTarget)
      && (ramFirst ? value.residentModelWithHeadroomReserve <= corePartition
        && value.baselineActivityWithHeadroomReserve <= activityPartition
        && value.boundedTrainingWithHeadroomReserve <= transferPartition
        : value.checkpointReserve <= target
          && value.minimumTransferComputeReserve <= transferPartition
          && value.minimumReturnedOutputReserve <= activityPartition);
  }
  function fits(shape: NativeArchitectureShape): boolean {
    return fitsPhysical(shape) && (!compute || cost(shape).traversalMacsProxy <= compute.maximumTraversalMacsProxy);
  }
  if (compute) {
    // Joint depth/width admission against the explicit primitive-work proxy;
    // there is no fixed parameter-count or 2%/8% model-core fraction ceiling.
    const physicalDepth = layers;
    let lowerDepth = base.layers, upperDepth = physicalDepth + 1;
    while (upperDepth - lowerDepth > 1) {
      layers = Math.floor((lowerDepth + upperDepth) / 2);
      if (fits(shapeForWidth(base.dModel))) lowerDepth = layers;
      else upperDepth = layers;
    }
    layers = lowerDepth;
  }
  const minimumWidth = development?.shape.dModel ?? (ramFirst ? 32 : base.dModel);
  const minimum = shapeForWidth(minimumWidth);
  if (basic && !development && !fitsPhysical(minimum)) {
    throw new Error("The explicitly selected Basic architecture's 2048-context minimum and real control reservations exceed this RAM envelope; no other architecture was selected.");
  }
  let shape = minimum;
  if (!development) {
    let low = Math.floor(minimumWidth / 32), high = Math.max(low + 1, low * 2);
    while (fits(shapeForWidth(high * 32))) high *= 2;
    while (high - low > 1) {
      const middle = Math.floor((high + low) / 2);
      if (fits(shapeForWidth(middle * 32))) low = middle;
      else high = middle;
    }
    shape = shapeForWidth(low * 32);
  }
  const { inventory, checkpointReserve } = cost(shape);
  const derivedControlBytes = basic ? 0 : 4 * inventory.packedOwners + 8 * (2 * shape.layers + 6)
    + 2 * (shape.dModel / shape.nHeads) * shape.layers;
  if (Object.values(inventory).some((value) => !Number.isSafeInteger(value))) {
    throw new Error("Selected native architecture exceeds exact integer accounting.");
  }
  const selectedSizing = {
      ...(development?.provenance ?? {}),
      routerStorageLayout: basic ? "plain-sparse-g128-zero-fresh" : "block-sparse-v1",
      connectionStateEncoding: basic ? "none-plain-ternary-shared-f16" : "uint4-strength-minus-one-high4-resistance",
      connectionStateBytesExact: inventory.connectionStateBytes!,
      repeatedContactsInitiallyAllocated: 0,
      unitStrengthNativeMigration: basic ? "not-applicable-no-contact-strength-or-posthoc-conversion" : "zero-state-bytes-preserve-prior-signed-values",
      policy: development ? basic ? BASIC_MATERIAL_BIRTH_POLICY : "standard-initial-material-seed-rcc-admission-v1"
        : ramFirst ? "total-envelope-ram-first-resident-baseline-headroom-v1" : compute ? "shared-envelope-measured-primitive-work-proxy-candidate-v1" : "shared-envelope-physical-capacity-admission-v2",
      selectedSystemRamBudgetBytes: Math.floor(input.selectedSystemRamBudgetBytes),
      runtimeBaselineReserveBytes: Math.floor(input.runtimeBaselineReserveBytes),
      baselineEvidence: "prebuild-runtime-reserve-not-worker-rss-measurement",
      corePartitionBytes: corePartition, corePartitionPercent: 55,
      workingActivityPartitionPercent: 30, trainingTransferPartitionPercent: 15,
      selectedStoragePoolBytes: Math.floor(input.selectedStoragePoolBytes),
      measuredStorageBytesPerSecond: Math.floor(input.measuredStorageBytesPerSecond),
      estimatedTrainingSourceBytes: sourceBytes,
      sourceEvidence: development ? "baked-and-selected-byte-inventory-engineering-seed-not-semantic-demand-proof" : "source-byte-estimate-not-token-coverage",
      estimatedNeuralGrowthReserveBytes: estimatedNeuralGrowthReserve,
      trainingScratchReserveBytes: trainingScratchReserve,
      checkpointCopiesReserve,
      targetCheckpointReserveBytes: target,
      transferPartitionBytes: transferPartition,
      activityPartitionBytes: activityPartition,
      minimumAttentionTileBytes: cost(shape).minimumAttentionTileBytes,
      minimumPackedForwardTensorReserveBytes: cost(shape).maximumPackedForwardTensorReserve,
      packedForwardIntegerResultDtype: basic ? "not-used-native-f32-output" : "int64",
      packedForwardTensorReserveBasis: basic ? "basic-native-f32-input-copy-output-and-actual-liquid-media-activity-envelopes-not-int64-legacy-timing"
        : "largest-8-sample-declared-projection-int64-blocks-and-concat-plus-quantization-and-float-scaling",
      packedForwardTensorReserveIsExactRuntimePeak: false,
      packedRowScratchReserveBytes: cost(shape).packedRowScratchReserve,
      minimumTransferComputeReserveBytes: cost(shape).minimumTransferComputeReserve,
      minimumReturnedTrainingOutputReserveBytes: cost(shape).minimumReturnedOutputReserve,
      packedWorkspaceTableBytesExact: cost(shape).basicCost?.workspaceBytes ?? shape.workspaceLatents * Math.ceil(shape.dModel / 4),
      workspaceConnectionStateBytesExact: basic ? 0 : shape.workspaceLatents * shape.dModel,
      workspaceReserveSeparatelyCharged: true,
      selectedNativeKernelReserveBytes: cost(shape).nativeKernelReserve,
      selectedCheckpointReserveBytes: checkpointReserve,
      staticDerivedControlTensorBytesExact: derivedControlBytes,
      pythonOwnerMetadataReserveBytes: cost(shape).pythonOwnerMetadataReserveBytes,
      pythonOwnerMetadataIsExact: false,
      rngAndPlatformStateReserveBytes: basic ? 0 : 16 * 1024,
      allocatorAndDynamicActivityBytesExact: false,
      minimumShapeCheckpointReserveBytes: cost(minimum).checkpointReserve,
      fitsPolicyTarget: fits(shape),
      fitsPhysicalTarget: fitsPhysical(shape),
      ...(development ? {
        desiredBirthGeometryPreservedWhenAllocationInsufficient: true,
        coreAdmissionShortfallBytes: Math.max(0, cost(shape).residentModelWithHeadroomReserve - corePartition),
        activityAdmissionShortfallBytes: Math.max(0, cost(shape).baselineActivityWithHeadroomReserve - activityPartition),
        trainingAdmissionShortfallBytes: Math.max(0, cost(shape).boundedTrainingWithHeadroomReserve - transferPartition),
        storageAdmissionShortfallBytes: input.storagePoolMayGrow === false ? Math.max(0, checkpointReserve - storageTarget) : 0,
      } : {}),
      fitsPrimitiveWorkProxyBudget: !compute || cost(shape).traversalMacsProxy <= compute.maximumTraversalMacsProxy,
      ...(ramFirst ? {
        baselineSizingAssumesOtherApplicationsClosed: true,
        transientAvailableRamUsedForShape: false, ramPercentageIsCeilingNotUsageTarget: true,
        baselineContextTokens: ramFirst.baselineContextTokens,
        baselineContextReferenceEvidence: "conservative-existing-planner-2048x24-or32-not-chosen-neural-shape",
        baselineModelNormallySpills: false, baselineActivityNormallySpills: false,
        residentModelWithHeadroomReserveBytes: cost(shape).residentModelWithHeadroomReserve,
        baselineActivityWithHeadroomReserveBytes: cost(shape).baselineActivityWithHeadroomReserve,
        baselineWorkspaceRuntimeReserveBytes: cost(shape).baselineWorkspaceRuntimeReserve,
        baselineKvAndIndexReserveBytes: cost(shape).baselineKvAndIndexReserve,
        baselineFastItemReserveBytes: cost(shape).baselineFastItemReserve,
        estimatedResidentMemoryItemBytes: cost(shape).residentItemBytesEstimate,
        boundedTrainingWithHeadroomReserveBytes: cost(shape).boundedTrainingWithHeadroomReserve,
        allocatorAndBurstHeadroomRatioPercent: 20,
        ramFirstBaselineEstimatedWorkingSetBytes: input.runtimeBaselineReserveBytes + cost(shape).residentModelWithHeadroomReserve
          + cost(shape).baselineActivityWithHeadroomReserve + cost(shape).boundedTrainingWithHeadroomReserve,
        ramFirstUnusedCeilingBytes: Math.max(0, input.selectedSystemRamBudgetBytes - input.runtimeBaselineReserveBytes
          - cost(shape).residentModelWithHeadroomReserve - cost(shape).baselineActivityWithHeadroomReserve - cost(shape).boundedTrainingWithHeadroomReserve),
        workingSetIsOsRssGuarantee: false, depthPolicy: development ? "initial-material-volume-developmental-seed-not-quality-optimum" : "logarithmic-total-ram-working-set-lanes-not-quality-optimum",
        autoStoragePoolMayGrowForSelectedShape: development ? input.storagePoolMayGrow !== false : true,
        pressureCompressionAndManualOrLargeWorkloadSpillAllowed: true,
      } : {}),
      acceleratorAvailable: input.acceleratorAvailable,
      computeEvidence: ramFirst ? "total-ram-resident-working-set-source-policy-not-neural-performance-measurement"
        : compute ? "bounded-current-packed-primitive-measured-not-neural-throughput" : "availability-and-tier-proxy-not-throughput-benchmark",
      ...(compute ? {
        primitiveKernel: compute.profile.kernel, primitiveKernelRevision: compute.profile.kernelRevision,
        primitiveMeasuredAt: compute.profile.measuredAt, primitiveRequestedDevice: compute.profile.requestedDevice,
        primitiveActualDevice: compute.profile.actualDevice, primitiveFallbackReason: compute.profile.fallbackReason,
        primitiveActivityDtype: compute.profile.activityDtype, primitiveIntegerResultDtype: compute.profile.integerResultDtype,
        primitiveSampleTensorBytes: compute.profile.sampleTensorBytes,
        primitiveForwardTensorReserveBytes: compute.profile.forwardTensorReserveBytes,
        primitiveAdmittedBytes: compute.profile.admittedBytes,
        primitiveConnectionStateBytes: compute.profile.connectionStateBytes,
        primitiveRepeatedContacts: compute.profile.repeatedContacts,
        primitiveRepeatedContactPages: compute.profile.repeatedContactPages,
        primitiveRepeatedContactTimingMeasured: compute.profile.repeatedContactTimingMeasured,
        intermediateAccumulationDtypeVerified: false,
        primitiveMacsPerRunExact: compute.profile.projectionMacsPerRun,
        primitiveMedianRunMicroseconds: compute.profile.medianRunMicroseconds,
        primitiveMacsPerSecondMeasured: compute.profile.projectionMacsPerSecond,
        mainSelectedPrimitiveWorkBudgetMicroseconds: compute.primitiveWorkBudgetMicroseconds,
        maximumTraversalMacsProxy: compute.maximumTraversalMacsProxy,
        selectedTraversalMacsProxy: cost(shape).traversalMacsProxy,
        traversalWorkBasis: "all-projection-entries-plus-one-router-traversal-proxy-not-actual-chat-path",
        wideShapeLatencyExtrapolationVerified: false, neuralTokensPerSecondMeasured: false,
        sourceCorpusTimeEstimated: false, qualityOptimizationVerified: false,
      } : {}),
      declaredCapacityShrinksWithLivePressure: false,
      tradeoff: development ? "initial-material-informed-seed-independent-of-rcc-not-human-exact-or-capacity-optimum" : ramFirst ? "resident-baseline-context-and-free-headroom-before-extra-width-not-quality-or-throughput-proof" : compute ? "explicit-primitive-work-proxy-versus-physical-capacity-not-a-neural-latency-or-quality-optimum" : "largest-physically-admitted-native-shape-not-a-throughput-or-quality-optimum",
      selectionMode: development ? "initial-learning-developmental-seed" : ramFirst ? "ram-first-headroom-default" : compute ? "balanced-measured-primitive-candidate" : "physical-capacity-candidate",
      isAutomaticDefault: Boolean(ramFirst)
    };
  const descriptor = basic ? makeBasicNativeArchitecture({ ...shape,
    maxSequenceLength: Math.max(2048, ramFirst?.baselineContextTokens ?? 2048), liquidSteps: basic.liquidSteps }, tier, {
    ...selectedSizing, selectedArchitecture: "basic", encodedWeightFormat: "omni-basic-radix3-g128-f16",
    sharedScaleBytesExact: cost(shape).basicCost!.sharedScaleBytes,
    ownerReadWindowReservationBytes: cost(shape).basicCost!.ownerReadWindows,
    constructorControlReservationBytes: cost(shape).basicCost!.pythonOwnerMetadataReserveBytes,
    freshRecurrentLearnedBlocks: 0, learnedFloatMaster: false, perContactStrengthOrPlasticity: false,
    legacyPrimitiveTimingReused: false, nativeOutputDtype: "float32", nativeScalarAccumulationDtype: "float64",
    basicDevicePolicy: "cpu-compatible-auto-explicit-other-devices-unverified",
    deviceFitVerified: false, fullIntegrationVerified: false, publicArchitectureAvailable: basicArchitecturePublicReady(),
  }, basic.seed) : standard ? makeStandardNativeArchitecture(shape, tier, {
    ...selectedSizing,
    selectedArchitecture: "standard",
    regionalActivityReserveBytes: cost(shape).regionalActivityReserve,
    regionalTransitionScratchReserveBytes: cost(shape).regionalTransitionScratchReserve,
    regionalActivityReserveBasis: "original-source-history-candidate-and-one-independent-fork-not-only-kv",
    regionalResourceReservesAreExactRuntimePeak: false,
    fullSharedLifecycleQualified: standardArchitectureLifecycleVerified(),
  }, standard.regions, standard.revisits) : sealNativeArchitecture({
    format: "omni-main-selected-native-architecture", formatVersion: 2,
    architecture: "OmniCortex", externalPretrainedWeights: false,
    hardwareTier: tier, shape, inventory, sizing: selectedSizing,
    qualityEvidence: "unmeasured-native-quality-deferred"
  });
  const scratch = Math.max(4 * MIB, inventory.maximumUpdateScratchBytes!);
  const pythonOwnerMetadataReserveBytes = cost(shape).pythonOwnerMetadataReserveBytes;
  const inference = cost(shape).residentTensorAndStateReserve + pythonOwnerMetadataReserveBytes;
  const profile: Omit<GroundUpArchitectureProfile, "nativeArchitecture"> = {
    format: "omni-ground-up-architecture-profile", formatVersion: 1,
    architecture: "OmniCortex", origin: "ground-up-random-initialization",
    externalPretrainedWeights: false, hardwareTier: tier,
    dModel: shape.dModel, layers: shape.layers, feedForward: shape.feedForward,
    vsaDimensions: shape.vsaDimensions, routerNeurons: shape.routerNeurons,
    workingMemoryItems: items, workspaceLatents: shape.workspaceLatents,
    exactLogicalParameterCount: inventory.logicalParameters,
    exactPackedProjectionParameterCount: inventory.projectionParameters,
    exactPackedTableParameterCount: inventory.tableParameters,
    exactPackedTernaryParameterCount: inventory.logicalParameters,
    packedTernaryWeightBytes: inventory.packedWeightBytes,
    connectionStateBytes: inventory.connectionStateBytes!,
    packedLearnedStateBytes: inventory.packedLearnedStateBytes!,
    packedWorkspaceTableBytes: cost(shape).basicCost?.workspaceBytes ?? shape.workspaceLatents * Math.ceil(shape.dModel / 4),
    workspaceConnectionStateBytes: basic ? 0 : shape.workspaceLatents * shape.dModel,
    maximumProjectionBytes: inventory.maximumProjectionBytes,
    pythonOwnerMetadataReserveBytes,
    packedMetaplasticityReserveBytes: inventory.resistanceBytes,
    fixedControlBufferReserveBytes: inventory.staticNonweightTensorBytes - inventory.resistanceBytes + derivedControlBytes
      + (cost(shape).basicCost?.ownerReadWindows ?? 16 * 1024),
    packedUpdateScratchBytes: scratch,
    packedForwardTensorReserveBytes: cost(shape).maximumPackedForwardTensorReserve,
    residentInferenceStateBytes: inference,
    minimumTrainingStateBytes: inference + scratch + cost(shape).maximumPackedForwardTensorReserve
      + cost(shape).regionalTransitionScratchReserve,
    checkpointTensorBytes: checkpointReserve,
    parameterCountBasis: "architecture-logical-neural-elements",
    checkpointByteBasis: "packed-weights-plus-nonweight-state-reserve"
  };
  if (descriptor.formatVersion === 6) return { ...profile, architectureChoice: "basic",
    sharedScaleBytes: cost(shape).basicCost!.sharedScaleBytes, nativeArchitecture: descriptor };
  if (descriptor.formatVersion === 5) return { ...profile, nativeArchitecture: descriptor };
  return { ...profile, nativeArchitecture: descriptor };
}
