/** Internal Ultra resource sizing; never an automatic tier recommendation.
 * Counts real fresh26-bit families. Mutable contacts/history/queues continue
 * to require live owner admission; these estimates are not physical RSS.
 */
import type { GroundUpArchitectureProfile, NativeSizingInput } from "./omniArchitectureProfile";
import { nativeCoreInventory, type NativeArchitectureShape } from "./nativeCoreInventory";
import { ultraRegionalHeadLayout } from "./ultraNativeInventory";
import { makeUltraNativeArchitecture, ultraFreshInventory, validateUltraNativeArchitectureDescriptor,
  type UltraNativeArchitectureDescriptor } from "./ultraNativeArchitecture";
import type { NativeContextGeometry } from "./connectedResourceProfile";
import { initialLearningDevelopment } from "./initialLearningDevelopment";

const MIB = 1024 ** 2;
const PAGE_BYTES = 65536;
export const ULTRA_CHECKPOINT_READ_WINDOW_BYTES = 66 * MIB;

export interface UltraSizingInput extends Omit<NativeSizingInput, "hardwareTier"> {
  hardwareTier: "ultra-workstation";
  /** Auto may grow its physical pool; a manual pool remains a real ceiling. */
  storagePoolMayGrow?: boolean;
}

export interface UltraArchitectureProfile extends Omit<GroundUpArchitectureProfile, "hardwareTier" | "nativeArchitecture"> {
  hardwareTier: "ultra-workstation";
  nativeArchitecture: UltraNativeArchitectureDescriptor;
  minimumReadTileResidencyBytes: number;
  checkpointReadWindowBytes: number;
  packedPageMetadataReserveBytes: number;
  corticalReadoutBytesPerToken: number;
  nonpackedControlBytes: number;
  allocationFits: boolean;
  existingShapePreserved: boolean;
  automaticTierRecommendation: false;
}

function safe(value: number, label: string, minimum = 0): number {
  if (!Number.isSafeInteger(value) || value < minimum) throw new Error(`Ultra ${label} requires an exact safe integer.`);
  return value;
}

/** Same complete constructor geometry, with explicit page-reference reserves. */
function cost(shape: NativeArchitectureShape) {
  const inventory = ultraFreshInventory(shape);
  const layouts: Array<{ inputFeatures: number; outputFeatures: number; biasColumns: number; repeat: number }> = [];
  const baseline = nativeCoreInventory(shape, "block-sparse-v1", 2, (layout) => layouts.push(layout));
  layouts.push({ inputFeatures: shape.dModel, outputFeatures: shape.dModel, biasColumns: 0, repeat: 36 });
  layouts.push(...ultraRegionalHeadLayout(shape.dModel, shape.modalityChannels, 8));
  let pageReferences = 0, readerMetadata = 0;
  for (const { inputFeatures: width, outputFeatures: rows, biasColumns: bias, repeat } of layouts) {
    const streams = [2, 5, 4].map((bits) => rows * Math.ceil(width * bits / 8));
    const biasStreams = [2, 5, 4].map((bits) => Math.ceil(bias * bits / 8));
    const vectors = [2 * rows * width, 2 * bias, rows, Number(bias > 0)];
    const matrixPages = streams.reduce((sum, size) => sum + Math.ceil(size / PAGE_BYTES), 0);
    const biasPages = biasStreams.reduce((sum, size) => sum + Math.ceil(size / PAGE_BYTES), 0);
    const activityPages = vectors.reduce((sum, size) => sum + Math.ceil(size / PAGE_BYTES), 0);
    pageReferences += repeat * (matrixPages + biasPages + activityPages);
    readerMetadata += repeat * ((bias ? 2 : 1) * 4096 + 4 * 4096
      + (matrixPages + biasPages + activityPages) * 256);
  }
  // Canonical readers + a held forward/checkpoint generation, plus bounded
  // page/batch catalog estimates. Not a claim about exact Python allocation.
  const pageMetadata = 2 * readerMetadata + pageReferences * 1024 + Math.ceil(pageReferences / 8) * 16384;
  const metadata = inventory.ownerMetadataReserveBytes + shape.layers * 4096 + pageMetadata;
  const controls = inventory.freshRouterActivityBytes + 4 * shape.dModel + inventory.corticalControlHeaderBytes
    + inventory.minimumCorticalCursorBytes + 65536 + inventory.projectionOwners * 128
    + shape.layers * shape.dModel * 16 + shape.routerNeurons * 32;
  const metaplasticity = inventory.creditRemainderBytes + inventory.rowStabilityBytes
    + inventory.corticalCreditRemainderBytes + inventory.projectionOwners * 16;
  const resident = inventory.packedLearnedStateBytes + metaplasticity + controls + metadata;
  const checkpoint = inventory.packedLearnedStateBytes + metaplasticity + controls + MIB;
  const tileScratch = Math.max(4 * MIB, inventory.minimumPackedTileScratchBytes);
  const cacheWindows = 2 * MIB + (384 + 320) * 1024 + 256 * 1024;
  const minimumRead = inventory.minimumPackedTileBytes + tileScratch + metadata + controls + cacheWindows
    + ULTRA_CHECKPOINT_READ_WINDOW_BYTES;
  const transfer = tileScratch + cacheWindows + ULTRA_CHECKPOINT_READ_WINDOW_BYTES
    + 80 * shape.dModel + 73 * shape.nHeads + 4 * MIB;
  const returned = 4 * 8 * (shape.dModel * (3 * shape.layers + 12) + 6 * shape.feedForward + shape.vocabSize)
    + inventory.minimumCorticalCursorBytes;
  const result = { inventory, baseline, pageMetadata, metadata, controls, metaplasticity, resident, checkpoint,
    tileScratch, minimumRead, transfer, returned };
  for (const [name, value] of Object.entries(result)) if (typeof value === "number") safe(value, name);
  return result;
}

export function ultraContextGeometry(shape: NativeArchitectureShape): NativeContextGeometry {
  const inventory = ultraFreshInventory(shape);
  const result: NativeContextGeometry = {
    leaves: [{ prefix: "decoder.", width: shape.dModel, layers: shape.layers, workspaceSlots: shape.workspaceLatents }],
    attentionLayers: shape.layers,
    kvBytesPerToken: shape.layers * shape.dModel * 8 + inventory.corticalReadoutBytesPerToken,
    workspaceStateBytes: 4 * shape.workspaceLatents * (2 * shape.dModel + 1),
    connectedActivityBytes: inventory.minimumCorticalCursorBytes + inventory.freshRouterActivityBytes + 4 * shape.dModel
  };
  safe(result.kvBytesPerToken, "context token bytes"); safe(result.workspaceStateBytes, "workspace bytes");
  safe(result.connectedActivityBytes, "connected activity bytes");
  return result;
}

/** Explicit Ultra selection; existing native geometry is never resized here. */
export function ultraArchitectureProfile(input: UltraSizingInput, existing?: UltraNativeArchitectureDescriptor): UltraArchitectureProfile {
  if (input.hardwareTier !== "ultra-workstation") throw new Error("Ultra sizing requires an explicit tier selection.");
  if (typeof input.acceleratorAvailable !== "boolean" || (input.storagePoolMayGrow !== undefined && typeof input.storagePoolMayGrow !== "boolean")) {
    throw new Error("Ultra device/storage availability requires explicit boolean facts.");
  }
  const saved = existing === undefined ? undefined : validateUltraNativeArchitectureDescriptor(existing);
  const items = safe(input.workingMemoryItems, "working memory", 1);
  const ram = safe(input.selectedSystemRamBudgetBytes, "selected RAM"), runtime = safe(input.runtimeBaselineReserveBytes, "runtime reserve");
  const storage = safe(input.selectedStoragePoolBytes, "selected storage"), source = safe(input.estimatedTrainingSourceBytes, "source bytes");
  safe(input.measuredStorageBytesPerSecond, "measured storage rate");
  const residual = Math.max(0, ram - runtime);
  const core = Math.floor(residual * .55), activity = Math.floor(residual * .30), transfer = residual - core - activity;
  const growth = safe(input.estimatedNeuralGrowthReserveBytes ?? 0, "growth reserve");
  const training = safe(input.trainingScratchReserveBytes ?? 0, "training scratch");
  const storageTarget = Math.max(0, Math.floor((storage - growth - training) / 8));
  const target = input.storagePoolMayGrow === false ? Math.min(core, storageTarget) : core;
  const baselineContext = safe(input.baselineContextTokens ?? 16384, "baseline context", 1);
  const residentItems = Math.min(items, safe(input.baselineResidentWorkingMemoryItems ?? items, "baseline items", 1));
  const development = saved ? undefined : initialLearningDevelopment(input.initialLearningMaterials ?? {
    bakedBytes: 0, selectedBytes: source, completeness: "estimated"
  });
  function activityCost(shape: NativeArchitectureShape): number {
    const geometry = ultraContextGeometry(shape);
    const activeItems = Math.min(shape.workingMemoryItems, residentItems);
    const baselineLatents = Math.min(shape.workspaceLatents, Math.max(8, Math.floor(activeItems / 4)));
    return Math.ceil((4 * baselineLatents * (2 * shape.dModel + 1) + geometry.connectedActivityBytes
      + baselineContext * (geometry.kvBytesPerToken + 96 + 16 * shape.layers)
      + activeItems * Math.max(4096, 4 * shape.dModel + 512)) * 1.2);
  }
  function fits(shape: NativeArchitectureShape): boolean {
    try {
      const value = cost(shape);
      return Math.max(Math.ceil(value.resident * 1.2), value.resident + value.tileScratch) <= target
        && activityCost(shape) <= activity && Math.ceil((value.transfer + value.returned) * 1.2) <= transfer;
    } catch { return false; }
  }
  let shape: NativeArchitectureShape;
  if (saved) {
    shape = { ...saved.shape };
    if (items !== shape.workingMemoryItems) throw new Error("Saved Ultra working-memory geometry must stay bound to its existing descriptor.");
  } else {
    // Birth geometry follows initial material; resource pressure cannot change
    // the desired seed. The caller must expose any admission shortfall.
    shape = { ...development!.shape, liquidMode: input.liquidMode ?? "cfc" };
  }
  const value = cost(shape);
  const allocationFits = saved
    // Existing state is not a fresh eight-copy construction. The shared
    // planner applies its actual saved-runtime/checkpoint/storage admission.
    ? value.minimumRead <= residual
    : fits(shape);
  const nativeArchitecture = saved ?? makeUltraNativeArchitecture(shape, {
    ...development!.provenance,
    policy: "ultra-initial-material-seed-rcc-admission-v1", selectionMode: "initial-learning-developmental-seed",
    isAutomaticDefault: false, isAutomaticTierRecommendation: false,
    routerStorageLayout: "block-sparse-v1", connectionStateEncoding: "separate-sign2-strength5-resistance4",
    strengthLevels: 26, strengthBits: 5, resistanceBits: 4, creditBits: 16,
    selectedSystemRamBudgetBytes: ram, runtimeBaselineReserveBytes: runtime, selectedStoragePoolBytes: storage,
    measuredStorageBytesPerSecond: input.measuredStorageBytesPerSecond, estimatedTrainingSourceBytes: source,
    estimatedNeuralGrowthReserveBytes: growth, trainingScratchReserveBytes: training,
    corePartitionPercent: 55, workingActivityPartitionPercent: 30, trainingTransferPartitionPercent: 15,
    corePartitionBytes: core, activityPartitionBytes: activity, transferPartitionBytes: transfer,
    targetCheckpointReserveBytes: target, checkpointCopiesReserve: 8,
    baselineContextTokens: baselineContext, packedPageBytes: PAGE_BYTES,
    pythonOwnerMetadataReserveBytes: value.metadata, packedPageMetadataReserveBytes: value.pageMetadata,
    minimumPackedTileBytes: value.inventory.minimumPackedTileBytes,
    maximumPackedOwnerBytes: value.inventory.maximumPackedOwnerBytes,
    minimumPackedTileScratchBytes: value.tileScratch, minimumReadTileResidencyBytes: value.minimumRead,
    checkpointReadWindowBytes: ULTRA_CHECKPOINT_READ_WINDOW_BYTES,
    selectedCheckpointReserveBytes: value.checkpoint,
    corticalReadoutBytesPerToken: value.inventory.corticalReadoutBytesPerToken,
    packedWorkspaceTableBytesExact: shape.workspaceLatents * Math.ceil(shape.dModel * 2 / 8),
    workspaceConnectionStateBytesExact: shape.workspaceLatents * (Math.ceil(shape.dModel * 5 / 8) + Math.ceil(shape.dModel * 4 / 8)),
    sourceEvidence: "baked-and-selected-byte-inventory-engineering-seed-not-semantic-demand-proof",
    computeEvidence: "actual-constructor-layout-admission-not-neural-throughput-or-quality-proof",
    allocatorAndDynamicActivityBytesExact: false, workingSetIsOsRssGuarantee: false,
    variableContactsHistoryAndQueuesRequireLiveAdmission: true, fitsPolicyTarget: allocationFits,
    fitsPhysicalTarget: allocationFits, qualityOptimizationVerified: false, neuralTokensPerSecondMeasured: false,
    desiredBirthGeometryPreservedWhenAllocationInsufficient: true,
    coreAdmissionShortfallBytes: Math.max(0, Math.max(Math.ceil(value.resident * 1.2), value.resident + value.tileScratch) - target),
    activityAdmissionShortfallBytes: Math.max(0, activityCost(shape) - activity),
    trainingAdmissionShortfallBytes: Math.max(0, Math.ceil((value.transfer + value.returned) * 1.2) - transfer),
    acceleratorAvailable: input.acceleratorAvailable,
    autoStoragePoolMayGrowForSelectedShape: input.storagePoolMayGrow !== false
  });
  const packedWorkspace = shape.workspaceLatents * Math.ceil(shape.dModel * 2 / 8);
  const workspaceConnection = shape.workspaceLatents * (Math.ceil(shape.dModel * 5 / 8) + Math.ceil(shape.dModel * 4 / 8));
  return {
    format: "omni-ground-up-architecture-profile", formatVersion: 1, architecture: "OmniCortex",
    origin: "ground-up-random-initialization", externalPretrainedWeights: false, hardwareTier: "ultra-workstation",
    dModel: shape.dModel, layers: shape.layers, feedForward: shape.feedForward, vsaDimensions: shape.vsaDimensions,
    routerNeurons: shape.routerNeurons, workingMemoryItems: shape.workingMemoryItems, workspaceLatents: shape.workspaceLatents,
    exactLogicalParameterCount: value.inventory.logicalParameters + value.inventory.learnedCellControlCount,
    exactPackedProjectionParameterCount: value.inventory.logicalParameters - value.baseline.tableParameters,
    exactPackedTableParameterCount: value.baseline.tableParameters, exactPackedTernaryParameterCount: value.inventory.logicalParameters,
    packedTernaryWeightBytes: value.inventory.packedSignBytes,
    connectionStateBytes: value.inventory.packedStrengthBytes + value.inventory.packedResistanceBytes,
    packedLearnedStateBytes: value.inventory.packedLearnedStateBytes,
    packedWorkspaceTableBytes: packedWorkspace, workspaceConnectionStateBytes: workspaceConnection,
    maximumProjectionBytes: value.inventory.maximumPackedOwnerBytes,
    pythonOwnerMetadataReserveBytes: value.metadata, packedMetaplasticityReserveBytes: value.metaplasticity,
    fixedControlBufferReserveBytes: value.controls, packedUpdateScratchBytes: value.tileScratch,
    packedForwardTensorReserveBytes: 128 * (32 + 256) * 8 + 4 * MIB,
    residentInferenceStateBytes: value.resident, minimumTrainingStateBytes: value.resident + value.transfer + value.returned,
    checkpointTensorBytes: value.checkpoint, parameterCountBasis: "architecture-logical-neural-elements",
    checkpointByteBasis: "packed-weights-plus-nonweight-state-reserve", nativeArchitecture,
    minimumReadTileResidencyBytes: value.minimumRead, checkpointReadWindowBytes: ULTRA_CHECKPOINT_READ_WINDOW_BYTES,
    packedPageMetadataReserveBytes: value.pageMetadata, corticalReadoutBytesPerToken: value.inventory.corticalReadoutBytesPerToken,
    nonpackedControlBytes: value.controls, allocationFits, existingShapePreserved: Boolean(saved), automaticTierRecommendation: false
  };
}
