import { basicFreshConstructorPlan, basicPackedOwnerPayload, type BasicBrainShape,
  type BasicOwnerDeclarationData } from "./basicNativeArchitecture";

const MIB = 1024 ** 2;
function safe(value: number): number {
  if (!Number.isSafeInteger(value) || value < 0) throw new Error("Basic sizing exceeds exact safe byte arithmetic.");
  return value;
}

/** Mirrors the ACTUAL Basic Step + GroupUpdate reservations, not a decoded
 * FP32 master or measured RSS. Main is prospective; Engine removes actual
 * already-held Step/journal/S0 promises from its incremental next-step cost.
 * The selected-drive journal is a real-refusal fallback, never assumed here.
 */
export function basicTrainingReservationCosts(owners: readonly BasicOwnerDeclarationData[], rootActivityBytes = 0,
  hostBeforeimageTensorBytes = 0) {
  safe(rootActivityBytes); safe(hostBeforeimageTensorBytes);
  if (!owners.length || new Set(owners.map(owner => owner.qualifiedName)).size !== owners.length)
    throw new Error("Basic training scratch needs its unique actual declared owner inventory.");
  let logicalTrits = 0, canonicalPayloadBytes = 0, logicalGroups = 0;
  for (const owner of owners) {
    const layout = basicPackedOwnerPayload(owner.rows, owner.columns, owner.bias);
    logicalTrits = safe(logicalTrits + layout.logicalParameters);
    canonicalPayloadBytes = safe(canonicalPayloadBytes + layout.payloadBytes);
    logicalGroups = safe(logicalGroups + layout.weights.groups + (layout.biasStream?.groups ?? 0));
  }
  const ownerCount = owners.length;
  const stepControlRamBytes = safe(MIB + ownerCount * 16384);
  const ramFirstJournalBytes = safe(MIB + 12 * logicalTrits + 2 * canonicalPayloadBytes);
  // Commit prepares EVERY affected owner before the first apply, retaining
  // all per-group union/control metadata until the reversed close pass.
  const simultaneousUnionStagingBytes = safe(ownerCount * 65536 + logicalGroups * (1024 + 5 * 27));
  const rootBeforeimageControlRamBytes = safe(262144 + ownerCount * 16384);
  const ramFirstRootBeforeimageBytes = safe(rootBeforeimageControlRamBytes + canonicalPayloadBytes + rootActivityBytes);
  const hostBeforeimageMinimumRamBytes = safe(4 * MIB + 2 * hostBeforeimageTensorBytes);
  const ramFirstNativeUpdateBytes = safe(stepControlRamBytes + ramFirstJournalBytes + simultaneousUnionStagingBytes);
  return Object.freeze({ ownerCount, logicalTrits, canonicalPayloadBytes, logicalGroups,
    stepControlRamBytes, ramFirstJournalBytes, boundedJournalRamBytes: 524288,
    selectedDriveJournalBytes: ramFirstJournalBytes, simultaneousUnionStagingBytes,
    rootBeforeimageControlRamBytes, rootBeforeimageActivityBytes: rootActivityBytes,
    ramFirstRootBeforeimageBytes, ramFirstNativeUpdateBytes,
    hostBeforeimageMinimumRamBytes, hostBeforeimageTensorBytes,
    prospectiveTrainingScratchBytes: safe(ramFirstNativeUpdateBytes + ramFirstRootBeforeimageBytes + hostBeforeimageMinimumRamBytes),
    canonicalResidentBytesChargedAgain: 0, journalFallbackAssumed: false,
    variableHostMetadataRequiresLiveAdmission: true, isOsRssProof: false });
}

/** Constructor DATA + finite CPU activity reservations, never an int64
 * legacy-kernel measurement, device-fit result, or exact OS RSS prediction.
 */
export function basicSizingInventory(shape: BasicBrainShape, seed = 7) {
  const plan = basicFreshConstructorPlan(shape, seed);
  const tableNames = new Set<string>();
  for (const view of plan.views) {
    if (view.kind === "embedding") tableNames.add(view.modulePath + ".owner");
    else if (view.kind === "column-codebook") tableNames.add(view.modulePath + ".projection");
    else if (view.kind === "rms") tableNames.add(view.modulePath + ".scale_delta.owner");
    else if (view.kind === "scalar") tableNames.add(view.modulePath + ".levels.owner");
  }
  let tableParameters = 0, workspaceBytes = 0, forwardReserveBytes = 0;
  for (const owner of plan.owners) {
    const logical = owner.weights.count + (owner.biasStream?.count ?? 0);
    if (tableNames.has(owner.qualifiedName)) tableParameters = safe(tableParameters + logical);
    if (owner.qualifiedName === "decoder.global_workspace.latent_table.owner") workspaceBytes = owner.weights.payloadBytes;
    // Actual ABI3 CPU F32 input/copy/bias/output + fixed source framing.
    // Eight samples is the same finite planner tile convention as before,
    // not a bound on total sequence/context or a throughput observation.
    const linear = safe(2 * 8 * owner.columns * 4 + 8 * owner.rows * 4
      + (owner.bias ? 4 * 8 * (owner.rows + 1) : 0) + 160 + 2 * 4096 + 2 * 256);
    forwardReserveBytes = Math.max(forwardReserveBytes, linear);
  }
  const samples = 8, d = shape.dModel;
  const liquidEnvelope = shape.liquidMode === "ltc"
    ? 524288 + 4 * (32 * samples * 2 * d + (128 + 96 * shape.liquidSteps) * samples * d) + 8 * samples * d
    : 262144 + 32 * samples * 2 * d * 4 + 128 * samples * d * 4 + 8 * samples * d;
  // Convolution scratch is constant160 (no im2col); charge actual input,
  // output/adjoint activity envelopes separately for the selected media shape.
  const spatial = Math.max(shape.imageSize ** 2 * shape.videoFrames, shape.audioSamples);
  const mediaActivity = safe(64 * samples * spatial * Math.max(3, 2 * shape.modalityChannels) + 65536 + 160 + 2208);
  forwardReserveBytes = safe(Math.max(forwardReserveBytes, liquidEnvelope, mediaActivity));
  const ownerReadWindows = safe(plan.counts.packedOwners * plan.scratch.ownerReadWindowBytes);
  const pythonOwnerMetadataReserveBytes = safe(plan.counts.packedOwners * plan.scratch.ownerControlReservationBytes
    + plan.scratch.domainBaseControlReservationBytes + plan.scratch.nonweightConstructorReservationBytes
    + plan.scratch.nonModuleMemoryControlReservationBytes);
  const staticNonweight = safe(plan.counts.rootNonweightTensorBytes + plan.counts.externalLiquidStateBytes);
  const checkpointReserve = safe(plan.counts.packedLearnedPayloadBytes + staticNonweight + MIB);
  const counterNames = new Set(["decoder.tool_route_head.training_steps", "decoder.tool_route_head.internal_training_steps",
    "decoder.tool_route_head.experience_updates", "decoder.action_argument_head.training_steps",
    "decoder.action_argument_head.grounded_steps", "decoder.action_argument_head.grounded_route_updates"]);
  const rootActivityBytes = plan.nonweightBuffers.filter(value => value.qualifiedName.startsWith("router.")
    || counterNames.has(value.qualifiedName)).reduce((sum, value) => safe(sum + value.bytes), 0);
  const trainingReservations = basicTrainingReservationCosts(plan.owners, rootActivityBytes, plan.counts.externalLiquidStateBytes);
  const inventory = {
    logicalParameters: plan.counts.logicalParameters,
    projectionParameters: safe(plan.counts.logicalParameters - tableParameters), tableParameters,
    routerSynapseParameters: 0, packedWeightBytes: plan.counts.packedCodeBytes,
    resistanceBytes: 0, packedOwners: plan.counts.packedOwners,
    maximumProjectionBytes: plan.counts.maximumOwnerPayloadBytes,
    maximumUpdateScratchBytes: trainingReservations.prospectiveTrainingScratchBytes,
    gainAndRateBytes: 0, routerNonweightTensorBytes: safe(16 * shape.routerNeurons + 32),
    freshRouteControlBytes: 4136, liquidStateBytes: plan.counts.externalLiquidStateBytes,
    staticNonweightTensorBytes: staticNonweight, connectionStateBytes: 0,
    packedLearnedStateBytes: plan.counts.packedLearnedPayloadBytes, parallelTopologyControlBytes: 0,
  };
  Object.values(inventory).forEach(safe);
  return { plan, inventory, forwardReserveBytes, workspaceBytes, ownerReadWindows, trainingReservations,
    sharedScaleBytes: plan.counts.sharedScaleBytes, pythonOwnerMetadataReserveBytes, checkpointReserve };
}
