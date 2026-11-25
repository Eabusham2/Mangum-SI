/** New Standard-only layout arithmetic mirrored by standard_regional_layout.py.
 * Does not reinterpret a saved descriptor or enable any runtime capability.
 */
export const STANDARD_REGIONAL_FORMAT = "omni-standard-regional-revisiting";
export const STANDARD_REGIONAL_VERSION = 2;

function integer(value: number, name: string, minimum = 1): number {
  if (!Number.isSafeInteger(value) || value < minimum) throw new Error(`Standard regional ${name} must be an exact bounded integer.`);
  return value;
}

export function standardRegionalGeometry(width: number, regions = 2, revisits = 2) {
  integer(width, "width"); integer(regions, "region count", 2); integer(revisits, "revisit rounds", 2);
  if (!Number.isSafeInteger((regions * regions + 4 * regions + 3) * width * width)) throw new Error("Standard regional contact inventory exceeds exact arithmetic.");
  return { format: STANDARD_REGIONAL_FORMAT as typeof STANDARD_REGIONAL_FORMAT,
    version: STANDARD_REGIONAL_VERSION as typeof STANDARD_REGIONAL_VERSION, width, regions, revisits,
    projectionScale: 1 / Math.sqrt(width) };
}

export function* standardRegionalLayout(width: number, regions = 2, revisits = 2) {
  const geometry = standardRegionalGeometry(width, regions, revisits);
  const projection = (name: string, outputFeatures = width) => ({ path: `decoder.standard_regional.${name}`, name,
    inputFeatures: width, outputFeatures, bias: false, scale: geometry.projectionScale });
  for (let region = 0; region < regions; region++) yield projection(`input.r${region}`);
  for (let source = 0; source < regions; source++) for (let target = 0; target < regions; target++) {
    if (source !== target) yield projection(`bridge.r${source}_to_r${target}`);
  }
  for (const name of ["query", "key", "output"]) yield projection(name);
  for (let region = 0; region < regions; region++) {
    yield projection(`dynamics.r${region}`, width * 2);
    yield projection(`branches.r${region}`, width * 2);
  }
}

export function standardRegionalInventory(width: number, regions = 2, revisits = 2,
  options: { batch?: number; elementBytes?: number; sequenceTokens?: number; bestPick?: boolean } = {}) {
  const geometry = standardRegionalGeometry(width, regions, revisits);
  const batch = integer(options.batch ?? 1, "batch"), elementBytes = integer(options.elementBytes ?? 4, "element bytes");
  const sequenceTokens = integer(options.sequenceTokens ?? 1, "sequence tokens");
  if (options.bestPick !== undefined && typeof options.bestPick !== "boolean") throw new Error("Standard regional Best Pick state selection must be boolean.");
  const owners = regions * regions + 2 * regions + 3, rows = (regions * regions + 4 * regions + 3) * width;
  const signs = rows * Math.ceil(width / 4), connections = rows * width;
  const recent = batch * regions * width * elementBytes, compartments = options.bestPick ? 2 * recent : 0;
  const state = 2 * recent + compartments;
  const contributionCalls = 3 * regions + 2 + revisits * (regions * regions + regions) + (options.bestPick ? 4 * regions : 0);
  const contributionFactorElements = batch * width * (7 * regions + 4 + 2 * revisits * (regions * regions + regions) + (options.bestPick ? 9 * regions : 0));
  const contributionTensorBytes = 2 * contributionFactorElements + 8 * batch * contributionCalls;
  const contributionMetadataReserveBytes = 4096 + 512 * contributionCalls;
  const contributionReserveBytes = contributionTensorBytes + contributionMetadataReserveBytes;
  const contributionSnapshotMetadataReserveBytes = 65536 + sequenceTokens * 1024 + contributionMetadataReserveBytes;
  const contributionHistoryReserveBytes = contributionReserveBytes + contributionSnapshotMetadataReserveBytes;
  const result = { owners, logicalContacts: connections, packedSignBytes: signs, connectionStateBytes: connections,
    packedLearnedStateBytes: signs + connections, rowResistanceBytes: rows, gainAndRateBytes: owners * 8,
    parallelTopologyControlBytes: owners * 8, autogradTriggerBytes: owners * 4, metadataReserveBytes: owners * 16384,
    maximumProjectionBytes: 2 * width * Math.ceil(width / 4) + 2 * width * width + 2 * width + 20,
    maximumUpdateScratchBytes: Math.min(64, 2 * width) * (Math.ceil(width / 4) * 4) * 256,
    regionalStateBytes: state, regionalCandidateBytes: state, sourceValidationScratchReserveBytes: 65536,
    retainedPredecessorBytes: state,
    regionalRecentInputBytes: recent, regionalCompartmentBytes: compartments,
    regionalOrdinaryStateBytes: 2 * recent, regionalBestPickStateBytes: 4 * recent,
    retainedReadoutBytes: batch * width * elementBytes, prefixMetadataReserveBytes: 4096 + batch * 32,
    contributionCalls, contributionFactorElements, contributionTensorBytes, contributionMetadataReserveBytes, contributionReserveBytes,
    contributionHistoryReserveBytes,
    contributionScratchReserveBytes: 4096 + 128 * batch * width,
    contributionSnapshotMetadataReserveBytes,
    sourceIdentityReserveBytes: 65536 + sequenceTokens * (1024 + batch * 16) + batch * width * elementBytes * 2,
    historyRootReserveBytes: 65536 + sequenceTokens * 1024 + batch * width * elementBytes + contributionHistoryReserveBytes,
    historyForkReserveBytes: 2 * state + 65536 + sequenceTokens * 1024 + batch * width * elementBytes + contributionHistoryReserveBytes,
    generationForkReserveBytes: (2 * state + 65536 + sequenceTokens * 1024 + batch * width * elementBytes)
      + contributionHistoryReserveBytes + (65536 + sequenceTokens * (1024 + batch * 16) + batch * width * elementBytes * 2),
    transitionScratchReserveBytes: 65536 + batch * width * elementBytes *
      (12 * regions + 16 + revisits * (regions * regions + 5 * regions) + (options.bestPick ? 6 * regions : 0)) + 4096 + 128 * batch * width,
    sequenceOutputReserveBytes: batch * sequenceTokens * width * elementBytes * 2, revisitRounds: geometry.revisits };
  if (Object.values(result).some(value => !Number.isSafeInteger(value) || value < 0)) throw new Error("Standard regional byte inventory exceeds exact arithmetic.");
  return result;
}

export type StandardRegionalInventory = ReturnType<typeof standardRegionalInventory>;

/** Resident original-source/history envelope, including one private worker.
 * These metadata/activity allowances are not learned weights or measured RSS.
 */
export function standardRegionalActivityEnvelope(width: number, regions = 2, revisits = 2) {
  const total = (tokens: number) => {
    const value = standardRegionalInventory(width, regions, revisits, { sequenceTokens: tokens, bestPick: true });
    return value.regionalStateBytes + value.regionalCandidateBytes + value.retainedPredecessorBytes
      + value.retainedReadoutBytes + value.prefixMetadataReserveBytes + value.sourceIdentityReserveBytes
      + value.historyRootReserveBytes + value.generationForkReserveBytes + value.sourceValidationScratchReserveBytes;
  };
  const one = total(1), perTokenBytes = total(2) - one, fixedBytes = one - perTokenBytes;
  if (![fixedBytes, perTokenBytes].every(value => Number.isSafeInteger(value) && value >= 0)) {
    throw new Error("Standard regional resident activity envelope exceeds exact accounting.");
  }
  return { fixedBytes, perTokenBytes };
}
