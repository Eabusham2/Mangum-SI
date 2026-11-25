/** Main-side connected Ultra sizing. Preserved forests are NOT a new decoder.
 * The bridge geometry mirrors the exact pure native constructor contract.
 * Saved mutable bytes must come from a separately verified actual inventory.
 */
import { ultraRegionalHeadLayout } from "./ultraNativeInventory";
import { ULTRA_NATIVE_BATCH_TILE, ULTRA_NATIVE_COLUMN_TILE, ULTRA_NATIVE_ROW_TILE } from "./ultraNativeArchitecture";
import type { UltraSizingInput } from "./ultraArchitectureProfile";
import { ULTRA_CHECKPOINT_READ_WINDOW_BYTES } from "./ultraArchitectureProfile";
import { requireIssuedUltraPersistedCensus, ultraActualInventory, ultraPersistedCensusSource,
  type UltraActualInventory, type UltraPersistedResourceCensus } from "./ultraPersistedResourceCensus";
import type { NativeContextGeometry } from "./connectedResourceProfile";

export interface UltraConnectedParentGeometry {
  readonly dModel: number;
  readonly vsaDimensions: number;
}
export interface UltraConnectedShape {
  readonly ideaDimensions: number;
  readonly vsaDimensions: number;
  readonly routerNeurons: number;
  readonly modalityChannels: number;
  readonly liquidMode: "cfc" | "ltc";
}
export interface UltraConnectedBridgeLayout {
  readonly name: string;
  readonly constructor: "PackedAdaptiveBitLinear";
  readonly inputFeatures: number;
  readonly outputFeatures: number;
  readonly biasColumns: number;
  readonly repeat: 1;
  readonly initialLevel: -1 | 0 | null;
}

function exact(value: unknown, fields: readonly string[], label: string): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value) ||
      ![Object.prototype, null].includes(Object.getPrototypeOf(value))) throw new Error(`Ultra connected ${label} is not a closed object.`);
  const descriptors = Object.getOwnPropertyDescriptors(value);
  if (Reflect.ownKeys(descriptors).length !== fields.length || fields.some(key => {
    const field = descriptors[key];
    return !field || !field.enumerable || !("value" in field);
  })) throw new Error(`Ultra connected ${label} has another field closure.`);
  return value as Record<string, unknown>;
}
function safe(value: unknown, label: string, minimum = 0): number {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < minimum) throw new Error(`Ultra connected ${label} requires exact safe integers.`);
  return value;
}
function add(left: number, right: number): number { return safe(left + right, "inventory sum"); }
function multiply(left: number, right: number): number { return safe(left * right, "inventory product"); }

function geometry(parents: readonly UltraConnectedParentGeometry[], shape: UltraConnectedShape): void {
  if (!Array.isArray(parents) || !parents.length) throw new Error("Ultra connected layout needs every ordered preserved parent.");
  let width = 0, vsa = 0;
  for (const value of parents) {
    const parent = exact(value, ["dModel", "vsaDimensions"], "parent geometry");
    width = add(width, safe(parent.dModel, "parent width", 1));
    vsa = add(vsa, safe(parent.vsaDimensions, "parent memory width", 1));
  }
  const value = exact(shape, ["ideaDimensions", "vsaDimensions", "routerNeurons", "modalityChannels", "liquidMode"], "bridge geometry");
  for (const key of ["ideaDimensions", "vsaDimensions", "routerNeurons", "modalityChannels"]) safe(value[key], key, 1);
  if (value.liquidMode !== "cfc" && value.liquidMode !== "ltc") throw new Error("Ultra connected liquid mode is not native.");
  if (width !== shape.ideaDimensions || vsa !== shape.vsaDimensions) throw new Error("Ultra connected geometry cannot omit or resize parent widths.");
}

function* layouts(parents: readonly UltraConnectedParentGeometry[], shape: UltraConnectedShape): Generator<UltraConnectedBridgeLayout> {
  geometry(parents, shape);
  const d = shape.ideaDimensions, neurons = shape.routerNeurons;
  function linear(name: string, inputFeatures: number, outputFeatures: number, bias = true,
    initialLevel: UltraConnectedBridgeLayout["initialLevel"] = null): UltraConnectedBridgeLayout {
    safe(inputFeatures, "projection input", 1); safe(outputFeatures, "projection output", 1);
    safe(add(multiply(inputFeatures, outputFeatures), bias ? outputFeatures : 0), "projection parameters");
    return Object.freeze({ name, constructor: "PackedAdaptiveBitLinear" as const, inputFeatures, outputFeatures,
      biasColumns: bias ? outputFeatures : 0, repeat: 1 as const, initialLevel });
  }
  for (const exchange of ["workspace_exchange", "cortical_exchange", "argument_exchange"]) {
    for (const [target, destination] of parents.entries()) for (const [source, origin] of parents.entries()) {
      if (source !== target) yield linear(`${exchange}.bridges.r${source}_to_r${target}`, origin.dModel, destination.dModel, false, 0);
    }
  }
  for (const [index, parent] of parents.entries()) yield linear(`recall_projections.${index}`, parent.dModel, parent.vsaDimensions, false, 0);
  yield linear("selector", d, parents.length, true, 0);
  yield linear("memory_bridge", shape.vsaDimensions, d);
  yield linear("idea_adapter.0", d, multiply(2, d));
  yield linear("idea_adapter.2", multiply(2, d), d);
  yield linear("router.input_projection", d, neurons);
  yield linear("router.output_projection", neurons, d);
  if (shape.liquidMode === "cfc") {
    for (const name of ["candidate", "gate", "time_constant"]) yield linear(`liquid.cell.${name}`, multiply(2, d), d);
  } else {
    for (const name of ["conductance", "reversal"]) yield linear(`liquid.cell.${name}`, multiply(2, d), d);
    yield linear("liquid.cell.input_drive", d, d);
    yield linear("liquid.cell.leak_logit", 1, d, false, -1);
    yield linear("liquid.cell.capacitance_logit", 1, d, false, 0);
  }
  yield linear("liquid.controls", d, 4);
  for (const row of ultraRegionalHeadLayout(d, shape.modalityChannels, 8)) {
    yield Object.freeze({ ...row, name: "ultra_regional.heads." + row.name });
  }
}

/** Inspection/paired-test convenience; production inventory streams each row. */
export function ultraConnectedBridgeLayout(parents: readonly UltraConnectedParentGeometry[], shape: UltraConnectedShape): readonly UltraConnectedBridgeLayout[] {
  return Object.freeze([...layouts(parents, shape)]);
}

export function ultraConnectedBridgeInventory(parents: readonly UltraConnectedParentGeometry[], shape: UltraConnectedShape) {
  const result = { projectionOwners: 0, logicalParameters: 0, packedSignBytes: 0, packedStrengthBytes: 0,
    packedResistanceBytes: 0, creditRemainderBytes: 0, rowStabilityBytes: 0, maximumPackedOwnerBytes: 0,
    minimumPackedTileBytes: 0, minimumPackedTileScratchBytes: 0 };
  for (const spec of layouts(parents, shape)) {
    const rows = spec.outputFeatures, columns = spec.inputFeatures, bias = spec.biasColumns;
    let total = 0;
    for (const [key, bits] of [["packedSignBytes", 2], ["packedStrengthBytes", 5], ["packedResistanceBytes", 4]] as const) {
      const bytes = add(multiply(rows, Math.ceil(multiply(columns, bits) / 8)), Math.ceil(multiply(bias, bits) / 8));
      result[key] = add(result[key], bytes); total = add(total, bytes);
    }
    const tileRows = Math.min(ULTRA_NATIVE_ROW_TILE, rows), tileColumns = Math.min(ULTRA_NATIVE_COLUMN_TILE, columns);
    let tile = tileRows * [2, 5, 4].reduce((sum, bits) => sum + Math.ceil(tileColumns * bits / 8), 0);
    if (bias) tile = Math.max(tile, [2, 5, 4].reduce((sum, bits) => sum + Math.ceil(Math.min(bias, ULTRA_NATIVE_COLUMN_TILE) * bits / 8), 0));
    const scratch = 32768 + tileRows * tileColumns * 16 + ULTRA_NATIVE_BATCH_TILE * (tileRows + tileColumns) * 128
      + 8192 + tileRows * tileColumns * 96;
    result.projectionOwners = add(result.projectionOwners, 1);
    const parameters = add(multiply(rows, columns), bias);
    result.logicalParameters = add(result.logicalParameters, parameters);
    result.creditRemainderBytes = add(result.creditRemainderBytes, multiply(2, parameters));
    result.rowStabilityBytes = add(result.rowStabilityBytes, rows + Number(bias > 0));
    result.maximumPackedOwnerBytes = Math.max(result.maximumPackedOwnerBytes, total);
    result.minimumPackedTileBytes = Math.max(result.minimumPackedTileBytes, tile);
    result.minimumPackedTileScratchBytes = Math.max(result.minimumPackedTileScratchBytes, scratch);
  }
  return Object.freeze({ ...result, newCorticalControlOwners: 0, newRecurrentContacts: 0, newMemoryRows: 0,
    newRouterActivityBytes: add(multiply(16, shape.routerNeurons), 32),
    packedConnectionBytes: add(add(result.packedSignBytes, result.packedStrengthBytes), result.packedResistanceBytes) });
}

const MIB = 1024 ** 2, PAGE_BYTES = 65536;
export interface UltraConnectedSizingParent {
  readonly regionId: string;
  readonly parentIds: readonly string[];
  readonly census: UltraPersistedResourceCensus;
}
/** No fresh descriptor3 or alleged exact live-parameter total is fabricated. */
export interface UltraConnectedArchitectureProfile {
  readonly format: "omni-ultra-connected-resource-profile";
  readonly formatVersion: 1;
  readonly architecture: "OmniCortex";
  readonly origin: "preserved-native-forests";
  readonly externalPretrainedWeights: false;
  readonly hardwareTier: "ultra-workstation";
  readonly nativeArchitecture?: undefined;
  /** Unknown without reading sparse masks: never serialize a made-up total. */
  readonly exactLogicalParameterCount?: undefined;
  readonly parameterCountBasis?: undefined;
  readonly checkpointByteBasis?: undefined;
  readonly dModel: number;
  readonly layers: number;
  readonly feedForward: number;
  readonly vsaDimensions: number;
  readonly routerNeurons: number;
  readonly workingMemoryItems: number;
  readonly workspaceLatents: number;
  readonly maximumProjectionBytes: number;
  readonly pythonOwnerMetadataReserveBytes: number;
  readonly packedMetaplasticityReserveBytes: number;
  readonly fixedControlBufferReserveBytes: number;
  readonly packedUpdateScratchBytes: number;
  readonly packedForwardTensorReserveBytes: number;
  readonly residentInferenceStateBytes: number;
  readonly minimumTrainingStateBytes: number;
  readonly checkpointTensorBytes: number;
  readonly minimumReadTileResidencyBytes: number;
  readonly checkpointReadWindowBytes: number;
  readonly packedPageMetadataReserveBytes: number;
  readonly corticalReadoutBytesPerToken: number;
  readonly nonpackedControlBytes: number;
  readonly modelContextGeometry: NativeContextGeometry;
  readonly parentActualInventories: readonly UltraActualInventory[];
  readonly newBridgeInventory?: ReturnType<typeof ultraConnectedBridgeInventory>;
  readonly sourceBindings: readonly Readonly<{ regionId: string; brainId: string; metadataSha256: string }>[];
  readonly selectedEnvelope: Readonly<{ systemRamBytes: number; runtimeReserveBytes: number; coreBytes: number; activityBytes: number; transferBytes: number; storagePoolBytes: number }>;
  readonly encodedStateBytes: number;
  readonly preservedHostBytes: number;
  readonly requiredStorageBytes: number;
  readonly allocationFits: boolean;
  readonly existingShapePreserved: true;
  readonly automaticTierRecommendation: false;
  readonly workingSetIsOsRssGuarantee: false;
  readonly variableActivityRequiresLiveAdmission: true;
  readonly neuralThroughputOrQualityMeasured: false;
}
const issuedProfiles = new WeakSet<UltraConnectedArchitectureProfile>();
export function requireIssuedUltraConnectedProfile(value: unknown): UltraConnectedArchitectureProfile {
  if (!value || typeof value !== "object" || !issuedProfiles.has(value as UltraConnectedArchitectureProfile)) throw new Error("Ultra connected RCC requires its unchanged main-issued current-forest profile.");
  return value as UltraConnectedArchitectureProfile;
}

function complete(value: UltraPersistedResourceCensus): UltraPersistedResourceCensus {
  requireIssuedUltraPersistedCensus(value);
  if (!value.completeForest) throw new Error("Ultra connected RCC cannot omit current child memory/activity or use fresh parent estimates.");
  return value;
}

function profile(input: UltraSizingInput, parents: readonly UltraConnectedSizingParent[], shape?: UltraConnectedShape): UltraConnectedArchitectureProfile {
  if (input.hardwareTier !== "ultra-workstation") throw new Error("Ultra connected RCC needs the explicitly selected tier.");
  if (!Array.isArray(parents) || !parents.length || new Set(parents.map(parent => parent.regionId)).size !== parents.length) throw new Error("Ultra connected RCC needs its complete ordered distinct parent forests.");
  for (const parent of parents) {
    exact(parent, ["regionId", "parentIds", "census"], "current sizing parent");
    if (typeof parent.regionId !== "string" || !parent.regionId || parent.regionId.includes("\0") || Buffer.byteLength(parent.regionId) > 4096 ||
        !Array.isArray(parent.parentIds) || !parent.parentIds.length || new Set(parent.parentIds).size !== parent.parentIds.length ||
        parent.parentIds.some((id: unknown) => typeof id !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(id))) throw new Error("Ultra connected source identity is not a closed current-parent binding.");
    complete(parent.census);
    if (!parent.parentIds.includes(parent.census.source.brainId)) throw new Error("Ultra connected parent custody omits its actual source brain.");
  }
  if (!shape && parents.length !== 1) throw new Error("An existing current forest is one authenticated root, not independently resized parents.");
  const sources: UltraPersistedResourceCensus[] = parents.map((parent: UltraConnectedSizingParent) => parent.census);
  const sum = (get: (source: UltraPersistedResourceCensus) => number) => sources.reduce((total, source) => add(total, get(source)), 0);
  const max = (get: (source: UltraPersistedResourceCensus) => number) => sources.reduce((total, source) => Math.max(total, get(source)), 0);
  const parentGeometry = sources.map(source => ({ dModel: source.dModel, vsaDimensions: source.vsaDimensions }));
  const bridge = shape ? ultraConnectedBridgeInventory(parentGeometry, shape) : undefined;
  const dModel = sum(source => source.dModel), vsaDimensions = sum(source => source.vsaDimensions);
  const items = safe(input.workingMemoryItems, "working items", 1);
  if (!shape && items !== sources[0]!.workingMemoryItems) throw new Error("Existing Ultra working geometry must remain bound to its current source.");
  const ram = safe(input.selectedSystemRamBudgetBytes, "selected shared RAM"), runtime = safe(input.runtimeBaselineReserveBytes, "one runtime reserve");
  const storage = safe(input.selectedStoragePoolBytes, "shared storage");
  const residual = Math.max(0, ram - runtime), core = Math.floor(residual * .55), activity = Math.floor(residual * .30), transfer = residual - core - activity;
  const actualOwners = sum(source => add(add(source.projectionOwners, source.recurrentOwners), add(source.corticalOwners, source.activityOwners)));
  const bridgeMetadata = bridge ? add(131072, multiply(bridge.projectionOwners + 3, 16384)) : 0;
  let bridgePages = 0, bridgeReaders = 0;
  if (shape) for (const spec of layouts(parentGeometry, shape)) {
    const rows = spec.outputFeatures, columns = spec.inputFeatures, bias = spec.biasColumns;
    const streams = [2, 5, 4].flatMap(bits => [multiply(rows, Math.ceil(multiply(columns, bits) / 8)), Math.ceil(multiply(bias, bits) / 8)]);
    streams.push(multiply(2, multiply(rows, columns)), multiply(2, bias), rows, Number(bias > 0));
    const pages = streams.reduce((count, bytes) => add(count, Math.ceil(bytes / PAGE_BYTES)), 0);
    bridgePages = add(bridgePages, pages); bridgeReaders = add(bridgeReaders, add(multiply(bias ? 6 : 5, 4096), multiply(pages, 256)));
  }
  const pageMetadata = add(multiply(2, bridgeReaders), add(multiply(bridgePages, 1024), multiply(Math.ceil(bridgePages / 8), 16384)));
  const metadata = add(add(sum(source => multiply(2, source.metadataReserveBytes)), multiply(actualOwners, 16384)), add(bridgeMetadata, pageMetadata));
  // This is the actual native forest view/route envelope. It is not one fresh
  // decoder(sumWidth), nor a full runtime reserve granted to each parent.
  const joinedViews = bridge ? parents.reduce((total, parent) => add(total, add(8192, multiply(3, parent.census.rootRouteRegistryBytes))), 65536) : 0;
  const newState = bridge ? add(bridge.packedConnectionBytes, add(bridge.creditRemainderBytes,
    add(bridge.rowStabilityBytes, add(multiply(bridge.projectionOwners, 16), add(bridge.newRouterActivityBytes, multiply(4, dModel)))))) : 0;
  const neuralBytes = sum(source => source.neuralLogicalBinaryBytes), memoryBytes = sum(source => source.memoryLogicalBinaryBytes), hostBytes = sum(source => source.hostLogicalBinaryBytes);
  const encoded = add(add(neuralBytes, memoryBytes), add(hostBytes, add(newState, joinedViews)));
  const metaplasticity = add(sum(source => add(source.creditRemainderBytes, source.rowStabilityBytes)),
    bridge ? add(bridge.creditRemainderBytes, bridge.rowStabilityBytes) : 0);
  const controls = add(sum(source => add(source.fixedActivityBytes, source.recurrentControlAndTraceBytes)),
    add(joinedViews, bridge ? add(bridge.newRouterActivityBytes, multiply(4, dModel)) : 0));
  const tile = Math.max(max(source => source.minimumPackedTileBytes), bridge?.minimumPackedTileBytes ?? 0);
  const scratch = Math.max(4 * MIB, max(source => source.minimumPackedTileScratchBytes), bridge?.minimumPackedTileScratchBytes ?? 0);
  const maximumOwner = Math.max(max(source => source.maximumPackedOwnerBytes), bridge?.maximumPackedOwnerBytes ?? 0);
  const leaves = sources.flatMap((source, index) => source.geometry.leaves.map(leaf => Object.freeze({ ...leaf,
    prefix: shape ? `parent[${index}].${leaf.prefix}` : leaf.prefix })));
  const context: NativeContextGeometry = Object.freeze({ leaves: Object.freeze(leaves) as unknown as NativeContextGeometry["leaves"],
    attentionLayers: sum(source => source.geometry.attentionLayers), kvBytesPerToken: sum(source => source.geometry.kvBytesPerToken),
    workspaceStateBytes: sum(source => source.geometry.workspaceStateBytes),
    connectedActivityBytes: add(sum(source => source.geometry.connectedActivityBytes), bridge ? add(bridge.newRouterActivityBytes, multiply(4, dModel)) : 0) });
  const cacheWindows = 2 * MIB + (384 + 320) * 1024 + 256 * 1024;
  // Resident source2 owners really require this floor. Cold owner3 pages and
  // retained snapshots are not silently expanded to whole float matrices.
  const readFloor = add(add(sum(source => source.residentUnpagedBytes), metadata), add(tile,
    add(scratch, add(cacheWindows, add(ULTRA_CHECKPOINT_READ_WINDOW_BYTES, joinedViews)))));
  const forward = add(multiply(128 * 8, sum(source => add(multiply(source.dModel, 3 * source.geometry.attentionLayers + 12), multiply(6, source.feedForward)))), 4 * MIB);
  const transferFloor = add(scratch, add(cacheWindows, add(ULTRA_CHECKPOINT_READ_WINDOW_BYTES, forward)));
  const minimumContext = safe(input.baselineContextTokens ?? 256, "baseline retained context", 1);
  const activityFloor = add(context.workspaceStateBytes, add(context.connectedActivityBytes,
    multiply(minimumContext, add(context.kvBytesPerToken, add(96, multiply(context.attentionLayers + 1, 16))))));
  const physical = sum(source => source.physicalPayloadBytes);
  const checkpoint = add(physical, bridge ? add(newState, add(joinedViews, bridgeMetadata)) : 0);
  const requiredStorage = add(checkpoint, add(safe(input.estimatedTrainingSourceBytes, "training-source storage"),
    add(safe(input.estimatedNeuralGrowthReserveBytes ?? 0, "growth storage"), safe(input.trainingScratchReserveBytes ?? 0, "training scratch storage"))));
  const resident = add(encoded, metadata);
  const result: UltraConnectedArchitectureProfile = Object.freeze({ format: "omni-ultra-connected-resource-profile", formatVersion: 1,
    architecture: "OmniCortex", origin: "preserved-native-forests", externalPretrainedWeights: false, hardwareTier: "ultra-workstation",
    dModel, layers: context.attentionLayers, feedForward: sum(source => source.feedForward), vsaDimensions,
    routerNeurons: shape?.routerNeurons ?? sources[0]!.routerNeurons, workingMemoryItems: items,
    workspaceLatents: leaves.reduce((count, leaf) => add(count, leaf.workspaceSlots), 0),
    maximumProjectionBytes: maximumOwner, pythonOwnerMetadataReserveBytes: metadata, packedMetaplasticityReserveBytes: metaplasticity,
    fixedControlBufferReserveBytes: controls, packedUpdateScratchBytes: scratch, packedForwardTensorReserveBytes: forward,
    residentInferenceStateBytes: resident, minimumTrainingStateBytes: add(resident, transferFloor), checkpointTensorBytes: checkpoint,
    minimumReadTileResidencyBytes: readFloor, checkpointReadWindowBytes: ULTRA_CHECKPOINT_READ_WINDOW_BYTES,
    packedPageMetadataReserveBytes: pageMetadata, corticalReadoutBytesPerToken: sum(source => source.corticalReadoutBytesPerToken),
    nonpackedControlBytes: controls, modelContextGeometry: context,
    parentActualInventories: Object.freeze(sources.map(ultraActualInventory)), ...(bridge ? { newBridgeInventory: bridge } : {}),
    sourceBindings: Object.freeze(parents.map(parent => Object.freeze({ regionId: parent.regionId, brainId: parent.census.source.brainId,
      metadataSha256: ultraPersistedCensusSource(parent.census).metadataSha256 }))),
    selectedEnvelope: Object.freeze({ systemRamBytes: ram, runtimeReserveBytes: runtime, coreBytes: core, activityBytes: activity, transferBytes: transfer, storagePoolBytes: storage }),
    encodedStateBytes: encoded, preservedHostBytes: hostBytes, requiredStorageBytes: requiredStorage,
    allocationFits: readFloor <= core && activityFloor <= activity && transferFloor <= transfer && requiredStorage <= storage,
    existingShapePreserved: true, automaticTierRecommendation: false, workingSetIsOsRssGuarantee: false,
    variableActivityRequiresLiveAdmission: true, neuralThroughputOrQualityMeasured: false });
  issuedProfiles.add(result); return result;
}

/** Main-issued current saved forest, including grown/parallel/paused state. */
export function ultraSavedArchitectureProfile(input: UltraSizingInput, census: UltraPersistedResourceCensus): UltraConnectedArchitectureProfile {
  complete(census); return profile(input, [{ regionId: "current", parentIds: [census.source.brainId], census }]);
}
/** Actual preserved parents plus only the declared NEW native bridge graph. */
export function ultraConnectedArchitectureProfile(input: UltraSizingInput,
  parents: readonly UltraConnectedSizingParent[], shape: UltraConnectedShape): UltraConnectedArchitectureProfile {
  return profile(input, parents, shape);
}
