/** Metadata-only actual Ultra snapshot census. No blob, tensor or model load. */
import { requireIssuedUltraInspectionSource, type UltraInspectionSourceProof } from "./ultraInspectionSource";
import { admitWholeBrainCatalogMemory, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";
import { ultraCorticalInventory } from "./ultraNativeInventory";
import type { NativeContextGeometry } from "./connectedResourceProfile";
import { ULTRA_NATIVE_BATCH_TILE, ULTRA_NATIVE_COLUMN_TILE, ULTRA_NATIVE_ROW_TILE } from "./ultraNativeArchitecture";
import { validateConnectedCompleteHeader } from "./ultraConnectedCompleteHeader";
import { validateUltraRouterGeometry } from "./ultraRouterGeometry";
import { wholeBrainCatalogCanonical, readWholeBrainCatalogMetadata } from "./wholeBrainCatalogPortability";
import { readUltraInspectionSource } from "./ultraInspectionSource";
import { createHash } from "node:crypto";
import { lstat, realpath } from "node:fs/promises";
import { join } from "node:path";

type Row = Record<string, unknown>;
const SHA = /^[a-f0-9]{64}$/;
const BLOB = Symbol("main-verified-Ultra-byte-reference");
interface Blob { readonly [BLOB]: true; readonly size: number; readonly sha256: string }
const issued = new WeakMap<UltraPersistedResourceCensus, UltraInspectionSourceProof>();
const issuedForests = new WeakMap<UltraPersistedResourceCensus, readonly Readonly<{ engine: string; brainId: string; metadataSha256: string }>[] >();
export class UltraCensusSourceChangedError extends Error {}
const integer = (value: unknown, label: string, minimum = 0): number => {
  const number = typeof value === "bigint" ? Number(value) : value;
  if (typeof number !== "number" || !Number.isSafeInteger(number) || number < minimum ||
      typeof value === "bigint" && BigInt(number) !== value) throw new Error(`Ultra saved ${label} is not an exact safe count.`);
  return number;
};
const plus = (a: number, b: number) => integer(a + b, "byte sum");
const times = (a: number, b: number) => integer(a * b, "byte product");
const row = (value: unknown): Row => {
  if (!value || typeof value !== "object" || Array.isArray(value) || isBlob(value)) throw new Error("Ultra saved census expected typed dictionary metadata.");
  return value as Row;
};
const list = (value: unknown): unknown[] => { if (!Array.isArray(value)) throw new Error("Ultra saved census expected ordered metadata."); return value; };
const isBlob = (value: unknown): value is Blob => !!value && typeof value === "object" && (value as Blob)[BLOB] === true;
const text = (value: unknown): string => { if (typeof value !== "string" || !value || value.includes("\0")) throw new Error("Ultra saved source identity differs."); return value; };
function version(value: unknown, expected: number): void { if (integer(value, "version") !== expected) throw new Error("Ultra saved owner encoding version differs."); }
function fields(value: Row, names: readonly string[]): void {
  if (Object.keys(value).length !== names.length || names.some(name => !Object.hasOwn(value, name))) throw new Error("Ultra saved typed field closure differs.");
}

// UltraCompleteState supplies the exact six MODULE_NAMES roots to the neural
// snapshot wrapper. Its durable aliases deliberately stay roots.<index>.*;
// this is interpretation of that closed source layout, not saved-path rebinding.
const NATIVE_ROOT_NAMES = ["decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities"] as const;
function nativeRootPath(path: string): string {
  if (!path.startsWith("roots.")) return path;
  const match = /^roots\.([0-5])(?:\.(.*))?$/.exec(path);
  if (!match) throw new Error("Ultra saved six-root source path has another root index.");
  return NATIVE_ROOT_NAMES[Number(match[1])]! + (match[2] ? "." + match[2] : "");
}

function decode(manifest: Row): { state: Row; logicalBytes: number; nodes: number; blobCount: number } {
  const blobs = new Map<string, Blob>();
  for (const value of list(manifest.blobs)) {
    const item = row(value), hash = text(item.sha256), size = integer(item.size, "blob bytes");
    if (!SHA.test(hash) || blobs.has(hash)) throw new Error("Ultra saved blob inventory differs.");
    blobs.set(hash, Object.freeze({ [BLOB]: true as const, sha256: hash, size }));
  }
  const used = new Set<string>(); let nodes = 0, logicalBytes = 0;
  function visit(node: unknown, depth: number): unknown {
    if (depth > 128 || !Array.isArray(node) || !node.length) throw new Error("Ultra saved metadata exceeds its typed Store2 depth.");
    nodes = plus(nodes, 1);
    const [tag, value] = node;
    if (tag === "n" && node.length === 1) return null;
    if (node.length !== 2) throw new Error("Ultra saved typed node differs.");
    if (tag === "x" && typeof value === "string") {
      const blob = blobs.get(value); if (!blob) throw new Error("Ultra saved byte reference has no declared blob.");
      used.add(value); logicalBytes = plus(logicalBytes, blob.size); return blob;
    }
    if (tag === "d") {
      const result: Row = Object.create(null) as Row;
      for (const item of list(value)) {
        const pair = list(item);
        if (pair.length !== 2 || typeof pair[0] !== "string" || Object.hasOwn(result, pair[0])) throw new Error("Ultra saved dictionary has duplicate/invalid fields.");
        result[pair[0]] = visit(pair[1], depth + 1);
      }
      return result;
    }
    if (tag === "l" || tag === "t") return list(value).map(item => visit(item, depth + 1));
    if (tag === "i" && typeof value === "string" && value.length <= 1025 && /^(?:0|-?[1-9][0-9]*)$/.test(value)) return BigInt(value);
    if (tag === "s" && typeof value === "string" || tag === "b" && typeof value === "boolean" ||
        tag === "f" && typeof value === "number" && Number.isFinite(value)) return value;
    throw new Error("Ultra saved census cannot execute or reinterpret a typed value.");
  }
  const state = row(visit(manifest.tree, 0));
  if (nodes !== integer(manifest.nodeCount, "node count", 1) || used.size !== blobs.size) throw new Error("Ultra saved node/byte-reference inventory is incomplete.");
  return { state, logicalBytes, nodes, blobCount: blobs.size };
}

function binaryBytes(value: unknown): number {
  let result = 0; const stack = [value];
  while (stack.length) {
    const item = stack.pop();
    if (isBlob(item)) result = plus(result, item.size);
    else if (Array.isArray(item)) { for (const child of item) stack.push(child); }
    else if (item && typeof item === "object") { for (const child of Object.values(item)) stack.push(child); }
  }
  return result;
}
function blobSize(value: unknown, expected?: number): number {
  if (!isBlob(value) || expected !== undefined && value.size !== expected) throw new Error("Ultra saved binary field has another exact geometry.");
  return value.size;
}
function shape(value: unknown): [number, number] {
  const dimensions = list(value);
  if (dimensions.length !== 2) throw new Error("Ultra saved matrix shape differs.");
  return [integer(dimensions[0], "rows", 1), integer(dimensions[1], "columns", 1)];
}
function stream(value: unknown, expected: number, pageBytes: number): number {
  const item = row(value);
  fields(item, ["length", "pages"]);
  if (integer(item.length, "stream length") !== expected) throw new Error("Ultra paged stream length differs from its geometry.");
  let total = 0;
  const pages = list(item.pages);
  for (const [index, value] of pages.entries()) {
    const page = row(value), size = integer(page.size, "page size", 1);
    fields(page, ["size", "sha256", "blob"]);
    if (size !== Math.min(pageBytes, expected - index * pageBytes) || !isBlob(page.blob) || page.sha256 !== page.blob.sha256) throw new Error("Ultra page/ref identity or boundary differs.");
    total = plus(total, blobSize(page.blob, size));
  }
  if (total !== expected) throw new Error("Ultra saved page closure is incomplete.");
  return total;
}
interface MatrixCensus { rows: number; columns: number; slots: number; active: number; paged: boolean;
  signs: number; strengths: number; resistance: number; endpoints: number; bytes: number; tile: number; scratch: number }
function projectionBiasColumns(entry: Row, owner: Row, primary: MatrixCensus, views: ReadonlyMap<string, Row>): number {
  let expected: number | undefined;
  for (const value of list(entry.paths)) {
    const path = text(value), view = path.endsWith(".owner") ? views.get(path.slice(0, -6)) : undefined;
    if (!view) continue;
    const config = row(view.configuration);
    if (config.format !== "omni-ultra-convolution-view") continue;
    fields(config, ["format", "version", "owner_id", "dimensions", "transposed", "in_channels", "out_channels",
      "kernel", "stride", "padding", "dilation", "groups", "padding_mode", "output_padding"]);
    version(config.version, 1);
    if (config.owner_id !== owner.owner_id || typeof config.transposed !== "boolean") throw new Error("Ultra convolution view has another packed owner.");
    const dimensions = integer(config.dimensions, "convolution dimensions", 1);
    const input = integer(config.in_channels, "convolution input channels", 1), output = integer(config.out_channels, "convolution output channels", 1);
    const groups = integer(config.groups, "convolution groups", 1);
    if (dimensions > 3 || input % groups || output % groups) throw new Error("Ultra convolution channel geometry differs.");
    const spatial = (value: unknown, label: string, minimum = 0): number[] => {
      const values = list(value);
      if (values.length !== dimensions) throw new Error("Ultra convolution spatial geometry differs.");
      return values.map(item => integer(item, label, minimum));
    };
    const kernel = spatial(config.kernel, "convolution kernel", 1), stride = spatial(config.stride, "convolution stride", 1);
    const dilation = spatial(config.dilation, "convolution dilation", 1), extra = spatial(config.output_padding, "convolution output padding");
    if (!["zeros", "reflect", "replicate", "circular"].includes(text(config.padding_mode))) throw new Error("Ultra convolution padding mode differs.");
    if (config.transposed) {
      spatial(config.padding, "convolution padding");
      if (config.padding_mode !== "zeros" || extra.some((value, index) => value >= Math.max(stride[index]!, dilation[index]!))) {
        throw new Error("Ultra transposed convolution padding differs.");
      }
    } else {
      if (typeof config.padding === "string") {
        if (config.padding !== "valid" && (config.padding !== "same" || stride.some(value => value !== 1))) throw new Error("Ultra convolution padding differs.");
      } else spatial(config.padding, "convolution padding");
      if (extra.some(value => value !== 0)) throw new Error("Ultra convolution output padding differs.");
    }
    const kernelCount = kernel.reduce(times, 1);
    const rows = config.transposed ? times(output, kernelCount) : output;
    const columns = config.transposed ? input / groups : times(input / groups, kernelCount);
    if (primary.rows !== rows || primary.columns !== columns || expected !== undefined && expected !== output) {
      throw new Error("Ultra convolution view and packed matrix geometry differ.");
    }
    expected = output;
  }
  return expected ?? primary.rows;
}
function matrix(value: unknown): MatrixCensus {
  const item = row(value); version(item.version, 1);
  const [rows, columns] = shape(item.shape), base = times(rows, columns);
  const lengths = [2, 5, 4].map(bits => times(rows, Math.ceil(times(columns, bits) / 8)));
  let slots: number, active: number, signs: number, strengths: number, resistance: number, endpoints: number;
  const parallel = row(item.parallel);
  if (item.format === "omni-ultra-connections") {
    const codebook = list(item.strengthCodebook);
    if (codebook.length !== 26 || codebook.some((code, index) => integer(code, "strength code") !== index + 1)) throw new Error("Ultra saved strengths are not the 26-level codebook.");
    endpoints = blobSize(parallel.endpoints); slots = active = integer(endpoints / 24, "independent parallel contact count");
    signs = plus(blobSize(item.signs, lengths[0]), blobSize(parallel.signs, Math.ceil(slots * 2 / 8)));
    strengths = plus(blobSize(item.strengths, lengths[1]), blobSize(parallel.strengths, Math.ceil(slots * 5 / 8)));
    resistance = plus(blobSize(item.resistance, lengths[2]), blobSize(parallel.resistance, Math.ceil(slots * 4 / 8)));
  } else if (item.format === "omni-ultra-paged-connections") {
    slots = integer(parallel.slots, "permanent parallel slots"); active = integer(parallel.active, "active parallel contacts");
    if (active > slots) throw new Error("Ultra saved parallel live/allocated counts differ.");
    const pageBytes = integer(item.page_bytes, "page bytes", 1), streams = row(item.streams);
    signs = plus(stream(streams.signs, lengths[0]!, pageBytes), stream(streams.parallel_signs, Math.ceil(slots * 2 / 8), pageBytes));
    strengths = plus(stream(streams.strengths, lengths[1]!, pageBytes), stream(streams.parallel_strengths, Math.ceil(slots * 5 / 8), pageBytes));
    resistance = plus(stream(streams.resistance, lengths[2]!, pageBytes), stream(streams.parallel_resistance, Math.ceil(slots * 4 / 8), pageBytes));
    endpoints = plus(stream(streams.parallel_endpoints, times(slots, 24), pageBytes), stream(streams.parallel_flags, slots, pageBytes));
  } else throw new Error("Ultra saved matrix is not an explicit resident/paged26 authority.");
  const tr = Math.min(rows, ULTRA_NATIVE_ROW_TILE), tc = Math.min(columns, ULTRA_NATIVE_COLUMN_TILE);
  integer(base + slots, "allocated contact slots");
  return { rows, columns, slots, active, paged: item.format === "omni-ultra-paged-connections", signs, strengths, resistance, endpoints,
    bytes: plus(plus(signs, strengths), plus(resistance, endpoints)),
    tile: tr * [2, 5, 4].reduce((sum, bits) => sum + Math.ceil(tc * bits / 8), 0),
    scratch: 32768 + tr * tc * 16 + ULTRA_NATIVE_BATCH_TILE * (tr + tc) * 128 + 8192 + tr * tc * 96 };
}
function vectorBytes(value: unknown, length: number, dtype: "int16" | "uint8", storage?: Row): number {
  const size = times(length, dtype === "int16" ? 2 : 1);
  if (isBlob(value)) {
    if (storage) throw new Error("Ultra owner3 cannot silently materialize resident credits/history.");
    return blobSize(value, size);
  }
  const item = row(value);
  fields(item, ["format", "version", "owner_scope", "dtype", "endianness", "value_range", "length", "page_bytes", "pages"]);
  if (item.format !== "omni-ultra-paged-activity" || item.dtype !== dtype || item.endianness !== "little" || integer(item.length, "vector length") !== length) throw new Error("Ultra saved credit/control vector differs.");
  version(item.version, 1);
  const range = list(item.value_range), expected = dtype === "int16" ? [-32767, 32767] : [0, 15];
  if (range.length !== 2 || range.some((number, index) => typeof number !== "bigint" || number !== BigInt(expected[index]!)) ||
      storage && (item.owner_scope !== storage.owner_scope || item.page_bytes !== storage.page_bytes)) throw new Error("Ultra paged credit/history range or pool differs.");
  return stream({ length: BigInt(size), pages: item.pages }, size, integer(item.page_bytes, "vector page bytes", 1));
}

export interface UltraPersistedResourceCensus {
  readonly format: "omni-main-ultra-saved-resource-census";
  readonly version: 1;
  readonly source: Readonly<{ brainId: string; metadataSha256: string; neuralManifestSha256: string; memoryManifestSha256: string; hostManifestSha256: string }>;
  readonly completeForest: boolean;
  readonly dModel: number;
  readonly vsaDimensions: number;
  readonly feedForward: number;
  readonly routerNeurons: number;
  readonly workingMemoryItems: number;
  readonly rootRouteRegistryBytes: number;
  readonly projectionOwners: number;
  readonly recurrentOwners: number;
  readonly corticalOwners: number;
  readonly activityOwners: number;
  readonly logicalProjectionParameters: number;
  readonly allocatedConnectionSlots: number;
  readonly parallelContactSlots: number;
  readonly activeParallelContacts: number;
  readonly packedSignBytes: number;
  readonly packedStrengthBytes: number;
  readonly packedResistanceBytes: number;
  readonly parallelEndpointBytes: number;
  readonly creditRemainderBytes: number;
  readonly rowStabilityBytes: number;
  readonly learnedCellControlBytes: number;
  readonly recurrentControlAndTraceBytes: number;
  readonly fixedActivityBytes: number;
  readonly neuralLogicalBinaryBytes: number;
  readonly memoryLogicalBinaryBytes: number;
  readonly hostLogicalBinaryBytes: number;
  readonly physicalPayloadBytes: number;
  readonly metadataReserveBytes: number;
  readonly residentUnpagedBytes: number;
  readonly maximumPackedOwnerBytes: number;
  readonly minimumPackedTileBytes: number;
  readonly minimumPackedTileScratchBytes: number;
  readonly corticalReadoutBytesPerToken: number;
  readonly memoryCounts: Readonly<{ neurons: number; assemblies: number; synapses: number }>;
  readonly geometry: NativeContextGeometry;
  readonly savedBytesAreOsRss: false;
  readonly neuralThroughputOrQualityMeasured: false;
}

export function requireIssuedUltraPersistedCensus(value: unknown): UltraPersistedResourceCensus {
  if (!value || typeof value !== "object" || !issued.has(value as UltraPersistedResourceCensus)) throw new Error("Ultra RCC requires an actual main-issued saved census.");
  return value as UltraPersistedResourceCensus;
}

/** Exact immutable source custody for other main-side descriptor consumers. */
export function ultraPersistedCensusSource(value: UltraPersistedResourceCensus): UltraInspectionSourceProof {
  requireIssuedUltraPersistedCensus(value); return issued.get(value)!;
}

/** Closed descriptor4 evidence keys, not a renderer-supplied resource claim. */
export const ULTRA_ACTUAL_INVENTORY_KEYS = Object.freeze([
  "projectionOwners", "recurrentOwners", "corticalOwners", "activityOwners", "logicalProjectionParameters", "allocatedConnectionSlots",
  "parallelContactSlots", "activeParallelContacts", "packedSignBytes", "packedStrengthBytes", "packedResistanceBytes", "parallelEndpointBytes",
  "creditRemainderBytes", "rowStabilityBytes", "learnedCellControlBytes", "recurrentControlAndTraceBytes", "fixedActivityBytes",
  "neuralLogicalBinaryBytes", "memoryLogicalBinaryBytes", "hostLogicalBinaryBytes", "physicalPayloadBytes", "metadataReserveBytes",
  "residentUnpagedBytes", "maximumPackedOwnerBytes", "minimumPackedTileBytes", "minimumPackedTileScratchBytes", "corticalReadoutBytesPerToken"
] as const);
export type UltraActualInventory = Readonly<Pick<UltraPersistedResourceCensus, typeof ULTRA_ACTUAL_INVENTORY_KEYS[number]>>;
export function ultraActualInventory(value: UltraPersistedResourceCensus): UltraActualInventory {
  requireIssuedUltraPersistedCensus(value);
  if (!value.completeForest) throw new Error("Ultra actual inventory requires the complete current parent forest.");
  return Object.freeze(Object.fromEntries(ULTRA_ACTUAL_INVENTORY_KEYS.map(key => [key, value[key]]))) as UltraActualInventory;
}

/** Re-check all metadata/generation bindings after planning callbacks. It is
 * still not a perpetual read/allocate lock; final publication retains its CAS.
 */
export async function assertUltraForestCensusCurrent(value: UltraPersistedResourceCensus,
  options: WholeBrainCatalogReadOptions = {}): Promise<void> {
  requireIssuedUltraPersistedCensus(value);
  const sources = issuedForests.get(value);
  if (!value.completeForest || !sources) throw new Error("Ultra RCC requires a filesystem-bound issued current-forest census.");
  for (const source of sources) {
    options.signal?.throwIfAborted();
    try {
      if (await realpath(source.engine) !== source.engine || (await lstat(source.engine)).isSymbolicLink()) throw new Error("Current component path changed.");
      const proof = await readUltraInspectionSource(source.engine, source.brainId, undefined, options);
      if (proof.metadataSha256 !== source.metadataSha256) throw new Error("Current metadata hash changed.");
    } catch (error) {
      options.signal?.throwIfAborted();
      throw new UltraCensusSourceChangedError(`Ultra RCC source changed after its current-forest census: ${error instanceof Error ? error.message : String(error)}`);
    }
  }
}

/** Internal join: child neural owners are already flattened in global neural3. */
export function joinUltraPersistedCensus(root: UltraPersistedResourceCensus,
  children: readonly UltraPersistedResourceCensus[]): UltraPersistedResourceCensus {
  const source = ultraPersistedCensusSource(root);
  if (!children.length || source.metadata.ultra_connected === undefined || root.completeForest) throw new Error("Ultra recursive census requires its explicit connected current children.");
  const header = validateConnectedCompleteHeader(source.metadata.ultra_connected, source.metadata);
  if (children.length !== header.parents.length) throw new Error("Ultra recursive census omitted a current parent.");
  for (const [index, child] of children.entries()) {
    requireIssuedUltraPersistedCensus(child);
    if (!child.completeForest) throw new Error("Ultra current child census has an incomplete recursive forest.");
    const record = header.parents[index]!, childSource = ultraPersistedCensusSource(child);
    if (record.currentBrainId !== child.source.brainId || record.currentMetadataSha256 !== child.source.metadataSha256 ||
        wholeBrainCatalogCanonical(record.currentParent) !== wholeBrainCatalogCanonical(childSource.metadata.ultra_state)) throw new Error("Ultra current child census differs from its exact parent binding.");
  }
  const sum = (key: "memoryLogicalBinaryBytes" | "hostLogicalBinaryBytes" | "physicalPayloadBytes" | "metadataReserveBytes") =>
    children.reduce((total, child) => plus(total, child[key]), root[key]);
  const result: UltraPersistedResourceCensus = Object.freeze({ ...root, completeForest: true,
    memoryLogicalBinaryBytes: sum("memoryLogicalBinaryBytes"), hostLogicalBinaryBytes: sum("hostLogicalBinaryBytes"),
    physicalPayloadBytes: sum("physicalPayloadBytes"), metadataReserveBytes: sum("metadataReserveBytes"),
    memoryCounts: Object.freeze({ neurons: children.reduce((total, child) => plus(total, child.memoryCounts.neurons), root.memoryCounts.neurons),
      assemblies: children.reduce((total, child) => plus(total, child.memoryCounts.assemblies), root.memoryCounts.assemblies),
      synapses: children.reduce((total, child) => plus(total, child.memoryCounts.synapses), root.memoryCounts.synapses) }) });
  issued.set(result, source); return result;
}

/** Own only admitted metadata; packed blob bytes remain cold and unmodified. */
export async function ultraPersistedResourceCensus(rawProof: UltraInspectionSourceProof,
  options: WholeBrainCatalogReadOptions = {}): Promise<UltraPersistedResourceCensus> {
  const proof = requireIssuedUltraInspectionSource(rawProof);
  const manifests = [proof.neuralManifest, proof.memoryManifest, proof.hostManifest];
  const metadataReserveBytes = [...manifests, ...Object.values(proof.currentMemoryManifests)].reduce((sum, manifest) => plus(sum,
    plus(times(integer(manifest.nodeCount, "metadata nodes"), 256), times(list(manifest.blobs).length, 512))), 65536);
  await admitWholeBrainCatalogMemory(options, times(metadataReserveBytes, 2), "Ultra saved resource census metadata");
  const neural = decode(proof.neuralManifest), memory = decode(proof.memoryManifest), host = decode(proof.hostManifest);
  if (neural.state.format !== "omni-ultra-native-neural-state") throw new Error("Ultra RCC source is not native26 state.");
  const stateVersion = integer(neural.state.version, "neural state version");
  if (stateVersion !== 2 && stateVersion !== 3) throw new Error("Ultra RCC source has an unsupported native owner closure.");
  if (stateVersion === 3) {
    const header = validateConnectedCompleteHeader(proof.metadata.ultra_connected, proof.metadata);
    if (row(neural.state.connectedOwnership).sha256 !== header.ownership.sha256) throw new Error("Ultra global neural3 and current component ownership differ.");
  } else if (proof.metadata.ultra_connected !== undefined) throw new Error("Ultra connected source cannot substitute a single native neural2 tree.");
  const projections = list(neural.state.projections), recurrences = list(neural.state.recurrences), cortical = list(neural.state.cortical), activity = list(neural.state.activity);
  const allViews = list(neural.state.views).map(row), viewsByPath = new Map<string, Row>();
  for (const view of allViews) {
    const path = text(view.path);
    if (viewsByPath.has(path)) throw new Error("Ultra saved native view path occurs twice.");
    viewsByPath.set(path, view);
  }
  const counts = { projectionOwners: projections.length, recurrentOwners: recurrences.length, corticalOwners: cortical.length,
    activityOwners: activity.length, logicalProjectionParameters: 0, allocatedConnectionSlots: 0, parallelContactSlots: 0,
    activeParallelContacts: 0, packedSignBytes: 0, packedStrengthBytes: 0, packedResistanceBytes: 0,
    parallelEndpointBytes: 0, creditRemainderBytes: 0, rowStabilityBytes: 0, learnedCellControlBytes: 0,
    recurrentControlAndTraceBytes: 0, fixedActivityBytes: 0, residentUnpagedBytes: 0, maximumPackedOwnerBytes: 0,
    minimumPackedTileBytes: 0, minimumPackedTileScratchBytes: 0, corticalReadoutBytesPerToken: 0 };
  const identities = new Set<string>(), ownerPaths = new Map<string, { owner: Row; matrix: MatrixCensus }>();
  const interpretedOwnerPaths = new Map<string, { owner: Row; matrix: MatrixCensus }>();
  function identity(entry: Row): void {
    const id = text(entry.ownerId); if (identities.has(id)) throw new Error("Ultra saved learned/activity owner occurs twice."); identities.add(id);
  }
  function accountMatrix(part: MatrixCensus): void {
    counts.packedSignBytes = plus(counts.packedSignBytes, part.signs);
    counts.packedStrengthBytes = plus(counts.packedStrengthBytes, part.strengths);
    counts.packedResistanceBytes = plus(counts.packedResistanceBytes, part.resistance);
    counts.parallelEndpointBytes = plus(counts.parallelEndpointBytes, part.endpoints);
    counts.allocatedConnectionSlots = plus(counts.allocatedConnectionSlots, plus(times(part.rows, part.columns), part.slots));
    counts.parallelContactSlots = plus(counts.parallelContactSlots, part.slots);
    counts.activeParallelContacts = plus(counts.activeParallelContacts, part.active);
    counts.minimumPackedTileBytes = Math.max(counts.minimumPackedTileBytes, part.tile);
    counts.minimumPackedTileScratchBytes = Math.max(counts.minimumPackedTileScratchBytes, part.scratch);
  }
  for (const value of projections) {
    options.signal?.throwIfAborted(); const entry = row(value), owner = row(entry.state); identity(entry);
    const v = integer(owner.version, "projection version");
    if (v === 2 ? owner.format !== "omni-ultra-torch-packed-owner" : v !== 3 || owner.format !== "omni-ultra-torch-paged-owner") throw new Error("Ultra saved projection owner is not version2/3 packed26.");
    fields(owner, ["format", "version", "owner_id", "matrix", "eligibility", "bias", "bias_eligibility", "scale", "learning_rate", "revision",
      "row_stability", "bias_row_stability", "stability_strength", "pending_stability_events",
      ...(v === 3 ? ["storage", "eligibility_binding", "bias_eligibility_binding"] : [])]);
    const storage = v === 3 ? row(owner.storage) : undefined;
    if (storage) {
      fields(storage, ["mode", "owner_scope", "page_bytes", "dirty_page_limit"]);
      if (storage.mode !== "paged-integer-v3" || integer(storage.dirty_page_limit, "dirty page limit", 2) > 64) throw new Error("Ultra paged owner storage differs.");
      text(storage.owner_scope); integer(storage.page_bytes, "pool page bytes", 1);
    }
    const primary = matrix(owner.matrix), bias = owner.bias === null ? undefined : matrix(owner.bias);
    const biasColumns = projectionBiasColumns(entry, owner, primary, viewsByPath);
    if (bias && (bias.rows !== 1 || bias.columns !== biasColumns)) throw new Error("Ultra saved bias is not its separate projection owner.");
    let credits = 0, rows = 0;
    for (const [part, credit, stability] of [[primary, owner.eligibility, owner.row_stability],
      [bias, owner.bias_eligibility, owner.bias_row_stability]] as const) {
      if (part) {
        accountMatrix(part);
        credits = plus(credits, vectorBytes(credit, plus(times(part.rows, part.columns), part.slots), "int16", storage));
        rows = plus(rows, vectorBytes(stability, part.rows, "uint8", storage));
        counts.logicalProjectionParameters = plus(counts.logicalProjectionParameters, plus(times(part.rows, part.columns), part.active));
      } else { vectorBytes(credit, 0, "int16", storage); vectorBytes(stability, 0, "uint8", storage); }
    }
    counts.creditRemainderBytes = plus(counts.creditRemainderBytes, credits);
    counts.rowStabilityBytes = plus(counts.rowStabilityBytes, rows);
    const ownerBytes = plus(primary.bytes, bias?.bytes ?? 0);
    counts.maximumPackedOwnerBytes = Math.max(counts.maximumPackedOwnerBytes, ownerBytes);
    if (v === 3 && (!primary.paged || bias && !bias.paged)) throw new Error("Ultra owner3 cannot silently materialize resident connections.");
    const resident = v === 2 ? plus(credits, rows) : 0;
    counts.residentUnpagedBytes = plus(counts.residentUnpagedBytes, plus(16, plus(resident,
      plus(primary.paged ? 0 : primary.bytes, bias?.paged === false ? bias.bytes : 0))));
    for (const path of list(entry.paths)) {
      const name = text(path); if (ownerPaths.has(name)) throw new Error("Ultra saved projection path aliases a different owner.");
      ownerPaths.set(name, { owner, matrix: primary });
      const interpreted = nativeRootPath(name), previous = interpretedOwnerPaths.get(interpreted);
      if (previous && previous.owner !== owner) throw new Error("Ultra saved source root aliases a different packed owner.");
      interpretedOwnerPaths.set(interpreted, { owner, matrix: primary });
    }
  }
  for (const value of recurrences) {
    const entry = row(value), owner = row(entry.state); identity(entry);
    if (owner.format !== "omni-ultra-native-stdp-recurrence") throw new Error("Ultra recurrence encoding differs."); version(owner.version, 1);
    for (const layer of list(owner.layers)) {
      const part = matrix(row(layer).matrix); accountMatrix(part);
      counts.maximumPackedOwnerBytes = Math.max(counts.maximumPackedOwnerBytes, part.bytes);
    }
    const total = binaryBytes(owner), matrixBytes = list(owner.layers).reduce<number>((sum, layer) => plus(sum, binaryBytes(row(layer).matrix)), 0);
    counts.recurrentControlAndTraceBytes = plus(counts.recurrentControlAndTraceBytes, integer(total - matrixBytes, "recurrent controls/traces"));
    if (owner.storage === "resident") counts.residentUnpagedBytes = plus(counts.residentUnpagedBytes, total);
    else if (owner.storage !== "paged") throw new Error("Ultra recurrence storage mode differs.");
  }
  let cursorBytes = 0;
  for (const value of cortical) {
    const entry = row(value), owner = row(entry.state); identity(entry);
    if (owner.format !== "omni-ultra-tensor-cortical-controls") throw new Error("Ultra learned cell controls differ."); version(owner.version, 2);
    const width = integer(owner.width, "cortical width", 1), codes = binaryBytes(owner.codes), credits = binaryBytes(owner.remainders);
    const expected = ultraCorticalInventory({ dModel: width });
    if (codes !== expected.learnedCellControlBytes || credits !== expected.creditRemainderBytes) throw new Error("Ultra cortical control families/width differ.");
    counts.learnedCellControlBytes = plus(counts.learnedCellControlBytes, codes);
    counts.creditRemainderBytes = plus(counts.creditRemainderBytes, credits);
    counts.residentUnpagedBytes = plus(counts.residentUnpagedBytes, plus(codes, credits));
    counts.corticalReadoutBytesPerToken = plus(counts.corticalReadoutBytesPerToken, expected.retainedReadoutBytesPerToken);
    cursorBytes = plus(cursorBytes, expected.minimumFloat32CursorPayloadBytes);
  }
  let rootRouteRegistryBytes = 0;
  for (const value of activity) {
    const entry = row(value); identity(entry);
    counts.fixedActivityBytes = plus(counts.fixedActivityBytes, binaryBytes(entry.buffers));
    if (list(entry.paths).some(path => ["decoder.tool_route_head", "decoder.action_argument_head"].includes(nativeRootPath(text(path))))) {
      rootRouteRegistryBytes = plus(rootRouteRegistryBytes, binaryBytes(entry.buffers));
    }
  }
  counts.residentUnpagedBytes = plus(counts.residentUnpagedBytes, counts.fixedActivityBytes);
  const views = allViews.filter(value => value.path === value.aliasOf);
  const leaves: NativeContextGeometry["leaves"] = [];
  for (const view of views) {
    const path = text(view.path), match = /^(.*(?:^|\.)decoder)\.embedding$/.exec(nativeRootPath(path));
    if (!match || row(view.configuration).format !== "omni-ultra-torch-embedding") continue;
    const root = path.slice(0, -"embedding".length), embedding = ownerPaths.get(path + ".owner");
    if (!embedding || embedding.matrix.rows !== 261) throw new Error("Ultra saved byte embedding closure is absent.");
    const width = embedding.matrix.columns, blocks = new Set<number>(); let slots: number | undefined;
    for (const candidate of views) {
      const name = text(candidate.path), local = name.startsWith(root) ? name.slice(root.length) : "";
      const block = /^blocks\.(\d+)\.attention\.qkv$/.exec(local);
      if (block) {
        const geometry = ownerPaths.get(name + ".owner")?.matrix;
        if (!geometry || geometry.columns !== width || geometry.rows !== 3 * width) throw new Error("Ultra saved grown attention width differs.");
        blocks.add(integer(Number(block[1]), "grown layer index"));
      }
      if (local === "global_workspace.latent_table") {
        const geometry = ownerPaths.get(name + ".owner")?.matrix;
        if (row(candidate.configuration).format !== "omni-ultra-torch-embedding" || !geometry || geometry.columns !== width) {
          throw new Error("Ultra actual workspace embedding differs.");
        }
        slots = geometry.rows;
      } else if (local === "global_workspace.latent_table.projection") {
        const geometry = ownerPaths.get(name + ".owner")?.matrix;
        if (row(candidate.configuration).format !== "omni-ultra-torch-linear" || !geometry || geometry.rows !== width) {
          throw new Error("Ultra actual workspace table projection differs.");
        }
        slots = geometry.columns;
      }
    }
    if (!slots || [...blocks].some(index => index >= blocks.size)) throw new Error("Ultra grown depth/workspace has a missing actual owner.");
    leaves.push(Object.freeze({ prefix: root, width, layers: blocks.size, workspaceSlots: slots }));
  }
  if (!leaves.length) throw new Error("Ultra saved census lacks its actual native decoder leaf geometry.");
  const config = row(proof.metadata.config), dModel = leaves.reduce((sum, leaf) => plus(sum, leaf.width), 0);
  const bridge = interpretedOwnerPaths.get("memory_bridge.owner"), router = interpretedOwnerPaths.get("router.input_projection.owner");
  const originalRouterNeurons = integer(config.router_neurons, "saved router size", 1);
  let actualRouterNeurons = originalRouterNeurons;
  if (proof.metadata.ultra_router_geometry !== undefined && proof.metadata.ultra_router_geometry !== null) {
    const recorded = validateUltraRouterGeometry(proof.metadata.ultra_router_geometry, originalRouterNeurons);
    const output = interpretedOwnerPaths.get("router.output_projection.owner");
    const recurrent = recurrences.map(row).find(entry => list(entry.paths).some(path => nativeRootPath(text(path)) === "router.synapses"));
    const routerActivity = activity.map(row).find(entry => list(entry.paths).some(path => nativeRootPath(text(path)) === "router"));
    const populationActivity = activity.map(row).find(entry => list(entry.paths).some(path => nativeRootPath(text(path)) === "router.population"));
    if (!router || !output || !recurrent || !routerActivity || !populationActivity || !recorded.targetPaths.includes("router")) {
      throw new Error("Ultra router journal has a missing actual native owner/activity closure.");
    }
    const checks = { domainScope: recorded.domainOwner === row(row(proof.metadata.mutable_state).pointer).owner && recorded.domainOwner === neural.state.ownerScope,
      inputOwner: recorded.inputOwnerId === router.owner.owner_id, outputOwner: recorded.outputOwnerId === output.owner.owner_id,
      recurrenceOwner: recorded.recurrenceOwnerId === row(recurrent.state).ownerId,
      projectionShape: router.matrix.rows === recorded.neurons && output.matrix.rows === dModel && output.matrix.columns === recorded.neurons,
      recurrenceShape: list(row(recurrent.state).shape).length === 2 && list(row(recurrent.state).shape).every(size => integer(size, "recurrent shape", 1) === recorded.neurons),
      routerActivity: row(routerActivity.configuration).type === "AssociativeSpikingRouter" && integer(row(routerActivity.configuration).neurons, "router activity geometry", 1) === recorded.neurons &&
        integer(row(routerActivity.configuration).ideaDim, "router activity input", 1) === dModel,
      populationActivity: row(populationActivity.configuration).type === "LIFPopulation" && integer(row(populationActivity.configuration).neurons, "LIF activity geometry", 1) === recorded.neurons };
    const mismatch = Object.entries(checks).find(([_key, valid]) => !valid);
    if (mismatch) throw new Error(`Ultra router journal differs from its actual native owner/activity closure (${mismatch[0]}).`);
    const routerBuffers = row(routerActivity.buffers), populationBuffers = row(populationActivity.buffers);
    const endpoints = row(routerBuffers.region_ends);
    if (endpoints.dtype !== "int64" || list(endpoints.shape).length !== 1 || integer(list(endpoints.shape)[0], "router region count", 1) !== recorded.regionEnds.length ||
      binaryBytes(endpoints) !== times(8, recorded.regionEnds.length) ||
      ["membrane", "spike_count"].some(name => { const buffer = row(populationBuffers[name]); return buffer.dtype !== "float32" ||
        list(buffer.shape).length !== 1 || integer(list(buffer.shape)[0], "LIF activity shape", 1) !== recorded.neurons || binaryBytes(buffer) !== times(4, recorded.neurons); })) {
      throw new Error("Ultra router journal has another saved region/LIF activity geometry.");
    }
    actualRouterNeurons = recorded.neurons;
  }
  if (!bridge || bridge.matrix.rows !== dModel || !router || router.matrix.columns !== dModel ||
      integer(config.d_model, "saved root width", 1) !== dModel || integer(config.vsa_dim, "saved memory width", 1) !== bridge.matrix.columns ||
      actualRouterNeurons !== router.matrix.rows) throw new Error("Ultra saved config differs from current native owner geometry.");
  const attentionLayers = leaves.reduce((sum, leaf) => plus(sum, leaf.layers), 0);
  const geometry: NativeContextGeometry = Object.freeze({ leaves: Object.freeze(leaves) as unknown as NativeContextGeometry["leaves"], attentionLayers,
    kvBytesPerToken: plus(leaves.reduce((sum, leaf) => plus(sum, times(8, times(leaf.layers, leaf.width))), 0), counts.corticalReadoutBytesPerToken),
    workspaceStateBytes: leaves.reduce((sum, leaf) => plus(sum, times(4, times(leaf.workspaceSlots, 2 * leaf.width + 1))), 0),
    connectedActivityBytes: plus(cursorBytes, counts.fixedActivityBytes) });
  const native = row(proof.binding.nativeSource), parent = row(proof.metadata.ultra_state);
  const result: UltraPersistedResourceCensus = Object.freeze({ format: "omni-main-ultra-saved-resource-census", version: 1,
    source: Object.freeze({ brainId: text(proof.metadata.brain_id), metadataSha256: proof.metadataSha256,
      neuralManifestSha256: text(row(native.neural).manifestSha256), memoryManifestSha256: text(row(native.memory).manifestSha256),
      hostManifestSha256: text(row(parent.pointer).manifestSha256) }),
    // A connected neural3 tree flattens learned owners, but its additional
    // parent memory/accepted-state pointers need the complete recursive schema.
    completeForest: stateVersion === 2 && proof.metadata.connected_regions === undefined && proof.metadata.ultra_connected === undefined,
    dModel, vsaDimensions: bridge.matrix.columns, feedForward: integer(config.d_ff, "saved feed-forward geometry", 1),
    routerNeurons: router.matrix.rows, workingMemoryItems: integer(config.working_memory_slots, "saved working items", 1), rootRouteRegistryBytes,
    ...counts, neuralLogicalBinaryBytes: neural.logicalBytes, memoryLogicalBinaryBytes: memory.logicalBytes,
    hostLogicalBinaryBytes: host.logicalBytes,
    physicalPayloadBytes: manifests.reduce((sum, manifest) => plus(sum, integer(manifest.payloadBytes, "physical payload")), 0),
    metadataReserveBytes, memoryCounts: Object.freeze({ neurons: integer(row(memory.state.counts).neurons, "local memory neurons"),
      assemblies: integer(row(memory.state.counts).assemblies, "local memory assemblies"), synapses: integer(row(memory.state.counts).synapses, "local memory synapses") }), geometry,
    savedBytesAreOsRss: false, neuralThroughputOrQualityMeasured: false });
  issued.set(result, proof); return result;
}

/** Read CURRENT recursive closure only. Original parents remain provenance,
 * not another runtime forest. Every actual current checkpoint path still
 * contributes to disk payload, even when it repeats flattened neural bytes.
 */
export async function readUltraPersistedForestCensus(engine: string, brainId: string,
  metadataValue?: unknown, options: WholeBrainCatalogReadOptions = {}): Promise<UltraPersistedResourceCensus> {
  interface Frame { engine: string; census: UltraPersistedResourceCensus; children: UltraPersistedResourceCensus[];
    header?: ReturnType<typeof validateConnectedCompleteHeader>; next: number }
  const frames: Frame[] = [], sources: Array<{ engine: string; brainId: string; metadataSha256: string }> = [];
  let metadataHeld = 0;
  const open = async (directory: string, id: string, expected?: { sha256: string; parent: unknown }, initial?: unknown): Promise<Frame> => {
    options.signal?.throwIfAborted();
    const proof = await readUltraInspectionSource(directory, id, initial, options);
    if (expected && (proof.metadataSha256 !== expected.sha256 ||
        wholeBrainCatalogCanonical(proof.metadata.ultra_state) !== wholeBrainCatalogCanonical(expected.parent))) throw new Error("Ultra current child source/hash changed.");
    const census = await ultraPersistedResourceCensus(proof, options);
    metadataHeld = plus(metadataHeld, times(census.metadataReserveBytes, 2));
    await admitWholeBrainCatalogMemory(options, metadataHeld, "Ultra complete recursive current-source census");
    sources.push({ engine: directory, brainId: id, metadataSha256: proof.metadataSha256 });
    return { engine: directory, census, children: [], next: 0,
      ...(proof.metadata.ultra_connected === undefined ? {} : { header: validateConnectedCompleteHeader(proof.metadata.ultra_connected, proof.metadata) }) };
  };
  frames.push(await open(await realpath(engine), brainId, undefined, metadataValue));
  let result: UltraPersistedResourceCensus | undefined;
  // Explicit stack avoids an arbitrary graph-depth cutoff or JS call-stack
  // overflow. Every extra node must pass the same aggregate metadata admission.
  while (frames.length) {
    const frame = frames.at(-1)!;
    if (frame.header && frame.next < frame.header.parents.length) {
      const parent = frame.header.parents[frame.next++]!;
      let directory = frame.engine;
      for (const part of parent.currentEnginePath.split("/")) {
        directory = join(directory, part);
        const stat = await lstat(directory);
        if (stat.isSymbolicLink() || !stat.isDirectory()) throw new Error("Ultra current component directory is not an owned immutable path.");
      }
      frames.push(await open(directory, parent.currentBrainId, { sha256: parent.currentMetadataSha256, parent: parent.currentParent }));
    } else {
      const completed = frame.header ? joinUltraPersistedCensus(frame.census, frame.children) : frame.census;
      if (!completed.completeForest) throw new Error("Ultra saved forest is incomplete; refusing fresh/legacy estimates.");
      frames.pop();
      if (frames.length) frames.at(-1)!.children.push(completed); else result = completed;
    }
  }
  // Issuance is a coherent snapshot, not perpetual custody of mutable files.
  // Normal final source/CAS checks still apply before allocation/publication.
  for (const source of sources) {
    const current = await readWholeBrainCatalogMetadata(join(source.engine, "brain.json"), options);
    if (createHash("sha256").update(current.raw).digest("hex") !== source.metadataSha256) throw new Error("Ultra source changed during recursive resource inspection.");
  }
  issuedForests.set(result!, Object.freeze(sources.map(source => Object.freeze(source))));
  return result!;
}
