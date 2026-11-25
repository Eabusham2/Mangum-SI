/** Closed descriptor7 DATA mirror of basic_connected_layout.py.
 * No constructor, loaded Source, RNG state, permission, resource fit or public
 * availability is issued here. Descriptor6 remains a distinct solo format.
 */
import { createHash } from "node:crypto";
import type { StandardHardwareTier } from "../shared/types";
import { basicPackedOwnerPayload, canonicalBasicData, positiveHalfBits } from "./basicNativeArchitecture";

export const BASIC_CONNECTED_ARCHITECTURE_VERSION = 7;
export const BASIC_CONNECTED_RUNTIME_PROFILE = "native-basic-connected-radix3-g128-f16-v1";
export const BASIC_CONNECTED_PLAN_FORMAT = "omni-basic-connected-constructor-plan";
const FORMAT = "omni-main-selected-native-architecture";
const SHA = /^[a-f0-9]{64}$/;
const NAME = /^[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*$/;
const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const FIELDS = ["format", "formatVersion", "architecture", "architectureChoice", "externalPretrainedWeights", "hardwareTier",
  "runtimeProfile", "qualityEvidence", "connectedDescriptorSha256", "shape", "regions", "parents", "owners", "rngBank", "sizing", "sha256"] as const;
const SOURCE_FIELDS = ["regionId", "sourceId", "formatVersion", "metadataSha256", "stateGeneration", "generationManifestSha256",
  "domainSha256", "birthSha256", "completeStateSha256", "constructorSha256", "rngStreams", "dModel", "vsaDimensions", "owners"] as const;
const SHAPE_FIELDS = ["dModel", "vsaDimensions", "vocabSize", "regions", "newRootLayers", "newRootFeedForward", "newRootHeads",
  "routerNeurons", "workingMemoryItems", "maxSequenceLength", "liquidSteps", "liquidMode", "modalityChannels", "imageSize", "audioSamples", "videoFrames", "seed"] as const;
const OWNER_FIELDS = ["name", "rows", "columns", "bias", "scaleBits", "rngStream", "sourceName", "initialLevel"] as const;
type Row = Record<string, unknown>;
type InitialLevel = -1 | 0 | 1 | null;

function object(value: unknown, fields?: readonly string[]): Row {
  if (!value || typeof value !== "object" || Array.isArray(value)
      || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) throw new Error("Basic connected descriptor needs plain DATA objects.");
  const properties = Object.getOwnPropertyDescriptors(value), keys = Reflect.ownKeys(properties);
  if (keys.some(key => typeof key !== "string" || !properties[key]?.enumerable || !("value" in properties[key]!))
      || fields && (keys.length !== fields.length || fields.some(key => !Object.hasOwn(properties, key))))
    throw new Error("Basic connected descriptor field closure differs.");
  return value as Row;
}

function array(value: unknown): unknown[] {
  if (!Array.isArray(value) || Object.getPrototypeOf(value) !== Array.prototype
      || Reflect.ownKeys(value).length !== value.length + 1 || Object.keys(value).length !== value.length)
    throw new Error("Basic connected descriptor requires dense plain DATA arrays.");
  for (let index = 0; index < value.length; index++) {
    const field = Object.getOwnPropertyDescriptor(value, String(index));
    if (!field?.enumerable || !("value" in field)) throw new Error("Basic connected arrays cannot contain holes/accessors.");
  }
  return value;
}

function integer(value: unknown, label: string, minimum = 0): number {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < minimum)
    throw new Error(`Basic connected ${label} must be an exact bounded integer.`);
  return value;
}

function safe(value: bigint, label: string): number {
  if (value < 0n || value > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error(`Basic connected ${label} exceeds exact safe arithmetic.`);
  return Number(value);
}
function sum(...values: number[]): number { return safe(values.reduce((total, value) => total + BigInt(value), 0n), "dimension sum"); }
function product(...values: number[]): number { return safe(values.reduce((total, value) => total * BigInt(value), 1n), "dimension product"); }
function hash(value: unknown, label: string): string {
  if (typeof value !== "string" || !SHA.test(value)) throw new Error(`Basic connected ${label} is not an exact SHA256.`);
  return value;
}
function identity(value: unknown): string {
  if (typeof value !== "string" || !ID.test(value)) throw new Error("Basic connected source identity differs.");
  return value;
}
function scaleBits(value: unknown): number {
  const bits = integer(value, "FP16 scale bits");
  // Positive binary16 codes1..0x7bff include subnormals and exclude zero,
  // the sign bit, infinities and all NaNs, exactly as Python struct '<e'.
  if (bits < 1 || bits >= 0x7c00) throw new Error("Basic connected scale must be finite positive FP16 DATA.");
  return bits;
}
function equal(first: unknown, second: unknown): boolean { return canonicalBasicData(first) === canonicalBasicData(second); }

export interface BasicConnectedOwnerData {
  name: string; rows: number; columns: number; bias: boolean; scaleBits: number;
  rngStream: string; sourceName: string | null; initialLevel: InitialLevel;
}
export interface BasicConnectedRngStreamData { streamId: string; bytes: number; sha256: string }
export interface BasicConnectedRegionData {
  regionId: string; sourceId: string; formatVersion: 6 | 7; metadataSha256: string; stateGeneration: string;
  generationManifestSha256: string; domainSha256: string; birthSha256: string; completeStateSha256: string;
  constructorSha256: string; rngStreams: BasicConnectedRngStreamData[]; dModel: number; vsaDimensions: number;
  owners: BasicConnectedOwnerData[];
}
export interface BasicConnectedShape {
  dModel: number; vsaDimensions: number; vocabSize: number; regions: number; newRootLayers: number;
  newRootFeedForward: number; newRootHeads: number; routerNeurons: number; workingMemoryItems: number;
  maxSequenceLength: number; liquidSteps: number; liquidMode: "cfc" | "ltc"; modalityChannels: number;
  imageSize: number; audioSamples: number; videoFrames: number; seed: number;
}
export interface BasicConnectedParentData { parentId: string; regionId: string; generationSha256: string }
export interface BasicConnectedBankRegionData {
  regionId: string; sourceStream: string; streamId: string; key: string; bytes: number; sha256: string;
}
export interface BasicConnectedRngBankData {
  format: "omni-basic-connected-rng-bank"; version: 1; root: "state.basic_private_rng";
  regions: BasicConnectedBankRegionData[];
}
export interface BasicNapMemoryData {
  format: "omni-basic-nap-memory-layout";
  version: 1;
  feedForwards: Array<{ modulePath: string; width: number;
    levels: Array<{ updateInterval: number; rank: number; experts: number }> }>;
}
export interface BasicConnectedArchitectureDescriptor {
  format: typeof FORMAT; formatVersion: typeof BASIC_CONNECTED_ARCHITECTURE_VERSION; architecture: "OmniCortex";
  architectureChoice: "basic"; externalPretrainedWeights: false; hardwareTier: StandardHardwareTier;
  runtimeProfile: typeof BASIC_CONNECTED_RUNTIME_PROFILE; qualityEvidence: "unmeasured-native-quality-deferred";
  connectedDescriptorSha256: string; shape: BasicConnectedShape; regions: BasicConnectedRegionData[];
  parents: BasicConnectedParentData[]; owners: BasicConnectedOwnerData[]; rngBank: BasicConnectedRngBankData;
  sizing: Record<string, string | number | boolean | null>; sha256: string;
  /** Present only when merged parents actually contain Nap-learned contacts. */
  napMemory?: BasicNapMemoryData;
}

function napMemoryValue(value: unknown, owners: readonly BasicConnectedOwnerData[]): BasicNapMemoryData | undefined {
  const actual = owners.filter(owner => owner.name.includes(".nap_levels."));
  if (value === undefined) {
    if (actual.length) throw new Error("Basic Nap contacts require their exact memory-level layout.");
    return undefined;
  }
  const row = object(value, ["format", "version", "feedForwards"]);
  if (row.format !== "omni-basic-nap-memory-layout" || row.version !== 1)
    throw new Error("Basic Nap memory layout has another format.");
  const byName = new Map(owners.map(owner => [owner.name, owner]));
  const expected = new Set<string>();
  let previousPath = "";
  const feedForwards = array(row.feedForwards).map(value => {
    const item = object(value, ["modulePath", "width", "levels"]), path = item.modulePath;
    if (typeof path !== "string" || !/^decoder(?:\.regions\.(?:0|[1-9]\d*)\.decoder)*\.blocks\.(?:0|[1-9]\d*)\.feed_forward$/.test(path)
        || path <= previousPath) throw new Error("Basic Nap FFN paths must be canonical, sorted and distinct.");
    previousPath = path;
    const width = integer(item.width, "Nap width", 1), up = byName.get(path + ".up"), down = byName.get(path + ".down");
    if (!up || !down || up.columns !== width || down.rows !== width || up.rows !== product(2, down.columns))
      throw new Error("Basic Nap layout does not resolve the original FFN width.");
    let previousInterval = 0;
    const levels = array(item.levels).map((value, index) => {
      const level = object(value, ["updateInterval", "rank", "experts"]);
      const updateInterval = integer(level.updateInterval, "Nap update interval", 1);
      const rank = integer(level.rank, "Nap rank", 1), experts = integer(level.experts, "Nap expert count", 1);
      if (rank > width || previousInterval && (updateInterval <= previousInterval || updateInterval % previousInterval)
          || experts > Math.floor((actual.length - expected.size) / 3))
        throw new Error("Basic Nap rank, update cadence or contact extent differs.");
      previousInterval = updateInterval;
      const prefix = `${path}.nap_levels.${index}`;
      for (let expert = 0; expert < experts; expert++) {
        for (const [name, rows, columns] of [[`${prefix}.experts.${expert}.a`, rank, width],
          [`${prefix}.experts.${expert}.b`, width, rank], [`${prefix}.routes.${expert}`, 1, width]] as const) {
          const owner = byName.get(name);
          if (!owner || owner.rows !== rows || owner.columns !== columns || owner.bias || expected.has(name))
            throw new Error("Basic Nap A/B/route contacts do not match their declared native layout.");
          expected.add(name);
        }
      }
      return { updateInterval, rank, experts };
    });
    if (!levels.length) throw new Error("Basic Nap memory cannot contain an empty level chain.");
    return { modulePath: path, width, levels };
  });
  if (!feedForwards.length || expected.size !== actual.length || actual.some(owner => !expected.has(owner.name)))
    throw new Error("Basic Nap memory omits or invents learned contacts.");
  return { format: "omni-basic-nap-memory-layout", version: 1, feedForwards };
}

/** Namespace DATA only: never a seed or a replacement private RNG state. */
export function basicConnectedMappedStreamId(regionId: string, sourceStream: string): string {
  identity(regionId); identity(sourceStream);
  return "s" + createHash("sha256").update(regionId + "\0" + sourceStream, "utf8").digest("hex").slice(0, 32);
}

export function validateBasicConnectedOwner(value: unknown): BasicConnectedOwnerData {
  const row = object(value, OWNER_FIELDS);
  if (typeof row.name !== "string" || !NAME.test(row.name) || typeof row.bias !== "boolean"
      || row.sourceName !== null && (typeof row.sourceName !== "string" || !NAME.test(row.sourceName))
      || row.initialLevel !== null && (typeof row.initialLevel !== "number" || ![-1, 0, 1].includes(row.initialLevel)))
    throw new Error("Basic connected owner has another qualified source/initializer role.");
  const rows = integer(row.rows, "rows", 1), columns = integer(row.columns, "columns", 1);
  basicPackedOwnerPayload(rows, columns, row.bias);
  return { name: row.name, rows, columns, bias: row.bias, scaleBits: scaleBits(row.scaleBits),
    rngStream: identity(row.rngStream), sourceName: row.sourceName as string | null, initialLevel: row.initialLevel as InitialLevel };
}

function shapeValue(value: unknown): BasicConnectedShape {
  const row = object(value, SHAPE_FIELDS);
  for (const field of SHAPE_FIELDS) if (field !== "liquidMode") integer(row[field], field, field === "seed" ? 0 : 1);
  const shape = row as unknown as BasicConnectedShape;
  if (shape.vocabSize !== 261 || shape.maxSequenceLength < 8 || !["cfc", "ltc"].includes(shape.liquidMode)
      || shape.dModel % shape.newRootHeads || (shape.dModel / shape.newRootHeads) % 2)
    throw new Error("Basic connected root sampler/head geometry differs.");
  return { ...shape };
}

function regionValue(value: unknown): BasicConnectedRegionData {
  const row = object(value, SOURCE_FIELDS);
  const regionId = identity(row.regionId), sourceId = identity(row.sourceId);
  if (regionId === "root" || row.formatVersion !== 6 && row.formatVersion !== 7)
    throw new Error("Basic connected region has another original architecture/namespace.");
  for (const field of ["metadataSha256", "stateGeneration", "generationManifestSha256", "domainSha256", "birthSha256", "completeStateSha256", "constructorSha256"])
    hash(row[field], field);
  const streams = new Set<string>();
  const rngStreams = array(row.rngStreams).map(value => {
    const item = object(value, ["streamId", "bytes", "sha256"]), streamId = identity(item.streamId);
    const bytes = integer(item.bytes, "regional U8 RNG extent", 1);
    if (streams.has(streamId) || bytes > 65536) throw new Error("Basic connected source duplicated/changed its bounded original RNG stream.");
    streams.add(streamId);
    return { streamId, bytes, sha256: hash(item.sha256, "regional RNG hash") };
  });
  if (!streams.has("root") || row.formatVersion === 6 && streams.size !== 1)
    throw new Error("Basic connected source omitted/reseeded its original Root RNG stream.");
  const names = new Set<string>();
  const owners = array(row.owners).map(value => {
    const owner = validateBasicConnectedOwner(value);
    if (names.has(owner.name) || !streams.has(owner.rngStream)) throw new Error("Basic source owner name/RNG membership is not closed.");
    names.add(owner.name); return owner;
  });
  if (!owners.length) throw new Error("Basic connected source omitted its original actual owner inventory.");
  return { ...row, regionId, sourceId, rngStreams, owners, dModel: integer(row.dModel, "regional width", 1),
    vsaDimensions: integer(row.vsaDimensions, "regional VSA width", 1) } as unknown as BasicConnectedRegionData;
}

function freshOwner(name: string, rows: number, columns: number, bias: boolean, scale: number, initialLevel: InitialLevel = null): BasicConnectedOwnerData {
  basicPackedOwnerPayload(rows, columns, bias);
  return { name, rows, columns, bias, scaleBits: positiveHalfBits(scale), rngStream: "root", sourceName: null, initialLevel };
}

function rootOwners(shape: BasicConnectedShape): BasicConnectedOwnerData[] {
  const d = shape.dModel, v = shape.vsaDimensions, n = shape.routerNeurons, two = product(2, d), three = product(3, d);
  const owners = [freshOwner("memory_bridge", d, v, true, Math.sqrt(3 / sum(d, v))),
    freshOwner("idea_adapter.0", two, d, true, Math.sqrt(3 / three)), freshOwner("idea_adapter.2", d, two, true, Math.sqrt(3 / three)),
    freshOwner("router.input_projection", n, d, true, Math.sqrt(3 / sum(d, n))),
    freshOwner("router.output_projection", d, n, true, Math.sqrt(3 / sum(d, n)))];
  if (shape.liquidMode === "cfc") {
    for (const name of ["candidate", "gate", "time_constant"]) owners.push(freshOwner("liquid.cell." + name, d, two, true, Math.sqrt(3 / three)));
  } else {
    for (const name of ["conductance", "reversal"]) owners.push(freshOwner("liquid.cell." + name, d, two, true, Math.sqrt(3 / three)));
    owners.push(freshOwner("liquid.cell.input_drive", d, d, true, Math.sqrt(3 / two)),
      freshOwner("liquid.cell.leak_logit", d, 1, false, .25, -1), freshOwner("liquid.cell.capacitance_logit", d, 1, false, .25, 0));
  }
  owners.push(freshOwner("liquid.controls", 4, d, true, Math.sqrt(3 / sum(d, 4))));
  return owners;
}

function expectedOwners(shape: BasicConnectedShape, regions: readonly BasicConnectedRegionData[]): BasicConnectedOwnerData[] {
  const result: BasicConnectedOwnerData[] = [];
  for (const [index, source] of regions.entries()) for (const owner of source.owners) result.push({ ...owner,
    name: `decoder.regions.${index}.` + owner.name, rngStream: basicConnectedMappedStreamId(source.regionId, owner.rngStream),
    sourceName: owner.name, initialLevel: null });
  for (const [index, source] of regions.entries()) result.push(freshOwner(`decoder.regions.${index}.recall_projection`,
    source.vsaDimensions, source.dModel, false, Math.sqrt(3 / sum(source.dModel, source.vsaDimensions))));
  for (const role of ["action_argument_head.transition.exchange", "workspace_exchange", "cortical_exchange"]) for (let target = 0; target < regions.length; target++)
    for (let source = 0; source < regions.length; source++) if (source !== target) {
      const rows = regions[target]!.dModel, columns = regions[source]!.dModel;
      result.push(freshOwner(`decoder.${role}.bridges.r${source}_to_r${target}`, rows, columns, false, Math.sqrt(3 / sum(rows, columns)), 0));
    }
  result.push(...rootOwners(shape));
  // The existing ConnectedModalityHub's one learned regional selector is
  // separate from the nine/eleven root integration owners above.
  result.push(freshOwner("modalities.selector", shape.regions, shape.dModel, true,
    Math.sqrt(3 / sum(shape.dModel, shape.regions))));
  return result;
}

function expectedBank(regions: readonly BasicConnectedRegionData[]): BasicConnectedRngBankData {
  return { format: "omni-basic-connected-rng-bank", version: 1, root: "state.basic_private_rng",
    regions: regions.flatMap(source => source.rngStreams.map(item => {
      const streamId = basicConnectedMappedStreamId(source.regionId, item.streamId);
      return { regionId: source.regionId, sourceStream: item.streamId, streamId,
        key: "state.basic_connected_rng." + streamId, bytes: item.bytes, sha256: item.sha256 };
    })) };
}

function parts(shapeInput: unknown, regionsInput: unknown, parentsInput: unknown) {
  const shape = shapeValue(shapeInput), regions = array(regionsInput).map(regionValue);
  if (!regions.length || regions.length !== shape.regions) throw new Error("Basic connected root omitted its actual region extent.");
  const ids = new Set<string>(), sources = new Set<string>();
  for (const source of regions) {
    if (ids.has(source.regionId) || sources.has(source.sourceId)) throw new Error("Basic connected region/source identities are duplicated.");
    ids.add(source.regionId); sources.add(source.sourceId);
  }
  if (sum(...regions.map(source => source.dModel)) !== shape.dModel || sum(...regions.map(source => source.vsaDimensions)) !== shape.vsaDimensions)
    throw new Error("Basic connected root changed preserved regional coordinates.");
  const parentIds = new Set<string>();
  const parents = array(parentsInput).map(value => {
    const row = object(value, ["parentId", "regionId", "generationSha256"]), parentId = identity(row.parentId);
    if (parentIds.has(parentId) || typeof row.regionId !== "string" || !ids.has(row.regionId)) throw new Error("Basic connected parent aliases changed their distinct actual histories.");
    parentIds.add(parentId);
    return { parentId, regionId: row.regionId, generationSha256: hash(row.generationSha256, "complete parent seal") };
  });
  if (parents.length < 2) throw new Error("Basic connected descriptor needs its real parent aliases.");
  return { shape, regions, parents };
}

export function basicConnectedArchitectureSha256(value: unknown): string {
  const row = object(value), payload = { ...row }; delete payload.sha256;
  return createHash("sha256").update(canonicalBasicData(payload), "utf8").digest("hex");
}

export function validateBasicConnectedArchitectureDescriptor(value: unknown): BasicConnectedArchitectureDescriptor {
  const raw = object(value);
  const row = object(raw, Object.hasOwn(raw, "napMemory") ? [...FIELDS, "napMemory"] : FIELDS);
  if (row.format !== FORMAT || row.formatVersion !== 7 || row.architecture !== "OmniCortex" || row.architectureChoice !== "basic"
      || row.externalPretrainedWeights !== false || !["micro", "personal", "gpu", "workstation"].includes(row.hardwareTier as string)
      || row.runtimeProfile !== BASIC_CONNECTED_RUNTIME_PROFILE || row.qualityEvidence !== "unmeasured-native-quality-deferred")
    throw new Error("Basic connected descriptor7 has another closed architecture/profile identity.");
  hash(row.connectedDescriptorSha256, "preserved-parent descriptor hash");
  const { shape, regions, parents } = parts(row.shape, row.regions, row.parents), supplied = array(row.owners);
  const count = safe(regions.reduce((total, source) => total + BigInt(source.owners.length), 0n)
    + BigInt(regions.length) + 3n * BigInt(regions.length) * BigInt(regions.length - 1)
    + BigInt(shape.liquidMode === "cfc" ? 10 : 12), "actual owner count");
  if (supplied.length !== count) throw new Error("Basic connected descriptor omitted its bounded actual owner recipe.");
  const names = new Set<string>(), streams = new Set(["root", ...regions.flatMap(source => source.rngStreams.map(item => basicConnectedMappedStreamId(source.regionId, item.streamId)))]);
  const owners = supplied.map(value => {
    const owner = validateBasicConnectedOwner(value);
    if (names.has(owner.name) || !streams.has(owner.rngStream)) throw new Error("Basic connected owners alias another name/private RNG stream.");
    names.add(owner.name); return owner;
  });
  const expected = expectedOwners(shape, regions);
  const napMemory = napMemoryValue(row.napMemory, owners);
  // Python permits interleaving retained/new entries, but fixes the order
  // WITHIN each group. Do not silently require a new total order here.
  if (!equal(owners.filter(owner => owner.sourceName !== null), expected.filter(owner => owner.sourceName !== null))
      || !equal(owners.filter(owner => owner.sourceName === null), expected.filter(owner => owner.sourceName === null)))
    throw new Error("Basic connected owner payload/source/initialization recipe changed.");
  const bank = object(row.rngBank, ["format", "version", "root", "regions"]), rngBank = expectedBank(regions);
  for (const item of array(bank.regions)) object(item, ["regionId", "sourceStream", "streamId", "key", "bytes", "sha256"]);
  if (!equal(bank, rngBank)) throw new Error("Basic connected RNG bank lost/reseeded an original private stream.");
  const sizing = object(row.sizing);
  if (Object.values(sizing).some(item => item !== null && typeof item !== "string" && typeof item !== "boolean"
      && !(typeof item === "number" && Number.isSafeInteger(item)))) throw new Error("Basic connected sizing must be bounded flat DATA.");
  if (basicConnectedArchitectureSha256(row) !== hash(row.sha256, "descriptor checksum")) throw new Error("Basic connected descriptor7 canonical UTF8 hash differs.");
  return { ...row, shape, regions, parents, owners, rngBank, sizing: { ...sizing },
    ...(napMemory ? { napMemory } : {}) } as unknown as BasicConnectedArchitectureDescriptor;
}

export function makeBasicConnectedArchitecture(options: {
  connectedDescriptorSha256: string; shape: BasicConnectedShape; regions: BasicConnectedRegionData[];
  parents: BasicConnectedParentData[]; hardwareTier: StandardHardwareTier;
  sizing: BasicConnectedArchitectureDescriptor["sizing"];
  napMemory?: BasicNapMemoryData;
}): BasicConnectedArchitectureDescriptor {
  const { shape, regions, parents } = parts(options.shape, options.regions, options.parents);
  const value = { format: FORMAT, formatVersion: 7, architecture: "OmniCortex", architectureChoice: "basic",
    externalPretrainedWeights: false, hardwareTier: options.hardwareTier, runtimeProfile: BASIC_CONNECTED_RUNTIME_PROFILE,
    qualityEvidence: "unmeasured-native-quality-deferred", connectedDescriptorSha256: options.connectedDescriptorSha256,
    shape, regions, parents, owners: expectedOwners(shape, regions), rngBank: expectedBank(regions), sizing: options.sizing,
    ...(options.napMemory !== undefined ? { napMemory: options.napMemory } : {}) };
  return validateBasicConnectedArchitectureDescriptor({ ...value, sha256: basicConnectedArchitectureSha256(value) });
}
