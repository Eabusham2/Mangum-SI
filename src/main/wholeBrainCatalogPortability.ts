import { createHash } from "node:crypto";
import { constants } from "node:fs";
import { lstat, open, realpath } from "node:fs/promises";
import { isAbsolute, join, relative as pathRelative, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { freemem } from "node:os";
import { getHeapStatistics } from "node:v8";
import type { StreamingZipSource } from "./streamingZip";
import { sqliteFilename } from "./sqliteFilename";
import { validateConnectedCompleteHeader } from "./ultraConnectedCompleteHeader";
import type { SpillPoolAuthority } from "./spillPoolAuthority";
import { basicConnectedSavedInventory } from "./basicConnectedSavedInventory";
import { validateBasicBrainShape } from "./basicNativeArchitecture";
import { basicSavedGrowthOwners } from "./basicSavedLayoutInventory";
import { validateNapState } from "./napState";
import { validateMiniNativeArchitectureDescriptor } from "./miniNativeArchitecture";
import type { MiniCatalogSourceBinding } from "../shared/wholeBrainInspection";

const CATALOG_FORMAT = "omni-whole-brain-catalog";
const LINEAGE_FORMAT = "omni-whole-brain-catalog-lineage";
const LINEAGE_SHARD_FORMAT = "omni-whole-brain-catalog-lineage-shard";
const LINEAGE_SHARD_BYTES = 64 * 1024;
const SHA = /^[a-f0-9]{64}$/;
type Row = Record<string, unknown>;
export interface WholeBrainCatalogReadOptions {
  prefix?: string;
  signal?: AbortSignal;
  admit?(bytes: number, purpose: string): Promise<void> | void;
  /** Actual installation-local picker owner, never bundle/token/PID flags. */
  pendingMediaData?: SpillPoolAuthority;
  /** Owned extraction can separate the Mini root/MSS from catalog entries. */
  miniBoundaryDirectory?: string;
  miniMetadataPath?: string;
  miniStateDirectory?: string;
}
export async function admitWholeBrainCatalogMemory(options: WholeBrainCatalogReadOptions, bytes: number, purpose: string): Promise<void> {
  options.signal?.throwIfAborted();
  const inspect = (): void => {
    if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > freemem() || bytes > getHeapStatistics().heap_size_limit - process.memoryUsage().heapUsed)
      throw new Error(`Whole-brain catalog ${purpose} awaits physical/heap transfer memory.`);
  };
  inspect(); await options.admit?.(bytes, purpose); options.signal?.throwIfAborted(); inspect();
}
/** Exact-size guarded read before JSON decoding; a valid checksum is not RAM admission. */
export async function readWholeBrainCatalogMetadata(path: string, options: WholeBrainCatalogReadOptions = {},
  expected?: { bytes: number; sha256: string }): Promise<{ raw: Buffer; value: unknown }> {
  const before = await lstat(path, { bigint: true });
  const actualPath = await realpath(path);
  if (!before.isFile() || before.isSymbolicLink() || before.size > BigInt(Number.MAX_SAFE_INTEGER) ||
      expected && BigInt(expected.bytes) !== before.size) throw new Error("Unsafe or changed whole-brain JSON source.");
  const bytes = Number(before.size); await admitWholeBrainCatalogMemory(options, bytes * 8 + 65536, "JSON scratch");
  const input = await open(actualPath, constants.O_RDONLY | (process.platform === "win32" ? 0 : constants.O_NOFOLLOW));
  const identity = (value: typeof before) => [value.dev, value.ino, value.size, value.mtimeNs, value.ctimeNs].join(":");
  try {
    if (identity(await input.stat({ bigint: true })) !== identity(before)) throw new Error("Whole-brain JSON changed before its admitted read.");
    const raw = Buffer.alloc(bytes); let offset = 0;
    while (offset < bytes) { options.signal?.throwIfAborted(); const read = await input.read(raw, offset, Math.min(65536, bytes - offset), offset); if (!read.bytesRead) throw new Error("Whole-brain JSON ended before admitted bytes."); offset += read.bytesRead; }
    if (identity(await input.stat({ bigint: true })) !== identity(before) || identity(await lstat(path, { bigint: true })) !== identity(before) || await realpath(path) !== actualPath) throw new Error("Whole-brain JSON changed during its admitted read.");
    options.signal?.throwIfAborted(); if (expected && createHash("sha256").update(raw).digest("hex") !== expected.sha256) throw new Error("Whole-brain JSON checksum differs after admitted read.");
    return { raw, value: JSON.parse(raw.toString("utf8")) };
  } finally { await input.close(); }
}

export function safeWholeBrainCatalogPath(path: string): boolean {
  return /^whole-brain-catalog\/(?:blobs\/[a-f0-9]{64}\.json|index\/[a-f0-9]{64}\.sqlite3|lineage\/blobs\/[a-f0-9]{64}\.json|lineage\/sources\/[a-f0-9]{64}\/whole-brain-catalog\/(?:blobs\/[a-f0-9]{64}\.json|index\/[a-f0-9]{64}\.sqlite3))$/.test(path);
}

export interface WholeBrainCatalogFile {
  relativePath: string;
  sourcePath?: string;
  contents?: Uint8Array;
  bytes: number;
  sha256: string;
}
export interface WholeBrainCatalogClosure {
  sourceBrainId: string;
  sourceMetadataSha256: string;
  pointer: Row;
  files: Map<string, WholeBrainCatalogFile>;
}
export interface WholeBrainCatalogLineageEntry {
  entryKeySha256: string;
  entrySha256: string;
  sourceBrainId: string;
  sourceMetadataSha256: string;
  catalogBindingSha256: string;
  coreGeneration: string;
  substrateGeneration: string;
  closureRoot: string;
  catalogPointer: Row;
}
export interface WholeBrainCatalogLineageClosure {
  pointer?: Row;
  entries: Map<string, WholeBrainCatalogLineageEntry>;
  files: Map<string, WholeBrainCatalogFile>;
}
export interface WholeBrainCatalogAdoption {
  metadata: Row;
  files: Map<string, WholeBrainCatalogFile>;
  current: boolean;
}

const object = (value: unknown, label = "whole-brain catalog"): Row => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error(`${label} is not an object.`);
  return value as Row;
};
const count = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
const text = (value: unknown, label: string): string => {
  if (typeof value !== "string" || !value || value.includes("\0")) throw new Error(`Invalid ${label}.`);
  return value;
};
const codepoint = (a: string, b: string): number => a < b ? -1 : a > b ? 1 : 0;
const exactKeys = (value: Row, names: readonly string[], label: string): void => {
  if (Object.keys(value).sort(codepoint).join("\0") !== [...names].sort(codepoint).join("\0"))
    throw new Error(`${label} shape differs.`);
};
export function wholeBrainCatalogCanonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(wholeBrainCatalogCanonical).join(",")}]`;
  if (value && typeof value === "object") return `{${Object.entries(value as Row).sort(([a], [b]) => codepoint(a, b))
    .map(([key, item]) => `${JSON.stringify(key)}:${wholeBrainCatalogCanonical(item)}`).join(",")}}`;
  return JSON.stringify(value) ?? "null";
}
export function wholeBrainCatalogDigest(value: unknown): string {
  return createHash("sha256").update(wholeBrainCatalogCanonical(value)).digest("hex");
}
function safeRelative(value: unknown, pattern: RegExp): string {
  const path = text(value, "whole-brain catalog path");
  if (!pattern.test(path) || path.startsWith("/") || path.includes("\\") || path.split("/").some(part => !part || part === "." || part === ".."))
    throw new Error("Unsafe whole-brain catalog path.");
  return path;
}
async function safeFile(root: string, relative: string, expectedBytes: number | undefined,
  expectedSha256: string, signal?: AbortSignal): Promise<WholeBrainCatalogFile> {
  signal?.throwIfAborted();
  const base = await realpath(resolve(root)), path = join(base, ...relative.split("/"));
  const [before, actual] = await Promise.all([lstat(path), realpath(path)]);
  const owned = pathRelative(base, resolve(actual));
  if (!before.isFile() || before.isSymbolicLink() || resolve(actual) !== resolve(path) || !owned || owned.startsWith("..") || isAbsolute(owned) ||
      expectedBytes !== undefined && before.size !== expectedBytes)
    throw new Error("Whole-brain catalog source identity differs.");
  const handle = await open(path, constants.O_RDONLY | (process.platform === "win32" ? 0 : constants.O_NOFOLLOW));
  const identity = (value: Awaited<ReturnType<typeof lstat>>): string =>
    [value.dev, value.ino, value.size, value.mtimeMs, value.ctimeMs].join(":");
  try {
    const opened = await handle.stat();
    if (identity(opened) !== identity(before)) throw new Error("Whole-brain catalog changed while opening.");
    const digest = createHash("sha256");
    for await (const chunk of handle.createReadStream({ autoClose: false })) {
      signal?.throwIfAborted(); digest.update(chunk);
    }
    const [after, named, finalPath] = await Promise.all([handle.stat(), lstat(path), realpath(path)]);
    signal?.throwIfAborted();
    if (identity(after) !== identity(before) || identity(named) !== identity(before) || finalPath !== actual)
      throw new Error("Whole-brain catalog changed while reading.");
    const sha256 = digest.digest("hex");
    if (sha256 !== expectedSha256) throw new Error("Whole-brain catalog checksum differs.");
    return { relativePath: relative, sourcePath: path, bytes: before.size, sha256 };
  } finally { await handle.close(); }
}
/** Basic catalog DATA framing, not a code checksum or runtime capability. */
export function basicCatalogDataDigest(value: unknown): string {
  const digest = createHash("sha256"), active = new Set<object>();
  const order = (left: string, right: string): number => {
    const a = left[Symbol.iterator](), b = right[Symbol.iterator]();
    for (;;) {
      const first = a.next(), second = b.next();
      if (first.done || second.done) return first.done === second.done ? 0 : first.done ? -1 : 1;
      const delta = first.value.codePointAt(0)! - second.value.codePointAt(0)!;
      if (delta) return delta;
    }
  };
  const string = (part: string): void => {
    for (let index = 0; index < part.length; index++) {
      const value = part.charCodeAt(index);
      if (value >= 0xd800 && value <= 0xdbff) {
        const next = part.charCodeAt(++index);
        if (!(next >= 0xdc00 && next <= 0xdfff)) throw new Error("Basic catalog DATA has invalid strict UTF8 text.");
      } else if (value >= 0xdc00 && value <= 0xdfff) throw new Error("Basic catalog DATA has invalid strict UTF8 text.");
    }
    digest.update(`s${Buffer.byteLength(part, "utf8")}:`, "ascii");
    // Keep UTF16 surrogate pairs together while bounding each UTF8 copy.
    for (let offset = 0; offset < part.length;) {
      let end = Math.min(part.length, offset + 4096);
      if (end < part.length && part.charCodeAt(end - 1) >= 0xd800 && part.charCodeAt(end - 1) <= 0xdbff) end--;
      digest.update(part.slice(offset, end), "utf8"); offset = end;
    }
  };
  const visit = (part: unknown): void => {
    if (part === null) { digest.update("n"); return; }
    if (typeof part === "boolean") { digest.update(part ? "t" : "f"); return; }
    if (typeof part === "number") {
      if (!Number.isFinite(part)) throw new Error("Basic catalog DATA has a nonfinite JSON number.");
      const bytes = Buffer.allocUnsafe(8); bytes.writeDoubleLE(part); digest.update("d"); digest.update(bytes); return;
    }
    if (typeof part === "string") { string(part); return; }
    if (!part || typeof part !== "object" || active.has(part)) throw new Error("Basic catalog DATA must be closed noncyclic JSON.");
    active.add(part);
    try {
      if (Array.isArray(part)) {
        digest.update(`[${part.length}:`, "ascii"); for (const item of part) visit(item); digest.update("]");
      } else {
        const row = part as Row, names = Object.keys(row).sort(order);
        digest.update(`{${names.length}:`, "ascii"); for (const name of names) { string(name); visit(row[name]); } digest.update("}");
      }
    } finally { active.delete(part); }
  };
  visit(value); return digest.digest("hex");
}

export function checkedBasicCatalogSourceBinding(value: unknown): Row {
  const row = object(value, "Basic catalog source binding");
  exactKeys(row, ["format", "version", "sourceId", "stateGeneration", "domainSha256"], "Basic catalog source binding");
  if (row.format !== "omni-basic-native-mss-catalog-binding" || row.version !== 1 ||
      typeof row.sourceId !== "string" || !row.sourceId || row.sourceId.includes("\0") ||
      typeof row.stateGeneration !== "string" || !SHA.test(row.stateGeneration) ||
      typeof row.domainSha256 !== "string" || !SHA.test(row.domainSha256)) throw new Error("Invalid Basic unified-MSS catalog source binding.");
  return row;
}

export function checkedMiniCatalogSourceBinding(value: unknown): MiniCatalogSourceBinding {
  const row = object(value, "Mini catalog source binding");
  const hashes = ["coreSha256", "generationSha256", "nativeArchitectureSha256"] as const;
  exactKeys(row, ["format", ...hashes], "Mini catalog source binding");
  if (row.format !== "omni-mini-application-checkpoint-1" ||
      hashes.some(key => { const value = row[key]; return typeof value !== "string" || !SHA.test(value); }))
    throw new Error("Invalid Mini native catalog source receipt.");
  return structuredClone(row) as unknown as MiniCatalogSourceBinding;
}

export function checkMiniCatalogOwnerRecord(row: Row, generation: unknown): void {
  const native = row.sourceKind === "mini-unified-mss" || row.miniStreams !== undefined ||
    row.className === "MiniPagedProjection" || row.className === "MiniPagedVector";
  if (!native) return;
  if (generation === undefined || row.kind !== "owner" || row.evidence !== "actual-registered-object" ||
      row.sourceKind !== "mini-unified-mss" || row.sourceGeneration !== generation)
    throw new Error("Mini factor requires its own selected native MSS catalog.");
  exactKeys(row, ["kind", "id", "canonicalAlias", "className", "packedFields", "evidence", "sourceKind",
    "sourceGeneration", "nativeOwnerId", "miniStreams"], "Mini catalog factor owner");
  text(row.nativeOwnerId, "Mini catalog owner name");
  const alias = text(row.canonicalAlias, "Mini catalog registered module alias");
  const fields = row.className === "MiniPagedProjection" ? ["_mini_packed_weights", "_mini_fp32_masters"]
    : row.className === "MiniPagedVector" ? ["_mini_fp16_values", "_mini_fp32_masters"] : [];
  if (!fields.length || !/^[\w-]+(?:\.[\w-]+)+$/.test(alias) || !Array.isArray(row.miniStreams) ||
      !Array.isArray(row.packedFields) || row.packedFields.length)
    throw new Error("Mini catalog factor cannot impersonate a legacy packed tensor owner.");
  if (row.className === "MiniPagedProjection" && row.miniStreams.length === 3) fields.push("_mini_packed_bias");
  if (row.miniStreams.length !== fields.length) throw new Error("Mini catalog native stream census differs.");
  const base = alias.startsWith("memory.") ? alias : `forest.${alias}`;
  for (const [i, value] of row.miniStreams.entries()) {
    const stream = object(value, "Mini catalog factor stream"), field = fields[i];
    exactKeys(stream, ["field", "tensorKey", "byteLength", "sha256", "encoding"], "Mini catalog factor stream");
    const encoding = field === "_mini_packed_weights" ? "littlebit-binary-f16" :
      field === "_mini_fp32_masters" ? "f32le-training-master" : "f16le";
    const align = encoding === "littlebit-binary-f16" ? 1 : encoding === "f16le" ? 2 : 4;
    if (stream.field !== field || stream.tensorKey !== `${base}.${field}` || stream.encoding !== encoding ||
        !count(stream.byteLength) || !stream.byteLength || stream.byteLength % align !== 0 ||
        typeof stream.sha256 !== "string" || !SHA.test(stream.sha256))
      throw new Error("Mini catalog native stream escaped its exact checkpoint namespace or geometry.");
  }
}

function checkedBasicGrowthData(value: unknown, constructor: Row, head: Row): void {
  const born = object(constructor.shape, "Basic original constructor shape").layers;
  if (!Number.isSafeInteger(born) || Number(born) < 1) throw new Error("Basic catalog lost its immutable born layer count.");
  if (value === undefined) {
    const owners = new Set((constructor.owners as Row[]).map(row => row.qualifiedName));
    if ((head.owners as Row[]).some(row => typeof row.name === "string" && row.name.startsWith("decoder.") && !owners.has(row.name)))
      throw new Error("Missing Basic growth DATA cannot hide appended decoder owners.");
    return;
  }
  const row = object(value, "Basic decoder append DATA");
  exactKeys(row, ["format", "version", "bornLayers", "experts", "layers", "entries", "owners"], "Basic decoder growth DATA");
  if (row.version === 2) {
    const expected = basicSavedGrowthOwners(validateBasicBrainShape(constructor.shape), row);
    const bornOwners = new Set((constructor.owners as Row[]).map(owner => owner.qualifiedName));
    const current = (head.owners as Row[]).filter(owner => typeof owner.name === "string" &&
      owner.name.startsWith("decoder.") && !bornOwners.has(owner.name));
    const names = new Set(current.map(owner => owner.name));
    if (current.length !== expected.length || names.size !== current.length || expected.some(owner => !names.has(owner.qualifiedName)))
      throw new Error("Basic catalog Nap growth does not cover its actual appended decoder owners.");
    return;
  }
  if (row.format !== "omni-basic-decoder-growth" || row.version !== 1 || row.bornLayers !== born ||
      !count(row.experts) || !count(row.layers) || Number(row.layers) < Number(born) || !Array.isArray(row.entries) || !Array.isArray(row.owners) ||
      row.owners.length !== 4 * Number(row.experts) + 6 * (Number(row.layers) - Number(born)) ||
      row.owners.some(name => typeof name !== "string" || !name || name.includes("\0")) || new Set(row.owners).size !== row.owners.length)
    throw new Error("Basic catalog growth has another closed original append DATA closure.");
  let experts = 0, layers = Number(born);
  for (const value of row.entries) {
    const entry = object(value, "Basic original append DATA");
    exactKeys(entry, ["kind", "first", "count", "contextTokens"], "Basic append entry");
    if ((entry.kind !== "expert" && entry.kind !== "depth") || !count(entry.first) || !count(entry.count) || Number(entry.count) < 1 ||
        !count(entry.contextTokens) || Number(entry.contextTokens) < 8 || entry.first !== (entry.kind === "expert" ? experts : layers) ||
        entry.kind === "expert" && entry.count !== 1) throw new Error("Basic growth skipped/replaced an original current frontier.");
    if (entry.kind === "expert") experts += Number(entry.count); else layers += Number(entry.count);
  }
  if (experts !== row.experts || layers !== row.layers) throw new Error("Basic growth does not close its exact declared append frontiers.");
}

function basicCatalogSourceFromMetadata(metadata: Row, mutable: Row): Row | undefined {
  if (metadata.basicNativeDomain === undefined) return undefined;
  const record = object(metadata.basicNativeDomain, "Basic saved full-domain DATA");
  if (record.format === "omni-basic-native-connected-domain-state") {
    const inventory = basicConnectedSavedInventory(object(metadata.config, "Basic7 saved config").native_architecture, record, metadata.connected_layout);
    validateNapState(metadata.nap_state, inventory.owners.map(owner => owner.qualifiedName));
    if (record.sourceId !== metadata.brain_id || basicCatalogDataDigest(metadata.substrate) !== basicCatalogDataDigest(inventory.domain.memory))
      throw new Error("Basic7 catalog lost its actual root identity/plain-memory DATA.");
    return checkedBasicCatalogSourceBinding({ format: "omni-basic-native-mss-catalog-binding", version: 1,
      sourceId: record.sourceId, stateGeneration: mutable.activeGeneration, domainSha256: basicCatalogDataDigest(record) });
  }
  exactKeys(record, ["format", "version", "sourceId", "constructor", "learningHead", "memory", "routerViews", "activity", "controls",
    ...(record.growth !== undefined ? ["growth"] : [])], "Basic saved domain DATA");
  if (record.format !== "omni-basic-native-domain-state" || record.version !== 1 ||
      !Array.isArray(record.routerViews) || !Array.isArray(record.activity) || !Array.isArray(record.controls)) throw new Error("Basic catalog has another closed full-domain DATA shape.");
  const constructor = object(record.constructor, "Basic actual constructor DATA"), head = object(record.learningHead, "Basic actual learning-head DATA");
  if (!Array.isArray(constructor.owners) || !Array.isArray(head.owners)) throw new Error("Basic catalog lost its original/canonical owner DATA.");
  if (record.growth !== undefined) object(record.growth, "Basic actual decoder-growth DATA");
  const memory = object(record.memory, "Basic plain-memory DATA");
  if (memory.format !== "omni-basic-substrate" || memory.version !== 1 || memory.encoding !== "omni-basic-radix3-g128-f16" ||
      memory.groupTrits !== 128 || memory.scaleType !== "F16" ||
      basicCatalogDataDigest(metadata.substrate) !== basicCatalogDataDigest(record.memory)) throw new Error("Basic catalog lacks its actual saved plain-memory DATA.");
  checkedBasicGrowthData(record.growth, constructor, head);
  validateNapState(metadata.nap_state, (head.owners as Row[]).map(owner => String(owner.name)));
  return checkedBasicCatalogSourceBinding({ format: "omni-basic-native-mss-catalog-binding", version: 1,
    sourceId: record.sourceId, stateGeneration: mutable.activeGeneration, domainSha256: basicCatalogDataDigest(record) });
}

function bindingFromMetadata(metadata: Row): Row {
  const brainId = text(metadata.brain_id, "whole-brain brain identity");
  const mutable = object(metadata.mutable_state ?? {}, "mutable-state pointer"), substrate = object(metadata.substrate ?? {}, "substrate pointer");
  const persistence = object(substrate.persistence ?? {}, "substrate persistence pointer");
  const raw = (metadata.config as Row | undefined)?.native_architecture;
  const version = (raw as Row | undefined)?.formatVersion;
  let mini: MiniCatalogSourceBinding | undefined;
  if (Object.hasOwn(metadata, "mini_application_checkpoint") || version === 8 || version === 9) {
    if (metadata.format !== "omni-cortex-engine" || metadata.release_format !== "stable-1.0" || metadata.schema_version !== 1 ||
        ["connected_regions", "connected_layout", "connected_graph_states", "basicNativeDomain", "ultra_state", "nap_memory",
          "packed_ternary_manifest"].some(key => metadata[key] != null) || substrate.persistence != null)
      throw new Error("Mini catalog requires its original solo native checkpoint.");
    const descriptor = validateMiniNativeArchitectureDescriptor(raw), files = object(metadata.files, "Mini catalog file selector");
    mini = checkedMiniCatalogSourceBinding(metadata.mini_application_checkpoint);
    exactKeys(mutable, ["format", "formatVersion", "activeGeneration", "contentSha256", "generationManifest",
      "generationManifestSha256", "replayCount"], "Mini catalog MSS selector");
    const core = `state/blobs/${mini.coreSha256}.safetensors`, generation = mini.generationSha256;
    if (mutable.format !== "omni-mutable-state" || mutable.formatVersion !== 1 || mutable.activeGeneration !== generation ||
        mutable.contentSha256 !== generation || mutable.generationManifest !== `generations/${generation}/manifest.json` ||
        typeof mutable.generationManifestSha256 !== "string" || !SHA.test(mutable.generationManifestSha256) || !count(mutable.replayCount) ||
        descriptor.sha256 !== mini.nativeArchitectureSha256 || files.core !== core || files.substrate !== core)
      throw new Error("Mini catalog does not select its original unified MSS roles.");
  }
  const basic = basicCatalogSourceFromMetadata(metadata, mutable);
  let native = mutable.format === "omni-ultra-native-neural-component"
    ? checkedUltraCatalogSourceBinding({ format: "omni-ultra-store2-catalog-binding", version: 1, neural: mutable.pointer, memory: persistence.pointer }) : undefined;
  if (native && (mutable.version !== 1 || persistence.format !== "omni-ultra-native-memory-component" || persistence.version !== 1)) throw new Error("Whole-brain native component format differs.");
  if (native && metadata.ultra_connected !== undefined) {
    const header = validateConnectedCompleteHeader(metadata.ultra_connected, metadata);
    const catalog = object(metadata.whole_brain_catalog, "connected native catalog"), binding = object(catalog.binding, "connected native catalog binding");
    const selected = checkedUltraCatalogSourceBinding(binding.nativeSource);
    if (selected.version !== 2 || wholeBrainCatalogCanonical(selected.neural) !== wholeBrainCatalogCanonical(native.neural) || wholeBrainCatalogCanonical(selected.memory) !== wholeBrainCatalogCanonical(native.memory) ||
        selected.rootMemoryRegionId !== header.ownership.bridgeRegionId || selected.connectedStateSha256 !== wholeBrainCatalogDigest(header)) throw new Error("Native catalog lacks its exact recursive CURRENT memory source binding.");
    native = selected;
  }
  if (mini && (basic || native)) throw new Error("Mini catalog cannot mix its native MSS with another source.");
  if (basic && native) throw new Error("Catalog cannot mix Basic MSS and Ultra Store2 sources.");
  if (!native && !basic && !mini && (typeof mutable.activeGeneration !== "string" || !SHA.test(mutable.activeGeneration) ||
      typeof persistence.activeGeneration !== "string" || !SHA.test(persistence.activeGeneration))
    ) throw new Error("Whole-brain catalog needs committed core and substrate generations.");
  const descriptor = (value: unknown): string | null => {
    if (value === undefined || value === null) return null;
    const row = object(value, "connected descriptor"), checksum = row.sha256;
    if (typeof checksum !== "string" || !SHA.test(checksum)) throw new Error("Invalid connected descriptor checksum.");
    // Connected descriptors are sealed by the native source reader before a
    // catalog is published.  Do not re-encode the parsed value here: Python's
    // canonical JSON deliberately preserves numeric lexemes such as `1.0`,
    // while JavaScript would serialize the same parsed number as `1` and
    // falsely reject an authentic descriptor.  The catalog binding must still
    // name the exact authenticated descriptor checksum.
    return checksum;
  };
  return { brainId, coreGeneration: native ? object(native.neural).manifestSha256 : mutable.activeGeneration,
    substrateGeneration: mini ? mini.generationSha256 : basic ? basic.stateGeneration : native ? object(native.memory).manifestSha256 : persistence.activeGeneration,
    attentionOverlaySha256: basic ? basicCatalogDataDigest(metadata.attention_overlay ?? {}) : wholeBrainCatalogDigest(metadata.attention_overlay ?? {}),
    connectedDescriptorSha256: descriptor(metadata.connected_regions),
    connectedGraphStatesSha256: descriptor(metadata.connected_graph_states), ...(native ? { nativeSource: native } : {}),
    ...(basic ? { basicSource: basic } : {}), ...(mini ? { miniSource: mini } : {}) };
}
/** Child Store2 pointers, not legacy activeGeneration or runtime authority. */
export function checkedUltraCatalogSourceBinding(value: unknown): Row {
  const row = object(value, "Ultra catalog source binding");
  exactKeys(row, ["format", "version", "neural", "memory", ...(row.version === 2 ? ["rootMemoryRegionId", "connectedStateSha256", "currentMemories"] : [])], "Ultra catalog source binding");
  if (row.format !== "omni-ultra-store2-catalog-binding" || row.version !== 1 && row.version !== 2) throw new Error("Invalid Ultra catalog source format.");
  for (const name of ["neural", "memory"]) {
    const pointer = object(row[name], "Ultra child pointer"); exactKeys(pointer, ["format", "version", "owner", "generation", "revision", "manifestSha256"], "Ultra child pointer");
    text(pointer.owner, "Ultra child owner");
    if (pointer.format !== "omni-ultra-state-pointer" || pointer.version !== 1 || typeof pointer.generation !== "string" || !/^gen-[a-f0-9]{32}$/.test(pointer.generation) ||
        !count(pointer.revision) || typeof pointer.manifestSha256 !== "string" || !SHA.test(pointer.manifestSha256)) throw new Error("Invalid Ultra catalog child manifest pointer.");
  }
  if (row.version === 2) {
    text(row.rootMemoryRegionId, "native bridge memory region");
    if (typeof row.connectedStateSha256 !== "string" || !SHA.test(row.connectedStateSha256) || !Array.isArray(row.currentMemories)) throw new Error("Invalid connected native CURRENT memory inventory.");
    const scopes = new Set([row.rootMemoryRegionId]), paths = new Set<string>();
    for (const value of row.currentMemories) {
      const source = object(value, "CURRENT memory source"); exactKeys(source, ["regionId", "enginePath", "brainId", "metadataSha256", "parent", "memory"], "CURRENT memory source");
      text(source.regionId, "CURRENT memory region"); text(source.brainId, "CURRENT memory brain");
      if (typeof source.enginePath !== "string" || !/^(?:ultra-connected\/[a-f0-9]{64}\/current\/gen-[a-f0-9]{32}\/engine)(?:\/ultra-connected\/[a-f0-9]{64}\/current\/gen-[a-f0-9]{32}\/engine)*$/.test(source.enginePath) || paths.has(source.enginePath) || scopes.has(source.regionId) || typeof source.metadataSha256 !== "string" || !SHA.test(source.metadataSha256)) throw new Error("Invalid or duplicate immutable CURRENT memory source.");
      const parent = object(source.parent, "CURRENT memory complete parent"); exactKeys(parent, ["format", "version", "pointer", "metadataSha256"], "CURRENT memory complete parent");
      if (parent.format !== "omni-ultra-complete-brain-state" || parent.version !== 1 || typeof parent.metadataSha256 !== "string" || !SHA.test(parent.metadataSha256) || object(parent.pointer).owner !== "brain-ultra-complete:" + createHash("sha256").update(String(source.brainId)).digest("hex")) throw new Error("CURRENT memory complete parent differs.");
      checkedUltraCatalogSourceBinding({ format: row.format, version: 1, neural: parent.pointer, memory: source.memory });
      scopes.add(source.regionId); paths.add(source.enginePath);
    }
  }
  return structuredClone(row);
}
export function wholeBrainCatalogBinding(metadata: unknown): Record<string, unknown> { return bindingFromMetadata(object(metadata, "whole-brain binding metadata")); }
function checkedIndex(value: unknown): { path: string; sha256: string; bytes: number } {
  const row = object(value, "whole-brain index descriptor"), sha256 = row.sha256;
  exactKeys(row, ["path", "sha256", "bytes"], "Whole-brain catalog index descriptor");
  if (typeof sha256 !== "string" || !SHA.test(sha256) || row.path !== `whole-brain-catalog/index/${sha256}.sqlite3` ||
      !count(row.bytes) || row.bytes < 1) throw new Error("Whole-brain catalog index descriptor differs.");
  return { path: row.path as string, sha256, bytes: row.bytes };
}
function checkedPointer(value: unknown, binding?: Row): Row {
  const row = object(value, "whole-brain catalog pointer"), actualBinding = object(row.binding, "whole-brain binding");
  exactKeys(row, ["format", "version", "brainId", "binding", "bindingSha256", "tailSha256", "shards", "records",
    "counts", "index", "semanticAxisMapping", "activityObserved"], "Whole-brain catalog pointer");
  exactKeys(actualBinding, ["brainId", "coreGeneration", "substrateGeneration", "attentionOverlaySha256",
    "connectedDescriptorSha256", "connectedGraphStatesSha256", ...(actualBinding.nativeSource !== undefined ? ["nativeSource"] : []),
    ...(actualBinding.basicSource !== undefined ? ["basicSource"] : []),
    ...(actualBinding.miniSource !== undefined ? ["miniSource"] : [])], "Whole-brain catalog binding");
  if (actualBinding.miniSource !== undefined) {
    const mini = checkedMiniCatalogSourceBinding(actualBinding.miniSource);
    if (actualBinding.basicSource !== undefined || actualBinding.nativeSource !== undefined ||
        actualBinding.coreGeneration !== mini.generationSha256 || actualBinding.substrateGeneration !== mini.generationSha256 ||
        actualBinding.connectedDescriptorSha256 !== null || actualBinding.connectedGraphStatesSha256 !== null)
      throw new Error("Mini catalog needs the same native MSS generation for both roles.");
  }
  if (actualBinding.basicSource !== undefined) {
    const basic = checkedBasicCatalogSourceBinding(actualBinding.basicSource);
    if (actualBinding.nativeSource !== undefined || basic.stateGeneration !== actualBinding.coreGeneration ||
        basic.stateGeneration !== actualBinding.substrateGeneration) throw new Error("Basic core/plain-memory catalog roles must share their actual MSS generation.");
  }
  if (actualBinding.nativeSource !== undefined) {
    const native = checkedUltraCatalogSourceBinding(actualBinding.nativeSource);
    if (object(native.neural).manifestSha256 !== actualBinding.coreGeneration || object(native.memory).manifestSha256 !== actualBinding.substrateGeneration) throw new Error("Ultra catalog generation fields differ from their exact child manifests.");
  }
  if (row.format !== CATALOG_FORMAT || row.version !== 1 || typeof row.brainId !== "string" ||
      binding && wholeBrainCatalogCanonical(actualBinding) !== wholeBrainCatalogCanonical(binding) ||
      actualBinding.brainId !== row.brainId || row.bindingSha256 !== wholeBrainCatalogDigest(actualBinding) ||
      typeof row.tailSha256 !== "string" || !SHA.test(row.tailSha256) || !count(row.shards) || row.shards < 1 ||
      !count(row.records) || row.semanticAxisMapping !== false || row.activityObserved !== false)
    throw new Error("Whole-brain catalog pointer identity differs.");
  const counts = object(row.counts, "whole-brain catalog counts"), names = ["regions", "owners", "aliases", "memberships", "bridges", "inspections"];
  if (Object.keys(counts).sort(codepoint).join("\0") !== [...names].sort(codepoint).join("\0") ||
      names.some(name => !count(counts[name])) || names.reduce((sum, name) => sum + Number(counts[name]), 0) !== row.records ||
      actualBinding.miniSource !== undefined && (counts.inspections !== 0 || counts.bridges !== 0))
    throw new Error("Whole-brain catalog declared counts differ.");
  checkedIndex(row.index);
  return structuredClone(row);
}
export function wholeBrainCatalogSqlitePath(path: string, platform: NodeJS.Platform = process.platform): string {
  return sqliteFilename(path, platform);
}
async function validateIndex(file: WholeBrainCatalogFile, root: string, records: number, shards: Set<string>, options: WholeBrainCatalogReadOptions): Promise<void> {
  await admitWholeBrainCatalogMemory(options, 1024 * 1024, "SQLite/page scratch");
  const database = new DatabaseSync(sqliteFilename(file.sourcePath!), { readOnly: true, allowExtension: false });
  try {
    database.exec("PRAGMA trusted_schema=OFF; PRAGMA query_only=ON; PRAGMA cache_size=-512; PRAGMA mmap_size=0; PRAGMA temp_store=FILE; PRAGMA threads=1");
    if (database.prepare("PRAGMA quick_check").get()?.quick_check !== "ok") throw new Error("Whole-brain catalog index integrity failed.");
    const columns = [...database.prepare("PRAGMA table_info(records)").iterate()].map(row => String(row.name));
    const expected = ["id", "kind", "shard", "ordinal", "owner_id", "region_id", "parent_id", "source_id", "target_id", "rank"];
    if (columns.join("\0") !== expected.join("\0") || Number(database.prepare("SELECT COUNT(*) AS value FROM records").get()?.value) !== records)
      throw new Error("Whole-brain catalog index schema/count differs.");
    let indexedShards = 0;
    for (const row of database.prepare("SELECT DISTINCT shard FROM records").iterate()) { options.signal?.throwIfAborted(); if (!shards.has(String(row.shard))) throw new Error("Whole-brain index references an incomplete shard set."); indexedShards++; }
    if (indexedShards !== shards.size) throw new Error("Whole-brain index references an incomplete shard set.");
    let active = "", actualRecords: unknown[] = [];
    for (const row of database.prepare("SELECT shard,ordinal,id FROM records ORDER BY shard,ordinal").iterate()) {
      options.signal?.throwIfAborted(); const shard = String(row.shard), ordinal = Number(row.ordinal), id = String(row.id);
      if (shard !== active) {
        active = shard;
        const relative = `whole-brain-catalog/blobs/${shard}.json`;
        const authenticated = await safeFile(root, relative, undefined, shard, options.signal);
        const body = object((await readWholeBrainCatalogMetadata(authenticated.sourcePath!, options, authenticated)).value);
        if (!Array.isArray(body.records)) throw new Error("Whole-brain indexed shard records are invalid.");
        actualRecords = body.records;
      }
      const value = actualRecords[ordinal];
      if (!recordId(value, id)) throw new Error("Whole-brain index location differs from its immutable record.");
    }
  } finally { database.close(); }
  await safeFile(root, file.relativePath, file.bytes, file.sha256, options.signal);
}
function recordId(value: unknown, id: string): boolean { return Boolean(value) && typeof value === "object" && !Array.isArray(value) && (value as Row).id === id; }
async function collectPointerFiles(root: string, pointerValue: unknown, options: WholeBrainCatalogReadOptions = {}): Promise<Map<string, WholeBrainCatalogFile>> {
  await admitWholeBrainCatalogMemory(options, 1024 * 1024, "pointer/index scratch");
  const pointer = checkedPointer(pointerValue), files = new Map<string, WholeBrainCatalogFile>();
  const index = checkedIndex(pointer.index);
  const binding = object(pointer.binding), miniGeneration = binding.miniSource === undefined ? undefined : binding.coreGeneration;
  const indexFile = await safeFile(root, index.path, index.bytes, index.sha256, options.signal); files.set(index.path, indexFile);
  let cursor = pointer.tailSha256 as string | null, remaining = pointer.shards as number, rows = 0;
  const kinds: Readonly<Record<string, string>> = { region: "regions", owner: "owners", alias: "aliases",
    membership: "memberships", bridge: "bridges", inspection: "inspections" };
  const observedCounts: Record<string, number> = { regions: 0, owners: 0, aliases: 0, memberships: 0, bridges: 0, inspections: 0 };
  const shards = new Set<string>();
  while (cursor !== null) {
    options.signal?.throwIfAborted(); await admitWholeBrainCatalogMemory(options, 1024 * 1024 + (files.size + shards.size + 1) * 1024, "retained closure descriptors");
    if (!remaining || !SHA.test(cursor) || shards.has(cursor)) throw new Error("Whole-brain catalog chain is cyclic or exceeds its declaration.");
    shards.add(cursor);
    const relative = `whole-brain-catalog/blobs/${cursor}.json`, file = await safeFile(root, relative, undefined, cursor, options.signal);
    const body = object((await readWholeBrainCatalogMetadata(file.sourcePath!, options, file)).value, "whole-brain catalog shard");
    exactKeys(body, ["format", "version", "previousSha256", "records"], "Whole-brain catalog shard");
    if (body.format !== CATALOG_FORMAT || body.version !== 1 || !Array.isArray(body.records)) throw new Error("Whole-brain catalog shard format differs.");
    for (const record of body.records) {
      const row = object(record, "whole-brain catalog record"), name = typeof row.kind === "string" && Object.hasOwn(kinds, row.kind) ? kinds[row.kind] : undefined;
      if (!name || typeof row.id !== "string" || !row.id || row.id.includes("\0")) throw new Error("Whole-brain catalog record identity/kind differs.");
      checkMiniCatalogOwnerRecord(row, miniGeneration);
      observedCounts[name] = observedCounts[name]! + 1;
    }
    rows += body.records.length; files.set(relative, file);
    cursor = body.previousSha256 === null ? null : text(body.previousSha256, "whole-brain previous shard");
    remaining -= 1;
  }
  if (remaining || rows !== pointer.records) throw new Error("Whole-brain catalog closure lost records.");
  if (wholeBrainCatalogCanonical(observedCounts) !== wholeBrainCatalogCanonical(pointer.counts)) throw new Error("Whole-brain catalog record-kind counts differ from their declaration.");
  await validateIndex(indexFile, root, pointer.records as number, shards, options);
  return files;
}

export async function collectWholeBrainCatalog(engineRoot: string, metadataValue: unknown,
  options: WholeBrainCatalogReadOptions = {}): Promise<WholeBrainCatalogClosure | undefined> {
  const metadata = object(metadataValue, "whole-brain source metadata"), pointerValue = metadata.whole_brain_catalog;
  if (pointerValue === undefined) return undefined;
  const binding = bindingFromMetadata(metadata);
  if (pointerValue === null && binding.miniSource !== undefined) return undefined;
  const pointer = checkedPointer(pointerValue, binding);
  const root = options.prefix ? join(engineRoot, ...options.prefix.split("/")) : engineRoot;
  const brainId = binding.brainId as string;
  let selectedMetadata = metadata;
  let requireCurrent: (() => Promise<void>) | undefined;
  if (binding.miniSource !== undefined) {
    const { readSavedMiniRuntimeShapeFromPaths } = await import("./savedRuntimeShape");
    const metadataPath = options.miniMetadataPath ?? join(root, "brain.json");
    const paths = { boundaryDirectory: options.miniBoundaryDirectory ?? root, metadataPath,
      stateDirectory: options.miniStateDirectory ?? join(root, "state") };
    const proof = await readSavedMiniRuntimeShapeFromPaths(paths, brainId, options);
    if (wholeBrainCatalogCanonical(proof.miniState) !== wholeBrainCatalogCanonical(binding.miniSource))
      throw new Error("Mini catalog is not bound to the physically selected native checkpoint.");
    requireCurrent = async () => {
      const bytes = (await lstat(metadataPath)).size;
      selectedMetadata = object((await readWholeBrainCatalogMetadata(metadataPath, options, { bytes, sha256: proof.metadataSha256 })).value);
      if (wholeBrainCatalogCanonical(bindingFromMetadata(selectedMetadata)) !== wholeBrainCatalogCanonical(binding) ||
          wholeBrainCatalogCanonical(selectedMetadata.whole_brain_catalog) !== wholeBrainCatalogCanonical(pointer))
        throw new Error("Mini catalog differs from its physically selected native Root.");
    };
  }
  const files = await collectPointerFiles(root, pointer, options);
  await requireCurrent?.();
  return { sourceBrainId: brainId, sourceMetadataSha256: wholeBrainCatalogDigest(selectedMetadata), pointer, files };
}

function checkedLineagePointer(value: unknown): Row {
  const row = object(value, "whole-brain lineage pointer"), body = { format: LINEAGE_FORMAT, version: 1,
    tailSha256: row.tailSha256, shards: row.shards, entries: row.entries };
  exactKeys(row, ["format", "version", "tailSha256", "shards", "entries", "manifestSha256"], "Whole-brain lineage pointer");
  if (row.format !== LINEAGE_FORMAT || row.version !== 1 || typeof row.tailSha256 !== "string" || !SHA.test(row.tailSha256) ||
      !count(row.shards) || row.shards < 1 || !count(row.entries) || row.entries < 1 || row.manifestSha256 !== wholeBrainCatalogDigest(body))
    throw new Error("Whole-brain catalog lineage pointer differs.");
  return structuredClone(row);
}
function entryKey(value: Omit<WholeBrainCatalogLineageEntry, "entryKeySha256" | "entrySha256" | "closureRoot">): string {
  const index = checkedIndex(value.catalogPointer.index);
  return wholeBrainCatalogDigest({ sourceBrainId: value.sourceBrainId, sourceMetadataSha256: value.sourceMetadataSha256,
    catalogBindingSha256: value.catalogBindingSha256, tailSha256: value.catalogPointer.tailSha256, indexSha256: index.sha256 });
}
function checkedLineageEntry(value: unknown): WholeBrainCatalogLineageEntry {
  const row = object(value, "whole-brain lineage entry"), pointer = checkedPointer(row.catalogPointer);
  exactKeys(row, ["entryKeySha256", "entrySha256", "sourceBrainId", "sourceMetadataSha256", "catalogBindingSha256",
    "coreGeneration", "substrateGeneration", "closureRoot", "catalogPointer"], "Whole-brain lineage entry");
  for (const name of ["entryKeySha256", "entrySha256", "sourceMetadataSha256", "catalogBindingSha256", "coreGeneration", "substrateGeneration"])
    if (typeof row[name] !== "string" || !SHA.test(row[name] as string)) throw new Error("Whole-brain lineage digest is invalid.");
  const sourceBrainId = text(row.sourceBrainId, "whole-brain lineage source identity");
  if (pointer.brainId !== sourceBrainId || pointer.bindingSha256 !== row.catalogBindingSha256 ||
      (pointer.binding as Row).coreGeneration !== row.coreGeneration || (pointer.binding as Row).substrateGeneration !== row.substrateGeneration)
    throw new Error("Whole-brain lineage source binding differs.");
  const basis = { sourceBrainId, sourceMetadataSha256: row.sourceMetadataSha256 as string,
    catalogBindingSha256: row.catalogBindingSha256 as string, coreGeneration: row.coreGeneration as string,
    substrateGeneration: row.substrateGeneration as string, catalogPointer: pointer };
  const key = entryKey(basis), closureRoot = `whole-brain-catalog/lineage/sources/${key}`;
  const body = { entryKeySha256: key, sourceBrainId, sourceMetadataSha256: basis.sourceMetadataSha256,
    catalogBindingSha256: basis.catalogBindingSha256, coreGeneration: basis.coreGeneration,
    substrateGeneration: basis.substrateGeneration, closureRoot, catalogPointer: pointer };
  if (row.entryKeySha256 !== key || row.closureRoot !== closureRoot || row.entrySha256 !== wholeBrainCatalogDigest(body))
    throw new Error("Whole-brain lineage entry checksum differs.");
  return { ...body, entrySha256: row.entrySha256 as string };
}
function lineageEntry(current: WholeBrainCatalogClosure): WholeBrainCatalogLineageEntry {
  const binding = object(current.pointer.binding), basis = { sourceBrainId: current.sourceBrainId,
    sourceMetadataSha256: current.sourceMetadataSha256, catalogBindingSha256: current.pointer.bindingSha256 as string,
    coreGeneration: binding.coreGeneration as string, substrateGeneration: binding.substrateGeneration as string,
    catalogPointer: current.pointer };
  const key = entryKey(basis), closureRoot = `whole-brain-catalog/lineage/sources/${key}`;
  const body = { entryKeySha256: key, ...basis, closureRoot };
  return { ...body, entrySha256: wholeBrainCatalogDigest(body) };
}

export async function collectWholeBrainCatalogLineage(engineRoot: string, metadataValue: unknown,
  options: WholeBrainCatalogReadOptions = {}): Promise<WholeBrainCatalogLineageClosure> {
  const metadata = object(metadataValue), raw = metadata.whole_brain_catalog_lineage;
  // Native saves represent no inherited catalog as an explicit null.
  if (raw === undefined || raw === null) return { entries: new Map(), files: new Map() };
  const pointer = checkedLineagePointer(raw), root = options.prefix ? join(engineRoot, ...options.prefix.split("/")) : engineRoot;
  const files = new Map<string, WholeBrainCatalogFile>(), entries = new Map<string, WholeBrainCatalogLineageEntry>();
  let cursor = pointer.tailSha256 as string | null, remaining = pointer.shards as number, observed = 0;
  const seen = new Set<string>();
  while (cursor !== null) {
    if (!remaining || seen.has(cursor)) throw new Error("Whole-brain lineage chain is cyclic or exceeds its declaration.");
    seen.add(cursor); await admitWholeBrainCatalogMemory(options, 1024 * 1024 + (files.size + entries.size + seen.size) * 4096, "retained lineage descriptors"); const relative = `whole-brain-catalog/lineage/blobs/${cursor}.json`;
    const file = await safeFile(root, relative, undefined, cursor, options.signal);
    const body = object((await readWholeBrainCatalogMetadata(file.sourcePath!, options, file)).value);
    exactKeys(body, ["format", "version", "previousSha256", "entries"], "Whole-brain lineage shard");
    if (body.format !== LINEAGE_SHARD_FORMAT || body.version !== 1 || !Array.isArray(body.entries)) throw new Error("Whole-brain lineage shard format differs.");
    files.set(relative, file);
    for (const value of body.entries) {
      const entry = checkedLineageEntry(value), prior = entries.get(entry.entryKeySha256);
      if (prior && wholeBrainCatalogCanonical(prior) !== wholeBrainCatalogCanonical(entry)) throw new Error("Conflicting whole-brain lineage entry bytes.");
      entries.set(entry.entryKeySha256, entry); observed += prior ? 0 : 1;
    }
    cursor = body.previousSha256 === null ? null : text(body.previousSha256, "whole-brain lineage previous shard"); remaining -= 1;
  }
  if (remaining || observed !== pointer.entries) throw new Error("Whole-brain lineage closure count differs.");
  for (const entry of entries.values()) {
    const closure = await collectPointerFiles(join(root, ...entry.closureRoot.split("/")), entry.catalogPointer, options);
    for (const file of closure.values()) files.set(`${entry.closureRoot}/${file.relativePath}`, { ...file,
      relativePath: `${entry.closureRoot}/${file.relativePath}` });
  }
  return { pointer, entries, files };
}

async function buildLineage(entries: ReadonlyMap<string, WholeBrainCatalogLineageEntry>, options: WholeBrainCatalogReadOptions): Promise<{ pointer?: Row; files: Map<string, WholeBrainCatalogFile> }> {
  await admitWholeBrainCatalogMemory(options, 65536 + entries.size * 4096, "lineage publication descriptors");
  const ordered = [...entries.values()].sort((a, b) => codepoint(a.entryKeySha256, b.entryKeySha256));
  if (!ordered.length) return { files: new Map() };
  const files = new Map<string, WholeBrainCatalogFile>(); let previous: string | null = null, shards = 0, page: WholeBrainCatalogLineageEntry[] = [];
  const flush = (): void => {
    if (!page.length) return;
    const body = { format: LINEAGE_SHARD_FORMAT, version: 1, previousSha256: previous, entries: page }, encoded = Buffer.from(wholeBrainCatalogCanonical(body));
    const sha256 = createHash("sha256").update(encoded).digest("hex"), relativePath = `whole-brain-catalog/lineage/blobs/${sha256}.json`;
    files.set(relativePath, { relativePath, contents: encoded, bytes: encoded.byteLength, sha256 }); previous = sha256; shards += 1; page = [];
  };
  for (const entry of ordered) {
    const candidate = [...page, entry], size = Buffer.byteLength(wholeBrainCatalogCanonical({ format: LINEAGE_SHARD_FORMAT, version: 1, previousSha256: previous, entries: candidate }));
    if (page.length && size > LINEAGE_SHARD_BYTES) flush();
    page.push(entry);
  }
  flush();
  const body = { format: LINEAGE_FORMAT, version: 1, tailSha256: previous, shards, entries: ordered.length };
  return { pointer: { ...body, manifestSha256: wholeBrainCatalogDigest(body) }, files };
}

export async function adoptWholeBrainCatalog(sourceEngine: string, sourceMetadataValue: unknown,
  targetMetadataValue: unknown, targetBrainId: string,
  options: WholeBrainCatalogReadOptions & { sameIdentity: boolean; sourcePrefix?: string } = { sameIdentity: false }): Promise<WholeBrainCatalogAdoption> {
  const sourceMetadata = object(sourceMetadataValue), targetMetadata = structuredClone(object(targetMetadataValue));
  text(targetBrainId, "whole-brain target identity");
  const current = await collectWholeBrainCatalog(sourceEngine, sourceMetadata, { ...options, prefix: options.sourcePrefix });
  const inherited = await collectWholeBrainCatalogLineage(sourceEngine, sourceMetadata, { signal: options.signal, prefix: options.sourcePrefix, admit: options.admit });
  if (options.sameIdentity) {
    if (current && current.sourceBrainId !== targetBrainId) throw new Error("Same-identity catalog copy names another brain.");
    return { metadata: targetMetadata, files: new Map([...(current?.files ?? []), ...inherited.files]), current: Boolean(current) };
  }
  delete targetMetadata.whole_brain_catalog;
  const entries = new Map(inherited.entries);
  const files = new Map<string, WholeBrainCatalogFile>();
  for (const [relative, file] of inherited.files) if (!relative.startsWith("whole-brain-catalog/lineage/blobs/")) files.set(relative, file);
  if (current) {
    const entry = lineageEntry(current), prior = entries.get(entry.entryKeySha256);
    if (prior && wholeBrainCatalogCanonical(prior) !== wholeBrainCatalogCanonical(entry)) throw new Error("Conflicting adopted whole-brain source registry.");
    entries.set(entry.entryKeySha256, entry);
    for (const file of current.files.values()) {
      const relativePath = `${entry.closureRoot}/${file.relativePath}`;
      files.set(relativePath, { ...file, relativePath });
    }
  }
  const built = await buildLineage(entries, options);
  for (const [path, file] of built.files) files.set(path, file);
  if (built.pointer) targetMetadata.whole_brain_catalog_lineage = built.pointer;
  else delete targetMetadata.whole_brain_catalog_lineage;
  return { metadata: targetMetadata, files, current: false };
}

export function wholeBrainCatalogZipSources(closure: WholeBrainCatalogClosure | WholeBrainCatalogLineageClosure,
  prefix: string): StreamingZipSource[] {
  return [...closure.files.values()].sort((a, b) => codepoint(a.relativePath, b.relativePath)).map(file => ({
    name: `${prefix}/${file.relativePath}`, ...(file.sourcePath ? { sourcePath: file.sourcePath } : { contents: file.contents! })
  }));
}
