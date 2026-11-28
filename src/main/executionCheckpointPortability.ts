/** Authenticated immutable native token-frontier portability.
 * This copies supported activity, not a process/permission clone. Only the
 * mutable identity is rekeyed; neural bytes and completed effect identities
 * remain exact. A merged decoder cannot consume a parent cursor unchanged.
 */
import { createHash, randomUUID } from "node:crypto";
import { DatabaseSync } from "node:sqlite";
import { lstat, mkdir, readFile, readdir, rename, rm } from "node:fs/promises";
import { dirname, join } from "node:path";
import { freemem } from "node:os";
import { getHeapStatistics } from "node:v8";
import { copyMutableFileIsolated, writeMutableFileIsolated } from "./mutableFileIsolation";
import { streamFileSha256 } from "./streamingZip";
import { rewriteNativeJsonValues, omitNativeJsonObjectMember, canonicalNativeJsonMember } from "./nativeJsonValues";
import { nativeCheckpointMemory } from "./nativeCheckpointMemory";
import { sqliteFilename } from "./sqliteFilename";
import { observedChatInputHash } from "./nativeAudioIdentity";
import { checkedUltraRefinementRegionAddress, ultraRefinementStoreRoot, type UltraRefinementRegionAddress } from "./ultraRefinementPortability";
import type { WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";
import { basicCatalogDataDigest } from "./wholeBrainCatalogPortability";
import { readBasicIdentityTransport } from "./basicIdentityTransport";
import { readSavedMiniRuntimeShapeFromPaths, type MiniSavedJournalPaths } from "./savedRuntimeShape";

const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const CHECKPOINT = /^[a-f0-9]{32}$/;
const SHA = /^[a-f0-9]{64}$/;
const PASSIVE_FILE = "PASSIVE.json", PASSIVE_FORMAT = "omni-native-passive-execution-history";
const PASSIVE_ROOT = "SOURCE-ROOT.json", PASSIVE_ACTIVE = "SOURCE-ACTIVE.json";
export function hasPassiveNativeExecutionHistory(paths: Iterable<string>): boolean {
  for (const path of paths) if (/(?:^|\/)\.execution\/[a-f0-9]{32}\/PASSIVE\.json$/.test(path)) return true;
  return false;
}
const ultraStoreSourceTexts = new WeakMap<Record<string, any>, string>();
export function checkedUltraStoreSourceText(manifest: Record<string, any>): string {
  const text = ultraStoreSourceTexts.get(manifest);
  if (text === undefined) throw new Error("Native Store tree has no exact hash-checked source text custody.");
  return text;
}
const hash = (text: string | Uint8Array): string => createHash("sha256").update(text).digest("hex");
const canonical = (value: unknown): string => Array.isArray(value) ? `[${value.map(canonical).join(",")}]` :
  value !== null && typeof value === "object" ? `{${Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0)
    .map(([key, item]) => `${JSON.stringify(key)}:${canonical(item)}`).join(",")}}` : JSON.stringify(value);
const record = (value: unknown): Record<string, any> => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Native execution declaration must be an object.");
  return value as Record<string, any>;
};

// Shared immutable activity validation for explicit non-chat continuations.
// These readers check bytes/geometry only; they grant no model execution.
export { checkedPayload as checkedNativeExecutionPayload, validateExecutionTree as validateNativeExecutionTree,
  executionMember as nativeExecutionMember };
async function exists(path: string): Promise<boolean> {
  try { await lstat(path); return true; } catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return false; throw error; }
}
async function plainFile(path: string): Promise<void> {
  const info = await lstat(path);
  if (!info.isFile() || info.isSymbolicLink()) throw new Error("Native execution component is not a regular private file.");
}
async function jsonFile(path: string): Promise<{ text: string; value: Record<string, any> }> {
  await plainFile(path);
  const bytes = (await lstat(path)).size;
  const reserve = Math.min(64 * 1024 * 1024, Math.floor(freemem() / 16));
  if (bytes * 12 + reserve > freemem() || bytes * 12 + reserve > getHeapStatistics().heap_size_limit - process.memoryUsage().heapUsed) {
    throw new Error("Native execution metadata awaits bounded physical transfer RAM.");
  }
  const text = await readFile(path, "utf8");
  return { text, value: record(JSON.parse(text)) };
}
export function safeNativeExecutionPath(relative: string): boolean {
  return /^\.execution\/(?:active|unloaded)\.json$/.test(relative) ||
    /^\.execution\/[a-f0-9]{32}\/(?:UNSELECTED\.json|PASSIVE\.json|SOURCE-(?:ROOT|ACTIVE)\.json|m-[a-f0-9]{64}\.json|t-\d+\.safetensors|recall-\d+\.sqlite3|diagnostic\/(?:manifest\.json|controls\.safetensors|changed\.sqlite|state\/(?:OWNER\.json|CURRENT|LOCK|gen-[a-f0-9]{32}\/(?:generation\.json|manifest\.json|blobs\/[a-f0-9]{64}\.bin))))$/.test(relative);
}
function snapshotFile(relative: string): boolean {
  return /^t-\d+\.safetensors$/.test(relative) || /^recall-\d+\.sqlite3$/.test(relative);
}
async function checkedPayload(path: string, descriptor: unknown, logicalName = path): Promise<void> {
  const value = record(descriptor); await plainFile(path);
  if (!SHA.test(String(value.sha256)) || !Number.isSafeInteger(value.bytes) || value.bytes < 0 ||
      (await lstat(path)).size !== value.bytes || await streamFileSha256(path) !== value.sha256) throw new Error("Native execution payload checksum/size differs.");
  if (logicalName.endsWith(".safetensors")) {
    await nativeCheckpointMemory([path], (tensors) => {
      if (!Object.hasOwn(value, "dtype")) return; // Neural/journal files own several named tensors.
      const activity = tensors.get("activity"), dtype = typeof value.dtype === "string" ? value.dtype.replace(/^torch\./, "") : "";
      const formats: Record<string, readonly [string, number]> = { bool: ["BOOL", 1], uint8: ["U8", 1], int8: ["I8", 1],
        int16: ["I16", 2], int32: ["I32", 4], int64: ["I64", 8], float16: ["F16", 2], bfloat16: ["BF16", 2],
        float32: ["F32", 4], float64: ["F64", 8] };
      const format = formats[dtype];
      if (!activity || tensors.size !== 1 || !format || activity.dtype !== format[0] ||
          canonical(activity.shape) !== canonical(value.shape) ||
          activity.bytes !== activity.shape.reduce((count, axis) => count * axis, 1) * format[1]) {
        throw new Error("Native execution activity safetensor geometry differs from its authenticated descriptor.");
      }
    });
  }
  if (/\.sqlite3?$/.test(logicalName)) {
    const database = new DatabaseSync(sqliteFilename(path), { readOnly: true });
    try {
      database.exec("PRAGMA query_only=ON");
      if (database.prepare("PRAGMA quick_check").get()?.quick_check !== "ok") throw new Error("Native execution SQLite integrity failed.");
    } finally { database.close(); }
    for (const suffix of ["-wal", "-shm", "-journal"]) if (await exists(path + suffix) && (await lstat(path + suffix)).size > 0) {
      throw new Error("Native execution immutable SQLite has a live sidecar.");
    }
  }
}

interface CheckedManifest { name: string; text: string; value: Record<string, any> }
export interface NativeExecutionArchive {
  files: Map<string, string>;
  manifests: CheckedManifest[];
  active?: { checkpointId: string; manifestSha256: string; brainId: string };
  ordinaryRoot?: { checkpointId: string; manifestSha256: string; brainId: string };
  unselected: CheckedManifest[];
  passive: CheckedManifest[];
}
export interface NativeExecutionSourceOptions {
  metadataPath?: string;
  neuralPaths?: Partial<Record<"core.safetensors" | "plasticity.safetensors", string>>;
  /** Actual archive mutable/<scope> directory; not a JSON-provided path. */
  basicStateDirectory?: string;
  /** Private archive Mini state path, issued by Main, never manifest input. */
  miniJournal?: MiniSavedJournalPaths;
  /** An already hash-checked archive inventory, not a filesystem authority. */
  executionFiles?: ReadonlyMap<string, string>;
}

function validateExecutionTree(value: unknown, files: Record<string, unknown>, ultra = false, mini = false): void {
  if (value === null || ["string", "boolean"].includes(typeof value)) return;
  if (typeof value === "number") { if (!Number.isFinite(value)) throw new Error("Execution activity metadata is not finite."); return; }
  const item = record(value);
  if (item.kind === "tensor" || item.kind === "recall-view") {
    if (typeof item.file !== "string" || !snapshotFile(item.file) || !Object.hasOwn(files, item.file)) throw new Error("Execution tree references an undeclared payload.");
    if (item.kind === "recall-view" && (!Number.isSafeInteger(item.count) || item.count < 0)) throw new Error("Execution recall count is invalid.");
    return;
  }
  if (item.kind === "map") {
    if (!Array.isArray(item.entries)) throw new Error("Execution map has no entry list.");
    const keys = new Set<string>();
    for (const pair of item.entries) {
      if (!Array.isArray(pair) || pair.length !== 2 || typeof pair[0] !== "string" || keys.has(pair[0])) throw new Error("Execution map has invalid or duplicate keys.");
      keys.add(pair[0]); validateExecutionTree(pair[1], files, ultra, mini);
    }
    return;
  }
  if (["list", "tuple", "set"].includes(item.kind)) {
    if (!Array.isArray(item.items)) throw new Error("Execution collection is invalid.");
    for (const nested of item.items) validateExecutionTree(nested, files, ultra, mini);
    return;
  }
  if (["paged-sequence", "saved-activity"].includes(item.kind)) {
    if (!Array.isArray(item.pages) || !Array.isArray(item.shape) || !item.pages.length ||
        item.shape.some((axis: unknown) => !Number.isSafeInteger(axis) || (axis as number) < 0)) throw new Error("Execution page geometry is invalid.");
    for (const nested of item.pages) validateExecutionTree(nested, files, ultra, mini);
    return;
  }
  if (ultra && item.kind === "ultra-generation-v1") {
    if (Object.keys(item).sort().join(",") !== "activity,fields,kind") throw new Error("Ultra cursor fields are incomplete.");
    validateExecutionTree(item.fields, files, ultra); validateExecutionTree(item.activity, files, ultra); return;
  }
  if (!ultra && item.kind === "native-chat-finalization-v1") {
    if (Object.keys(item).sort().join(",") !== "fields,kind") throw new Error("Finished cursor has another closed envelope.");
    const fields = record(item.fields);
    validateExecutionTree(fields, files, false);
    const keys = fields.kind === "map" ? fields.entries.map((entry: unknown[]) => entry[0]).sort().join(",") : "";
    if (keys !== "brainId,emissionStart,format,generated,inputLength,inputSha256,metadata,publication,turnId,version" ||
        executionMember(fields, "format") !== "omni-native-chat-finalization" || executionMember(fields, "version") !== 1) {
      throw new Error("Finished cursor is not the exact original closed DATA schema.");
    }
    return;
  }
  if (!["generation", "decoder-cache", "connected-cache", "attention-cache", "workspace-cache",
    ...(ultra || mini ? ["best-work-search"] : []), ...(ultra ? ["ultra-activity-v1"] : [])].includes(item.kind))
    throw new Error("Execution payload includes an unsupported state type.");
  validateExecutionTree(item.fields, files, ultra, mini);
}

export function ultraPointer(raw: unknown): Record<string, any> {
  const value = record(raw);
  if (Object.keys(value).sort().join(",") !== "format,generation,manifestSha256,owner,revision,version" ||
      value.format !== "omni-ultra-state-pointer" || value.version !== 1 || typeof value.owner !== "string" || !value.owner ||
      !/^gen-[a-f0-9]{32}$/.test(value.generation) || !SHA.test(value.manifestSha256) ||
      !Number.isSafeInteger(value.revision) || value.revision < 0) throw new Error("Ultra state pointer is invalid.");
  return value;
}
function ultraComponent(raw: unknown, kind: "neural" | "memory"): Record<string, any> {
  const value = record(raw);
  if (value.format !== `omni-ultra-native-${kind}-component` || value.version !== 1 ||
      Object.keys(value).sort().join(",") !== (kind === "memory" ? "counts,format,pointer,version" : "format,pointer,version")) {
    throw new Error("Ultra continuation has no exact native component pointer.");
  }
  if (kind === "memory") {
    const counts = record(value.counts);
    if (Object.keys(counts).sort().join(",") !== "assemblies,neurons,synapses" ||
        Object.values(counts).some(count => !Number.isSafeInteger(count) || count < 0)) throw new Error("Ultra memory counts are invalid.");
  }
  return ultraPointer(value.pointer);
}
function ultraJsonNode(raw: unknown): any {
  if (!Array.isArray(raw) || typeof raw[0] !== "string") throw new Error("Ultra metadata has an invalid closed tree.");
  const [tag, value] = raw;
  if (tag === "n" && raw.length === 1) return null;
  if (raw.length !== 2) throw new Error("Ultra tree node has unknown fields.");
  if (tag === "d" && Array.isArray(value)) {
    const result: Record<string, unknown> = Object.create(null);
    for (const pair of value) {
      if (!Array.isArray(pair) || pair.length !== 2 || typeof pair[0] !== "string" || Object.hasOwn(result, pair[0])) throw new Error("Ultra tree has duplicate keys.");
      result[pair[0]] = ultraJsonNode(pair[1]);
    }
    return result;
  }
  if (["l", "t"].includes(tag) && Array.isArray(value)) return value.map(ultraJsonNode);
  if (tag === "s" && typeof value === "string" || tag === "b" && typeof value === "boolean" ||
      tag === "f" && typeof value === "number" && Number.isFinite(value)) return value;
  if (tag === "i" && typeof value === "string" && /^(?:0|-?[1-9][0-9]*)$/.test(value) && Number.isSafeInteger(Number(value))) return Number(value);
  throw new Error("Ultra JSON metadata cannot contain byte or executable tree nodes.");
}
export async function checkedUltraStore(engine: string, role: "host" | "neural" | "memory" | "refinement", raw: unknown,
  options?: { regionAddress: UltraRefinementRegionAddress }): Promise<Record<string, any>> {
  if (options !== undefined && (role !== "refinement" || !options || typeof options !== "object" || Array.isArray(options) || Object.keys(options).sort().join(",") !== "regionAddress")) throw new Error("Ultra refinement selection accepts only its exact region address.");
  const address = options === undefined ? undefined : checkedUltraRefinementRegionAddress(options.regionAddress);
  const pointer = ultraPointer(raw), root = role === "refinement" ? join(engine, ultraRefinementStoreRoot(address)) : join(engine, "ultra-state", role);
  const generation = join(root, pointer.generation);
  for (const path of [...(role === "refinement" ? options ? [join(engine, "ultra-refinement")] : [] : [join(engine, "ultra-state")]), root, generation, join(generation, "blobs")]) {
    const info = await lstat(path);
    if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Ultra continuation state traverses an unsafe directory.");
  }
  for (const path of [join(root, "OWNER.json"), join(generation, "generation.json"), join(generation, "manifest.json")]) {
    if ((await lstat(path)).nlink !== 1) throw new Error("Ultra immutable state cannot share mutable hardlinks.");
  }
  const owner = (await jsonFile(join(root, "OWNER.json"))).value;
  if (canonical(owner) !== canonical({ format: "omni-ultra-state-owner", version: 1, owner: pointer.owner })) throw new Error("Ultra component owner differs.");
  const marker = (await jsonFile(join(generation, "generation.json"))).value;
  if (canonical(marker) !== canonical({ format: "omni-ultra-state-generation", version: 1, owner: pointer.owner,
    generation: pointer.generation, revision: pointer.revision })) throw new Error("Ultra component generation marker differs.");
  const manifest = await jsonFile(join(generation, "manifest.json")), body = manifest.value;
  if (hash(manifest.text) !== pointer.manifestSha256 || body.format !== "omni-ultra-state" || body.version !== 1 ||
      body.owner !== pointer.owner || body.generation !== pointer.generation || body.revision !== pointer.revision || !Array.isArray(body.blobs) ||
      Object.keys(body).sort().join(",") !== "blobs,format,generation,nodeCount,owner,payloadBytes,revision,tree,version" ||
      !Number.isSafeInteger(body.nodeCount) || body.nodeCount < 1) {
    throw new Error("Ultra component manifest differs from its exact parent pointer.");
  }
  const names = new Set<string>(); let total = 0;
  for (const rawBlob of body.blobs) {
    const blob = record(rawBlob);
    if (Object.keys(blob).sort().join(",") !== "sha256,size" || !SHA.test(blob.sha256) || !Number.isSafeInteger(blob.size) || blob.size < 0 || names.has(`${blob.sha256}.bin`)) {
      throw new Error("Ultra component blob inventory is invalid.");
    }
    names.add(`${blob.sha256}.bin`); total += blob.size;
    if ((await lstat(join(generation, "blobs", `${blob.sha256}.bin`))).nlink !== 1) throw new Error("Ultra blob is a shared hardlink.");
    await checkedPayload(join(generation, "blobs", `${blob.sha256}.bin`), { sha256: blob.sha256, bytes: blob.size });
  }
  if (!Number.isSafeInteger(total) || total !== body.payloadBytes ||
      canonical((await readdir(join(generation, "blobs"))).sort()) !== canonical([...names].sort())) throw new Error("Ultra component byte closure is incomplete.");
  if (canonical((await readdir(generation)).sort()) !== canonical(["blobs", "generation.json", "manifest.json"])) throw new Error("Ultra generation contains unmanifested files.");
  validateUltraStoreTree(body, names);
  ultraStoreSourceTexts.set(body, manifest.text);
  return body;
}
function validateUltraStoreTree(body: Record<string, any>, names: ReadonlySet<string>): void {
  let nodes = 0; const referenced = new Set<string>();
  const visit = (node: unknown, depth = 0): void => {
    nodes += 1;
    if (depth > 128 || nodes > body.nodeCount || !Array.isArray(node) || typeof node[0] !== "string") throw new Error("Ultra state tree exceeds its exact closure.");
    const [tag, value] = node;
    if (tag === "n" && node.length === 1) return;
    if (node.length !== 2) throw new Error("Ultra state tree has unknown node fields.");
    if (tag === "d" && Array.isArray(value)) {
      const keys = new Set<string>();
      for (const pair of value) {
        if (!Array.isArray(pair) || pair.length !== 2 || typeof pair[0] !== "string" || keys.has(pair[0])) throw new Error("Ultra state tree has duplicate keys.");
        keys.add(pair[0]); visit(pair[1], depth + 1);
      }
      return;
    }
    if (["l", "t"].includes(tag) && Array.isArray(value)) { for (const item of value) visit(item, depth + 1); return; }
    if (tag === "x" && typeof value === "string" && names.has(`${value}.bin`)) { referenced.add(value); return; }
    if (tag === "i" && typeof value === "string" && value.replace(/^-/, "").length <= 1024 && /^(?:0|-?[1-9][0-9]*)$/.test(value) ||
        tag === "f" && typeof value === "number" && Number.isFinite(value) || tag === "s" && typeof value === "string" ||
        tag === "b" && typeof value === "boolean") return;
    throw new Error("Ultra state tree contains an unsupported typed node.");
  };
  visit(body.tree);
  if (nodes !== body.nodeCount || referenced.size !== names.size) throw new Error("Ultra state node/blob inventory does not close.");
}

function ultraDiagnosticNames(value: Record<string, any>, bindingId: string): string[] {
  if (Object.keys(value).sort().join(",") !== "bindingId,files,format,pointer,scope,version" ||
      value.format !== "omni-ultra-core-delta-resume" || value.version !== 1 || value.bindingId !== bindingId) {
    throw new Error("Ultra diagnostic baseline requires its exact native scope and binding.");
  }
  const scope = record(value.scope), names = Object.keys(record(value.files));
  if (Object.keys(scope).sort().join(",") !== "format,includeResistance,modules,neuronControlUnit,packedUnit,substrateDeltaMeasured,wholeBrainDelta" ||
      scope.format !== "ultra-module-net-delta-v1" || !Array.isArray(scope.modules) || !scope.modules.length ||
      scope.modules.some((name: unknown) => typeof name !== "string" || !name || name.includes("\0")) ||
      new Set(scope.modules).size !== scope.modules.length || typeof scope.includeResistance !== "boolean" ||
      scope.packedUnit !== "independent-contact-sign-and-26-strength-code" ||
      scope.neuronControlUnit !== "signed26-learned-control-code" || scope.substrateDeltaMeasured !== false || scope.wholeBrainDelta !== false) {
    throw new Error("Ultra diagnostic scope overstates or changes the declared native owners.");
  }
  const pointer = ultraPointer(value.pointer), prefix = `state/${pointer.generation}`;
  const required = ["state/OWNER.json", "state/LOCK", "state/CURRENT", `${prefix}/generation.json`, `${prefix}/manifest.json`];
  if (required.some(name => !names.includes(name)) || names.some(name => !required.includes(name) &&
      !(name.startsWith(`${prefix}/blobs/`) && /^[a-f0-9]{64}\.bin$/.test(name.slice(`${prefix}/blobs/`.length))))) {
    throw new Error("Ultra diagnostic inventory contains missing or unowned state files.");
  }
  return names;
}

async function checkedUltraDiagnosticStore(value: Record<string, any>, prefix: string,
  path: (name: string) => string): Promise<void> {
  const pointer = ultraPointer(value.pointer), root = `${prefix}/state`, generation = `${root}/${pointer.generation}`;
  const owner = (await jsonFile(path(`${root}/OWNER.json`))).value;
  const lock = await readFile(path(`${root}/LOCK`));
  if (canonical(owner) !== canonical({ format: "omni-ultra-state-owner", version: 1, owner: pointer.owner }) ||
      canonical((await jsonFile(path(`${root}/CURRENT`))).value) !== canonical(pointer) ||
      lock.length !== 1 || lock[0] !== 0) throw new Error("Ultra diagnostic Store ownership/current binding changed.");
  const marker = (await jsonFile(path(`${generation}/generation.json`))).value;
  if (canonical(marker) !== canonical({ format: "omni-ultra-state-generation", version: 1, owner: pointer.owner,
      generation: pointer.generation, revision: pointer.revision })) throw new Error("Ultra diagnostic generation marker changed.");
  const manifest = await jsonFile(path(`${generation}/manifest.json`)), body = manifest.value;
  if (hash(manifest.text) !== pointer.manifestSha256 || Object.keys(body).sort().join(",") !== "blobs,format,generation,nodeCount,owner,payloadBytes,revision,tree,version" ||
      body.format !== "omni-ultra-state" || body.version !== 1 || body.owner !== pointer.owner || body.generation !== pointer.generation ||
      body.revision !== pointer.revision || !Array.isArray(body.blobs) || !Number.isSafeInteger(body.nodeCount) || body.nodeCount < 1) {
    throw new Error("Ultra diagnostic immutable manifest changed.");
  }
  const names = new Set<string>(); let bytes = 0;
  for (const raw of body.blobs) {
    const blob = record(raw), name = `${pointer.generation}/blobs/${blob.sha256}.bin`;
    const declared = record(value.files[`state/${name}`]);
    if (Object.keys(blob).sort().join(",") !== "sha256,size" || !SHA.test(String(blob.sha256)) ||
        !Number.isSafeInteger(blob.size) || blob.size < 0 || names.has(`${blob.sha256}.bin`) ||
        declared.sha256 !== blob.sha256 || declared.bytes !== blob.size) throw new Error("Ultra diagnostic blob inventory changed.");
    names.add(`${blob.sha256}.bin`); bytes += blob.size;
  }
  if (!Number.isSafeInteger(bytes) || bytes !== body.payloadBytes || Object.keys(value.files).length !== names.size + 5) {
    throw new Error("Ultra diagnostic byte inventory does not close.");
  }
  validateUltraStoreTree(body, names);
}
export async function checkedUltraExecutionState(engine: string, metadata: Record<string, any>, state: Record<string, any>, metadataText: string,
  options: WholeBrainCatalogReadOptions = {}): Promise<{
  host: Record<string, any>; neural: Record<string, any>; memory: Record<string, any>;
}> {
  const parent = record(metadata.ultra_state), body = { ...metadata }; delete body.ultra_state;
  if (parent.format !== "omni-ultra-complete-brain-state" || parent.version !== 1 ||
      Object.keys(parent).sort().join(",") !== "format,metadataSha256,pointer,version" || hash(omitNativeJsonObjectMember(metadataText, "ultra_state")) !== parent.metadataSha256) {
    throw new Error("Ultra continuation lost its authoritative complete-brain metadata.");
  }
  const host = await checkedUltraStore(engine, "host", parent.pointer);
  const tree = host.tree;
  if (!Array.isArray(tree) || tree[0] !== "d" || !Array.isArray(tree[1])) throw new Error("Ultra parent tree is invalid.");
  const field = (name: string): any => ultraJsonNode(tree[1].find((pair: unknown[]) => Array.isArray(pair) && pair[0] === name)?.[1]);
  if (canonical(field("metadata")) !== canonical(body) ||
      canonical(field("neural")) !== canonical(ultraComponent(state.neural, "neural")) ||
      canonical(field("memory")) !== canonical(ultraComponent(state.memory, "memory"))) throw new Error("Ultra parent/component closure disagrees.");
  const neural = await checkedUltraStore(engine, "neural", state.neural.pointer);
  const memory = await checkedUltraStore(engine, "memory", state.memory.pointer);
  if (Object.hasOwn(body, "ultraMetadataPublication")) {
    const { checkedMetadataPublicationHistory } = await import("./ultraMetadataPublication");
    await checkedMetadataPublicationHistory(engine, metadata, metadataText, host, options);
  }
  return { host, neural, memory };
}
function executionMember(value: unknown, name: string): unknown {
  const item = record(value);
  if (item.kind !== "map" || !Array.isArray(item.entries)) throw new Error("Execution object has no closed map structure.");
  return item.entries.find(pair => Array.isArray(pair) && pair[0] === name)?.[1];
}

function encodedMemberPath(value: unknown, path: string[], name: string): string[] {
  const map = record(value);
  if (map.kind !== "map" || !Array.isArray(map.entries)) throw new Error("Basic cursor identity requires its original encoded map.");
  const indices = map.entries.flatMap((entry: unknown, index: number) => Array.isArray(entry) && entry.length === 2 && entry[0] === name ? [index] : []);
  if (indices.length !== 1) throw new Error("Basic cursor identity has a missing/duplicate original member.");
  return [...path, "entries", String(indices[0]), "1"];
}

function checkedBasicCursorAssociation(value: Record<string, any>, metadata: Record<string, any>): void {
  if (value.basicIdentityAssociation === undefined) return;
  const recordValue = record(value.basicIdentityAssociation), links = recordValue.links;
  if (Object.keys(recordValue).sort().join(",") !== "format,links,version" || recordValue.format !== "omni-basic-cursor-identity-association" || recordValue.version !== 1 ||
      !Array.isArray(links) || !links.length || value.frontier.phase !== "native-text-token-boundary" || value.version !== 2)
    throw new Error("Basic cursor identity association is not its exact pre-final DATA history.");
  const ancestry = record(metadata.basicBirthIdentity).links;
  if (!Array.isArray(ancestry)) throw new Error("Basic cursor identity lacks its actual saved MSS ancestry.");
  let previous: string | undefined, frontier = -1;
  for (const raw of links) {
    const link = record(raw);
    if (Object.keys(link).sort().join(",") !== "sourceBindingId,sourceId,sourceManifestSha256,sourceStateGeneration,targetBindingId,targetId,targetStateGeneration,transportSha256" ||
        !ID.test(String(link.sourceId)) || !ID.test(String(link.targetId)) || previous !== undefined && link.sourceId !== previous ||
        [link.sourceBindingId, link.sourceManifestSha256, link.sourceStateGeneration, link.targetBindingId, link.targetStateGeneration, link.transportSha256].some(x => typeof x !== "string" || !SHA.test(x)))
      throw new Error("Basic cursor changed its original request/binding ancestry DATA.");
    const index = ancestry.findIndex((entry: Record<string, any>, i: number) => i > frontier && entry.sourceId === link.sourceId && entry.targetId === link.targetId &&
      entry.sourceState?.activeGeneration === link.sourceStateGeneration && entry.targetState?.activeGeneration === link.targetStateGeneration &&
      hash(canonical({ format: "omni-basic-native-identity-transport", version: 1, link: entry })) === link.transportSha256);
    if (index < 0) throw new Error("Basic cursor association has no verified source-to-target MSS transport.");
    frontier = index; previous = link.targetId;
  }
  const last = record(links.at(-1));
  if (last.targetId !== value.brainId || last.targetBindingId !== value.bindingId || last.targetStateGeneration !== value.binding.basicSource.stateGeneration)
    throw new Error("Basic cursor association does not end at this selected original binding.");
}

function sameExecutionSource(left: Record<string, any>, right: Record<string, any>): boolean {
  const source = (value: Record<string, any>) => Object.fromEntries(Object.entries(value).filter(([name]) => name !== "status" && name !== "worker"));
  return canonical(source(left)) === canonical(source(right));
}

function miniVisibleRootCandidate(value: Record<string, any>): boolean {
  return value.version === 2 && value.frontier?.phase === "native-text-token-boundary" && value.binding?.miniSource !== undefined;
}

function requireSelectedExecutionClock(value: Record<string, any>, metadata: Record<string, any>): void {
  if (value.runtimeCompatibility || value.version === 3) {
    const clock = executionMember(value.payload, "activityClock"), state = record(metadata.activity_clock);
    if (Object.keys(state).sort().join(",") !== "elapsed,format,paused,version" ||
        ["format", "version", "elapsed", "paused"].some(name => state[name] !== executionMember(clock, name))) {
      throw new Error("Suspended execution does not describe the selected paused activity clock.");
    }
  }
}

async function requireSelectedMiniExecution(engine: string, brainId: string, value: Record<string, any>,
  selected: { text: string; value: Record<string, any> }, options: NativeExecutionSourceOptions): Promise<void> {
  const metadata = selected.value, binding = record(value.binding), paths = options.miniJournal ?? {
    boundaryDirectory: dirname(engine), metadataPath: options.metadataPath ?? join(engine, "brain.json"), stateDirectory: join(engine, "state")
  };
  const proof = await readSavedMiniRuntimeShapeFromPaths(paths, brainId);
  if (proof.metadataSha256 !== hash(selected.text) || proof.parameterChecksum !== binding.coreSha256 ||
      canonical(metadata.mutable_state) !== canonical(binding.mutable) || canonical(proof.miniState) !== canonical(binding.miniSource)) {
    throw new Error("Mini execution does not describe its actual native MSS source.");
  }
  // The Mini proof checked all selected role files. Match the capsule's
  // historical neural labels to those exact roles, not legacy root aliases.
  const pointer = record(metadata.mutable_state);
  if (pointer.generationManifest !== `generations/${proof.stateGeneration}/manifest.json`) {
    throw new Error("Mini execution has another selected MSS path.");
  }
  const generation = await jsonFile(join(paths.stateDirectory, pointer.generationManifest));
  if (hash(generation.text) !== pointer.generationManifestSha256) throw new Error("Mini execution MSS selector changed.");
  const neural = record(value.neuralFiles);
  if (Object.keys(neural).sort().join(",") !== "core.safetensors,plasticity.safetensors") {
    throw new Error("Mini suspended execution neural file seals are incomplete.");
  }
  for (const [role, name] of [["core", "core.safetensors"], ["plasticity", "plasticity.safetensors"]] as const) {
    const spec = record(record(generation.value.roles)[role]);
    if (canonical(neural[name]) !== canonical({ bytes: spec.bytes, sha256: spec.sha256 })) {
      throw new Error("Mini capsule neural labels do not match the selected LittleBit role files.");
    }
  }
}

function checkedOrdinaryFinalization(value: Record<string, any>): void {
  const cursor = record(executionMember(value.payload, "cursor"));
  if (cursor.kind !== "native-chat-finalization-v1" || value.phase !== "reply-finalization") throw new Error("Finished capsule has another original cursor/phase.");
  const fields = cursor.fields, generated = record(executionMember(fields, "generated"));
  const descriptor = record(value.files[generated.file]);
  const input = executionMember(fields, "inputLength"), emitted = executionMember(fields, "emissionStart");
  const publication = executionMember(fields, "publication"), continuation = executionMember(value.payload, "continuation");
  const publicationRecord = record(publication), continuationRecord = record(continuation);
  const keys = (item: Record<string, any>) => item.kind === "map" && Array.isArray(item.entries)
    ? item.entries.map((pair: unknown[]) => pair[0]).sort().join(",") : "";
  const elapsed = executionMember(continuation, "generationElapsedSeconds");
  const continuationKeys = keys(continuationRecord);
  const supportedContinuation = continuationKeys === "format,generationElapsedSeconds,phase,version" ||
    continuationKeys === "format,generationElapsedSeconds,pendingBestWorkEndFeedback,phase,version" &&
    executionMember(continuation, "pendingBestWorkEndFeedback") === true;
  if (keys(publicationRecord) !== "brainId,executionId,inputSha256,lastStreamSequence,originalMethod,originalRequestId,outputTokens,publishedText,turnId" ||
      !supportedContinuation ||
      ["brainId", "originalRequestId", "turnId"].some(name => typeof executionMember(publication, name) !== "string" || !ID.test(String(executionMember(publication, name)))) ||
      executionMember(publication, "executionId") !== null && (typeof executionMember(publication, "executionId") !== "string" || !ID.test(String(executionMember(publication, "executionId")))) ||
      typeof executionMember(publication, "publishedText") !== "string" ||
      ["sampledTokens", "publishedTokens", "lastStreamSequence"].some(name => !Number.isSafeInteger(value.frontier[name]) || value.frontier[name] < 0) ||
      value.frontier.publishedTokens > value.frontier.sampledTokens) throw new Error("Finished capsule has another closed original publication frontier.");
  if (executionMember(fields, "brainId") !== value.brainId || executionMember(fields, "turnId") !== value.frontier.turnId ||
      executionMember(fields, "inputSha256") !== value.frontier.inputSha256 || generated.kind !== "tensor" ||
      descriptor.dtype !== "torch.int64" || !Array.isArray(descriptor.shape) || descriptor.shape.length !== 2 || descriptor.shape[0] !== 1 ||
      !Number.isSafeInteger(input) || Number(input) < 0 || !Number.isSafeInteger(emitted) || Number(emitted) < Number(input) ||
      Number(emitted) > descriptor.shape[1] || descriptor.shape[1] - Number(input) !== value.frontier.sampledTokens ||
      Number(emitted) - Number(input) !== value.frontier.publishedTokens ||
      executionMember(publication, "inputSha256") !== value.frontier.inputSha256 ||
      executionMember(publication, "publishedText") !== value.presentation.publishedText ||
      executionMember(publication, "outputTokens") !== value.frontier.publishedTokens ||
      executionMember(publication, "lastStreamSequence") !== value.frontier.lastStreamSequence ||
      !["chat", "resume_chat", "resume_inherited_chat"].includes(String(executionMember(publication, "originalMethod"))) ||
      executionMember(continuation, "format") !== "omni-chat-finalization-continuation" || executionMember(continuation, "version") !== 1 ||
      executionMember(continuation, "phase") !== "reply-finalization" ||
      typeof elapsed !== "number" || !Number.isFinite(elapsed) || elapsed < 0) {
    throw new Error("Finished capsule changed its original token/publication/continuation DATA.");
  }
  const context = executionMember(value.payload, "context");
  const prompt = record(executionMember(context, "prompt_ids")), promptDescriptor = record(value.files[prompt.file]);
  if (canonical(executionMember(context, "generated")) !== canonical(generated) || executionMember(context, "turn_id") !== value.frontier.turnId ||
      executionMember(context, "input_sha256") !== value.frontier.inputSha256 || executionMember(context, "clean") !== value.presentation.input ||
      prompt.kind !== "tensor" || promptDescriptor.dtype !== "torch.int64" || promptDescriptor.device !== descriptor.device ||
      !Array.isArray(promptDescriptor.shape) || promptDescriptor.shape.length !== 2 || promptDescriptor.shape[0] !== 1 || promptDescriptor.shape[1] !== input) {
    throw new Error("Finished capsule no longer shares its original generated/prompt/input source.");
  }
}

function rekeyObservationInbox(value: unknown, sourceId: string, targetId: string): { inbox: Record<string, any>; identities: Map<string, string> } {
  const inbox = structuredClone(record(value));
  if (inbox.format !== "omni-chat-observation-frontier" || inbox.version !== 2 || inbox.brainId !== sourceId ||
      !ID.test(String(inbox.turnId)) || !Array.isArray(inbox.seen) || !Array.isArray(inbox.pending) || !inbox.receipts ||
      canonical(Object.keys(inbox.receipts).sort()) !== canonical([...inbox.seen].sort())) throw new Error("Native execution lacks rebindable consumed-effect receipts.");
  const identities = new Map<string, string>();
  const receipts: Record<string, unknown> = {};
  for (const [oldId, raw] of Object.entries(record(inbox.receipts))) {
    const receipt = record(raw);
    const names = ["format", "brainId", "turnId", "neuralActionId", "actionEventId", "executionId", "toolId", "action", "completedAt", "payloadSha256"];
    if (receipt.brainId !== sourceId || receipt.turnId !== inbox.turnId || receipt.observationId !== oldId ||
        hash(names.map(key => String(receipt[key])).join("\0")) !== oldId) throw new Error("Consumed native evidence lost its exact original receipt.");
    receipt.brainId = targetId;
    const next = hash(names.map(key => String(receipt[key])).join("\0"));
    receipt.observationId = next; identities.set(oldId, next); receipts[next] = receipt;
  }
  for (const raw of inbox.pending) {
    const pending = record(raw), next = identities.get(pending.observationId);
    if (!next || pending.brainId !== sourceId || hash(String(pending.payloadJson)) !== pending.payloadSha256) throw new Error("Pending native evidence lost its full original payload.");
    pending.brainId = targetId; pending.observationId = next;
  }
  inbox.brainId = targetId; inbox.seen = inbox.seen.map((id: string) => identities.get(id)!); inbox.receipts = receipts;
  return { inbox, identities };
}

function encodedObservationEdits(value: unknown, path: string[], identities: ReadonlyMap<string, string>, edits: Map<string, string>): void {
  if (Array.isArray(value)) { value.forEach((item, index) => encodedObservationEdits(item, [...path, String(index)], identities, edits)); return; }
  if (!value || typeof value !== "object") return;
  const item = value as Record<string, unknown>;
  if (item.kind === "map" && Array.isArray(item.entries)) {
    item.entries.forEach((entry, index) => {
      if (Array.isArray(entry) && entry[0] === "observationId" && typeof entry[1] === "string" && identities.has(entry[1])) {
        edits.set(JSON.stringify([...path, "entries", String(index), "1"]), JSON.stringify(identities.get(entry[1])));
      } else if (Array.isArray(entry)) encodedObservationEdits(entry[1], [...path, "entries", String(index), "1"], identities, edits);
    });
    return;
  }
  for (const [key, nested] of Object.entries(item)) encodedObservationEdits(nested, [...path, key], identities, edits);
}

/** All committed historical frontiers are retained; uncommitted temp files are not. */
export async function nativeExecutionFiles(engine: string, brainId: string, options: NativeExecutionSourceOptions = {}): Promise<NativeExecutionArchive> {
  if (!ID.test(brainId)) throw new Error("Invalid native execution brain identity.");
  const root = join(engine, ".execution"), result: NativeExecutionArchive = { files: new Map(), manifests: [], unselected: [], passive: [] };
  const archiveFiles = options.executionFiles;
  const filePath = (relative: string): string => {
    if (!archiveFiles) return join(engine, relative);
    const path = archiveFiles.get(relative); if (!path) throw new Error("Native execution archive is missing a declared component."); return path;
  };
  const list = async (relative: string): Promise<Array<{ name: string; isDirectory(): boolean; isSymbolicLink(): boolean }>> => {
    if (!archiveFiles) return readdir(join(engine, relative), { withFileTypes: true });
    const entries = new Map<string, boolean>();
    for (const name of archiveFiles.keys()) if (name.startsWith(relative + "/")) {
      const remainder = name.slice(relative.length + 1), split = remainder.indexOf("/");
      const basename = split < 0 ? remainder : remainder.slice(0, split), directory = split >= 0;
      if (entries.has(basename) && entries.get(basename) !== directory) throw new Error("Native archive path collides with a directory.");
      entries.set(basename, directory);
    }
    return [...entries].map(([name, directory]) => ({ name, isDirectory: () => directory, isSymbolicLink: () => false }));
  };
  if (archiveFiles) {
    for (const name of archiveFiles.keys()) if (!safeNativeExecutionPath(name)) throw new Error("Unsafe native execution archive component.");
    if (!archiveFiles.size) return result;
  } else {
    if (!await exists(root)) return result;
    const info = await lstat(root);
    if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Native execution root is unsafe.");
  }
  for (const entry of await list(".execution")) {
    if (entry.name.startsWith(".")) continue;
    if (entry.isSymbolicLink()) throw new Error("Native execution contains a filesystem link.");
    if (["active.json", "unloaded.json"].includes(entry.name)) {
      const item = await jsonFile(filePath(`.execution/${entry.name}`));
      if (item.value.brainId !== brainId) throw new Error("Native execution pointer has a different brain owner.");
      if (entry.name === "active.json") {
        if (!CHECKPOINT.test(String(item.value.checkpointId)) || !SHA.test(String(item.value.manifestSha256)) ||
            Object.keys(item.value).sort().join(",") !== "brainId,checkpointId,manifestSha256") throw new Error("Invalid native execution pointer.");
        result.active = item.value as NativeExecutionArchive["active"];
      } else if (item.value.explicitLoadRequired !== true || Object.keys(item.value).sort().join(",") !== "brainId,explicitLoadRequired") {
        throw new Error("Invalid native execution unloaded marker.");
      }
      result.files.set(`.execution/${entry.name}`, filePath(`.execution/${entry.name}`)); continue;
    }
    if (!entry.isDirectory() || !CHECKPOINT.test(entry.name)) throw new Error("Unknown native execution component.");
    const directory = `.execution/${entry.name}`, expected = new Set<string>();
    const children = await list(directory);
    const passive = children.some(item => item.name === PASSIVE_FILE);
    if (passive && children.some(item => item.name === "UNSELECTED.json")) throw new Error("Passive history cannot masquerade as unselected evidence.");
    if (passive || children.some(item => item.name === "UNSELECTED.json")) {
      const markerFile = passive ? PASSIVE_FILE : "UNSELECTED.json";
      const identity = (info: Awaited<ReturnType<typeof lstat>>): string =>
        [info.dev, info.ino, info.mode, info.size, info.mtimeMs, info.ctimeMs, info.nlink].join(":");
      const directories = new Map<string, string>();
      if (!archiveFiles) {
        const info = await lstat(join(engine, directory));
        if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Unselected evidence namespace is not its actual directory.");
        directories.set(directory, identity(info));
      }
      const name = `${directory}/${markerFile}`, markerBefore = await lstat(filePath(name));
      if (!markerBefore.isFile() || markerBefore.isSymbolicLink() || markerBefore.nlink !== 1) throw new Error("Unselected evidence marker is linked/special.");
      const marker = await jsonFile(filePath(name)), value = marker.value;
      if (identity(await lstat(filePath(name))) !== identity(markerBefore)) throw new Error("Unselected evidence marker changed during admission/read.");
      const origin = record(value.origin), files = record(value.files);
      if (Object.keys(value).sort().join(",") !== "brainId,checkpointId,files,format,origin,version" ||
          value.format !== (passive ? PASSIVE_FORMAT : "omni-native-unselected-execution-evidence") || value.version !== 1 || value.brainId !== brainId || value.checkpointId !== entry.name)
        throw new Error("Opaque execution evidence has another closed DATA classification.");
      if (passive ? Object.keys(origin).sort().join(",") !== "brainId,disposition,sourceActiveSha256,sourceRootSha256,terminalManifestSha256" ||
          typeof origin.brainId !== "string" || !ID.test(origin.brainId) || !["completed", "stopped", "historical-not-selected"].includes(origin.disposition) ||
          typeof origin.sourceRootSha256 !== "string" || !SHA.test(origin.sourceRootSha256) ||
          (origin.disposition === "historical-not-selected" ? origin.terminalManifestSha256 !== null : typeof origin.terminalManifestSha256 !== "string" || !SHA.test(origin.terminalManifestSha256)) ||
          origin.sourceActiveSha256 !== null && (typeof origin.sourceActiveSha256 !== "string" || !SHA.test(origin.sourceActiveSha256))
        : Object.keys(origin).sort().join(",") !== "brainId,inputSha256,originalRequestId,rootBrainId,turnId" ||
          ["brainId", "originalRequestId", "rootBrainId", "turnId"].some(key => typeof origin[key] !== "string" || !ID.test(origin[key])) ||
          typeof origin.inputSha256 !== "string" || !SHA.test(origin.inputSha256)) throw new Error("Opaque execution origin has another closed DATA shape.");
      const declared = new Set(Object.keys(files)), actual = new Set<string>();
      for (const child of children) {
        if (child.isSymbolicLink()) throw new Error("Unselected execution evidence traverses a link.");
        if (child.name === markerFile) continue;
        if (child.name === "diagnostic" && child.isDirectory()) {
          if (!archiveFiles) {
            const info = await lstat(join(engine, directory, "diagnostic"));
            if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Unselected diagnostic namespace is not its actual directory.");
            directories.set(`${directory}/diagnostic`, identity(info));
          }
          for (const item of await list(`${directory}/diagnostic`)) {
            if (item.isSymbolicLink() || item.isDirectory()) throw new Error("Unselected diagnostic evidence has a linked/nested entry.");
            actual.add(`diagnostic/${item.name}`);
          }
        } else {
          if (child.isDirectory()) throw new Error("Unselected execution evidence has an undeclared directory.");
          actual.add(child.name);
        }
      }
      if (actual.size !== declared.size || [...actual].some(key => !declared.has(key))) throw new Error("Unselected execution evidence census changed.");
      for (const [relative, raw] of Object.entries(files)) {
        if (!/^(?:t-\d+\.safetensors|recall-\d+\.sqlite3|m-[a-f0-9]{64}\.json|diagnostic\/(?:manifest\.json|controls\.safetensors|changed\.sqlite))$/.test(relative) &&
            !(passive && [PASSIVE_ROOT, PASSIVE_ACTIVE].includes(relative))) throw new Error("Opaque evidence has an undeclared capsule path.");
        const descriptor = record(raw), path = filePath(`${directory}/${relative}`);
        await plainFile(path); const info = await lstat(path);
        if (Object.keys(descriptor).sort().join(",") !== "bytes,sha256" || typeof descriptor.sha256 !== "string" || !SHA.test(descriptor.sha256) ||
            !Number.isSafeInteger(descriptor.bytes) || descriptor.bytes < 0 || info.nlink !== 1 || info.size !== descriptor.bytes ||
            await streamFileSha256(path) !== descriptor.sha256) throw new Error("Unselected execution evidence raw seal changed.");
        if (identity(await lstat(path)) !== identity(info)) throw new Error("Unselected evidence file identity changed during bounded hashing.");
        result.files.set(`${directory}/${relative}`, path); // OPAQUE DATA: never tensor/manifest decode or permission.
      }
      for (const [relative, before] of directories) {
        if (identity(await lstat(join(engine, relative))) !== before) throw new Error("Unselected evidence directory membership changed during census.");
      }
      if (identity(await lstat(filePath(name))) !== identity(markerBefore)) throw new Error("Unselected evidence marker changed during census.");
      if (passive) {
        if (record(files[PASSIVE_ROOT]).sha256 !== origin.sourceRootSha256 ||
            (origin.sourceActiveSha256 === null ? Object.hasOwn(files, PASSIVE_ACTIVE) : record(files[PASSIVE_ACTIVE]).sha256 !== origin.sourceActiveSha256) ||
            origin.terminalManifestSha256 !== null && record(files[`m-${origin.terminalManifestSha256}.json`]).sha256 !== origin.terminalManifestSha256)
          throw new Error("Passive history lost its verbatim Root/selector/terminal evidence.");
        const originalRoot = await jsonFile(filePath(`${directory}/${PASSIVE_ROOT}`));
        if (originalRoot.value.brain_id !== origin.brainId)
          throw new Error("Passive history is not its exact original terminal DATA.");
        if (origin.terminalManifestSha256 !== null) {
          const terminal = await jsonFile(filePath(`${directory}/m-${origin.terminalManifestSha256}.json`));
          if (terminal.value.brainId !== origin.brainId || terminal.value.checkpointId !== entry.name || terminal.value.version !== 2 ||
              terminal.value.frontier?.phase !== "native-chat-finalization-boundary" || terminal.value.status !== origin.disposition)
            throw new Error("Passive history changed its original terminal disposition.");
        }
        const originalSelector = originalRoot.value.native_execution;
        const originalActive = origin.sourceActiveSha256 === null ? undefined :
          (await jsonFile(filePath(`${directory}/${PASSIVE_ACTIVE}`))).value;
        if (originalActive !== undefined && (Object.keys(originalActive).sort().join(",") !== "brainId,checkpointId,manifestSha256" ||
            originalActive.brainId !== origin.brainId || !CHECKPOINT.test(String(originalActive.checkpointId)) || !SHA.test(String(originalActive.manifestSha256))))
          throw new Error("Passive history changed its original active-selector DATA.");
        if (origin.disposition === "historical-not-selected" && (originalSelector?.checkpointId ?? originalActive?.checkpointId) === entry.name)
          throw new Error("Passive history cannot classify its original selected work as historical.");
        const { connectedExecutionEntries } = await import("./connectedExecutionPortability");
        if (connectedExecutionEntries(originalRoot.value).some(item => ["queued", "suspended"].includes(item.status) &&
            item.parentId === origin.brainId &&
            (item.sourceCheckpointId === entry.name || item.resumeCheckpointId === entry.name)))
          throw new Error("Passive history still belongs to an original unfinished Root queue participant.");
      }
      result.files.set(name, filePath(name)); (passive ? result.passive : result.unselected).push({ name, ...marker });
      continue; // This UUID never enters manifests/active or a resume grant.
    }
    for (const component of await list(directory)) {
      if (component.name.startsWith(".")) continue;
      if (component.isSymbolicLink()) throw new Error("Native execution checkpoint contains a link.");
      if (!/^m-[a-f0-9]{64}\.json$/.test(component.name)) continue;
      const item = await jsonFile(filePath(`${directory}/${component.name}`)), value = item.value;
      const ultra = value.version === 3;
      const mini = value.binding?.miniSource !== undefined;
      if (hash(item.text) !== component.name.slice(2, -5) || value.format !== "omni-native-execution-checkpoint" ||
          ![2, 3].includes(value.version) || ultra && value.ultraNative !== true ||
          value.brainId !== brainId || value.checkpointId !== entry.name || !["suspended", "completed", "stopped"].includes(value.status) ||
          !SHA.test(String(value.bindingId)) || !value.binding || hash(canonical(value.binding)) !== value.bindingId ||
          value.binding.brainId !== brainId || value.binding.turnId !== value.frontier?.turnId ||
          value.frontier?.checkpointId !== entry.name || value.frontier.exactSupportedResume !== true ||
          !(ultra ? ["native-text-token-boundary", "native-private-search-boundary"] : mini
            ? ["native-text-token-boundary", "native-chat-finalization-boundary", "native-private-search-boundary"]
            : ["native-text-token-boundary", "native-chat-finalization-boundary"]).includes(value.frontier.phase) || !ID.test(String(value.frontier.turnId)) ||
          !SHA.test(String(value.frontier.inputSha256)) || !Number.isSafeInteger(value.minimumContextTokens) || value.minimumContextTokens < 0 ||
          !value.worker || value.worker.brainId !== brainId || value.worker.turnId !== value.frontier.turnId ||
          value.worker.lastStreamSequence !== value.frontier.lastStreamSequence || value.presentation?.publishedText !== value.worker.publishedText ||
          observedChatInputHash(String(value.presentation?.input), value.presentation?.inputReceipt?.nativeAudioInput) !== value.frontier.inputSha256 ||
          canonical(value.presentation?.actions) !== canonical(value.worker.actions)) throw new Error("Native execution manifest lost its checkpoint/presentation binding.");
      if (mini && (ultra || Object.hasOwn(value.binding, "basicSource") || Object.hasOwn(value.binding, "substrate") ||
          typeof value.binding.miniRuntimeSha256 !== "string" || !SHA.test(value.binding.miniRuntimeSha256))) {
        throw new Error("Mini execution lacks its own exact native source and runtime binding.");
      }
      for (const [name, descriptor] of Object.entries(record(value.files))) {
        if (!snapshotFile(name)) throw new Error("Unsafe native execution activity path.");
        await checkedPayload(filePath(`${directory}/${name}`), descriptor, name); expected.add(name);
        result.files.set(`${directory}/${name}`, filePath(`${directory}/${name}`));
      }
      validateExecutionTree(value.payload, value.files, ultra, mini);
      if (!ultra && value.frontier.phase === "native-chat-finalization-boundary") checkedOrdinaryFinalization(value);
      if (ultra) {
        const rng = executionMember(value.payload, "privateRngOwner"), state = record(value.neuralState);
        if (executionMember(value.payload, "globalRng") !== undefined || value.neuralFiles !== undefined || value.runtimeCompatibility !== undefined ||
            executionMember(rng, "format") !== "omni-ultra-private-execution-rng" || executionMember(rng, "version") !== 1 ||
            executionMember(rng, "brainId") !== brainId || executionMember(rng, "sampler") !== "typed-native-cursor" ||
            executionMember(rng, "host") !== "complete-native-parent" || state.format !== "omni-ultra-execution-neural-binding" ||
            state.version !== 1 || canonical(state.neural) !== canonical(value.binding.mutable) ||
            canonical(state.memory) !== canonical(value.binding.substrate) || state.parameterChecksum !== value.binding.coreSha256) {
          throw new Error("Ultra continuation lost its exact private RNG and native component bindings.");
        }
        ultraComponent(state.neural, "neural"); ultraComponent(state.memory, "memory");
        const seal = record(value.ultraRuntimeCompatibility), declaration = record(seal.declaration);
        if (Object.keys(seal).sort().join(",") !== "declaration,sha256" || declaration.format !== "omni-ultra-exact-activity-runtime" ||
            declaration.version !== 1 || !SHA.test(seal.sha256) || hash(canonical(declaration)) !== seal.sha256) throw new Error("Ultra execution implementation seal is invalid.");
      } else if (value.binding.basicSource !== undefined) {
        const rng = executionMember(value.payload, "privateRngOwner"), source = record(value.binding.basicSource);
        if (executionMember(value.payload, "globalRng") !== undefined ||
            executionMember(rng, "format") !== "omni-basic-private-execution-rng" || executionMember(rng, "version") !== 1 ||
            executionMember(rng, "brainId") !== brainId || executionMember(rng, "sampler") !== "typed-native-cursor" ||
            executionMember(rng, "host") !== "basic-native-domain" ||
            executionMember(rng, "stateGeneration") !== source.stateGeneration ||
            !SHA.test(String(executionMember(rng, "rngSha256")))) {
          throw new Error("Basic execution snapshot lacks its actual private RNG owners.");
        }
      } else {
        const rng = executionMember(value.payload, "globalRng"), cpuRng = record(executionMember(rng, "cpu"));
        const cpuDescriptor = record(value.files[cpuRng.file]);
        if (executionMember(rng, "device") !== value.backend || cpuRng.kind !== "tensor" || cpuDescriptor.device !== "cpu" ||
            cpuDescriptor.dtype !== "torch.uint8" || !Array.isArray(cpuDescriptor.shape) || cpuDescriptor.shape.length !== 1) {
          throw new Error("Execution snapshot lacks its exact global RNG frontier.");
        }
      }
      if (value.runtimeCompatibility !== undefined) {
        const seal = record(value.runtimeCompatibility), declaration = record(seal.declaration);
        if (Object.keys(seal).sort().join(",") !== "declaration,sha256" || declaration.format !== "omni-exact-runtime-compatibility" ||
            declaration.version !== 1 || declaration.backend !== value.backend || !SHA.test(String(seal.sha256)) || hash(canonical(declaration)) !== seal.sha256) {
          throw new Error("Execution runtime/kernel compatibility seal is invalid.");
        }
        const clock = executionMember(value.payload, "activityClock"), elapsed = executionMember(clock, "elapsed");
        if (executionMember(clock, "format") !== "omni-native-activity-clock" || executionMember(clock, "version") !== 1 ||
            executionMember(clock, "paused") !== true || typeof elapsed !== "number" ||
            !Number.isFinite(elapsed) || elapsed < 0) {
          throw new Error("Execution snapshot lacks its sealed paused activity clock.");
        }
      }
      const diagnostic = await jsonFile(filePath(`${directory}/diagnostic/manifest.json`));
      if (hash(diagnostic.text) !== value.journal?.manifestSha256 || diagnostic.value.bindingId !== value.bindingId ||
          value.journal.bindingId !== value.bindingId) throw new Error("Native execution diagnostic baseline binding changed.");
      const diagnosticNames = ultra ? ultraDiagnosticNames(diagnostic.value, value.bindingId) :
        Object.keys(record(diagnostic.value.files));
      if (ultra && !archiveFiles) {
        const pointer = ultraPointer(diagnostic.value.pointer), base = join(engine, directory, "diagnostic");
        for (const path of [base, join(base, "state"), join(base, "state", pointer.generation),
          join(base, "state", pointer.generation, "blobs")]) {
          const info = await lstat(path);
          if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Ultra diagnostic state traverses an unsafe directory.");
        }
      }
      if (!ultra && (diagnostic.value.format !== "omni-core-delta-resume-1" ||
          diagnosticNames.sort().join(",") !== "changed.sqlite,controls.safetensors")) throw new Error("Native execution diagnostic baseline binding changed.");
      for (const name of diagnosticNames) {
        const descriptor = diagnostic.value.files[name];
        await checkedPayload(filePath(`${directory}/diagnostic/${name}`), descriptor, name);
        result.files.set(`${directory}/diagnostic/${name}`, filePath(`${directory}/diagnostic/${name}`));
      }
      if (ultra) await checkedUltraDiagnosticStore(diagnostic.value, `${directory}/diagnostic`, filePath);
      result.files.set(`${directory}/diagnostic/manifest.json`, filePath(`${directory}/diagnostic/manifest.json`));
      const relative = `.execution/${entry.name}/${component.name}`;
      result.manifests.push({ name: relative, ...item }); result.files.set(relative, filePath(`${directory}/${component.name}`));
      expected.add(component.name); expected.add("diagnostic");
    }
    if (![...expected].some(name => name.startsWith("m-"))) throw new Error("Native execution directory has no committed manifest.");
    for (const component of await list(directory)) {
      if (!component.name.startsWith(".") && !expected.has(component.name)) throw new Error("Native execution contains an unmanifested payload.");
    }
  }
  if (archiveFiles && (archiveFiles.size !== result.files.size || [...archiveFiles.keys()].some(name => !result.files.has(name)))) {
    throw new Error("Native execution archive includes an unmanifested component.");
  }
  // A native child can be published into its parent Group before derived
  // active.json is repaired. The globally committed complete metadata is the
  // authority, exactly as Python ExecutionCheckpointStore.current(). Never
  // turn an unrelated plain JSON pointer into that authority.
  let selectedUltraMetadata: { text: string; value: Record<string, any> } | undefined;
  let selectedOrdinaryMetadata: { text: string; value: Record<string, any> } | undefined;
  let checkedMiniOrdinaryRoot = false;
  if (result.unselected.length || result.passive.length) {
    const ids = new Set([...result.unselected, ...result.passive].map(item => item.value.checkpointId));
    const passiveIds = new Set(result.passive.map(item => item.value.checkpointId));
    if (result.active && ids.has(result.active.checkpointId)) throw new Error(passiveIds.has(result.active.checkpointId)
      ? "Active execution contradicts passive history DATA." : "Active execution contradicts known-unselected evidence.");
    const metadataPath = options.metadataPath ?? join(engine, "brain.json");
    if (await exists(metadataPath)) {
      const metadata = (await jsonFile(metadataPath)).value;
      if (ids.has(metadata.native_execution?.checkpointId) || ids.has(metadata.ultra_execution?.checkpointId)) throw new Error(
        passiveIds.has(metadata.native_execution?.checkpointId) || passiveIds.has(metadata.ultra_execution?.checkpointId)
          ? "Root execution selector contradicts passive history DATA." : "Root execution selector contradicts known-unselected evidence.");
    }
  }
  if (result.manifests.some(({ value }) => (value.version === 2 && value.frontier.phase === "native-chat-finalization-boundary") ||
      miniVisibleRootCandidate(value))) {
    const selected = await jsonFile(options.metadataPath ?? join(engine, "brain.json"));
    if (selected.value.native_execution !== undefined) {
      const native = record(selected.value.native_execution), digest = hash(canonicalNativeJsonMember(selected.text, "native_execution"));
      const entry = result.manifests.find(item => item.name === `.execution/${native.checkpointId}/m-${digest}.json`);
      const miniVisible = miniVisibleRootCandidate(native);
      if (native.version !== 2 || native.brainId !== brainId ||
          (!miniVisible && native.frontier?.phase !== "native-chat-finalization-boundary") ||
          !entry || canonical(entry.value) !== canonical(native) || selected.value.config?.hardware_tier === "ultra-workstation") {
        throw new Error(miniVisible ? "Ordinary Mini Root lost its exact selected visible token cursor." :
          "Ordinary Root lost its exact selected finished capsule.");
      }
      if (miniVisible) {
        const metadata = selected.value, architecture = metadata.config?.native_architecture;
        const { lastStreamSequence, sampledTokens, publishedTokens } = native.frontier;
        if (metadata.brain_id !== brainId || architecture?.formatVersion !== 8 || architecture.architectureChoice !== "mini" ||
            !["single-pass", "selected-replay"].includes(native.phase) || native.backend !== "cpu" ||
            !native.runtimeCompatibility || record(executionMember(native.payload, "cursor")).kind !== "generation" ||
            [lastStreamSequence, sampledTokens, publishedTokens].some(count => !Number.isSafeInteger(count) || count < 0) ||
            publishedTokens > sampledTokens ||
            (metadata.fresh_attention_boundary?.epoch ?? 0) !== native.binding.attentionEpoch) {
          throw new Error("Ordinary visible Root needs its exact original Mini format-8 token frontier.");
        }
        if (native.status === "suspended") requireSelectedExecutionClock(native, metadata);
        // A derived terminal record must not bypass proof of its Root's
        // original MSS. Check the Root before considering derived DATA.
        await requireSelectedMiniExecution(engine, brainId, native, selected, options);
        checkedMiniOrdinaryRoot = true;
      }
      const original = { brainId, checkpointId: native.checkpointId, manifestSha256: digest };
      const derived = result.manifests.find(item => item.name === `.execution/${result.active?.checkpointId}/m-${result.active?.manifestSha256}.json`);
      // SAME source's terminal/worker DATA may advance. A completed/stopped
      // Root or an unrelated checkpoint cannot be revived by stale active.
      if (!(native.status === "suspended" && derived && derived.value.checkpointId === native.checkpointId && sameExecutionSource(native, derived.value))) result.active = original;
      result.ordinaryRoot = original;
      selectedOrdinaryMetadata = selected;
    }
  }
  if (result.manifests.some(item => item.value.version === 3)) {
    const selected = await jsonFile(options.metadataPath ?? join(engine, "brain.json"));
    const native = selected.value.ultra_execution;
    if (selected.value.config?.hardware_tier === "ultra-workstation" && native !== undefined) {
      const pointer = record(native), digest = hash(canonicalNativeJsonMember(selected.text, "ultra_execution"));
      const entry = result.manifests.find(item => item.name === `.execution/${pointer.checkpointId}/m-${digest}.json`);
      if (pointer.version !== 3 || pointer.ultraNative !== true || pointer.brainId !== brainId ||
          !entry || canonical(entry.value) !== canonical(pointer)) throw new Error("Ultra authoritative parent lost its exact selected execution capsule.");
      await checkedUltraExecutionState(engine, selected.value, record(pointer.neuralState), selected.text);
      result.active = { brainId, checkpointId: pointer.checkpointId, manifestSha256: digest };
      selectedUltraMetadata = selected;
    }
  }
  if (result.active && !result.files.has(`.execution/${result.active.checkpointId}/m-${result.active.manifestSha256}.json`)) throw new Error("Native execution active manifest is missing.");
  const active = result.manifests.find(item => item.name === `.execution/${result.active?.checkpointId}/m-${result.active?.manifestSha256}.json`);
  if (active?.value.status === "suspended") {
    const selectedMetadata = selectedUltraMetadata ?? selectedOrdinaryMetadata ?? await jsonFile(options.metadataPath ?? join(engine, "brain.json")), metadata = selectedMetadata.value;
    if (active.value.version === 2 && active.value.frontier.phase === "native-chat-finalization-boundary" &&
        (!selectedOrdinaryMetadata || !sameExecutionSource(record(metadata.native_execution), active.value))) throw new Error("Finished activity has no actual selected ordinary Root authority.");
    const binding = active.value.binding;
    const basic = binding.basicSource;
    const mini = binding.miniSource !== undefined;
    const miniSelected = Object.hasOwn(metadata, "mini_application_checkpoint") || metadata.config?.native_architecture?.formatVersion === 8;
    if (mini !== miniSelected) throw new Error("Suspended execution does not describe the selected Mini source family.");
    if (basic !== undefined) {
      const native = record(metadata.basicNativeDomain), source = record(basic), mutable = record(metadata.mutable_state);
      if (Object.keys(source).sort().join(",") !== "domainSha256,format,stateGeneration,version" ||
          source.format !== "omni-basic-native-mss-execution-binding" || source.version !== 1 ||
          native.format !== "omni-basic-native-domain-state" || native.version !== 1 || native.sourceId !== brainId ||
          source.stateGeneration !== mutable.activeGeneration || !SHA.test(String(source.domainSha256)) ||
          source.domainSha256 !== basicCatalogDataDigest(native) || Object.hasOwn(binding, "substrate") ||
          executionMember(executionMember(active.value.payload, "privateRngOwner"), "rngSha256") !== record(native.learningHead).rngSha256) {
        throw new Error("Basic execution does not describe its actual unified native MSS source.");
      }
    }
    if (metadata.brain_id !== brainId || canonical(metadata.mutable_state) !== canonical(binding.mutable) ||
        !mini && basic === undefined && canonical(metadata.substrate?.persistence) !== canonical(binding.substrate) ||
        (metadata.fresh_attention_boundary?.epoch ?? 0) !== binding.attentionEpoch) {
      throw new Error("Suspended execution does not describe the selected neural generation.");
    }
    requireSelectedExecutionClock(active.value, metadata);
    if (active.value.version === 3) {
      if (!selectedUltraMetadata) await checkedUltraExecutionState(engine, metadata, record(active.value.neuralState), selectedMetadata.text);
    } else if (mini) {
      if (!checkedMiniOrdinaryRoot) await requireSelectedMiniExecution(engine, brainId, active.value, selectedMetadata, options);
    } else {
      let basicPaths: Partial<Record<"core.safetensors" | "plasticity.safetensors", string>> = {};
      if (basic !== undefined) {
        const pointer = record(metadata.mutable_state), relative = pointer.generationManifest;
        if (!/^generations\/[a-f0-9]{64}\/manifest\.json$/.test(String(relative))) throw new Error("Basic execution has another selected MSS path.");
        const directory = options.basicStateDirectory ?? join(engine, "state"), generation = await jsonFile(join(directory, relative));
        if (hash(generation.text) !== pointer.generationManifestSha256 || generation.value.contentSha256 !== pointer.activeGeneration ||
            hash(canonicalNativeJsonMember(`{"body":${omitNativeJsonObjectMember(generation.text, "contentSha256")}}`, "body")) !== pointer.activeGeneration)
          throw new Error("Basic execution MSS manifest differs from its original selected Root.");
        for (const [role, name] of [["core", "core.safetensors"], ["plasticity", "plasticity.safetensors"]] as const) {
          const spec = record(record(generation.value.roles)[role]);
          if (!SHA.test(String(spec.sha256)) || spec.path !== `blobs/${spec.sha256}.safetensors` ||
              canonical(record(active.value.neuralFiles)[name]) !== canonical({ bytes: spec.bytes, sha256: spec.sha256 }))
            throw new Error("Basic capsule neural labels do not describe the exact selected MSS role bytes.");
          basicPaths[name] = join(directory, spec.path);
        }
        if (active.value.basicIdentityAssociation !== undefined) {
          await readBasicIdentityTransport(engine, metadata, generation.value, { resolvePath: path => join(directory, ...path.slice("state/".length).split("/")) });
          checkedBasicCursorAssociation(active.value, metadata);
        }
      }
      for (const [name, descriptor] of Object.entries(record(active.value.neuralFiles))) {
        if (!["core.safetensors", "plasticity.safetensors"].includes(name)) throw new Error("Unsafe execution neural checkpoint file.");
        await checkedPayload(options.neuralPaths?.[name as "core.safetensors" | "plasticity.safetensors"] ??
          basicPaths[name as "core.safetensors" | "plasticity.safetensors"] ?? join(engine, name), descriptor, name);
      }
      if (Object.keys(active.value.neuralFiles).sort().join(",") !== "core.safetensors,plasticity.safetensors") throw new Error("Suspended execution neural file seals are incomplete.");
    }
  }
  return result;
}

/** Identity-safe snapshot. The caller first copies the corresponding neural generation. */
export async function snapshotNativeExecution(sourceEngine: string, targetEngine: string,
  options: NativeExecutionSourceOptions & { sourceBrainId: string; targetBrainId?: string; checkDisk?: (bytes: number) => Promise<unknown>; signal?: AbortSignal;
    /** Private recovery staging may commit metadata only after copying its selected components. */
    targetMetadataPath?: string;
    /** Recovery staging must not keep a later checkpoint when the selected snapshot has none. */
    clearIfAbsent?: boolean }): Promise<Map<string, string>> {
  const targetId = options.targetBrainId ?? options.sourceBrainId;
  if (!ID.test(targetId)) throw new Error("Invalid native execution destination identity.");
  const source = await nativeExecutionFiles(sourceEngine, options.sourceBrainId, options);
  if (targetId !== options.sourceBrainId && source.manifests.some(item => item.value.version === 3)) {
    throw new Error("Ultra continuation identity changes require the complete native parent/owner rebind; a legacy cursor-only rename is unsupported.");
  }
  let basicSelected: { checkpointId: string; target: Record<string, any>; transport: Record<string, any> } | undefined;
  const selected = source.manifests.find(item => item.name === `.execution/${source.active?.checkpointId}/m-${source.active?.manifestSha256}.json`);
  if (targetId !== options.sourceBrainId && selected?.value.binding.miniSource !== undefined && selected.value.status === "suspended") {
    throw new Error("Mini identity changes cannot transfer an active continuation. Complete it or fork from the committed native state.");
  }
  const passiveHistory = new Map<string, { disposition: "completed" | "stopped" | "historical-not-selected"; terminal: CheckedManifest | undefined }>();
  const passiveFiles = new Map<string, { bytes: number; sha256: string }>();
  let sourceRoot: { text: string; value: Record<string, any> } | undefined, sourceActive: { text: string; value: Record<string, any> } | undefined;
  if (targetId !== options.sourceBrainId && source.manifests.some(item => item.value.frontier.phase === "native-chat-finalization-boundary")) {
    sourceRoot = await jsonFile(options.metadataPath ?? join(sourceEngine, "brain.json"));
    if (sourceRoot.value.brain_id !== options.sourceBrainId) throw new Error("Passive history lost its actual copied source Root.");
    const activeFile = source.files.get(".execution/active.json");
    if (activeFile !== undefined) sourceActive = await jsonFile(activeFile);
    const { connectedExecutionEntries } = await import("./connectedExecutionPortability");
    const pending = connectedExecutionEntries(sourceRoot.value).filter(entry => ["queued", "suspended"].includes(entry.status));
    const ids = new Set(source.manifests.filter(item => item.value.frontier.phase === "native-chat-finalization-boundary").map(item => String(item.value.checkpointId)));
    for (const id of ids) {
      const cohort = source.manifests.filter(item => item.value.checkpointId === id);
      if (cohort.some(item => item.value.version !== 2 || item.value.frontier.phase !== "native-chat-finalization-boundary") ||
          pending.some(entry => entry.parentId === options.sourceBrainId && (entry.sourceCheckpointId === id || entry.resumeCheckpointId === id)))
        throw new Error("Ordinary finalization still belongs to an unfinished or unknown Root queue participant.");
      const effective = selected?.value.checkpointId === id ? selected : undefined;
      if (effective?.value.status === "suspended") throw new Error("Unfinished selected ordinary finalization requires its authenticated original Source rebind; no history classification grants it.");
      const terminals = cohort.filter(item => ["completed", "stopped"].includes(item.value.status));
      const terminal = effective ?? terminals[0];
      if (terminal !== undefined && (terminals.some(item => item.value.status !== terminal.value.status || !sameExecutionSource(item.value, terminal.value)) ||
          cohort.some(item => !sameExecutionSource(item.value, terminal.value))))
        throw new Error("Ordinary history has an ambiguous original source/terminal disposition.");
      // Nonselected histories need no invented terminal success. Preserve
      // their original statuses verbatim, including old suspended aliases.
      passiveHistory.set(id, { disposition: terminal === undefined ? "historical-not-selected" : terminal.value.status, terminal });
      const expect = (relative: string, descriptor: { bytes: number; sha256: string }): void => {
        const old = passiveFiles.get(relative);
        if (old !== undefined && canonical(old) !== canonical(descriptor)) throw new Error("Passive history aliases changed their original immutable file closure.");
        passiveFiles.set(relative, descriptor);
      };
      for (const alias of cohort) {
        expect(alias.name, { bytes: Buffer.byteLength(alias.text), sha256: hash(alias.text) });
        for (const [name, raw] of Object.entries(record(alias.value.files))) {
          const descriptor = record(raw); expect(`.execution/${id}/${name}`, { bytes: descriptor.bytes, sha256: descriptor.sha256 });
        }
        const name = `.execution/${id}/diagnostic/manifest.json`, diagnostic = await jsonFile(source.files.get(name)!);
        if (hash(diagnostic.text) !== alias.value.journal.manifestSha256) throw new Error("Passive history changed its original diagnostic manifest before copying.");
        expect(name, { bytes: Buffer.byteLength(diagnostic.text), sha256: hash(diagnostic.text) });
        for (const [name, raw] of Object.entries(record(diagnostic.value.files))) {
          const descriptor = record(raw); expect(`.execution/${id}/diagnostic/${name}`, { bytes: descriptor.bytes, sha256: descriptor.sha256 });
        }
      }
    }
  }
  if (targetId !== options.sourceBrainId && selected?.value.binding.basicSource !== undefined && selected.value.status === "suspended") {
    if (selected.value.version !== 2 || selected.value.frontier.phase !== "native-text-token-boundary") throw new Error("Basic rekey supports only its actual selected pre-final token cursor.");
    const original = await jsonFile(options.metadataPath ?? join(sourceEngine, "brain.json"));
    const target = await jsonFile(options.targetMetadataPath ?? join(targetEngine, "brain.json"));
    const transport = record(target.value.basicIdentityTransport), link = record(transport.link), pointer = record(target.value.mutable_state);
    if (link.sourceId !== options.sourceBrainId || link.targetId !== targetId || hash(original.text) !== record(link.sourceRoot).sha256 ||
        canonical(link.sourceState) !== canonical(original.value.mutable_state) || canonical(link.targetState) !== canonical(pointer) ||
        canonical(selected.value.binding.mutable) !== canonical(original.value.mutable_state) ||
        selected.value.binding.basicSource.domainSha256 !== basicCatalogDataDigest(original.value.basicNativeDomain))
      throw new Error("Basic selected cursor differs from the actual copied source/target Root transport.");
    const generation = await jsonFile(join(targetEngine, "state", pointer.generationManifest));
    await readBasicIdentityTransport(targetEngine, target.value, generation.value, { signal: options.signal });
    // Worker-only m-versions of ONE original checkpoint share ONE actual
    // diagnostic journal. Associate that exact same-binding alias cohort,
    // never another checkpoint or a historical/different neural head.
    for (const alias of source.manifests.filter(item => item.value.checkpointId === selected.value.checkpointId)) {
      if (alias.value.version !== 2 || alias.value.frontier.phase !== "native-text-token-boundary" ||
          canonical(alias.value.binding) !== canonical(selected.value.binding))
        throw new Error("Basic selected checkpoint aliases do not share their exact original immutable neural binding.");
    }
    basicSelected = { checkpointId: selected.value.checkpointId, target: target.value, transport };
  }
  if (!source.files.size) {
    if (options.clearIfAbsent && await exists(join(targetEngine, ".execution"))) {
      const old = await lstat(join(targetEngine, ".execution"));
      if (!old.isDirectory() || old.isSymbolicLink()) throw new Error("Recovery execution staging is unsafe.");
      await rm(join(targetEngine, ".execution"), { recursive: true, force: true });
    }
    return new Map();
  }
  const targetRoot = join(targetEngine, ".execution"), staged = join(targetEngine, `.execution-copy-${randomUUID()}`), backup = join(targetEngine, `.execution-before-${randomUUID()}`);
  await mkdir(staged, { recursive: false, mode: 0o700 });
  let moved = false, published = false;
  let targetMetadataBefore: { path: string; text: string; projected: string } | undefined, targetMetadataAttempted = false;
  try {
    for (const [relative, path] of source.files) {
      options.signal?.throwIfAborted(); const bytes = (await lstat(path)).size;
      await options.checkDisk?.(bytes);
      const original = passiveFiles.get(relative);
      if (original !== undefined && bytes !== original.bytes) throw new Error("Passive history changed its original immutable file extent.");
      await copyMutableFileIsolated(path, join(staged, relative.slice(".execution/".length)), { expectedSha256: original?.sha256 ?? await streamFileSha256(path) });
    }
    if (targetId !== options.sourceBrainId) {
      const newManifestIds = new Map<string, string>();
      const rewrittenDiagnostics = new Map<string, string>();
      for (const marker of source.unselected) {
        const text = rewriteNativeJsonValues(marker.text, new Map([[JSON.stringify(["brainId"]), JSON.stringify(targetId)]]));
        // Mutable storage identity only; original request/source IDs and all
        // opaque failed bytes remain exact. This cannot create execution.
        await writeMutableFileIsolated(join(staged, marker.name.slice(".execution/".length)), Buffer.from(text));
      }
      for (const marker of source.passive) {
        const text = rewriteNativeJsonValues(marker.text, new Map([[JSON.stringify(["brainId"]), JSON.stringify(targetId)]]));
        await writeMutableFileIsolated(join(staged, marker.name.slice(".execution/".length)), Buffer.from(text));
      }
      for (const [id, history] of passiveHistory) {
        const directory = `.execution/${id}/`, files: Record<string, { bytes: number; sha256: string }> = {};
        for (const relative of source.files.keys()) if (relative.startsWith(directory)) {
          const descriptor = passiveFiles.get(relative);
          if (descriptor === undefined) throw new Error("Passive history has an unsealed original file.");
          files[relative.slice(directory.length)] = descriptor;
        }
        for (const [name, original] of [[PASSIVE_ROOT, sourceRoot!], ...(sourceActive === undefined ? [] : [[PASSIVE_ACTIVE, sourceActive] as const])] as const) {
          const bytes = Buffer.from(original.text), descriptor = { bytes: bytes.length, sha256: hash(bytes) };
          await options.checkDisk?.(bytes.length); await writeMutableFileIsolated(join(staged, id, name), bytes); files[name] = descriptor;
        }
        const marker = { format: PASSIVE_FORMAT, version: 1, brainId: targetId, checkpointId: id,
          origin: { brainId: options.sourceBrainId, disposition: history.disposition,
            terminalManifestSha256: history.terminal?.name.split("/m-").at(-1)?.slice(0, -5) ?? null,
            sourceRootSha256: hash(sourceRoot!.text), sourceActiveSha256: sourceActive === undefined ? null : hash(sourceActive.text) }, files };
        const encoded = Buffer.from(canonical(marker)); await options.checkDisk?.(encoded.length);
        await writeMutableFileIsolated(join(staged, id, PASSIVE_FILE), encoded);
      }
      for (const original of source.manifests) {
        const current = original.value, checkpointId = current.checkpointId as string;
        if (passiveHistory.has(checkpointId)) continue; // ALL original files stay byte-identical opaque history.
        const binding = { ...current.binding, brainId: targetId };
        if (basicSelected?.checkpointId === checkpointId) {
          binding.mutable = basicSelected.target.mutable_state;
          binding.basicSource = { ...current.binding.basicSource, stateGeneration: binding.mutable.activeGeneration,
            domainSha256: basicCatalogDataDigest(basicSelected.target.basicNativeDomain) };
        }
        const bindingId = hash(canonical(binding));
        const diagnosticPath = join(staged, checkpointId, "diagnostic", "manifest.json");
        let diagnosticSha = rewrittenDiagnostics.get(checkpointId);
        if (!diagnosticSha) {
          const diagnostic = await jsonFile(diagnosticPath);
          const text = rewriteNativeJsonValues(diagnostic.text, new Map([[JSON.stringify(["bindingId"]), JSON.stringify(bindingId)]]));
          await writeMutableFileIsolated(diagnosticPath, Buffer.from(text)); diagnosticSha = hash(text); rewrittenDiagnostics.set(checkpointId, diagnosticSha);
        }
        const { inbox, identities } = rekeyObservationInbox(current.worker.inbox, options.sourceBrainId, targetId);
        const edits = new Map<string, string>([
          [JSON.stringify(["brainId"]), JSON.stringify(targetId)],
          [JSON.stringify(["binding", "brainId"]), JSON.stringify(targetId)],
          [JSON.stringify(["bindingId"]), JSON.stringify(bindingId)],
          [JSON.stringify(["journal", "bindingId"]), JSON.stringify(bindingId)],
          [JSON.stringify(["journal", "manifestSha256"]), JSON.stringify(diagnosticSha)],
          [JSON.stringify(["worker", "brainId"]), JSON.stringify(targetId)],
          [JSON.stringify(["worker", "inbox"]), canonical(inbox)]
        ]);
        if (current.binding.basicSource !== undefined) {
          const marker = executionMember(current.payload, "privateRngOwner"), markerPath = encodedMemberPath(current.payload, ["payload"], "privateRngOwner");
          edits.set(JSON.stringify(encodedMemberPath(marker, markerPath, "brainId")), JSON.stringify(targetId));
          if (basicSelected?.checkpointId === checkpointId) {
            edits.set(JSON.stringify(["binding", "mutable"]), canonical(binding.mutable));
            edits.set(JSON.stringify(["binding", "basicSource"]), canonical(binding.basicSource));
            edits.set(JSON.stringify(encodedMemberPath(marker, markerPath, "stateGeneration")), JSON.stringify(binding.mutable.activeGeneration));
          }
        }
        encodedObservationEdits(current.payload, ["payload"], identities, edits);
        let text = rewriteNativeJsonValues(original.text, edits);
        if (basicSelected?.checkpointId === checkpointId) {
          const cursorPath = encodedMemberPath(current.payload, ["payload"], "cursor");
          for (const path of [["files"], ["frontier"], ["presentation"], ["worker", "actions"], cursorPath]) {
            if (canonicalNativeJsonMember(original.text, path) !== canonicalNativeJsonMember(text, path))
              throw new Error("Basic identity association changed original sampler/tensors/request/action DATA.");
          }
          const previous = current.basicIdentityAssociation === undefined ? [] : record(current.basicIdentityAssociation).links;
          if (!Array.isArray(previous)) throw new Error("Basic selected cursor lost its exact original identity history.");
          const association = { format: "omni-basic-cursor-identity-association", version: 1, links: [...previous, {
            sourceId: options.sourceBrainId, targetId, sourceManifestSha256: hash(original.text), sourceBindingId: current.bindingId,
            targetBindingId: bindingId, sourceStateGeneration: current.binding.mutable.activeGeneration,
            targetStateGeneration: binding.mutable.activeGeneration, transportSha256: hash(canonical(basicSelected.transport)) }] };
          if (current.basicIdentityAssociation === undefined) text = text.trimEnd().slice(0, -1) + `,"basicIdentityAssociation":${canonical(association)}}`;
          else text = rewriteNativeJsonValues(text, new Map([[JSON.stringify(["basicIdentityAssociation"]), canonical(association)]]));
          checkedBasicCursorAssociation(JSON.parse(text), basicSelected.target);
        }
        const nextSha = hash(text);
        const name = `m-${nextSha}.json`;
        await options.checkDisk?.(Buffer.byteLength(text));
        await writeMutableFileIsolated(join(staged, checkpointId, name), Buffer.from(text));
        await rm(join(staged, checkpointId, original.name.split("/").at(-1)!), { force: true });
        newManifestIds.set(original.name, nextSha);
      }
      if (source.active) {
        const id = source.active.checkpointId;
        if (passiveHistory.has(id)) await rm(join(staged, "active.json"), { force: true });
        else {
          const sha = newManifestIds.get(`.execution/${id}/m-${source.active.manifestSha256}.json`);
          if (!sha) throw new Error("Rekeyed execution lost its exact active pointer.");
          await writeMutableFileIsolated(join(staged, "active.json"), Buffer.from(canonical({ ...source.active, brainId: targetId, manifestSha256: sha })));
        }
      }
      if (await exists(join(staged, "unloaded.json"))) {
        await writeMutableFileIsolated(join(staged, "unloaded.json"), Buffer.from(canonical({ brainId: targetId, explicitLoadRequired: true })));
      }
      if (passiveHistory.size) {
        const path = options.targetMetadataPath ?? join(targetEngine, "brain.json"), target = await jsonFile(path);
        const selector = target.value.native_execution;
        if (selector !== undefined && passiveHistory.has(String(selector.checkpointId))) {
          if (path === (options.metadataPath ?? join(sourceEngine, "brain.json")) ||
              canonical(selector) !== canonical(sourceRoot!.value.native_execution)) throw new Error("Passive history cannot clear a foreign/unclassified target Root selector.");
          targetMetadataBefore = { path, text: target.text, projected: omitNativeJsonObjectMember(target.text, "native_execution") };
        }
      }
    }
    if (sourceRoot !== undefined) {
      if ((await jsonFile(options.metadataPath ?? join(sourceEngine, "brain.json"))).text !== sourceRoot.text ||
          sourceActive !== undefined && (await jsonFile(source.files.get(".execution/active.json")!)).text !== sourceActive.text)
        throw new Error("Passive classification lost its actual original Root/active disposition during copy admission.");
    }
    if (await exists(targetRoot)) { await rename(targetRoot, backup); moved = true; }
    await rename(staged, targetRoot); published = true;
    if (targetMetadataBefore !== undefined) {
      if ((await jsonFile(targetMetadataBefore.path)).text !== targetMetadataBefore.text) throw new Error("Copied target Root changed before passive selector projection.");
      await options.checkDisk?.(Buffer.byteLength(targetMetadataBefore.projected));
      if ((await jsonFile(targetMetadataBefore.path)).text !== targetMetadataBefore.text) throw new Error("Copied target Root changed during passive-selector disk admission.");
      targetMetadataAttempted = true; // Retain exact before/projected DATA before a possible lost write ACK.
      await writeMutableFileIsolated(targetMetadataBefore.path, Buffer.from(targetMetadataBefore.projected));
    }
    const copied = await nativeExecutionFiles(targetEngine, targetId, { metadataPath: options.targetMetadataPath });
    if (moved) await rm(backup, { recursive: true, force: true });
    return copied.files;
  } catch (error) {
    if (targetMetadataAttempted && targetMetadataBefore !== undefined) {
      const current = (await jsonFile(targetMetadataBefore.path)).text;
      if (current === targetMetadataBefore.projected) await writeMutableFileIsolated(targetMetadataBefore.path, Buffer.from(targetMetadataBefore.text));
      else if (current !== targetMetadataBefore.text) throw new Error("Passive-selector rollback retains an unknown/foreign target Root; no source or candidate evidence was removed.", { cause: error });
    }
    if (published) await rm(targetRoot, { recursive: true, force: true });
    if (moved) await rename(backup, targetRoot);
    throw error;
  } finally { await rm(staged, { recursive: true, force: true }); }
}
