import { createHash } from "node:crypto";
import { lstat, realpath } from "node:fs/promises";
import { join, resolve, relative, isAbsolute } from "node:path";
import { admitWholeBrainCatalogMemory, checkedUltraCatalogSourceBinding, readWholeBrainCatalogMetadata, wholeBrainCatalogBinding, wholeBrainCatalogCanonical, wholeBrainCatalogDigest, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";
import type { PersistedSubstrateOverview } from "../shared/types";
import type { NativeVoiceParameterEvidence } from "../shared/voiceRouting";
import { omitNativeJsonObjectMember } from "./nativeJsonValues";
import { ultraAsciiJson } from "../shared/ultraQualifiedIdentity";
import { validateConnectedCompleteHeader } from "./ultraConnectedCompleteHeader";

type Row = Record<string, unknown>;
const SHA = /^[a-f0-9]{64}$/;
const object = (value: unknown): Row => { if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid Ultra inspection metadata object."); return value as Row; };
const count = (value: unknown): number => { if (!Number.isSafeInteger(value) || Number(value) < 0) throw new Error("Invalid Ultra inspection count."); return Number(value); };
const same = (left: unknown, right: unknown): boolean => wholeBrainCatalogCanonical(left) === wholeBrainCatalogCanonical(right);
export interface UltraInspectionSourceProof {
  metadata: Row; metadataSha256: string; binding: Row; memoryManifest: Row; neuralManifest: Row; hostManifest: Row; hostBinding: Row;
  currentMemoryManifests: Readonly<Record<string, Row>>;
  totals: { neurons: number; assemblies: number; synapses: number };
}
const issuedSources = new WeakSet<UltraInspectionSourceProof>();
const retainedMetadata = new WeakMap<WholeBrainCatalogReadOptions, { bytes: number }>();
function retainedReadOptions(options: WholeBrainCatalogReadOptions): WholeBrainCatalogReadOptions {
  const retained = { bytes: 65536 };
  const scoped: WholeBrainCatalogReadOptions = { ...options, admit: async (bytes, purpose) => {
    // JSON dictionaries, canonical checks and scalar lookup inventories stay
    // resident while subsequent CURRENT sources are authenticated. Admit that
    // whole retained metadata lifetime, never a model's disk byte payload.
    await admitWholeBrainCatalogMemory(options, retained.bytes + bytes * 2, purpose);
  } };
  retainedMetadata.set(scoped, retained); return scoped;
}
function freezeSource<T>(value: T): T {
  if (value && typeof value === "object" && !Object.isFrozen(value)) {
    Object.values(value).forEach(freezeSource); Object.freeze(value);
  }
  return value;
}
/** Issued immutable snapshot at metadataSha256, not an everlasting live-file lease. */
export function requireIssuedUltraInspectionSource(value: unknown): UltraInspectionSourceProof {
  if (!value || typeof value !== "object" || !issuedSources.has(value as UltraInspectionSourceProof)) throw new Error("Ultra census requires an actual main-issued source snapshot.");
  return value as UltraInspectionSourceProof;
}

function field(node: unknown, key: string): unknown {
  if (!Array.isArray(node) || node.length !== 2 || node[0] !== "d" || !Array.isArray(node[1])) throw new Error("Invalid Store2 metadata dictionary.");
  let result: unknown; const seen = new Set<string>();
  for (const pair of node[1]) {
    if (!Array.isArray(pair) || pair.length !== 2 || typeof pair[0] !== "string" || seen.has(pair[0])) throw new Error("Duplicate or malformed Store2 metadata field.");
    seen.add(pair[0]); if (pair[0] === key) result = pair[1];
  }
  if (result === undefined) throw new Error(`Store2 source lacks ${key}.`);
  return result;
}
function scalar(node: unknown, tag: "s" | "i"): string | number {
  if (!Array.isArray(node) || node.length !== 2 || node[0] !== tag || typeof node[1] !== "string") throw new Error("Invalid Store2 scalar metadata.");
  if (tag === "s") return node[1];
  if (!/^(?:0|[1-9][0-9]*)$/.test(node[1])) throw new Error("Invalid Store2 nonnegative integer.");
  return count(Number(node[1]));
}
function jsonNode(node: unknown): unknown {
  if (!Array.isArray(node) || !node.length) throw new Error("Invalid Ultra selected JSON node.");
  if (node[0] === "n" && node.length === 1) return null;
  if (node.length !== 2) throw new Error("Invalid Ultra selected JSON fields.");
  const value = node[1];
  if (node[0] === "d") {
    if (!Array.isArray(value)) throw new Error("Invalid Ultra selected dictionary.");
    const result: Row = Object.create(null) as Row;
    for (const pair of value) { if (!Array.isArray(pair) || pair.length !== 2 || typeof pair[0] !== "string" || Object.hasOwn(result, pair[0])) throw new Error("Duplicate Ultra selected dictionary key."); result[pair[0]] = jsonNode(pair[1]); }
    return result;
  }
  if (["l", "t"].includes(node[0]) && Array.isArray(value)) return value.map(jsonNode);
  if (node[0] === "s" && typeof value === "string" || node[0] === "b" && typeof value === "boolean" || node[0] === "f" && typeof value === "number" && Number.isFinite(value)) return value;
  if (node[0] === "i") return scalar(node, "i");
  throw new Error("Ultra selected JSON metadata cannot contain byte sources.");
}
function keys(node: unknown): string[] {
  if (!Array.isArray(node) || node.length !== 2 || node[0] !== "d" || !Array.isArray(node[1])) throw new Error("Invalid Ultra neural source dictionary.");
  const result = node[1].map((pair: unknown) => { if (!Array.isArray(pair) || pair.length !== 2 || typeof pair[0] !== "string") throw new Error("Invalid Ultra neural source key."); return pair[0] as string; });
  if (new Set(result).size !== result.length) throw new Error("Duplicate Ultra neural source key.");
  return result.sort();
}
function sourceText(value: unknown, maximum = 4096): string {
  if (typeof value !== "string" || !value || value.includes("\0") || Buffer.byteLength(value) > maximum) throw new Error("Invalid qualified Ultra source identity.");
  return value;
}
function sourceSha(value: unknown): string { if (typeof value !== "string" || !SHA.test(value)) throw new Error("Invalid qualified Ultra source digest."); return value; }
function sourceList(node: unknown): unknown[] {
  if (!Array.isArray(node) || node.length !== 2 || !["l", "t"].includes(node[0]) || !Array.isArray(node[1])) throw new Error("Invalid qualified Ultra owner family.");
  return node[1];
}
/** Selected scalar metadata only: never decode byte leaves or instantiate owners. */
function validateNeuralInspectionTree(tree: unknown): void {
  const version = scalar(field(tree, "version"), "i");
  const base = ["format", "version", "ownerScope", "revision", "projections", "recurrences", "cortical", "activity", "views"];
  if (version !== 2 && version !== 3 || keys(tree).join(",") !== [...base, ...(version === 3 ? ["connectedOwnership"] : [])].sort().join(",")) throw new Error("Unsupported exact Ultra native neural metadata version.");
  sourceText(scalar(field(tree, "ownerScope"), "s")); count(scalar(field(tree, "revision"), "i"));
  if (version === 2) return;
  const descriptor = object(jsonNode(field(tree, "connectedOwnership")));
  if (descriptor.format !== "omni-ultra-connected-ownership" || descriptor.version !== 2 || Object.keys(descriptor).sort().join(",") !== "bridgeRegionId,components,format,sha256,version" || !Array.isArray(descriptor.components) || !descriptor.components.length) throw new Error("Invalid qualified Ultra connected ownership descriptor.");
  const { sha256: digest, ...body } = descriptor;
  // Sort object keys exactly like the source, then retain Python's ASCII escaping.
  if (sourceSha(digest) !== createHash("sha256").update(ultraAsciiJson(JSON.parse(wholeBrainCatalogCanonical(body)))).digest("hex")) throw new Error("Qualified Ultra ownership checksum differs.");
  const components = new Map<string, Row>();
  for (const value of descriptor.components) {
    const component = object(value), region = sourceText(component.regionId);
    if (Object.keys(component).sort().join(",") !== "completeSha256,nativeOwnerIds,parentIds,qualifiedOwnerAddresses,regionId,runtimeSha256" || components.has(region)) throw new Error("Invalid or duplicate qualified Ultra component.");
    sourceSha(component.completeSha256); sourceSha(component.runtimeSha256);
    for (const key of ["parentIds", "nativeOwnerIds"]) { if (!Array.isArray(component[key])) throw new Error("Invalid qualified Ultra component owner inventory."); (component[key] as unknown[]).forEach(value => sourceText(value)); }
    components.set(region, component);
  }
  if (!components.has(sourceText(descriptor.bridgeRegionId))) throw new Error("Qualified Ultra bridge is outside its actual descriptor.");
  const regionComponent = (region: string): string => {
    if (components.has(region)) return region;
    const path: unknown = JSON.parse(region);
    if (!Array.isArray(path) || path.length !== 2 || ultraAsciiJson(path) !== region || typeof path[0] !== "string" || !components.has(path[0])) throw new Error("Invalid nested Ultra component path.");
    sourceText(path[1]); return path[0];
  };
  const learnedAddresses = new Set<string>();
  for (const [region, component] of components) {
    const paths = component.qualifiedOwnerAddresses, originals = component.nativeOwnerIds as string[];
    if (!Array.isArray(paths) || paths.length !== originals.length) throw new Error("Qualified Ultra learned address inventory differs.");
    paths.forEach((path: unknown, index: number) => {
      if (!Array.isArray(path) || path.length !== 2 || sourceText(path[1]) !== originals[index] || regionComponent(sourceText(path[0])) !== region || learnedAddresses.has(ultraAsciiJson(path))) throw new Error("Qualified Ultra component learned address differs.");
      learnedAddresses.add(ultraAsciiJson(path));
    });
  }
  const seen = new Set<string>();
  for (const [family, inner] of [["projections", "owner_id"], ["recurrences", "ownerId"], ["cortical", "owner_id"], ["activity", null]] as const) {
    for (const entry of sourceList(field(tree, family))) {
      const identifier = sourceText(scalar(field(entry, "ownerId"), "s"), 65536);
      const address: unknown = JSON.parse(identifier);
      if (!Array.isArray(address) || address.length !== 2 || ultraAsciiJson(address) !== identifier || seen.has(identifier)) throw new Error("Noncanonical or duplicate qualified Ultra native address.");
      const region = sourceText(address[0]), original = sourceText(address[1]);
      regionComponent(region);
      if (inner && (scalar(field(field(entry, "state"), inner), "s") !== original || !learnedAddresses.has(identifier))) throw new Error("Qualified Ultra owner differs from its exact original component.");
      seen.add(identifier);
    }
  }
}
async function ownedJson(engine: string, path: string, expectedSha?: string, options: WholeBrainCatalogReadOptions = {}): Promise<{ value: Row; raw: Buffer }> {
  options.signal?.throwIfAborted();
  const root = await realpath(engine), source = join(root, ...path.split("/")), parent = await realpath(join(source, ".."));
  const owned = relative(root, parent);
  if (owned === ".." || owned.startsWith(`..${process.platform === "win32" ? "\\" : "/"}`) || isAbsolute(owned)) throw new Error("Ultra metadata escapes its owned engine.");
  // Reject a symlink at every selected component, including directories.
  let selected = root;
  for (const part of path.split("/")) {
    if (!part || part === "." || part === ".." || part.includes("\\")) throw new Error("Unsafe Ultra inspection metadata path.");
    selected = join(selected, part); if ((await lstat(selected)).isSymbolicLink()) throw new Error("Ultra source metadata traverses a symlink.");
  }
  const result = await readWholeBrainCatalogMetadata(source, options);
  if (await realpath(source) !== resolve(source) || expectedSha && createHash("sha256").update(result.raw).digest("hex") !== expectedSha) throw new Error("Ultra source metadata checksum/path differs.");
  const retained = retainedMetadata.get(options);
  if (retained) retained.bytes = count(retained.bytes + result.raw.length * 12 + 4096);
  return { value: object(result.value), raw: result.raw };
}

async function selectedManifest(engine: string, component: string, rawPointer: unknown, options: WholeBrainCatalogReadOptions, enginePrefix = ""): Promise<Row> {
  const pointer = object(rawPointer), prefix = `${enginePrefix ? enginePrefix + "/" : ""}ultra-state/${component}`;
  if (pointer.format !== "omni-ultra-state-pointer" || pointer.version !== 1 || typeof pointer.generation !== "string" || !/^gen-[a-f0-9]{32}$/.test(pointer.generation) || typeof pointer.manifestSha256 !== "string" || !SHA.test(pointer.manifestSha256)) throw new Error("Ultra parent pointer differs.");
  count(pointer.revision);
  const owner = (await ownedJson(engine, `${prefix}/OWNER.json`, undefined, options)).value;
  if (!same(owner, { format: "omni-ultra-state-owner", version: 1, owner: pointer.owner })) throw new Error("Ultra inspection child owner differs.");
  const marker = (await ownedJson(engine, `${prefix}/${pointer.generation}/generation.json`, undefined, options)).value;
  if (!same(marker, { format: "omni-ultra-state-generation", version: 1, owner: pointer.owner, generation: pointer.generation, revision: pointer.revision })) throw new Error("Ultra inspection child generation differs.");
  const manifest = (await ownedJson(engine, `${prefix}/${pointer.generation}/manifest.json`, String(pointer.manifestSha256), options)).value;
  if (manifest.format !== "omni-ultra-state" || manifest.version !== 1 || manifest.owner !== pointer.owner || manifest.generation !== pointer.generation || manifest.revision !== pointer.revision || !Array.isArray(manifest.blobs)) throw new Error("Ultra inspection child manifest differs.");
  count(manifest.nodeCount); count(manifest.payloadBytes);
  const seen = new Set<string>(); let total = 0;
  for (const value of manifest.blobs) {
    const blob = object(value);
    if (typeof blob.sha256 !== "string" || !SHA.test(blob.sha256) || seen.has(blob.sha256)) throw new Error("Invalid Ultra source blob inventory.");
    seen.add(blob.sha256); total = count(total + count(blob.size));
  }
  if (total !== manifest.payloadBytes) throw new Error("Ultra source payload byte inventory differs.");
  return manifest;
}
function scopePath(path: string[]): string { return path.slice(0, -1).reduceRight((value, parent) => ultraAsciiJson([parent, value]), path.at(-1)!); }
async function currentMemorySources(engine: string, metadata: Row, options: WholeBrainCatalogReadOptions): Promise<Row[]> {
  if (metadata.ultra_connected === undefined) return [];
  const result: Row[] = [], paths = new Set<string>(), scopes = new Set<string>();
  const walk = async (body: Row, prefix: string, path: string[], depth: number): Promise<void> => {
    if (depth > 128) throw new Error("CURRENT memory tree exceeds its explicit metadata depth.");
    if (body.ultra_connected === undefined) return;
    const header = validateConnectedCompleteHeader(body.ultra_connected, body);
    for (const record of header.parents) {
      const selected = `${prefix ? prefix + "/" : ""}${record.currentEnginePath}`;
      if (paths.has(selected)) throw new Error("Duplicate CURRENT memory engine."); paths.add(selected);
      const source = await ownedJson(engine, selected + "/brain.json", record.currentMetadataSha256, options), child = source.value;
      if (child.brain_id !== record.currentBrainId || !same(child.ultra_state, record.currentParent) ||
          createHash("sha256").update(omitNativeJsonObjectMember(source.raw.toString("utf8"), "ultra_state")).digest("hex") !== record.currentParent.metadataSha256) throw new Error("CURRENT memory differs from its actual child complete parent.");
      const identity = object(child.nativeIdentity), neural = object(child.mutable_state), memory = object(object(child.substrate).persistence);
      if (identity.format !== "omni-ultra-native-construction-identity" || identity.version !== 1 || typeof identity.constructionOwner !== "string" ||
          object(neural.pointer).owner !== "brain-ultra:" + createHash("sha256").update(identity.constructionOwner).digest("hex")) throw new Error("CURRENT memory lost its actual native construction namespace.");
      checkedUltraCatalogSourceBinding({ format: "omni-ultra-store2-catalog-binding", version: 1, neural: neural.pointer, memory: memory.pointer });
      const childPath = [...path, record.regionId];
      const nested = child.ultra_connected === undefined ? undefined : validateConnectedCompleteHeader(child.ultra_connected, child);
      const scope = scopePath(nested ? [...childPath, nested.ownership.bridgeRegionId] : childPath);
      if (scopes.has(scope)) throw new Error("Duplicate CURRENT memory region."); scopes.add(scope);
      result.push({ regionId: scope, enginePath: selected, brainId: child.brain_id, metadataSha256: record.currentMetadataSha256,
        parent: child.ultra_state, memory: memory.pointer });
      await walk(child, selected, childPath, depth + 1);
    }
  };
  await walk(metadata, "", [], 0); return result;
}

/** Metadata-only proof. Never call collectUltraStateFiles or read blob data on a home-page query. */
export async function readUltraInspectionSource(engine: string, expectedBrainId: string, metadataValue?: unknown,
  options: WholeBrainCatalogReadOptions = {}): Promise<UltraInspectionSourceProof> {
  options = retainedReadOptions(options);
  const before = await ownedJson(engine, "brain.json", undefined, options);
  const metadata = before.value;
  if (metadata.brain_id !== expectedBrainId || metadataValue !== undefined && !same(metadataValue, metadata)) throw new Error("Ultra source metadata changed or belongs to another brain.");
  const binding = wholeBrainCatalogBinding(metadata), native = checkedUltraCatalogSourceBinding(binding.nativeSource);
  const parent = object(metadata.ultra_state);
  if (parent.format !== "omni-ultra-complete-brain-state" || parent.version !== 1 || typeof parent.metadataSha256 !== "string" || !SHA.test(parent.metadataSha256) ||
      createHash("sha256").update(omitNativeJsonObjectMember(before.raw.toString("utf8"), "ultra_state")).digest("hex") !== parent.metadataSha256) throw new Error("Ultra overview lacks a complete authoritative parent metadata binding.");
  const catalog = object(metadata.whole_brain_catalog);
  if (catalog.format !== "omni-whole-brain-catalog" || catalog.version !== 1 || catalog.brainId !== expectedBrainId || !same(catalog.binding, binding) || catalog.bindingSha256 !== wholeBrainCatalogDigest(binding)) throw new Error("Ultra source lacks an exact native inspection binding.");
  const manifests: Record<string, Row> = {};
  for (const component of ["neural", "memory", "host"]) {
    const pointer = object(component === "host" ? parent.pointer : native[component]);
    if (component === "host" && pointer.owner !== "brain-ultra-complete:" + createHash("sha256").update(expectedBrainId).digest("hex")) throw new Error("Ultra parent scope differs from its actual brain.");
    manifests[component] = await selectedManifest(engine, component, pointer, options);
  }
  const memory = manifests.memory!, neural = manifests.neural!;
  const host = manifests.host!, hostBinding = object(jsonNode(field(host.tree, "binding")));
  const connected = metadata.ultra_connected === undefined ? undefined : validateConnectedCompleteHeader(metadata.ultra_connected, metadata);
  if (scalar(field(host.tree, "format"), "s") !== "omni-ultra-complete-brain-state" || scalar(field(host.tree, "version"), "i") !== (connected ? 2 : 1) ||
      scalar(field(host.tree, "brainId"), "s") !== expectedBrainId || !same(jsonNode(field(host.tree, "neural")), native.neural) || !same(jsonNode(field(host.tree, "memory")), native.memory) ||
      hostBinding.format !== "omni-ultra-ingestion-generation-binding" || hostBinding.version !== 1 || !same(hostBinding.neural, metadata.mutable_state) || !same(hostBinding.memory, object(metadata.substrate).persistence) || typeof hostBinding.parameterChecksum !== "string" || !SHA.test(hostBinding.parameterChecksum)) throw new Error("Ultra parent does not bind these exact learned child sources.");
  if (scalar(field(memory.tree, "format"), "s") !== "omni-ultra-neural-substrate" || scalar(field(memory.tree, "version"), "i") !== 2 || scalar(field(memory.tree, "owner"), "s") !== object(native.memory).owner || scalar(field(neural.tree, "format"), "s") !== "omni-ultra-native-neural-state") throw new Error("Ultra native inspection profile differs.");
  validateNeuralInspectionTree(neural.tree);
  if (connected && (scalar(field(neural.tree, "version"), "i") !== 3 || !same(jsonNode(field(neural.tree, "connectedOwnership")), connected.ownership) || !same(jsonNode(field(host.tree, "connected")), connected))) throw new Error("Complete connected parent differs from actual neural3 ownership/current components.");
  const counts = field(memory.tree, "counts");
  const totals = { neurons: Number(scalar(field(counts, "neurons"), "i")), assemblies: Number(scalar(field(counts, "assemblies"), "i")), synapses: Number(scalar(field(counts, "synapses"), "i")) };
  const component = object(object(metadata.substrate).persistence);
  if (!same(component.counts, totals)) throw new Error("Ultra source counts differ from actual child manifest.");
  const current = await currentMemorySources(engine, metadata, options), currentMemoryManifests: Record<string, Row> = {};
  if (connected && (native.version !== 2 || !same(native.currentMemories, current))) throw new Error("Catalog CURRENT memory sources differ from actual immutable child metadata.");
  const addresses = connected ? new Set(connected.ownership.components.flatMap(component => component.qualifiedOwnerAddresses.map(ultraAsciiJson))) : undefined;
  if (connected && !addresses!.has(ultraAsciiJson([connected.ownership.bridgeRegionId, object(native.memory).owner]))) throw new Error("Bridge memory is outside actual learned ownership.");
  for (const source of current) {
    const manifest = await selectedManifest(engine, "memory", source.memory, options, String(source.enginePath));
    if (scalar(field(manifest.tree, "format"), "s") !== "omni-ultra-neural-substrate" || scalar(field(manifest.tree, "version"), "i") !== 2 || scalar(field(manifest.tree, "owner"), "s") !== object(source.memory).owner ||
        !addresses!.has(ultraAsciiJson([source.regionId, object(source.memory).owner]))) throw new Error("Inherited memory2 differs from actual qualified learned owner.");
    const childCounts = field(manifest.tree, "counts");
    for (const key of ["neurons", "assemblies", "synapses"] as const) totals[key] = count(totals[key] + Number(scalar(field(childCounts, key), "i")));
    currentMemoryManifests["memory:" + wholeBrainCatalogDigest(source.regionId)] = manifest;
  }
  const after = await ownedJson(engine, "brain.json", undefined, options);
  if (!before.raw.equals(after.raw)) throw new Error("Ultra source changed during metadata inspection.");
  const proof = freezeSource({ metadata, metadataSha256: createHash("sha256").update(before.raw).digest("hex"), binding, memoryManifest: memory, neuralManifest: neural, hostManifest: host, hostBinding, currentMemoryManifests, totals });
  issuedSources.add(proof); return proof;
}

export async function readUltraSubstrateOverview(engine: string, brainId: string, metadata?: unknown): Promise<PersistedSubstrateOverview> {
  const proof = await readUltraInspectionSource(engine, brainId, metadata);
  const native = object(proof.binding.nativeSource);
  // One bridge Store does not stand in for the inherited CURRENT memories.
  // This is a source-snapshot revision, not an invented aggregate generation.
  const revision = native.version === 2 ? wholeBrainCatalogDigest(native) : String(proof.binding.substrateGeneration);
  return { brainId, revision, source: "validated-persisted-ultra-substrate", totals: proof.totals };
}

/** Existing voice threshold uses worker-measured totals, never advertised model size. */
export async function readUltraVoiceParameterEvidence(engine: string, brainId: string, metadata?: unknown): Promise<NativeVoiceParameterEvidence> {
  const proof = await readUltraInspectionSource(engine, brainId, metadata);
  const card = object(proof.metadata.runtime_card), workspace = object(card.workspace), accounting = object(card.parameterAccounting);
  const total = count(accounting.totalNeuralParameters), dense = count(accounting.mutableDenseParameters), vectors = count(accounting.substrateVectorParameters), sparse = count(accounting.dynamicSparseSynapses);
  if (workspace.brainId !== brainId || typeof workspace.queriedAt !== "string" || !Number.isFinite(Date.parse(workspace.queriedAt)) || count(accounting.substrateDynamicSparseSynapses) !== sparse || sparse !== proof.totals.synapses || dense + vectors + sparse !== total ||
      typeof accounting.countingRule !== "string" || !accounting.countingRule.trim() || accounting.countingRule.length > 512) throw new Error("Ultra committed native logical parameter accounting is unavailable or inconsistent.");
  const source = proof.hostBinding;
  return { source: "committed-native-parameter-accounting", totalNeuralParameters: total, countingRule: accounting.countingRule,
    metadataSha256: proof.metadataSha256, substrateGenerationSha256: String(proof.binding.substrateGeneration),
    mutableGenerationSha256: String(proof.binding.coreGeneration), parameterChecksum: String(source.parameterChecksum), measuredAt: workspace.queriedAt };
}
