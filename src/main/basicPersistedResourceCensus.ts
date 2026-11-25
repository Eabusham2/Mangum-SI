/** Selected Basic MSS RCC geometry: bounded metadata/headers, no neural payload scan or model. */
import { createHash } from "node:crypto";
import { constants } from "node:fs";
import type { BigIntStats } from "node:fs";
import { lstat, open, realpath } from "node:fs/promises";
import { dirname, isAbsolute, join, relative, resolve } from "node:path";
import { basicPackedOwnerPayload, validateBasicNativeArchitectureDescriptor, type BasicNativeArchitectureDescriptor } from "./basicNativeArchitecture";
import { basicSavedOwnerInventory, basicSavedRow as row, basicSavedInteger as integer, basicSavedFields as fields,
  type BasicSavedRow } from "./basicSavedLayoutInventory";
import { admitWholeBrainCatalogMemory, readWholeBrainCatalogMetadata, basicCatalogDataDigest, wholeBrainCatalogBinding,
  checkedBasicCatalogSourceBinding, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";
import { canonicalNativeJsonMember, omitNativeJsonObjectMember } from "./nativeJsonValues";
import { basicSizingInventory, basicTrainingReservationCosts } from "./basicSizingInventory";
import type { NewBasicArchitectureProfile } from "./omniArchitectureProfile";
import { readBasicIdentityTransport } from "./basicIdentityTransport";
import { validateBasicConnectedArchitectureDescriptor, type BasicConnectedArchitectureDescriptor } from "./basicConnectedArchitecture";
import { basicConnectedSavedInventory, requireBasicConnectedRetainedFields,
  basicConnectedForwardReserve, basicConnectedControlReserve, basicConnectedDerivedControlExtra,
  type BasicConnectedSavedResourceProfile } from "./basicConnectedSavedInventory";
import { connectedBasicContextGeometry, type NativeContextGeometry } from "./connectedResourceProfile";

const SHA = /^[a-f0-9]{64}$/;
const WIDTHS: Record<string, number> = { U8: 1, BOOL: 1, F32: 4, I64: 8 };
const DTYPES: Record<string, string> = { "torch.uint8": "U8", "torch.bool": "BOOL", "torch.float32": "F32", "torch.int64": "I64" };
const HOST = new Set(["state.liquid", "state.working_memory", "memory_lifecycle.afterimage_vectors",
  "state.starter_action_language_features", "state.starter_action_internal_features", "state.starter_action_targets"]);
const RNG = "state.basic_private_rng";
interface FileWitness { path: string; real: string; identity: string; bytes: number; rawSha256?: string }
interface Tensor { dtype: string; shape: number[]; bytes: number; start: number; end: number }
interface Proof { engine: string; metadata: BasicSavedRow; files: readonly FileWitness[]; options: WholeBrainCatalogReadOptions }
const issued = new WeakMap<BasicPersistedResourceCensus, Proof>();
export class BasicCensusSourceChangedError extends Error {}
const plus = (a: number, b: number) => integer(a + b, "byte sum");
const product = (values: readonly number[]) => values.reduce((a, b) => integer(a * b, "shape product"), 1);
const digest = (value: Uint8Array | string) => createHash("sha256").update(value).digest("hex");
const hash = (value: unknown, label: string): string => { if (typeof value !== "string" || !SHA.test(value)) throw new Error(`Basic saved ${label} hash differs.`); return value; };
const identity = (value: BigIntStats): string => [value.dev, value.ino, value.size, value.mtimeNs, value.ctimeNs].join(":");
const frozen = <T>(value: T): T => { if (value && typeof value === "object") { Object.values(value).forEach(frozen); Object.freeze(value); } return value; };

export interface BasicPersistedResourceCensus {
  readonly brainId: string; readonly metadataSha256: string; readonly stateGeneration: string;
  readonly descriptor: BasicNativeArchitectureDescriptor | BasicConnectedArchitectureDescriptor;
  readonly packedOwners: number; readonly logicalParameters: number; readonly packedCodeBytes: number;
  readonly tableParameters?: number; readonly workspacePayloadBytes: number;
  readonly sharedScaleBytes: number; readonly packedLearnedPayloadBytes: number;
  readonly maximumOwnerPayloadBytes: number; readonly maximumNativeBufferBytes: number;
  readonly nonweightTensorBytes: number; readonly selectedCheckpointBytes: number;
  readonly currentLayers: number; readonly expertCount: number; readonly currentWorkingMemoryItems: number;
  readonly bornWorkspaceLatents: number; readonly currentContextTokens: number; readonly minimumContextTokens: number;
  readonly routerBlocks: number; readonly memoryOwners: number; readonly growthOwners: number;
  readonly memoryTopologyBytes: number; readonly ownerReadWindowBytes: number; readonly ownerControlBytes: number;
  readonly fixedControlBytes: number; readonly forwardReserveBytes: number; readonly updateScratchBytes: number;
  readonly projectedLegacyMigrationBytes: 0; readonly payloadHashesVerified: false; readonly deviceFitVerified: false;
  readonly contextGeometry?: NativeContextGeometry;
}

async function ownedPath(engine: string, relativePath: string): Promise<string> {
  if (!relativePath || isAbsolute(relativePath) || relativePath.split(/[\\/]/).some(part => !part || part === "." || part === "..")) throw new Error("Basic MSS source path escapes its actual store.");
  const target = resolve(engine, relativePath), actual = await realpath(target), child = relative(await realpath(engine), actual);
  if (!child || child === ".." || child.startsWith(".." + (process.platform === "win32" ? "\\" : "/")) || isAbsolute(child)) throw new Error("Basic source escaped its retained engine.");
  const parts = relativePath.split(/[\\/]/); let parent = engine;
  for (const part of parts) { parent = join(parent, part); if ((await lstat(parent)).isSymbolicLink()) throw new Error("Basic MSS source cannot traverse a symbolic link."); }
  return target;
}

async function jsonSource(engine: string, path: string, options: WholeBrainCatalogReadOptions,
  expected?: { sha256: string; bytes?: number }): Promise<{ value: BasicSavedRow; raw: Buffer; witness: FileWitness }> {
  const target = await ownedPath(engine, path), before = await lstat(target, { bigint: true }), actual = await realpath(target);
  const loaded = await readWholeBrainCatalogMetadata(target, options,
    expected ? { sha256: expected.sha256, bytes: expected.bytes ?? integer(Number(before.size), "JSON bytes") } : undefined);
  if (identity(await lstat(target, { bigint: true })) !== identity(before) || await realpath(target) !== actual) throw new Error("Basic selected JSON changed across its admitted read.");
  return { value: row(loaded.value), raw: loaded.raw,
    witness: { path: target, real: actual, identity: identity(before), bytes: loaded.raw.length, rawSha256: digest(loaded.raw) } };
}

/** The selected hash identifies the role path; this RCC read does not authenticate its payload. */
export async function tensorHeaderSource(engine: string, specValue: unknown, options: WholeBrainCatalogReadOptions,
  expectedNames: ReadonlySet<string>, protocol: { brainId: string; role: "core" | "plasticity" | "optimizer"; optionalNames?: ReadonlySet<string>; sourceIds?: readonly string[];
    /** Actual extracted-entry path relative to engine; never Source/census authority. */ sourcePath?: string }):
Promise<{ tensors: Map<string, Tensor>; witness: FileWitness }> {
  const spec = row(specValue, "MSS role"), sha256 = hash(spec.sha256, "role"), bytes = integer(spec.bytes, "role bytes", 10);
  if (spec.path !== `blobs/${sha256}.safetensors`) throw new Error("Basic role path is not its selected immutable byte hash.");
  const allowedNames = new Set([...expectedNames, ...protocol.optionalNames ?? []]);
  const metadata = { format: "omni-mutable-state-blob", role: protocol.role, brain_id: protocol.brainId };
  // Actual atomic_save_tensors_bounded emits compact UTF-8 JSON with <=7
  // alignment bytes. Every closed Basic field has rank <=2 and safe-integer
  // dimensions/offsets; 256 bytes per field exceeds that fixed JSON geometry.
  // This is proportional to KNOWN names, never to learned payload/file size,
  // and applies even when Main has no optional admission callback.
  const maximumHeaderBytes = [...allowedNames].reduce((sum, name) => plus(sum,
    plus(Buffer.byteLength(JSON.stringify(name), "utf8"), 256)),
  plus(Math.max(...(protocol.sourceIds ?? [protocol.brainId]).map(brain_id => Buffer.byteLength(JSON.stringify({ __metadata__: { ...metadata, brain_id } }), "utf8"))), 7));
  const path = await ownedPath(engine, protocol.sourcePath ?? "state/" + spec.path), before = await lstat(path, { bigint: true }), actual = await realpath(path);
  if (!before.isFile() || before.size !== BigInt(bytes)) throw new Error("Basic selected role differs from its real file extent.");
  await admitWholeBrainCatalogMemory(options, 8192 + 8, "Basic role header custody");
  const input = await open(path, constants.O_RDONLY | (process.platform === "win32" ? 0 : constants.O_NOFOLLOW));
  try {
    if (identity(await input.stat({ bigint: true })) !== identity(before)) throw new Error("Basic role changed before its bounded read.");
    const prefix = Buffer.alloc(8);
    if ((await input.read(prefix, 0, 8, 0)).bytesRead !== 8) throw new Error("Basic tensor header is truncated.");
    const length = integer(Number(prefix.readBigUInt64LE()), "header bytes", 2);
    if (length > bytes - 8 || length > maximumHeaderBytes) throw new Error("Basic tensor header exceeds its actual selected role/closed field geometry.");
    await admitWholeBrainCatalogMemory(options, integer(length * 16 + 65536, "header parse reserve"), "Basic header geometry");
    if (identity(await input.stat({ bigint: true })) !== identity(before) || identity(await lstat(path, { bigint: true })) !== identity(before)) throw new Error("Basic role changed during header admission.");
    const encoded = Buffer.alloc(length); let offset = 0;
    while (offset < length) { options.signal?.throwIfAborted(); const n = (await input.read(encoded, offset, Math.min(65536, length - offset), 8 + offset)).bytesRead; if (!n) throw new Error("Basic header ended early."); offset += n; }
    const header = row(JSON.parse(encoded.toString("utf8")), "tensor header"), tensors = new Map<string, Tensor>();
    const actualMetadata = row(header.__metadata__, "role metadata");
    fields(actualMetadata, ["format", "role", "brain_id"], "role metadata");
    if (actualMetadata.format !== metadata.format || actualMetadata.role !== metadata.role ||
        typeof actualMetadata.brain_id !== "string" || !(protocol.sourceIds ?? [protocol.brainId]).includes(actualMetadata.brain_id)) throw new Error("Basic tensor header has another actual MSS role/source.");
    for (const [name, value] of Object.entries(header)) {
      if (name === "__metadata__") continue;
      if (!allowedNames.has(name)) throw new Error("Basic tensor header contains a field outside its known role geometry.");
      const item = row(value, "tensor extent"); fields(item, ["dtype", "shape", "data_offsets"], "tensor extent");
      if (typeof item.dtype !== "string" || WIDTHS[item.dtype] === undefined || !Array.isArray(item.shape) || item.shape.length > 2 || !Array.isArray(item.data_offsets) || item.data_offsets.length !== 2)
        throw new Error("Basic selected tensor has another physical dtype/shape protocol.");
      const shape = item.shape.map(n => integer(n, "tensor dimension")), start = integer(item.data_offsets[0], "tensor start"), end = integer(item.data_offsets[1], "tensor end");
      if (end < start || end > bytes - 8 - length || end - start !== integer(product(shape) * WIDTHS[item.dtype]!, "tensor bytes")) throw new Error("Basic physical tensor extents disagree with actual header bytes.");
      tensors.set(name, { dtype: item.dtype, shape, bytes: end - start, start: start + 8 + length, end: end + 8 + length });
    }
    const ordered = [...tensors.entries()].sort((a, b) => a[1].start - b[1].start || a[1].end - b[1].end);
    let cursor = 8 + length;
    for (const [_name, tensor] of ordered) { if (tensor.start !== cursor) throw new Error("Basic tensor role overlaps/omits selected payload bytes."); cursor = tensor.end; }
    if (cursor !== bytes) throw new Error("Basic role has undeclared trailing payload.");
    if ([...expectedNames].some(name => !tensors.has(name))) throw new Error("Basic selected tensor header omits declared canonical/control fields.");
    if (identity(await input.stat({ bigint: true })) !== identity(before) || identity(await lstat(path, { bigint: true })) !== identity(before) || await realpath(path) !== actual)
      throw new Error("Basic immutable role changed across planning callbacks.");
    return { tensors, witness: { path, real: actual, identity: identity(before), bytes } };
  } finally { await input.close(); }
}

function tensorRecords(raw: unknown): Map<string, { dtype: string; shape: number[]; bytes: number; sha256: string }> {
  if (!Array.isArray(raw)) throw new Error("Basic control/activity record is not ordered DATA.");
  const result = new Map<string, { dtype: string; shape: number[]; bytes: number; sha256: string }>(); let previous = "";
  for (const value of raw) {
    const item = row(value); fields(item, ["key", "dtype", "shape", "bytes", "sha256"], "control/activity");
    if (typeof item.key !== "string" || item.key <= previous || typeof item.dtype !== "string" || DTYPES[item.dtype] === undefined || !Array.isArray(item.shape)) throw new Error("Basic controls have duplicate/untyped source names.");
    const shape = item.shape.map(n => integer(n, "control dimension")), dtype = DTYPES[item.dtype]!;
    const bytes = integer(product(shape) * WIDTHS[dtype]!, "control bytes");
    if (item.bytes !== bytes) throw new Error("Basic control DATA miscounts actual bytes.");
    result.set(item.key, { dtype, shape, bytes, sha256: hash(item.sha256, "control") }); previous = item.key;
  }
  return result;
}

function validateNonweightClosure(descriptor: BasicNativeArchitectureDescriptor, domain: BasicSavedRow,
  controls: ReturnType<typeof tensorRecords>, activity: ReturnType<typeof tensorRecords>): void {
  const expected = descriptor.constructorPlan.nonweightBuffers.filter(value => value.persistent && !value.qualifiedName.startsWith("router."));
  if (controls.size !== expected.length) throw new Error("Basic saved core controls are not the exact nonlearned constructor field set.");
  const dynamic = new Set(["decoder.tool_route_head.route_keys", "decoder.tool_route_head.route_features", "decoder.tool_route_head.experience_event_keys",
    "decoder.action_argument_head.route_keys", "decoder.action_argument_head.grounded_route_updates"]);
  for (const spec of expected) {
    const actual = controls.get(spec.qualifiedName);
    if (!actual || actual.dtype !== spec.dtype || actual.shape.length !== spec.shape.length ||
        JSON.stringify(dynamic.has(spec.qualifiedName) ? actual.shape.slice(1) : actual.shape) !==
          JSON.stringify(dynamic.has(spec.qualifiedName) ? spec.shape.slice(1) : spec.shape)) throw new Error("Basic saved control changed its declared typed nonlearned geometry.");
  }
  for (const [left, right] of [["decoder.tool_route_head.route_keys", "decoder.tool_route_head.route_features"],
    ["decoder.action_argument_head.route_keys", "decoder.action_argument_head.grounded_route_updates"]])
    if (controls.get(left!)!.shape[0] !== controls.get(right!)!.shape[0]) throw new Error("Basic saved route key/value row frontiers disagree.");
  const n = descriptor.shape.routerNeurons, d = descriptor.shape.dModel, prefix = "state.basic_router_activity.router.";
  const required = new Map<string, { dtype: string; shape: readonly number[] }>([
    ...["population.membrane", "population.spike_count", "synapses.pre_trace", "synapses.post_trace"].map(name => [prefix + name, { dtype: "F32", shape: [n] }] as const),
    ...["synapses.plasticity_events", "synapses.decay_cycles", "active_prefix_neurons"].map(name => [prefix + name, { dtype: "I64", shape: [] }] as const),
    ["state.liquid", { dtype: "F32", shape: [1, d] }]
  ]);
  for (const [key, spec] of required) {
    const actual = activity.get(key);
    if (!actual || actual.dtype !== spec.dtype || JSON.stringify(actual.shape) !== JSON.stringify(spec.shape)) throw new Error("Basic saved activity omitted actual declared router/liquid state.");
  }
  const ends = activity.get(prefix + "region_ends");
  if (!ends || ends.dtype !== "I64" || ends.shape.length !== 1 || ends.shape[0]! < 1 || ends.shape[0]! > n) throw new Error("Basic saved router partition DATA has another physical frontier.");
  const topology = integer(row(domain.memory).topologyBytes, "memory topology");
  const allowed = new Set([...required.keys(), prefix + "region_ends"]);
  if (topology) {
    const actual = activity.get("basic.memory.structure");
    if (!actual || actual.dtype !== "U8" || JSON.stringify(actual.shape) !== JSON.stringify([topology])) throw new Error("Basic plain memory DATA has another actual extent.");
    allowed.add("basic.memory.structure");
  }
  const cell = `basic.${descriptor.shape.liquidMode}_activity.liquid.cell`, recurrent = activity.get(cell);
  if (recurrent) {
    if (recurrent.dtype !== "F32" || recurrent.shape.length !== 2 || recurrent.shape[0]! < 1 || recurrent.shape[1] !== d) throw new Error("Basic recurrent DATA cannot masquerade as learned float weights.");
    allowed.add(cell);
  }
  if ([...activity.keys()].some(key => !allowed.has(key))) throw new Error("Basic activity includes undeclared strength/plasticity/floating master state.");
}

// Reused by actual selected/extracted Basic6 FILE readers. These pure DATA
// checks do not issue a private census or neural Source.
export { tensorRecords as basicSavedTensorRecords, validateNonweightClosure as validateBasicSavedNonweightClosure };

export function requireIssuedBasicPersistedCensus(value: unknown): BasicPersistedResourceCensus {
  if (!value || typeof value !== "object" || !issued.has(value as BasicPersistedResourceCensus)) throw new Error("Basic RCC requires an actual privately issued saved-MSS census.");
  return value as BasicPersistedResourceCensus;
}

export async function assertBasicPersistedCensusCurrent(value: BasicPersistedResourceCensus): Promise<void> {
  const proof = issued.get(requireIssuedBasicPersistedCensus(value))!;
  const inspect = async (): Promise<void> => {
    for (const file of proof.files) {
      const current = await lstat(file.path, { bigint: true });
      if (!current.isFile() || current.isSymbolicLink() || identity(current) !== file.identity || await realpath(file.path) !== file.real)
        throw new Error("Basic selected Root/MSS immutable identity changed.");
    }
  };
  try {
    await inspect();
    await readWholeBrainCatalogMetadata(proof.files[0]!.path, proof.options,
      { bytes: proof.files[0]!.bytes, sha256: value.metadataSha256 });
    // The admitted JSON read itself may invoke a real Main callback. Recheck
    // ALL role identities after it, not just the root JSON it read.
    await inspect();
  } catch (error) {
    proof.options.signal?.throwIfAborted();
    throw new BasicCensusSourceChangedError(`Basic RCC source changed after its actual saved census: ${error instanceof Error ? error.message : String(error)}`);
  }
}

export async function readBasicPersistedResourceCensus(engineRoot: string, brainId: string,
  options: WholeBrainCatalogReadOptions = {}): Promise<BasicPersistedResourceCensus> {
  const engine = await realpath(engineRoot), metadata = await jsonSource(engine, "brain.json", options), data = metadata.value;
  if (row(row(data.config).native_architecture).formatVersion === 7)
    return readConnectedBasicPersistedCensus(engine, brainId, metadata, options);
  if (data.brain_id !== brainId || data.connected_regions !== undefined && data.connected_regions !== null ||
      data.connected_graph_states !== undefined && data.connected_graph_states !== null) throw new Error("Basic saved RCC needs its actual original solo-Root source.");
  const config = row(data.config), descriptor = validateBasicNativeArchitectureDescriptor(config.native_architecture);
  const domain = row(data.basicNativeDomain), pointer = row(data.mutable_state);
  fields(domain, ["format", "version", "sourceId", "constructor", "learningHead", "memory", "routerViews", "activity", "controls", ...(domain.growth === undefined ? [] : ["growth"])], "domain");
  if (domain.format !== "omni-basic-native-domain-state" || domain.version !== 1 || domain.sourceId !== brainId) throw new Error("Basic saved domain has another original source identity.");
  const binding = checkedBasicCatalogSourceBinding(wholeBrainCatalogBinding(data).basicSource);
  const stateGeneration = hash(pointer.activeGeneration, "selected generation");
  if (binding.sourceId !== brainId || binding.stateGeneration !== stateGeneration || binding.domainSha256 !== basicCatalogDataDigest(domain) ||
      pointer.format !== "omni-mutable-state" || pointer.formatVersion !== 1 || pointer.contentSha256 !== stateGeneration || pointer.generationManifest !== `generations/${stateGeneration}/manifest.json`)
    throw new Error("Basic RCC source is not its actual selected unified MSS generation.");
  const manifest = await jsonSource(engine, "state/" + pointer.generationManifest, options,
    { sha256: hash(pointer.generationManifestSha256, "generation manifest") });
  const generation = manifest.value, body = canonicalNativeJsonMember(`{"body":${omitNativeJsonObjectMember(manifest.raw.toString("utf8"), "contentSha256")}}`, "body");
  if (digest(body) !== stateGeneration || generation.contentSha256 !== stateGeneration || generation.format !== "omni-mutable-state" || generation.formatVersion !== 1 ||
      generation.brainId !== brainId || generation.safeTensorOnly !== true || generation.transactional !== true ||
      basicCatalogDataDigest(row(generation.metadata).basicNativeDomain) !== basicCatalogDataDigest(domain) ||
      basicCatalogDataDigest(row(generation.metadata).basicLearning) !== basicCatalogDataDigest(domain.learningHead) ||
      basicCatalogDataDigest(data.basicLearning) !== basicCatalogDataDigest(domain.learningHead)) throw new Error("Basic selected MSS manifest does not bind the original actual domain/head.");
  const inventory = basicSavedOwnerInventory(descriptor, domain), head = row(domain.learningHead), controls = tensorRecords(domain.controls), activity = tensorRecords(domain.activity);
  fields(head, ["format", "version", "sourceId", "sequence", "rngSha256", "owners"], "learning head");
  validateNonweightClosure(descriptor, domain, controls, activity);
  if (head.format !== "omni-basic-learning-head" || head.version !== 1 || head.sourceId !== brainId || !Array.isArray(head.owners) || head.owners.length !== inventory.owners.length)
    throw new Error("Basic saved head omits actual canonical owners.");
  integer(head.sequence, "learning sequence"); hash(head.rngSha256, "private RNG");
  const declarations = new Map(inventory.owners.map(value => [value.qualifiedName, value]));
  const expectedCore = new Map<string, { bytes: number; sha256: string }>();
  const seen = new Set<string>();
  for (const value of head.owners) {
    const item = row(value); fields(item, ["name", "epoch", "streams"], "canonical head owner"); integer(item.epoch, "owner epoch");
    if (typeof item.name !== "string" || seen.has(item.name) || !declarations.has(item.name)) throw new Error("Basic head contains a missing/aliased original owner.");
    seen.add(item.name); const declaration = declarations.get(item.name)!, layout = basicPackedOwnerPayload(declaration.rows, declaration.columns, declaration.bias), streams = row(item.streams);
    const lengths: Record<string, number> = { _basic_codes: layout.weights.codeBytes, _basic_scales_le: layout.weights.scaleBytes,
      ...(layout.biasStream ? { _basic_bias_codes: layout.biasStream.codeBytes, _basic_bias_scales_le: layout.biasStream.scaleBytes } : {}) };
    fields(streams, Object.keys(lengths), "canonical streams");
    for (const [name, bytes] of Object.entries(lengths)) expectedCore.set(item.name + "." + name, { bytes, sha256: hash(streams[name], "canonical stream") });
  }
  for (const [name, value] of controls) if (expectedCore.has(name)) throw new Error("Basic learned bytes alias nonweight controls."); else expectedCore.set(name, value);
  const roles = row(generation.roles); fields(roles, ["core", "plasticity", "optimizer"], "MSS roles");
  const identityProof = await readBasicIdentityTransport(engine, data, generation, options);
  const identityFiles: FileWitness[] = [];
  for (const [relative, path] of identityProof.files) {
    const info = await lstat(path, { bigint: true });
    await readWholeBrainCatalogMetadata(path, options, { bytes: Number(info.size), sha256: identityProof.fileHashes.get(relative)! });
    if (identity(await lstat(path, { bigint: true })) !== identity(info)) throw new Error("Basic identity provenance changed during its actual source admission.");
    identityFiles.push({ path, real: await realpath(path), identity: identity(info), bytes: Number(info.size) });
  }
  const core = await tensorHeaderSource(engine, roles.core, options, new Set(expectedCore.keys()), { brainId, role: "core", sourceIds: identityProof.roleSourceIds.core });
  if (core.tensors.size !== expectedCore.size) throw new Error("Basic core contains undeclared strengthened/mirror fields.");
  for (const [name, expected] of expectedCore) {
    const actual = core.tensors.get(name), control = controls.get(name);
    if (!actual || actual.dtype !== (control?.dtype ?? "U8") || actual.bytes !== expected.bytes ||
        JSON.stringify(actual.shape) !== JSON.stringify(control?.shape ?? [expected.bytes]))
      throw new Error("Basic codes/F16LE scales/control headers differ from actual plain extents (scales are U8 bytes).");
  }
  const plasticNames = new Set(activity.keys());
  plasticNames.add(RNG);
  const plastic = await tensorHeaderSource(engine, roles.plasticity, options, plasticNames, { brainId, role: "plasticity", optionalNames: HOST, sourceIds: identityProof.roleSourceIds.plasticity });
  const rng = plastic.tensors.get(RNG);
  if (!rng || rng.dtype !== "U8" || rng.shape.length !== 1 || rng.bytes < 1 || rng.bytes > 65536) throw new Error("Basic private RNG has another bounded actual extent.");
  for (const [name, actual] of plastic.tensors) {
    const expected = activity.get(name);
    if (name !== RNG && !expected && !HOST.has(name) || expected && (actual.dtype !== expected.dtype || JSON.stringify(actual.shape) !== JSON.stringify(expected.shape) || actual.bytes !== expected.bytes))
      throw new Error("Basic saved activity contains foreign plasticity/strength/master fields.");
    const width = name === "state.working_memory" || name === "memory_lifecycle.afterimage_vectors" ? descriptor.shape.vsaDimensions
      : name === "state.starter_action_language_features" || name === "state.starter_action_internal_features" ? descriptor.shape.dModel : undefined;
    if (width !== undefined && (actual.dtype !== "F32" || actual.shape.length !== 2 || actual.shape[1] !== width))
      throw new Error("Basic saved host activity cannot change its original actual vector/feature width.");
    if (name === "state.starter_action_targets" && (actual.dtype !== "I64" || actual.shape.length !== 1))
      throw new Error("Basic saved host targets have another typed nonlearned extent.");
  }
  const optimizer = await tensorHeaderSource(engine, roles.optimizer, options, new Set(), { brainId, role: "optimizer", sourceIds: identityProof.roleSourceIds.optimizer });
  const emptyOptimizer = { type: "dict", items: [[{ type: "scalar", value: "state" }, { type: "dict", items: [] }],
    [{ type: "scalar", value: "param_groups" }, { type: "list", items: [] }]] };
  if (optimizer.tensors.size !== 0 || basicCatalogDataDigest(generation.optimizerStructure) !== basicCatalogDataDigest(emptyOptimizer)) throw new Error("Basic cannot plan a resident floating learned optimizer/master.");
  const currentWorkingMemoryItems = integer(config.working_memory_slots, "current working capacity", 1), currentContextTokens = integer(config.max_seq_len, "current context", 8);
  const immutable: Record<string, keyof typeof descriptor.shape> = { d_model: "dModel", idea_dim: "dModel", d_ff: "feedForward", n_heads: "nHeads",
    vsa_dim: "vsaDimensions", router_neurons: "routerNeurons", modality_channels: "modalityChannels", image_size: "imageSize",
    audio_samples: "audioSamples", video_frames: "videoFrames", vocab_size: "vocabSize", liquid_mode: "liquidMode" };
  if (config.n_layers !== inventory.currentLayers || data.expert_count !== inventory.expertCount ||
      Object.entries(immutable).some(([key, name]) => config[key] !== descriptor.shape[name]) ||
      config.liquid_steps !== descriptor.shape.liquidSteps || config.seed !== descriptor.constructorPlan.nonModuleLearnedMemory.seed)
    throw new Error("Basic current config disagrees with its actual saved immutable birth + appended topology.");
  const nonweightTensorBytes = [...controls.values(), ...plastic.tensors.values()].reduce((sum, value) => plus(sum, value.bytes), 0);
  let forwardReserveBytes = 65536;
  for (const value of inventory.owners) {
    forwardReserveBytes = Math.max(forwardReserveBytes, integer(64 * value.columns + 32 * value.rows + 65536, "native activity reserve"));
  }
  const birth = descriptor.constructorPlan.scratch;
  let growthControlBytes = 0;
  if (domain.growth !== undefined) for (const value of row(domain.growth).entries as unknown[]) {
    const entry = row(value), count = integer(entry.count, "growth count", 1), addedOwners = entry.kind === "nap-expert" ? 3 : entry.kind === "expert" ? 4 : count * 6;
    growthControlBytes = plus(growthControlBytes, integer(65536 + 4096 * addedOwners + 32 * descriptor.shape.dModel
      + (entry.kind === "depth" ? count * 4 * descriptor.shape.dModel / descriptor.shape.nHeads / 2 : 0), "retained constructor control"));
  }
  const memoryTopologyBytes = integer(row(domain.memory).topologyBytes, "plain memory DATA");
  const originalActivity = basicSizingInventory(descriptor.shape, descriptor.constructorPlan.nonModuleLearnedMemory.seed).forwardReserveBytes;
  const counterNames = new Set(["decoder.tool_route_head.training_steps", "decoder.tool_route_head.internal_training_steps",
    "decoder.tool_route_head.experience_updates", "decoder.action_argument_head.training_steps",
    "decoder.action_argument_head.grounded_steps", "decoder.action_argument_head.grounded_route_updates"]);
  const rootActivityBytes = [...activity.values()].reduce((sum, value) => plus(sum, value.bytes), memoryTopologyBytes)
    + [...controls.entries()].filter(([name]) => counterNames.has(name)).reduce((sum, [_name, value]) => plus(sum, value.bytes), 0);
  const hostTensorBytes = [...plastic.tensors.entries()].filter(([name]) => HOST.has(name))
    .reduce((sum, [_name, value]) => plus(sum, value.bytes), 0);
  const trainingReservations = basicTrainingReservationCosts(inventory.owners,
    integer(rootActivityBytes, "Root activity beforeimage"), hostTensorBytes);
  const result: BasicPersistedResourceCensus = frozen({ brainId, metadataSha256: metadata.witness.rawSha256!, stateGeneration, descriptor,
    packedOwners: inventory.owners.length, logicalParameters: inventory.logicalParameters, tableParameters: inventory.tableParameters,
    workspacePayloadBytes: inventory.workspacePayloadBytes, packedCodeBytes: inventory.codeBytes,
    sharedScaleBytes: inventory.scaleBytes, packedLearnedPayloadBytes: inventory.payloadBytes, maximumOwnerPayloadBytes: inventory.maximumOwnerBytes,
    maximumNativeBufferBytes: Math.max(inventory.maximumBufferBytes, ...[...controls.values(), ...plastic.tensors.values()].map(x => x.bytes)),
    nonweightTensorBytes, selectedCheckpointBytes: plus(plus(core.witness.bytes, plastic.witness.bytes), optimizer.witness.bytes),
    currentLayers: inventory.currentLayers, expertCount: inventory.expertCount, currentWorkingMemoryItems, bornWorkspaceLatents: descriptor.shape.workspaceLatents,
    currentContextTokens, minimumContextTokens: Math.max(integer(row(data.current_context ?? {}).tokenCount ?? 0, "retained context use"),
      Array.isArray(data.recent_token_context) ? data.recent_token_context.length : 0),
    routerBlocks: inventory.routerBlocks, memoryOwners: inventory.memoryOwners, growthOwners: inventory.growthOwners,
    memoryTopologyBytes, ownerReadWindowBytes: integer(inventory.owners.length * 65536, "read windows"),
    ownerControlBytes: integer(inventory.owners.length * 65536 + birth.domainBaseControlReservationBytes + birth.nonweightConstructorReservationBytes + birth.nonModuleMemoryControlReservationBytes
      + growthControlBytes + (memoryTopologyBytes ? 3 * memoryTopologyBytes + 4096 : 0), "native source/control custody"), fixedControlBytes: nonweightTensorBytes,
    forwardReserveBytes: Math.max(forwardReserveBytes, originalActivity), updateScratchBytes: trainingReservations.prospectiveTrainingScratchBytes,
    projectedLegacyMigrationBytes: 0, payloadHashesVerified: false, deviceFitVerified: false });
  issued.set(result, { engine, metadata: data, files: [metadata.witness, manifest.witness, core.witness, plastic.witness, optimizer.witness, ...identityFiles], options });
  await assertBasicPersistedCensusCurrent(result);
  return result;
}

async function readConnectedBasicPersistedCensus(engine: string, brainId: string,
  metadata: Awaited<ReturnType<typeof jsonSource>>, options: WholeBrainCatalogReadOptions): Promise<BasicPersistedResourceCensus> {
  const data = metadata.value, config = row(data.config), descriptor = validateBasicConnectedArchitectureDescriptor(config.native_architecture);
  if (data.brain_id !== brainId || data.connected_regions === undefined || data.connected_graph_states !== undefined && data.connected_graph_states !== null)
    throw new Error("Connected Basic RCC needs its actual retained Root/connected descriptor.");
  const inventory = basicConnectedSavedInventory(descriptor, data.basicNativeDomain, data.connected_layout), domain = inventory.domain, pointer = row(data.mutable_state);
  const binding = checkedBasicCatalogSourceBinding(wholeBrainCatalogBinding(data).basicSource), stateGeneration = hash(pointer.activeGeneration, "selected generation");
  if (domain.sourceId !== brainId || binding.sourceId !== brainId || binding.stateGeneration !== stateGeneration
    || binding.domainSha256 !== basicCatalogDataDigest(domain) || pointer.format !== "omni-mutable-state" || pointer.formatVersion !== 1
    || pointer.contentSha256 !== stateGeneration || pointer.generationManifest !== `generations/${stateGeneration}/manifest.json`)
    throw new Error("Connected Basic census is not the actual selected unified MSS source.");
  const manifest = await jsonSource(engine, "state/" + pointer.generationManifest, options,
    { sha256: hash(pointer.generationManifestSha256, "generation manifest") });
  const generation = manifest.value, body = canonicalNativeJsonMember(`{"body":${omitNativeJsonObjectMember(manifest.raw.toString("utf8"), "contentSha256")}}`, "body");
  if (digest(body) !== stateGeneration || generation.contentSha256 !== stateGeneration || generation.format !== "omni-mutable-state"
    || generation.formatVersion !== 1 || generation.brainId !== brainId || generation.safeTensorOnly !== true || generation.transactional !== true
    || basicCatalogDataDigest(row(generation.metadata).basicNativeDomain) !== basicCatalogDataDigest(domain)
    || basicCatalogDataDigest(row(generation.metadata).basicLearning) !== basicCatalogDataDigest(domain.learningHead)
    || basicCatalogDataDigest(data.basicLearning) !== basicCatalogDataDigest(domain.learningHead)
    || basicCatalogDataDigest(row(generation.metadata).basicBirth) !== basicCatalogDataDigest(data.basicBirth))
    throw new Error("Connected Basic Root/MSS head, birth or domain DATA changed.");
  const roles = row(generation.roles); fields(roles, ["core", "plasticity", "optimizer"], "MSS roles");
  const identityProof = await readBasicIdentityTransport(engine, data, generation, options), identityFiles: FileWitness[] = [];
  for (const [relative, path] of identityProof.files) {
    const info = await lstat(path, { bigint: true });
    await readWholeBrainCatalogMetadata(path, options, { bytes: Number(info.size), sha256: identityProof.fileHashes.get(relative)! });
    if (identity(await lstat(path, { bigint: true })) !== identity(info)) throw new Error("Connected Basic identity source changed during admission.");
    identityFiles.push({ path, real: await realpath(path), identity: identity(info), bytes: Number(info.size) });
  }
  const expectedCore = new Map<string, { bytes: number }>(inventory.streams);
  for (const [name, value] of inventory.controls) expectedCore.set(name, value);
  const core = await tensorHeaderSource(engine, roles.core, options, new Set(expectedCore.keys()), { brainId, role: "core", sourceIds: identityProof.roleSourceIds.core });
  if (core.tensors.size !== expectedCore.size) throw new Error("Connected Basic core has undeclared learned/master fields.");
  for (const [name, expected] of expectedCore) {
    const actual = core.tensors.get(name), control = inventory.controls.get(name);
    if (!actual || actual.dtype !== (control?.dtype ?? "U8") || actual.bytes !== expected.bytes
      || JSON.stringify(actual.shape) !== JSON.stringify(control?.shape ?? [expected.bytes]))
      throw new Error("Connected Basic canonical codes/F16LE-scale/control headers disagree with their actual extents.");
  }
  const expectedPlastic = new Map<string, { dtype: string; shape: number[]; bytes: number }>(inventory.activity);
  for (const stream of inventory.rng.values()) {
    if (expectedPlastic.has(stream.key)) throw new Error("Connected Basic RNG/activity namespaces alias.");
    expectedPlastic.set(stream.key, { dtype: "U8", shape: [stream.bytes], bytes: stream.bytes });
  }
  const plastic = await tensorHeaderSource(engine, roles.plasticity, options, new Set(expectedPlastic.keys()),
    { brainId, role: "plasticity", optionalNames: HOST, sourceIds: identityProof.roleSourceIds.plasticity });
  for (const [name, actual] of plastic.tensors) {
    const expected = expectedPlastic.get(name);
    if (!expected && !HOST.has(name) || expected && (actual.dtype !== expected.dtype || actual.bytes !== expected.bytes
      || JSON.stringify(actual.shape) !== JSON.stringify(expected.shape))) throw new Error("Connected Basic activity/RNG headers contain foreign or mismatched state.");
    const width = name === "state.working_memory" || name === "memory_lifecycle.afterimage_vectors" ? descriptor.shape.vsaDimensions
      : name === "state.starter_action_language_features" || name === "state.starter_action_internal_features" ? descriptor.shape.dModel : undefined;
    if (width !== undefined && (actual.dtype !== "F32" || actual.shape.length !== 2 || actual.shape[1] !== width))
      throw new Error("Connected Basic host vectors changed their actual source coordinate width.");
    if (name === "state.starter_action_targets" && (actual.dtype !== "I64" || actual.shape.length !== 1))
      throw new Error("Connected Basic host action targets have another physical extent.");
  }
  const optimizer = await tensorHeaderSource(engine, roles.optimizer, options, new Set(),
    { brainId, role: "optimizer", sourceIds: identityProof.roleSourceIds.optimizer });
  const emptyOptimizer = { type: "dict", items: [[{ type: "scalar", value: "state" }, { type: "dict", items: [] }],
    [{ type: "scalar", value: "param_groups" }, { type: "list", items: [] }]] };
  if (optimizer.tensors.size || basicCatalogDataDigest(generation.optimizerStructure) !== basicCatalogDataDigest(emptyOptimizer))
    throw new Error("Connected Basic cannot use a floating learned master/optimizer fallback.");

  // Parent metadata is read through the SAME admitted source path used by the
  // geometry walk. Hold every resulting FILE witness through later RCC calls.
  const parentFiles: FileWitness[] = [], parents = new Map<string, BasicSavedRow>();
  const contextGeometry = await connectedBasicContextGeometry(engine, data, core.tensors, { ...options, rootMetadataBytes: metadata.raw,
    readMetadata: async path => {
      // The existing retained layout admits parents beneath connected-inputs
      // or the owning brain directory. The shared geometry walker resolves
      // that boundary first; this read independently rejects symlink/escape.
      const boundary = dirname(engine), source = await jsonSource(boundary, relative(boundary, path), options);
      parentFiles.push(source.witness); parents.set(source.witness.rawSha256!, source.value);
      return { value: source.value, raw: source.raw };
    } });
  for (const source of descriptor.regions) {
    const parent = parents.get(source.metadataSha256);
    if (!parent || basicCatalogDataDigest(parent.basicNativeDomain) !== source.domainSha256
      || basicCatalogDataDigest(parent.basicBirth) !== source.birthSha256
      || basicCatalogDataDigest(row(parent.basicNativeDomain).constructor) !== source.constructorSha256
      || row(parent.mutable_state).activeGeneration !== source.stateGeneration
      || row(parent.mutable_state).generationManifestSha256 !== source.generationManifestSha256)
      throw new Error("Connected Basic retained metadata differs from the exact original descriptor7 parent binding.");
  }
  requireBasicConnectedRetainedFields(inventory, parents);
  const immutable: Record<string, keyof typeof descriptor.shape> = { d_model: "dModel", idea_dim: "dModel", vsa_dim: "vsaDimensions",
    router_neurons: "routerNeurons", modality_channels: "modalityChannels", image_size: "imageSize", audio_samples: "audioSamples",
    video_frames: "videoFrames", vocab_size: "vocabSize", liquid_mode: "liquidMode", liquid_steps: "liquidSteps", seed: "seed" };
  if (Object.entries(immutable).some(([key, name]) => config[key] !== descriptor.shape[name]))
    throw new Error("Connected Basic saved config changed its immutable actual root coordinate/encoding recipe.");
  const currentWorkingMemoryItems = integer(config.working_memory_slots, "current working capacity", 1), currentContextTokens = integer(config.max_seq_len, "current context", 8);
  const nonweightTensorBytes = [...inventory.controls.values(), ...plastic.tensors.values()].reduce((sum, value) => plus(sum, value.bytes), 0);
  const rootActivityBytes = [...inventory.activity.values(), ...inventory.controls.values()].reduce((sum, value) => plus(sum, value.bytes), inventory.memoryTopologyBytes);
  const hostTensorBytes = [...plastic.tensors.entries()].filter(([name]) => HOST.has(name)).reduce((sum, [_name, value]) => plus(sum, value.bytes), 0);
  const training = basicTrainingReservationCosts(inventory.owners, rootActivityBytes, hostTensorBytes);
  const retainedLeaves = [...parents.values()].filter(value => row(row(value.config).native_architecture).formatVersion === 6)
    .map(value => validateBasicNativeArchitectureDescriptor(row(value.config).native_architecture).shape);
  const retainedCells = [...parents.values()].filter(value => row(row(value.config).native_architecture).formatVersion === 7)
    .map(value => validateBasicConnectedArchitectureDescriptor(row(value.config).native_architecture).shape);
  const forwardReserveBytes = Math.max(contextGeometry.connectedActivityBytes,
    basicConnectedForwardReserve(descriptor.shape, retainedLeaves, inventory.owners, retainedCells));
  const joinedHeads: { prefix: string; regions: number }[] = [];
  const visitJoinedHeads = (saved: BasicSavedRow, prefix: string): void => {
    const connected = row(saved.connected_regions);
    if (!Array.isArray(connected.regions)) throw new Error("Basic7 auxiliary controls omitted their actual connected region frontier.");
    joinedHeads.push({ prefix, regions: connected.regions.length });
    for (const [index, value] of connected.regions.entries()) {
      const region = row(value), parent = parents.get(hash(region.metadataSha256, "retained metadata"));
      if (!parent) throw new Error("Basic7 auxiliary controls lost their admitted parent metadata witness.");
      if (row(row(parent.config).native_architecture).formatVersion === 7) visitJoinedHeads(parent, `${prefix}.regions.${index}.decoder`);
    }
  };
  visitJoinedHeads(data, "decoder");
  const actualNonweightBytes = [...inventory.controls.values(), ...inventory.activity.values()].reduce((sum, value) => plus(sum, value.bytes), 0);
  const sourceNonweightBytes = plus(actualNonweightBytes, basicConnectedDerivedControlExtra(inventory.controls, joinedHeads));
  const bankBytes = [...inventory.rng.values()].reduce((sum, value) => plus(sum, value.bytes), 0);
  const { ownerControlBytes } = basicConnectedControlReserve(inventory.owners, sourceNonweightBytes, bankBytes,
    [...inventory.memoryStructures.values()]);
  const result: BasicPersistedResourceCensus = frozen({ brainId, metadataSha256: metadata.witness.rawSha256!, stateGeneration, descriptor,
    packedOwners: inventory.owners.length, logicalParameters: inventory.logicalParameters, workspacePayloadBytes: inventory.workspacePayloadBytes,
    packedCodeBytes: inventory.codeBytes, sharedScaleBytes: inventory.scaleBytes, packedLearnedPayloadBytes: inventory.payloadBytes,
    maximumOwnerPayloadBytes: inventory.maximumOwnerBytes,
    maximumNativeBufferBytes: [...inventory.controls.values(), ...plastic.tensors.values()].reduce((maximum, value) => Math.max(maximum, value.bytes), inventory.maximumBufferBytes),
    nonweightTensorBytes, selectedCheckpointBytes: plus(plus(core.witness.bytes, plastic.witness.bytes), optimizer.witness.bytes),
    currentLayers: contextGeometry.attentionLayers, expertCount: integer(data.expert_count ?? 0, "current experts"), currentWorkingMemoryItems,
    bornWorkspaceLatents: contextGeometry.leaves.reduce((sum, leaf) => plus(sum, leaf.workspaceSlots), 0), currentContextTokens,
    minimumContextTokens: Math.max(integer(row(data.current_context ?? {}).tokenCount ?? 0, "retained context use"), Array.isArray(data.recent_token_context) ? data.recent_token_context.length : 0),
    routerBlocks: inventory.routerBlocks, memoryOwners: inventory.memoryOwners, growthOwners: inventory.appendedOwners,
    memoryTopologyBytes: inventory.memoryTopologyBytes, ownerReadWindowBytes: integer(inventory.owners.length * 65536, "connected read windows"),
    ownerControlBytes, fixedControlBytes: nonweightTensorBytes, forwardReserveBytes, updateScratchBytes: training.prospectiveTrainingScratchBytes,
    contextGeometry, projectedLegacyMigrationBytes: 0, payloadHashesVerified: false, deviceFitVerified: false });
  issued.set(result, { engine, metadata: data, files: [metadata.witness, manifest.witness, core.witness, plastic.witness, optimizer.witness,
    ...identityFiles, ...parentFiles], options });
  await assertBasicPersistedCensusCurrent(result);
  return result;
}

/** Existing policy input, NOT a fresh recommendation or descriptor reseal. */
export function basicSavedResourceProfile(value: BasicPersistedResourceCensus): NewBasicArchitectureProfile | BasicConnectedSavedResourceProfile {
  const census = requireIssuedBasicPersistedCensus(value), descriptor = census.descriptor;
  const control = plus(census.ownerControlBytes, census.ownerReadWindowBytes);
  const inference = plus(plus(census.packedLearnedPayloadBytes, census.nonweightTensorBytes), control);
  if (descriptor.formatVersion === 7) return { format: "omni-basic-connected-resource-profile", formatVersion: 1, architecture: "OmniCortex",
    origin: "preserved-native-parent-regions", externalPretrainedWeights: false, hardwareTier: descriptor.hardwareTier,
    architectureChoice: "basic", dModel: descriptor.shape.dModel, layers: census.currentLayers, feedForward: descriptor.shape.newRootFeedForward,
    vsaDimensions: descriptor.shape.vsaDimensions, routerNeurons: descriptor.shape.routerNeurons, workingMemoryItems: census.currentWorkingMemoryItems,
    workspaceLatents: census.bornWorkspaceLatents, exactLogicalParameterCount: census.logicalParameters, exactPackedTernaryParameterCount: census.logicalParameters,
    packedTernaryWeightBytes: census.packedCodeBytes, sharedScaleBytes: census.sharedScaleBytes, connectionStateBytes: 0,
    packedLearnedStateBytes: census.packedLearnedPayloadBytes, packedWorkspaceTableBytes: census.workspacePayloadBytes, workspaceConnectionStateBytes: 0,
    maximumProjectionBytes: census.maximumOwnerPayloadBytes, pythonOwnerMetadataReserveBytes: census.ownerControlBytes,
    packedMetaplasticityReserveBytes: 0, fixedControlBufferReserveBytes: census.nonweightTensorBytes + census.ownerReadWindowBytes,
    packedUpdateScratchBytes: census.updateScratchBytes, packedForwardTensorReserveBytes: census.forwardReserveBytes,
    residentInferenceStateBytes: inference, minimumTrainingStateBytes: plus(inference, plus(census.updateScratchBytes, census.forwardReserveBytes)),
    checkpointTensorBytes: census.selectedCheckpointBytes, parameterCountBasis: "architecture-logical-neural-elements",
    checkpointByteBasis: "packed-weights-plus-nonweight-state-reserve", nativeArchitecture: descriptor };
  const shape = descriptor.shape, tableParameters = integer(census.tableParameters, "solo table parameters");
  return { format: "omni-ground-up-architecture-profile", formatVersion: 1, architecture: "OmniCortex",
    origin: "ground-up-random-initialization", externalPretrainedWeights: false, hardwareTier: census.descriptor.hardwareTier,
    architectureChoice: "basic", dModel: shape.dModel, layers: census.currentLayers, feedForward: shape.feedForward,
    vsaDimensions: shape.vsaDimensions, routerNeurons: shape.routerNeurons, workingMemoryItems: census.currentWorkingMemoryItems,
    workspaceLatents: census.bornWorkspaceLatents, exactLogicalParameterCount: census.logicalParameters,
    exactPackedProjectionParameterCount: census.logicalParameters - tableParameters, exactPackedTableParameterCount: tableParameters,
    exactPackedTernaryParameterCount: census.logicalParameters, packedTernaryWeightBytes: census.packedCodeBytes, sharedScaleBytes: census.sharedScaleBytes,
    connectionStateBytes: 0, packedLearnedStateBytes: census.packedLearnedPayloadBytes, packedWorkspaceTableBytes: census.workspacePayloadBytes,
    workspaceConnectionStateBytes: 0, maximumProjectionBytes: census.maximumOwnerPayloadBytes, pythonOwnerMetadataReserveBytes: census.ownerControlBytes,
    packedMetaplasticityReserveBytes: 0, fixedControlBufferReserveBytes: census.nonweightTensorBytes + census.ownerReadWindowBytes,
    packedUpdateScratchBytes: census.updateScratchBytes, packedForwardTensorReserveBytes: census.forwardReserveBytes,
    residentInferenceStateBytes: inference, minimumTrainingStateBytes: plus(inference, plus(census.updateScratchBytes, census.forwardReserveBytes)),
    checkpointTensorBytes: census.selectedCheckpointBytes, parameterCountBasis: "architecture-logical-neural-elements",
    checkpointByteBasis: "packed-weights-plus-nonweight-state-reserve", nativeArchitecture: descriptor };
}
