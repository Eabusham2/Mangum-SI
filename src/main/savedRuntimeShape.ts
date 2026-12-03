/** Read the saved geometry without loading a neural model or accepting a renderer shape. */
import { createHash } from "node:crypto";
import { constants, type BigIntStats } from "node:fs";
import { lstat, open, type FileHandle } from "node:fs/promises";
import { dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import type { BrainConfig } from "../shared/types";
import { requireNoMiniRuntimeEvidence } from "../shared/brainArchitecture";
import { validateNativeArchitectureDescriptor } from "./nativeCoreInventory";
import { validateStandardNativeArchitectureDescriptor } from "./standardNativeArchitecture";
import { canonicalBasicData, validateBasicNativeArchitectureDescriptor } from "./basicNativeArchitecture";
import { validateBasicConnectedArchitectureDescriptor } from "./basicConnectedArchitecture";
import { validateMiniNativeArchitectureDescriptor, miniFactorLayout, miniFactorLayouts, type MiniNativeArchitectureDescriptor } from "./miniNativeArchitecture";
import { checkedMiniExpertInventory, checkedMiniNapControlNames, isMiniExpertHostTensor } from "./miniExpertGrowth";
import { canonicalNativeJsonMember, omitNativeJsonObjectMember, rewriteNativeJsonValues } from "./nativeJsonValues";
import { admitWholeBrainCatalogMemory, readWholeBrainCatalogMetadata, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";
import { miniPagingCensus, miniOwnerOperatorKind, type MiniPagingCensus, type MiniPagingOwnerCensus } from "./miniTrainingSpillPlan";

type Row = Record<string, unknown>;
const row = (value: unknown): Row => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Saved neural geometry metadata is invalid.");
  return value as Row;
};
const exactKeys = (value: Row, keys: readonly string[]) => Object.keys(value).length === keys.length && keys.every(key => Object.hasOwn(value, key));
const count = (value: unknown, minimum = 0): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= minimum;
const hash = (value: unknown): value is string => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
const sha256 = (value: string | Buffer) => createHash("sha256").update(value).digest("hex");
const stamp = (info: BigIntStats) => [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs].join(":");
const MINI_CHECKPOINT_FORMAT = "omni-mini-application-checkpoint-1";

export interface MiniApplicationCheckpointBinding {
  readonly format: typeof MINI_CHECKPOINT_FORMAT;
  readonly coreSha256: string;
  readonly generationSha256: string;
  readonly nativeArchitectureSha256: string;
}
const MINI_TENSOR = /^(?:forest|memory)\..+\._mini_(packed_weights|packed_bias|fp16_values|fp32_masters)$/;
const DTYPE_BYTES = new Map(Object.entries({ BOOL: 1, U8: 1, I8: 1, I16: 2, I32: 4, I64: 8, F16: 2, BF16: 2, F32: 4, F64: 8 }));
const STREAM_BYTES = 64 * 1024;
type MetadataRead = Awaited<ReturnType<typeof readWholeBrainCatalogMetadata>>;

interface MiniHostBytes {
  readonly packedLearnedStateBytes: number;
  readonly trainingMasterBytes: number;
  readonly hostNonweightPayloadBytes: number;
  readonly expertCount: number;
  readonly expertLogicalWeights: number;
  readonly pagingCensus: MiniPagingCensus;
}

/** Main-selected file evidence, not a worker restore/sizing authorization. The
 * engine still owns replay and learned-pair validation before it installs state. */
export interface SavedMiniRuntimeShape extends MiniHostBytes {
  readonly brainId: string;
  readonly metadataSha256: string;
  readonly parameterChecksum: string;
  readonly miniState: MiniApplicationCheckpointBinding;
  readonly stateGeneration: string;
  readonly descriptor: MiniNativeArchitectureDescriptor;
  readonly selectedRoleBytes: number;
  readonly currentContextTokens: number;
  readonly minimumContextTokens: number;
}

export interface MiniSavedJournalPaths {
  readonly boundaryDirectory: string;
  readonly metadataPath: string;
  readonly stateDirectory: string;
}

/** Read-only inspection while the shape verifier still owns the checked FD. */
export interface MiniSelectedRoleFile {
  readonly file: FileHandle;
  readonly name: "core" | "plasticity" | "optimizer";
  readonly bytes: number;
  readonly tensorCount: number;
  readonly brainId: string;
  readonly descriptor: MiniNativeArchitectureDescriptor;
  readonly parameterChecksum: string;
  readonly optimizerStructure?: unknown;
  readonly header?: Buffer;
}

function validateMiniGeometry(config: Row, descriptor: MiniNativeArchitectureDescriptor): void {
  const shape = descriptor.shape;
  const expected = { hardware_tier: descriptor.hardwareTier, seed: descriptor.constructorPlan.nonModuleLearnedMemory.seed,
    d_model: shape.dModel, idea_dim: shape.dModel, n_layers: shape.layers, d_ff: shape.feedForward, n_heads: shape.nHeads,
    vsa_dim: shape.vsaDimensions, router_neurons: shape.routerNeurons, modality_channels: shape.modalityChannels,
    image_size: shape.imageSize, audio_samples: shape.audioSamples, video_frames: shape.videoFrames, vocab_size: shape.vocabSize,
    working_memory_slots: shape.workingMemoryItems,
    liquid_steps: shape.liquidSteps, liquid_mode: shape.liquidMode };
  if (Object.entries(expected).some(([key, value]) => config[key] !== value))
    throw new Error("Saved Mini native descriptor and stable configuration geometry disagree.");
}

function miniHostBytes(rawHeader: Buffer, payload: number, tensorCount: number,
  descriptor: MiniNativeArchitectureDescriptor, expertCount: number): MiniHostBytes {
  const wire = rawHeader.toString("utf8");
  rewriteNativeJsonValues(wire, new Map()); // Duplicate tensor/metadata keys must not alias an extent.
  const header = row(JSON.parse(wire)), metadata = row(header.__metadata__);
  if (!exactKeys(metadata, ["format", "plan", "owners", "controls"]) || metadata.format !== "omni-mini-native-host-1" ||
      metadata.plan !== sha256(canonicalBasicData(descriptor.constructorPlan)) ||
      typeof metadata.owners !== "string" || typeof metadata.controls !== "string" || Object.keys(header).length !== tensorCount + 1)
    throw new Error("Selected Mini host format, plan, or tensor count differs from its application journal.");
  rewriteNativeJsonValues(metadata.owners, new Map());
  const owners = row(JSON.parse(metadata.owners)), growth = checkedMiniExpertInventory(descriptor, Object.keys(owners));
  if (expertCount !== growth.expertCount) throw new Error("Saved Mini expert count differs from its selected native host.");
  const growthExtents = new Map<string, number>();
  if (growth.expertCount) {
    rewriteNativeJsonValues(metadata.controls, new Map());
    const controls = row(JSON.parse(metadata.controls));
    for (const name of checkedMiniNapControlNames(Object.keys(controls), growth.expertCount)) {
      const tensor = row(header[name]);
      if (tensor.dtype !== "I64" || !Array.isArray(tensor.shape) || tensor.shape.length !== 1 || tensor.shape[0] !== 2 || !hash(controls[name]))
        throw new Error("Selected Mini Nap ownership has another typed control extent.");
    }
    if (Object.keys(controls).some(isMiniExpertHostTensor)) throw new Error("Selected Mini expert bytes cannot alias host controls.");
    for (const [name, { tensorPrefix, streams }] of growth.owners) {
      const seal = owners[name], sizes = Object.entries(streams);
      if (!Array.isArray(seal) || seal.length !== 2 || !count(seal[0]) || !Array.isArray(seal[1]) ||
          seal[1].length !== sizes.length || !seal[1].every(hash)) throw new Error("Selected Mini expert receipt lacks its exact revision and stream seals.");
      for (const [field, bytes] of sizes) growthExtents.set(`${tensorPrefix}.${field}`, bytes);
    }
  }
  const topology = row(header.memory_topology);
  if (topology.dtype !== "U8" || !Array.isArray(topology.shape) || topology.shape.length !== 1 || !count(topology.shape[0], 1))
    throw new Error("Selected Mini host is missing its associative topology bytes.");
  let packedLearnedStateBytes = 0, trainingMasterBytes = 0, hostNonweightPayloadBytes = 0;
  const pagingOwners = new Map<string, { streamBytes: number[]; masterBytes: number; operator?: MiniPagingOwnerCensus["operator"] }>();
  const layouts = miniFactorLayouts(descriptor.constructorPlan, descriptor.runtimeProfile);
  const operators = new Map<string, MiniPagingOwnerCensus["operator"]>();
  for (const role of descriptor.constructorPlan.owners) {
    const layout = layouts.get(role.qualifiedName), base = `forest.${role.qualifiedName}`;
    const operator = { rows: role.rows, columns: role.columns, ranks: layout ? Array(layout.parts).fill(layout.rank) : [], kind: miniOwnerOperatorKind(descriptor, role.qualifiedName) };
    operators.set(base, operator); operators.set(base + ".owner", operator);
    operators.set(base.replace(/\.bias_values\.owner$/, ".bias_owner"), operator);
  }
  for (const expert of growth.owners.values()) operators.set(expert.tensorPrefix, expert.operator);
  const extents: Array<{ start: number; end: number }> = [];
  for (const [name, value] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    const item = row(value), { dtype, shape, data_offsets: offsets } = item;
    const width = typeof dtype === "string" ? DTYPE_BYTES.get(dtype) : undefined;
    if (!exactKeys(item, ["dtype", "shape", "data_offsets"]) || !width || !Array.isArray(shape) || !shape.every(n => count(n)) ||
        !Array.isArray(offsets) || offsets.length !== 2 || !count(offsets[0]) || !count(offsets[1], offsets[0]) || offsets[1] > payload)
      throw new Error("Selected Mini host tensor geometry is invalid.");
    const [start, end] = offsets as [number, number], bytes = end - start;
    const factor = MINI_TENSOR.exec(name);
    if (shape.reduce((total, item) => total * item, width) !== bytes ||
        (factor && (dtype !== "U8" || shape.length !== 1 || bytes < 1 || factor[1] === "fp32_masters" && bytes % 4 !== 0)))
      throw new Error("Selected Mini host tensor extent disagrees with its typed bytes.");
    if (isMiniExpertHostTensor(name)) {
      if (growthExtents.get(name) !== bytes || dtype !== "U8" || shape.length !== 1 || shape[0] !== bytes)
        throw new Error("Selected Mini expert does not own its exact LittleBit stream extent.");
      growthExtents.delete(name);
    }
    extents.push({ start, end });
    if (!factor) hostNonweightPayloadBytes += bytes;
    else {
      const ownerName = name.slice(0, name.lastIndexOf("._mini_"));
      const owner = pagingOwners.get(ownerName) ?? { streamBytes: [], masterBytes: 0, operator: operators.get(ownerName) };
      if (!owner.operator) {
        const memory = /^memory\.(vectors|edges)\.(?:0|[1-9][0-9]*)$/.exec(ownerName);
        const router = /^forest\.router(?:\.growth\.(?:0|[1-9][0-9]*))?\.synapses\.blocks\.r[0-9]+_c[0-9]+(?:\.owner)?$/.test(ownerName);
        const rows = memory ? 1 : router ? 64 : 0, columns = memory ? memory[1] === "vectors" ? descriptor.shape.vsaDimensions : 128 : router ? 64 : 0;
        if (rows) { const layout = miniFactorLayout(rows, columns); owner.operator = { rows, columns, ranks: Array(layout.parts).fill(layout.rank), kind: "linear" }; }
      }
      owner.streamBytes.push(bytes);
      if (factor[1] === "fp32_masters") { trainingMasterBytes += bytes; owner.masterBytes = bytes; }
      else packedLearnedStateBytes += bytes;
      pagingOwners.set(ownerName, owner);
    }
  }
  if (growthExtents.size) throw new Error("Selected Mini host omits an expert stream.");
  extents.sort((a, b) => a.start - b.start || a.end - b.end);
  let end = 0;
  for (const extent of extents) {
    if (extent.start !== end) throw new Error("Selected Mini host contains overlapping or missing tensor bytes.");
    end = extent.end;
  }
  if (end !== payload || packedLearnedStateBytes < descriptor.sizing.artifactPayloadBytes || trainingMasterBytes < descriptor.sizing.trainingMasterBytes)
    throw new Error("Selected Mini host does not account for its born packed factors and FP32 masters.");
  return { packedLearnedStateBytes, trainingMasterBytes, hostNonweightPayloadBytes,
    expertCount, expertLogicalWeights: growth.logicalWeights, pagingCensus: miniPagingCensus([...pagingOwners.values()]) };
}

async function verifyMiniRole(path: string, before: BigIntStats, bytes: number, digest: string, options: WholeBrainCatalogReadOptions,
  selection: Omit<MiniSelectedRoleFile, "file" | "bytes" | "header">, expertCount: number,
  inspectRole?: (source: MiniSelectedRoleFile) => Promise<void>): Promise<MiniHostBytes | undefined> {
  if (before.size !== BigInt(bytes)) throw new Error("Selected Mini role length differs from its authenticated generation.");
  await admitWholeBrainCatalogMemory(options, STREAM_BYTES, "Mini checkpoint checksum window");
  const input = await open(path, constants.O_RDONLY | (process.platform === "win32" ? 0 : constants.O_NOFOLLOW));
  try {
    if (stamp(await input.stat({ bigint: true })) !== stamp(before)) throw new Error("Selected Mini role changed before its bounded read.");
    const buffer = Buffer.alloc(STREAM_BYTES), checksum = createHash("sha256");
    for (let pos = 0; pos < bytes;) {
      options.signal?.throwIfAborted();
      const { bytesRead } = await input.read(buffer, 0, Math.min(buffer.length, bytes - pos), pos);
      if (!bytesRead) throw new Error("Selected Mini role ended before its checkpoint checksum.");
      checksum.update(buffer.subarray(0, bytesRead)); pos += bytesRead;
    }
    if (checksum.digest("hex") !== digest) throw new Error("Selected Mini role checksum differs from its authenticated generation.");
    let result: MiniHostBytes | undefined;
    let header: Buffer | undefined;
    if (selection.name === "core") {
      const prefix = await input.read(buffer, 0, 8, 0);
      const headerBytes = Number(buffer.readBigUInt64LE());
      if (prefix.bytesRead !== 8 || !count(headerBytes, 2) || headerBytes > Math.min(bytes - 8, 100_000_000))
        throw new Error("Selected Mini host exceeds its bounded safetensor header geometry.");
      await admitWholeBrainCatalogMemory(options, headerBytes * 16 + STREAM_BYTES, "Mini checkpoint header");
      header = Buffer.alloc(headerBytes);
      for (let pos = 0; pos < header.length;) {
        options.signal?.throwIfAborted();
        const { bytesRead } = await input.read(header, pos, Math.min(buffer.length, header.length - pos), 8 + pos);
        if (!bytesRead) throw new Error("Selected Mini host ended before its header.");
        pos += bytesRead;
      }
      result = miniHostBytes(header, bytes - 8 - headerBytes, selection.tensorCount, selection.descriptor, expertCount);
    }
    await inspectRole?.({ ...selection, file: input, bytes, header });
    if (stamp(await input.stat({ bigint: true })) !== stamp(before)) throw new Error("Selected Mini role changed during its bounded read.");
    return result;
  } finally { await input.close(); }
}

async function proveSavedMiniShape(paths: MiniSavedJournalPaths, brainId: string, selected: MetadataRead,
  options: WholeBrainCatalogReadOptions, inspectRole?: (source: MiniSelectedRoleFile) => Promise<void>): Promise<SavedMiniRuntimeShape> {
  const metadata = row(selected.value), config = row(metadata.config);
  if (metadata.brain_id !== brainId || !brainId) throw new Error("Saved Mini journal lacks the requested brain identity.");
  if (metadata.format !== "omni-cortex-engine" || metadata.release_format !== "stable-1.0" || metadata.schema_version !== 1 ||
      ["connected_regions", "connected_layout", "connected_graph_states", "nap_memory"].some(key => metadata[key] != null))
    throw new Error("Saved Mini runtime requires the stable, original solo journal geometry.");
  const aliases = ["nativeArchitecture", "architectureChoice", "architecture_choice"];
  if (aliases.some(key => Object.hasOwn(config, key) || Object.hasOwn(metadata, key)) || Object.hasOwn(metadata, "native_architecture"))
    throw new Error("Saved Mini geometry cannot use alternate architecture aliases.");
  const descriptor = validateMiniNativeArchitectureDescriptor(config.native_architecture);
  validateMiniGeometry(config, descriptor);
  const currentContextTokens = config.max_seq_len, rootWire = selected.raw.toString("utf8");
  // The native Python schema uses an integer, not a float or a numeric alias.
  // The raw-value reader also rejects duplicate keys throughout the root.
  if (!count(currentContextTokens, 8) ||
      rewriteNativeJsonValues(rootWire, new Map([[JSON.stringify(["config", "max_seq_len"]), String(currentContextTokens)]])) !== rootWire)
    throw new Error("Saved Mini active context must be a positive exact integer of at least eight tokens.");
  let expertCount = 0; // Old no-growth selectors omitted this optional witness.
  if (Object.hasOwn(metadata, "expert_count")) {
    if (!count(metadata.expert_count) || canonicalNativeJsonMember(rootWire, "expert_count") !== String(metadata.expert_count))
      throw new Error("Saved Mini requires an exact expert count.");
    expertCount = metadata.expert_count;
  }

  const receipt = metadata.mini_application_checkpoint;
  if (!receipt || typeof receipt !== "object" || Array.isArray(receipt)) throw new Error("Saved Mini root has no application checkpoint receipt.");
  const entry = row(receipt), pointer = row(metadata.mutable_state), stateGeneration = pointer.activeGeneration;
  if (!exactKeys(entry, ["format", "coreSha256", "generationSha256", "nativeArchitectureSha256"]) ||
      entry.format !== MINI_CHECKPOINT_FORMAT || !hash(entry.coreSha256) || entry.nativeArchitectureSha256 !== descriptor.sha256 ||
      !hash(stateGeneration) || entry.generationSha256 !== stateGeneration)
    throw new Error("Saved Mini application checkpoint receipt differs from the selected generation or geometry.");
  const relativeManifest = `generations/${stateGeneration}/manifest.json`;
  if (!exactKeys(pointer, ["format", "formatVersion", "activeGeneration", "contentSha256", "generationManifest", "generationManifestSha256", "replayCount"]) ||
      pointer.format !== "omni-mutable-state" || pointer.formatVersion !== 1 || pointer.contentSha256 !== stateGeneration ||
      pointer.generationManifest !== relativeManifest || !hash(pointer.generationManifestSha256) || !count(pointer.replayCount))
    throw new Error("Saved Mini journal does not select an exact immutable MSS generation.");

  const boundary = resolve(paths.boundaryDirectory), state = resolve(paths.stateDirectory), rootPath = resolve(paths.metadataPath);
  const manifestPath = join(state, relativeManifest), metadataSha256 = sha256(selected.raw);
  const sources = new Map<string, BigIntStats>();
  const own = async (path: string, directory = false): Promise<BigIntStats> => {
    const info = await lstat(path, { bigint: true });
    if (directory ? !info.isDirectory() : !info.isFile()) throw new Error("Saved Mini journal source is not an owned regular path.");
    sources.set(path, info); return info;
  };
  await own(boundary, true);
  for (const folder of [dirname(rootPath), dirname(manifestPath), join(state, "blobs")]) {
    const contained = relative(boundary, folder);
    if (isAbsolute(contained) || contained.split(sep)[0] === "..") throw new Error("Saved Mini journal escapes its owned directory.");
    let path = boundary;
    for (const part of contained ? contained.split(sep) : []) {
      path = join(path, part);
      if (!sources.has(path)) await own(path, true);
    }
  }
  await own(rootPath);
  const manifestStat = await own(manifestPath);
  const manifest = await readWholeBrainCatalogMetadata(manifestPath, options,
    { bytes: Number(manifestStat.size), sha256: pointer.generationManifestSha256 });
  const generation = row(manifest.value), origin = row(generation.metadata), roles = row(generation.roles), files = row(metadata.files);
  const manifestWire = manifest.raw.toString("utf8");
  const body = canonicalNativeJsonMember(`{"body":${omitNativeJsonObjectMember(manifestWire, "contentSha256")}}`, "body");
  const trainingSteps = row(metadata.counters).training_steps;
  if (sha256(body) !== stateGeneration || generation.contentSha256 !== stateGeneration || generation.brainId !== brainId ||
      generation.format !== "omni-mutable-state" || generation.formatVersion !== 1 || generation.safeTensorOnly !== true || generation.transactional !== true ||
      row(generation.replay).count !== pointer.replayCount || !count(trainingSteps) || origin.trainingSteps !== trainingSteps ||
      origin.schemaVersion !== 1 || origin.miniApplicationFormat !== MINI_CHECKPOINT_FORMAT ||
      origin.nativeArchitectureSha256 !== descriptor.sha256 || !hash(origin.parameterChecksum) || !exactKeys(roles, ["core", "plasticity", "optimizer"]))
    throw new Error("Saved Mini generation checksum or application identity differs from its selected root.");
  if (Object.hasOwn(origin, "runtimeContextTokens")
    ? origin.runtimeContextTokens !== currentContextTokens ||
      canonicalNativeJsonMember(manifestWire, ["metadata", "runtimeContextTokens"]) !== String(currentContextTokens)
    : currentContextTokens !== descriptor.shape.maxSequenceLength)
    throw new Error("Saved Mini active context differs from its authenticated generation context receipt; legacy context must equal the birth selection.");

  if (row(roles.core).sha256 !== entry.coreSha256) throw new Error("Saved Mini receipt does not bind the selected core role.");
  if (files.core !== `state/${row(roles.core).path}` || files.substrate !== files.core || files.plasticity !== `state/${row(roles.plasticity).path}`)
    throw new Error("Saved Mini journal role paths cannot use legacy aliases.");
  let selectedRoleBytes = 0, host: MiniHostBytes | undefined;
  for (const name of ["core", "plasticity", "optimizer"] as const) {
    const spec = row(roles[name]);
    if (!exactKeys(spec, ["path", "sha256", "bytes", "tensorCount"]) || !hash(spec.sha256) || spec.path !== `blobs/${spec.sha256}.safetensors` ||
        !count(spec.bytes, 10) || !count(spec.tensorCount)) throw new Error("Saved Mini checkpoint lacks an exact content-addressed role.");
    const path = join(state, spec.path), before = await own(path);
    const verified = await verifyMiniRole(path, before, spec.bytes, spec.sha256, options,
      { name, tensorCount: spec.tensorCount, descriptor, brainId, parameterChecksum: origin.parameterChecksum,
        ...(name === "optimizer" ? { optimizerStructure: generation.optimizerStructure } : {}) }, expertCount, inspectRole);
    if (verified) host = verified;
    selectedRoleBytes += spec.bytes;
  }
  const contextCount = row(metadata.current_context ?? {}).tokenCount ?? 0;
  const recent = metadata.recent_token_context ?? [];
  if (!count(contextCount) || !Array.isArray(recent) || Math.max(contextCount, recent.length) > currentContextTokens)
    throw new Error("Saved Mini retained context exceeds its authenticated active window.");
  const minimumContextTokens = Math.max(contextCount, recent.length);

  // A staged/pruned generation or updated root must not combine across awaits.
  await readWholeBrainCatalogMetadata(rootPath, options, { bytes: selected.raw.length, sha256: metadataSha256 });
  for (const [path, before] of sources) {
    if (stamp(await lstat(path, { bigint: true })) !== stamp(before)) throw new Error("Saved Mini journal changed during shape admission.");
  }
  if (!host || !count(selectedRoleBytes)) throw new Error("Saved Mini role bytes exceed exact accounting.");
  return { brainId, metadataSha256, parameterChecksum: origin.parameterChecksum, stateGeneration, descriptor,
    miniState: { format: MINI_CHECKPOINT_FORMAT, coreSha256: entry.coreSha256,
      generationSha256: stateGeneration, nativeArchitectureSha256: descriptor.sha256 },
    selectedRoleBytes, currentContextTokens, minimumContextTokens, ...host };
}

/** For Main's saved-only resource admission; no repository/renderer descriptor can substitute for this read. */
export async function readSavedMiniRuntimeShape(brainDirectory: string, brainId: string,
  options: WholeBrainCatalogReadOptions = {}): Promise<SavedMiniRuntimeShape> {
  return readSavedMiniRuntimeShapeFromPaths(installedMiniJournal(brainDirectory), brainId, options);
}

/** The archive uses distinct root/state paths, with the same owned-path and selected-role checks. */
export async function readSavedMiniRuntimeShapeFromPaths(paths: MiniSavedJournalPaths, brainId: string,
  options: WholeBrainCatalogReadOptions = {}, inspectRole?: (source: MiniSelectedRoleFile) => Promise<void>): Promise<SavedMiniRuntimeShape> {
  for (const path of [paths.metadataPath, paths.stateDirectory]) {
    const contained = relative(resolve(paths.boundaryDirectory), resolve(path));
    if (!contained || isAbsolute(contained) || contained.split(sep)[0] === "..") throw new Error("Saved Mini journal escapes its owned directory.");
  }
  return proveSavedMiniShape(paths, brainId, await readWholeBrainCatalogMetadata(paths.metadataPath, options), options, inspectRole);
}

function installedMiniJournal(brainDirectory: string): MiniSavedJournalPaths {
  const engine = join(brainDirectory, "engine");
  return { boundaryDirectory: brainDirectory, metadataPath: join(engine, "brain.json"), stateDirectory: join(engine, "state") };
}

export async function savedRuntimeShape(brainDirectory: string, brainId: string, fallback: BrainConfig,
  options: WholeBrainCatalogReadOptions = {}):
Promise<Pick<BrainConfig, "workingMemorySlots" | "nativeArchitecture">> {
  const path = join(brainDirectory, "engine", "brain.json");
  let selected: MetadataRead;
  try { selected = await readWholeBrainCatalogMetadata(path, options); } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") {
      requireNoMiniRuntimeEvidence(fallback);
      return { workingMemorySlots: fallback.workingMemorySlots, nativeArchitecture: fallback.nativeArchitecture };
    }
    throw error;
  }
  const metadata = row(selected.value);
  if (metadata.brain_id !== undefined && metadata.brain_id !== brainId) throw new Error("Saved neural geometry belongs to a different brain.");
  const raw = metadata.config;
  const native = (raw as Row | undefined)?.native_architecture as Row | undefined;
  if (Object.hasOwn(metadata, "mini_application_checkpoint") || native?.formatVersion === 8) {
    const { descriptor } = await proveSavedMiniShape(installedMiniJournal(brainDirectory), brainId, selected, options);
    // A reviewed settings draft spreads this result to lock only learned shape.
    // Current operational tokens are available from readSavedMiniRuntimeShape.
    return { workingMemorySlots: descriptor.shape.workingMemoryItems, nativeArchitecture: descriptor };
  }
  requireNoMiniRuntimeEvidence(fallback);
  requireNoMiniRuntimeEvidence(metadata);
  if (metadata.format === "omni-engine-unmaterialized") {
    return { workingMemorySlots: fallback.workingMemorySlots, nativeArchitecture: fallback.nativeArchitecture };
  }
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
    throw new Error("Saved neural geometry has no configuration.");
  }
  const config = raw as Record<string, unknown>;
  const slots = config.working_memory_slots ?? fallback.workingMemorySlots;
  if (typeof slots !== "number" || !Number.isSafeInteger(slots) || slots < 1) throw new Error("Saved neural workspace geometry is invalid.");
  const descriptor = native === undefined ? undefined : native?.formatVersion === 7
    ? validateBasicConnectedArchitectureDescriptor(native) : native?.formatVersion === 6
    ? validateBasicNativeArchitectureDescriptor(native) : native?.formatVersion === 5
      ? validateStandardNativeArchitectureDescriptor(native) : validateNativeArchitectureDescriptor(native);
  if (descriptor && descriptor.formatVersion !== 6 && descriptor.formatVersion !== 7 && descriptor.shape.workingMemoryItems !== slots) throw new Error("Saved native descriptor and workspace geometry disagree.");
  // Basic's born latent-table geometry is immutable; current operational
  // working capacity may change. Actual Basic MSS census validates the saved
  // current owner inventory before any resource plan is issued.
  return { workingMemorySlots: slots, nativeArchitecture: descriptor };
}
