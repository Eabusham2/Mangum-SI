/** Read-only Mini transport proof in addition to general ZIP/MSS checksums.
 * This proves saved role/owner DATA; only Worker restore can install it. */
import { createHash } from "node:crypto";
import { constants } from "node:fs";
import { lstat, mkdtemp, open, rm, type FileHandle } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { miniFactorLayout, miniFactorLayouts, type MiniFactorSizing } from "./miniNativeArchitecture";
import { checkedMiniExpertInventory, checkedMiniNapControlNames } from "./miniExpertGrowth";
import { normalizedMiniLearnedPayload, type NormalizedMiniLearnedPayload } from "./miniLearnedPayloadSeal";
import { copyMutableFileIsolated, writeMutableFileIsolated } from "./mutableFileIsolation";
import { canonicalNativeJsonMember, omitNativeJsonObjectMember, rewriteNativeJsonValues } from "./nativeJsonValues";
import { verifyPortableReplaySqlite } from "./portableReplayIntegrity";
import { readSavedMiniRuntimeShapeFromPaths, type MiniSavedJournalPaths, type MiniSelectedRoleFile } from "./savedRuntimeShape";
import { ensureDiskReserve } from "./streamingZip";
import { admitWholeBrainCatalogMemory, readWholeBrainCatalogMetadata, wholeBrainCatalogCanonical, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";

type Row = Record<string, unknown>;
const SHA = /^[a-f0-9]{64}$/;
const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const WIDTH = new Map(Object.entries({ BOOL: 1, U8: 1, I8: 1, I16: 2, I32: 4, I64: 8, F16: 2, BF16: 2, F32: 4, F64: 8 }));
const WINDOW = 65536;
const CONTACTS = 128;
const PACKED_OPTIMIZER = wholeBrainCatalogCanonical({ type: "dict", items: [
  [{ type: "scalar", value: "state" }, { type: "dict", items: [] }],
  [{ type: "scalar", value: "param_groups" }, { type: "list", items: [] }]
] });
const fail = (label: string): never => { throw new Error(`Invalid Mini archive ${label}.`); };
const row = (value: unknown): Row => value !== null && typeof value === "object" && !Array.isArray(value) ? value as Row : fail("owned record");
const keys = (value: Row, wanted: string[]) => Object.keys(value).length === wanted.length && wanted.every(key => Object.hasOwn(value, key));
const count = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
const sha = (value: unknown): value is string => typeof value === "string" && SHA.test(value);
const digest = (value: string | Buffer) => createHash("sha256").update(value).digest("hex");
const text = (value: unknown): value is string => typeof value === "string" && value.length > 0;
const strictJson = (wire: Buffer | string): Row => {
  const raw = typeof wire === "string" ? wire : new TextDecoder("utf-8", { fatal: true }).decode(wire);
  rewriteNativeJsonValues(raw, new Map());
  return row(JSON.parse(raw));
};

async function fill(file: FileHandle, buffer: Buffer, start: number, options: WholeBrainCatalogReadOptions): Promise<void> {
  for (let offset = 0; offset < buffer.length;) {
    options.signal?.throwIfAborted();
    const { bytesRead } = await file.read(buffer, offset, Math.min(buffer.length - offset, WINDOW), start + offset);
    if (!bytesRead) fail("truncated role");
    offset += bytesRead;
  }
}

interface Tensor { dtype: string; shape: number[]; start: number; end: number }

/** The role FD was already authenticated by the selected Mini MSS reader. */
async function tensorIndex(source: MiniSelectedRoleFile, options: WholeBrainCatalogReadOptions) {
  let raw = source.header;
  if (!raw) {
    const prefix = Buffer.alloc(8);
    await fill(source.file, prefix, 0, options);
    const bytes = Number(prefix.readBigUInt64LE());
    if (bytes < 2 || bytes > Math.min(source.bytes - 8, 100_000_000)) fail("bounded safetensor header");
    await admitWholeBrainCatalogMemory(options, bytes * 16 + WINDOW, "Mini archive role index");
    raw = Buffer.alloc(bytes);
    await fill(source.file, raw, 8, options);
  }
  const header = strictJson(raw), metadata = row(header.__metadata__), offset = 8 + raw.length;
  const tensors = new Map<string, Tensor>();
  for (const [name, value] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    const { dtype, shape, data_offsets: extent } = row(value);
    const width = typeof dtype === "string" ? WIDTH.get(dtype) : undefined;
    const [start, end] = Array.isArray(extent) ? extent : [];
    if (!width || !keys(row(value), ["dtype", "shape", "data_offsets"]) ||
        !Array.isArray(shape) || !shape.every(count) || !Array.isArray(extent) || extent.length !== 2 || !count(start) || !count(end) ||
        end < start || end > source.bytes - offset ||
        shape.reduce((size, dimension) => size * dimension, width) !== end - start) return fail("typed role extent");
    tensors.set(name, { dtype: String(dtype), shape, start, end });
  }
  let end = 0;
  for (const tensor of [...tensors.values()].sort((a, b) => a.start - b.start || a.end - b.end)) {
    if (tensor.start !== end) fail("role extent coverage");
    end = tensor.end;
  }
  if (tensors.size !== source.tensorCount || end !== source.bytes - offset) fail("role tensor inventory");
  return { metadata, offset, tensors };
}

function ownerSizes(rows: number, columns: number, bias: boolean, vector = false, selected?: MiniFactorSizing): Record<string, number> {
  if (vector) return { _mini_fp16_values: rows * columns * 2, _mini_fp32_masters: rows * columns * 4 };
  const layout = selected ?? miniFactorLayout(rows, columns);
  return { _mini_packed_weights: layout.packedCodeBytes + layout.scaleBytes,
    _mini_fp32_masters: layout.trainingMasterBytes + (bias ? rows * 4 : 0), ...(bias ? { _mini_packed_bias: rows * 2 } : {}) };
}

async function verifyOwnerClosure(source: MiniSelectedRoleFile, options: WholeBrainCatalogReadOptions,
  onVerifiedCore?: (payload: NormalizedMiniLearnedPayload) => void): Promise<void> {
  const { metadata, offset, tensors } = await tensorIndex(source, options);
  const { descriptor, name } = source;
  if (name !== "core") {
    if (!keys(metadata, ["format", "role", "brain_id"]) || metadata.format !== "omni-mutable-state-blob" ||
        metadata.role !== name || metadata.brain_id !== source.brainId) fail("MSS role owner identity");
    if (name === "optimizer" && (tensors.size !== 0 || wholeBrainCatalogCanonical(source.optimizerStructure) !== PACKED_OPTIMIZER)) {
      fail("packed-only optimizer closure");
    }
    if (name === "plasticity") {
      const liquid = tensors.get("state.liquid"), width = descriptor.shape.dModel;
      if (!liquid || liquid.dtype !== "F32" || liquid.shape.length !== 2 || liquid.shape[0] !== 1 || liquid.shape[1] !== width) {
        fail("liquid state geometry");
      }
      for (const [key, spec] of tensors) {
        if (key === "memory_lifecycle.afterimage_vectors"
          ? spec.dtype !== "F32" || spec.shape.length !== 2 || spec.shape[1] !== descriptor.shape.dModel
          : !key.startsWith("state.") || key.startsWith("state.rng_")) fail("plasticity owner");
      }
    }
    return;
  }
  if (!text(metadata.owners) || !text(metadata.controls)) fail("missing owner seals");
  const owners = strictJson(String(metadata.owners)), controls = strictJson(String(metadata.controls));
  const covered = new Map<string, string>();
  const seal = (key: string, expected: unknown, dtype: string, shape: number[]): Tensor => {
    const spec = tensors.get(key);
    if (!spec || spec.dtype !== dtype || spec.shape.length !== shape.length || spec.shape.some((value, index) => value !== shape[index]) ||
        !sha(expected) || covered.has(key)) return fail("typed owner tensor coverage");
    covered.set(key, expected);
    return spec;
  };
  const seriesCount = (key: string): number => tensors.get(key)?.shape[0] ?? fail("missing learned control extent");
  const tool = "forest.decoder.tool_route_head.", args = "forest.decoder.action_argument_head.", router = "forest.router.";
  const control = (key: string, dtype: string, shape: number[]) => seal(key, controls[key], dtype, shape);
  const nodeCount = descriptor.shape.routerNeurons;
  for (const field of ["population.membrane", "population.spike_count", "synapses.pre_trace", "synapses.post_trace"]) control(router + field, "F32", [nodeCount]);
  for (const field of ["active_prefix_neurons", "synapses.decay_cycles", "synapses.plasticity_events"]) control(router + field, "I64", []);
  control(router + "region_ends", "I64", [1]);
  for (const field of ["training_steps", "internal_training_steps", "experience_updates"]) control(tool + field, "I64", []);
  const routeCount = seriesCount(tool + "route_keys"), argumentCount = seriesCount(args + "route_keys");
  control(tool + "route_keys", "U8", [routeCount, 32]);
  control(tool + "route_features", "F32", [routeCount, 1024]);
  control(tool + "null_features", "F32", [1024]);
  control(tool + "experience_event_keys", "U8", [seriesCount(tool + "experience_event_keys"), 32]);
  control(args + "route_keys", "U8", [argumentCount, 32]);
  control(args + "grounded_route_updates", "I64", [argumentCount]);
  for (const field of ["training_steps", "grounded_steps"]) control(args + field, "I64", []);
  const topology = control("memory_topology", "U8", [seriesCount("memory_topology")]);
  const napExperts = checkedMiniExpertInventory(descriptor, Object.keys(owners));
  for (const name of checkedMiniNapControlNames(Object.keys(controls), napExperts.expertCount)) control(name, "I64", [2]);
  if (covered.size !== Object.keys(controls).length) fail("extra control seals");

  const topologyBytes = topology.end - topology.start;
  await admitWholeBrainCatalogMemory(options, topologyBytes * 32 + WINDOW, "Mini archive associative owner inventory");
  const topologyRaw = Buffer.alloc(topologyBytes);
  await fill(source.file, topologyRaw, offset + topology.start, options);
  const memory = strictJson(topologyRaw);
  if (memory.format !== "omni-mini-memory-topology-1" || memory.name !== "memory" || memory.dimensions !== descriptor.shape.vsaDimensions ||
      memory.seed !== descriptor.constructorPlan.nonModuleLearnedMemory.seed || !Array.isArray(memory.neurons) ||
      !Array.isArray(memory.synapses) || !Array.isArray(memory.owners)) fail("associative topology binding");
  const neurons = memory.neurons as unknown[], synapses = memory.synapses as unknown[], memoryOwners = memory.owners as unknown[];
  const memoryVectors = neurons.length, memoryEdges = Math.ceil(synapses.length / CONTACTS);
  if (memoryOwners.length !== memoryVectors + memoryEdges) fail("associative owner census");

  const dense = new Set(descriptor.constructorPlan.views.flatMap(({ modulePath, kind }) =>
    kind === "scalar" ? [`${modulePath}.levels.owner`] : kind === "rms" ? [`${modulePath}.scale_delta.owner`]
      : kind === "convolution" ? [`${modulePath}.bias_values.owner`] : []));
  const born = new Map(descriptor.constructorPlan.owners.map(spec => [spec.qualifiedName, spec]));
  const layouts = miniFactorLayouts(descriptor.constructorPlan, descriptor.runtimeProfile);
  const growth = checkedMiniExpertInventory(descriptor, Object.keys(owners));
  if ([...born.keys()].some(key => !Object.hasOwn(owners, key))) fail("missing born owner");
  for (const [index, value] of memoryOwners.entries()) {
    const item = row(value), vector = index < memoryVectors;
    const key = vector ? `memory.vectors.${index}` : `memory.edges.${index - memoryVectors}`;
    const width = vector ? descriptor.shape.vsaDimensions : CONTACTS, owner = owners[key];
    if (!keys(item, ["name", "rows", "columns", "ranks", "dtype", "bias", "revision"]) || item.name !== key ||
        item.rows !== 1 || item.columns !== width || item.dtype !== "uint8" || item.bias !== false ||
        !Array.isArray(item.ranks) || item.ranks.length !== 1 || item.ranks[0] !== 1 ||
        !Array.isArray(owner) || owner[0] !== item.revision) fail("associative owner geometry/revision");
  }
  const parameter = createHash("sha256").update("omni-mini-application-learned-factors-1\0");
  const learned = onVerifiedCore ? new Set<string>() : undefined;
  const tileLimit = Math.ceil(nodeCount / 64);
  for (const key of Object.keys(owners).sort()) {
    const value = owners[key], declared = born.get(key), expert = growth.owners.get(key);
    if (!Array.isArray(value) || value.length !== 2 || !count(value[0]) || !Array.isArray(value[1])) return fail("owner revision/seals");
    let sizes: Readonly<Record<string, number>>;
    if (expert) sizes = expert.streams;
    else if (declared) sizes = ownerSizes(declared.rows, declared.columns, declared.bias, dense.has(key), layouts.get(key));
    else {
      const associative = /^memory\.(vectors|edges)\.(0|[1-9][0-9]*)$/.exec(key);
      const routerTile = /^router\.synapses\.blocks\.r(0|[1-9][0-9]*)_c(0|[1-9][0-9]*)$/.exec(key);
      if (associative && Number(associative[2]) < (associative[1] === "vectors" ? memoryVectors : memoryEdges)) {
        sizes = ownerSizes(1, associative[1] === "vectors" ? descriptor.shape.vsaDimensions : CONTACTS, false);
      } else if (routerTile && Number(routerTile[1]) < tileLimit && Number(routerTile[2]) < tileLimit) sizes = ownerSizes(64, 64, false);
      else return fail("undeclared learned owner");
    }
    const base = key.startsWith("memory.") ? key : `forest.${key.replace(/\.bias_values\.owner$/, ".bias_owner")}`;
    const [first] = Object.keys(sizes);
    const matching = (expert ? [expert.tensorPrefix] : [base, `${base}.owner`]).filter(prefix => tensors.has(`${prefix}.${first}`));
    if (matching.length !== 1 || value[1].length !== Object.keys(sizes).length) fail("learned owner stream count");
    Object.entries(sizes).forEach(([kind, bytes], index) => {
      const path = `${matching[0]}.${kind}`;
      seal(path, value[1][index], "U8", [bytes]);
      learned?.add(path);
    });
    parameter.update(JSON.stringify([key, value[1]]));
  }
  if (covered.size !== tensors.size || parameter.digest("hex") !== source.parameterChecksum) fail("learned parameter checksum or tensor coverage");

  const window = Buffer.alloc(WINDOW);
  for (const [key, expected] of covered) {
    const { start, end } = tensors.get(key)!;
    const digest = createHash("sha256");
    if (key === "memory_topology") digest.update(topologyRaw);
    else for (let position = start; position < end;) {
      const data = window.subarray(0, Math.min(window.length, end - position));
      await fill(source.file, data, offset + position, options);
      digest.update(data); position += data.length;
    }
    if (digest.digest("hex") !== expected) fail("owner stream checksum");
  }
  if (onVerifiedCore) onVerifiedCore(normalizedMiniLearnedPayload(tensors, covered, learned));
}

export function readSavedMiniArchiveJournal(paths: MiniSavedJournalPaths, brainId: string, options: WholeBrainCatalogReadOptions,
  onVerifiedCore?: (payload: NormalizedMiniLearnedPayload) => void) {
  return readSavedMiniRuntimeShapeFromPaths(paths, brainId, options, source => verifyOwnerClosure(source, options, onVerifiedCore));
}

export interface MiniIdentityRebindOptions extends WholeBrainCatalogReadOptions {
  readonly checkDisk?: (bytes: number) => Promise<void>;
}

interface RoleRecord { path: string; sha256: string; bytes: number; tensorCount: number }
const stamp = (info: { dev: bigint; ino: bigint; size: bigint; mtimeNs: bigint; ctimeNs: bigint }) =>
  [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs].join(":");

async function reboundRole(state: string, staging: string | undefined, role: "plasticity" | "optimizer", expected: Row,
  sourceId: string, targetId: string, options: MiniIdentityRebindOptions): Promise<RoleRecord> {
  if (!sha(expected.sha256) || expected.path !== `blobs/${expected.sha256}.safetensors` || !count(expected.bytes) ||
      !count(expected.tensorCount)) return fail("rebound role descriptor");
  const path = join(state, expected.path), before = await lstat(path, { bigint: true });
  if (!before.isFile() || before.size !== BigInt(expected.bytes)) return fail("rebound source role extent");
  const source = await open(path, constants.O_RDONLY | (process.platform === "win32" ? 0 : constants.O_NOFOLLOW));
  const temporary = staging === undefined ? undefined : join(staging, role + ".safetensors");
  let newSha: string, total: number;
  try {
    if (stamp(await source.stat({ bigint: true })) !== stamp(before)) return fail("changed rebound role");
    const prefix = Buffer.alloc(8);
    await fill(source, prefix, 0, options);
    const bytes = Number(prefix.readBigUInt64LE());
    if (bytes < 2 || bytes > Math.min(expected.bytes - 8, 100_000_000)) return fail("bounded rebound role index");
    await admitWholeBrainCatalogMemory(options, bytes * 16 + WINDOW, "Mini identity transport role header");
    const header = Buffer.alloc(bytes);
    await fill(source, header, 8, options);
    const meta = row(strictJson(header).__metadata__);
    if (meta.brain_id !== sourceId || meta.role !== role || meta.format !== "omni-mutable-state-blob") return fail("rebound native owner");
    const replacement = Buffer.from(rewriteNativeJsonValues(header.toString("utf8").trimEnd(),
      new Map([[JSON.stringify(["__metadata__", "brain_id"]), JSON.stringify(targetId)]])));
    const aligned = Math.ceil(replacement.length / 8) * 8, newHeader = Buffer.alloc(8 + aligned, 32);
    newHeader.writeBigUInt64LE(BigInt(aligned)); replacement.copy(newHeader, 8);
    total = newHeader.length + expected.bytes - 8 - bytes;
    if (temporary) { await options.checkDisk?.(total); await ensureDiskReserve(state, total); }
    const oldHash = createHash("sha256").update(prefix).update(header), newHash = createHash("sha256").update(newHeader);
    const target = temporary ? await open(temporary, "wx", 0o600) : undefined;
    try {
      await target?.writeFile(newHeader);
      const buffer = Buffer.alloc(WINDOW);
      for (let position = 8 + bytes; position < expected.bytes;) {
        const view = buffer.subarray(0, Math.min(buffer.length, expected.bytes - position));
        await fill(source, view, position, options);
        oldHash.update(view); newHash.update(view); await target?.writeFile(view);
        position += view.length;
      }
      if (oldHash.digest("hex") !== expected.sha256 || stamp(await source.stat({ bigint: true })) !== stamp(before) ||
          stamp(await lstat(path, { bigint: true })) !== stamp(before)) return fail("rebound role bytes changed");
      await target?.sync();
    } finally { await target?.close(); }
    newSha = newHash.digest("hex");
  } finally { await source.close(); }
  const relative = `blobs/${newSha}.safetensors`;
  if (temporary) {
    await options.checkDisk?.(total);
    await copyMutableFileIsolated(temporary, join(state, relative), { expectedSha256: newSha });
  }
  return { path: relative, sha256: newSha, bytes: total, tensorCount: expected.tensorCount };
}

function rewriteGenerationIdentity(raw: Buffer, brainId: string, plasticity: RoleRecord, optimizer: RoleRecord) {
  const edited = rewriteNativeJsonValues(raw.toString("utf8"), new Map([
    [JSON.stringify(["brainId"]), JSON.stringify(brainId)],
    [JSON.stringify(["roles", "plasticity"]), wholeBrainCatalogCanonical(plasticity)],
    [JSON.stringify(["roles", "optimizer"]), wholeBrainCatalogCanonical(optimizer)]
  ]));
  const sha256 = digest(canonicalNativeJsonMember(`{"body":${omitNativeJsonObjectMember(edited, "contentSha256")}}`, "body"));
  return { sha256, raw: Buffer.from(rewriteNativeJsonValues(edited, new Map([[JSON.stringify(["contentSha256"]), JSON.stringify(sha256)]]))) };
}

/** Return the exact catalog source generation that would be obtained by
 * restoring the prior identity, without writing any role or inventing a
 * registry. The caller still compares it with a verified lineage entry. */
export async function deriveOriginalMiniArchiveGeneration(paths: MiniSavedJournalPaths, currentId: string, originId: string,
  options: WholeBrainCatalogReadOptions): Promise<string> {
  if (!ID.test(currentId) || !ID.test(originId)) return fail("catalog identity projection");
  const proof = await readSavedMiniRuntimeShapeFromPaths(paths, currentId, options);
  const rootExpected = { bytes: (await lstat(paths.metadataPath)).size, sha256: proof.metadataSha256 };
  const { value } = await readWholeBrainCatalogMetadata(paths.metadataPath, options, rootExpected);
  const pointer = row(row(value).mutable_state);
  const manifest = join(paths.stateDirectory, `generations/${proof.stateGeneration}/manifest.json`);
  const generation = await readWholeBrainCatalogMetadata(manifest, options,
    { bytes: (await lstat(manifest)).size, sha256: String(pointer.generationManifestSha256) });
  const roles = row(row(generation.value).roles);
  const plasticity = await reboundRole(paths.stateDirectory, undefined, "plasticity", row(roles.plasticity), currentId, originId, options);
  const optimizer = await reboundRole(paths.stateDirectory, undefined, "optimizer", row(roles.optimizer), currentId, originId, options);
  await readWholeBrainCatalogMetadata(paths.metadataPath, options, rootExpected);
  return rewriteGenerationIdentity(generation.raw, originId, plasticity, optimizer).sha256;
}

/** Authenticate an already independently staged selected copy and change only
 * its live MSS identity. The installer owns catalog, SQL and final Root. */
export async function rebindMiniCopiedIdentity(source: MiniSavedJournalPaths, targetEngine: string, sourceId: string,
  targetId: string, targetName?: string, options: MiniIdentityRebindOptions = {}): Promise<string> {
  if (!ID.test(sourceId) || !ID.test(targetId) || resolve(dirname(source.metadataPath)) === resolve(targetEngine) ||
      resolve(source.stateDirectory) === resolve(targetEngine, "state")) return fail("separate identity rebind custody");
  const proof = await readSavedMiniArchiveJournal(source, sourceId, options);
  const read = await readWholeBrainCatalogMetadata(source.metadataPath, options,
    { bytes: (await lstat(source.metadataPath)).size, sha256: proof.metadataSha256 });
  const root = row(read.value), pointer = row(root.mutable_state), receipt = row(root.mini_application_checkpoint);
  if (sourceId === targetId) return read.raw.toString("utf8");
  const selectedExecution = root.native_execution == null ? undefined : row(root.native_execution);
  const terminalExecution = selectedExecution?.version === 2 && selectedExecution.brainId === sourceId &&
    (selectedExecution.status === "completed" || selectedExecution.status === "stopped") &&
    row(selectedExecution.frontier).phase === "native-chat-finalization-boundary";
  if (selectedExecution && !terminalExecution || root.ingestion_joint_generation != null ||
      root.ingestion_checkpoints != null && Object.keys(row(root.ingestion_checkpoints)).length) {
    throw new Error("Mini identity copy cannot rebind a selected execution or ingestion continuation yet.");
  }
  const targetInfo = await lstat(targetEngine);
  if (!targetInfo.isDirectory() || targetInfo.isSymbolicLink()) return fail("private rebind engine directory");
  const staging = await mkdtemp(join(targetEngine, ".mini-rebind-"));
  const metadataPath = join(staging, "brain.json"), stateDirectory = join(targetEngine, "state");
  const paths = { boundaryDirectory: targetEngine, metadataPath, stateDirectory };
  const checkWrite = async (file: string, contents: Buffer) => {
    options.signal?.throwIfAborted(); await options.checkDisk?.(contents.length);
    await ensureDiskReserve(targetEngine, contents.length); await writeMutableFileIsolated(file, contents);
  };
  try {
    await checkWrite(metadataPath, read.raw);
    const copied = await readSavedMiniRuntimeShapeFromPaths(paths, sourceId, options);
    if (copied.metadataSha256 !== proof.metadataSha256 || copied.stateGeneration !== proof.stateGeneration) return fail("private rebind MSS selection");
    const oldManifest = join(stateDirectory, `generations/${proof.stateGeneration}/manifest.json`);
    const generation = await readWholeBrainCatalogMetadata(oldManifest, options,
      { bytes: (await lstat(oldManifest)).size, sha256: String(pointer.generationManifestSha256) });
    const data = row(generation.value), roles = row(data.roles);
    const replay = join(stateDirectory, "replay.sqlite3"), replayInfo = await lstat(replay);
    if (!replayInfo.isFile() || replayInfo.isSymbolicLink()) return fail("private rebind replay owner");
    verifyPortableReplaySqlite(replay, data.replay);
    const plasticity = await reboundRole(stateDirectory, staging, "plasticity", row(roles.plasticity), sourceId, targetId, options);
    const optimizer = await reboundRole(stateDirectory, staging, "optimizer", row(roles.optimizer), sourceId, targetId, options);
    const { sha256: generationSha, raw: next } = rewriteGenerationIdentity(generation.raw, targetId, plasticity, optimizer);
    const nextPointer = { ...pointer, activeGeneration: generationSha, contentSha256: generationSha,
      generationManifest: `generations/${generationSha}/manifest.json`, generationManifestSha256: digest(next) };
    await checkWrite(join(stateDirectory, nextPointer.generationManifest), next);
    const rootEdits = new Map([
      [JSON.stringify(["brain_id"]), JSON.stringify(targetId)],
      [JSON.stringify(["mutable_state"]), wholeBrainCatalogCanonical(nextPointer)],
      [JSON.stringify(["mini_application_checkpoint"]), wholeBrainCatalogCanonical({ ...receipt, generationSha256: generationSha })],
      [JSON.stringify(["files", "plasticity"]), JSON.stringify("state/" + plasticity.path)]
    ]);
    if (targetName !== undefined) for (const field of [["name"], ["config", "name"]]) rootEdits.set(JSON.stringify(field), JSON.stringify(targetName));
    const rewritten = rewriteNativeJsonValues(read.raw.toString("utf8"), rootEdits);
    await checkWrite(metadataPath, Buffer.from(rewritten));
    const replacement = await readSavedMiniArchiveJournal(paths, targetId, options);
    if (replacement.parameterChecksum !== proof.parameterChecksum || replacement.miniState.coreSha256 !== proof.miniState.coreSha256 ||
        replacement.descriptor.sha256 !== proof.descriptor.sha256 || replacement.currentContextTokens !== proof.currentContextTokens) {
      return fail("changed native weights or geometry after identity rebind");
    }
    await checkWrite(join(stateDirectory, "manifest.json"), Buffer.from(wholeBrainCatalogCanonical(nextPointer)));
    return rewritten;
  } finally { await rm(staging, { recursive: true, force: true }); }
}
