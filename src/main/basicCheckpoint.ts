/** Read the actual selected solo6/connected7 Basic MSS and all role hashes without loading a model. */
import { createHash } from "node:crypto";
import { constants } from "node:fs";
import { lstat, open, realpath } from "node:fs/promises";
import { join, relative } from "node:path";
import { readBasicPersistedResourceCensus, assertBasicPersistedCensusCurrent, tensorHeaderSource,
  basicSavedTensorRecords, validateBasicSavedNonweightClosure } from "./basicPersistedResourceCensus";
import { readWholeBrainCatalogMetadata, admitWholeBrainCatalogMemory, basicCatalogDataDigest,
  type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";
import { verifyPortableReplaySqlite } from "./portableReplayIntegrity";
import { canonicalBasicData, basicPackedOwnerPayload, validateBasicNativeArchitectureDescriptor } from "./basicNativeArchitecture";
import { validateBasicConnectedArchitectureDescriptor, type BasicConnectedOwnerData } from "./basicConnectedArchitecture";
import { basicConnectedSavedInventory } from "./basicConnectedSavedInventory";
import { basicSavedOwnerInventory } from "./basicSavedLayoutInventory";

type BirthRow = Record<string, unknown>;
const SHA = /^[a-f0-9]{64}$/, ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
function birthRow(value: unknown, keys: readonly string[]): BirthRow {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Basic7 birth is not closed DATA.");
  const row = value as BirthRow;
  if (Object.keys(row).length !== keys.length || keys.some(key => !Object.hasOwn(row, key)))
    throw new Error("Basic7 birth has another closed field set.");
  return row;
}
function birthInteger(value: unknown, minimum = 0): number {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < minimum)
    throw new Error("Basic7 birth has another exact epoch or FILE extent.");
  return value;
}
function birthHash(value: unknown): string {
  if (typeof value !== "string" || !SHA.test(value)) throw new Error("Basic7 birth has another raw digest.");
  return value;
}
function birthHead(value: unknown, sourceId: unknown, owners: readonly BasicConnectedOwnerData[]): BirthRow {
  const head = birthRow(value, ["format", "version", "sourceId", "sequence", "rngSha256", "owners"]);
  if (head.format !== "omni-basic-learning-head" || head.version !== 1 || head.sourceId !== sourceId
    || !Array.isArray(head.owners) || head.owners.length !== owners.length) throw new Error("Basic7 birth lost its original owner/head frontier.");
  birthInteger(head.sequence); birthHash(head.rngSha256);
  for (const [index, owner] of owners.entries()) {
    const item = birthRow(head.owners[index], ["name", "epoch", "streams"]);
    if (item.name !== owner.name) throw new Error("Basic7 birth reordered an original canonical owner.");
    birthInteger(item.epoch);
    const streams = birthRow(item.streams, ["_basic_codes", "_basic_scales_le",
      ...(owner.bias ? ["_basic_bias_codes", "_basic_bias_scales_le"] : [])]);
    Object.values(streams).forEach(birthHash);
  }
  return head;
}

/** Exact Python parse_basic_connected_birth DATA contract. No genesis replay,
 * model/Source issuer, identity-chain exception, or current-head grant. */
export function assertBasicConnectedBirthData(value: unknown, descriptorValue: unknown): void {
  const descriptor = validateBasicConnectedArchitectureDescriptor(descriptorValue);
  // Reject accessors/foreign objects, sparse arrays, floats and invalid UTF8
  // before reading this closed integer/string/bool provenance tree.
  canonicalBasicData(value);
  const birth = birthRow(value, ["format", "version", "sourceId", "constructorSha256", "connectedDescriptorSha256",
    "learningHead", "rngBank", "parents", "torchVersion", "byteOrder"]);
  if (birth.format !== "omni-basic-connected-birth" || birth.version !== 1 || typeof birth.sourceId !== "string" || !ID.test(birth.sourceId)
    || birth.constructorSha256 !== createHash("sha256").update(canonicalBasicData(descriptor), "utf8").digest("hex")
    || birth.connectedDescriptorSha256 !== descriptor.connectedDescriptorSha256 || birth.byteOrder !== "little"
    || typeof birth.torchVersion !== "string" || !birth.torchVersion || !Array.isArray(birth.parents)
    || birth.parents.length !== descriptor.regions.length) throw new Error("Basic7 birth replaced its original connected constructor/ancestry.");
  const head = birthHead(birth.learningHead, birth.sourceId, descriptor.owners);
  if (head.sequence !== 0) throw new Error("Basic7 birth cannot be replaced by a later current learned head.");
  const originals = new Map<string, BirthRow>();
  for (const [index, region] of descriptor.regions.entries()) {
    const parent = birthRow(birth.parents[index], ["regionId", "sourceId", "metadataSha256", "stateGeneration",
      "generationManifestSha256", "domainSha256", "birthSha256", "learningHead", "roles"]);
    for (const key of ["regionId", "sourceId", "metadataSha256", "stateGeneration", "generationManifestSha256", "domainSha256", "birthSha256"] as const)
      if (parent[key] !== region[key]) throw new Error("Basic7 birth changed a preserved parent FILE association.");
    const parentHead = birthHead(parent.learningHead, parent.sourceId, region.owners);
    const roles = birthRow(parent.roles, ["core", "plasticity", "optimizer"]);
    for (const role of Object.values(roles)) {
      const spec = birthRow(role, ["sha256", "bytes"]); birthHash(spec.sha256); birthInteger(spec.bytes, 10);
    }
    for (const item of parentHead.owners as BirthRow[]) originals.set(`decoder.regions.${index}.` + item.name, item);
  }
  for (const [index, owner] of descriptor.owners.entries()) {
    const item = (head.owners as BirthRow[])[index]!, before = originals.get(owner.name);
    if (owner.sourceName !== null ? !before || item.epoch !== before.epoch
      || canonicalBasicData(item.streams) !== canonicalBasicData(before.streams) : before !== undefined || item.epoch !== 0)
      throw new Error("Basic7 birth changed an original parent pair or a genuinely new connection's genesis epoch.");
  }
  const bank = birthRow(birth.rngBank, ["format", "version", "streams"]), expected = ["root", ...descriptor.rngBank.regions.map(item => item.streamId)];
  if (bank.format !== "omni-basic-connected-rng-bank-state" || bank.version !== 1 || !Array.isArray(bank.streams)
    || bank.streams.length !== expected.length) throw new Error("Basic7 birth lost its original RNG bank.");
  for (const [index, id] of expected.entries()) {
    const stream = birthRow(bank.streams[index], ["streamId", "key", "bytes", "sha256"]);
    const bytes = birthInteger(stream.bytes, 1); birthHash(stream.sha256);
    if (stream.streamId !== id || stream.key !== (id === "root" ? "state.basic_private_rng" : "state.basic_connected_rng." + id)
      || bytes > 65536 || index === 0 && stream.sha256 !== head.rngSha256)
      throw new Error("Basic7 birth reordered/reseeded an original CPU RNG stream.");
    const original = descriptor.rngBank.regions[index - 1];
    if (original && ["key", "bytes", "sha256"].some(key => stream[key] !== original[key as keyof typeof original]))
      throw new Error("Basic7 birth replaced mapped original RNG bytes.");
  }
}

/** Actual selected/extracted role FILE-DATA proof. Reuses the census's
 * proportional bounded header reader, then hashes that SAME original file
 * identity. This does not issue a census, genesis, model or neural Source. */
export async function verifyBasicMssRoleFile(engine: string, metadata: Record<string, unknown>, generation: Record<string, unknown>,
  role: "core" | "plasticity" | "optimizer", sourcePath: string, sourceIds: readonly string[], options: WholeBrainCatalogReadOptions): Promise<void> {
  const config = metadata.config as BirthRow;
  const connected = (config.native_architecture as BirthRow).formatVersion === 7
    ? basicConnectedSavedInventory(config.native_architecture, metadata.basicNativeDomain, metadata.connected_layout) : undefined;
  const descriptor = connected?.descriptor ?? validateBasicNativeArchitectureDescriptor(config.native_architecture);
  const domain = connected?.domain ?? birthRow(metadata.basicNativeDomain, ["format", "version", "sourceId", "constructor", "learningHead",
    "memory", "routerViews", "activity", "controls", ...((metadata.basicNativeDomain as BirthRow).growth === undefined ? [] : ["growth"])]);
  const brainId = domain.sourceId as string, streams = new Map<string, { bytes: number }>(connected?.streams);
  const controls = connected?.controls ?? basicSavedTensorRecords(domain.controls), activity = connected?.activity ?? basicSavedTensorRecords(domain.activity);
  if (typeof brainId !== "string" || !ID.test(brainId) || metadata.brain_id !== brainId)
    throw new Error("Basic role belongs to another actual saved Root.");
  if (!connected && descriptor.formatVersion === 6) {
    if (domain.format !== "omni-basic-native-domain-state" || domain.version !== 1) throw new Error("Basic6 role lost its actual native MSS DATA.");
    const saved = basicSavedOwnerInventory(descriptor, domain), declarations = new Map(saved.owners.map(owner => [owner.qualifiedName, owner]));
    validateBasicSavedNonweightClosure(descriptor, domain, controls, activity);
    const head = birthRow(domain.learningHead, ["format", "version", "sourceId", "sequence", "rngSha256", "owners"]);
    if (head.format !== "omni-basic-learning-head" || head.version !== 1 || head.sourceId !== brainId || !Array.isArray(head.owners)
      || head.owners.length !== declarations.size) throw new Error("Basic6 role lost its exact actual owner/private-RNG head.");
    birthInteger(head.sequence); birthHash(head.rngSha256);
    const seen = new Set<string>();
    for (const value of head.owners) {
      const item = birthRow(value, ["name", "epoch", "streams"]), owner = typeof item.name === "string" ? declarations.get(item.name) : undefined;
      if (!owner || seen.has(owner.qualifiedName)) throw new Error("Basic6 role aliases/omits an actual current owner.");
      seen.add(owner.qualifiedName); birthInteger(item.epoch);
      const layout = basicPackedOwnerPayload(owner.rows, owner.columns, owner.bias), lengths = {
        _basic_codes: layout.weights.codeBytes, _basic_scales_le: layout.weights.scaleBytes,
        ...(layout.biasStream ? { _basic_bias_codes: layout.biasStream.codeBytes, _basic_bias_scales_le: layout.biasStream.scaleBytes } : {}) };
      const raw = birthRow(item.streams, Object.keys(lengths));
      for (const [key, bytes] of Object.entries(lengths)) { birthHash(raw[key]); streams.set(owner.qualifiedName + "." + key, { bytes }); }
    }
  }
  const expected = new Map<string, { dtype: string; shape: number[]; bytes: number }>();
  const host = new Set(["state.working_memory", "memory_lifecycle.afterimage_vectors", "state.starter_action_language_features",
    "state.starter_action_internal_features", "state.starter_action_targets"]);
  if (role === "core") {
    for (const [name, value] of streams) expected.set(name, { dtype: "U8", shape: [value.bytes], bytes: value.bytes });
    for (const [name, value] of controls) {
      if (expected.has(name)) throw new Error("Basic role aliases learned and nonweight fields.");
      expected.set(name, value);
    }
  } else if (role === "plasticity") {
    for (const [name, value] of activity) expected.set(name, value);
    for (const value of connected?.rng.values() ?? []) {
      if (expected.has(value.key)) throw new Error("Basic7 role aliases actual activity and original RNG-bank state.");
      expected.set(value.key, { dtype: "U8", shape: [value.bytes], bytes: value.bytes });
    }
  } else {
    const empty = { type: "dict", items: [[{ type: "scalar", value: "state" }, { type: "dict", items: [] }],
      [{ type: "scalar", value: "param_groups" }, { type: "list", items: [] }]] };
    if (canonicalBasicData(generation.optimizerStructure) !== canonicalBasicData(empty))
      throw new Error("Basic7 cannot transport a floating learned master/optimizer fallback.");
  }
  const spec = (generation.roles as BirthRow)[role] as BirthRow;
  const expectedNames = new Set(expected.keys());
  if (!connected && role === "plasticity") expectedNames.add("state.basic_private_rng");
  const selected = await tensorHeaderSource(engine, spec, options, expectedNames, {
    brainId, role, sourceIds, sourcePath: relative(engine, sourcePath), ...(role === "plasticity" ? { optionalNames: host } : {}) });
  for (const [name, actual] of selected.tensors) {
    if (!connected && role === "plasticity" && name === "state.basic_private_rng") {
      if (actual.dtype !== "U8" || actual.shape.length !== 1 || actual.bytes < 1 || actual.bytes > 65536)
        throw new Error("Basic6 role lost its actual bounded original CPU RNG state.");
      continue;
    }
    const declared = expected.get(name);
    if (!declared && (role !== "plasticity" || !host.has(name)) || declared && (actual.dtype !== declared.dtype
      || actual.bytes !== declared.bytes || canonicalBasicData(actual.shape) !== canonicalBasicData(declared.shape)))
      throw new Error("Basic7 role headers changed their actual code/F16/control/activity/RNG closure.");
    const width = name === "state.working_memory" || name === "memory_lifecycle.afterimage_vectors" ? descriptor.shape.vsaDimensions
      : name === "state.starter_action_language_features" || name === "state.starter_action_internal_features" ? descriptor.shape.dModel : undefined;
    if (role === "plasticity" && width !== undefined && (actual.dtype !== "F32" || actual.shape.length !== 2 || actual.shape[1] !== width)
      || role === "plasticity" && name === "state.starter_action_targets" && (actual.dtype !== "I64" || actual.shape.length !== 1))
      throw new Error("Basic7 host role vectors changed their actual coordinate geometry.");
  }
  await admitWholeBrainCatalogMemory(options, 65536, "Basic7 portable role hash window");
  const witness = selected.witness, stamp = (value: { dev: bigint; ino: bigint; size: bigint; mtimeNs: bigint; ctimeNs: bigint }) =>
    [value.dev, value.ino, value.size, value.mtimeNs, value.ctimeNs].join(":");
  const handle = await open(witness.path, constants.O_RDONLY | (process.platform === "win32" ? 0 : constants.O_NOFOLLOW));
  try {
    if (stamp(await handle.stat({ bigint: true })) !== witness.identity) throw new Error("Basic7 portable role changed after original header admission.");
    const digest = createHash("sha256");
    for await (const chunk of handle.createReadStream({ autoClose: false, start: 0, end: witness.bytes - 1, highWaterMark: 32768, signal: options.signal })) digest.update(chunk);
    if (digest.digest("hex") !== spec.sha256 || stamp(await handle.stat({ bigint: true })) !== witness.identity
      || stamp(await lstat(witness.path, { bigint: true })) !== witness.identity || await realpath(witness.path) !== witness.real)
      throw new Error("Basic7 portable role raw bytes or original FILE identity changed.");
  } finally { await handle.close(); }
}

/** Existing strict7 caller; generic6/7 archive readers use the named MSS API. */
export async function verifyBasicConnectedRoleFile(engine: string, metadata: Record<string, unknown>, generation: Record<string, unknown>,
  role: "core" | "plasticity" | "optimizer", sourcePath: string, sourceIds: readonly string[], options: WholeBrainCatalogReadOptions): Promise<void> {
  if (((metadata.config as BirthRow).native_architecture as BirthRow).formatVersion !== 7) throw new Error("Connected Basic role proof requires descriptor7.");
  await verifyBasicMssRoleFile(engine, metadata, generation, role, sourcePath, sourceIds, options);
}

export interface BasicCheckpointBinding {
  format: "omni-basic-neural-checkpoint-binding"; version: 1;
  stateGeneration: string; generationManifestSha256: string; domainSha256: string; birthSha256: string;
}
export interface BasicNeuralCheckpointReceipt {
  format: "omni-neural-checkpoint"; formatVersion: 3; brainId: string; operationId: string; committed: true; createdAt: string;
  parameterChecksum: string; metadataSha256: string; basicState: BasicCheckpointBinding;
  reusedCommittedParent: boolean; newGenerationCreated: boolean; snapshotCreated: false;
}
export function checkedBasicCheckpointBinding(value: unknown): BasicCheckpointBinding {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid Basic MSS checkpoint binding.");
  const row = value as Record<string, unknown>;
  if (Object.keys(row).sort().join(",") !== "birthSha256,domainSha256,format,generationManifestSha256,stateGeneration,version" ||
      row.format !== "omni-basic-neural-checkpoint-binding" || row.version !== 1 ||
      [row.stateGeneration, row.generationManifestSha256, row.domainSha256, row.birthSha256].some(x => typeof x !== "string" || !/^[a-f0-9]{64}$/.test(x)))
    throw new Error("Basic checkpoint has another exact native MSS identity.");
  return structuredClone(row) as unknown as BasicCheckpointBinding;
}
export async function basicCheckpointSource(engine: string, brainId: string, options: WholeBrainCatalogReadOptions = {}):
Promise<{ metadataSha256: string; parameterChecksum: string; basicState: BasicCheckpointBinding }> {
  // Use one original engine resolution and bind this second Root read to the
  // privately issued census BEFORE following any path from its JSON. A later
  // same-name Root cannot redirect a checkpoint read outside that selection.
  const sourceEngine = await realpath(engine);
  const census = await readBasicPersistedResourceCensus(sourceEngine, brainId, options);
  const rootPath = join(sourceEngine, "brain.json"), rootInfo = await lstat(rootPath, { bigint: true });
  if (!rootInfo.isFile() || rootInfo.isSymbolicLink() || rootInfo.size > BigInt(Number.MAX_SAFE_INTEGER))
    throw new Error("Basic checkpoint Root lost its original regular-file extent.");
  const root = await readWholeBrainCatalogMetadata(rootPath, options,
    { bytes: Number(rootInfo.size), sha256: census.metadataSha256 });
  const metadata = root.value as Record<string, any>, pointer = metadata.mutable_state;
  if (census.descriptor.formatVersion === 7) assertBasicConnectedBirthData(metadata.basicBirth, census.descriptor);
  const manifest = await readWholeBrainCatalogMetadata(join(sourceEngine, "state", pointer.generationManifest), options,
    { bytes: (await lstat(join(sourceEngine, "state", pointer.generationManifest))).size, sha256: pointer.generationManifestSha256 });
  const generation = manifest.value as Record<string, any>;
  await admitWholeBrainCatalogMemory(options, 65536, "Basic checkpoint role hash window");
  const stamp = (value: { dev: bigint; ino: bigint; size: bigint; mtimeNs: bigint; ctimeNs: bigint }) =>
    [value.dev, value.ino, value.size, value.mtimeNs, value.ctimeNs].join(":");
  for (const role of ["core", "plasticity", "optimizer"]) {
    const spec = generation.roles[role], sha = String(spec.sha256);
    if (!/^[a-f0-9]{64}$/.test(sha) || spec.path !== `blobs/${sha}.safetensors`) throw new Error("Basic checkpoint has another role hash path.");
    const path = join(sourceEngine, "state", spec.path), info = await lstat(path, { bigint: true }), actual = await realpath(path);
    if (!info.isFile() || info.isSymbolicLink() || info.size !== BigInt(spec.bytes)) throw new Error("Basic checkpoint role is not its exact immutable file.");
    const handle = await open(path, constants.O_RDONLY | (process.platform === "win32" ? 0 : constants.O_NOFOLLOW));
    try {
      if (stamp(await handle.stat({ bigint: true })) !== stamp(info)) throw new Error("Basic checkpoint role changed before its actual FD read.");
      const hash = createHash("sha256");
      for await (const data of handle.createReadStream({ autoClose: false, start: 0, end: Number(info.size) - 1, highWaterMark: 32768, signal: options.signal })) hash.update(data);
      if (hash.digest("hex") !== sha || stamp(await handle.stat({ bigint: true })) !== stamp(info) ||
          stamp(await lstat(path, { bigint: true })) !== stamp(info) || await realpath(path) !== actual)
        throw new Error("Basic checkpoint role raw bytes or original FD/path identity changed.");
    } finally { await handle.close(); }
    await assertBasicPersistedCensusCurrent(census);
  }
  verifyPortableReplaySqlite(join(sourceEngine, "state", "replay.sqlite3"), generation.replay);
  const checksum = generation.metadata.parameterChecksum;
  if (typeof checksum !== "string" || !/^[a-f0-9]{64}$/.test(checksum)) throw new Error("Basic checkpoint lacks its actual saved canonical checksum.");
  await assertBasicPersistedCensusCurrent(census);
  if (createHash("sha256").update(root.raw).digest("hex") !== census.metadataSha256) throw new Error("Basic checkpoint Root changed during saved-source selection.");
  return { metadataSha256: census.metadataSha256, parameterChecksum: checksum,
    basicState: { format: "omni-basic-neural-checkpoint-binding", version: 1, stateGeneration: pointer.activeGeneration,
      generationManifestSha256: pointer.generationManifestSha256, domainSha256: basicCatalogDataDigest(metadata.basicNativeDomain),
      birthSha256: basicCatalogDataDigest(metadata.basicBirth) } };
}
