/** Current connected Basic7 geometry DATA, not a loaded Source or fit grant. */
import { basicPackedOwnerPayload, canonicalBasicData, type BasicOwnerDeclarationData } from "./basicNativeArchitecture";
import type { BasicBrainShape } from "./basicNativeArchitecture";
import { validateBasicConnectedArchitectureDescriptor, validateBasicConnectedOwner,
  type BasicConnectedArchitectureDescriptor } from "./basicConnectedArchitecture";
import { basicSavedMemoryOwners, basicSavedRow as row, basicSavedInteger as integer,
  basicSavedFields as fields, type BasicSavedRow } from "./basicSavedLayoutInventory";
import type { GroundUpArchitectureProfile } from "./omniArchitectureProfile";
import { basicConnectedGrowthData } from "./basicConnectedGrowthData";

const SHA = /^[a-f0-9]{64}$/, ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const MODULE = /^[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*$/;
const add = (a: number, b: number) => integer(a + b, "connected sum");
const same = (a: unknown, b: unknown) => canonicalBasicData(a) === canonicalBasicData(b);
const hash = (value: unknown): string => {
  if (typeof value !== "string" || !SHA.test(value)) throw new Error("Basic7 current DATA has another digest.");
  return value;
};
export interface BasicConnectedTensorData { dtype: string; shape: number[]; bytes: number; sha256: string }
// These are real persistent buffers of the EXISTING joined heads, not new
// learned projections. Row frontiers may grow through the original admitted
// route publisher; immutable feature/key widths and counter types may not.
const ROOT_HEAD_CONTROLS = [
  ["decoder.tool_route_head.route_keys", "U8", [0, 32]],
  ["decoder.tool_route_head.route_features", "F32", [0, 1024]],
  ["decoder.tool_route_head.training_steps", "I64", []],
  ["decoder.tool_route_head.internal_training_steps", "I64", []],
  ["decoder.tool_route_head.experience_updates", "I64", []],
  ["decoder.tool_route_head.experience_event_keys", "U8", [0, 32]],
  ["decoder.tool_route_head.null_features", "F32", [1024]],
  ["decoder.action_argument_head.training_steps", "I64", []],
  ["decoder.action_argument_head.grounded_steps", "I64", []],
  ["decoder.action_argument_head.route_keys", "U8", [0, 32]],
  ["decoder.action_argument_head.grounded_route_updates", "I64", [0]],
] as const;
export type BasicConnectedSavedResourceProfile = Omit<GroundUpArchitectureProfile,
  "format" | "origin" | "nativeArchitecture" | "exactPackedProjectionParameterCount" | "exactPackedTableParameterCount"> & {
  format: "omni-basic-connected-resource-profile";
  origin: "preserved-native-parent-regions";
  architectureChoice: "basic";
  sharedScaleBytes: number;
  nativeArchitecture: BasicConnectedArchitectureDescriptor;
};

/** The same finite CPU activity convention used by solo6, applied to ACTUAL
 * retained leaf shapes plus the actual new root liquid cell. No resealed
 * fresh6 model, learned decode, throughput result or exact RSS is implied. */
export function basicConnectedForwardReserve(root: Pick<BasicBrainShape, "dModel" | "liquidMode" | "liquidSteps">,
  leaves: readonly BasicBrainShape[], owners: readonly BasicOwnerDeclarationData[],
  retainedCells: readonly Pick<BasicBrainShape, "dModel" | "liquidMode" | "liquidSteps">[] = []): number {
  const samples = 8;
  const liquid = (shape: typeof root) => {
    const d = integer(shape.dModel, "liquid width", 1), steps = integer(shape.liquidSteps, "solver steps", 1);
    return integer(shape.liquidMode === "ltc"
      ? 524288 + 4 * (32 * samples * 2 * d + (128 + 96 * steps) * samples * d) + 8 * samples * d
      : 262144 + 32 * samples * 2 * d * 4 + 128 * samples * d * 4 + 8 * samples * d, "liquid activity envelope");
  };
  let result = Math.max(65536, liquid(root));
  for (const shape of retainedCells) result = Math.max(result, liquid(shape));
  for (const shape of leaves) {
    const spatial = Math.max(integer(shape.imageSize ** 2 * shape.videoFrames, "video activity"), integer(shape.audioSamples, "audio activity"));
    result = Math.max(result, liquid(shape), integer(64 * samples * spatial * Math.max(3, 2 * shape.modalityChannels) + 65536 + 160 + 2208, "media activity envelope"));
  }
  for (const owner of owners) result = Math.max(result, integer(2 * samples * owner.columns * 4 + samples * owner.rows * 4
    + (owner.bias ? 4 * samples * (owner.rows + 1) : 0) + 160 + 2 * 4096 + 2 * 256, "native read/bias activity"));
  return result;
}

/** Actual same-domain reservations, with the source-proven requestCount <=
 * packedOwnerCount bound named explicitly. Parent FD/JSON transfer promises
 * are construction-only, not duplicated resident learned domains. */
export function basicConnectedControlReserve(owners: readonly BasicOwnerDeclarationData[], nonweightBytes: number,
  rngBytes: number, memoryTopologyBytes: readonly number[]) {
  integer(nonweightBytes, "connected nonweight bytes"); integer(rngBytes, "complete RNG bank bytes", 1);
  let namespaceUnits = 1;
  for (const owner of owners) namespaceUnits = add(namespaceUnits, owner.qualifiedName.split(".").length);
  const domainControlBytes = integer(6 * 65536 + owners.length * 16384 + namespaceUnits * 2048, "single domain controls");
  const constructorAuxiliaryUpperBoundBytes = integer(65536 + 2 * nonweightBytes + 4096 * owners.length + 4 * rngBytes, "constructor auxiliary bound");
  const memoryControlBytes = memoryTopologyBytes.reduce((sum, bytes) => add(sum,
    integer(16384 + (integer(bytes, "memory topology") ? 3 * bytes + 4096 : 0), "memory controls")), 0);
  const ownerControlBytes = integer(owners.length * 65536 + domainControlBytes + constructorAuxiliaryUpperBoundBytes + memoryControlBytes, "connected source/control custody");
  return { domainControlBytes, constructorAuxiliaryUpperBoundBytes, memoryControlBytes, ownerControlBytes,
    requestCountUpperBound: owners.length, requestCountIsUpperBound: true as const };
}

export function basicConnectedTensorRecords(raw: unknown): Map<string, BasicConnectedTensorData> {
  if (!Array.isArray(raw)) throw new Error("Basic7 tensor records must be finite ordered DATA.");
  const result = new Map<string, BasicConnectedTensorData>(); let previous = "";
  const types: Record<string, [string, number]> = { "torch.uint8": ["U8", 1], "torch.float32": ["F32", 4],
    "torch.int64": ["I64", 8], "torch.bool": ["BOOL", 1] };
  for (const value of raw) {
    const item = row(value); fields(item, ["key", "dtype", "shape", "bytes", "sha256"], "connected tensor");
    if (typeof item.key !== "string" || item.key <= previous || typeof item.dtype !== "string"
      || !Object.hasOwn(types, item.dtype) || !Array.isArray(item.shape) || item.shape.length > 2)
      throw new Error("Basic7 current tensor names/dtypes/ranks are not closed.");
    const [dtype, width] = types[item.dtype]!, shape = item.shape.map(n => integer(n, "tensor dimension"));
    const bytes = integer(shape.reduce((n, size) => integer(n * size, "tensor product"), 1) * width, "tensor bytes");
    if (item.bytes !== bytes) throw new Error("Basic7 current tensor record miscounts its physical extent.");
    result.set(item.key, { dtype, shape, bytes, sha256: hash(item.sha256) }); previous = item.key;
  }
  return result;
}

/** Joined-head birth unions can deduplicate rows, but the real constructor
 * prepays the SUM of direct-child rows before it can inspect those bytes.
 * Keep persistent bytes exact; only the auxiliary admission uses this bound.
 */
export function basicConnectedDerivedControlExtra(controls: ReadonlyMap<string, BasicConnectedTensorData>,
  heads: readonly { prefix: string; regions: number }[]): number {
  let result = 0;
  for (const { prefix, regions } of heads) {
    integer(regions, "connected head regions", 1);
    let toolRows = 0, argumentRows = 0;
    for (let index = 0; index < regions; index++) {
      const child = `${prefix}.regions.${index}.decoder.`;
      const tool = controls.get(child + "tool_route_head.route_keys"), argument = controls.get(child + "action_argument_head.route_keys");
      if (!tool || !argument) throw new Error("Basic7 derived control bound omitted an actual child head.");
      toolRows = add(toolRows, integer(tool.shape[0], "child tool rows"));
      argumentRows = add(argumentRows, integer(argument.shape[0], "child argument rows"));
    }
    const tool = controls.get(prefix + ".tool_route_head.route_keys"), argument = controls.get(prefix + ".action_argument_head.route_keys");
    if (!tool || !argument) throw new Error("Basic7 derived control bound omitted its actual joined head.");
    // Legitimate post-birth route publication can exceed the original union;
    // those actual saved rows are never shrunk to an ancestral row count.
    result = add(result, integer(Math.max(0, toolRows - integer(tool.shape[0], "joined tool rows")) * (32 + 4096)
      + Math.max(0, argumentRows - integer(argument.shape[0], "joined argument rows")) * (32 + 8), "derived head auxiliary difference"));
  }
  return result;
}

/** Exact Python retained_activity_key mapping, including the ENTIRE nested suffix. */
export function basicConnectedRetainedActivityKey(index: number, regionId: string, key: string): string {
  integer(index, "region index");
  if (!ID.test(regionId) || !key) throw new Error("Basic7 retained activity escaped its actual namespace.");
  if (key === "state.liquid") return `state.basic_connected_activity.${regionId}.liquid`;
  if (key === "basic.memory.structure") return `basic.connected_memory.${regionId}.structure`;
  for (const prefix of ["state.basic_router_activity.", "basic.cfc_activity.", "basic.ltc_activity."])
    if (key.startsWith(prefix)) return prefix + `decoder.regions.${index}.` + key.slice(prefix.length);
  for (const prefix of ["state.basic_connected_activity.", "basic.connected_memory."])
    if (key.startsWith(prefix)) return prefix + regionId + "." + key.slice(prefix.length);
  if (!MODULE.test(key)) throw new Error("Basic7 retained activity escaped its actual qualified field.");
  return `decoder.regions.${index}.` + key;
}

export function basicConnectedSavedInventory(descriptorValue: unknown, domainValue: unknown, connectedLayout?: unknown) {
  const descriptor = validateBasicConnectedArchitectureDescriptor(descriptorValue), domain = row(domainValue);
  fields(domain, ["format", "version", "sourceId", "constructor", "ownerLayouts", "learningHead", "memory",
    "regionalMemories", "routerViews", "activity", "controls", "rngBank", ...(Object.hasOwn(domain, "growth") ? ["growth"] : [])], "connected domain");
  if (domain.format !== "omni-basic-native-connected-domain-state" || domain.version !== 1 || typeof domain.sourceId !== "string"
    || !ID.test(domain.sourceId) || !same(domain.constructor, descriptor) || !Array.isArray(domain.ownerLayouts))
    throw new Error("Basic7 current domain replaced its actual constructor/source frontier.");
  const layouts = domain.ownerLayouts.map(validateBasicConnectedOwner), byName = new Map(layouts.map(value => [value.name, value]));
  if (byName.size !== layouts.length || !layouts.length) throw new Error("Basic7 current owner names alias/omit canonical storage.");
  for (const original of descriptor.owners) if (!same(byName.get(original.name), original))
    throw new Error("Basic7 current owner frontier dropped/replaced an original retained/new-bridge owner.");
  const growth = basicConnectedGrowthData(descriptor.owners, layouts, domain.growth, connectedLayout, descriptor.napMemory);
  const head = row(domain.learningHead); fields(head, ["format", "version", "sourceId", "sequence", "rngSha256", "owners"], "connected head");
  if (head.format !== "omni-basic-learning-head" || head.version !== 1 || head.sourceId !== domain.sourceId
    || !Array.isArray(head.owners) || head.owners.length !== layouts.length) throw new Error("Basic7 head has another owner/source frontier.");
  integer(head.sequence, "sequence"); hash(head.rngSha256);
  const streams = new Map<string, { bytes: number; sha256: string }>();
  for (const [index, owner] of layouts.entries()) {
    const item = row(head.owners[index]); fields(item, ["name", "epoch", "streams"], "connected head owner");
    if (item.name !== owner.name) throw new Error("Basic7 current owner/head order differs.");
    integer(item.epoch, "owner epoch");
    const layout = basicPackedOwnerPayload(owner.rows, owner.columns, owner.bias), recorded = row(item.streams);
    const lengths = { _basic_codes: layout.weights.codeBytes, _basic_scales_le: layout.weights.scaleBytes,
      ...(layout.biasStream ? { _basic_bias_codes: layout.biasStream.codeBytes, _basic_bias_scales_le: layout.biasStream.scaleBytes } : {}) };
    fields(recorded, Object.keys(lengths), "connected owner streams");
    for (const [suffix, bytes] of Object.entries(lengths)) streams.set(owner.name + "." + suffix, { bytes, sha256: hash(recorded[suffix]) });
  }
  const bank = row(domain.rngBank); fields(bank, ["format", "version", "streams"], "connected RNG state");
  if (bank.format !== "omni-basic-connected-rng-bank-state" || bank.version !== 1 || !Array.isArray(bank.streams))
    throw new Error("Basic7 RNG bank has another state protocol.");
  const rng = new Map<string, { key: string; bytes: number; sha256: string }>();
  for (const value of bank.streams) {
    const item = row(value); fields(item, ["streamId", "key", "bytes", "sha256"], "connected RNG stream");
    if (typeof item.streamId !== "string" || !ID.test(item.streamId) || rng.has(item.streamId)
      || item.key !== (item.streamId === "root" ? "state.basic_private_rng" : "state.basic_connected_rng." + item.streamId))
      throw new Error("Basic7 current RNG namespace is aliased/reseeded.");
    const bytes = integer(item.bytes, "RNG bytes", 1); if (bytes > 65536) throw new Error("Basic7 RNG stream exceeds its actual bounded CPU state.");
    rng.set(item.streamId, { key: item.key as string, bytes, sha256: hash(item.sha256) });
  }
  const expectedRng = new Set(["root", ...descriptor.rngBank.regions.map(value => value.streamId)]);
  if (rng.size !== expectedRng.size || [...expectedRng].some(id => !rng.has(id)) || rng.get("root")?.sha256 !== head.rngSha256
    || layouts.some(owner => !rng.has(owner.rngStream)) || descriptor.rngBank.regions.some(value => rng.get(value.streamId)?.bytes !== value.bytes))
    throw new Error("Basic7 current head/owners lost their exact original RNG-bank membership.");
  const controls = basicConnectedTensorRecords(domain.controls), activity = basicConnectedTensorRecords(domain.activity);
  for (const name of controls.keys()) if (activity.has(name) || streams.has(name)) throw new Error("Basic7 canonical/control/activity roles alias.");
  if (!Array.isArray(domain.regionalMemories) || !Array.isArray(domain.routerViews)) throw new Error("Basic7 lost its actual memory/router DATA.");
  const memoryNames = new Set<string>(), memoryStructures = new Map<string, number>(); let memoryTopologyBytes = 0;
  const memory = (value: unknown, path: string, structureKey: string, dimensions: number, seed?: number): void => {
    const record = row(value), owners = record.owners;
    if (!Array.isArray(owners)) throw new Error("Basic7 memory omitted its canonical tile declarations.");
    const normalized = owners.map(value => {
      const item = row(value);
      if (typeof item.name !== "string" || !item.name.startsWith(path + ".")) throw new Error("Basic7 memory tile escaped its structural namespace.");
      return { ...item, name: "memory" + item.name.slice(path.length) };
    });
    const declared = basicSavedMemoryOwners(dimensions, seed ?? integer(record.seed, "memory semantic seed"), { ...record, owners: normalized });
    for (const owner of declared) {
      const name = path + owner.qualifiedName.slice("memory".length), actual = byName.get(name);
      if (memoryNames.has(name) || !actual || actual.rows !== owner.rows || actual.columns !== owner.columns || actual.bias || actual.scaleBits !== 15360)
        throw new Error("Basic7 memory lacks its unique unit-FP16 actual allocated owner.");
      memoryNames.add(name);
    }
    const topology = integer(record.topologyBytes, "memory topology");
    if (memoryStructures.has(structureKey)) throw new Error("Basic7 memory structure namespaces alias.");
    memoryStructures.set(structureKey, topology); memoryTopologyBytes = add(memoryTopologyBytes, topology);
  };
  memory(domain.memory, "memory", "basic.memory.structure", descriptor.shape.vsaDimensions, descriptor.shape.seed);
  const memoryPaths = new Set<string>(), topMemories = new Set<string>();
  for (const value of domain.regionalMemories) {
    const item = row(value); fields(item, ["regionId", "modulePath", "structureKey", "descriptor"], "connected regional memory");
    const index = descriptor.regions.findIndex(region => region.regionId === item.regionId), source = descriptor.regions[index];
    if (!source || typeof item.modulePath !== "string" || !MODULE.test(item.modulePath) || memoryPaths.has(item.modulePath)
      || !item.modulePath.startsWith(`decoder.regions.${index}.`) || !item.modulePath.endsWith(".memory")
      || typeof item.structureKey !== "string"
      || !item.structureKey.startsWith(`basic.connected_memory.${source.regionId}.`) || !item.structureKey.endsWith(".structure"))
      throw new Error("Basic7 regional/nested memory lost its actual coordinate namespace.");
    const record = row(item.descriptor), top = item.modulePath === `decoder.regions.${index}.memory`;
    if (top && (item.structureKey !== `basic.connected_memory.${source.regionId}.structure` || record.dimensions !== source.vsaDimensions))
      throw new Error("Basic7 retained root memory changed its original width/key.");
    memory(item.descriptor, item.modulePath, item.structureKey, integer(record.dimensions, "regional memory width", 1));
    memoryPaths.add(item.modulePath); if (top) topMemories.add(source.regionId);
  }
  if (topMemories.size !== descriptor.regions.length) throw new Error("Basic7 omitted a retained root memory.");
  const routerNames = new Set<string>(); let routerBlocks = 0;
  for (const value of domain.routerViews) {
    const item = row(value); fields(item, ["kind", "modulePath", "ideaDim", "neurons", "leak", "threshold", "learningRate", "tauPre", "tauPost",
      "aPlus", "aMinus", "tileSize", "sharedScale", "dormant", "math", "blocks"], "connected router");
    if (item.kind !== "plain-sparse-router" || typeof item.modulePath !== "string" || !MODULE.test(item.modulePath) || routerNames.has(item.modulePath)
      || item.tileSize !== 64 || item.sharedScale !== 1 || item.dormant !== "exact-zero" || item.math !== "basic-plain-lif-stochastic-stdp-next-tick-v1"
      || !Array.isArray(item.blocks)) throw new Error("Basic7 router has another source-fixed plain geometry.");
    const neurons = integer(item.neurons, "router neurons", 1), width = integer(item.ideaDim, "router width", 1), limit = Math.ceil(neurons / 64);
    for (const [suffix, rows, columns] of [["input_projection", neurons, width], ["output_projection", width, neurons]] as const) {
      const actual = byName.get(item.modulePath + "." + suffix);
      if (!actual || actual.rows !== rows || actual.columns !== columns || !actual.bias) throw new Error("Basic7 router projection width disagrees with actual owners.");
    }
    let previous = -1;
    for (const key of item.blocks) {
      const match = typeof key === "string" ? /^r(0|[1-9][0-9]*)_c(0|[1-9][0-9]*)$/.exec(key) : null;
      if (!match) throw new Error("Basic7 router has an invalid sparse block.");
      const r = integer(Number(match[1]), "block row"), c = integer(Number(match[2]), "block column"), order = integer(r * limit + c, "block order");
      const actual = byName.get(item.modulePath + ".synapses.blocks." + key);
      if (r >= limit || c >= limit || order <= previous || !actual || actual.rows !== 64 || actual.columns !== 64 || actual.bias || actual.scaleBits !== 15360)
        throw new Error("Basic7 router block aliases/exceeds its actual plain owner.");
      previous = order; routerBlocks++;
    }
    routerNames.add(item.modulePath);
  }
  if (!routerNames.has("router")) throw new Error("Basic7 omitted its actual root router.");
  const owners: BasicOwnerDeclarationData[] = layouts.map(value => ({ qualifiedName: value.name, rows: value.rows, columns: value.columns, bias: value.bias }));
  let logicalParameters = 0, codeBytes = 0, scaleBytes = 0, payloadBytes = 0, maximumOwnerBytes = 0, maximumBufferBytes = 0, workspacePayloadBytes = 0;
  for (const owner of owners) {
    const layout = basicPackedOwnerPayload(owner.rows, owner.columns, owner.bias);
    logicalParameters = add(logicalParameters, layout.logicalParameters); payloadBytes = add(payloadBytes, layout.payloadBytes);
    codeBytes = add(codeBytes, add(layout.weights.codeBytes, layout.biasStream?.codeBytes ?? 0));
    scaleBytes = add(scaleBytes, add(layout.weights.scaleBytes, layout.biasStream?.scaleBytes ?? 0));
    maximumOwnerBytes = Math.max(maximumOwnerBytes, layout.payloadBytes);
    maximumBufferBytes = Math.max(maximumBufferBytes, layout.weights.codeBytes, layout.weights.scaleBytes, layout.biasStream?.codeBytes ?? 0, layout.biasStream?.scaleBytes ?? 0);
    if (owner.qualifiedName.endsWith(".global_workspace.latent_table.owner")) workspacePayloadBytes = add(workspacePayloadBytes, layout.payloadBytes);
  }
  return { descriptor, domain, owners, layouts, growth, controls, activity, streams, rng, memoryStructures, memoryTopologyBytes,
    memoryOwners: memoryNames.size, routerBlocks, logicalParameters, codeBytes, scaleBytes, payloadBytes, maximumOwnerBytes,
    maximumBufferBytes, workspacePayloadBytes, appendedOwners: owners.length - descriptor.owners.length };
}

/** Actual admitted parent metadata supplies the immutable nonweight field set.
 * Current row frontiers/activity are DATA; they never authorize a Source. */
export function requireBasicConnectedRetainedFields(inventory: ReturnType<typeof basicConnectedSavedInventory>,
  parents: ReadonlyMap<string, BasicSavedRow>): void {
  const expectedControls = new Map<string, { dtype: string; shape: readonly number[] }>(), expectedActivity = new Map<string, BasicConnectedTensorData>();
  for (const [key, dtype, shape] of ROOT_HEAD_CONTROLS) expectedControls.set(key, { dtype, shape });
  const memories = new Map<string, { key: string; dimensions: unknown; seed: unknown }>();
  const routers = new Map<string, BasicSavedRow>();
  for (const [index, source] of inventory.descriptor.regions.entries()) {
    const parent = parents.get(source.metadataSha256);
    if (!parent) throw new Error("Basic7 census omitted its actual retained parent metadata witness.");
    const old = row(parent.basicNativeDomain), native = row(row(parent.config).native_architecture);
    if (native.formatVersion !== source.formatVersion || old.sourceId !== source.sourceId) throw new Error("Basic7 parent metadata changed its actual architecture/source identity.");
    for (const [key, value] of basicConnectedTensorRecords(old.controls)) expectedControls.set(`decoder.regions.${index}.` + key, value);
    for (const [key, value] of basicConnectedTensorRecords(old.activity)) expectedActivity.set(basicConnectedRetainedActivityKey(index, source.regionId, key), value);
    const inheritedMemories = [{ modulePath: "memory", structureKey: "basic.memory.structure", descriptor: old.memory },
      ...(Array.isArray(old.regionalMemories) ? old.regionalMemories.map(value => row(value)) : [])];
    for (const value of inheritedMemories) {
      const record = row(value.descriptor);
      memories.set(`decoder.regions.${index}.` + value.modulePath, {
        key: basicConnectedRetainedActivityKey(index, source.regionId, String(value.structureKey)), dimensions: record.dimensions, seed: record.seed });
    }
    if (!Array.isArray(old.routerViews)) throw new Error("Basic7 retained parent omitted actual router DATA.");
    for (const value of old.routerViews) {
      const router = row(value); routers.set(`decoder.regions.${index}.` + router.modulePath, router);
    }
  }
  if ((inventory.domain.regionalMemories as unknown[]).length !== memories.size) throw new Error("Basic7 current state omitted/added an undeclared nested plain memory.");
  for (const value of inventory.domain.regionalMemories as unknown[]) {
    const memory = row(value), original = memories.get(String(memory.modulePath)), record = row(memory.descriptor);
    if (!original || original.key !== memory.structureKey || original.dimensions !== record.dimensions || original.seed !== record.seed)
      throw new Error("Basic7 nested memory changed its original coordinate/semantic cue identity.");
  }
  if ((inventory.domain.routerViews as unknown[]).length !== routers.size + 1) throw new Error("Basic7 current state omitted/added a retained router.");
  for (const value of inventory.domain.routerViews as unknown[]) {
    const router = row(value); if (router.modulePath === "router") continue;
    const original = routers.get(String(router.modulePath));
    if (!original || Object.keys(original).some(key => key !== "blocks" && key !== "modulePath" && !same(router[key], original[key])))
      throw new Error("Basic7 retained router changed its original nonweight dynamics/geometry.");
  }
  if (expectedControls.size !== inventory.controls.size) throw new Error("Basic7 core controls are not its actual preserved plus derived-head typed field set.");
  const dynamic = /\.(?:tool_route_head\.(?:route_keys|route_features|experience_event_keys)|action_argument_head\.(?:route_keys|grounded_route_updates))$/;
  for (const [key, expected] of expectedControls) {
    const actual = inventory.controls.get(key);
    if (!actual || actual.dtype !== expected.dtype || actual.shape.length !== expected.shape.length
      || !same(dynamic.test(key) ? actual.shape.slice(1) : actual.shape, dynamic.test(key) ? expected.shape.slice(1) : expected.shape))
      throw new Error("Basic7 preserved control changed its declared nonlearned geometry.");
  }
  for (const key of expectedControls.keys()) {
    const mate = key.endsWith(".tool_route_head.route_keys") ? key.replace(/route_keys$/, "route_features")
      : key.endsWith(".action_argument_head.route_keys") ? key.replace(/route_keys$/, "grounded_route_updates") : undefined;
    if (mate && inventory.controls.get(key)!.shape[0] !== inventory.controls.get(mate)?.shape[0]) throw new Error("Basic7 route controls have mismatched row frontiers.");
  }
  const allowed = new Set(expectedActivity.keys());
  const required = new Map<string, { dtype: string; shape: number[] }>([["state.liquid", { dtype: "F32", shape: [1, inventory.descriptor.shape.dModel] }]]);
  for (const value of inventory.domain.routerViews as unknown[]) {
    const router = row(value), path = router.modulePath as string, prefix = `state.basic_router_activity.${path}.`;
    const n = integer(router.neurons, "router neurons", 1);
    for (const key of ["population.membrane", "population.spike_count", "synapses.pre_trace", "synapses.post_trace"]) required.set(prefix + key, { dtype: "F32", shape: [n] });
    for (const key of ["synapses.plasticity_events", "synapses.decay_cycles", "active_prefix_neurons"]) required.set(prefix + key, { dtype: "I64", shape: [] });
    const ends = inventory.activity.get(prefix + "region_ends");
    if (!ends || ends.dtype !== "I64" || ends.shape.length !== 1 || ends.shape[0]! < 1 || ends.shape[0]! > n) throw new Error("Basic7 router activity has another physical partition extent.");
    allowed.add(prefix + "region_ends");
  }
  for (const [key, bytes] of inventory.memoryStructures) if (bytes) required.set(key, { dtype: "U8", shape: [bytes] });
  for (const [key, expected] of expectedActivity) {
    if (inventory.memoryStructures.has(key)) continue;
    const actual = inventory.activity.get(key);
    const variable = /^basic\.(?:cfc|ltc)_activity\./.test(key);
    if (!actual || actual.dtype !== expected.dtype || actual.shape.length !== expected.shape.length
      || !same(variable ? actual.shape.slice(1) : actual.shape, variable ? expected.shape.slice(1) : expected.shape))
      throw new Error("Basic7 retained activity changed its actual nonlearned coordinate geometry.");
  }
  // A previously unused retained cell may acquire its first actual recurrent
  // activity after merge. Derive each optional key from its real packed cell
  // owner, not a caller-provided arbitrary floating tensor name.
  for (const owner of inventory.owners) {
    const match = /^(.*liquid\.cell)\.(candidate|conductance)$/.exec(owner.qualifiedName);
    if (!match) continue;
    const key = `basic.${match[2] === "candidate" ? "cfc" : "ltc"}_activity.${match[1]}`, cell = inventory.activity.get(key);
    if (!cell) continue;
    if (cell.dtype !== "F32" || cell.shape.length !== 2 || cell.shape[0]! < 1 || cell.shape[1] !== owner.rows)
      throw new Error("Basic7 recurrent cell activity cannot be a floating learned master.");
    allowed.add(key);
  }
  for (const [key, expected] of required) {
    const actual = inventory.activity.get(key);
    if (!actual || actual.dtype !== expected.dtype || !same(actual.shape, expected.shape)) throw new Error("Basic7 activity omitted actual router/liquid/plain-memory state.");
    allowed.add(key);
  }
  if ([...inventory.activity.keys()].some(key => !allowed.has(key))) throw new Error("Basic7 activity contains undeclared floating/strength/plasticity fields.");
}
