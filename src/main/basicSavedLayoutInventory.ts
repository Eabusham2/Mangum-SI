/** Pure saved Basic geometry DATA. No file/model/Source or admission grant. */
import { basicPackedOwnerPayload, canonicalBasicData, type BasicBrainShape, type BasicNativeArchitectureDescriptor,
  type BasicOwnerDeclarationData } from "./basicNativeArchitecture";

export type BasicSavedRow = Record<string, unknown>;
export function basicSavedRow(value: unknown, label = "DATA"): BasicSavedRow {
  if (!value || typeof value !== "object" || Array.isArray(value) ||
      ![Object.prototype, null].includes(Object.getPrototypeOf(value))) throw new Error(`Basic saved ${label} is not plain DATA.`);
  return value as BasicSavedRow;
}
export function basicSavedInteger(value: unknown, label: string, minimum = 0): number {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < minimum) throw new Error(`Basic saved ${label} needs exact safe integers.`);
  return value;
}
export function basicSavedFields(row: BasicSavedRow, fields: readonly string[], label: string): void {
  if (Object.keys(row).length !== fields.length || fields.some(key => !Object.hasOwn(row, key))) throw new Error(`Basic saved ${label} has another closed field set.`);
}
const add = (a: number, b: number) => basicSavedInteger(a + b, "sum");
const mul = (a: number, b: number) => basicSavedInteger(a * b, "product");
const owner = (qualifiedName: string, rows: number, columns: number, bias = false): BasicOwnerDeclarationData => ({ qualifiedName, rows, columns, bias });

export interface BasicNapGrowthLevel { updateInterval: number; rank: number; experts: number }
export type BasicNapGrowthFrontier = Map<number, BasicNapGrowthLevel[]>;
export interface BasicNapContactGrowthData {
  format: "omni-basic-nap-contact-growth"; version: 1; feedForward: number; level: number; updateInterval: number; rank: number;
}

/** Validate a real append against the original per-FFN frontier, not a new model. */
export function basicNapGrowthOwners(entry: BasicSavedRow, width: number, layers: number,
  frontier: BasicNapGrowthFrontier, prefix = "decoder"): { owners: BasicOwnerDeclarationData[]; napMemory: BasicNapContactGrowthData } {
  const first = basicSavedInteger(entry.first, "Nap expert index");
  if (entry.kind !== "nap-expert" || entry.count !== 1) throw new Error("Basic Nap appends one exact expert at a time.");
  const data = basicSavedRow(entry.napMemory, "Nap growth");
  basicSavedFields(data, ["format", "version", "feedForward", "level", "updateInterval", "rank"], "Nap growth");
  const feedForward = basicSavedInteger(data.feedForward, "Nap FFN index"), level = basicSavedInteger(data.level, "Nap level");
  const updateInterval = basicSavedInteger(data.updateInterval, "Nap interval", 1), rank = basicSavedInteger(data.rank, "Nap rank", 1);
  if (data.format !== "omni-basic-nap-contact-growth" || data.version !== 1 || feedForward >= layers || rank > width)
    throw new Error("Basic Nap growth has foreign FFN geometry or protocol.");
  const levels = frontier.get(feedForward) ?? [];
  if (level > levels.length) throw new Error("Basic Nap growth skips a memory level.");
  const prior = levels[level];
  if (prior ? prior.experts !== first || prior.rank !== rank || prior.updateInterval !== updateInterval
    : first !== 0 || level > 0 && (updateInterval <= levels[level - 1]!.updateInterval || updateInterval % levels[level - 1]!.updateInterval))
    throw new Error("Basic Nap growth replaces or skips a retained memory frontier.");
  const path = `${prefix}.blocks.${feedForward}.feed_forward.nap_levels.${level}`;
  const owners = [owner(`${path}.experts.${first}.a`, rank, width), owner(`${path}.experts.${first}.b`, width, rank),
    owner(`${path}.routes.${first}`, 1, width)];
  levels[level] = { updateInterval, rank, experts: add(first, 1) }; frontier.set(feedForward, levels);
  return { owners, napMemory: { format: "omni-basic-nap-contact-growth", version: 1, feedForward, level, updateInterval, rank } };
}

export function basicSavedGrowthOwners(shape: BasicBrainShape, raw: unknown): BasicOwnerDeclarationData[] {
  if (raw === undefined) return [];
  const row = basicSavedRow(raw, "growth");
  basicSavedFields(row, ["format", "version", "bornLayers", "experts", "layers", "entries", "owners"], "growth");
  const experts = basicSavedInteger(row.experts, "experts"), layers = basicSavedInteger(row.layers, "current layers", shape.layers);
  const napCount = Array.isArray(row.entries) ? row.entries.filter(value => basicSavedRow(value, "append").kind === "nap-expert").length : 0;
  const count = add(add(mul(experts, 4), mul(layers - shape.layers, 6)), mul(napCount, 3));
  if (row.format !== "omni-basic-decoder-growth" || row.version !== (napCount ? 2 : 1) || row.bornLayers !== shape.layers ||
      !Array.isArray(row.entries) || !Array.isArray(row.owners) || row.owners.length !== count ||
      row.entries.length > add(add(experts, layers - shape.layers), napCount)) throw new Error("Basic saved growth omits its proportional original owner closure.");
  const recordedOwners = row.owners;
  const result: BasicOwnerDeclarationData[] = [];
  let actualExperts = 0, actualLayers = shape.layers;
  const napFrontier: BasicNapGrowthFrontier = new Map();
  const d = shape.dModel, hidden = Math.max(16, Math.floor(shape.feedForward / 2));
  for (const value of row.entries) {
    const entry = basicSavedRow(value, "append");
    basicSavedFields(entry, ["kind", "first", "count", "contextTokens", ...(entry.kind === "nap-expert" ? ["napMemory"] : [])], "append");
    const first = basicSavedInteger(entry.first, "append first"), n = basicSavedInteger(entry.count, "append count", 1);
    basicSavedInteger(entry.contextTokens, "append context", 8);
    if (entry.kind === "nap-expert") {
      result.push(...basicNapGrowthOwners(entry, d, actualLayers, napFrontier).owners);
    } else if (entry.kind === "expert" && first === actualExperts && n === 1) {
      const path = `decoder.experts.${first}`;
      result.push(owner(path + ".norm.scale_delta.owner", 1, d), owner(path + ".network.up", 2 * hidden, d),
        owner(path + ".network.down", d, hidden), owner(`decoder.expert_prototypes.${first}`, 1, d));
      actualExperts = add(actualExperts, 1);
    } else if (entry.kind === "depth" && first === actualLayers && add(first, n) <= layers) {
      for (let index = first; index < first + n; index++) {
        const path = `decoder.blocks.${index}`;
        result.push(owner(path + ".attention_norm.scale_delta.owner", 1, d), owner(path + ".attention.qkv", 3 * d, d),
          owner(path + ".attention.output", d, d), owner(path + ".feed_forward_norm.scale_delta.owner", 1, d),
          owner(path + ".feed_forward.up", 2 * shape.feedForward, d), owner(path + ".feed_forward.down", d, shape.feedForward));
      }
      actualLayers = add(actualLayers, n);
    } else throw new Error("Basic saved growth replaced/skipped its actual current topology.");
  }
  if (actualExperts !== experts || actualLayers !== layers || result.length !== count ||
      result.some((value, index) => recordedOwners[index] !== value.qualifiedName)) throw new Error("Basic growth does not match actual ordinary constructor names/order.");
  return result;
}

export function basicSavedMemoryOwners(dimensions: number, seed: number, raw: unknown): BasicOwnerDeclarationData[] {
  const row = basicSavedRow(raw, "plain memory");
  basicSavedFields(row, ["format", "version", "encoding", "groupTrits", "scaleType", "dimensions", "seed", "neuronVectorRows",
    "assemblyAliases", "synapseCount", "logicalVectorParameters", "logicalSynapseParameters", "learnedPayloadBytes",
    "topologyBytes", "vectorTileRows", "edgeTileTrits", "owners"], "plain memory");
  const vectors = basicSavedInteger(row.neuronVectorRows, "memory rows"), edges = basicSavedInteger(row.synapseCount, "memory contacts");
  const aliases = basicSavedInteger(row.assemblyAliases, "memory aliases"), topology = basicSavedInteger(row.topologyBytes, "memory topology bytes");
  const owners = Array.isArray(row.owners) ? row.owners : [];
  const vectorTiles = owners.filter(value => basicSavedRow(value, "memory owner").role === "vector").length, edgeTiles = owners.length - vectorTiles;
  if (row.format !== "omni-basic-substrate" || row.version !== 1 || row.encoding !== "omni-basic-radix3-g128-f16" ||
      row.groupTrits !== 128 || row.scaleType !== "F16" || row.dimensions !== dimensions || row.seed !== seed ||
      row.vectorTileRows !== 64 || row.edgeTileTrits !== 128 || aliases > vectors || edges > 0 && vectors < 2 ||
      (vectors > 0 || edges > 0) && topology === 0 || !Array.isArray(row.owners) ||
      vectorTiles < Math.ceil(vectors / 64) || vectorTiles > vectors || edgeTiles < Math.ceil(edges / 128) || edgeTiles > edges)
    throw new Error("Basic memory has another plain encoding/physical tile/semantic seed closure.");
  const result: BasicOwnerDeclarationData[] = [];
  let vectorParameters = 0, edgeParameters = 0, payload = 0;
  for (const [role, branch, count, rows, columns] of [["vector", "vectors", vectorTiles, 64, dimensions], ["edge", "edges", edgeTiles, 1, 128]] as const) {
    for (let index = 0; index < count; index++) {
      const value = owner(`memory.${branch}.blocks.${index}`, rows, columns), supplied = basicSavedRow(row.owners[result.length], "memory owner");
      basicSavedFields(supplied, ["name", "rows", "columns", "bias", "role"], "memory owner");
      if (supplied.name !== value.qualifiedName || supplied.rows !== rows || supplied.columns !== columns || supplied.bias !== false || supplied.role !== role)
        throw new Error("Basic memory owner changed its actual physical tile/name/order.");
      result.push(value); payload = add(payload, basicPackedOwnerPayload(rows, columns).payloadBytes);
      if (role === "vector") vectorParameters = add(vectorParameters, mul(rows, columns)); else edgeParameters = add(edgeParameters, mul(rows, columns));
    }
  }
  if (row.logicalVectorParameters !== vectorParameters || row.logicalSynapseParameters !== edgeParameters || row.learnedPayloadBytes !== payload)
    throw new Error("Basic memory DATA miscounts allocated canonical capacity.");
  return result;
}

export function basicSavedOwnerInventory(descriptor: BasicNativeArchitectureDescriptor, domain: BasicSavedRow) {
  if (canonicalBasicData(domain.constructor) !== canonicalBasicData(descriptor.constructorPlan))
    throw new Error("Basic saved current domain changed its immutable original constructor recipe.");
  const shape = descriptor.shape;
  const owners: BasicOwnerDeclarationData[] = descriptor.constructorPlan.owners.map(({ qualifiedName, rows, columns, bias }) => owner(qualifiedName, rows, columns, bias));
  const growth = basicSavedGrowthOwners(shape, domain.growth); owners.push(...growth);
  if (!Array.isArray(domain.routerViews) || domain.routerViews.length !== 1) throw new Error("Basic saved domain omitted its original single router.");
  const router = basicSavedRow(domain.routerViews[0], "router");
  basicSavedFields(router, ["kind", "modulePath", "ideaDim", "neurons", "leak", "threshold", "learningRate", "tauPre", "tauPost", "aPlus", "aMinus", "tileSize", "sharedScale", "dormant", "math", "blocks"], "router");
  if (router.kind !== "plain-sparse-router" || router.modulePath !== "router" || router.ideaDim !== shape.dModel || router.neurons !== shape.routerNeurons ||
      router.tileSize !== 64 || router.sharedScale !== 1 || router.dormant !== "exact-zero" || router.math !== "basic-plain-lif-stochastic-stdp-next-tick-v1" || !Array.isArray(router.blocks))
    throw new Error("Basic router changed its actual plain source-fixed geometry.");
  const limit = Math.ceil(shape.routerNeurons / 64); let previous = -1;
  for (const key of router.blocks) {
    const match = typeof key === "string" ? /^r(0|[1-9][0-9]*)_c(0|[1-9][0-9]*)$/.exec(key) : null;
    if (!match) throw new Error("Basic router has a malformed sparse block name.");
    const row = basicSavedInteger(Number(match[1]), "block row"), column = basicSavedInteger(Number(match[2]), "block column");
    const order = add(mul(row, limit), column);
    if (row >= limit || column >= limit || order <= previous) throw new Error("Basic sparse blocks alias/exceed their physical population.");
    previous = order; owners.push(owner(`router.synapses.blocks.${key}`, 64, 64));
  }
  const memory = basicSavedMemoryOwners(shape.vsaDimensions, descriptor.constructorPlan.nonModuleLearnedMemory.seed, domain.memory);
  owners.push(...memory);
  const names = new Set<string>();
  const tables = new Set<string>();
  for (const view of descriptor.constructorPlan.views) {
    if (view.kind === "embedding") tables.add(view.modulePath + ".owner");
    else if (view.kind === "column-codebook") tables.add(view.modulePath + ".projection");
    else if (view.kind === "rms") tables.add(view.modulePath + ".scale_delta.owner");
    else if (view.kind === "scalar") tables.add(view.modulePath + ".levels.owner");
  }
  let logicalParameters = 0, codeBytes = 0, scaleBytes = 0, payloadBytes = 0, maximumOwnerBytes = 0, maximumBufferBytes = 0;
  let tableParameters = 0, workspacePayloadBytes = 0;
  for (const value of owners) {
    if (names.has(value.qualifiedName)) throw new Error("Basic saved learned owners alias."); names.add(value.qualifiedName);
    const layout = basicPackedOwnerPayload(value.rows, value.columns, value.bias);
    if (tables.has(value.qualifiedName) || value.qualifiedName.endsWith(".scale_delta.owner") || value.qualifiedName.startsWith("memory.vectors."))
      tableParameters = add(tableParameters, layout.logicalParameters);
    if (value.qualifiedName === "decoder.global_workspace.latent_table.owner") workspacePayloadBytes = layout.payloadBytes;
    logicalParameters = add(logicalParameters, layout.logicalParameters); payloadBytes = add(payloadBytes, layout.payloadBytes);
    codeBytes = add(codeBytes, add(layout.weights.codeBytes, layout.biasStream?.codeBytes ?? 0));
    scaleBytes = add(scaleBytes, add(layout.weights.scaleBytes, layout.biasStream?.scaleBytes ?? 0));
    maximumOwnerBytes = Math.max(maximumOwnerBytes, layout.payloadBytes);
    maximumBufferBytes = Math.max(maximumBufferBytes, layout.weights.codeBytes, layout.weights.scaleBytes,
      layout.biasStream?.codeBytes ?? 0, layout.biasStream?.scaleBytes ?? 0);
  }
  return { owners, logicalParameters, tableParameters, workspacePayloadBytes, codeBytes, scaleBytes, payloadBytes, maximumOwnerBytes, maximumBufferBytes,
    currentLayers: domain.growth === undefined ? shape.layers : basicSavedInteger(basicSavedRow(domain.growth).layers, "current layers", shape.layers),
    expertCount: domain.growth === undefined ? 0 : basicSavedInteger(basicSavedRow(domain.growth).experts, "experts"),
    growthOwners: growth.length, memoryOwners: memory.length, routerBlocks: router.blocks.length };
}
