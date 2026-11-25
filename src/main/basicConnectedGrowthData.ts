/** Current Basic7 append DATA only: no constructor, model, RNG or Source. */
import { canonicalBasicData, positiveHalfBits } from "./basicNativeArchitecture";
import type { BasicConnectedOwnerData, BasicNapMemoryData } from "./basicConnectedArchitecture";
import { basicSavedFields as fields, basicSavedInteger as integer, basicSavedRow as row,
  basicNapGrowthOwners, type BasicNapGrowthFrontier, type BasicNapContactGrowthData } from "./basicSavedLayoutInventory";

const add = (a: number, b: number) => integer(a + b, "connected growth sum");
const mul = (a: number, b: number) => integer(a * b, "connected growth product");
interface Birth { layers: number; experts: number; width: number; feedForward: number; norm: number; stream: string }
export interface BasicConnectedLeafGrowthData {
  modulePath: string; streamId: string; bornLayers: number; bornExperts: number; layers: number; experts: number;
  entries: Array<{ kind: "expert" | "depth" | "nap-expert"; first: number; count: number; contextTokens: number; napMemory?: BasicNapContactGrowthData }>;
  owners: string[];
}

/** Caller has already validated the immutable descriptor and current owners.
 * Derive each leaf's ORIGINAL geometry, never aggregate-width fresh sizing. */
export function basicConnectedGrowthData(original: readonly BasicConnectedOwnerData[],
  current: readonly BasicConnectedOwnerData[], value: unknown, connectedLayout?: unknown,
  bornNapMemory?: BasicNapMemoryData): BasicConnectedLeafGrowthData[] {
  const bornOwners = new Map(original.map(owner => [owner.name, owner]));
  const currentOwners = new Map(current.map(owner => [owner.name, owner]));
  if (bornOwners.size !== original.length || currentOwners.size !== current.length) throw new Error("Basic7 growth owners alias canonical storage.");
  const blocks = new Map<string, Set<number>>(), experts = new Map<string, Set<number>>();
  for (const owner of original) {
    for (const [pattern, target] of [[/^(.+decoder)\.blocks\.(0|[1-9][0-9]*)\.attention\.qkv$/, blocks],
      [/^(.+decoder)\.expert_prototypes\.(0|[1-9][0-9]*)$/, experts]] as const) {
      const match = pattern.exec(owner.name);
      if (match) { const path = match[1]!, values = target.get(path) ?? new Set<number>();
        values.add(integer(Number(match[2]), "born leaf index")); target.set(path, values); }
    }
  }
  const births = new Map<string, Birth>();
  const contiguous = (values: Set<number>) => [...values].sort((a, b) => a - b).every((value, index) => value === index);
  for (const [path, indices] of blocks) {
    const routes = experts.get(path) ?? new Set<number>();
    if (!contiguous(indices) || !contiguous(routes)) throw new Error("Basic7 immutable leaf frontiers are not contiguous.");
    const qkv = bornOwners.get(path + ".blocks.0.attention.qkv"), up = bornOwners.get(path + ".blocks.0.feed_forward.up");
    const norm = bornOwners.get(path + ".blocks.0.attention_norm.scale_delta.owner");
    const bridge = bornOwners.get(path.slice(0, -"decoder".length) + "memory_bridge");
    if (!qkv || !up || !norm || !bridge || qkv.rows !== mul(3, qkv.columns) || up.columns !== qkv.columns || up.rows % 2)
      throw new Error("Basic7 immutable leaf lost its actual block/stream geometry.");
    births.set(path, { layers: indices.size, experts: routes.size, width: qkv.columns, feedForward: up.rows / 2,
      norm: norm.scaleBits, stream: bridge.rngStream });
  }
  if (!births.size) throw new Error("Basic7 growth omitted every preserved decoder leaf.");
  const napFrontiers = new Map<string, BasicNapGrowthFrontier>();
  for (const memory of bornNapMemory?.feedForwards ?? []) {
    const match = /^(.*)\.blocks\.(0|[1-9][0-9]*)\.feed_forward$/.exec(memory.modulePath);
    const birth = match ? births.get(match[1]!) : undefined;
    if (!match || !birth || memory.width !== birth.width || Number(match[2]) >= birth.layers)
      throw new Error("Basic7 born Nap layout has another decoder leaf.");
    const frontier = napFrontiers.get(match[1]!) ?? new Map();
    frontier.set(Number(match[2]), memory.levels.map(level => ({ ...level })));
    napFrontiers.set(match[1]!, frontier);
  }
  const growth = value === undefined || value === null ? { format: "omni-basic-connected-decoder-growth", version: 1, leaves: [] } : row(value);
  fields(growth, ["format", "version", "leaves"], "connected growth");
  if (growth.format !== "omni-basic-connected-decoder-growth" || ![1, 2].includes(growth.version as number) || !Array.isArray(growth.leaves))
    throw new Error("Basic7 growth has another ordered leaf protocol.");
  const result: BasicConnectedLeafGrowthData[] = [], declared = new Set<string>();
  let previous = "", totalNap = 0;
  for (const value of growth.leaves) {
    const leaf = row(value); fields(leaf, ["modulePath", "streamId", "bornLayers", "bornExperts", "layers", "experts", "entries", "owners"], "connected leaf growth");
    const path = leaf.modulePath, birth = typeof path === "string" ? births.get(path) : undefined;
    if (typeof path !== "string" || path <= previous || !birth) throw new Error("Basic7 growth leaf names are reordered/foreign.");
    const layers = integer(leaf.layers, "current leaf layers", birth.layers), expertCount = integer(leaf.experts, "current leaf experts", birth.experts);
    const napCount = Array.isArray(leaf.entries) ? leaf.entries.filter(value => row(value).kind === "nap-expert").length : 0;
    totalNap = add(totalNap, napCount);
    const count = add(add(mul(6, layers - birth.layers), mul(4, expertCount - birth.experts)), mul(3, napCount));
    if (leaf.bornLayers !== birth.layers || leaf.bornExperts !== birth.experts || leaf.streamId !== birth.stream
      || !Array.isArray(leaf.entries) || !leaf.entries.length || !Array.isArray(leaf.owners) || leaf.owners.length !== count
      || count > current.length || leaf.entries.length > add(add(layers - birth.layers, expertCount - birth.experts), napCount))
      throw new Error("Basic7 growth omits its proportional original leaf/owner closure.");
    const recordedOwners = leaf.owners;
    let atLayers = birth.layers, atExperts = birth.experts;
    const napFrontier: BasicNapGrowthFrontier = napFrontiers.get(path) ?? new Map();
    const entries: BasicConnectedLeafGrowthData["entries"] = [], names: string[] = [];
    const owner = (name: string, rows: number, columns: number, initialLevel: 0 | null = null, scaleBits?: number) => {
      const expected: BasicConnectedOwnerData = { name, rows: integer(rows, "growth rows", 1), columns: integer(columns, "growth columns", 1), bias: false,
        scaleBits: scaleBits ?? positiveHalfBits(Math.sqrt(3 / add(rows, columns))), rngStream: birth.stream, sourceName: null, initialLevel };
      if (bornOwners.has(name) || declared.has(name) || canonicalBasicData(currentOwners.get(name)) !== canonicalBasicData(expected))
        throw new Error("Basic7 growth owner geometry/stream/initializer differs from its original leaf.");
      names.push(name); declared.add(name);
    };
    for (const value of leaf.entries) {
      const entry = row(value); fields(entry, ["kind", "first", "count", "contextTokens", ...(entry.kind === "nap-expert" ? ["napMemory"] : [])], "connected append");
      const first = integer(entry.first, "append first"), n = integer(entry.count, "append count", 1), contextTokens = integer(entry.contextTokens, "append context", 8);
      if (entry.kind === "nap-expert") {
        const nap = basicNapGrowthOwners(entry, birth.width, atLayers, napFrontier, path);
        for (const [index, projection] of nap.owners.entries())
          owner(projection.qualifiedName, projection.rows, projection.columns, index === 0 ? null : 0);
        entries.push({ kind: "nap-expert", first, count: n, contextTokens, napMemory: nap.napMemory });
        continue;
      }
      if (entry.kind !== "expert" && entry.kind !== "depth" || entry.kind === "expert" && n !== 1
        || first !== (entry.kind === "expert" ? atExperts : atLayers)) throw new Error("Basic7 growth skipped/replaced an original leaf frontier.");
      const end = add(first, n);
      if (entry.kind === "expert") atExperts = end; else atLayers = end;
      if (atLayers > layers || atExperts > expertCount) throw new Error("Basic7 growth exceeds its declared leaf frontier.");
      const d = birth.width, ff = birth.feedForward;
      if (entry.kind === "expert") {
        const root = `${path}.experts.${first}`, hidden = Math.max(16, Math.floor(ff / 2));
        owner(root + ".norm.scale_delta.owner", 1, d, 0, birth.norm);
        owner(root + ".network.up", mul(2, hidden), d); owner(root + ".network.down", d, hidden, 0);
        owner(`${path}.expert_prototypes.${first}`, 1, d, null, positiveHalfBits(Math.sqrt(3 / mul(2, d))));
      } else for (let index = first; index < end; index++) {
        const root = `${path}.blocks.${index}`;
        owner(root + ".attention_norm.scale_delta.owner", 1, d, 0, birth.norm);
        owner(root + ".attention.qkv", mul(3, d), d); owner(root + ".attention.output", d, d, 0);
        owner(root + ".feed_forward_norm.scale_delta.owner", 1, d, 0, birth.norm);
        owner(root + ".feed_forward.up", mul(2, ff), d); owner(root + ".feed_forward.down", d, ff, 0);
      }
      entries.push({ kind: entry.kind, first, count: n, contextTokens });
    }
    if (atLayers !== layers || atExperts !== expertCount || !names.every((name, index) => name === recordedOwners[index]))
      throw new Error("Basic7 growth does not close its exact current leaf topology.");
    result.push({ modulePath: path, streamId: birth.stream, bornLayers: birth.layers, bornExperts: birth.experts, layers, experts: expertCount, entries, owners: names });
    previous = path;
  }
  if (growth.version !== (totalNap ? 2 : 1)) throw new Error("Basic7 Nap append protocol version differs from its actual operations.");
  for (const name of currentOwners.keys()) if (!bornOwners.has(name) && [...births.keys()].some(path =>
    ["blocks", "experts", "expert_prototypes"].some(branch => name.startsWith(path + "." + branch + "."))) && !declared.has(name))
    throw new Error("Basic7 current decoder owner has no actual declared growth entry.");
  if (connectedLayout !== undefined && connectedLayout !== null) {
    const counts = new Map<string, [number, number]>();
    const walk = (value: unknown, prefix: string) => {
      const layout = row(value);
      if (layout.format !== "omni-connected-layout" || layout.formatVersion !== 1 || !Array.isArray(layout.regions))
        throw new Error("Basic7 growth needs its actual current connected layout.");
      for (const [index, value] of layout.regions.entries()) {
        const leaf = row(value), path = `${prefix}.regions.${index}.decoder`;
        if (Object.hasOwn(leaf, "nested")) walk(leaf.nested, path);
        else counts.set(path, [integer(leaf.layers, "layout layers", 1), integer(leaf.experts, "layout experts")]);
      }
    };
    walk(connectedLayout, "decoder");
    const grown = new Map(result.map(leaf => [leaf.modulePath, [leaf.layers, leaf.experts]]));
    if (counts.size !== births.size || [...births].some(([path, birth]) =>
      canonicalBasicData(counts.get(path)) !== canonicalBasicData(grown.get(path) ?? [birth.layers, birth.experts])))
      throw new Error("Basic7 saved growth differs from actual current per-leaf layout.");
  }
  return result;
}
