import { describe, expect, it } from "vitest";
import { basicConnectedGrowthData } from "../src/main/basicConnectedGrowthData";
import { positiveHalfBits } from "../src/main/basicNativeArchitecture";
import type { BasicConnectedOwnerData } from "../src/main/basicConnectedArchitecture";

// Constructor/append METADATA only. No saved Root/MSS, neural constructor,
// private Source, model, tensor, RNG generator or file producer is fabricated.
const owner = (name: string, rows: number, columns: number, stream: string,
  initialLevel: 0 | null = null, scaleBits = positiveHalfBits(Math.sqrt(3 / (rows + columns)))): BasicConnectedOwnerData =>
  ({ name, rows, columns, bias: false, scaleBits, rngStream: stream, sourceName: null, initialLevel });
function birth(path: string, d: number, ff: number, stream: string, experts = 0): BasicConnectedOwnerData[] {
  return [owner(path + ".blocks.0.attention.qkv", 3 * d, d, stream),
    owner(path + ".blocks.0.feed_forward.up", 2 * ff, d, stream),
    owner(path + ".blocks.0.attention_norm.scale_delta.owner", 1, d, stream, 0, 15360),
    owner(path.slice(0, -"decoder".length) + "memory_bridge", d, d, stream),
    ...Array.from({ length: experts }, (_, i) => owner(`${path}.expert_prototypes.${i}`, 1, d, stream))];
}
function depth(path: string, index: number, d: number, ff: number, stream: string) {
  const p = `${path}.blocks.${index}`;
  return [owner(p + ".attention_norm.scale_delta.owner", 1, d, stream, 0, 15360), owner(p + ".attention.qkv", 3 * d, d, stream),
    owner(p + ".attention.output", d, d, stream, 0), owner(p + ".feed_forward_norm.scale_delta.owner", 1, d, stream, 0, 15360),
    owner(p + ".feed_forward.up", 2 * ff, d, stream), owner(p + ".feed_forward.down", d, ff, stream, 0)];
}
function data() {
  const a = "decoder.regions.0.decoder", b = "decoder.regions.1.decoder.regions.0.decoder";
  const original = [...birth(a, 8, 16, "sA", 1), ...birth(b, 16, 32, "sB")];
  const expert = [owner(a + ".experts.1.norm.scale_delta.owner", 1, 8, "sA", 0, 15360),
    owner(a + ".experts.1.network.up", 32, 8, "sA"), owner(a + ".experts.1.network.down", 8, 16, "sA", 0),
    owner(a + ".expert_prototypes.1", 1, 8, "sA", null, positiveHalfBits(Math.sqrt(3 / 16)))];
  const first = [...expert, ...depth(a, 1, 8, 16, "sA")], second = depth(b, 1, 16, 32, "sB");
  const growth = { format: "omni-basic-connected-decoder-growth", version: 1, leaves: [
    { modulePath: a, streamId: "sA", bornLayers: 1, bornExperts: 1, layers: 2, experts: 2,
      entries: [{ kind: "expert", first: 1, count: 1, contextTokens: 2048 }, { kind: "depth", first: 1, count: 1, contextTokens: 4096 }], owners: first.map(x => x.name) },
    { modulePath: b, streamId: "sB", bornLayers: 1, bornExperts: 0, layers: 2, experts: 0,
      entries: [{ kind: "depth", first: 1, count: 1, contextTokens: 2048 }], owners: second.map(x => x.name) }
  ] };
  const layout = { format: "omni-connected-layout", formatVersion: 1, regions: [
    { layers: 2, experts: 2 }, { nested: { format: "omni-connected-layout", formatVersion: 1, regions: [{ layers: 2, experts: 0 }] } }
  ] };
  return { original, current: [...original, ...first, ...second], growth, layout };
}

describe("NEW connected Basic7 growth DATA", () => {
  it("continues an inherited Nap level rather than duplicating born contacts", () => {
    const path = "decoder.regions.0.decoder", prefix = path + ".blocks.0.feed_forward.nap_levels.0";
    const napOwners = (index: number) => [owner(`${prefix}.experts.${index}.a`, 2, 8, "sA"),
      owner(`${prefix}.experts.${index}.b`, 8, 2, "sA", 0), owner(`${prefix}.routes.${index}`, 1, 8, "sA", 0)];
    const original = [...birth(path, 8, 16, "sA"), ...napOwners(0)], added = napOwners(1);
    const entry = { kind: "nap-expert" as const, first: 1, count: 1, contextTokens: 2048,
      napMemory: { format: "omni-basic-nap-contact-growth" as const, version: 1 as const,
        feedForward: 0, level: 0, updateInterval: 4, rank: 2 } };
    const growth = { format: "omni-basic-connected-decoder-growth", version: 2,
      leaves: [{ modulePath: path, streamId: "sA", bornLayers: 1, bornExperts: 0, layers: 1, experts: 0,
        entries: [entry], owners: added.map(value => value.name) }] };
    const born = { format: "omni-basic-nap-memory-layout" as const, version: 1 as const,
      feedForwards: [{ modulePath: path + ".blocks.0.feed_forward", width: 8,
        levels: [{ updateInterval: 4, rank: 2, experts: 1 }] }] };
    const before = JSON.stringify(born);
    expect(basicConnectedGrowthData(original, [...original, ...added], growth, undefined, born)).toEqual(growth.leaves);
    expect(JSON.stringify(born)).toBe(before);
    expect(() => basicConnectedGrowthData(original, [...original, ...added], growth)).toThrow(/frontier/);
    expect(() => basicConnectedGrowthData(original, [...original, ...added], { ...growth, version: 1 }, undefined, born)).toThrow(/version/);
    const reordered = structuredClone(growth); reordered.leaves[0]!.owners.reverse();
    expect(() => basicConnectedGrowthData(original, [...original, ...added], reordered, undefined, born)).toThrow(/topology/);
  });

  it("preserves distinct nested leaf geometry, nonzero born expert frontiers and original streams", () => {
    const { original, current, growth, layout } = data(), before = JSON.stringify({ original, current, growth, layout });
    expect(basicConnectedGrowthData(original, current, growth, layout)).toEqual(growth.leaves);
    expect(JSON.stringify({ original, current, growth, layout })).toBe(before);
    expect(basicConnectedGrowthData(original, original, undefined)).toEqual([]);
  });
  it("rejects missing growth, wrong stream/initializer/geometry and changed per-leaf layout", () => {
    const { original, current, growth, layout } = data();
    expect(() => basicConnectedGrowthData(original, current, undefined)).toThrow(/no actual declared growth/);
    for (const patch of [{ rngStream: "root" }, { initialLevel: null }, { columns: 32 }, { sourceName: "old.owner" }, { scaleBits: 15361 }]) {
      const changed = current.map((value, index) => index === original.length ? { ...value, ...patch } as BasicConnectedOwnerData : value);
      expect(() => basicConnectedGrowthData(original, changed, growth)).toThrow();
    }
    const wrong = structuredClone(layout); wrong.regions[0]!.experts = 3;
    expect(() => basicConnectedGrowthData(original, current, growth, wrong)).toThrow(/current per-leaf layout/);
    const skipped = structuredClone(growth); skipped.leaves[0]!.entries[0]!.first = 0;
    expect(() => basicConnectedGrowthData(original, current, skipped)).toThrow(/frontier/);
    const reordered = { ...growth, leaves: [...growth.leaves].reverse() };
    expect(() => basicConnectedGrowthData(original, current, reordered)).toThrow(/reordered/);
  });
  it("rejects disproportionate frontiers before shape-driven enumeration", () => {
    const { original, current, growth } = data(), huge = structuredClone(growth);
    huge.leaves[0]!.layers = Number.MAX_SAFE_INTEGER;
    expect(() => basicConnectedGrowthData(original, current, huge)).toThrow(/integer|proportional/);
    const count = structuredClone(growth); count.leaves[0]!.entries[0]!.count = 2;
    expect(() => basicConnectedGrowthData(original, current, count)).toThrow(/frontier/);
  });
});
