import { describe, expect, it } from "vitest";
import { basicPackedOwnerPayload, type BasicBrainShape } from "../src/main/basicNativeArchitecture";
import { basicSavedGrowthOwners, basicSavedMemoryOwners } from "../src/main/basicSavedLayoutInventory";
import { requireIssuedBasicPersistedCensus } from "../src/main/basicPersistedResourceCensus";
import { wholeBrainCatalogBinding } from "../src/main/wholeBrainCatalogPortability";

// Pure geometry DATA only: no Brain, decoder, full saved-root/MSS fixture,
// source producer, native kernel, optimizer or filesystem read is made.
const shape: BasicBrainShape = { dModel: 8, layers: 1, feedForward: 16, nHeads: 2, vsaDimensions: 16,
  routerNeurons: 2, modalityChannels: 4, imageSize: 8, audioSamples: 4, videoFrames: 2,
  workingMemoryItems: 4, workspaceLatents: 8, vocabSize: 261, maxSequenceLength: 2048, liquidSteps: 3, liquidMode: "cfc" };
function names(kind: "expert" | "depth", index: number): string[] {
  const path = `decoder.${kind === "expert" ? "experts" : "blocks"}.${index}`;
  return kind === "expert" ? [path + ".norm.scale_delta.owner", path + ".network.up", path + ".network.down", `decoder.expert_prototypes.${index}`]
    : [path + ".attention_norm.scale_delta.owner", path + ".attention.qkv", path + ".attention.output", path + ".feed_forward_norm.scale_delta.owner",
      path + ".feed_forward.up", path + ".feed_forward.down"];
}
function memory(rows: number, edges: number) {
  const owners = [...Array.from({ length: Math.ceil(rows / 64) }, (_, index) => ({ name: `memory.vectors.blocks.${index}`, rows: 64, columns: 16, bias: false, role: "vector" })),
    ...Array.from({ length: Math.ceil(edges / 128) }, (_, index) => ({ name: `memory.edges.blocks.${index}`, rows: 1, columns: 128, bias: false, role: "edge" }))];
  return { format: "omni-basic-substrate", version: 1, encoding: "omni-basic-radix3-g128-f16", groupTrits: 128, scaleType: "F16", dimensions: 16,
    seed: 11, neuronVectorRows: rows, assemblyAliases: rows ? 1 : 0, synapseCount: edges, logicalVectorParameters: Math.ceil(rows / 64) * 1024,
    logicalSynapseParameters: Math.ceil(edges / 128) * 128, learnedPayloadBytes: Math.ceil(rows / 64) * 219 + Math.ceil(edges / 128) * 28,
    topologyBytes: rows || edges ? 100 : 0, vectorTileRows: 64, edgeTileTrits: 128, owners };
}
describe("saved Basic geometry, separate from any source/admission authority", () => {
  it("accounts for three exact Nap factor/route owners without increasing ordinary expert/depth counters", () => {
    const path = "decoder.blocks.0.feed_forward.nap_levels.0";
    const entry = { kind: "nap-expert", first: 0, count: 1, contextTokens: 2048,
      napMemory: { format: "omni-basic-nap-contact-growth", version: 1, feedForward: 0, level: 0, updateInterval: 4, rank: 2 } };
    const growth = { format: "omni-basic-decoder-growth", version: 2, bornLayers: 1, experts: 0, layers: 1,
      entries: [entry], owners: [`${path}.experts.0.a`, `${path}.experts.0.b`, `${path}.routes.0`] };
    const owners = basicSavedGrowthOwners(shape, growth);
    expect(owners.map(value => [value.rows, value.columns, value.bias])).toEqual([[2, 8, false], [8, 2, false], [1, 8, false]]);
    expect(owners.reduce((sum, value) => sum + basicPackedOwnerPayload(value.rows, value.columns).payloadBytes, 0)).toBeGreaterThan(0);
    const plain = memory(0, 0);
    const metadata = { brain_id: "nap-data-only", mutable_state: { activeGeneration: "a".repeat(64) }, substrate: plain,
      nap_state: { format: "omni-nap-state", version: 1, feedForwards: [{ modulePath: "decoder.blocks.0.feed_forward",
        levels: [{ activeExperts: [0], observedTokens: 0, lastUpdateTokens: 0, resetCount: 0 }] }] },
      basicNativeDomain: { format: "omni-basic-native-domain-state", version: 1, sourceId: "nap-data-only",
        constructor: { shape, owners: [] }, learningHead: { owners: owners.map(value => ({ name: value.qualifiedName })) },
        memory: plain, routerViews: [], activity: [], controls: [], growth } };
    expect(wholeBrainCatalogBinding(metadata).basicSource).toMatchObject({ format: "omni-basic-native-mss-catalog-binding" });
    metadata.basicNativeDomain.learningHead.owners.pop();
    expect(() => wholeBrainCatalogBinding(metadata)).toThrow(/actual appended decoder owners/);
    expect(() => basicSavedGrowthOwners(shape, { ...growth, version: 1 })).toThrow();
    for (const patch of [{ first: 1 }, { count: 2 }, { napMemory: { ...entry.napMemory, feedForward: 1 } },
      { napMemory: { ...entry.napMemory, rank: 9 } }, { napMemory: { ...entry.napMemory, level: 1 } }]) {
      expect(() => basicSavedGrowthOwners(shape, { ...growth, entries: [{ ...entry, ...patch }] })).toThrow();
    }
  });

  it("reconstructs exactly four plain expert owner paths and 81code+10scale bytes", () => {
    const owners = basicSavedGrowthOwners(shape, { format: "omni-basic-decoder-growth", version: 1, bornLayers: 1, experts: 1, layers: 1,
      entries: [{ kind: "expert", first: 0, count: 1, contextTokens: 2048 }], owners: names("expert", 0) });
    expect(owners.map(value => value.qualifiedName)).toEqual(names("expert", 0));
    const payloads = owners.map(value => basicPackedOwnerPayload(value.rows, value.columns, value.bias));
    expect(payloads.reduce((sum, value) => sum + value.weights.codeBytes, 0)).toBe(81);
    expect(payloads.reduce((sum, value) => sum + value.weights.scaleBytes, 0)).toBe(10);
    expect(owners.every(value => value.bias === false)).toBe(true);
  });
  it("appends twelve depth owners without changing the born layer count or shape", () => {
    const owners = basicSavedGrowthOwners(shape, { format: "omni-basic-decoder-growth", version: 1, bornLayers: 1, experts: 0, layers: 3,
      entries: [{ kind: "depth", first: 1, count: 2, contextTokens: 4096 }], owners: [...names("depth", 1), ...names("depth", 2)] });
    expect(owners.length).toBe(12);
    expect(owners.reduce((sum, value) => sum + basicPackedOwnerPayload(value.rows, value.columns).payloadBytes, 0)).toBe(298);
    expect(shape.layers).toBe(1); expect(shape.maxSequenceLength).toBe(2048);
  });
  it("rejects huge claimed growth before expanding a missing proportional owner array", () => {
    expect(() => basicSavedGrowthOwners(shape, { format: "omni-basic-decoder-growth", version: 1, bornLayers: 1, experts: 0, layers: 1_000_000_001,
      entries: [{ kind: "depth", first: 1, count: 1_000_000_000, contextTokens: 2048 }], owners: [] })).toThrow(/proportional/);
  });
  it("prices actually allocated 64row/128edge tiles rather than live rows or strength arrays", () => {
    const owners = basicSavedMemoryOwners(16, 11, memory(65, 129));
    expect(owners.length).toBe(4);
    expect(owners.reduce((sum, value) => sum + value.rows * value.columns, 0)).toBe(2304);
    expect(owners.reduce((sum, value) => sum + basicPackedOwnerPayload(value.rows, value.columns).payloadBytes, 0)).toBe(494);
    expect(owners.every(value => value.bias === false)).toBe(true);
  });
  it("refuses alternate memory role/seed/shape or invented per-contact state", () => {
    const value = memory(2, 1);
    expect(() => basicSavedMemoryOwners(16, 12, value)).toThrow(/seed/);
    expect(() => basicSavedMemoryOwners(16, 11, { ...value, connectionStateBytes: 256 })).toThrow(/field/);
    expect(() => basicSavedMemoryOwners(16, 11, { ...value, owners: [{ ...value.owners[0], columns: 17 }, value.owners[1]] })).toThrow(/tile/);
  });
  it("does not turn count JSON into an issued saved-resource source", () => {
    expect(() => requireIssuedBasicPersistedCensus({ packedOwners: 4, packedLearnedPayloadBytes: 494 })).toThrow(/privately issued/);
  });
});
