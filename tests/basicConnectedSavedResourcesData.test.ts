import { describe, expect, it } from "vitest";
import { basicConnectedControlReserve, basicConnectedForwardReserve,
  basicConnectedRetainedActivityKey } from "../src/main/basicConnectedSavedInventory";
import type { BasicBrainShape, BasicOwnerDeclarationData } from "../src/main/basicNativeArchitecture";

// Arithmetic/namespace DATA only. No saved Root, MSS/descriptor producer,
// census reader, Brain, decoder, RNG generator or neural module is created.
describe("saved connected Basic7 resource DATA, not Source or fit authority", () => {
  it("retains complete nested memory/liquid suffixes and qualified router coordinates", () => {
    expect(basicConnectedRetainedActivityKey(2, "rTop", "state.liquid")).toBe("state.basic_connected_activity.rTop.liquid");
    expect(basicConnectedRetainedActivityKey(2, "rTop", "state.basic_connected_activity.rInner.liquid"))
      .toBe("state.basic_connected_activity.rTop.rInner.liquid");
    expect(basicConnectedRetainedActivityKey(2, "rTop", "basic.connected_memory.rInner.rLeaf.structure"))
      .toBe("basic.connected_memory.rTop.rInner.rLeaf.structure");
    expect(basicConnectedRetainedActivityKey(2, "rTop", "state.basic_router_activity.router.population.membrane"))
      .toBe("state.basic_router_activity.decoder.regions.2.router.population.membrane");
  });
  it("charges one actual domain, the whole bank and each real memory with a named request upper bound", () => {
    const owners: BasicOwnerDeclarationData[] = [
      { qualifiedName: "decoder.regions.0.router.input_projection", rows: 2, columns: 8, bias: true },
      { qualifiedName: "memory.vectors.blocks.0", rows: 64, columns: 16, bias: false }
    ];
    expect(basicConnectedControlReserve(owners, 1024, 160, [0, 100])).toEqual({
      domainControlBytes: 446464, constructorAuxiliaryUpperBoundBytes: 76416, memoryControlBytes: 37164,
      ownerControlBytes: 691116, requestCountUpperBound: 2, requestCountIsUpperBound: true
    });
  });
  it("keeps retained leaf media and a nested LTC solver envelope rather than aggregate-width fresh6 sizing", () => {
    const leaf: BasicBrainShape = { dModel: 8, layers: 1, feedForward: 16, nHeads: 2, vsaDimensions: 16,
      routerNeurons: 2, modalityChannels: 4, imageSize: 8, audioSamples: 4, videoFrames: 2,
      workingMemoryItems: 4, workspaceLatents: 8, vocabSize: 261, maxSequenceLength: 2048, liquidSteps: 3, liquidMode: "cfc" };
    const root = { dModel: 16, liquidSteps: 3, liquidMode: "cfc" as const };
    const owners = [{ qualifiedName: "router.output_projection", rows: 2, columns: 3, bias: false }];
    expect(basicConnectedForwardReserve(root, [leaf], owners)).toBe(592192);
    expect(basicConnectedForwardReserve(root, [leaf], owners, [{ dModel: 32, liquidSteps: 5, liquidMode: "ltc" }])).toBe(1214464);
    expect(leaf.dModel).toBe(8); expect(root.dModel).toBe(16);
  });
  it("charges the actual large biased-owner activity above media and liquid reserves", () => {
    const root = { dModel: 16, liquidSteps: 3, liquidMode: "cfc" as const };
    const leaf: BasicBrainShape = { dModel: 8, layers: 1, feedForward: 16, nHeads: 2, vsaDimensions: 16,
      routerNeurons: 2, modalityChannels: 4, imageSize: 8, audioSamples: 4, videoFrames: 2,
      workingMemoryItems: 4, workspaceLatents: 8, vocabSize: 261, maxSequenceLength: 2048, liquidSteps: 3, liquidMode: "cfc" };
    const owner = { qualifiedName: "router.input_projection", rows: 100000, columns: 8, bias: true };
    const before = JSON.stringify({ root, leaf, owner });
    const actual = basicConnectedForwardReserve(root, [leaf], [owner]);
    // samples8: input+possible copy, output, real bias activity, scratch160,
    // READ_CONTROL8192 and rank2*256; same finite solo/operator convention.
    expect(actual).toBe(2 * 8 * 8 * 4 + 8 * 100000 * 4 + 4 * 8 * (100000 + 1) + 160 + 2 * 4096 + 2 * 256);
    expect(actual).toBe(6409408);
    expect(actual - basicConnectedForwardReserve(root, [leaf], [{ ...owner, bias: false }])).toBe(3200032);
    expect(actual).toBeGreaterThan(basicConnectedForwardReserve(root, [leaf], []));
    expect(JSON.stringify({ root, leaf, owner })).toBe(before);
  });
  it("keeps router CfC and LTC type prefixes before complete nested module paths", () => {
    const cases = [
      ["state.basic_router_activity.", "router.population.membrane"],
      ["basic.cfc_activity.", "liquid.cell"],
      ["basic.ltc_activity.", "liquid.cell"]
    ] as const;
    for (const [prefix, suffix] of cases) {
      expect(basicConnectedRetainedActivityKey(0, "rTop", prefix + suffix)).toBe(prefix + "decoder.regions.0." + suffix);
      expect(basicConnectedRetainedActivityKey(0, "rTop", prefix + "decoder.regions.2." + suffix))
        .toBe(prefix + "decoder.regions.0.decoder.regions.2." + suffix);
    }
    expect(basicConnectedRetainedActivityKey(0, "rTop", "state.basic_connected_activity.rInner.liquid"))
      .toBe("state.basic_connected_activity.rTop.rInner.liquid");
    expect(basicConnectedRetainedActivityKey(0, "rTop", "basic.connected_memory.rInner.structure"))
      .toBe("basic.connected_memory.rTop.rInner.structure");
  });
});
