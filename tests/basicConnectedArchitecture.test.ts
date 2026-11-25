/** NEW pure descriptor DATA only. Synthetic dormant regions/parents/RNG
 * hashes are not a Source, saved MSS, model, device-fit or execution grant.
 * Reference: frozen Python layout217e89fc, stdlib-only AST extraction at
 * /tmp/omni-basic-connected-data-ABpVDAfl/reference_data.py (no engine/Torch).
 */
import { describe, expect, it } from "vitest";
import { basicPackedOwnerPayload, validateBasicNativeArchitectureDescriptor } from "../src/main/basicNativeArchitecture";
import { basicConnectedArchitectureSha256, basicConnectedMappedStreamId, makeBasicConnectedArchitecture,
  validateBasicConnectedArchitectureDescriptor, type BasicConnectedArchitectureDescriptor,
  type BasicConnectedRegionData, type BasicConnectedShape } from "../src/main/basicConnectedArchitecture";

function region(index: "a" | "b"): BasicConnectedRegionData {
  return { regionId: "region-" + index, sourceId: "source-" + index, formatVersion: index === "a" ? 6 : 7,
    metadataSha256: "a".repeat(64), stateGeneration: "b".repeat(64), generationManifestSha256: "c".repeat(64),
    domainSha256: "d".repeat(64), birthSha256: "e".repeat(64), completeStateSha256: "f".repeat(64), constructorSha256: "1".repeat(64),
    rngStreams: [{ streamId: "root", bytes: 8, sha256: "2".repeat(64) },
      ...(index === "b" ? [{ streamId: "older.stream", bytes: 12, sha256: "3".repeat(64) }] : [])],
    dModel: index === "a" ? 4 : 6, vsaDimensions: index === "a" ? 32 : 48,
    owners: [{ name: index === "a" ? "decoder.embedding.owner" : "decoder.regions.0.decoder.embedding.owner",
      rows: index === "a" ? 4 : 6, columns: index === "a" ? 3 : 4, bias: index === "a",
      scaleBits: index === "a" ? 0x2666 : 1, rngStream: index === "a" ? "root" : "older.stream",
      sourceName: index === "a" ? null : "decoder.embedding.owner", initialLevel: index === "a" ? null : 0 }] };
}

function descriptor(liquidMode: "cfc" | "ltc" = "cfc") {
  const shape: BasicConnectedShape = { dModel: 10, vsaDimensions: 80, vocabSize: 261, regions: 2,
    newRootLayers: 1, newRootFeedForward: 16, newRootHeads: 1, routerNeurons: 4, workingMemoryItems: 32,
    maxSequenceLength: 64, liquidSteps: 3, liquidMode, modalityChannels: 4, imageSize: 8, audioSamples: 16, videoFrames: 2, seed: 7 };
  return makeBasicConnectedArchitecture({ connectedDescriptorSha256: "4".repeat(64), shape, regions: [region("a"), region("b")],
    parents: [{ parentId: "parent-a", regionId: "region-a", generationSha256: "5".repeat(64) },
      { parentId: "parent-b", regionId: "region-b", generationSha256: "6".repeat(64) }], hardwareTier: "personal",
    sizing: { basis: "synthetic DATA only", "\ue000": null, "\u{10000}": true, negative: -7 } });
}

function reseal(value: BasicConnectedArchitectureDescriptor) {
  value.sha256 = basicConnectedArchitectureSha256(value);
  return value;
}

function napDescriptor() {
  const value = descriptor(), source = value.regions[0]!;
  const path = "decoder.blocks.0.feed_forward";
  const append = (name: string, rows: number, columns: number) => source.owners.push({
    name, rows, columns, bias: false, scaleBits: 0x2666, rngStream: "root", sourceName: null, initialLevel: null });
  append(path + ".up", 16, 4); append(path + ".down", 4, 8);
  for (let level = 0; level < 2; level++) {
    append(`${path}.nap_levels.${level}.experts.0.a`, 2, 4);
    append(`${path}.nap_levels.${level}.experts.0.b`, 4, 2);
    append(`${path}.nap_levels.${level}.routes.0`, 1, 4);
  }
  return makeBasicConnectedArchitecture({ ...value, napMemory: { format: "omni-basic-nap-memory-layout", version: 1,
    feedForwards: [{ modulePath: "decoder.regions.0." + path, width: 4,
      levels: [{ updateInterval: 4, rank: 2, experts: 1 }, { updateInterval: 8, rank: 2, experts: 1 }] }] } });
}

describe("NEW Basic connected7 closed descriptor DATA (no Source/model)", () => {
  it("preserves inherited Nap layout with every native A/B/route owner exactly once", () => {
    const value = napDescriptor();
    expect(validateBasicConnectedArchitectureDescriptor(value)).toEqual(value);
    expect(value.owners.filter(owner => owner.name.includes(".nap_levels."))).toHaveLength(6);
    expect(descriptor()).not.toHaveProperty("napMemory");
  });

  it("rejects missing, ambiguous or unbounded Nap topology even after resealing", () => {
    const changes: Array<(value: BasicConnectedArchitectureDescriptor) => void> = [
      value => { delete value.napMemory; },
      value => { value.napMemory!.feedForwards[0]!.width = 5; },
      value => { value.napMemory!.feedForwards[0]!.levels[0]!.rank = 5; },
      value => { value.napMemory!.feedForwards[0]!.levels[1]!.updateInterval = 6; },
      value => { value.napMemory!.feedForwards[0]!.levels[1]!.updateInterval = 4; },
      value => { value.napMemory!.feedForwards[0]!.levels[0]!.experts = Number.MAX_SAFE_INTEGER; },
      value => { value.napMemory!.feedForwards[0]!.levels.pop(); },
      value => { value.napMemory!.feedForwards[0]!.modulePath = "decoder.regions.0.decoder.blocks.01.feed_forward"; },
      value => { value.napMemory!.feedForwards.push(structuredClone(value.napMemory!.feedForwards[0]!)); },
      value => { value.napMemory!.feedForwards = []; },
    ];
    for (const change of changes) { const value = napDescriptor(); change(value);
      expect(() => validateBasicConnectedArchitectureDescriptor(reseal(value))).toThrow(/Nap/); }
    const getter = napDescriptor(); let read = false;
    Object.defineProperty(getter.napMemory!.feedForwards[0]!, "width", { enumerable: true, get() { read = true; return 4; } });
    expect(() => validateBasicConnectedArchitectureDescriptor(getter)).toThrow(); expect(read).toBe(false);
  });

  it("matches frozen Python CfC/LTC UTF8 hashes, original owner payloads and nested RNG banks", () => {
    const expected = { cfc: "4b7d014d4a755d1cb78eda11620ba0d2fa7b41cd3e73205d9c517e1f6755ea19",
      ltc: "5f6a01ed1d1e1373114d558b7809f5b61cac6e397b79ac72c45ee33851b62092" };
    for (const mode of ["cfc", "ltc"] as const) {
      const value = descriptor(mode);
      expect(value.sha256).toBe(expected[mode]);
      expect(validateBasicConnectedArchitectureDescriptor(value)).toEqual(value);
      expect(value.owners).toHaveLength(mode === "cfc" ? 20 : 22);
      expect(value.owners[0]).toMatchObject({ name: "decoder.regions.0.decoder.embedding.owner", sourceName: "decoder.embedding.owner",
        scaleBits: 0x2666, rngStream: "s86bd9792742c92d7e09163ca4f6e71a4", initialLevel: null });
      expect(value.owners[1]).toMatchObject({ name: "decoder.regions.1.decoder.regions.0.decoder.embedding.owner",
        sourceName: "decoder.regions.0.decoder.embedding.owner", scaleBits: 1, rngStream: "s0677d0954195d93ae5ad0e0de1637e37", initialLevel: null });
      expect(value.rngBank.regions.map(row => [row.regionId, row.sourceStream, row.streamId, row.bytes, row.sha256])).toEqual([
        ["region-a", "root", "s86bd9792742c92d7e09163ca4f6e71a4", 8, "2".repeat(64)],
        ["region-b", "root", "sd77450bbdb52f975070bc22c26946569", 8, "2".repeat(64)],
        ["region-b", "older.stream", "s0677d0954195d93ae5ad0e0de1637e37", 12, "3".repeat(64)] ]);
      expect(value.rngBank.regions.every(row => row.key === "state.basic_connected_rng." + row.streamId)).toBe(true);
      expect(value.owners.filter(row => row.name.includes("exchange.bridges.")).map(row => row.initialLevel)).toEqual([0, 0, 0, 0, 0, 0]);
      expect(value.owners.find(row => row.name === "memory_bridge")?.scaleBits).toBe(12760);
      expect(value.owners.at(-1)).toEqual({ name: "modalities.selector", rows: 2, columns: 10, bias: true,
        scaleBits: 14336, rngStream: "root", sourceName: null, initialLevel: null });
      expect(basicPackedOwnerPayload(value.owners[0]!.rows, value.owners[0]!.columns, value.owners[0]!.bias).payloadBytes).toBe(8);
      if (mode === "ltc") expect(value.owners.filter(row => row.name.includes("logit")).map(row => [row.scaleBits, row.initialLevel]))
        .toEqual([[0x3400, -1], [0x3400, 0]]);
      // Only each group's order is fixed by Python; retained/new groups may
      // interleave without issuing a different implicit learned namespace.
      const interleaved = structuredClone(value), firstNew = interleaved.owners.splice(2, 1)[0]!;
      interleaved.owners.splice(1, 0, firstNew);
      expect(validateBasicConnectedArchitectureDescriptor(reseal(interleaved))).toEqual(interleaved);
    }
    expect(basicConnectedMappedStreamId("region-b", "older.stream")).toBe("s0677d0954195d93ae5ad0e0de1637e37");
  });

  it("rejects resealed owner, alias, shape and RNG-bank deviations without a solo6 fallback", () => {
    const changes: ((value: BasicConnectedArchitectureDescriptor) => void)[] = [
      value => { value.regions[1]!.sourceId = value.regions[0]!.sourceId; },
      value => { value.regions[0]!.regionId = "root"; },
      value => { value.shape.dModel += 2; },
      value => { value.shape.vocabSize++; },
      value => { value.parents[1]!.parentId = value.parents[0]!.parentId; },
      value => { value.owners[1]!.name = value.owners[0]!.name; },
      value => { value.owners[0]!.scaleBits++; },
      value => { value.owners[0]!.sourceName = "another.original"; },
      value => { value.owners.find(row => row.name.includes("exchange.bridges."))!.initialLevel = 1; },
      value => { value.owners.find(row => row.name === "memory_bridge")!.rngStream = value.owners[0]!.rngStream; },
      value => { value.owners[0]!.rows = Number.MAX_SAFE_INTEGER; value.owners[0]!.columns = 2; },
      value => { value.owners[0]!.scaleBits = 0x7c00; },
      value => { value.owners[0]!.scaleBits = 0; },
      value => { value.rngBank.regions.reverse(); },
      value => { value.rngBank.regions[0]!.key = "state.basic_private_rng"; },
      value => { value.regions[1]!.rngStreams[1]!.bytes = 65537; },
      value => { value.regions[0]!.rngStreams.push({ streamId: "foreign", bytes: 8, sha256: "7".repeat(64) }); },
      value => { value.owners.pop(); },
    ];
    for (const change of changes) {
      const value = descriptor(); change(value);
      expect(() => validateBasicConnectedArchitectureDescriptor(reseal(value))).toThrow();
    }
    expect(() => validateBasicConnectedArchitectureDescriptor({ ...descriptor(), formatVersion: 6 })).toThrow();
    expect(() => validateBasicNativeArchitectureDescriptor(descriptor())).toThrow();
  });

  it("refuses getters, holes, foreign fields and invalid Unicode before implicit reads", () => {
    let invoked = false;
    const getter = structuredClone(descriptor());
    Object.defineProperty(getter.regions[0]!, "dModel", { enumerable: true, get() { invoked = true; return 4; } });
    expect(() => validateBasicConnectedArchitectureDescriptor(getter)).toThrow(); expect(invoked).toBe(false);
    const hole = structuredClone(descriptor()); delete hole.owners[0];
    expect(() => validateBasicConnectedArchitectureDescriptor(hole)).toThrow();
    expect(() => validateBasicConnectedArchitectureDescriptor({ ...descriptor(), verified: true })).toThrow();
    const unicode = descriptor(); unicode.sizing.invalid = "\ud800";
    expect(() => basicConnectedArchitectureSha256(unicode)).toThrow(/Unicode/);
    const nested = descriptor() as unknown as Record<string, unknown>;
    nested.sizing = { grant: { source: true } };
    expect(() => validateBasicConnectedArchitectureDescriptor(nested)).toThrow(/flat/);
    expect(() => validateBasicConnectedArchitectureDescriptor({ ...descriptor(), sha256: "0".repeat(64) })).toThrow(/hash/);
    const largeUnusedSoloField = descriptor(); largeUnusedSoloField.shape.newRootLayers = 1_000_000_000;
    expect(validateBasicConnectedArchitectureDescriptor(reseal(largeUnusedSoloField)).owners).toHaveLength(20);
  });

  it("includes the existing argument-transition exchange as the first of three exact bridge sets", () => {
    const hashes = { cfc: "4b7d014d4a755d1cb78eda11620ba0d2fa7b41cd3e73205d9c517e1f6755ea19",
      ltc: "5f6a01ed1d1e1373114d558b7809f5b61cac6e397b79ac72c45ee33851b62092" };
    for (const mode of ["cfc", "ltc"] as const) {
      const value = descriptor(mode);
      expect(value.sha256).toBe(hashes[mode]);
      expect(value.owners).toHaveLength(mode === "cfc" ? 20 : 22);
      const bridges = value.owners.filter(row => row.name.includes("exchange.bridges."));
      expect(bridges.map(row => row.name)).toEqual([
        "decoder.action_argument_head.transition.exchange.bridges.r1_to_r0",
        "decoder.action_argument_head.transition.exchange.bridges.r0_to_r1",
        "decoder.workspace_exchange.bridges.r1_to_r0", "decoder.workspace_exchange.bridges.r0_to_r1",
        "decoder.cortical_exchange.bridges.r1_to_r0", "decoder.cortical_exchange.bridges.r0_to_r1",
      ]);
      expect(bridges.map(row => [row.rows, row.columns, row.bias, row.rngStream, row.sourceName, row.initialLevel]))
        .toEqual(Array.from({ length: 3 }, () => [[4, 6, false, "root", null, 0], [6, 4, false, "root", null, 0]]).flat());
      const omitted = structuredClone(value);
      omitted.owners = omitted.owners.filter(row => !row.name.startsWith("decoder.action_argument_head.transition.exchange."));
      expect(() => validateBasicConnectedArchitectureDescriptor(reseal(omitted))).toThrow(/recipe/);
      const reordered = structuredClone(value);
      [reordered.owners[4], reordered.owners[6]] = [reordered.owners[6]!, reordered.owners[4]!];
      expect(() => validateBasicConnectedArchitectureDescriptor(reseal(reordered))).toThrow(/recipe/);
      const nonzero = structuredClone(value);
      nonzero.owners[4]!.initialLevel = 1;
      expect(() => validateBasicConnectedArchitectureDescriptor(reseal(nonzero))).toThrow(/recipe/);
    }
  });
});
