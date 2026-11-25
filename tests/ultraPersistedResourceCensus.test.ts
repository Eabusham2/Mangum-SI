/** Closed synthetic manifests test main metadata custody, not engine acceptance. */
import { createHash } from "node:crypto";
import { mkdtemp, mkdir, writeFile, rm, cp, readFile, symlink } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { afterEach, describe, expect, it } from "vitest";
import { readUltraInspectionSource } from "../src/main/ultraInspectionSource";
import { ultraPersistedResourceCensus, requireIssuedUltraPersistedCensus, readUltraPersistedForestCensus, ultraPersistedCensusSource } from "../src/main/ultraPersistedResourceCensus";
import { componentEnginePath } from "../src/main/ultraConnectedCompleteHeader";
import { ultraConnectedArchitectureProfile, ultraSavedArchitectureProfile, requireIssuedUltraConnectedProfile } from "../src/main/ultraConnectedArchitectureProfile";
import { makeUltraNativeArchitecture } from "../src/main/ultraNativeArchitecture";
import { makeUltraConnectedNativeArchitecture, ultraConnectedArchitectureParents, validateUltraConnectedNativeArchitectureDescriptor } from "../src/main/ultraConnectedArchitecture";
import { GIB, MIB, ResourcePlanner } from "../src/main/resourcePlanner";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { prepareUltraFullMerge, requirePreparedUltraFullMerge } from "../src/main/ultraFullMergeHost";
import { BrainRepository } from "../src/main/brainRepository";
import { DEFAULT_CONFIG } from "../src/shared/types";
import type { FullMergeAssemblyInput } from "../src/main/fullBrainMerge";
import { verifyUltraConnectedOrigin } from "../src/main/ultraConnectedOrigin";
import { wholeBrainCatalogBinding, wholeBrainCatalogCanonical as canonical, wholeBrainCatalogDigest } from "../src/main/wholeBrainCatalogPortability";
import type { DeviceResourceTopology } from "../src/shared/deviceResources";

const SHA = (value: string | Uint8Array) => createHash("sha256").update(value).digest("hex");
const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
type Row = Record<string, any>;
const roles = ["I", "II", "III", "IV", "V", "VI"];
const controls = ["integration_tau", "threshold", "adaptation_gain", "trace_tau", "response_rise_tau", "response_decay_span",
  "modulation_gain", "competition_gain", "branch0_tau", "branch1_tau", "branch0_route", "branch1_route", "branch0_mix", "branch1_mix",
  "gate_bias", "gate_input", "gate_feedback", "gate_state", "gate_pending", "transmission_delay"];

function matrix(rows: number, columns: number, parallel = 0): Row {
  const endpoints = Buffer.alloc(parallel * 24);
  for (let index = 0; index < parallel; index++) endpoints.writeBigUInt64LE(BigInt(index), index * 24);
  return { format: "omni-ultra-connections", version: 1, shape: [rows, columns], strengthCodebook: Array.from({ length: 26 }, (_, index) => index + 1),
    signs: Buffer.alloc(rows * Math.ceil(columns * 2 / 8)), strengths: Buffer.alloc(rows * Math.ceil(columns * 5 / 8)),
    resistance: Buffer.alloc(rows * Math.ceil(columns * 4 / 8)), parallel: { nextId: parallel, endpoints,
      signs: Buffer.alloc(Math.ceil(parallel * 2 / 8)), strengths: Buffer.alloc(Math.ceil(parallel * 5 / 8)), resistance: Buffer.alloc(Math.ceil(parallel * 4 / 8)) } };
}
function nativeState(): Row {
  const projections: Row[] = [], views: Row[] = [];
  function projection(path: string, rows: number, columns: number, embedding = false, parallel = 0): void {
    const id = "fixture:" + path;
    projections.push({ ownerId: id, paths: [path + ".owner"], state: { format: "omni-ultra-torch-packed-owner", version: 2,
      owner_id: id, matrix: matrix(rows, columns, parallel), bias: null, eligibility: Buffer.alloc(2 * (rows * columns + parallel)),
      bias_eligibility: Buffer.alloc(0), row_stability: Buffer.alloc(rows), bias_row_stability: Buffer.alloc(0),
      scale: .75, learning_rate: .01, revision: 9, stability_strength: .1, pending_stability_events: 7 } });
    views.push({ path, aliasOf: path, type: embedding ? "UltraPackedEmbedding" : "UltraPackedLinear", configuration: embedding ?
      { format: "omni-ultra-torch-embedding", version: 2, owner_id: id, shape: [rows, columns], padding_idx: null, dtype: "torch.float32" } :
      { format: "omni-ultra-torch-linear", version: 2, owner_id: id, bias: false, in_features: columns, out_features: rows } });
  }
  projection("decoder.embedding", 261, 4, true, 2);
  projection("decoder.global_workspace.latent_table.projection", 4, 8);
  projection("memory_bridge", 4, 16); projection("router.input_projection", 2, 4);
  for (let index = 0; index < 3; index++) projection(`decoder.blocks.${index}.attention.qkv`, 12, 4);
  return { format: "omni-ultra-native-neural-state", version: 2, ownerScope: "fixture:neural", revision: 9, projections,
    recurrences: [{ ownerId: "fixture:recurrence", paths: ["router.synapses"], state: { format: "omni-ultra-native-stdp-recurrence", version: 1,
      ownerId: "fixture:recurrence", shape: [2, 2], storage: "resident", preTrace: Buffer.alloc(8), postTrace: Buffer.alloc(8),
      nextLayers: [[0, 0, 8]], layers: [{ key: [0, 0, 7], matrix: matrix(64, 64), controls: { eligibility: Buffer.alloc(8192), present: Buffer.alloc(512) } }] } }],
    cortical: [{ ownerId: "fixture:cortex", paths: ["decoder._ultra_cortical_region.control_owner"], state: {
      format: "omni-ultra-tensor-cortical-controls", version: 2, owner_id: "fixture:cortex", width: 4,
      codes: Object.fromEntries(roles.map(role => [role, Object.fromEntries(controls.map(name => [name, Buffer.alloc(4)]))])),
      remainders: Object.fromEntries(roles.map(role => [role, Object.fromEntries(controls.map(name => [name, Buffer.alloc(8)]))])) } }],
    activity: [{ ownerId: "fixture:activity", paths: ["decoder.tool_route_head"], configuration: { type: "ToolRouteHead" },
      buffers: { experience_updates: { dtype: "int64", shape: [], values: Buffer.alloc(8) } } }], views };
}

async function fixture(change?: (state: Row) => void, nodeDelta = 0,
  settings: { brainId?: string; metadata?: Row; config?: Row; neuralOwner?: string; currentMemories?: Row[] } = {}): Promise<string> {
  const root = await mkdtemp(join(tmpdir(), "omni-ultra-census-")); roots.push(root);
  const brainId = settings.brainId ?? "census-fixture", neuralState = nativeState(); change?.(neuralState);
  async function component(role: string, owner: string, state: Row) {
    const blobs = new Map<string, Buffer>(); let nodes = 0;
    function tagged(value: unknown): unknown {
      nodes++;
      if (Buffer.isBuffer(value)) { const digest = SHA(value); blobs.set(digest, value); return ["x", digest]; }
      if (value === null) return ["n"];
      if (typeof value === "string") return ["s", value];
      if (typeof value === "boolean") return ["b", value];
      if (typeof value === "number") return Number.isSafeInteger(value) ? ["i", String(value)] : ["f", value];
      if (Array.isArray(value)) return ["l", value.map(tagged)];
      return ["d", Object.entries(value as Row).map(([key, item]) => [key, tagged(item)])];
    }
    const tree = tagged(state), generation = "gen-" + SHA(role).slice(0, 32);
    const manifest = { format: "omni-ultra-state", version: 1, owner, generation, revision: 9, tree,
      nodeCount: nodes + (role === "neural" ? nodeDelta : 0), payloadBytes: [...blobs.values()].reduce((sum, value) => sum + value.length, 0),
      blobs: [...blobs].map(([sha256, value]) => ({ sha256, size: value.length })) };
    const target = join(root, "ultra-state", role, generation); await mkdir(target, { recursive: true });
    await writeFile(join(root, "ultra-state", role, "OWNER.json"), canonical({ format: "omni-ultra-state-owner", version: 1, owner }));
    await writeFile(join(target, "generation.json"), canonical({ format: "omni-ultra-state-generation", version: 1, owner, generation, revision: 9 }));
    const raw = canonical(manifest); await writeFile(join(target, "manifest.json"), raw);
    // Deliberately no blob files: this consumer must never load packed data.
    return { format: "omni-ultra-state-pointer", version: 1, owner, generation, revision: 9, manifestSha256: SHA(raw) };
  }
  const identity = settings.metadata?.nativeIdentity ?? { format: "omni-ultra-native-construction-identity", version: 1, constructionOwner: "fixture:" + brainId };
  const neural = await component("neural", settings.neuralOwner ?? "brain-ultra:" + SHA(identity.constructionOwner), neuralState);
  const counts = { neurons: 4, assemblies: 2, synapses: 3 };
  const memory = await component("memory", "fixture:memory", { format: "omni-ultra-neural-substrate", version: 2, owner: "fixture:memory", counts,
    vectors: Buffer.alloc(400), graphPacked: Buffer.alloc(300), retainedSources: Buffer.alloc(50) });
  const mutable = { format: "omni-ultra-native-neural-component", version: 1, pointer: neural };
  const substrate = { format: "omni-ultra-native-memory-component", version: 1, pointer: memory, counts };
  const connected = settings.metadata?.ultra_connected;
  if (connected) { connected.neural = mutable; connected.bridge.memory = substrate; }
  const host = await component("host", "brain-ultra-complete:" + SHA(brainId), { format: "omni-ultra-complete-brain-state", version: connected ? 2 : 1,
    brainId, neural, memory, binding: { format: "omni-ultra-ingestion-generation-binding", version: 1, neural: mutable, memory: substrate,
      parameterChecksum: "a".repeat(64) }, ...(connected ? { connected } : {}), acceptedCursor: Buffer.alloc(4096), pausedContext: Buffer.alloc(65536), privateRng: Buffer.alloc(5056) });
  const metadata: Row = { brain_id: brainId, config: { d_model: 4, d_ff: 12, n_heads: 2, idea_dim: 4, n_layers: 1, vsa_dim: 16, router_neurons: 2,
    working_memory_slots: 32, hardware_tier: "ultra-workstation", native_architecture: makeUltraNativeArchitecture({ dModel: 4, feedForward: 12, layers: 1,
      nHeads: 2, vsaDimensions: 16, routerNeurons: 2, modalityChannels: 1, imageSize: 8, audioSamples: 4, videoFrames: 2,
      workingMemoryItems: 32, workspaceLatents: 8, vocabSize: 261, liquidMode: "cfc" }, {}), ...settings.config },
    mutable_state: mutable, substrate: { persistence: substrate }, attention_overlay: {}, nativeIdentity: identity, ...settings.metadata };
  if (metadata.ultra_connected) {
    metadata.ultra_connected.neural = mutable;
    metadata.ultra_connected.bridge.memory = substrate;
    metadata.whole_brain_catalog = { binding: { nativeSource: { format: "omni-ultra-store2-catalog-binding", version: 2, neural, memory,
      rootMemoryRegionId: connected.ownership.bridgeRegionId, connectedStateSha256: wholeBrainCatalogDigest(connected), currentMemories: settings.currentMemories ?? [] } } };
  }
  const binding = wholeBrainCatalogBinding(metadata);
  metadata.whole_brain_catalog = { format: "omni-whole-brain-catalog", version: 1, brainId, binding, bindingSha256: wholeBrainCatalogDigest(binding) };
  metadata.ultra_state = { format: "omni-ultra-complete-brain-state", version: 1, pointer: host, metadataSha256: SHA(canonical(metadata)) };
  await writeFile(join(root, "brain.json"), canonical(metadata));
  fixtureStates.set(root, neuralState); fixtureWidths.set(root, metadata.config.d_model);
  return root;
}

async function connectedFixture(children: string[], brainId: string,
  settings: { regionIds?: string[]; descriptor?: ReturnType<typeof makeUltraConnectedNativeArchitecture> } = {}): Promise<string> {
  const parents: Row[] = [], components: Row[] = [], states: Row[] = [], currentMemories: Row[] = [];
  const censuses = await Promise.all(children.map(async child => {
    const metadata = JSON.parse(await readFile(join(child, "brain.json"), "utf8"));
    return readUltraPersistedForestCensus(child, metadata.brain_id);
  }));
  for (const [index, child] of children.entries()) {
    const raw = await readFile(join(child, "brain.json")), metadata = JSON.parse(raw.toString()), regionId = settings.regionIds?.[index] ?? "r" + index;
    const proof = await readUltraInspectionSource(child, metadata.brain_id);
    // Recover the already known typed fixture, preserving Buffer identity.
    // Nested native3 fixture contents are retained in this test-only registry.
    const state = fixtureStates.get(child)!;
    const address = (id: string): [string, string] => {
      if (state.version === 2) return [regionId, id];
      const prior = JSON.parse(id); return [JSON.stringify([regionId, prior[0]]), prior[1]];
    };
    const qualified = [...state.projections, ...state.recurrences, ...state.cortical].map(entry => address(entry.ownerId));
    const recorded = new Set(qualified.map(value => JSON.stringify(value)));
    const retained = state.version === 3 ? state.connectedOwnership.components.flatMap((component: Row) => component.qualifiedOwnerAddresses)
      : [[null, metadata.substrate.persistence.pointer.owner]];
    for (const pair of retained) {
      const value: [string, string] = state.version === 3 ? [JSON.stringify([regionId, pair[0]]), pair[1]] : [regionId, pair[1]];
      if (!recorded.has(JSON.stringify(value))) { qualified.push(value); recorded.add(JSON.stringify(value)); }
    }
    const learned = qualified.map(value => value[1]);
    components.push({ regionId, parentIds: [metadata.brain_id], completeSha256: SHA(raw), runtimeSha256: "b".repeat(64),
      nativeOwnerIds: learned, qualifiedOwnerAddresses: qualified });
    parents.push({ regionId, parentIds: [metadata.brain_id], sourceBrainId: metadata.brain_id,
      sourceEnginePath: componentEnginePath(regionId, "source"), sourceOriginalParent: metadata.ultra_state,
      sourceMetadataSha256: SHA(raw), currentBrainId: metadata.brain_id,
      currentEnginePath: componentEnginePath(regionId, "current", metadata.ultra_state.pointer.generation),
      currentParent: metadata.ultra_state, currentMetadataSha256: proof.metadataSha256 });
    const parentPath = parents.at(-1)!.currentEnginePath;
    currentMemories.push({ regionId: metadata.ultra_connected ? JSON.stringify([regionId, metadata.ultra_connected.ownership.bridgeRegionId]) : regionId,
      enginePath: parentPath, brainId: metadata.brain_id, metadataSha256: proof.metadataSha256, parent: metadata.ultra_state, memory: metadata.substrate.persistence.pointer });
    const inherited = (proof.binding.nativeSource as Row).currentMemories ?? [];
    for (const entry of inherited) currentMemories.push({ ...entry, regionId: JSON.stringify([regionId, entry.regionId]), enginePath: parentPath + "/" + entry.enginePath });
    const clone = cloneState(state);
    for (const key of ["projections", "recurrences", "cortical", "activity"]) for (const entry of clone[key]) {
      entry.ownerId = JSON.stringify(address(entry.ownerId)); entry.paths = entry.paths.map((path: string) => `decoder.regions.${index}.` + path);
    }
    for (const view of clone.views) { view.path = `decoder.regions.${index}.` + view.path; view.aliasOf = `decoder.regions.${index}.` + view.aliasOf; }
    states.push(clone);
  }
  const d = children.reduce((sum, child) => sum + fixtureWidths.get(child)!, 0), vsa = d * 4;
  const neurons = censuses.reduce((sum, source) => sum + source.routerNeurons, 0);
  const extra = nativeState(), newOwners: Row[] = extra.projections.filter((entry: Row) => ["memory_bridge.owner", "router.input_projection.owner"].includes(entry.paths[0]));
  for (const entry of newOwners) {
    const root = entry.paths[0] === "memory_bridge.owner", rows = root ? d : neurons, columns = root ? vsa : d;
    entry.state.matrix = matrix(rows, columns); entry.state.eligibility = Buffer.alloc(2 * rows * columns); entry.state.row_stability = Buffer.alloc(rows);
    entry.ownerId = JSON.stringify(["connections", entry.ownerId]);
  }
  components.push({ regionId: "connections", parentIds: ["connections"], completeSha256: "c".repeat(64), runtimeSha256: "d".repeat(64),
    nativeOwnerIds: [...newOwners.map((entry: Row) => entry.state.owner_id), "fixture:memory"],
    qualifiedOwnerAddresses: [...newOwners.map((entry: Row) => ["connections", entry.state.owner_id]), ["connections", "fixture:memory"]] });
  const body = { format: "omni-ultra-connected-ownership", version: 2, bridgeRegionId: "connections", components };
  const ownership = { ...body, sha256: SHA(canonical(body)) };
  const state: Row = { format: "omni-ultra-native-neural-state", version: 3, ownerScope: "fixture:connected", revision: 9,
    projections: [...newOwners, ...states.flatMap(value => value.projections)], recurrences: states.flatMap(value => value.recurrences),
    cortical: states.flatMap(value => value.cortical), activity: states.flatMap(value => value.activity), views: states.flatMap(value => value.views), connectedOwnership: ownership };
  const identity = { format: "omni-ultra-native-construction-identity", version: 1, constructionOwner: "fixture:" + brainId };
  const header = { format: "omni-ultra-connected-complete-components", version: 1, ownership, neural: null,
    bridge: { nativeIdentity: identity, memory: null }, parents };
  const descriptor = settings.descriptor ?? makeUltraConnectedNativeArchitecture({ dModel: d, feedForward: d * 3, layers: 1, nHeads: 2, vsaDimensions: vsa,
    routerNeurons: neurons, modalityChannels: 1, imageSize: 8, audioSamples: 4, videoFrames: 2, workingMemoryItems: 32, workspaceLatents: 8, vocabSize: 261, liquidMode: "cfc" },
  ultraConnectedArchitectureParents(censuses.map((census, index) => ({ regionId: settings.regionIds?.[index] ?? "r" + index, parentIds: [census.source.brainId], census }))), {});
  const regionsBody = { format: "omni-ultra-connected-regions", formatVersion: 1, nativeOwnership: ownership,
    regions: parents.map((parent, index) => ({ regionId: parent.regionId, parentId: parent.sourceBrainId, parentIds: parent.parentIds,
      config: censuses[index] && JSON.parse(JSON.stringify((ultraPersistedCensusSource(censuses[index]!).metadata as Row).config)),
      sourceMetadataSha256: parent.sourceMetadataSha256, sourceComplete: parent.sourceOriginalParent })) };
  const regions = { ...regionsBody, sha256: SHA(canonical(regionsBody)) };
  const root = await fixture(value => { for (const key of Object.keys(value)) delete value[key]; Object.assign(value, state); }, 0,
    { brainId, neuralOwner: "brain-ultra:" + SHA(identity.constructionOwner), metadata: { nativeIdentity: identity, ultra_connected: header, connected_regions: regions }, currentMemories,
      config: { d_model: d, idea_dim: d, n_heads: descriptor.shape.nHeads, vsa_dim: vsa, d_ff: d * 3,
        router_neurons: neurons, native_architecture: descriptor } });
  fixtureStates.set(root, state); fixtureWidths.set(root, d);
  for (const [index, child] of children.entries()) {
    const destination = join(root, parents[index]!.currentEnginePath); await mkdir(join(destination, ".."), { recursive: true });
    await cp(child, destination, { recursive: true });
  }
  return root;
}
const fixtureStates = new Map<string, Row>(), fixtureWidths = new Map<string, number>();
function cloneState(value: any): any {
  if (Buffer.isBuffer(value)) return Buffer.from(value);
  if (Array.isArray(value)) return value.map(cloneState);
  if (value && typeof value === "object") return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, cloneState(item)]));
  return value;
}

describe("main-owned actual saved Ultra resource census", () => {
  it("binds transposed convolution bias to its exact view and output channels, not flattened kernel rows", async () => {
    const addConvolution = (state: Row) => {
      const path = "modalities.image_decoder.decoder.2", id = "fixture:" + path;
      state.projections.push({ ownerId: id, paths: [path + ".owner"], state: {
        ...cloneState(state.projections[2].state), owner_id: id, matrix: matrix(48, 1), bias: matrix(1, 3),
        eligibility: Buffer.alloc(96), bias_eligibility: Buffer.alloc(6), row_stability: Buffer.alloc(48), bias_row_stability: Buffer.alloc(1) } });
      state.views.push({ path, aliasOf: path, type: "UltraPackedConvTranspose2d", configuration: {
        format: "omni-ultra-convolution-view", version: 1, owner_id: id, dimensions: 2, transposed: true,
        in_channels: 1, out_channels: 3, kernel: [4, 4], stride: [2, 2], padding: [1, 1], dilation: [1, 1],
        groups: 1, padding_mode: "zeros", output_padding: [0, 0] } });
    };
    const census = await readUltraPersistedForestCensus(await fixture(addConvolution), "census-fixture");
    expect(census.projectionOwners).toBe(8);
    for (const corrupt of [
      (state: Row) => { state.views.at(-1).configuration.owner_id = "foreign"; },
      (state: Row) => { state.views.at(-1).configuration.kernel = [2, 4]; },
      (state: Row) => { state.views.at(-1).configuration.groups = 2; },
      (state: Row) => { state.views.at(-1).configuration.output_padding = [2, 0]; },
      (state: Row) => { state.views.pop(); },
      (state: Row) => { state.views.push(cloneState(state.views.at(-1))); },
    ]) {
      const root = await fixture(state => { addConvolution(state); corrupt(state); });
      await expect(readUltraPersistedForestCensus(root, "census-fixture")).rejects.toThrow(/convolution|bias|view path/);
    }
  });

  it("counts retained/grown packed owners, parallel credits, recurrence layers and host activity without reading a weight", async () => {
    const root = await fixture(), proof = await readUltraInspectionSource(root, "census-fixture");
    const admissions: number[] = [];
    const census = await ultraPersistedResourceCensus(proof, { admit: bytes => { admissions.push(bytes); } });
    expect(census.completeForest).toBe(true); expect(census.projectionOwners).toBe(7);
    expect(census.geometry.leaves).toEqual([{ prefix: "decoder.", width: 4, layers: 3, workspaceSlots: 8 }]);
    expect(census.geometry.attentionLayers).toBe(3); // not the stale config.n_layers=1
    expect(census.parallelContactSlots).toBe(2); expect(census.activeParallelContacts).toBe(2);
    expect(census.allocatedConnectionSlots).toBeGreaterThan(4096);
    expect(census.recurrentControlAndTraceBytes).toBe(16 + 8192 + 512);
    expect(census.memoryLogicalBinaryBytes).toBe(750);
    expect(census.hostLogicalBinaryBytes).toBe(4096 + 65536 + 5056);
    expect(census.learnedCellControlBytes).toBe(6 * 20 * 4);
    expect(census.corticalReadoutBytesPerToken).toBe(16);
    expect(census.neuralLogicalBinaryBytes + census.memoryLogicalBinaryBytes + census.hostLogicalBinaryBytes).toBeGreaterThan(census.physicalPayloadBytes);
    expect(census.savedBytesAreOsRss).toBe(false); expect(census.neuralThroughputOrQualityMeasured).toBe(false);
    expect(census.source.metadataSha256).toBe(proof.metadataSha256);
    expect(admissions.length).toBe(1); expect(Object.isFrozen(census.geometry.leaves)).toBe(true);
    expect(requireIssuedUltraPersistedCensus(census)).toBe(census);
    expect(() => requireIssuedUltraPersistedCensus(structuredClone(census))).toThrow("main-issued");
  });

  it("interprets the actual six-root snapshot layout without rewriting durable alias paths", async () => {
    const names = ["decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities"];
    const indexed = (path: string) => {
      const index = names.indexOf(path.split(".")[0]!);
      if (index < 0) throw new Error("fixture root differs");
      return `roots.${index}` + path.slice(names[index]!.length);
    };
    const root = await fixture(state => {
      const table = state.projections[1], view = state.views[1];
      table.paths = ["decoder.global_workspace.latent_table.owner"];
      table.state.matrix = matrix(8, 4); table.state.row_stability = Buffer.alloc(8);
      view.path = view.aliasOf = "decoder.global_workspace.latent_table";
      view.type = "UltraPackedEmbedding";
      view.configuration = { format: "omni-ultra-torch-embedding", version: 2, owner_id: table.ownerId,
        shape: [8, 4], padding_idx: null, dtype: "torch.float32" };
      for (const family of ["projections", "recurrences", "cortical", "activity"]) {
        for (const entry of state[family]) entry.paths = entry.paths.map(indexed);
      }
      for (const view of state.views) { view.path = indexed(view.path); view.aliasOf = indexed(view.aliasOf); }
    });
    const proof = await readUltraInspectionSource(root, "census-fixture"), census = await ultraPersistedResourceCensus(proof);
    expect(census.geometry.leaves).toEqual([{ prefix: "roots.0.", width: 4, layers: 3, workspaceSlots: 8 }]);
    expect(census.dModel).toBe(4); expect(census.routerNeurons).toBe(2); expect(census.vsaDimensions).toBe(16);
    expect(census.rootRouteRegistryBytes).toBe(8);
    expect(JSON.stringify(proof.neuralManifest)).toContain("roots.0.embedding");
    const foreign = await fixture(state => { state.projections[0].paths = ["roots.6.embedding.owner"]; });
    await expect(ultraPersistedResourceCensus(await readUltraInspectionSource(foreign, "census-fixture"))).rejects.toThrow("root index");
    const ambiguous = await fixture(state => { state.projections[2].paths.push("roots.0.embedding.owner"); });
    await expect(ultraPersistedResourceCensus(await readUltraInspectionSource(ambiguous, "census-fixture"))).rejects.toThrow("different packed owner");
  });

  it("refuses forged proof objects, 16-level reinterpretation and omitted credit geometry", async () => {
    const proof = await readUltraInspectionSource(await fixture(), "census-fixture");
    await expect(ultraPersistedResourceCensus(structuredClone(proof))).rejects.toThrow("main-issued");
    const legacy = await fixture(state => { state.projections[0].state.matrix.strengthCodebook = Array.from({ length: 16 }, (_, index) => index + 1); });
    await expect(ultraPersistedResourceCensus(await readUltraInspectionSource(legacy, "census-fixture"))).rejects.toThrow("26-level");
    const credit = await fixture(state => { state.projections[0].state.eligibility = Buffer.alloc(1); });
    await expect(ultraPersistedResourceCensus(await readUltraInspectionSource(credit, "census-fixture"))).rejects.toThrow("geometry");
  });

  it("profiles actual journal-grown router owners without rewriting original config or trusting declared counts", async () => {
    const domain = "brain-ultra:" + SHA("fixture:census-fixture");
    const geometry: Row = { format: "omni-ultra-native-router-geometry", version: 1, domainOwner: domain, targetPaths: ["router"],
      inputOwnerId: "fixture:router.input_projection", outputOwnerId: "fixture:router.output_projection", recurrenceOwnerId: "fixture:recurrence",
      baseNeurons: 2, baseRegionEnds: [2], neurons: 5, regionEnds: [2, 3, 5], records: [
        { ordinal: 0, neuronsBefore: 2, neuronsAfter: 5, regionEndsBefore: [2], regionSizes: [1, 2], rngBefore: "0011", rngAfter: "2233" }] };
    const grown = (state: Row) => {
      state.ownerScope = domain;
      const incoming = state.projections.find((entry: Row) => entry.ownerId === geometry.inputOwnerId);
      incoming.state.matrix = matrix(5, 4); incoming.state.eligibility = Buffer.alloc(40); incoming.state.row_stability = Buffer.alloc(5);
      const output = cloneState(incoming); output.ownerId = output.state.owner_id = geometry.outputOwnerId;
      output.paths = ["router.output_projection.owner"]; output.state.matrix = matrix(4, 5); output.state.row_stability = Buffer.alloc(4);
      state.projections.push(output);
      const recurrent = state.recurrences[0].state;
      recurrent.shape = [5, 5]; recurrent.preTrace = Buffer.alloc(20); recurrent.postTrace = Buffer.alloc(20);
      recurrent.layers[0].matrix = matrix(5, 5);
      recurrent.layers[0].controls = { eligibility: Buffer.alloc(50), stability: Buffer.alloc(100), uses: Buffer.alloc(100) };
      const buffer = (dtype: string, shape: number[], bytes: number) => ({ dtype, shape, endianness: "little", data: Buffer.alloc(bytes) });
      state.activity.push({ ownerId: "fixture:router", paths: ["router"], configuration: { type: "AssociativeSpikingRouter", ideaDim: 4, neurons: 5 },
        buffers: { active_prefix_neurons: buffer("int64", [], 8), region_ends: buffer("int64", [3], 24) } });
      state.activity.push({ ownerId: "fixture:population", paths: ["router.population"], configuration: { type: "LIFPopulation", neurons: 5 },
        buffers: { membrane: buffer("float32", [5], 20), spike_count: buffer("float32", [5], 20) } });
    };
    const engine = await fixture(grown, 0, { metadata: { ultra_router_geometry: geometry } });
    const census = await ultraPersistedResourceCensus(await readUltraInspectionSource(engine, "census-fixture"));
    expect(census.routerNeurons).toBe(5);
    expect((ultraPersistedCensusSource(census).metadata.config as Row).router_neurons).toBe(2);
    const missing = await fixture(grown);
    await expect(ultraPersistedResourceCensus(await readUltraInspectionSource(missing, "census-fixture"))).rejects.toThrow("config differs");
    const wrong = await fixture(grown, 0, { metadata: { ultra_router_geometry: { ...geometry, outputOwnerId: "unrelated-owner" } } });
    await expect(ultraPersistedResourceCensus(await readUltraInspectionSource(wrong, "census-fixture"))).rejects.toThrow("owner/activity");
  });

  it("rejects a hash-bound but incomplete node census before allocation policy", async () => {
    const root = await fixture(undefined, 1), proof = await readUltraInspectionSource(root, "census-fixture");
    await expect(ultraPersistedResourceCensus(proof)).rejects.toThrow("inventory is incomplete");
  });

  it("joins nested CURRENT memories/accepted activity once without double-counting flattened neural owners", async () => {
    const a = await fixture(undefined, 0, { brainId: "a" }), b = await fixture(undefined, 0, { brainId: "b" });
    const joined = await connectedFixture([a, b], "joined"), root = await connectedFixture([joined, a], "nested");
    const direct = await ultraPersistedResourceCensus(await readUltraInspectionSource(root, "nested"));
    expect(direct.completeForest).toBe(false);
    const census = await readUltraPersistedForestCensus(root, "nested");
    expect(census.completeForest).toBe(true);
    // root + joined + its two original current parents + the independent a.
    expect(census.memoryLogicalBinaryBytes).toBe(5 * 750);
    expect(census.hostLogicalBinaryBytes).toBe(5 * (4096 + 65536 + 5056));
    expect(census.neuralLogicalBinaryBytes).toBe(direct.neuralLogicalBinaryBytes);
    expect(census.projectionOwners).toBe(direct.projectionOwners);
    expect(census.allocatedConnectionSlots).toBe(direct.allocatedConnectionSlots);
    expect(census.geometry.leaves).toHaveLength(3);
    expect(census.physicalPayloadBytes).toBeGreaterThan(direct.physicalPayloadBytes);
    expect(census.memoryCounts.neurons).toBe(20);
    // No /source/engine directories exist: ancestry is not another live model.
  });

  it("refuses a replaced CURRENT child or a symlink before returning a reusable census", async () => {
    const child = await fixture(undefined, 0, { brainId: "child" }), root = await connectedFixture([child], "outer");
    const metadata = JSON.parse(await readFile(join(root, "brain.json"), "utf8"));
    const current = join(root, metadata.ultra_connected.parents[0].currentEnginePath);
    const raw = await readFile(join(current, "brain.json"), "utf8");
    await writeFile(join(current, "brain.json"), raw + " ");
    await expect(readUltraPersistedForestCensus(root, "outer")).rejects.toThrow("Ultra source metadata checksum/path differs.");
    await writeFile(join(current, "brain.json"), raw);
    await rm(current, { recursive: true }); await symlink(child, current, "dir");
    await expect(readUltraPersistedForestCensus(root, "outer")).rejects.toThrow("Ultra metadata escapes its owned engine.");
  });

  it("sizes one shared envelope from issued actual forests and only real new bridge maps", async () => {
    const a = await readUltraPersistedForestCensus(await fixture(undefined, 0, { brainId: "a" }), "a");
    const b = await readUltraPersistedForestCensus(await fixture(undefined, 0, { brainId: "b" }), "b");
    const parents = [{ regionId: "first", parentIds: ["a"], census: a }, { regionId: "second", parentIds: ["b"], census: b }];
    const input = { hardwareTier: "ultra-workstation" as const, workingMemoryItems: 32, selectedSystemRamBudgetBytes: 8 * 1024 ** 3,
      runtimeBaselineReserveBytes: 256 * 1024 ** 2, selectedStoragePoolBytes: 64 * 1024 ** 3, estimatedTrainingSourceBytes: 0,
      measuredStorageBytesPerSecond: 100 * 1024 ** 2, acceleratorAvailable: false, baselineContextTokens: 256 };
    const shape = { ideaDimensions: 8, vsaDimensions: 32, routerNeurons: 4, modalityChannels: 1, liquidMode: "cfc" as const };
    const profile = ultraConnectedArchitectureProfile(input, parents, shape);
    expect(requireIssuedUltraConnectedProfile(profile)).toBe(profile);
    expect(() => requireIssuedUltraConnectedProfile(structuredClone(profile))).toThrow("main-issued");
    expect(profile.nativeArchitecture).toBeUndefined();
    expect(profile.parentActualInventories[0]!.projectionOwners).toBe(a.projectionOwners);
    expect(profile.newBridgeInventory!.newCorticalControlOwners).toBe(0);
    expect(profile.modelContextGeometry.leaves).toHaveLength(2);
    expect(profile.modelContextGeometry.attentionLayers).toBe(6); // both ACTUAL grown decoder depths
    expect(profile.modelContextGeometry.kvBytesPerToken).toBe(a.geometry.kvBytesPerToken + b.geometry.kvBytesPerToken);
    expect(profile.selectedEnvelope.runtimeReserveBytes).toBe(input.runtimeBaselineReserveBytes); // once, not per parent
    expect(profile.selectedEnvelope.coreBytes + profile.selectedEnvelope.activityBytes + profile.selectedEnvelope.transferBytes)
      .toBe(input.selectedSystemRamBudgetBytes - input.runtimeBaselineReserveBytes);
    expect(profile.preservedHostBytes).toBe(a.hostLogicalBinaryBytes + b.hostLogicalBinaryBytes);
    expect(profile.allocationFits).toBe(true);
    const tiny = ultraConnectedArchitectureProfile({ ...input, selectedSystemRamBudgetBytes: input.runtimeBaselineReserveBytes + profile.minimumReadTileResidencyBytes }, parents, shape);
    expect(tiny.allocationFits).toBe(false); // not each parent's separate full RAM allowance
    expect(() => ultraConnectedArchitectureProfile(input, [{ ...parents[0]!, census: structuredClone(a) }], { ...shape, ideaDimensions: 4, vsaDimensions: 16 })).toThrow("main-issued");
    const saved = ultraSavedArchitectureProfile(input, a);
    expect(saved.newBridgeInventory).toBeUndefined();
    expect(saved.modelContextGeometry).toEqual(a.geometry);
    expect(saved.checkpointTensorBytes).toBe(a.physicalPayloadBytes);
    expect(saved.workingSetIsOsRssGuarantee).toBe(false);
  });

  it("joins actual recursive source readers to the planner and engine descriptor4 acceptance", async () => {
    const aRoot = await fixture(undefined, 0, { brainId: "a" }), bRoot = await fixture(undefined, 0, { brainId: "b" });
    const joinedRoot = await connectedFixture([aRoot, bRoot], "joined");
    const a = await readUltraPersistedForestCensus(aRoot, "a"), joined = await readUltraPersistedForestCensus(joinedRoot, "joined");
    const host = new ResourcePlanner("/inert-main-ultra-current-census", {
      readResources: async () => ({ totalMemoryBytes: 32 * GIB, availableMemoryBytes: 24 * GIB, diskTotalBytes: 500 * GIB, diskFreeBytes: 200 * GIB }),
      benchmark: async () => ({ measuredAt: "2026-10-28T12:00:00Z", sampleBytes: 4096, memoryBytesPerSecond: 20 * GIB, storageBytesPerSecond: GIB, cacheHit: true })
    });
    const existing = await host.planUltraConnected({ hardwareTier: "ultra-workstation", mode: "manual", requestedItems: "1", requestedContextTokens: "256" },
      { currentCensus: joined, admissionScope: "existing-runtime", enforceContextFloor: false });
    expect(existing.allowed, existing.blockers.join("\n")).toBe(true);
    expect(existing.selectedItems).toBe(32); // never shrink original learned geometry
    expect(existing.nativeArchitecture!.formatVersion).toBe(4);
    expect(existing.architecture.modelContextGeometry.attentionLayers).toBe(6);
    expect(existing.architecture.preservedHostBytes).toBe(3 * (4096 + 65536 + 5056));
    expect(existing.resources.modelParameterCount).toBeUndefined(); // masks were not read
    expect(existing.resources.minimumLayerResidencyBytes).toBe(existing.architecture.minimumReadTileResidencyBytes);
    const parents = [{ regionId: "joined-region", parentIds: ["joined"], census: joined }, { regionId: "a-region", parentIds: ["a"], census: a }];
    const shape = { dModel: 12, feedForward: 36, layers: 1, nHeads: 2, vsaDimensions: 48, routerNeurons: 6,
      modalityChannels: 1, imageSize: 8, audioSamples: 4, videoFrames: 2, workingMemoryItems: 32, workspaceLatents: 8, vocabSize: 261, liquidMode: "cfc" as const };
    const next = await host.planUltraConnected({ hardwareTier: "ultra-workstation", mode: "manual", requestedItems: "32", requestedContextTokens: "256" },
      { parents, shape, enforceContextFloor: false });
    expect(next.allowed, next.blockers.join("\n")).toBe(true);
    const descriptor = validateUltraConnectedNativeArchitectureDescriptor(next.nativeArchitecture);
    expect(descriptor.connected.parents[0]!.actualInventory.memoryLogicalBinaryBytes).toBe(joined.memoryLogicalBinaryBytes);
    expect(descriptor.connected.parents[0]!.architecture.formatVersion).toBe(4);
    expect(descriptor.inventory.parentActualInventory.neuralLogicalBinaryBytes).toBe(joined.neuralLogicalBinaryBytes + a.neuralLogicalBinaryBytes);
    expect(next.context.evidence.modelLayers).toBe(9); // three actual grown leaves, not outer shape.layers=1
    expect(next.architecture.selectedEnvelope.systemRamBytes).toBe(next.resources.systemRamBudgetBytes);
    expect(next.architecture.selectedEnvelope.runtimeReserveBytes).toBe(next.resources.runtimeOverheadBytes);
    expect(next.architecture.nativeArchitecture).toBeUndefined(); // profile never impersonates fresh descriptor3
    const script = `import importlib,json,pathlib,sys,types
root=pathlib.Path(sys.argv[1]); package=types.ModuleType("ultra_node_actual_census_acceptance"); package.__path__=[str(root/"engine"/"omni_core")]; sys.modules[package.__name__]=package
helper=importlib.import_module(package.__name__+".ultra_connected_architecture")
descriptor=helper.validate_connected_native_architecture(json.loads(sys.argv[2])); assert "torch" not in sys.modules; print(descriptor["sha256"])`;
    const python = spawnSync(process.env.OMNI_TEST_PYTHON || (process.platform === "win32" ? "python" : "python3"),
      ["-B", "-c", script, fileURLToPath(new URL("..", import.meta.url)), JSON.stringify(descriptor)], { encoding: "utf8", timeout: 10000, maxBuffer: MIB });
    expect(python.status, python.stderr || String(python.error ?? "")).toBe(0); expect(python.stdout.trim()).toBe(descriptor.sha256);
    await expect(host.planUltraConnected({ hardwareTier: "ultra-workstation", mode: "auto" }, { currentCensus: structuredClone(joined) })).rejects.toThrow("main-issued");
  });

  it("issues measured MPS grants for a connected synthetic manifest without a blanket readiness refusal", async () => {
    const axes = { d_ff: 12, n_heads: 2, idea_dim: 4 };
    const aRoot = await fixture(undefined, 0, { brainId: "mps-parent-a", config: axes });
    const bRoot = await fixture(undefined, 0, { brainId: "mps-parent-b", config: axes });
    const joinedRoot = await connectedFixture([aRoot, bRoot], "mps-connected");
    const census = await readUltraPersistedForestCensus(joinedRoot, "mps-connected");
    const topology: DeviceResourceTopology = {
      format: "omni-device-resource-topology", version: 1, measuredAt: "2026-11-07T12:00:00Z", platform: "fixture", architecture: "fixture",
      links: [], measurementRequested: false, neuralModelConstructed: false, warnings: [], devices: [
        { id: "ram:system", label: "RAM", kind: "ram", backend: "cpu", executionDevice: "cpu", memoryGroupId: "ram:system",
          totalBytes: 32 * GIB, availableBytes: 24 * GIB, allocatedBytes: 0, reservedBytes: 0, unifiedMemory: true, nativeComputeSupported: true },
        { id: "mps:0", label: "MPS", kind: "gpu", backend: "mps", executionDevice: "mps", memoryGroupId: "ram:system",
          totalBytes: 32 * GIB, availableBytes: 24 * GIB, allocatedBytes: 0, reservedBytes: 0, unifiedMemory: true, nativeComputeSupported: true }
      ]
    };
    const host = new ResourcePlanner("/inert-connected-mps-grant", {
      readResources: async () => ({ totalMemoryBytes: 32 * GIB, availableMemoryBytes: 24 * GIB,
        diskTotalBytes: 500 * GIB, diskFreeBytes: 200 * GIB }),
      benchmark: async () => ({ measuredAt: topology.measuredAt, sampleBytes: 4096,
        memoryBytesPerSecond: 20 * GIB, storageBytesPerSecond: GIB, cacheHit: true }),
      deviceTopology: async () => topology
    });
    const plan = await host.planUltraConnected({ hardwareTier: "ultra-workstation", mode: "manual", requestedItems: "32",
      requestedContextTokens: "256", deviceResources: { version: 1, allocations: [
        { deviceId: "ram:system", enabled: true, mode: "manual", percent: 47, autoIncrease: false },
        { deviceId: "mps:0", enabled: true, mode: "manual", percent: 40, autoIncrease: false }
      ], allowStorageSpill: true, autoIncreaseStorage: false, storageDirectories: [] } },
    { currentCensus: census, admissionScope: "existing-runtime", enforceContextFloor: false });
    expect(plan.allowed, plan.blockers.join("\n")).toBe(true);
    expect(plan.runtimeQualificationIncomplete).toBe(false);
    expect(plan.deviceResources!.physicalMemoryCapacityBytes).toBe(32 * GIB);
    const selected = plan.deviceResources!.budgets.find(budget => budget.deviceId === "mps:0")!;
    const grants = host.runtimeDeviceDeclarations(plan);
    expect(grants).toEqual([{ deviceId: "mps:0", executionDevice: "mps", memoryGroupId: "ram:system",
      ceilingBytes: Math.min(32 * GIB, selected.ceilingBytes), sharedWithRam: true }]);
    grants[0]!.ceilingBytes = 1;
    expect(host.runtimeDeviceDeclarations(plan)[0]!.ceilingBytes).toBe(selected.ceilingBytes);
    expect(() => host.runtimeDeviceDeclarations({ ...plan })).toThrow(/unchanged main-measured/);
    selected.ceilingBytes += 1;
    expect(() => host.runtimeDeviceDeclarations(plan)).toThrow(/unchanged main-measured/);
  });

  it.each(["cuda", "npu"] as const)("keeps the actual missing %s backend blocked for connected manifests", async backend => {
    const root = await fixture(undefined, 0, { brainId: "unsupported-" + backend });
    const census = await readUltraPersistedForestCensus(root, "unsupported-" + backend);
    const deviceId = backend + ":0";
    const topology: DeviceResourceTopology = {
      format: "omni-device-resource-topology", version: 1, measuredAt: "2026-11-07T12:00:00Z", platform: "fixture", architecture: "fixture",
      links: [], measurementRequested: false, neuralModelConstructed: false, warnings: [], devices: [
        { id: "ram:system", label: "RAM", kind: "ram", backend: "cpu", executionDevice: "cpu", memoryGroupId: "ram:system",
          totalBytes: 32 * GIB, availableBytes: 24 * GIB, allocatedBytes: 0, reservedBytes: 0, unifiedMemory: false, nativeComputeSupported: true },
        { id: deviceId, label: backend, kind: backend === "cuda" ? "gpu" : "npu", backend, executionDevice: deviceId,
          memoryGroupId: deviceId, totalBytes: 80 * GIB, availableBytes: 72 * GIB, allocatedBytes: 0, reservedBytes: 0,
          unifiedMemory: false, nativeComputeSupported: true }
      ]
    };
    const host = new ResourcePlanner("/inert-connected-unsupported-grant", {
      readResources: async () => ({ totalMemoryBytes: 32 * GIB, availableMemoryBytes: 24 * GIB,
        diskTotalBytes: 500 * GIB, diskFreeBytes: 200 * GIB }),
      benchmark: async () => ({ measuredAt: topology.measuredAt, sampleBytes: 4096,
        memoryBytesPerSecond: 20 * GIB, storageBytesPerSecond: GIB, cacheHit: true }), deviceTopology: async () => topology
    });
    const plan = await host.planUltraConnected({ hardwareTier: "ultra-workstation", mode: "manual", requestedItems: "32",
      requestedContextTokens: "256", deviceResources: { version: 1, allocations: [
        { deviceId: "ram:system", enabled: true, mode: "manual", percent: 47, autoIncrease: false },
        { deviceId, enabled: true, mode: "manual", percent: 40, autoIncrease: false }
      ], allowStorageSpill: true, autoIncreaseStorage: false, storageDirectories: [] } },
    { currentCensus: census, admissionScope: "existing-runtime", enforceContextFloor: false });
    expect(plan.allowed).toBe(false);
    expect(plan.runtimeQualificationIncomplete).toBe(true);
    expect(plan.blockers.some(value => /no verified connected Ultra operation transport/.test(value))).toBe(true);
    expect(() => host.runtimeDeviceDeclarations(plan)).toThrow(/blocked/);
    if (backend === "cuda") {
      topology.devices[1]!.nativeComputeSupported = false;
      topology.devices[1]!.tensorStorageSupported = true;
      const staged = await host.planUltraConnected({ hardwareTier: "ultra-workstation", mode: "manual", requestedItems: "32",
        requestedContextTokens: "256", deviceResources: { version: 1, allocations: [
          { deviceId: "ram:system", enabled: true, mode: "manual", percent: 47, autoIncrease: false },
          { deviceId, enabled: true, mode: "manual", percent: 40, autoIncrease: false }
        ], allowStorageSpill: true, autoIncreaseStorage: false, storageDirectories: [] } },
      { currentCensus: census, admissionScope: "existing-runtime", enforceContextFloor: false });
      expect(staged.allowed, staged.blockers.join("\n")).toBe(true);
      expect(staged.context.evidence.retainedDeviceContextBytes).toBe(0);
      expect(host.runtimeDeviceDeclarations(staged)).toEqual([expect.objectContaining({ deviceId, executionDevice: deviceId,
        memoryGroupId: deviceId, sharedWithRam: false })]);
    }
  });

  it("rechecks actual manifest custody after a planning callback instead of accepting a stale issued snapshot", async () => {
    const root = await fixture(undefined, 0, { brainId: "changed-source" });
    const census = await readUltraPersistedForestCensus(root, "changed-source");
    const metadata = JSON.parse(await readFile(join(root, "brain.json"), "utf8"));
    const path = join(root, "ultra-state", "neural", metadata.mutable_state.pointer.generation, "manifest.json");
    const host = new ResourcePlanner("/inert-main-ultra-source-reentry", {
      readResources: async () => {
        await writeFile(path, (await readFile(path, "utf8")) + " ");
        return { totalMemoryBytes: 32 * GIB, availableMemoryBytes: 24 * GIB, diskTotalBytes: 500 * GIB, diskFreeBytes: 200 * GIB };
      },
      benchmark: async () => ({ measuredAt: "2026-10-28T12:00:00Z", sampleBytes: 4096, memoryBytesPerSecond: 20 * GIB, storageBytesPerSecond: GIB, cacheHit: true })
    });
    await expect(host.planUltraConnected({ hardwareTier: "ultra-workstation", mode: "manual", requestedItems: "32", requestedContextTokens: "256" },
      { currentCensus: census, enforceContextFloor: false })).rejects.toThrow("source changed after its current-forest census");
  });

  it("prepares the actual main merge config from isolated source censuses, and preserves descriptor4 on resume", async () => {
    const a = await fixture(undefined, 0, { brainId: "a" }), b = await fixture(undefined, 0, { brainId: "b" });
    const target = await mkdtemp(join(tmpdir(), "omni-ultra-selected-merge-")); roots.push(target);
    for (const [id, source] of [["a", a], ["b", b]]) {
      const destination = join(target, "merge", "parents", id!, "engine"); await mkdir(join(destination, ".."), { recursive: true }); await cp(source!, destination, { recursive: true });
    }
    const input: FullMergeAssemblyInput = { targetBrainId: "joined", targetDirectory: target,
      request: { operationId: "selected-merge", name: "Joined", parentIds: ["a", "b"], hardwareTier: "ultra-workstation",
        config: { ...DEFAULT_CONFIG, name: "Joined", idleCognition: false, workingMemorySlots: 32, contextWindowTokens: 256 },
        accessPolicy: { credentials: "none", mcp: "disabled", toolPermissions: [] } },
      parents: ["a", "b"].map(brainId => ({ brainId, name: brainId, generationSha256: SHA(brainId), ancestry: [] })),
      materializeParent: async id => join(target, "merge", "parents", id), files: function* () {}, blobPath: () => { throw new Error("No blob read expected"); },
      checkpoint: async () => {}, reserve: async () => {} };
    const planner = (ram = 32 * GIB) => new ResourcePlanner("/inert-selected-merge", { readResources: async () => ({ totalMemoryBytes: ram,
      availableMemoryBytes: ram - 4 * GIB, diskTotalBytes: 500 * GIB, diskFreeBytes: 200 * GIB }),
      benchmark: async () => ({ measuredAt: "2026-10-28T12:00:00Z", sampleBytes: 4096, memoryBytesPerSecond: 20 * GIB, storageBytesPerSecond: GIB, cacheHit: true }) });
    const selected = await prepareUltraFullMerge(input, planner());
    expect(input.request.config.nativeArchitecture).toBeUndefined(); // reviewed request unchanged
    expect(selected.config.nativeArchitecture!.formatVersion).toBe(4);
    expect(selected.plan.context.evidence.modelLayers).toBe(6);
    expect(selected.parents.map(parent => parent.enginePath)).toEqual(["merge/parents/a/engine", "merge/parents/b/engine"]);
    await requirePreparedUltraFullMerge(input, selected);
    await expect(requirePreparedUltraFullMerge(input, structuredClone(selected))).rejects.toThrow("main-issued");
    const repository = Object.create(BrainRepository.prototype) as BrainRepository;
    expect(repository.prepareConfig(selected.config).nativeArchitecture).toEqual(selected.config.nativeArchitecture);
    const invalid = structuredClone(selected.config); invalid.nativeArchitecture!.sha256 = "0".repeat(64);
    expect(() => repository.prepareConfig(invalid)).toThrow("hash mismatch");
    const descriptor = validateUltraConnectedNativeArchitectureDescriptor(selected.config.nativeArchitecture);
    const saved = await connectedFixture([a, b], "joined", { regionIds: descriptor.connected.parents.map(parent => parent.regionId), descriptor });
    await cp(saved, join(target, "engine"), { recursive: true });
    const resumed = await prepareUltraFullMerge(input, planner(48 * GIB));
    expect(resumed.resumedNativeBoundary).toBe(true);
    expect(resumed.config.nativeArchitecture).toEqual(descriptor); // no reseal on a different physical RAM snapshot
    expect(resumed.plan.resources.systemRamBudgetBytes).toBeGreaterThan(selected.plan.resources.systemRamBudgetBytes);
    expect(input.request.config.nativeArchitecture).toBeUndefined();
  });

  it("authenticates the actual native26 immutable merged birth without reading old16 files or weights", async () => {
    const a = await fixture(undefined, 0, { brainId: "a" }), b = await fixture(undefined, 0, { brainId: "b" });
    const source = await connectedFixture([a, b], "joined");
    const storage = await mkdtemp(join(tmpdir(), "omni-ultra-birth-")); roots.push(storage);
    await cp(source, join(storage, "engine"), { recursive: true });
    await mkdir(join(storage, "ultra-origin")); await cp(source, join(storage, "ultra-origin", "engine"), { recursive: true });
    const metadata = JSON.parse(await readFile(join(source, "brain.json"), "utf8"));
    const body = { format: "omni-ultra-connected-origin", formatVersion: 1, brainId: "joined", descriptorSha256: metadata.connected_regions.sha256,
      parameterChecksum: "a".repeat(64), enginePath: "ultra-origin/engine", sourceMetadataSha256: SHA(await readFile(join(source, "brain.json"))),
      completeParent: metadata.ultra_state, initialCurriculumRerun: false, nativeFormat: "ultra26" };
    const marker = { ...body, sha256: SHA(canonical(body)) };
    await writeFile(join(storage, "engine", "ultra-connected-origin.json"), canonical(marker));
    expect(await verifyUltraConnectedOrigin(join(storage, "engine"), "joined")).toEqual(marker);
    const wrong = { ...marker, initialCurriculumRerun: true }; await writeFile(join(storage, "engine", "ultra-connected-origin.json"), canonical(wrong));
    await expect(verifyUltraConnectedOrigin(join(storage, "engine"), "joined")).rejects.toThrow("birth schema");
    await writeFile(join(storage, "engine", "ultra-connected-origin.json"), canonical(marker));
    await writeFile(join(storage, "ultra-origin", "engine", "brain.json"), (await readFile(join(source, "brain.json"), "utf8")) + " ");
    await expect(verifyUltraConnectedOrigin(join(storage, "engine"), "joined")).rejects.toThrow();
  });
});
