/** Wire/physical-address DATA only; no neural Root, MSS or Source fixture. */
import { createHash } from "node:crypto";
import { expect, it } from "vitest";
import { checkedWholeBrainInspectionPage } from "../src/main/wholeBrainInspectionProtocol";
import { projectWholeBrainInspection } from "../src/shared/wholeBrainProjection";
import { basicPackedOwnerPayload } from "../src/main/basicNativeArchitecture";
import type { WholeBrainInspectionPage } from "../src/shared/wholeBrainInspection";
import type { CortexModule } from "../src/shared/cortexInspection";

const brainId = "memory-wire", hash = "a".repeat(64), path = "decoder.regions.0.memory";
const context = { memoryModulePath: path, structureKey: "basic.connected_memory.rA.structure", sourceGeneration: hash };
const address = (kind: string, value: unknown) => kind + "-" + createHash("sha256").update(JSON.stringify([kind, brainId, value])).digest("hex");
const neuronId = (id: string) => address("owner", path + "/neurons/" + id);
const contactId = address("bridge", ["basic-memory-contact", path, "edge"]);
function base(): WholeBrainInspectionPage {
  return { format: "omni-whole-brain-inspection", version: 1, brainId, entity: "catalog",
    snapshot: { brainId, metadataSha256: hash, coreGeneration: hash, substrateGeneration: hash,
      attentionOverlaySha256: hash, connectedDescriptorSha256: hash, connectedGraphStatesSha256: null, catalogSha256: hash,
      basicSource: { format: "omni-basic-native-mss-catalog-binding", version: 1, sourceId: brainId, stateGeneration: hash, domainSha256: hash } },
    scope: { id: "root", sourceBrainId: brainId, nativeRegionPath: [] }, catalog: { available: true, reason: "DATA", records: 3, shards: 1 },
    records: [], anchors: [], hasMore: false, nextCursor: null, cortex: null, substrate: null,
    evidence: { topology: "registered-ownership-and-explicit-regional-bridges", semanticAxisMapping: false, tokenNeuronEquivalence: false,
      liveActivityJoined: false, snapshotConsistent: true, unavailable: [] } };
}
function sparse(): WholeBrainInspectionPage {
  const result = base(); result.entity = "substrate";
  result.substrate = { brainId, revision: hash, queriedAt: "2026-11-02T00:00:00Z", entity: "neurons", zoom: 1,
    source: "committed-basic-native-substrate", integrity: { generationManifestVerified: true, selectedRangesVerified: true, wholeRolePayloadScanned: false },
    totals: { neurons: 2, assemblies: 1, synapses: 1 }, matched: 2, offset: 0, returned: 2, hasMore: false,
    neurons: ["a", "b"].map(originalId => ({ id: neuronId(originalId), catalogOwnerId: neuronId(originalId), originalId,
      ...context, label: originalId, region: "memory", activation: 0, importance: 1, uncertainty: .5, exposures: 1, aliases: [] })),
    assemblies: [{ id: neuronId("a"), catalogOwnerId: neuronId("a"), originalId: "a", ...context,
      label: "a", region: "assembly", neuronIds: [neuronId("b")], childAssemblyIds: [], kind: "knowledge", source: "DATA",
      confidence: .5, importance: 1, rehearsals: 0, retainsSourceText: true }],
    synapses: [{ id: contactId, catalogBridgeId: contactId, originalId: "edge", ...context,
      sourceId: neuronId("a"), targetId: neuronId("b"), originalSourceId: "a", originalTargetId: "b", kind: "association",
      effectiveWeight: 1, sharedScale: 1, effectiveContribution: 1, encoding: "omni-basic-radix3-g128-f16", uses: 1 }], clusters: [], clusterAnchors: [] };
  result.sparseAliases = [{ assemblyId: neuronId("a"), neuronId: neuronId("a"), evidence: "actual-shared-Basic-vector-row" }];
  return result;
}
function cortex(): WholeBrainInspectionPage {
  const result = base(); result.entity = "cortex";
  const layout = basicPackedOwnerPayload(64, 16).weights;
  const module: CortexModule = { id: path + ".vectors.blocks.0._basic_codes", module: path + ".vectors.blocks.0", role: "core", field: "weight",
    group: "memory", rows: 2, columns: 16, packedColumns: 0, packedBytes: layout.codeBytes + layout.scaleBytes,
    codeBytes: layout.codeBytes, scaleBytes: layout.scaleBytes, allocatedRows: 64, allocatedColumns: 16, allocatedLogicalParameters: 1024,
    logicalShape: [2, 16], logicalParameters: 32, encoding: "omni-basic-radix3-g128-f16", layout: "flat-c-order-radix3-g128-f16le",
    storageKind: "basic-projection", shapeEvidence: "actual-registered-owner-and-same-MSS-code-scale-layout", activationObserved: false, activation: null,
    sourceKind: "memory-vector", ...context, rowAddressing: "stored-used-address-order", usedRowOffsets: [3, 17], logicalRowOrdinals: [1, 0],
    logicalRow: 0, physicalRow: 17, originalNativeVectorId: "a", nativeVectorId: neuronId("a") };
  result.cortex = { brainId, revision: hash, source: "committed-basic-native-cortex", entity: "elements", total: 16, offset: 0, returned: 1,
    hasMore: false, selectedModule: module, groups: ["memory"], moduleCount: 1, packedBytes: module.packedBytes, logicalParameters: 32,
    logicalInventoryComplete: true, records: [{ row: 1, column: 2, value: -1, sharedScale: 1, effectiveContribution: -1, isRepeatedContact: false,
      physicalRow: 17, physicalColumn: 2, sourceOffset: 274, activationObserved: false, activation: null }],
    activity: { observed: false, reason: "DATA" }, integrity: { generationManifestVerified: true, selectedTernaryCodesValidated: true, wholeRolePayloadScanned: false },
    relationships: { kind: "computational-dependencies-not-semantic-explanation", ideaInputs: [], tokenInputs: [] } };
  const endpoints = sparse();
  result.cortex.memoryEndpoints = { ...endpoints.substrate!, source: "committed-basic-native-substrate",
    sparseAliases: [{ assemblyId: neuronId("a"), neuronId: neuronId("a"), evidence: "actual-shared-Basic-vector-row" }] };
  return result;
}

it("NEW memory wire maps logical used rows to physical holes and rejects fabricated offsets", () => {
  expect(checkedWholeBrainInspectionPage(cortex(), brainId, { entity: "cortex" }).cortex!.records[0]).toMatchObject({ physicalRow: 17, sourceOffset: 274 });
  for (const patch of [{ physicalRow: 1 }, { sourceOffset: 18 }, { physicalColumn: 16 }]) {
    const page = cortex(); Object.assign(page.cortex!.records[0]!, patch);
    expect(() => checkedWholeBrainInspectionPage(page, brainId, { entity: "cortex" })).toThrow();
  }
  const padding = cortex(); padding.cortex!.selectedModule!.usedRowOffsets = [3, 64];
  expect(() => checkedWholeBrainInspectionPage(padding, brainId, { entity: "cortex" })).toThrow();
});

it("NEW memory wire unifies catalog/neuron/assembly/contact identities without duplicate learned elements", () => {
  const catalog = base(); catalog.records = ["a", "b"].map(originalId => ({ kind: "owner", id: neuronId(originalId), canonicalAlias: path + "/neurons/" + originalId,
    className: "BasicMemoryNeuron", packedFields: [], evidence: "actual-registered-object", sourceKind: "basic-unified-mss", originalId, ...context }));
  catalog.records.push({ kind: "bridge", id: contactId, sourceRegionId: neuronId("a"), targetRegionId: neuronId("b"), ownerId: "storage",
    endpointKind: "owner", exchange: "basic-memory-contact", evidence: "actual-basic-plain-contact", plainTrit: 1,
    learnedNonzeroObserved: false, firingObserved: false, sourceKind: "basic-unified-mss", ...context, originalId: "edge", logicalStart: 7, logicalCount: 1 });
  const checked = checkedWholeBrainInspectionPage(sparse(), brainId, { entity: "substrate" });
  const graph = projectWholeBrainInspection({ pages: [catalog, checked] });
  expect(graph.nodes.filter(node => node.id === neuronId("a"))).toHaveLength(1);
  expect(graph.nodes).toHaveLength(2);
  expect(graph.edges.filter(edge => edge.learnedConnection)).toHaveLength(1);
  expect(graph.edges.some(edge => edge.sourceId === edge.targetId)).toBe(false);
});

it("NEW memory wire refuses cross-region catalog identity and cross-MSS claims", () => {
  for (const patch of [{ catalogOwnerId: "owner-fabricated" }, { memoryModulePath: "decoder.regions.1.memory" }, { sourceGeneration: "b".repeat(64) }]) {
    const page = sparse(); Object.assign(page.substrate!.neurons[0]!, patch);
    expect(() => checkedWholeBrainInspectionPage(page, brainId, { entity: "substrate" })).toThrow();
  }
});

it("NEW memory contact uses physical tile lanes rather than the first logical ordinal", () => {
  const page = cortex(), module = page.cortex!.selectedModule!, layout = basicPackedOwnerPayload(1, 128).weights;
  delete module.usedRowOffsets; delete module.logicalRowOrdinals;
  delete module.nativeVectorId; delete module.originalNativeVectorId; delete module.logicalRow; delete module.physicalRow;
  Object.assign(module, { id: path + ".edges.blocks.2._basic_codes", module: path + ".edges.blocks.2", sourceKind: "memory-contact",
    rows: 1, columns: 2, logicalShape: [1, 2], logicalParameters: 2, allocatedRows: 1, allocatedColumns: 128,
    allocatedLogicalParameters: 128, packedBytes: layout.codeBytes + layout.scaleBytes, codeBytes: layout.codeBytes, scaleBytes: layout.scaleBytes,
    usedColumnOffsets: [7, 63], logicalContactOrdinals: [0, 1], logicalContactStart: 0, memoryTile: 2 });
  page.cortex!.records = [{ row: 0, column: 0, value: 1, sharedScale: 1, effectiveContribution: 1, isRepeatedContact: false,
    physicalRow: 0, physicalColumn: 7, physicalLane: 263, sourceOffset: 7, ordinal: 0, activationObserved: false, activation: null,
    nativeContactId: contactId, originalNativeContactId: "edge", sourceNeuronId: neuronId("a"), targetNeuronId: neuronId("b"),
    originalSourceNeuronId: "a", originalTargetNeuronId: "b" }];
  Object.assign(page.cortex!.records[0]!, { catalogBridgeId: contactId });
  expect(checkedWholeBrainInspectionPage(page, brainId, { entity: "cortex" }).cortex!.records[0]).toMatchObject({ physicalLane: 263 });
  const wrong = structuredClone(page); Object.assign(wrong.cortex!.records[0]!, { physicalLane: 7 });
  expect(() => checkedWholeBrainInspectionPage(wrong, brainId, { entity: "cortex" })).toThrow(/lane/);
  Object.assign(page.cortex!.records[0]!, { catalogBridgeId: "bridge-forged" });
  expect(() => checkedWholeBrainInspectionPage(page, brainId, { entity: "cortex" })).toThrow(/catalog identity/);
});

it("NEW original vector mapping rejects contradictory ordinals, aliases and row offsets", () => {
  for (const patch of [{ logicalRow: 1 }, { originalNativeVectorId: "b" }]) {
    const page = cortex(); Object.assign(page.cortex!.selectedModule!, patch);
    expect(() => checkedWholeBrainInspectionPage(page, brainId, { entity: "cortex" })).toThrow(/original/);
  }
  const page = cortex(); page.cortex!.entity = "rows";
  page.cortex!.records = [{ row: 1, columns: 16, physicalRow: 17, logicalRow: 0, sourceOffset: 272,
    nativeVectorId: neuronId("a"), originalNativeVectorId: "a", activationObserved: false, activation: null }];
  expect(checkedWholeBrainInspectionPage(page, brainId, { entity: "cortex" }).cortex!.records[0]).toMatchObject({ sourceOffset: 272 });
  Object.assign(page.cortex!.records[0]!, { sourceOffset: 16 });
  expect(() => checkedWholeBrainInspectionPage(page, brainId, { entity: "cortex" })).toThrow(/trit offset/);
});
