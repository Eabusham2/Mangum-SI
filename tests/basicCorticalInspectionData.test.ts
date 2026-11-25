/** ONE NEW strict Main protocol/graph DATA check, not a saved Brain or Source. */
import { expect, it } from "vitest";
import { checkedWholeBrainInspectionPage } from "../src/main/wholeBrainInspectionProtocol";
import { projectWholeBrainInspection } from "../src/shared/wholeBrainProjection";
import type { CortexModule } from "../src/shared/cortexInspection";
import type { WholeBrainInspectionPage } from "../src/shared/wholeBrainInspection";

it("keeps Basic plain scales and same-snapshot sparse endpoints without accepting weighted-state or foreign-source DATA", () => {
  const sha = "a".repeat(64), brainId = "basic-map-protocol-data";
  const module: CortexModule = { id: "memory.edges.blocks.0._basic_codes", module: "memory.edges.blocks.0", field: "weight", role: "core", group: "memory",
    rows: 1, columns: 1, packedColumns: 0, packedBytes: 28, codeBytes: 26, scaleBytes: 2,
    allocatedRows: 1, allocatedColumns: 128, allocatedLogicalParameters: 128, logicalShape: [1, 1], logicalParameters: 1,
    layout: "flat-c-order-radix3-g128-f16le", shapeEvidence: "synthetic dormant protocol DATA only", encoding: "omni-basic-radix3-g128-f16",
    storageKind: "basic-projection", sourceKind: "memory-contact", activationObserved: false, activation: null };
  const source: WholeBrainInspectionPage = { format: "omni-whole-brain-inspection", version: 1, brainId, entity: "cortex",
    snapshot: { brainId, metadataSha256: sha, coreGeneration: sha, substrateGeneration: sha, attentionOverlaySha256: sha,
      connectedDescriptorSha256: null, connectedGraphStatesSha256: null, catalogSha256: sha,
      basicSource: { format: "omni-basic-native-mss-catalog-binding", version: 1, sourceId: "component-data-not-live-authority", stateGeneration: sha, domainSha256: sha } },
    scope: { id: "root", sourceBrainId: brainId, nativeRegionPath: [] },
    catalog: { available: true, reason: "synthetic DATA, not an issued saved catalog", records: 0, shards: 0 },
    records: [], anchors: [], sparseAliases: [], hasMore: false, nextCursor: null, substrate: null,
    evidence: { topology: "registered-ownership-and-explicit-regional-bridges", semanticAxisMapping: false,
      tokenNeuronEquivalence: false, liveActivityJoined: false, snapshotConsistent: true, unavailable: [] },
    cortex: { brainId, revision: sha, source: "committed-basic-native-cortex", entity: "links", total: 1, offset: 0, returned: 1, hasMore: false,
      nextCursor: null, records: [{ moduleId: module.id, sourceAxis: "tensor-column", sourceIndex: 0, targetAxis: "tensor-row", targetIndex: 0,
        relationship: "basic-radix3-weight-coordinate", semanticExplanationVerified: false, value: -1, sharedScale: .25, effectiveContribution: -.25,
        isRepeatedContact: false, sourceNeuronId: "left", targetNeuronId: "right", nativeContactId: "edge-original", ordinal: 0 }],
      selectedModule: module, groups: ["memory"], moduleCount: 1, packedBytes: 28, logicalParameters: 1, logicalInventoryComplete: true,
      activity: { observed: false, reason: "stored bytes do not imply firing" },
      integrity: { generationManifestVerified: true, selectedTernaryCodesValidated: true, wholeRolePayloadScanned: false },
      relationships: { kind: "computational-dependencies-not-semantic-explanation", ideaInputs: [], tokenInputs: [] },
      memoryEndpoints: { brainId, revision: sha, entity: "neurons", queriedAt: "2026-11-01T00:00:00Z", zoom: 1,
        totals: { neurons: 2, assemblies: 0, synapses: 1 }, matched: 0, hasMore: false, clusters: [], assemblies: [], synapses: [], sparseAliases: [],
        neurons: ["left", "right"].map(id => ({ id, label: id, region: "semantic", activation: 0, importance: 0, uncertainty: .5, exposures: 0, aliases: [] })),
        source: "committed-basic-native-substrate" } } };
  const query = { entity: "cortex" as const, cortex: { entity: "links" as const, moduleId: module.id } };
  const checked = checkedWholeBrainInspectionPage(source, brainId, query);
  const graph = projectWholeBrainInspection({ pages: [checked] });
  const contact = graph.edges.find(edge => edge.kind === "tensor-contact")!;
  expect(contact).toMatchObject({ effectiveWeight: -1, sharedScale: .25, effectiveContribution: -.25, firingObserved: false });
  expect(graph.nodes.filter(node => node.kind === "substrate-neuron").map(node => node.recordId).sort()).toEqual(["left", "right"]);
  expect(contact.sourceId).toBe(graph.nodes.find(node => node.recordId === "left")!.id);
  expect(contact.targetId).toBe(graph.nodes.find(node => node.recordId === "right")!.id);
  for (const mutate of [
    (page: WholeBrainInspectionPage) => Object.assign(page.cortex!.records[0]!, { strength: 1 }),
    (page: WholeBrainInspectionPage) => Object.assign(page.cortex!.records[0]!, { sharedScale: 0 }),
    (page: WholeBrainInspectionPage) => Object.assign(page.cortex!.records[0]!, { effectiveContribution: -1 }),
    (page: WholeBrainInspectionPage) => { page.cortex!.memoryEndpoints!.revision = "b".repeat(64); },
    (page: WholeBrainInspectionPage) => { page.cortex!.memoryEndpoints!.neurons.pop(); },
    (page: WholeBrainInspectionPage) => { page.snapshot.basicSource!.stateGeneration = "b".repeat(64); }
  ]) { const wrong = structuredClone(source); mutate(wrong); expect(() => checkedWholeBrainInspectionPage(wrong, brainId, query)).toThrow(); }
});
