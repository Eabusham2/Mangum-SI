/** Host-boundary fixtures only: no worker, brain, model, Load or training. */
import { describe, expect, it } from "vitest";
import { checkedWholeBrainInspectionPage, checkedWholeBrainInspectionQuery } from "../src/main/wholeBrainInspectionProtocol";
import type { WholeBrainInspectionPage } from "../src/shared/wholeBrainInspection";
import { projectWholeBrainInspection } from "../src/shared/wholeBrainProjection";
import { sameWholeBrainSnapshot } from "../src/shared/wholeBrainViewport";

const brainId = "whole-host-owner", parentId = "actual-parent-owner", hash = "a".repeat(64);
const base = (): WholeBrainInspectionPage => ({
  format: "omni-whole-brain-inspection", version: 1, brainId, entity: "catalog",
  snapshot: { brainId, metadataSha256: hash, coreGeneration: hash, substrateGeneration: hash,
    attentionOverlaySha256: hash, connectedDescriptorSha256: null, connectedGraphStatesSha256: null, catalogSha256: hash },
  scope: { id: "root", sourceBrainId: brainId, nativeRegionPath: [] },
  catalog: { available: true, reason: "actual registered owner catalog", records: 1, shards: 1 },
  records: [], anchors: [], hasMore: false, nextCursor: null, cortex: null, substrate: null,
  evidence: { topology: "registered-ownership-and-explicit-regional-bridges", semanticAxisMapping: false,
    tokenNeuronEquivalence: false, liveActivityJoined: false, snapshotConsistent: true, unavailable: [] }
});
const connectedRegion = { kind: "region" as const, id: "connected-region", parentRegionId: "root-region",
  label: "Connected parent", regionKind: "connected-parent" as const,
  lineage: { regionId: "native-r0", parentId, generationSha256: hash }, nativeRegionPath: ["native-r0"],
  evidence: "actual-NativeRegion-identity" as const };

function basicCatalogPage(): WholeBrainInspectionPage {
  // Wire-message DATA only: no Root, model, tensor payload, Source or worker.
  const page = base(), source = { sourceKind: "basic-unified-mss" as const, sourceGeneration: hash };
  page.snapshot.basicSource = { format: "omni-basic-native-mss-catalog-binding", version: 1,
    sourceId: brainId, stateGeneration: hash, domainSha256: hash };
  page.snapshot.connectedDescriptorSha256 = hash;
  const storage = (id: string) => ({ kind: "owner" as const, id, canonicalAlias: id, className: "Module",
    packedFields: [], evidence: "actual-registered-object" as const, ...source });
  page.records = [
    { kind: "region", id: "root-region", parentRegionId: null, label: "Brain", regionKind: "whole-brain",
      lineage: { brainId }, evidence: "actual-brain-owner" },
    { kind: "region", id: "memory-region", parentRegionId: "root-region", label: "memory", regionKind: "basic-memory",
      lineage: { brainId }, nativeRegionPath: [], modulePath: "memory", evidence: "actual-basic-memory-structure", ...source },
    { kind: "region", id: "router-region", parentRegionId: "root-region", label: "router", regionKind: "basic-router",
      lineage: { brainId }, nativeRegionPath: [], modulePath: "router", evidence: "actual-basic-router-population", ...source },
    storage("memory-storage"), storage("input-storage"), storage("output-storage"),
    ...["a", "b"].map((originalId, index) => ({ kind: "owner" as const, id: "neuron-" + originalId,
      canonicalAlias: "memory/neurons/" + originalId, className: "BasicMemoryNeuron", packedFields: [],
      canonicalAllocation: false as const, evidence: "actual-registered-object" as const, ...source,
      originalId, memoryModulePath: "memory", storageOwnerId: "memory-storage", logicalStart: index * 16,
      logicalCount: 16, structureKey: "basic.memory.structure" })),
    ...[0, 1].map(neuronIndex => ({ kind: "owner" as const, id: "router-" + neuronIndex,
      canonicalAlias: "router/neurons/" + neuronIndex, className: "BasicSpikingNeuron", packedFields: [],
      canonicalAllocation: false as const, evidence: "actual-registered-object" as const, ...source,
      neuronIndex, routerModulePath: "router", storageOwnerId: "input-storage", storageOwnerIds: ["input-storage", "output-storage"] })),
    { kind: "bridge", id: "memory-contact", sourceRegionId: "neuron-a", targetRegionId: "neuron-b", ownerId: "memory-storage",
      endpointKind: "owner", exchange: "basic-memory-contact", evidence: "actual-basic-plain-contact", plainTrit: 0,
      learnedNonzeroObserved: false, firingObserved: false, ...source, logicalStart: 0, logicalCount: 1,
      originalId: "contact", memoryModulePath: "memory", structureKey: "basic.memory.structure" },
    { kind: "bridge", id: "router-contact", sourceRegionId: "router-0", targetRegionId: "router-1", ownerId: "input-storage",
      endpointKind: "owner", exchange: "basic-router-contact", evidence: "actual-basic-plain-contact", plainTrit: -1,
      learnedNonzeroObserved: false, firingObserved: false, ...source, logicalStart: 1, logicalCount: 1,
      routerModulePath: "router", sourceNeuron: 0, targetNeuron: 1 },
    { kind: "inspection", id: "structure", ownerId: "memory-storage", role: "plasticity", moduleId: "basic.memory.structure",
      tensorKey: "basic.memory.structure", field: "basic-memory-structure", memoryModulePath: "memory",
      evidence: "actual-save-role-and-registered-buffer-key", ...source },
    { kind: "bridge", id: "argument-exchange", sourceRegionId: "memory-region", targetRegionId: "router-region", ownerId: "input-storage",
      exchange: "argument_transition_exchange", evidence: "actual-RegionExchange-registration", learnedNonzeroObserved: false, firingObserved: false }
  ];
  page.catalog.records = page.records.length;
  return page;
}

describe("whole-brain main-process source binding", () => {
  it("compares NEW cloned nested snapshot bindings by exact value in both directions", () => {
    const page = basicCatalogPage(), copy = structuredClone(page);
    expect(page.snapshot.basicSource).not.toBe(copy.snapshot.basicSource);
    expect(sameWholeBrainSnapshot(page, copy)).toBe(true);
    expect(sameWholeBrainSnapshot(copy, page)).toBe(true);
    copy.snapshot.basicSource!.domainSha256 = "b".repeat(64);
    expect(sameWholeBrainSnapshot(page, copy)).toBe(false);
    expect(sameWholeBrainSnapshot(copy, page)).toBe(false);
    const absent = base();
    expect(sameWholeBrainSnapshot(absent, page)).toBe(false);
    expect(sameWholeBrainSnapshot(page, absent)).toBe(false);
    const ultra = base();
    ultra.snapshot.nativeSource = { format: "omni-ultra-store2-catalog-binding", version: 1,
      neural: { format: "omni-ultra-state-pointer", version: 1, owner: brainId, generation: "gen-" + "a".repeat(32), revision: 1, manifestSha256: hash },
      memory: { format: "omni-ultra-state-pointer", version: 1, owner: brainId, generation: "gen-" + "b".repeat(32), revision: 1, manifestSha256: hash } };
    const ultraCopy = structuredClone(ultra);
    expect(sameWholeBrainSnapshot(ultra, ultraCopy)).toBe(true);
    ultraCopy.snapshot.nativeSource!.memory.revision += 1;
    expect(sameWholeBrainSnapshot(ultra, ultraCopy)).toBe(false);
  });
  it("accepts NEW Basic7 catalog contacts as one graph without a second allocation or fabricated firing", () => {
    const checked = checkedWholeBrainInspectionPage(basicCatalogPage(), brainId, { entity: "catalog" });
    const graph = projectWholeBrainInspection({ pages: [checked] });
    expect(graph.inspectionBindings.find(value => value.id === "structure")?.field).toBe("basic-memory-structure");
    expect(graph.edges.find(value => value.id === "memory-contact")).toMatchObject({ kind: "substrate-synapse",
      sourceId: "neuron-a", targetId: "neuron-b", learnedConnection: true, effectiveWeight: 0, firingObserved: false });
    expect(graph.edges.find(value => value.id === "router-contact")).toMatchObject({ kind: "router-contact", effectiveWeight: -1 });
    expect(graph.edges.find(value => value.id === "argument-exchange")?.kind).toBe("regional-trainable-bridge");
    expect(graph.edges.some(value => value.sourceId === "memory-storage" && value.targetId === "neuron-a"
      && value.kind === "packed-storage-ownership" && !value.learnedConnection)).toBe(true);
    expect(graph.nodes.every(value => !value.firingObserved)).toBe(true);
    expect(graph.edges.every(value => !value.firingObserved)).toBe(true);
  });
  it("rejects NEW Basic7 catalog claims with another generation or unqualified contact/allocation evidence", () => {
    for (const [id, patch] of [
      ["memory-region", { sourceGeneration: "b".repeat(64) }], ["neuron-a", { sourceGeneration: "b".repeat(64) }],
      ["memory-contact", { plainTrit: 2 }], ["memory-contact", { sourceGeneration: "b".repeat(64) }],
      ["memory-contact", { firingObserved: true }], ["router-contact", { plainTrit: 0 }],
      ["neuron-a", { canonicalAllocation: true }], ["router-0", { storageOwnerIds: ["input-storage", "input-storage"] }],
      ["structure", { role: "core" }], ["structure", { tensorKey: "foreign.struct" }],
      ["argument-exchange", { endpointKind: "owner", plainTrit: 1 }]
    ] as const) {
      const page = basicCatalogPage();
      page.records = page.records.map(value => value.id === id ? { ...value, ...patch } as typeof value : value);
      expect(() => checkedWholeBrainInspectionPage(page, brainId, { entity: "catalog" })).toThrow();
    }
    const noMss = basicCatalogPage(); delete noMss.snapshot.basicSource;
    expect(() => checkedWholeBrainInspectionPage(noMss, brainId, { entity: "catalog" })).toThrow();
  });
  it("requires the exact requested facet and one matching delegated payload", () => {
    const mixed = { ...base(), cortex: {} };
    expect(() => checkedWholeBrainInspectionPage(mixed, brainId, { entity: "catalog" }))
      .toThrow(/payload does not match/);
    expect(() => checkedWholeBrainInspectionPage(base(), brainId, { entity: "cortex" }))
      .toThrow(/page identity/);
    expect(() => checkedWholeBrainInspectionQuery({ entity: "substrate", cortex: { entity: "modules" } }))
      .toThrow(/must match/);
  });

  it("rejects an unscoped page that substitutes another owner or region", () => {
    const foreign = base(); foreign.scope = { id: "root", sourceBrainId: "foreign-owner", nativeRegionPath: [] };
    expect(() => checkedWholeBrainInspectionPage(foreign, brainId, { entity: "catalog" }))
      .toThrow(/root scope/);
    const claimed = base(); claimed.scope.nativeRegionPath = ["unrequested-region"];
    expect(() => checkedWholeBrainInspectionPage(claimed, brainId, { entity: "catalog" }))
      .toThrow(/root scope|foreign region/);
  });

  it("binds a connected substrate page to its exact selected catalog anchor and parent owner", () => {
    const response = base();
    response.entity = "substrate";
    response.scope = { id: connectedRegion.id, sourceBrainId: parentId, nativeRegionPath: [...connectedRegion.nativeRegionPath] };
    response.anchors = [connectedRegion];
    response.substrate = { brainId: parentId, queriedAt: "2026-10-15T00:00:00Z", revision: hash, entity: "neurons", zoom: 1,
      totals: { neurons: 0, assemblies: 0, synapses: 0 }, matched: 0, hasMore: false,
      clusters: [], neurons: [], assemblies: [], synapses: [] };
    expect(checkedWholeBrainInspectionPage(response, brainId, { entity: "substrate", regionId: connectedRegion.id }))
      .toMatchObject({ scope: { id: connectedRegion.id, sourceBrainId: parentId } });
    const noAnchor = { ...response, anchors: [] };
    expect(() => checkedWholeBrainInspectionPage(noAnchor, brainId, { entity: "substrate", regionId: connectedRegion.id }))
      .toThrow(/selected region anchor/);
    const foreignPayload = { ...response, substrate: { ...response.substrate!, brainId: "foreign-parent" } };
    expect(() => checkedWholeBrainInspectionPage(foreignPayload, brainId, { entity: "substrate", regionId: connectedRegion.id }))
      .toThrow(/source owner differs/);
  });
});
