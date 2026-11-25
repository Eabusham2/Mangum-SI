/** Synthetic protocol/metadata fixtures, not an engine, brain or package test. */
import { afterEach, describe, expect, it } from "vitest";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { checkedWholeBrainInspectionPage } from "../src/main/wholeBrainInspectionProtocol";
import { wholeBrainCatalogBinding, wholeBrainCatalogCanonical, wholeBrainCatalogDigest } from "../src/main/wholeBrainCatalogPortability";
import { readUltraInspectionSource, readUltraSubstrateOverview, readUltraVoiceParameterEvidence, requireIssuedUltraInspectionSource } from "../src/main/ultraInspectionSource";
import { projectWholeBrainInspection } from "../src/shared/wholeBrainProjection";
import { cortexInventoryLabel, cortexRecordLabel } from "../src/renderer/src/cortexPresentation";
import type { CortexModule, CortexPage } from "../src/shared/cortexInspection";
import type { WholeBrainInspectionPage, UltraCatalogSourceBinding } from "../src/shared/wholeBrainInspection";
import { ultraAsciiJson } from "../src/shared/ultraQualifiedIdentity";

const hash = "a".repeat(64), brainId = "ultra-inspection-fixture";
const pointer = (owner: string, sha = hash) => ({ format: "omni-ultra-state-pointer" as const, version: 1 as const, owner,
  generation: "gen-" + "a".repeat(32), revision: 4, manifestSha256: sha });
const binding: UltraCatalogSourceBinding = { format: "omni-ultra-store2-catalog-binding", version: 1,
  neural: pointer("neural-fixture"), memory: pointer("memory-fixture") };
const module: CortexModule = { id: "native-real-field", module: "decoder.cortex.projections.I_V", role: "ultra-neural", field: "weight",
  group: "decoder", nativeOwnerId: "actual-native-owner", sourceKind: "projection", encoding: "sign2-strength5-resistance4", strengthLevels: 26,
  sourceComponent: "neural", sourceManifestSha256: hash,
  rows: 1, columns: 2, packedColumns: 1, packedBytes: 1, logicalShape: [1, 2], logicalParameters: 2, layout: "row-packed",
  storageKind: "base-projection", shapeEvidence: "actual-ultra-store2-owner", activationObserved: false, activation: null };
function page(cortex: CortexPage): WholeBrainInspectionPage {
  const selected = cortex.selectedModule!;
  const qualified = selected.sourceStateVersion === 3 ? { nativeRegionId: selected.nativeRegionId, originalNativeOwnerId: selected.originalNativeOwnerId,
    sourceStateVersion: selected.sourceStateVersion, connectedOwnershipSha256: selected.connectedOwnershipSha256 } : {};
  const memoryQualified = selected.memoryRegionId === undefined ? {} : { memoryRegionId: selected.memoryRegionId,
    nativeMemoryOwnerId: selected.nativeMemoryOwnerId, originalNativeVectorOwnerId: selected.originalNativeVectorOwnerId };
  return { format: "omni-whole-brain-inspection", version: 1, brainId,
    snapshot: { brainId, metadataSha256: hash, coreGeneration: hash, substrateGeneration: hash, attentionOverlaySha256: hash,
      connectedDescriptorSha256: null, connectedGraphStatesSha256: null, catalogSha256: hash, nativeSource: binding },
    entity: "cortex", scope: { id: "root", sourceBrainId: brainId, nativeRegionPath: [] }, catalog: { available: true, reason: "synthetic native source proof", records: 3, shards: 1 },
    records: [], anchors: [
      { kind: "region", id: "whole", regionKind: "whole-brain", parentRegionId: null, label: "Whole brain", lineage: { brainId }, evidence: "actual-brain-owner" },
      { kind: "owner", id: "native-owner", canonicalAlias: selected.module, nativeOwnerId: selected.nativeOwnerId, nativeVectorId: selected.nativeVectorId,
        ...qualified, ...memoryQualified, className: "UltraTorchMatrixOwner", packedFields: [], evidence: "actual-ultra-store2-owner" },
      { kind: "inspection", id: "field-binding", ownerId: "native-owner", role: cortex.selectedModule!.role, moduleId: cortex.selectedModule!.id,
        field: cortex.selectedModule!.field, nativeOwnerId: selected.nativeOwnerId, ...qualified, ...memoryQualified, sourceKind: cortex.selectedModule!.sourceKind,
        sourceComponent: cortex.selectedModule!.sourceComponent, sourceManifestSha256: cortex.selectedModule!.sourceManifestSha256,
        ...(cortex.selectedModule!.nativeVectorId ? { nativeVectorId: cortex.selectedModule!.nativeVectorId } : {}), evidence: "actual-ultra-store2-owner" }],
    sparseAliases: [], cortex, substrate: null, hasMore: false, nextCursor: null,
    evidence: { topology: "registered-ownership-and-explicit-regional-bridges", semanticAxisMapping: false,
      tokenNeuronEquivalence: false, liveActivityJoined: false, snapshotConsistent: true, unavailable: [] } };
}
function cortex(records: CortexPage["records"], selected = module, entity: CortexPage["entity"] = "links"): CortexPage {
  return { brainId, revision: hash, source: "committed-ultra-store2-cortex", entity, records, selectedModule: selected,
    total: records.length, offset: 0, returned: records.length, hasMore: false, nextCursor: null, groups: ["decoder"], moduleCount: 2,
    packedBytes: 1, logicalParameters: 2, logicalInventoryComplete: true,
    inventory: { baseLogicalParameters: 2, baseLogicalInventoryComplete: true, repeatedContactPages: 1, allocatedRepeatedContactSlots: 2, repeatedLiveContacts: 1, controlValues: 240 },
    activity: { observed: false, reason: "stored controls and contact codes do not prove firing" },
    integrity: { generationManifestVerified: true, selectedTernaryCodesValidated: entity === "links", wholeRolePayloadScanned: false },
    relationships: { kind: "computational-dependencies-not-semantic-explanation", ideaInputs: [], tokenInputs: [] } };
}

describe("explicit native26 inspection variants", () => {
  it("keeps strength26, resistance and actual source binding through the existing graph projector", () => {
    const source = page(cortex([{ moduleId: module.id, sourceAxis: "tensor-column", sourceIndex: 1, targetAxis: "tensor-row", targetIndex: 0,
      relationship: "packed-weight-coordinate", semanticExplanationVerified: false, value: -1, strength: 26, resistance: 14, effectiveContribution: -26,
      strengthLevels: 26 } as CortexPage["records"][number]]));
    const checked = checkedWholeBrainInspectionPage(source, brainId, { entity: "cortex", cortex: { entity: "links", moduleId: module.id } });
    const graph = projectWholeBrainInspection({ pages: [checked] });
    expect(graph.edges.find(edge => edge.kind === "tensor-contact")).toMatchObject({ effectiveWeight: -1, strength: 26, resistance: 14, firingObserved: false });
    expect(graph.nodes.find(node => node.kind === "cortical-storage")?.label).toContain("decoder.cortex");
    const forged = structuredClone(source); (forged.cortex!.records[0] as { strength: number }).strength = 27;
    expect(() => checkedWholeBrainInspectionPage(forged, brainId, { entity: "cortex" })).toThrow("strength5");
    const legacy = structuredClone(source); delete legacy.snapshot.nativeSource;
    expect(() => checkedWholeBrainInspectionPage(legacy, brainId, { entity: "cortex" })).toThrow("source binding");
    const mismatch = structuredClone(source); mismatch.snapshot.nativeSource!.neural.manifestSha256 = "b".repeat(64);
    expect(() => checkedWholeBrainInspectionPage(mismatch, brainId, { entity: "cortex" })).toThrow("child manifest");
  });
  it("presents neuron controls without fabricated ternary signs, strengths, firing or semantic explanations", () => {
    const selected: CortexModule = { ...module, id: "native-control", field: "control", sourceKind: "cortical-control", encoding: "signed26-neuron-control",
      strengthLevels: null, circuitRole: "VI", controlFamily: "transmission_delay", storageKind: "neuron-control", controlValues: 2, logicalShape: null, logicalParameters: null };
    const control = { row: 0, column: 0, code: -26, remainder: 4095, circuitRole: "VI", controlFamily: "transmission_delay",
      encoding: "signed26-neuron-control" as const, activationObserved: false as const, activation: null };
    const source = page(cortex([control], selected, "elements"));
    expect(checkedWholeBrainInspectionPage(source, brainId, { entity: "cortex" }).cortex!.records[0]).toEqual(control);
    expect(cortexRecordLabel(control)).toContain("code -26"); expect(cortexRecordLabel(control)).not.toContain("×");
    expect(cortexInventoryLabel(source.cortex!)).toContain("240 neuron controls");
    const wrong = structuredClone(source); Object.assign(wrong.cortex!.records[0]!, { value: 1 });
    expect(() => checkedWholeBrainInspectionPage(wrong, brainId, { entity: "cortex" })).toThrow("control code");
    Object.assign(wrong.cortex!.records[0]!, { value: undefined, code: 27 });
    expect(() => checkedWholeBrainInspectionPage(wrong, brainId, { entity: "cortex" })).toThrow("control code");
  });
  it("binds memory vector fields to memory rather than inventing a core tensor alias", () => {
    const selected: CortexModule = { ...module, id: "actual-memory-vector", module: "memory.neuron_vectors/idea-a", role: "ultra-memory",
      sourceKind: "memory-vector", sourceComponent: "memory", nativeVectorId: "idea-a", updateCount: 3 };
    const source = page(cortex([{ row: 0, column: 0, value: 1, strength: 26, strengthLevels: 26, resistance: 2,
      effectiveContribution: 26, activationObserved: false, activation: null }], selected, "elements"));
    expect(checkedWholeBrainInspectionPage(source, brainId, { entity: "cortex" }).cortex!.selectedModule).toMatchObject({ sourceComponent: "memory", nativeVectorId: "idea-a" });
    const wrong = structuredClone(source); wrong.cortex!.selectedModule!.sourceComponent = "neural";
    expect(() => checkedWholeBrainInspectionPage(wrong, brainId, { entity: "cortex" })).toThrow("memory vector");
    const forged = structuredClone(source); forged.cortex!.selectedModule!.sourceManifestSha256 = "b".repeat(64);
    expect(() => checkedWholeBrainInspectionPage(forged, brainId, { entity: "cortex" })).toThrow("child manifest");
  });
  it("retains exact qualified merged/nested identities in the existing whole-brain graph", () => {
    const region = ultraAsciiJson(["prior-é", "inside-𐐀"]), original = "actual-owner-é";
    const selected: CortexModule = { ...module, nativeOwnerId: ultraAsciiJson([region, original]), nativeRegionId: region,
      originalNativeOwnerId: original, sourceStateVersion: 3, connectedOwnershipSha256: hash };
    const source = page(cortex([], selected, "elements"));
    source.anchors.push({ kind: "region", id: "qualified-region", regionKind: "ultra-connected-region", parentRegionId: "whole", label: "prior-é",
      lineage: { nativeRegionId: "prior-é", parentIds: ["source-parent"], completeSha256: hash, runtimeSha256: hash, connectedOwnershipSha256: hash }, evidence: "actual-ultra-connected-ownership" });
    const checked = checkedWholeBrainInspectionPage(source, brainId, { entity: "cortex" });
    expect(projectWholeBrainInspection({ pages: [checked] }).nodes.some(node => node.id === "qualified-region")).toBe(true);
    expect(checked.cortex!.selectedModule!.nativeOwnerId).toBe(ultraAsciiJson([region, original]));
    const forged = structuredClone(source); forged.cortex!.selectedModule!.nativeOwnerId = JSON.stringify([region, original]);
    expect(() => checkedWholeBrainInspectionPage(forged, brainId, { entity: "cortex" })).toThrow("qualified Ultra");
    const relabelled = structuredClone(source); delete relabelled.cortex!.selectedModule!.sourceStateVersion;
    expect(() => checkedWholeBrainInspectionPage(relabelled, brainId, { entity: "cortex" })).toThrow("qualified Ultra");
  });
  it("binds inherited memory fields to their own CURRENT manifest rather than the new bridge memory", () => {
    const scope = "left", owner = "child-memory", original = "memory-vector:" + hash;
    const selected: CortexModule = { ...module, id: "inherited-memory-vector", role: "ultra-memory", sourceKind: "memory-vector",
      sourceComponent: "memory", sourceManifestSha256: "b".repeat(64), nativeVectorId: "same-semantic-id", updateCount: 0,
      memoryRegionId: scope, nativeMemoryOwnerId: owner, originalNativeVectorOwnerId: original,
      nativeOwnerId: ultraAsciiJson([scope, original]) };
    const source = page(cortex([], selected, "elements"));
    source.snapshot.nativeSource = { ...binding, version: 2, rootMemoryRegionId: "bridge", connectedStateSha256: hash,
      currentMemories: [{ regionId: scope, enginePath: `ultra-connected/${sha(scope)}/current/${binding.memory.generation}/engine`,
        brainId: "child", metadataSha256: hash, memory: pointer(owner, "b".repeat(64)),
        parent: { format: "omni-ultra-complete-brain-state", version: 1, pointer: pointer("brain-ultra-complete:" + sha("child")), metadataSha256: hash } }] };
    expect(checkedWholeBrainInspectionPage(source, brainId, { entity: "cortex" }).cortex!.selectedModule!.memoryRegionId).toBe(scope);
    const wrong = structuredClone(source); wrong.cortex!.selectedModule!.sourceManifestSha256 = hash;
    expect(() => checkedWholeBrainInspectionPage(wrong, brainId, { entity: "cortex" })).toThrow("selected child manifest");
    const absent = structuredClone(source); absent.cortex!.selectedModule!.memoryRegionId = "unknown";
    expect(() => checkedWholeBrainInspectionPage(absent, brainId, { entity: "cortex" })).toThrow(/qualified|CURRENT/);
  });
  it("projects exact nested NativeRegion and exchange records without claiming firing or semantic links", () => {
    const qualified = ultraAsciiJson(["bridge", "actual-projection"]);
    const source = page(cortex([], { ...module, nativeOwnerId: qualified }, "elements"));
    source.entity = "catalog"; source.cortex = null;
    source.records.push({ kind: "region", id: "nested", parentRegionId: "whole", label: "inside", regionKind: "ultra-native-region",
      lineage: { nativeRegionId: ultraAsciiJson(["prior", "inside"]), nativeConnectedRegionPath: ["prior", "inside"], nativeRegionParentId: "source-child",
        sourceGenerationSha256: hash, dModel: 4, ideaDimensions: 2, vsaDimensions: 16, connectedOwnershipSha256: hash }, evidence: "actual-ultra-NativeRegion-view" },
    { kind: "bridge", id: "actual-region-exchange", sourceRegionId: "whole", targetRegionId: "nested", ownerId: "native-owner", exchange: "ultra-region-projection",
      nativeProjectionOwnerId: qualified, nativeProjectionSlot: "r0_to_r1", nativeExchangeKind: "argument", nativeConnectedRegionPath: [],
      sourceManifestSha256: hash, evidence: "actual-ultra-RegionExchange-view", learnedNonzeroObserved: false, firingObserved: false });
    const checked = checkedWholeBrainInspectionPage(source, brainId, { entity: "catalog" });
    expect(projectWholeBrainInspection({ pages: [checked] }).edges.find(edge => edge.recordId === "actual-region-exchange"))
      .toMatchObject({ kind: "regional-trainable-bridge", learnedConnection: false, firingObserved: false });
    const wrong = structuredClone(source); Object.assign(wrong.records[1]!, { sourceManifestSha256: "b".repeat(64) });
    expect(() => checkedWholeBrainInspectionPage(wrong, brainId, { entity: "catalog" })).toThrow("selected neural manifest");
    const forged = structuredClone(source); Object.assign(forged.records[0]!.kind === "region" ? forged.records[0]!.lineage : {}, { nativeRegionId: "inside" });
    expect(() => checkedWholeBrainInspectionPage(forged, brainId, { entity: "catalog" })).toThrow("qualified scope");
  });
});

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const sha = (value: string | Uint8Array) => createHash("sha256").update(value).digest("hex");
const tagged = (value: unknown): unknown => value === null ? ["n"] : typeof value === "string" ? ["s", value] : typeof value === "number" ? ["i", String(value)]
  : typeof value === "boolean" ? ["b", value] : Array.isArray(value) ? ["l", value.map(tagged)] : ["d", Object.entries(value as object).map(([key, item]) => [key, tagged(item)])];
const neuralBase = () => ({ format: "omni-ultra-native-neural-state", version: 2, ownerScope: "neural-fixture", revision: 4,
  projections: [], recurrences: [], cortical: [], activity: [], views: [] });
function connectedNeural() {
  const region = "prior-é", original = "owner-𐐀", nested = ultraAsciiJson([region, "inside-é"]);
  const body = { format: "omni-ultra-connected-ownership", version: 2, bridgeRegionId: region,
    components: [{ regionId: region, parentIds: ["parent-é"], nativeOwnerIds: [original], qualifiedOwnerAddresses: [[nested, original]], completeSha256: hash, runtimeSha256: hash }] };
  return { ...neuralBase(), version: 3, connectedOwnership: { ...body, sha256: sha(ultraAsciiJson(JSON.parse(wholeBrainCatalogCanonical(body)))) },
    projections: [{ ownerId: ultraAsciiJson([nested, original]), paths: ["decoder.regions.0.projection"], state: { owner_id: original } }] };
}
async function fixture(neuralState: unknown = neuralBase()) {
  const root = await mkdtemp(join(tmpdir(), "omni-ultra-inspection-")); roots.push(root);
  const counts = { neurons: 2, assemblies: 1, synapses: 1 };
  const component = async (role: string, owner: string, state: unknown) => {
    const tree = tagged(state), generation = "gen-" + role.padEnd(32, "a").replace(/[^a-f0-9]/g, "a");
    const manifest = { format: "omni-ultra-state", version: 1, owner, generation, revision: 4, payloadBytes: 0, nodeCount: 1000, blobs: [], tree };
    const raw = wholeBrainCatalogCanonical(manifest), target = join(root, "ultra-state", role, generation);
    await mkdir(target, { recursive: true });
    await writeFile(join(root, "ultra-state", role, "OWNER.json"), wholeBrainCatalogCanonical({ format: "omni-ultra-state-owner", version: 1, owner }));
    await writeFile(join(target, "generation.json"), wholeBrainCatalogCanonical({ format: "omni-ultra-state-generation", version: 1, owner, generation, revision: 4 }));
    await writeFile(join(target, "manifest.json"), raw);
    return { ...pointer(owner, sha(raw)), generation };
  };
  const neural = await component("neural", "neural-fixture", neuralState);
  const memory = await component("memory", "memory-fixture", { format: "omni-ultra-neural-substrate", version: 2, owner: "memory-fixture", counts });
  const mutable = { format: "omni-ultra-native-neural-component", version: 1, pointer: neural };
  const substrate = { format: "omni-ultra-native-memory-component", version: 1, pointer: memory, counts };
  const host = await component("host", "brain-ultra-complete:" + sha(brainId), { format: "omni-ultra-complete-brain-state", version: 1,
    brainId, neural, memory, binding: { format: "omni-ultra-ingestion-generation-binding", version: 1, neural: mutable, memory: substrate, parameterChecksum: hash } });
  const metadata: Record<string, unknown> = { brain_id: brainId, mutable_state: mutable, substrate: { persistence: substrate }, attention_overlay: {},
    runtime_card: { workspace: { brainId, queriedAt: "2026-10-26T00:00:00Z" }, parameterAccounting: { mutableDenseParameters: 4, substrateVectorParameters: 8,
      dynamicSparseSynapses: 1, substrateDynamicSparseSynapses: 1, totalNeuralParameters: 13, countingRule: "synthetic metadata fixture only" } } };
  const source = wholeBrainCatalogBinding(metadata);
  metadata.whole_brain_catalog = { format: "omni-whole-brain-catalog", version: 1, brainId, binding: source, bindingSha256: wholeBrainCatalogDigest(source) };
  const parent = { format: "omni-ultra-complete-brain-state", version: 1, pointer: host, metadataSha256: sha(wholeBrainCatalogCanonical(metadata)) };
  metadata.ultra_state = parent;
  await writeFile(join(root, "brain.json"), wholeBrainCatalogCanonical(metadata));
  return { root, metadata, memory, counts };
}

describe("metadata-only Ultra home and voice source", () => {
  it("uses exact native child hashes/counts without constructing a brain, legacy files, or blob reads", async () => {
    const { root, counts, memory } = await fixture();
    expect(await readUltraSubstrateOverview(root, brainId)).toEqual({ brainId, source: "validated-persisted-ultra-substrate", revision: memory.manifestSha256, totals: counts });
    expect(await readUltraVoiceParameterEvidence(root, brainId)).toMatchObject({ totalNeuralParameters: 13, substrateGenerationSha256: memory.manifestSha256, parameterChecksum: hash });
    const admissions: number[] = [];
    const proof = await readUltraInspectionSource(root, brainId, undefined, { admit: bytes => { admissions.push(bytes); } });
    expect(proof.metadata.brain_id).toBe(brainId); expect(proof.hostManifest.tree).toBeDefined();
    expect(requireIssuedUltraInspectionSource(proof)).toBe(proof); expect(Object.isFrozen(proof.neuralManifest.tree)).toBe(true);
    expect(() => requireIssuedUltraInspectionSource(structuredClone(proof))).toThrow("main-issued");
    expect(admissions.length).toBeGreaterThan(8);
  });
  it("rejects modified native metadata, wrong owner and changed exact child manifests", async () => {
    const { root, memory } = await fixture();
    await expect(readUltraSubstrateOverview(root, "another-brain")).rejects.toThrow("another brain");
    const manifest = join(root, "ultra-state", "memory", memory.generation, "manifest.json");
    const before = await readFile(manifest); await writeFile(manifest, Buffer.concat([before, Buffer.from(" ")]));
    await expect(readUltraSubstrateOverview(root, brainId)).rejects.toThrow("checksum");
    await writeFile(manifest, before);
    const metadata = JSON.parse(await readFile(join(root, "brain.json"), "utf8")); metadata.substrate.persistence.counts.synapses = 2;
    await writeFile(join(root, "brain.json"), wholeBrainCatalogCanonical(metadata));
    await expect(readUltraSubstrateOverview(root, brainId)).rejects.toThrow("parent metadata binding");
  });
  it("authenticates version3 qualified ownership metadata without reading native byte leaves", async () => {
    const { root } = await fixture(connectedNeural());
    expect((await readUltraInspectionSource(root, brainId)).totals.neurons).toBe(2);
    const wrong = connectedNeural(); wrong.projections[0]!.state.owner_id = "another-owner";
    const bad = await fixture(wrong);
    await expect(readUltraInspectionSource(bad.root, brainId)).rejects.toThrow("exact original component");
    const forged = connectedNeural(); forged.connectedOwnership.sha256 = "b".repeat(64);
    const digest = await fixture(forged);
    await expect(readUltraInspectionSource(digest.root, brainId)).rejects.toThrow("ownership checksum");
    const legacy = { ...neuralBase(), connectedOwnership: connectedNeural().connectedOwnership };
    const mislabeled = await fixture(legacy);
    await expect(readUltraInspectionSource(mislabeled.root, brainId)).rejects.toThrow("exact Ultra native neural metadata version");
  });
});
