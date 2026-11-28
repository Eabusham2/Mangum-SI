import { createHash } from "node:crypto";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { miniFactorLayout } from "../src/main/miniNativeArchitecture";
import { shapeMiniConnectedRekeyDocuments } from "../src/main/miniConnectedOuterRekey";
import { checkedMiniConnectedArchitectureDescriptor, checkedMiniConnectedDepthSelection,
  type MiniConnectedNativeArchitectureDescriptor as Descriptor } from "../src/main/miniConnectedRuntimePlan";
import { readFullMergeArchitectureConfig, requireFullMergeSnapshotArchitecture } from "../src/main/fullMergeArchitecture";
import { requirePreparedMiniFullMergeSelection } from "../src/main/miniFullMergePreparation";
import { miniMergeReview } from "../src/renderer/src/miniMergeReview";
import { DEFAULT_CONFIG, type BrainActivityLedgerSummary, type BrainDocument, type ConversationLedgerSummary } from "../src/shared/types";

const originalId = "original-connected", targetBrainId = "new-connected", parentIds = ["left-native", "right-native"], rootId = "earlier-graph";
const earlier = "2026-11-01T04:30:00.000Z", later = "2026-11-12T14:12:01.000Z";
const canonical = (value: unknown): string => {
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  if (value && typeof value === "object") return `{${Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0)
    .map(([key, member]) => `${JSON.stringify(key)}:${canonical(member)}`).join(",")}}`;
  return JSON.stringify(value);
};
const sealed = ({ sha256: _sha, ...body }: Omit<Descriptor, "sha256"> & { sha256?: string }): Descriptor => ({
  ...body, sha256: createHash("sha256").update(canonical(body)).digest("hex")
});

function graph(graphId: string): Descriptor {
  const link = (kind: Descriptor["links"][number]["kind"], name: string, rows: number, columns: number, pair?: readonly [number, number]) => {
    const layout = miniFactorLayout(rows, columns), bias = kind === "modality-selector";
    return { kind, name, rows, columns, bias, ranks: Array.from({ length: layout.parts }, () => layout.rank),
      payloadBytes: layout.packedCodeBytes + layout.scaleBytes + (bias ? rows * 2 : 0),
      initialization: pair && pair[0] !== pair[1] ? "littlebit-zero-v1" as const : "littlebit-dual-svid-f16-v1" as const,
      ...(pair ? { source: pair[0], target: pair[1] } : {}) };
  };
  const role = (hex: string, tensorCount: number) => ({ path: `blobs/${hex.repeat(64)}.safetensors`, sha256: hex.repeat(64), bytes: 384, tensorCount });
  const regions = parentIds.map((sourceId, i): Descriptor["regions"][number] => ({ sourceId, sourceFormatVersion: 8, path: `regions/${i}/engine`,
    hardwareTier: "micro", dModel: 32, vsaDimensions: 32, nativeArchitectureSha256: "a".repeat(64), rootSha256: String(i + 1).repeat(64),
    stateGeneration: "c".repeat(64), generationManifestSha256: "d".repeat(64), parameterChecksum: "e".repeat(64), originRootSha256: null,
    roles: { core: role("1", 14), plasticity: role("2", 3), optimizer: role("3", 2) }, closureSha256: "f".repeat(64), fileCount: 9 }));
  const links = [0, 1].map(i => link("regional-recall", `decoder.regions.${i}.recall_projection`, 32, 32, [i, i]));
  for (const [kind, path] of [["action-argument", "action_argument_head.transition.exchange"], ["workspace", "workspace_exchange"],
    ["cortical", "cortical_exchange"]] as const) for (const [source, target] of [[1, 0], [0, 1]] as const)
    links.push(link(kind, `decoder.${path}.bridges.r${source}_to_r${target}`, 32, 32, [source, target]));
  return sealed({ format: "omni-main-selected-native-architecture", formatVersion: 9, architecture: "OmniCortex", architectureChoice: "mini",
    hardwareTier: "micro", externalPretrainedWeights: false, qualityEvidence: "unmeasured-native-quality-deferred",
    runtimeProfile: "native-mini-connected-littlebit-f16-v1", graphId, shape: { regions: 2, dModel: 64, vsaDimensions: 64, vocabSize: 261 },
    regions, links, modalitySelector: link("modality-selector", "modalities.selector", 2, 64) });
}

function conversations(birth: boolean): ConversationLedgerSummary {
  return { format: "omni-conversation-ledger", formatVersion: 1, totalEntries: birth ? 1 : 3, messageCount: 1, actionCount: birth ? 0 : 1,
    traceCount: birth ? 0 : 1, headSequence: birth ? 1 : 3, headSha256: (birth ? "8" : "9").repeat(64), attentionEpoch: birth ? 0 : 2 };
}

function activities(birth: boolean): BrainActivityLedgerSummary {
  return { format: "omni-brain-activity-ledger", formatVersion: 1, journalCount: birth ? 1 : 2, journalHeadSequence: birth ? 1 : 2,
    journalHeadSha256: (birth ? "a" : "b").repeat(64), trainingSourceCount: 1, trainingSourceVersionCount: birth ? 1 : 2,
    trainingSourceHeadSequence: birth ? 1 : 2, trainingSourceHeadSha256: (birth ? "c" : "d").repeat(64), trainingSourceBytes: 327,
    learnedIdeas: 2, learnedConcepts: 4, learnedSynapses: 7, learnedRecords: birth ? 6 : 13, learnedParameterSteps: 1, parametersChangedSources: 1,
    topAdaptation: { sourceId: "retained-teacher", sourceLabel: "Retained learned input", learnedRecords: birth ? 6 : 13 } };
}

function document(birth: boolean): BrainDocument {
  const name = birth ? "LittleBit birth" : "Renamed after learning", when = birth ? earlier : later, descriptor = graph(originalId);
  return { schemaVersion: 1, releaseFormat: "stable-1.0", id: originalId, name, createdAt: birth ? earlier : "2026-11-08T03:10:00.000Z", updatedAt: when,
    readiness: { state: "ready", startedAt: when, completedAt: when, attempt: 1 },
    provenance: { originKind: "merged-native", merge: { descriptorSha256: descriptor.sha256, parentIds: [...parentIds], initialCurriculumRerun: false } },
    lineage: { rootId, generation: birth ? 1 : 2, parentId: "earlier-identity", parentIds: [...parentIds] },
    config: { ...structuredClone(DEFAULT_CONFIG), architectureChoice: "mini", nativeArchitecture: descriptor, name,
      workingMemorySlots: 144, contextWindowTokens: birth ? 128 : 64, idleCognition: true, onlineLearning: true, learningRate: birth ? 0.02 : 0.015 },
    concepts: {}, synapses: {}, ideas: [], workingMemory: [], liquidState: { values: [birth ? 0.125 : 0.25], timeConstants: [0.5], lastUpdatedAt: when },
    messages: [{ id: "host-historical-note", role: "brain", content: `Preserve ${originalId} in learned data`, createdAt: when }], traces: [],
    conversation: conversations(birth), activity: activities(birth), trainingSources: [],
    counters: { inferenceCount: birth ? 0 : 23, plasticityEvents: birth ? 1 : 17, consolidationCycles: birth ? 0 : 3 },
    toolPermissions: [{ toolId: "imported.grant", label: "Must not be inherited", level: "full", updatedAt: when, revision: 42 }],
    journal: [{ id: "retained-old-label", kind: "learning", summary: `Learned by ${originalId}`, createdAt: when }], originChecksum: "f".repeat(64) };
}

function fixture() {
  return { current: document(false), origin: document(true), targetBrainId, descriptor: graph(targetBrainId),
    currentHost: { conversation: { ...conversations(false), headSha256: "7".repeat(64) }, activity: activities(false) },
    originHost: { conversation: conversations(true), activity: activities(true) },
    defaultToolPermissions: [{ toolId: "studio.artifact", label: "Artifact", level: "auto" as const, updatedAt: earlier, revision: 17 }] };
}

function nestedGraph() {
  const base = graph("joined-nested"), parents = [graph("left-connected"), graph("right-connected")];
  const regions = [...base.regions, ...base.regions.map((region, index) => ({ ...region, sourceId: `other-leaf-${index}` }))]
    .map((region, index) => ({ ...region, path: `regions/${index}/engine` }));
  const families = [["action-argument", "action_argument_head.transition.exchange"], ["workspace", "workspace_exchange"],
    ["cortical", "cortical_exchange"]] as const;
  const links = regions.map((_, index) => ({ ...base.links[0]!, name: `decoder.regions.${index}.recall_projection`, source: index, target: index }));
  for (const [kind, path] of families) for (let target = 0; target < regions.length; target++) for (let source = 0; source < regions.length; source++) {
    if (source !== target) links.push({ ...base.links.find(link => link.kind === kind)!, kind, source, target,
      name: `decoder.${path}.bridges.r${source}_to_r${target}` });
  }
  const layout = miniFactorLayout(4, 128);
  return sealed({ ...base, shape: { regions: 4, dModel: 128, vsaDimensions: 128, vocabSize: 261 }, regions, links,
    modalitySelector: { ...base.modalitySelector, rows: 4, columns: 128, ranks: Array.from({ length: layout.parts }, () => layout.rank),
      payloadBytes: layout.packedCodeBytes + layout.scaleBytes + 8, initialization: "littlebit-zero-v1" },
    inheritedModalitySelectors: parents.map((parent, index) => ({ sourceGraphId: parent.graphId,
      sourceArchitectureSha256: parent.sha256, sourceRootSha256: String(index + 1).repeat(64), firstRegion: index * 2, regionCount: 2,
      selector: { ...parent.modalitySelector, name: `modalities.inherited_selectors.${index}` } })) });
}

it("reviews grouped Mini saved metadata and refuses a resized learned selector even with a valid checksum", () => {
  const exact = nestedGraph();
  expect(checkedMiniConnectedArchitectureDescriptor(exact, exact.graphId)).toEqual(exact);
  const counterfeit = structuredClone(exact);
  counterfeit.inheritedModalitySelectors![0]!.selector.columns += 1;
  expect(() => checkedMiniConnectedArchitectureDescriptor(sealed(counterfeit), exact.graphId)).toThrow(/selector geometry|selector shape/i);
});

it("keeps each grouped depth selection attached to its original retained root", () => {
  const descriptor = nestedGraph(), field = { format: "omni-mini-connected-depth-growth", version: 2, regions: [
    { regionIndex: 0, parentRootSha256: descriptor.regions[0]!.rootSha256, retainedLayers: 3, currentLayers: 4 },
    { regionIndex: 3, parentRootSha256: descriptor.regions[3]!.rootSha256, retainedLayers: 5, currentLayers: 9 }
  ] };
  expect(checkedMiniConnectedDepthSelection(field, descriptor)).toEqual(field);
  expect(() => checkedMiniConnectedDepthSelection({ ...field, regions: [...field.regions].reverse() }, descriptor)).toThrow(/reorders/i);
  expect(() => checkedMiniConnectedDepthSelection(field, graph(originalId))).toThrow(/grouped/i);
});

it("keeps immediate connected parents and inherited selector history when an outer identity changes", () => {
  const input = fixture(), prior = sealed({ ...nestedGraph(), graphId: originalId });
  const latest = ["left-connected", "right-connected"];
  for (const brain of [input.current, input.origin]) {
    brain.config.nativeArchitecture = prior;
    brain.lineage.parentIds = latest;
    brain.provenance = { originKind: "merged-native", merge: { descriptorSha256: prior.sha256, parentIds: latest, initialCurriculumRerun: false } };
  }
  const descriptor = sealed({ ...prior, graphId: targetBrainId });
  const rebound = shapeMiniConnectedRekeyDocuments({ ...input, descriptor });
  expect(rebound.current.lineage.parentIds).toEqual(latest);
  expect(rebound.current.provenance?.merge?.parentIds).toEqual(latest);
  expect((rebound.origin.config.nativeArchitecture as Descriptor).inheritedModalitySelectors).toEqual(prior.inheritedModalitySelectors);
  expect(rebound.current.toolPermissions?.every(record => record.level === "off")).toBe(true);
});

it("classifies frozen connected Mini Roots for the existing Full Merge family without admitting a retained execution", async () => {
  const scratch = await mkdtemp(join(tmpdir(), "mini-nested-merge-classifier-"));
  try {
    const classify = async (name: string, extra: Record<string, unknown> = {}) => {
      const file = join(scratch, `${name}.json`);
      await writeFile(file, JSON.stringify({ format: "omni-mini-connected-engine", formatVersion: 1, brain_id: name,
        architectureSha256: "a".repeat(64), applicationState: {}, ...extra }));
      return readFullMergeArchitectureConfig(file);
    };
    const parents = await Promise.all([classify("left"), classify("right")]);
    expect(requireFullMergeSnapshotArchitecture(parents, { architectureChoice: "mini", hardwareTier: "micro" })).toBe("mini");
    await expect(classify("paused", { connectedExecution: {} })).rejects.toThrow(/quiet/i);
    expect(() => requireFullMergeSnapshotArchitecture([parents[0], { architecture_choice: "mini" }])).toThrow(/native|descriptor/i);
  } finally { await rm(scratch, { recursive: true, force: true }); }
});

it("reviews the actual aggregate settings of disjoint connected parents", () => {
  const left = document(false), right = document(false);
  left.config.workingMemorySlots = 210; left.config.storagePoolBytes = 1024;
  right.id = "unique-right"; right.config.workingMemorySlots = 166; right.config.contextWindowTokens = 56; right.config.storagePoolBytes = 4096;
  const rightGraph = graph(right.id);
  right.config.nativeArchitecture = sealed({ ...rightGraph,
    regions: rightGraph.regions.map((region, index) => ({ ...region, sourceId: `right-only-${index}` })) });
  expect(miniMergeReview([left, right])).toEqual({ hardwareTier: "micro", workingMemorySlots: 376,
    contextWindowTokens: 56, suggestedStoragePoolBytes: 5120, connectedParents: true });
  right.config.nativeArchitecture = rightGraph;
  expect(() => miniMergeReview([left, right])).toThrow(/share a retained region/i);
});

it("requires both original connected parent Roots and every leaf before Full Merge Verify", () => {
  const descriptor = nestedGraph(), source = (brainId: string, rootSha256: string) => ({ brainId, rootSha256,
    generationSha256: "f".repeat(64), enginePath: `merge/parents/${brainId}/engine` });
  const prepared = { hardwareTier: "micro" as const, config: { ...DEFAULT_CONFIG, workingMemorySlots: 256, contextWindowTokens: 128 },
    parents: descriptor.inheritedModalitySelectors!.map(group => source(group.sourceGraphId, group.sourceRootSha256)),
    regions: descriptor.regions.map(region => ({ ...source(region.sourceId, region.rootSha256), width: region.dModel,
      workingMemoryItems: 64, contextTokens: 128, workspaceSlots: 16, retainedBytes: 4096 })) };
  const selected = { descriptor, brainId: descriptor.graphId, selectedRootSha256: "e".repeat(64),
    workingMemorySlots: 256, contextWindowTokens: 128, neuralEngineVerified: false as const };
  expect(() => requirePreparedMiniFullMergeSelection(prepared, selected)).not.toThrow();
  const foreign = structuredClone(prepared);
  foreign.parents[1]!.rootSha256 = "0".repeat(64);
  expect(() => requirePreparedMiniFullMergeSelection(foreign, selected)).toThrow(/frozen parent sequence/i);
  foreign.parents[1]!.rootSha256 = prepared.parents[1]!.rootSha256;
  foreign.regions[3]!.rootSha256 = "0".repeat(64);
  expect(() => requirePreparedMiniFullMergeSelection(foreign, selected)).toThrow(/retained native graph/i);
});

it("binds mixed Full Merge Verify to the retained selector and the solo leaf Roots in order", () => {
  const nested = nestedGraph(), [group] = nested.inheritedModalitySelectors!;
  const descriptor = sealed({ ...nested, inheritedModalitySelectors: [group!] });
  expect(() => checkedMiniConnectedArchitectureDescriptor(descriptor, descriptor.graphId)).not.toThrow();
  const source = (brainId: string, rootSha256: string) => ({ brainId, rootSha256,
    generationSha256: "f".repeat(64), enginePath: `merge/parents/${brainId}/engine` });
  const prepared = { hardwareTier: "micro" as const, config: { ...DEFAULT_CONFIG, workingMemorySlots: 256, contextWindowTokens: 128 },
    parents: [source(group!.sourceGraphId, group!.sourceRootSha256), ...descriptor.regions.slice(2).map(region =>
      source(region.sourceId, region.rootSha256))],
    regions: descriptor.regions.map(region => ({ ...source(region.sourceId, region.rootSha256), width: region.dModel,
      workingMemoryItems: 64, contextTokens: 128, workspaceSlots: 16, retainedBytes: 4096 })) };
  const selected = { descriptor, brainId: descriptor.graphId, selectedRootSha256: "e".repeat(64),
    workingMemorySlots: 256, contextWindowTokens: 128, neuralEngineVerified: false as const };
  expect(() => requirePreparedMiniFullMergeSelection(prepared, selected)).not.toThrow();
  expect(() => requirePreparedMiniFullMergeSelection({ ...prepared, parents: [...prepared.parents].reverse() }, selected)).toThrow(/parent sequence/);
  prepared.parents[1]!.rootSha256 = "0".repeat(64);
  expect(() => requirePreparedMiniFullMergeSelection(prepared, selected)).toThrow(/parent sequence/);
});

describe("private Connected Mini fresh outer document shaping", () => {
  it("rebinds only owner, lineage, validated heads and dormant policy while preserving saved current and birth data", () => {
    const input = fixture(), before = structuredClone(input), shaped = shapeMiniConnectedRekeyDocuments(input);
    const lineage = { rootId, parentId: originalId, generation: 3, parentIds };
    for (const [actual, original, host] of [[shaped.current, input.current, input.currentHost], [shaped.origin, input.origin, input.originHost]] as const) {
      expect(actual).toMatchObject({ id: targetBrainId, lineage, name: original.name, createdAt: original.createdAt, updatedAt: original.updatedAt,
        readiness: original.readiness, conversation: host.conversation, activity: host.activity, liquidState: original.liquidState,
        counters: original.counters, messages: original.messages, journal: original.journal,
        provenance: { originKind: "merged-native", merge: { descriptorSha256: input.descriptor.sha256, parentIds, initialCurriculumRerun: false } } });
      expect(actual.config).toEqual({ ...original.config, nativeArchitecture: input.descriptor, idleCognition: false });
      expect(actual.toolPermissions).toEqual([{ toolId: "studio.artifact", label: "Artifact", level: "off", updatedAt: earlier }]);
      expect(Object.hasOwn(actual, "originChecksum")).toBe(false);
    }
    shaped.current.messages[0]!.content = "local mutation";
    const selected = shaped.current.config.nativeArchitecture as Descriptor;
    selected.regions[0]!.dModel++;
    expect(shaped.origin.config.nativeArchitecture).toEqual(before.descriptor);
    expect(input).toEqual(before);
  });

  it.each(["geometry", "parent order", "retained closure", "wrong owner", "stale digest"])(
    "refuses a replacement descriptor with %s even if rehashed where applicable", change => {
      const input = fixture(), d = input.descriptor;
      if (change === "geometry") input.descriptor = sealed({ ...d, shape: { ...d.shape, dModel: d.shape.dModel + 1 } });
      if (change === "parent order") input.descriptor = sealed({ ...d, regions: [...d.regions].reverse() });
      if (change === "retained closure") input.descriptor = sealed({ ...d, regions: [{ ...d.regions[0]!, closureSha256: "0".repeat(64) }, d.regions[1]!] });
      if (change === "wrong owner") input.descriptor = graph("another-target");
      if (change === "stale digest") input.descriptor = { ...d, sha256: graph(originalId).sha256 };
      expect(() => shapeMiniConnectedRekeyDocuments(input)).toThrow(/descriptor|graph owner|checksum/i);
    });

  it("refuses unrelated merged parent attribution or another original birth lineage", () => {
    const input = fixture();
    input.origin.provenance!.merge!.parentIds = [...parentIds].reverse();
    expect(() => shapeMiniConnectedRekeyDocuments(input)).toThrow(/parent|provenance/i);
    input.origin.provenance!.merge!.parentIds = [...parentIds];
    input.origin.lineage.rootId = "foreign-lineage";
    expect(() => shapeMiniConnectedRekeyDocuments(input)).toThrow(/lineage/i);
  });

  it("uses the verified Start controller for both outer lineages without replacing the retained native parents", () => {
    const input = fixture(), controllingParent = { id: "start-controller", rootId, generation: 1 };
    input.current.lineage.parentId = input.origin.lineage.parentId = controllingParent.id;
    const shaped = shapeMiniConnectedRekeyDocuments({ ...input, controllingParent });
    for (const document of [shaped.current, shaped.origin]) {
      expect(document.lineage).toEqual({ rootId, parentId: controllingParent.id, generation: 2, parentIds });
      expect(document.provenance?.merge?.parentIds).toEqual(parentIds);
    }
    expect(input.current.lineage.generation).toBe(2);
    expect(() => shapeMiniConnectedRekeyDocuments({ ...input, controllingParent: { ...controllingParent, id: "another-controller" } }))
      .toThrow(/actual controlling parent lineage/i);
  });

  it("refuses a separately sealed birth descriptor from a different retained native selection", () => {
    const input = fixture(), old = graph(originalId);
    const otherBirth = sealed({ ...old, regions: [{ ...old.regions[0]!, rootSha256: "8".repeat(64) }, old.regions[1]!] });
    input.origin.config.nativeArchitecture = otherBirth;
    input.origin.provenance!.merge!.descriptorSha256 = otherBirth.sha256;
    expect(() => shapeMiniConnectedRekeyDocuments(input)).toThrow(/descriptor/i);
  });

  it("refuses swapped or stale host heads and changed learned activity", () => {
    const stale = fixture(); stale.currentHost.conversation.headSha256 = stale.current.conversation!.headSha256;
    expect(() => shapeMiniConnectedRekeyDocuments(stale)).toThrow(/conversation.*head/i);
    const swapped = fixture(); swapped.originHost = swapped.currentHost;
    expect(() => shapeMiniConnectedRekeyDocuments(swapped)).toThrow(/conversation/i);
    const changed = fixture(); changed.originHost.activity.trainingSourceVersionCount++;
    expect(() => shapeMiniConnectedRekeyDocuments(changed)).toThrow(/activity/i);
  });
});
