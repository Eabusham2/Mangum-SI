import { describe, expect, it } from "vitest";
import { makeMiniNativeArchitecture } from "../src/main/miniNativeArchitecture";
import { collectWholeBrainCatalog, wholeBrainCatalogBinding } from "../src/main/wholeBrainCatalogPortability";
import { checkedWholeBrainInspectionPage } from "../src/main/wholeBrainInspectionProtocol";
import { hydrateWholeBrainViewport } from "../src/shared/wholeBrainViewport";

const generation = "1".repeat(64), core = "2".repeat(64), sha = "3".repeat(64);
const brainId = "mini-catalog-fixture";
const descriptor = makeMiniNativeArchitecture({ dModel: 32, layers: 1, feedForward: 64, nHeads: 4, vsaDimensions: 64,
  routerNeurons: 24, modalityChannels: 8, imageSize: 8, audioSamples: 64, videoFrames: 2, workingMemoryItems: 128,
  workspaceLatents: 32, vocabSize: 261, maxSequenceLength: 256, liquidSteps: 4, liquidMode: "cfc" }, "micro");
const miniSource = {
  format: "omni-mini-application-checkpoint-1",
  coreSha256: core, generationSha256: generation, nativeArchitectureSha256: descriptor.sha256
};

function metadata() {
  return { format: "omni-cortex-engine", release_format: "stable-1.0", schema_version: 1,
    brain_id: brainId, config: { native_architecture: descriptor }, mini_application_checkpoint: miniSource,
    mutable_state: { format: "omni-mutable-state", formatVersion: 1, activeGeneration: generation,
      contentSha256: generation, generationManifest: `generations/${generation}/manifest.json`, generationManifestSha256: sha,
      replayCount: 0 },
    files: { core: `state/blobs/${core}.safetensors`, substrate: `state/blobs/${core}.safetensors` } };
}

function workerPage() {
  return { format: "omni-whole-brain-inspection", version: 1, brainId, entity: "catalog",
    snapshot: { brainId, metadataSha256: sha, coreGeneration: generation, substrateGeneration: generation,
      attentionOverlaySha256: sha, connectedDescriptorSha256: null, connectedGraphStatesSha256: null, catalogSha256: sha, miniSource },
    scope: { id: "root", sourceBrainId: brainId, nativeRegionPath: [] },
    catalog: { available: true, reason: "owner fixture", records: 1, shards: 1 },
    records: [{ kind: "owner", id: "owner-fixture", canonicalAlias: "decoder.language_head.owner", className: "MiniPagedProjection",
      packedFields: [], evidence: "actual-registered-object", sourceKind: "mini-unified-mss", sourceGeneration: generation,
      nativeOwnerId: "decoder.language_head", miniStreams: [
        { field: "_mini_packed_weights", tensorKey: "forest.decoder.language_head.owner._mini_packed_weights",
          byteLength: 512, sha256: sha, encoding: "littlebit-binary-f16" },
        { field: "_mini_fp32_masters", tensorKey: "forest.decoder.language_head.owner._mini_fp32_masters",
          byteLength: 4096, sha256: sha, encoding: "f32le-training-master" }
      ] }],
    anchors: [], hasMore: false, nextCursor: null, cortex: null, substrate: null,
    evidence: { topology: "registered-ownership-and-explicit-regional-bridges", semanticAxisMapping: false,
      tokenNeuronEquivalence: false, liveActivityJoined: false, snapshotConsistent: true, unavailable: [] } };
}

describe("Mini catalog source boundary", () => {
  it("binds both generation fields to the selected native MSS, not a legacy role", () => {
    const saved = metadata();
    expect(wholeBrainCatalogBinding(saved)).toMatchObject({ brainId, coreGeneration: generation,
      substrateGeneration: generation, miniSource });
    expect(() => wholeBrainCatalogBinding({ ...saved, files: { ...saved.files, core: "core.safetensors" } })).toThrow(/Mini.*MSS/);
  });

  it("leaves an explicit historical Mini catalog absence unmaterialized", async () => {
    await expect(collectWholeBrainCatalog("/unused-mini-history", { ...metadata(), whole_brain_catalog: null })).resolves.toBeUndefined();
  });

  it("rejects a Mini native factor addressed through a legacy tensor key", () => {
    const page = workerPage();
    expect(checkedWholeBrainInspectionPage(page, brainId, {}).records).toEqual(page.records);
    page.records[0]!.miniStreams[0]!.tensorKey = "decoder.language_head._packed_forward_weight";
    expect(() => checkedWholeBrainInspectionPage(page, brainId, {})).toThrow(/Mini.*stream/);
  });

  it("rejects a Mini factor without its own source family and same native generation", () => {
    const page = workerPage();
    page.snapshot.substrateGeneration = sha;
    expect(() => checkedWholeBrainInspectionPage(page, brainId, {})).toThrow(/Mini.*generation/);
    const { miniSource: _notOwned, ...stock } = workerPage().snapshot;
    expect(() => checkedWholeBrainInspectionPage({ ...workerPage(), snapshot: stock }, brainId, {})).toThrow(/Mini.*MSS/);
  });

  it("keeps a Mini owner's Brain Map available without asking legacy tensor readers", async () => {
    const requested: string[] = [];
    const page = checkedWholeBrainInspectionPage(workerPage(), brainId, {});
    const viewport = await hydrateWholeBrainViewport({ query: async (_, requestedQuery = {}) => {
      const entity = requestedQuery.entity ?? "catalog";
      requested.push(entity);
      if (entity !== "catalog") throw new Error("Legacy native tensor reader cannot serve Mini");
      return page;
    } }, brainId, () => true);
    expect(requested).toEqual(["catalog"]);
    expect(viewport).toMatchObject({ overview: page, active: page, query: { entity: "catalog", catalogFacet: "overview" } });
    expect(viewport.windows).toEqual({});
  });
});
