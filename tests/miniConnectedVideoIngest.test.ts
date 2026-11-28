import { mkdtemp, open, realpath, rm, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it, vi } from "vitest";
import { BrainActivityLedger } from "../src/main/brainActivityLedger";
import { BrainService } from "../src/main/brainService";
import { EngineSupervisorPool } from "../src/main/engineSupervisorPool";
import * as miniEncode from "../src/main/miniConnectedFileEncode";
import type { BrainDocument, DatasetManifest, DatasetManifestEntry, JournalEntry, TrainingSource } from "../src/shared/types";
import { animatedMiniGif, stillMiniGif } from "./fixtures/miniConnectedGifFixture";

it("classifies by actual GIF frame blocks and refuses unsupported or trailing data", async () => {
  const temporary = await mkdtemp(join(tmpdir(), "mini-gif-census-"));
  try {
    const probe = async (name: string, bytes: Buffer) => {
      const path = join(temporary, name);
      await writeFile(path, bytes, { flag: "wx" });
      const file = await open(path, "r");
      try { return await miniEncode.readConnectedMiniGifCensus(file, bytes.length); }
      finally { await file.close(); }
    };
    await expect(probe("animated.gif", animatedMiniGif)).resolves.toEqual({ width: 8, height: 8, frames: 3, kind: "video" });
    await expect(probe("still.gif", stillMiniGif)).resolves.toEqual({ width: 8, height: 8, frames: 1, kind: "image" });
    await expect(probe("trailing.gif", Buffer.concat([animatedMiniGif, Buffer.from(";")]))).rejects.toThrow(/GIF.*extent/i);
    await expect(probe("truncated.gif", animatedMiniGif.subarray(0, -2))).rejects.toThrow(/GIF.*extent/i);
    const unsupported = Buffer.concat([animatedMiniGif.subarray(0, -1), Buffer.from([0x21, 0x01, 0, 0x3b])]);
    await expect(probe("render.gif", unsupported)).rejects.toThrow(/GIF.*unsupported rendering extension/i);
    const outside = Buffer.from(stillMiniGif); outside.writeUInt16LE(9, 26);
    await expect(probe("outside.gif", outside)).rejects.toThrow(/GIF.*canvas|GIF.*extent/i);
  } finally { await rm(temporary, { recursive: true, force: true }); }
});

it("does not create or load a Worker to encode an original GIF", async () => {
  const pool = new EngineSupervisorPool({ appPath: process.cwd() });
  try {
    const brainId = "cold-gif", hash = "b".repeat(64), beforeWire = vi.fn();
    await expect(pool.ingestLoadedConnectedMiniVideo({ brainId, storagePath: join(tmpdir(), brainId), path: join(tmpdir(), "local.gif"),
      name: "local.gif", kind: "video", jobId: "", policy: "encode", contentHash: hash, transactionKey: hash, idempotencyKey: hash,
      manifestId: "dataset", manifestHash: hash, entryIndex: 0, epoch: 0, allowReplay: false, committedSqliteSnapshot: false },
    703, new AbortController().signal, { brainId, requestId: "cold-gif-read", label: "GIF cold guard", beforeWire }))
      .rejects.toThrow(/load this brain.*no replacement worker/i);
    expect(beforeWire).not.toHaveBeenCalled();
    expect(pool.managedProcessIds).toEqual([]);
  } finally { await pool.stop(); }
});

it("projects a GIF as one learned input and one atomic journal, not one file per frame", async () => {
  const root = await mkdtemp(join(tmpdir(), "mini-gif-activity-"));
  try {
    const ledger = await BrainActivityLedger.open(root, "video-owner");
    try {
      const sha = (value: string | Buffer) => createHash("sha256").update(value).digest("hex"), time = "2030-01-02T03:04:05.000Z";
      const source: TrainingSource = { id: sha("selected animated GIF"), name: "local.gif", kind: "video", bytes: animatedMiniGif.length,
        learnedIdeas: 0, learnedConcepts: 0, learnedSynapses: 0, learnedRecords: 1, learnedParameterSteps: 2, parametersChanged: true,
        policy: "encode", rawTextRetained: false, importedAt: time, contentHash: sha(animatedMiniGif) };
      const journal: JournalEntry = { id: sha("selected GIF journal"), kind: "learning", createdAt: time, summary: "Learned from local.gif." };
      let checks = 0;
      expect(() => ledger.commitConnectedMiniVideoIngest(source, journal, () => { if (++checks === 2) throw new Error("original Root was replaced"); }))
        .toThrow("original Root was replaced");
      expect(ledger.getSummary()).toMatchObject({ trainingSourceCount: 0, journalCount: 0 });
      const summary = ledger.commitConnectedMiniVideoIngest(source, journal, () => undefined);
      expect(summary).toMatchObject({ trainingSourceCount: 1, journalCount: 1, learnedRecords: 1, learnedParameterSteps: 2 });
      expect(ledger.commitConnectedMiniVideoIngest(source, journal, () => undefined)).toEqual(summary);
    } finally { ledger.close(); }
  } finally { await rm(root, { recursive: true, force: true }); }
});

it("binds GIF receipt frame counts and optimizer windows to the retained native codec", () => {
  const bytes = animatedMiniGif.length, geometry = { processedFrames: 3, tailFrames: 1, windows: 2, windowSize: 2 };
  const sealed = { ...geometry, sourceBytes: bytes };
  expect(miniEncode.checkedConnectedMiniGifCoverage(sealed, bytes, 2, 3)).toEqual(geometry);
  expect(miniEncode.checkedConnectedMiniGifCoverage(sealed, bytes, 2)).toEqual(geometry);
  expect(() => miniEncode.checkedConnectedMiniGifCoverage(sealed, bytes + 2, 2)).toThrow(/GIF.*source byte extent/i);
  expect(() => miniEncode.checkedConnectedMiniGifCoverage({ ...sealed, processedFrames: 4, tailFrames: 0 }, bytes, 2, 3))
    .toThrow(/GIF.*frame or window coverage/i);
  expect(() => miniEncode.checkedConnectedMiniGifCoverage({ ...sealed, windowSize: 3, windows: 1, tailFrames: 0 }, bytes, 2))
    .toThrow(/GIF.*frame or window coverage/i);
  expect(() => miniEncode.checkedConnectedMiniGifCoverage({ ...sealed, processedFrames: 100, windows: 50, tailFrames: 0 }, bytes, 2))
    .toThrow(/GIF.*frame or window coverage/i);
});

it("routes the stock image-labeled Dataset entries by observed GIF frames before native publication", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "mini-gif-route-")));
  try {
    const brainId = "fixture-gif-mind", sha = (value: string | Buffer) => createHash("sha256").update(value).digest("hex");
    const direct = (modality: string) => async () => { throw new Error(`fixture ${modality} transport`); };
    const fake = Object.assign(Object.create(BrainService.prototype), {
      repository: { brainDirectory: () => root, admitMetadataTransfer: async () => undefined, projectConnectedMiniFileIngest: async () => undefined,
        connectedMiniChatSource: () => ({ animatedGifWindowFrames: 2 }) },
      engine: { pidForBrain: () => 702, ingestLoadedConnectedMiniImage: direct("image"), ingestLoadedConnectedMiniVideo: direct("video") },
      sharedResources: { activeRuntimeEpoch: () => 13, requireSynchronized() {}, async refreshPendingRuntimeSelections() {} },
      requireInstanceLoaded() {}, pendingChatOutputExpectations: new Map(), pendingChatOutputs: new Map(), liveChatTurns: new Map(),
    }) as { ingestConnectedMiniFile(...args: unknown[]): Promise<unknown> };
    const manifest = { id: "gif-dataset", brainId, discoveredFiles: 1, manifestHash: sha("owned manifest") } as DatasetManifest;
    const brain = { id: brainId, config: {} } as BrainDocument;
    const route = async (name: string, bytes: Buffer) => {
      const path = join(root, name);
      await writeFile(path, bytes, { flag: "wx" });
      const entry = { index: 0, path, relativePath: name, format: "image", bytes: bytes.length, contentSha256: sha(bytes) } as DatasetManifestEntry;
      const key = sha(["omni-dataset-entry-v1", manifest.id, 0, 0, entry.contentSha256, "encode"].join("\0"));
      return fake.ingestConnectedMiniFile(brain, manifest, entry, "encode", 0, false, "fixture-job", key, undefined, undefined, async () => undefined);
    };
    await expect(route("still.gif", stillMiniGif)).rejects.toThrow("fixture image transport");
    await expect(route("animated.gif", animatedMiniGif)).rejects.toThrow("fixture video transport");
    await expect(route("malformed.gif", Buffer.concat([animatedMiniGif, Buffer.from(";")]))).rejects.toThrow(/exact container extent/i);
  } finally { await rm(root, { recursive: true, force: true }); }
});
