import { createHash } from "node:crypto";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { expect, it, vi } from "vitest";
import { BrainService } from "../src/main/brainService";
import { DatasetManifestStore } from "../src/main/dataIngestion";
import type { DatasetEntryReceipt, DatasetManifestEntry } from "../src/shared/types";

const digest = (value: string) => createHash("sha256").update(value).digest("hex");

async function replayFixture(use: (value: Awaited<ReturnType<typeof setupReplay>>) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), "mini-dataset-replay-"));
  try { await use(await setupReplay(root)); }
  finally { await rm(root, { recursive: true, force: true }); }
}

async function setupReplay(root: string) {
  const brainId = "connected-mini";
  const path = join(root, "lesson.txt"), text = "One pass over this document.";
  await writeFile(path, text);
  const datasets = new DatasetManifestStore(() => root);
  const manifest = await datasets.create(brainId, [path]);
  const initial = await datasets.progress(brainId, manifest.id);
  let entry: DatasetManifestEntry | undefined;
  for await (const value of datasets.entries(brainId, manifest.id)) { entry = value; break; }
  if (!entry) throw new Error("Repeat fixture could not select its original manifest entry.");
  const selected = entry;
  const transaction = (number: number) =>
    digest(["omni-dataset-entry-v1", manifest.id, "0", String(number), digest(text), "encode"].join("\0"));
  const recordVisit = vi.fn(async (_brainId: string, _manifest: unknown, source: DatasetManifestEntry,
    policy: "encode", epoch: number, rawReplay: boolean, _jobId: string, transactionKey: string) => {
    expect(source.path).toBe(selected.path);
    expect(rawReplay).toBe(false);
    expect(transactionKey).toBe(transaction(epoch));
    const now = "2030-01-02T03:04:05.000Z";
    const receipt: DatasetEntryReceipt = {
      schemaVersion: 1, manifestId: manifest.id, manifestHash: manifest.manifestHash,
      transactionKey, entryIndex: 0, epoch, contentHash: digest(text), policy,
      outcome: "learned", sourceId: "a".repeat(64), sourceKind: "text", sourceBytes: selected.bytes,
      learnedIdeas: 0, learnedConcepts: 0, learnedSynapses: 0, learnedParameterSteps: 1,
      parametersChanged: true, completedAt: now
    };
    return { result: { source: { name: basename(path) } }, receipt };
  });
  const service = Object.assign(Object.create(BrainService.prototype),
    { datasets, repository: { readConnectedMiniForImageIngest: async () => ({ id: brainId }), brainDirectory: () => root },
      ingestOnePath: recordVisit }) as BrainService;
  return { datasets, manifest, initial, brainId, recordVisit, service };
}

it("appends requested replay passes to the selected durable traversal", async () => {
  await replayFixture(async ({ datasets, manifest, brainId, recordVisit, service }) => {
    await service.ingestManifest(brainId, manifest.id, "encode", undefined, undefined, false, 1, false);
    const first = await datasets.progress(brainId, manifest.id);
    expect(first.coverage).toMatchObject({ complete: true, completedEpochs: 1, processedFiles: 1 });

    const repeated = await service.ingestManifest(brainId, manifest.id, "encode", undefined, undefined,
      false, 2, false, "", undefined, undefined, true);
    expect(repeated.coverage).toMatchObject({ complete: true, completedEpochs: 3, discoveredFiles: 3, processedFiles: 3 });
    expect(recordVisit.mock.calls.map(call => call[4])).toEqual([0, 1, 2]);
    expect(new Set(recordVisit.mock.calls.map(call => call[7])).size).toBe(3);
    const saved = await datasets.progress(brainId, manifest.id);
    expect(saved.cursor.runId).toBe(first.cursor.runId);
    expect(saved.lastEntryReceipt?.epoch).toBe(2);
  });
});

it("leaves an unfinished native pass selected when explicit replay is requested", async () => {
  await replayFixture(async ({ datasets, manifest, initial, brainId, recordVisit, service }) => {
    const paused = await datasets.saveProgress(brainId, { ...initial.cursor, state: "paused" },
      initial.coverage, undefined, initial.generation);
    await expect(service.ingestManifest(brainId, manifest.id, "encode", undefined, undefined,
      false, 1, false, "", undefined, undefined, true)).rejects.toThrow(/resume.*selected.*pass/i);
    expect(await datasets.progress(brainId, manifest.id)).toEqual(paused);
    expect(recordVisit).not.toHaveBeenCalled();
  });
});
