import { createHash } from "node:crypto";
import { execFile } from "node:child_process";
import { EventEmitter } from "node:events";
import { mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, delimiter, join } from "node:path";
import { promisify } from "node:util";
import { expect, it, vi } from "vitest";
import { BrainActivityLedger } from "../src/main/brainActivityLedger";
import { BrainService, RuntimeJobManager } from "../src/main/brainService";
import { BrainRepository, DEFAULT_TOOL_PERMISSIONS } from "../src/main/brainRepository";
import { withSelectedMiniImageIngestReceipt } from "../src/main/chatOutputCustody";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import { EngineSupervisorPool } from "../src/main/engineSupervisorPool";
import { readSavedMiniConnectedSource } from "../src/main/miniConnectedRuntimePlan";
import type { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { ToolPermissionStore } from "../src/main/toolPermissionStore";
import { DEFAULT_CONFIG } from "../src/shared/types";
import type { BrainDocument, DatasetManifest, DatasetManifestEntry, JournalEntry, TrainingSource } from "../src/shared/types";

const digest = (value: string | Buffer) => createHash("sha256").update(value).digest("hex");
const python = process.env.OMNI_MINI_RCC_PYTHON;
const png = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAANUlEQVR4nGMsqO1SxwZYLCws4BxkNuODt7+w6mCUUDUibBSygWgSCB7jgbO3sNvxg1UIqwQAfkokXtMgbtUAAAAASUVORK5CYII=", "base64");

it.skipIf(!python)("projects the real selected PNG receipt, then resumes durable Desktop progress without another Worker commit", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "mini-image-selected-")));
  try {
    const brainId = "lease-owned-connected-mini", path = join(root, "one-real-image.png"), repository = new BrainRepository(root);
    const genericRequest = vi.fn(async () => { throw new Error("Legacy native ingest dispatch reached"); });
    const ingestLoadedConnectedMiniImage = vi.fn();
    const engine = { request: genericRequest, ingestLoadedConnectedMiniImage, pidForBrain: () => 701 } as unknown as EngineSupervisor;
    const registry = { activeRuntimeEpoch: () => 17, requireSynchronized() {}, async refreshPendingRuntimeSelections() {} } as unknown as SharedResourceRegistry;
    const service = new BrainService(repository, engine, undefined, undefined, registry);
    const loaded = vi.spyOn(service, "requireInstanceLoaded").mockImplementation(() => undefined);
    await writeFile(path, png);
    const manifest = await service.datasets.create(brainId, [path]), progress = await service.datasets.progress(brainId, manifest.id);
    const { stdout } = await promisify(execFile)(python!, ["-B", "tests/fixtures/miniConnectedImageIngestBridge.py", root, path,
      manifest.id, manifest.manifestHash, ...(progress.cursor.runId ? [progress.cursor.runId] : [])], {
      env: { ...process.env, PYTHONPATH: [".", "engine", ".git/mini-test-deps", process.env.PYTHONPATH].filter(Boolean).join(delimiter),
        OMP_NUM_THREADS: "1", OPENBLAS_NUM_THREADS: "1" }, encoding: "utf8", timeout: 45_000,
    });
    const fixture = JSON.parse(stdout);
    const source = await readSavedMiniConnectedSource(fixture.brainDirectory, fixture.ack.brainId);
    expect(source.selectedRootSha256).toBe(fixture.ack.selectedRootSha256);
    const target = { transactionKey: fixture.ack.transactionKey, contentSha256: fixture.ack.source.content_hash, sourceName: basename(path) };
    const use = (proof: unknown, current: () => void) => { current(); return Promise.resolve(proof); };
    await expect(withSelectedMiniImageIngestReceipt(fixture.brainDirectory, source, target, {}, use)).resolves.toMatchObject({
      id: fixture.ack.source.id, selectedRootSha256: fixture.ack.selectedRootSha256,
      createdAt: expect.any(String), loss: fixture.ack.modalityLoss, regions: fixture.ack.regionalAssemblies,
    });
    await expect(withSelectedMiniImageIngestReceipt(fixture.brainDirectory, source,
      { ...target, transactionKey: digest("uncommitted") }, {}, use)).resolves.toBeUndefined();
    await expect(withSelectedMiniImageIngestReceipt(fixture.brainDirectory, source,
      { ...target, transactionKey: digest("uncommitted") }, { rejectOtherImageTransaction: true }, use))
      .rejects.toThrow(/another native transaction/i);
    await expect(withSelectedMiniImageIngestReceipt(fixture.brainDirectory, source,
      { ...target, contentSha256: digest("different image") }, {}, use)).rejects.toThrow(/exact.*image|image.*source/i);
    await expect(withSelectedMiniImageIngestReceipt(fixture.brainDirectory, source,
      { ...target, sourceName: "renamed.png" }, {}, use)).rejects.toThrow(/exact.*image|image.*source/i);
    await expect(withSelectedMiniImageIngestReceipt(fixture.brainDirectory, source,
      { ...target, selectedRootSha256: digest("wrong Root") }, {}, use)).rejects.toThrow(/selected Root/i);

    const outer = join(fixture.brainDirectory, "brain.json"), rootPath = join(fixture.brainDirectory, "engine", "brain.json");
    const selected = await readFile(rootPath), when = "2026-01-01T00:00:00.000Z";
    const outerBytes = Buffer.from(JSON.stringify({ schemaVersion: 1, releaseFormat: "stable-1.0", id: brainId, name: "Connected image fixture",
      createdAt: when, updatedAt: when, readiness: { state: "ready", startedAt: when, completedAt: when },
      lineage: { rootId: brainId, generation: 0 }, config: { ...DEFAULT_CONFIG, personalized: false, architectureChoice: "mini", nativeArchitecture: source.descriptor,
        workingMemorySlots: source.workingMemorySlots, contextWindowTokens: source.contextWindowTokens } }));
    await writeFile(outer, outerBytes);
    const permissions = new ToolPermissionStore(root);
    await permissions.read(brainId, DEFAULT_TOOL_PERMISSIONS);
    const permissionsBytes = await readFile(permissions.chatOutputReadPath());
    (await BrainActivityLedger.open(fixture.brainDirectory, brainId)).close();
    await writeFile(rootPath, fixture.initial);
    const save = vi.spyOn(repository, "save");
    // The transport fixture controls only publication timing, with actual
    // before/after Roots and ACK produced by Worker.ingest above.
    ingestLoadedConnectedMiniImage.mockImplementation(async (request, workerPid, _signal, context) => {
      expect(request).toMatchObject({ brainId, path, contentHash: target.contentSha256, transactionKey: target.transactionKey,
        manifestId: manifest.id, allowReplay: false, kind: "image", policy: "encode" });
      expect(workerPid).toBe(701);
      (await context.beforeWire())();
      await writeFile(rootPath, selected);
      return fixture.ack;
    });
    vi.spyOn(BrainActivityLedger.prototype, "commitConnectedMiniImageIngest")
      .mockImplementationOnce(() => { throw new Error("simulated interruption after durable Dataset receipt"); });
    const first = await service.ingestManifest(brainId, manifest.id, "encode", undefined, undefined, true, undefined, false, "image-encode-job");
    expect(first.paused).toBe(true);
    expect(first.pauseReason).toMatch(/interruption after durable Dataset receipt/i);
    expect(ingestLoadedConnectedMiniImage).toHaveBeenCalledTimes(1);
    const durable = await service.datasets.progress(brainId, manifest.id);
    expect(durable.cursor.nextEntry).toBe(0);
    expect(durable.lastEntryReceipt).toMatchObject({ transactionKey: target.transactionKey, sourceId: fixture.ack.source.id,
      learnedParameterSteps: 1, parametersChanged: true });
    const before = await BrainActivityLedger.open(fixture.brainDirectory, brainId);
    try { expect(before.getSummary()).toMatchObject({ trainingSourceCount: 0, journalCount: 0 }); }
    finally { before.close(); }

    await rm(path); // The original source was genuinely committed before it disappeared.
    loaded.mockImplementation(() => { throw new Error("No neural instance loaded during recovery"); });
    const resumed = await service.ingestManifest(brainId, manifest.id);
    expect(resumed.paused).toBe(false);
    expect(resumed.coverage).toMatchObject({ complete: true, processedRecords: 1, processedFiles: 1 });
    expect(resumed.results).toMatchObject([{ source: { id: fixture.ack.source.id, contentHash: target.contentSha256,
      bytes: png.length, learnedRecords: 1, learnedParameterSteps: 1, rawTextRetained: false } }]);
    expect(ingestLoadedConnectedMiniImage).toHaveBeenCalledTimes(1);
    expect(genericRequest).not.toHaveBeenCalled();
    expect(save).not.toHaveBeenCalled();
    const refreshed = await repository.get(brainId);
    expect(refreshed).toMatchObject({ provenance: { originKind: "merged-native", merge: { descriptorSha256: source.descriptor.sha256 } },
      activity: { trainingSourceCount: 1, journalCount: 1, learnedParameterSteps: 1 }, trainingSources: [{ id: fixture.ack.source.id }] });
    expect(await readFile(outer)).toEqual(outerBytes);
    expect(await readFile(permissions.chatOutputReadPath())).toEqual(permissionsBytes);
    expect(await readFile(rootPath)).toEqual(selected);
    const ledger = await BrainActivityLedger.open(fixture.brainDirectory, brainId);
    try {
      expect(ledger.integrity()).toMatchObject({ trainingSourceCount: 1, trainingSourceVersionCount: 1, journalCount: 1 });
      expect(ledger.journalById(durable.lastEntryReceipt!.journalId!)).toMatchObject({ summary: `Learned from ${basename(path)}.` });
    } finally { ledger.close(); }
    expect((await repository.markPersonalized(brainId)).config.personalized).toBe(true);
    const original = JSON.parse(outerBytes.toString("utf8"));
    expect(JSON.parse(await readFile(outer, "utf8"))).toEqual({ ...original, config: { ...original.config, personalized: true } });
    expect(await readFile(rootPath)).toEqual(selected);
    expect(await readFile(permissions.chatOutputReadPath())).toEqual(permissionsBytes);
  } finally { vi.restoreAllMocks(); await rm(root, { recursive: true, force: true }); }
}, 65_000);

it("commits the stock image source and learning journal together, or rolls both back", async () => {
  const directory = await mkdtemp(join(tmpdir(), "mini-image-activity-"));
  try {
    const ledger = await BrainActivityLedger.open(directory, "image-owner");
    try {
      const createdAt = "2030-01-02T03:04:05.123Z";
      const source: TrainingSource = { id: digest("selected native image"), name: "one.png", kind: "image", bytes: 42,
        learnedIdeas: 0, learnedConcepts: 0, learnedSynapses: 0, learnedRecords: 1, learnedParameterSteps: 1,
        parametersChanged: true, importedAt: createdAt, rawTextRetained: false, policy: "encode", contentHash: digest("image bytes") };
      const journal: JournalEntry = { id: digest("Main image journal"), createdAt, kind: "learning", summary: "Learned from one.png." };
      let checks = 0;
      expect(() => ledger.commitConnectedMiniImageIngest(source, journal, () => {
        if (++checks === 2) throw new Error("selected native source replaced before commit");
      })).toThrow("selected native source replaced");
      expect(ledger.trainingSourceById(source.id)).toBeUndefined();
      expect(ledger.journalById(journal.id)).toBeUndefined();
      const first = ledger.commitConnectedMiniImageIngest(source, journal, () => undefined);
      expect(first).toMatchObject({ trainingSourceCount: 1, trainingSourceVersionCount: 1, journalCount: 1, learnedParameterSteps: 1 });
      expect(ledger.commitConnectedMiniImageIngest(source, journal, () => undefined)).toEqual(first);
      expect(() => ledger.commitConnectedMiniImageIngest({ ...source, bytes: 43 }, journal, () => undefined)).toThrow(/conflict/i);
      expect(() => ledger.commitConnectedMiniImageIngest({ ...source, id: digest("new source") }, journal, () => undefined)).toThrow(/partial|conflict/i);
      expect(ledger.getSummary()).toEqual(first);
      expect(ledger.trainingSourceById(source.id)).toEqual(source);
      expect(ledger.journalById(journal.id)).toEqual(journal);
      const secondSource = { ...source, id: digest("second selected epoch") };
      const secondJournal = { ...journal, id: digest("second epoch journal") };
      expect(() => ledger.commitConnectedMiniImageIngest(secondSource, secondJournal, () => undefined, digest("missing previous pass")))
        .toThrow(/exact projected previous pass/i);
      expect(ledger.getSummary()).toEqual(first);
      const second = ledger.commitConnectedMiniImageIngest(secondSource, secondJournal, () => undefined, source.id);
      expect(second).toMatchObject({ trainingSourceCount: 2, journalCount: 2, learnedParameterSteps: 2 });
      expect(ledger.commitConnectedMiniImageIngest(secondSource, secondJournal, () => undefined, source.id)).toEqual(second);
    } finally { ledger.close(); }
  } finally { await rm(directory, { recursive: true, force: true }); }
});

it("allows an explicitly learned file after the exact host-only quarantine without inferring an earlier native commit", async () => {
  const directory = await mkdtemp(join(tmpdir(), "mini-web-quarantine-"));
  try {
    const brainId = "archive-owner", ledger = await BrainActivityLedger.open(directory, brainId);
    try {
      const url = "https://example.invalid/one.png", contentHash = digest("image bytes");
      const id = digest(["omni-mini-web-quarantine-v1", brainId, url, contentHash, "image"].join("\0"));
      const createdAt = "2030-01-02T03:04:05.123Z";
      const source: TrainingSource = { id, name: "example.invalid/one.png", kind: "image", bytes: 11,
        learnedIdeas: 0, learnedConcepts: 0, learnedSynapses: 0, learnedRecords: 0, learnedParameterSteps: 0,
        parametersChanged: false, rawTextRetained: false, contentHash, policy: "archive", provenanceUrl: url, importedAt: createdAt };
      const journal: JournalEntry = { id: digest(`${id}\0host-quarantine-v1`), kind: "learning", createdAt, summary: "Quarantined." };
      const archived = ledger.commitConnectedMiniWebQuarantine(source, journal, () => undefined);
      expect(archived).toMatchObject({ trainingSourceCount: 1, journalCount: 1, learnedParameterSteps: 0 });
      expect(ledger.connectedMiniPriorFileSource(contentHash)).toBeUndefined();
      const priorEncode = { ...source, id: digest("native-encode"), name: "one.png", path: join(directory, "one.png"),
        provenanceUrl: undefined, policy: "encode" as const, learnedRecords: 1, learnedParameterSteps: 1, parametersChanged: true };
      const learnedJournal = { ...journal, id: digest("native-encode-journal"), summary: "Learned." };
      ledger.requireConnectedMiniFileUnprojected("image", contentHash, priorEncode.id, learnedJournal.id);
      expect(ledger.commitConnectedMiniImageIngest(priorEncode, learnedJournal, () => undefined))
        .toMatchObject({ trainingSourceCount: 2, learnedParameterSteps: 1 });
      expect(ledger.connectedMiniPriorFileSource(contentHash)?.id).toBe(priorEncode.id);
    } finally { ledger.close(); }
  } finally { await rm(directory, { recursive: true, force: true }); }
});

it("refuses unsupported Connected Mini dataset work without dispatching a native commit", async () => {
  const root = await mkdtemp(join(tmpdir(), "mini-image-unsupported-"));
  try {
    const brainId = "joined-mini", path = join(root, "notes.txt"), text = "one unsupported source";
    await writeFile(path, text);
    const entry = { index: 0, path, relativePath: "notes.txt", format: "text", bytes: Buffer.byteLength(text), contentSha256: digest(text) } as DatasetManifestEntry;
    const manifest = { id: "dataset-fixture", brainId, manifestHash: digest("manifest") } as DatasetManifest;
    const transaction = digest(["omni-dataset-entry-v1", manifest.id, entry.index, 0, entry.contentSha256, "encode"].join("\0"));
    const get = vi.fn(async () => ({ id: brainId, config: { nativeArchitecture: { formatVersion: 9 } } }) as unknown as BrainDocument);
    const repository = { root, get, brainDirectory: () => root, readConnectedMiniForImageIngest: get } as unknown as BrainRepository;
    const request = vi.fn(async () => { throw new Error("Unsafe native ingest dispatch reached"); });
    const ingestLoadedConnectedMiniImage = vi.fn(async () => { throw new Error("Unsafe native image dispatch reached"); });
    const completed = vi.fn(async () => undefined);
    const service = Object.assign(Object.create(BrainService.prototype) as BrainService,
      { repository, engine: { request, ingestLoadedConnectedMiniImage } as unknown as EngineSupervisor, preflightStart: async () => undefined });
    const call = service as unknown as { ingestOnePathUnlocked(...args: unknown[]): Promise<unknown> };
    await expect(call.ingestOnePathUnlocked(brainId, manifest, entry, "encode", 0, false, "job", transaction,
      undefined, undefined, completed, () => undefined, undefined)).rejects.toThrow(/Connected Mini.*still.image.*Encode/i);
    expect(request).not.toHaveBeenCalled();
    expect(ingestLoadedConnectedMiniImage).not.toHaveBeenCalled();
    expect(completed).not.toHaveBeenCalled();
  } finally { await rm(root, { recursive: true, force: true }); }
});

it("cannot select or start a cold replacement Worker for the private still-image Encode", async () => {
  const pool = new EngineSupervisorPool({ appPath: process.cwd() });
  const start = vi.spyOn(pool, "start"), brainId = "cold-mini-image";
  try {
    const hash = digest("closed input"), beforeWire = vi.fn();
    await expect(pool.ingestLoadedConnectedMiniImage({ brainId, storagePath: join(tmpdir(), brainId), path: join(tmpdir(), "source.png"),
      name: "source.png", jobId: "", kind: "image", policy: "encode", contentHash: hash, transactionKey: hash, idempotencyKey: hash,
      manifestId: "dataset", manifestHash: hash, entryIndex: 0, epoch: 0, allowReplay: false, committedSqliteSnapshot: false },
    701, new AbortController().signal, { requestId: "cold-image-fixture", label: "Cold image fixture", brainId, beforeWire }))
      .rejects.toThrow(/load this brain.*no replacement worker/i);
    expect(start).not.toHaveBeenCalled();
    expect(beforeWire).not.toHaveBeenCalled();
    expect(pool.managedProcessIds).toEqual([]);
  } finally { start.mockRestore(); await pool.stop(); }
});

it("routes Connected Mini replay to additional native passes without resetting its manifest", async () => {
  const brainId = "joined-mini", manifestId = "one-image-manifest", reset = vi.fn();
  const ingestManifest = vi.fn(async (..._args: unknown[]) => ({ paused: false, coverage: { complete: true } }));
  const manager = new RuntimeJobManager({ repository: { readConnectedMiniForImageIngest: async () => ({ id: brainId }) },
    datasets: { reset }, ingestManifest } as unknown as BrainService, new EventEmitter() as EngineSupervisor);
  const first = await manager.wait(manager.startIngestion({ brainId, manifestId, policy: "encode", resume: true, epochs: 2 }).id);
  expect(first.state).toBe("complete");
  expect(ingestManifest.mock.calls[0]?.[6]).toBe(2);
  expect(ingestManifest.mock.calls[0]?.[7]).toBe(false);
  expect(ingestManifest.mock.calls[0]?.[10]).toBeUndefined();
  const resetJob = await manager.wait(manager.startIngestion({ brainId, manifestId, policy: "encode", resume: false, epochs: 1 }).id);
  expect(resetJob.state).toBe("complete");
  expect(reset).not.toHaveBeenCalled();
  expect(ingestManifest.mock.calls[1]?.[6]).toBe(1);
  expect(ingestManifest.mock.calls[1]?.[7]).toBe(false);
  expect(ingestManifest.mock.calls[1]?.[11]).toBe(true);
  const privateRefresh = await manager.wait(manager.startIngestion({ brainId, manifestId, policy: "encode", resume: true, epochs: 1 },
    undefined, true).id);
  expect(privateRefresh.state).toBe("complete");
  expect(ingestManifest.mock.calls[2]?.[10]).toEqual({ brainId, manifestId });
  expect(ingestManifest.mock.calls[2]?.[11]).toBeUndefined();
});
