import { EventEmitter } from "node:events";
import { createHash } from "node:crypto";
import { mkdtemp, realpath, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it, vi } from "vitest";
import { BrainService, RuntimeJobManager } from "../src/main/brainService";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import { acquireCrawlSourceLease } from "../src/main/crawlSourceLease";
import { DatasetManifestStore } from "../src/main/dataIngestion";
import type { DatasetEntryReceipt, DatasetManifest, DatasetManifestEntry, PluginTrainingFormatBinding, TrainingCoverage } from "../src/shared/types";

describe("crawl completion and policy recovery without a neural worker", () => {
  it("keeps Connected Mini web sources in host-only quarantine unless native Encode is selected", async () => {
    const service = Object.assign(Object.create(BrainService.prototype) as BrainService, {
      repository: { readConnectedMiniForImageIngest: vi.fn(async () => ({ id: "connected-fixture" })) }
    });
    const choose = (service as unknown as { connectedMiniWebPolicy(value: { quarantine?: boolean; policy?: "archive" | "encode" }): string })
      .connectedMiniWebPolicy.bind(service);
    expect(choose({})).toBe("archive");
    expect(choose({ quarantine: false, policy: "archive" })).toBe("archive");
    expect(choose({ quarantine: false, policy: "encode" })).toBe("encode");
    const request = { brainId: "connected-fixture", url: "deliberately not a URL", quarantine: false, policy: "pretrain" as const };
    await expect(service.ingestWeb(request)).rejects.toThrow(/choose Encode.*quarantine/i);
    await expect(service.crawlWeb(request)).rejects.toThrow(/choose Encode.*quarantine/i);
  });

  it("does not start the Connected Mini dataset writer in quarantine mode", async () => {
    const archive = vi.fn(async () => { throw new Error("fixture host archive boundary"); });
    const create = vi.fn();
    const service = Object.assign(Object.create(BrainService.prototype) as BrainService, {
      repository: { archiveConnectedMiniWebFile: archive }, datasets: { create }
    });
    const archiveLease = (service as unknown as {
      ingestConnectedMiniWebLease(...args: unknown[]): Promise<unknown>
    }).ingestConnectedMiniWebLease.bind(service);
    const source = new URL("https://example.invalid/fixture");
    await expect(archiveLease({ id: "fixture" }, source, { url: source.toString(), contentType: "text/plain" },
      "archive", undefined, "")).rejects.toThrow("fixture host archive boundary");
    expect(archive).toHaveBeenCalledOnce();
    expect(create).not.toHaveBeenCalled();
  });

  it("preserves the reviewed web parser in quarantine without executing it", async () => {
    const root = await mkdtemp(join(tmpdir(), "mini-web-parser-archive-"));
    try {
      const archive = vi.fn(async (..._args: unknown[]) => ({ brain: {}, source: {} }));
      const validateTrainingFormat = vi.fn(async () => undefined), acquireTrainingFormat = vi.fn();
      const service = Object.assign(Object.create(BrainService.prototype), {
        repository: { archiveConnectedMiniWebFile: archive },
        pluginTrainingFormats: { validateTrainingFormat, acquireTrainingFormat }
      }) as { ingestConnectedMiniWebLease(...args: unknown[]): Promise<unknown> };
      const url = new URL("https://example.invalid/custom.lesson");
      const parser = { binding: { pluginId: "web-parser" }, bindingSha256: "a".repeat(64),
        sourceName: url.pathname, inputMediaType: "application/lesson" };
      await service.ingestConnectedMiniWebLease({ id: "fixture" }, url,
        { url: url.toString(), contentType: parser.inputMediaType, path: join(root, "source"), metadataPath: join(root, "lease") },
        "archive", undefined, "", undefined, parser);
      expect(archive.mock.calls[0]?.[4]).toBe(parser.bindingSha256);
      expect(acquireTrainingFormat).not.toHaveBeenCalled();
    } finally { await rm(root, { recursive: true, force: true }); }
  });

  it("binds a reviewed web alias to the original leased URL, MIME, bytes and native dataset cursor", async () => {
    const root = await realpath(await mkdtemp(join(tmpdir(), "mini-web-parser-")));
    try {
      const brainId = "fixture", url = new URL("https://example.invalid/custom.lesson"), mime = "application/lesson";
      const digest = (value: string) => createHash("sha256").update(value).digest("hex");
      const binding: PluginTrainingFormatBinding = { pluginId: "web-parser", contentSha256: digest("package"), formatId: "lesson",
        parserFormat: "jsonl", catalogRevision: 1, instanceRevision: 1, inputMediaType: mime };
      const plan = { binding, bindingSha256: digest(["omni-plugin-parser-binding-v2", "web-parser", binding.contentSha256, "lesson", "jsonl", mime].join("\0")),
        sourceName: url.pathname, inputMediaType: mime };
      const raw = '{"text":"an original lesson"}\n', contentHash = digest(raw);
      const acquire = () => acquireCrawlSourceLease({ directory: join(root, "datasets", "web-cache"), url: url.toString(),
        kind: "text", contentType: mime, contentHash, extension: ".lesson", text: raw });
      const lease = await acquire();
      const datasets = new DatasetManifestStore(() => root, { resolvePluginTrainingFormat: async (_owner, name, observed, selection) => {
        expect([name, observed, selection]).toEqual([url.pathname, mime, {
          pluginId: binding.pluginId, contentSha256: binding.contentSha256, formatId: binding.formatId
        }]);
        return binding;
      } });
      const release = vi.fn(), authorize = vi.fn(async () => ({ signal: new AbortController().signal, release }));
      const returnedKeys: string[] = [];
      const service = Object.assign(Object.create(BrainService.prototype), {
        datasets, repository: { brainDirectory: () => root }, pluginTrainingFormats: { acquireTrainingFormat: authorize },
        ingestConnectedMiniFile: async (...args: unknown[]) => {
          const manifest = args[1] as DatasetManifest, entry = args[2] as DatasetManifestEntry;
          expect(entry).toMatchObject({ path: lease.path, pluginFormat: binding, parserSourceName: url.pathname,
            sourceMediaType: { source: "http-content-type", value: mime }, contentSha256: contentHash });
          expect(args[15]).toMatchObject({ parserBindingSha256: plan.bindingSha256, binding });
          const completedAt = "2030-01-02T03:04:05.000Z";
          const coverage: TrainingCoverage = { schemaVersion: 1, manifestId: manifest.id, discoveredFiles: 1, processedFiles: 1,
            rejectedFiles: 0, discoveredRecords: 1, processedRecords: 1, rejectedRecords: 0, discoveredBytes: lease.bytes,
            processedBytes: lease.bytes, shards: 1, modalityCounts: { json: 1 }, errors: [], complete: true, updatedAt: completedAt };
          const receipt: DatasetEntryReceipt = { schemaVersion: 1, manifestId: manifest.id, manifestHash: manifest.manifestHash,
            transactionKey: args[7] as string, entryIndex: 0, epoch: 0, contentHash, policy: "encode", outcome: "learned",
            sourceId: "a".repeat(64), sourceKind: "json", sourceBytes: lease.bytes, parserBindingSha256: plan.bindingSha256,
            learnedIdeas: 0, learnedConcepts: 0, learnedSynapses: 0, learnedParameterSteps: 1, parametersChanged: true, coverage, completedAt };
          if (args[9]) expect(args[9]).toEqual(receipt);
          else await (args[10] as (receipt: DatasetEntryReceipt) => Promise<void>)(receipt);
          returnedKeys.push(receipt.transactionKey);
          return { result: { source: { parsedAs: "json", parserBindingSha256: plan.bindingSha256 }, coverage }, receipt };
        }
      }) as { ingestConnectedMiniWebLease(...args: unknown[]): Promise<{ manifestId?: string; coverage: TrainingCoverage }> };
      const result = await service.ingestConnectedMiniWebLease({ id: brainId }, url, lease, "encode", undefined, "", undefined, plan);
      expect(result).toMatchObject({ source: { provenanceUrl: url.toString(), parserBindingSha256: plan.bindingSha256 } });
      expect((await datasets.progress(brainId, result.coverage.manifestId)).cursor.state).toBe("complete");
      const unchanged = await service.ingestConnectedMiniWebLease({ id: brainId }, url, await acquire(), "encode", undefined, "", undefined, plan);
      expect(unchanged.coverage.manifestId).toBe(result.coverage.manifestId);
      expect(new Set(returnedKeys).size).toBe(1);
      expect(authorize).toHaveBeenCalledOnce();
      expect(release).toHaveBeenCalledOnce();
    } finally { await rm(root, { recursive: true, force: true }); }
  });

  it.each([
    { stopped: true, coverage: { complete: false } },
    { stopped: true, coverage: { complete: true } },
    { stopped: false, coverage: { complete: false } },
    { stopped: false },
  ])("does not publish incomplete crawl output as complete: %j", async (output) => {
    const service = { crawlWeb: vi.fn(async () => output) } as unknown as BrainService;
    const manager = new RuntimeJobManager(service, new EventEmitter() as EngineSupervisor);
    const started = manager.startCrawl({ brainId: "fixture-brain", url: "https://example.com" });
    const terminal = await manager.wait(started.id);
    expect(terminal.state).toBe("failed");
    expect(terminal.progress).toBeLessThan(1);
    expect(terminal.output).toEqual(output);
    expect(terminal.error).toMatch(/coverage/i);
  });

  it("accepts a finished crawl only with explicit complete coverage", async () => {
    const service = {
      crawlWeb: vi.fn(async () => ({ stopped: false, coverage: { complete: true } })),
    } as unknown as BrainService;
    const manager = new RuntimeJobManager(service, new EventEmitter() as EngineSupervisor);
    const started = manager.startCrawl({ brainId: "fixture-brain", url: "https://example.com" });
    await expect(manager.wait(started.id)).resolves.toMatchObject({ state: "complete", progress: 1 });
  });

  it.each(["pretrain", "encode", "archive"] as const)(
    "resumes the exact persisted %s policy without converting it to encode",
    async (policy) => {
      const ingestManifest = vi.fn(async () => ({ paused: false, coverage: { complete: true } }));
      const service = {
        datasets: { progress: vi.fn(async () => ({ lastEntryReceipt: { policy } })) },
        ingestManifest,
      } as unknown as BrainService;
      const manager = new RuntimeJobManager(service, new EventEmitter() as EngineSupervisor);
      const started = await manager.resumeIngestion({ brainId: "fixture-brain", manifestId: "manifest-a" });
      await manager.wait(started.id);
      expect(ingestManifest.mock.calls[0]?.slice(0, 3)).toEqual(["fixture-brain", "manifest-a", policy]);
    },
  );

  it("does not guess a policy before the first committed entry", async () => {
    const ingestManifest = vi.fn();
    const service = {
      datasets: { progress: vi.fn(async () => ({})) },
      ingestManifest,
    } as unknown as BrainService;
    const manager = new RuntimeJobManager(service, new EventEmitter() as EngineSupervisor);
    await expect(manager.resumeIngestion({ brainId: "fixture-brain", manifestId: "manifest-a" }))
      .rejects.toThrow(/original ingestion policy/i);
    expect(ingestManifest).not.toHaveBeenCalled();
  });

  it("sends crawl cancellation to the exact worker request and waits for acknowledgement", async () => {
    let learnerSignal: AbortSignal | undefined;
    let learnerJobId: string | undefined;
    const crawlWeb = vi.fn(async (...args: unknown[]) => {
      learnerSignal = args[3] as AbortSignal;
      learnerJobId = args[4] as string;
      await new Promise<void>((resolve) => learnerSignal!.addEventListener("abort", () => resolve(), { once: true }));
      return { stopped: true, coverage: { complete: false } };
    });
    const service = {
      crawlWeb,
      repository: { brainDirectory: () => "/fixture/brain" },
    } as unknown as BrainService;
    const engine = new EventEmitter() as EngineSupervisor;
    const cancelRequest = vi.fn(async (requestId: string) => ({
      requestId, phase: "not-found" as const, acknowledged: true,
      workerTerminationAcknowledged: false,
    }));
    const request = vi.fn(async (_method: string, params: Record<string, unknown>) => ({
      jobId: params.jobId, cancelled: true, acknowledged: true,
    }));
    engine.cancelRequest = cancelRequest as EngineSupervisor["cancelRequest"];
    engine.request = request as EngineSupervisor["request"];
    const manager = new RuntimeJobManager(service, engine);
    const started = manager.startCrawl({ brainId: "fixture-brain", url: "https://example.com" });
    expect(learnerJobId).toBe(started.id);
    expect(learnerSignal?.aborted).toBe(false);
    const cancelled = await manager.cancel(started.id);
    expect(learnerSignal?.aborted).toBe(true);
    expect(cancelRequest).toHaveBeenCalledWith(started.id);
    expect(request.mock.calls[0]?.slice(0, 2)).toEqual([
      "cancel", expect.objectContaining({ jobId: started.id, kind: "crawl" }),
    ]);
    expect(cancelled.state).toBe("cancelled");
    expect(cancelled.progress).toBeLessThan(1);
  });
});
