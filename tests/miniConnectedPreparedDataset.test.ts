import { createHash } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it, vi } from "vitest";
import { BrainActivityLedger } from "../src/main/brainActivityLedger";
import { BrainService } from "../src/main/brainService";
import { PLUGIN_RUNTIME_PARSER_ABI, PLUGIN_WASM_PARSER_ABI, type PluginParserExecutionProvenance } from "../src/shared/plugins";
import type { DatasetEntryReceipt, DatasetManifestEntry, JournalEntry, TrainingSource } from "../src/shared/types";

const digest = (value: string) => createHash("sha256").update(value).digest("hex");
const brainId = "connected-mini";
const time = "2030-01-02T03:04:05.000Z";
const execution: PluginParserExecutionProvenance = {
  format: "omni-plugin-parser-execution", version: 1, pluginId: "example.lessons",
  packageSha256: "a".repeat(64), formatId: "lesson", moduleId: "parse", moduleSha256: "b".repeat(64),
  abi: PLUGIN_WASM_PARSER_ABI, sourceSha256: "c".repeat(64), sourceBytes: 13,
  outputSha256: "d".repeat(64), outputBytes: 58, outputRecords: 2, complete: true
};
const binding = {
  pluginId: execution.pluginId, contentSha256: execution.packageSha256, formatId: execution.formatId,
  parserFormat: "jsonl", catalogRevision: 1, instanceRevision: 1, executable: { kind: "wasm-stream", moduleId: execution.moduleId,
    moduleSha256: execution.moduleSha256, abi: PLUGIN_WASM_PARSER_ABI, outputFormat: "jsonl" }
} as const;
const bindingSha256 = digest(["omni-plugin-parser-binding-v2", "example.lessons", execution.packageSha256,
  "lesson", "jsonl", "wasm-stream", "parse", execution.moduleSha256, PLUGIN_WASM_PARSER_ABI, "jsonl"].join("\0"));
const stagedGeometry = { sourceBytes: 58, records: 2, windows: 3, normalizedBytes: 18,
  dialogueRecords: 1, dialoguePairs: 1, targetWindows: 1, targetTokens: 4 };
const source: TrainingSource = { id: "e".repeat(64), name: "course.lesson", kind: "json", bytes: 13,
  learnedIdeas: 0, learnedConcepts: 0, learnedSynapses: 0, learnedRecords: 2, learnedParameterSteps: 4,
  parametersChanged: true, policy: "encode", rawTextRetained: false, importedAt: time,
  contentHash: execution.sourceSha256, parserBindingSha256: bindingSha256, parserExecution: execution };
const journal: JournalEntry = { id: "f".repeat(64), kind: "learning", summary: "Learned from course.lesson.", createdAt: time };

function fixture(change: Partial<PluginParserExecutionProvenance> = {}) {
  const root = join(tmpdir(), brainId);
  const brain = { id: brainId, config: {} };
  const manifest = { id: "reviewed-plugin", brainId, manifestHash: digest("manifest"), discoveredFiles: 1 };
  const entry = { index: 0, path: join(root, source.name), relativePath: source.name, format: "jsonl",
    bytes: execution.sourceBytes, contentSha256: execution.sourceSha256, pluginFormat: binding } satisfies DatasetManifestEntry;
  const key = digest(["omni-dataset-entry-v1", manifest.id, "0", "0", entry.contentSha256, "encode"].join("\0"));
  const prepared = { path: join(root, "datasets", "plugin-parser", key + ".jsonl"), parserFormat: "jsonl",
    provenance: { ...execution, ...change }, cleanup: async () => undefined };
  const completed = vi.fn(async (_receipt: DatasetEntryReceipt) => undefined);
  const acquireTrainingFormat = vi.fn(async () => { throw new Error("A selected native commit does not need a new parser lease"); });
  const project = vi.fn(async (_owner: unknown, target: unknown,
    retain: (proof: unknown, value: TrainingSource, entry: JournalEntry) => Promise<unknown>) => {
    expect(target).toMatchObject({ kind: "json", sourceName: "course.lesson", sourceBytes: 13, path: entry.path,
      contentSha256: execution.sourceSha256, preparedPlugin: { parserBindingSha256: bindingSha256, parserExecution: execution } });
    return { brain, source, retained: await retain({ jsonl: stagedGeometry, createdAt: time }, source, journal) };
  });
  const instance = Object.assign(Object.create(BrainService.prototype), {
    repository: { readConnectedMiniForImageIngest: async () => brain, brainDirectory: () => root, projectConnectedMiniFileIngest: project },
    pluginTrainingFormats: { acquireTrainingFormat }
  }) as { ingestOnePathUnlocked(...args: unknown[]): Promise<unknown>; ingestOnePath(...args: unknown[]): Promise<unknown> };
  return { project, completed, acquireTrainingFormat, call: () => instance.ingestOnePathUnlocked(brainId, manifest, entry, "encode", 0,
    false, "", key, undefined, undefined, completed, () => undefined, prepared), recover: (receipt: DatasetEntryReceipt) =>
    instance.ingestOnePath(brainId, manifest, entry, "encode", 0, false, "", key, undefined, receipt, completed, () => undefined) };
}

it("adopts a selected parser-prepared native receipt as the original source with its reviewed execution", async () => {
  const { call, completed } = fixture();
  await expect(call()).resolves.toMatchObject({ receipt: {
    sourceBytes: 13, contentHash: execution.sourceSha256, parserBindingSha256: bindingSha256,
    parserExecution: execution, learnedParameterSteps: 4, coverage: { processedRecords: 2, processedBytes: 13 }
  } });
  expect(completed).toHaveBeenCalledTimes(1);
});

it("does not project a plugin output whose original or reviewed module identity was substituted", async () => {
  for (const change of [{ sourceSha256: digest("different source") }, { moduleSha256: digest("different module") }, { outputRecords: 0 }]) {
    const { call, project, completed } = fixture(change);
    await expect(call()).rejects.toThrow(/prepared.*(JSONL|JSON Lines|provenance)/i);
    expect(project).not.toHaveBeenCalled();
    expect(completed).not.toHaveBeenCalled();
  }
});

it("settles a saved parser-bound receipt without reopening removed source files or restarting the parser", async () => {
  const { call, recover, completed, acquireTrainingFormat } = fixture();
  await call();
  const receipt = completed.mock.calls[0]?.[0];
  if (!receipt) throw new Error("Fixture did not produce a selected receipt.");
  await expect(recover(receipt)).resolves.toMatchObject({ receipt });
  expect(acquireTrainingFormat).not.toHaveBeenCalled();
  expect(completed).toHaveBeenCalledTimes(1);
});

it("atomically keeps original parser-bound source metadata and counts updates from the exact staged geometry", async () => {
  const root = await mkdtemp(join(tmpdir(), "mini-plugin-activity-"));
  try {
    const ledger = await BrainActivityLedger.open(root, brainId);
    try {
      const commit = (value: TrainingSource, geometry = stagedGeometry) =>
        ledger.commitConnectedMiniJsonlIngest(value, journal, geometry, () => undefined);
      expect(() => commit(source, { ...stagedGeometry, sourceBytes: execution.sourceBytes })).toThrow(/JSON Lines/i);
      expect(() => commit({ ...source, parserExecution: { ...execution, outputRecords: 3 } })).toThrow(/JSON Lines/i);
      expect(ledger.getSummary()).toMatchObject({ journalCount: 0, trainingSourceCount: 0 });
      expect(commit(source)).toMatchObject({ journalCount: 1, trainingSourceCount: 1, trainingSourceBytes: 13, learnedRecords: 2, learnedParameterSteps: 4 });
      expect(ledger.trainingSourceById(source.id)).toMatchObject(source);
    } finally { ledger.close(); }
  } finally { await rm(root, { recursive: true, force: true }); }
});

it("adopts a reviewed built-in document alias without inventing a transformed output", async () => {
  const { executable: _module, ...aliasBinding } = binding;
  const aliasHash = digest(["omni-plugin-parser-binding-v1", aliasBinding.pluginId, aliasBinding.contentSha256,
    aliasBinding.formatId, "jsonl"].join("\0"));
  const root = join(tmpdir(), brainId);
  const brain = { id: brainId, config: {} };
  const manifest = { id: "reviewed-alias", brainId, manifestHash: digest("manifest"), discoveredFiles: 1 };
  const aliasSource: TrainingSource = { ...source, bytes: 58, parserBindingSha256: aliasHash, parserExecution: undefined };
  const entry = { index: 0, path: join(root, aliasSource.name), relativePath: aliasSource.name, format: "jsonl",
    bytes: aliasSource.bytes, contentSha256: execution.sourceSha256, pluginFormat: aliasBinding } satisfies DatasetManifestEntry;
  const transaction = digest(["omni-dataset-entry-v1", manifest.id, "0", "0", entry.contentSha256, "encode"].join("\0"));
  const parserAlias = { parserBindingSha256: aliasHash, binding: aliasBinding };
  const instance = Object.assign(Object.create(BrainService.prototype), {
    repository: { readConnectedMiniForImageIngest: async () => brain, brainDirectory: () => root,
      projectConnectedMiniFileIngest: async (_owner: unknown, target: unknown,
        retain: (proof: unknown, value: TrainingSource, entry: JournalEntry) => Promise<unknown>) => {
        expect(target).toMatchObject({ kind: "json", path: entry.path, sourceName: aliasSource.name, parserAlias });
        return { brain, source: aliasSource, retained: await retain({ jsonl: stagedGeometry, parserAlias, createdAt: time }, aliasSource, journal) };
      } }
  }) as { ingestOnePathUnlocked(...args: unknown[]): Promise<unknown> };
  const result = await instance.ingestOnePathUnlocked(brainId, manifest, entry, "encode", 0, false, "", transaction,
    undefined, undefined, async () => undefined, () => undefined, undefined);
  expect(result).toMatchObject({ receipt: { parserBindingSha256: aliasHash, contentHash: entry.contentSha256,
    coverage: { processedBytes: 58, processedRecords: 2 } } });
  expect((result as { receipt: DatasetEntryReceipt }).receipt.parserExecution).toBeUndefined();
});

it("adopts an audio MIME alias as the original named source while retaining its stock codec profile", async () => {
  const { executable: _module, ...base } = binding;
  const aliasBinding = { ...base, parserFormat: "audio", inputMediaType: "audio/flac" } as const;
  const aliasHash = digest(["omni-plugin-parser-binding-v2", aliasBinding.pluginId, aliasBinding.contentSha256,
    aliasBinding.formatId, "audio", "audio/flac"].join("\0"));
  const root = join(tmpdir(), brainId), brain = { id: brainId, config: {} };
  const manifest = { id: "reviewed-audio-alias", brainId, manifestHash: digest("manifest"), discoveredFiles: 1 };
  const item: TrainingSource = { ...source, name: "sound.lesson", kind: "audio", parserBindingSha256: aliasHash, parserExecution: undefined,
    learnedRecords: 1, learnedParameterSteps: 1 };
  const entry = { index: 0, path: join(root, item.name), relativePath: item.name, format: "audio",
    bytes: item.bytes, contentSha256: execution.sourceSha256, pluginFormat: aliasBinding,
    sourceMediaType: { value: "audio/flac", source: "file-signature" } } satisfies DatasetManifestEntry;
  const transaction = digest(["omni-dataset-entry-v1", manifest.id, "0", "0", entry.contentSha256, "encode"].join("\0"));
  const parserAlias = { parserBindingSha256: aliasHash, binding: aliasBinding };
  const target = vi.fn(async (_owner: unknown, selected: unknown,
    retain: (proof: unknown, value: TrainingSource, entry: JournalEntry) => Promise<unknown>) => {
    expect(selected).toMatchObject({ kind: "audio", path: entry.path, sourceName: item.name, parserAlias });
    return { brain, source: item, retained: await retain({ preparedPlugin: undefined,
      audio: { windows: 1 }, parserAlias, createdAt: time }, item, journal) };
  });
  const instance = Object.assign(Object.create(BrainService.prototype), { repository: { readConnectedMiniForImageIngest: async () => brain,
    projectConnectedMiniFileIngest: target } }) as { ingestOnePathUnlocked(...args: unknown[]): Promise<unknown> };
  await expect(instance.ingestOnePathUnlocked(brainId, manifest, entry, "encode", 0, false, "", transaction,
    undefined, undefined, async () => undefined, () => undefined, undefined)).resolves.toMatchObject({
    receipt: { parserBindingSha256: aliasHash, sourceKind: "audio", learnedParameterSteps: 1 }
  });
});

it("records an exact zero-asset parser traversal as host activity without sending neural work", async () => {
  const root = await mkdtemp(join(tmpdir(), "mini-no-assets-"));
  try {
    const ledger = await BrainActivityLedger.open(root, brainId);
    try {
      const mediaProvenance = { ...execution, abi: PLUGIN_RUNTIME_PARSER_ABI, outputKind: "media-assets" as const,
        outputAssets: 0 as const, outputBytes: 0, outputRecords: 0, outputSha256: digest(""), assetManifestSha256: digest("[]"),
        outputModalityCounts: { image: 0, audio: 0, video: 0 } };
      const mediaBinding = { ...binding, parserFormat: "archive", executable: { ...binding.executable, kind: "runtime-stream",
        abi: PLUGIN_RUNTIME_PARSER_ABI, outputFormat: "media-assets", outputMediaTypes: ["image/png" as const] } } as const;
      const contentHash = execution.sourceSha256;
      const entry = { index: 0, path: join(root, "media.orig"), relativePath: "media.orig", format: "archive",
        bytes: execution.sourceBytes, contentSha256: contentHash, pluginFormat: { ...mediaBinding,
          executable: { ...mediaBinding.executable, outputMediaTypes: [...mediaBinding.executable.outputMediaTypes] } } } satisfies DatasetManifestEntry;
      const manifest = { id: "media-lessons", brainId, manifestHash: digest("manifest"), discoveredFiles: 1 };
      const key = digest(["omni-dataset-entry-v1", manifest.id, "0", "0", contentHash, "encode"].join("\0"));
      const brain = { id: brainId, config: {} };
      const commit = async (_owner: unknown, item: TrainingSource, note: JournalEntry, _authorize: unknown,
        _signal: unknown, recovery: boolean) => ({
        brain: { ...brain, activity: ledger.commitConnectedMiniParserNoAssets(item, note, () => undefined, recovery) },
        source: item
      });
      const instance = Object.assign(Object.create(BrainService.prototype), {
        repository: { readConnectedMiniForImageIngest: async () => brain, brainDirectory: () => root,
          trainingSourceById: async (_brainId: string, sourceId: string) => ledger.trainingSourceById(sourceId),
          projectConnectedMiniParserNoAssets: commit }
      }) as { ingestOnePathUnlocked(...args: unknown[]): Promise<unknown>; ingestOnePath(...args: unknown[]): Promise<unknown> };
      const completed = vi.fn(async (_receipt: DatasetEntryReceipt) => undefined);
      const prepare = (changed: Partial<typeof mediaProvenance> = {}) => ({ state: "no-assets", parserFormat: "archive",
        provenance: { ...mediaProvenance, ...changed }, cleanup: async () => undefined });
      const call = (prepared = prepare()) => instance.ingestOnePathUnlocked(brainId, manifest, entry, "encode", 0,
        false, "", key, undefined, undefined, completed, () => undefined, prepared);
      await expect(call(prepare({ outputRecords: 1 }))).rejects.toThrow(/exact.*(empty|no.assets)|zero.asset/i);
      expect(ledger.getSummary()).toMatchObject({ trainingSourceCount: 0, journalCount: 0 });
      const result = await call();
      const receipt = completed.mock.calls[0]?.[0];
      if (!receipt) throw new Error("Fixture did not produce its exact host completion.");
      expect(result).toMatchObject({ receipt: { outcome: "no-assets", parserExecution: mediaProvenance, learnedParameterSteps: 0, parametersChanged: false,
        coverage: { complete: true, processedFiles: 1, processedRecords: 0, processedBytes: 13, rejectedRecords: 0 } } });
      await expect(instance.ingestOnePath(brainId, manifest, entry, "encode", 0, false, "", key, undefined,
        receipt, completed, () => undefined)).resolves.toMatchObject({ receipt });
      expect(completed).toHaveBeenCalledTimes(1);
      expect(ledger.getSummary()).toMatchObject({ trainingSourceCount: 1, journalCount: 1, learnedParameterSteps: 0, parametersChangedSources: 0 });
    } finally { ledger.close(); }
  } finally { await rm(root, { recursive: true, force: true }); }
});

it("projects one verified nonempty media archive receipt without double-counting member learning", async () => {
  const root = await mkdtemp(join(tmpdir(), "mini-parser-media-"));
  try {
    const ledger = await BrainActivityLedger.open(root, brainId);
    try {
      const mediaExecution: PluginParserExecutionProvenance = { ...execution, abi: PLUGIN_RUNTIME_PARSER_ABI,
        outputKind: "media-assets", outputAssets: 1, outputRecords: 1, outputBytes: 139, assetManifestSha256: digest(
          JSON.stringify([{ assetId: "picture", bytes: 21, kind: "image", memberName: "media/00000000.png",
            mimeType: "image/png", ordinal: 0, sha256: "a".repeat(64) }])),
        outputModalityCounts: { image: 1, audio: 0, video: 0 } };
      const outputMediaTypes = ["image/png" as const];
      const assets = [{ ordinal: 0, assetId: "picture", kind: "image", mimeType: "image/png", memberName: "media/00000000.png",
        bytes: 21, sha256: "a".repeat(64) }];
      const mediaBinding: NonNullable<DatasetManifestEntry["pluginFormat"]> = { ...binding, parserFormat: "archive",
        executable: { ...binding.executable, kind: "runtime-stream", abi: PLUGIN_RUNTIME_PARSER_ABI, outputFormat: "media-assets", outputMediaTypes } };
      const hash = digest(["omni-plugin-parser-binding-v4", binding.pluginId, binding.contentSha256, binding.formatId, "archive", "runtime-stream",
        binding.executable.moduleId, binding.executable.moduleSha256, PLUGIN_RUNTIME_PARSER_ABI, "media-assets", "image/png"].join("\0"));
      const entry = { path: join(root, "course.orig"), relativePath: "course.orig", format: "archive", index: 0,
        bytes: 13, contentSha256: execution.sourceSha256, pluginFormat: mediaBinding } satisfies DatasetManifestEntry;
      const manifest = { id: "archive-dir", brainId, discoveredFiles: 1, manifestHash: digest("media-manifest") };
      const key = digest(["omni-dataset-entry-v1", manifest.id, "0", "0", entry.contentSha256, "encode"].join("\0"));
      const id = digest([brainId, key, "plugin-media-archive-v1"].join("\0"));
      const brain = { id: brainId, config: {} };
      const ready = { parserFormat: "archive", path: join(root, "datasets", "plugin-runtime-media", key, "media-assets.zip"),
        provenance: mediaExecution, mediaAssets: assets, cleanup: async () => undefined };
      const projection = async (_brain: unknown, target: unknown,
        retain: (proof: unknown, source: TrainingSource, journal: JournalEntry) => Promise<unknown>) => {
        expect(target).toMatchObject({ path: entry.path, originalBytes: 13, transactionKey: key, contentSha256: entry.contentSha256,
          preparedMedia: { parserBindingSha256: hash, parserExecution: mediaExecution, outputMediaTypes } });
        const measured: TrainingSource = { ...source, id, path: entry.path, kind: "archive", name: "course.orig",
          learnedRecords: 1, learnedParameterSteps: 1, parserBindingSha256: hash, parserExecution: mediaExecution };
        const note = { ...journal, id: digest(`${id}\0plugin-media-host-journal-v1`) };
        const retained = await retain({ id, createdAt: time, receipt: { records: 1, parameterSteps: 1 } }, measured, note);
        return { brain: { ...brain, activity: ledger.commitConnectedMiniParserMedia(measured, note, () => undefined) }, source: measured, retained };
      };
      const service = Object.assign(Object.create(BrainService.prototype), {
        repository: { readConnectedMiniForImageIngest: async () => brain, brainDirectory: () => root, projectConnectedMiniParserMedia: projection }
      }) as { ingestOnePathUnlocked(...args: unknown[]): Promise<unknown> };
      const result = await service.ingestOnePathUnlocked(brainId, manifest, entry, "encode", 0, false, "", key,
        undefined, undefined, async () => undefined, () => undefined, ready);
      expect(result).toMatchObject({ result: { brain: { activity: { trainingSourceCount: 1, journalCount: 1, learnedParameterSteps: 1 } } }, receipt: {
        outcome: "learned", sourceBytes: 13, parserExecution: mediaExecution, parametersChanged: true, learnedParameterSteps: 1,
        coverage: { processedBytes: 13, processedRecords: 1, modalityCounts: { image: 1, audio: 0, video: 0 } }
      } });
    } finally { ledger.close(); }
  } finally { await rm(root, { recursive: true, force: true }); }
});
