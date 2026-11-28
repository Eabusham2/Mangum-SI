import { expect, it } from "vitest";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { BrainActivityLedger } from "../src/main/brainActivityLedger";
import { EngineSupervisorPool } from "../src/main/engineSupervisorPool";
import * as fileEncode from "../src/main/miniConnectedFileEncode";
import type { JournalEntry, TrainingSource } from "../src/shared/types";

it("requires a text receipt to bind the original byte extent and complete native counters", () => {
  const native = { sourceBytes: 97, records: 2, windows: 3 };
  const validate = fileEncode.checkedConnectedMiniTextCoverage;
  expect(validate(native, 97)).toEqual(native);
  for (const changed of [{ sourceBytes: 99 }, { records: 0 }, { records: 98 }, { records: "2" },
    { windows: 1 }, { windows: 2.5 }, { windows: 102 }, { windows: Infinity }]) {
    expect(() => validate({ ...native, ...changed }, 97)).toThrow(/text.*coverage|source.*extent/i);
  }
  expect(() => validate(native, Number.MAX_SAFE_INTEGER + 1)).toThrow(/source.*extent/i);
});

it("binds CSV receipt work to parsed row bytes without treating them as physical file bytes", () => {
  const csv = { sourceBytes: 9, normalizedBytes: 14, records: 2, windows: 16 };
  const validate = fileEncode.checkedConnectedMiniCsvCoverage;
  expect(validate(csv, 9)).toEqual(csv);
  for (const changed of [
    { sourceBytes: 14 }, { normalizedBytes: 3 }, { normalizedBytes: 89 },
    { records: 10 }, { windows: 19 }, { windows: 1 }, { normalizedBytes: 14.5 },
  ]) expect(() => validate({ ...csv, ...changed }, 9)).toThrow(/CSV.*coverage|source.*extent/i);
});

it("keeps JSONL masked assistant coverage separate from reading optimizer work", () => {
  const measured = { sourceBytes: 115, normalizedBytes: 34, records: 2, windows: 3,
    dialogueRecords: 1, dialoguePairs: 2, targetWindows: 4, targetTokens: 9 };
  expect(fileEncode.checkedConnectedMiniJsonlCoverage(measured, 115)).toEqual(measured);
  for (const broken of [{ sourceBytes: 114 }, { windows: 1 }, { normalizedBytes: 0 }, { records: 0 },
    { dialogueRecords: 3 }, { dialoguePairs: 0 }, { targetWindows: 1 }, { targetTokens: 3 }, { targetTokens: 120 },
    { targetWindows: 2.5 }, { targetTokens: -1 }])
    expect(() => fileEncode.checkedConnectedMiniJsonlCoverage({ ...measured, ...broken }, 115)).toThrow(/JSON Lines/);
  expect(fileEncode.isConnectedMiniJsonlName("lesson.NDJSON")).toBe(true);
  expect(fileEncode.isConnectedMiniJsonlName("lesson.json")).toBe(false);
});

it("prices Parquet coverage from decoded rows rather than its compressed byte extent", () => {
  const coverage = { sourceBytes: 596, normalizedBytes: 2985, records: 995, windows: 1000,
    dialogueRecords: 1, dialoguePairs: 2, targetWindows: 4, targetTokens: 9 };
  expect(fileEncode.checkedConnectedMiniParquetCoverage(coverage, 596)).toEqual(coverage);
  // Same claimed numbers would be impossible for a line-delimited source.
  expect(() => fileEncode.checkedConnectedMiniJsonlCoverage(coverage, 596)).toThrow(/JSON Lines/);
  for (const broken of [{ sourceBytes: 595 }, { records: 0 }, { records: 3000 }, { windows: 994 },
    { dialogueRecords: 996 }, { targetWindows: 1 }, { targetTokens: 3 }, { targetTokens: Infinity }])
    expect(() => fileEncode.checkedConnectedMiniParquetCoverage({ ...coverage, ...broken }, 596)).toThrow(/Parquet/);
});

it("does not start or replace a Worker to Encode text for an unloaded Mini", async () => {
  const pool = new EngineSupervisorPool({ appPath: process.cwd() });
  try {
    const brainId = "cold-mini-text", hash = "e".repeat(64);
    let dispatched = false;
    await expect(pool.ingestLoadedConnectedMiniText({ brainId, storagePath: join(tmpdir(), brainId), path: join(tmpdir(), "source.md"),
      name: "source.md", jobId: "", kind: "text", policy: "encode", contentHash: hash, transactionKey: hash, idempotencyKey: hash,
      manifestId: "text-fixture", manifestHash: hash, entryIndex: 0, epoch: 0, allowReplay: false, committedSqliteSnapshot: false },
    701, new AbortController().signal, { brainId, requestId: "cold-text-proof", label: "Cold text test",
      beforeWire: async () => { dispatched = true; return () => undefined; } })).rejects.toThrow(/load this brain.*no replacement worker/i);
    expect(dispatched).toBe(false);
    expect(pool.managedProcessIds).toEqual([]);
  } finally { await pool.stop(); }
});

it("projects exact multi-record text counts and the learning journal as a single host operation", async () => {
  const directory = await mkdtemp(join(tmpdir(), "mini-text-activity-"));
  try {
    const ledger = await BrainActivityLedger.open(directory, "mini-text-owner");
    try {
      const time = "2030-01-02T03:04:05.000Z";
      const source: TrainingSource = { id: "a".repeat(64), name: "lesson.txt", kind: "text", bytes: 97,
        learnedIdeas: 0, learnedConcepts: 0, learnedSynapses: 0, learnedRecords: 2, learnedParameterSteps: 3,
        parametersChanged: true, policy: "encode", rawTextRetained: false, importedAt: time, contentHash: "b".repeat(64) };
      const journal: JournalEntry = { id: "c".repeat(64), kind: "learning", createdAt: time, summary: "Learned from lesson.txt." };
      let checks = 0;
      expect(() => ledger.commitConnectedMiniTextIngest(source, journal, () => {
        if (++checks === 2) throw new Error("selected text receipt changed");
      })).toThrow("selected text receipt changed");
      expect(ledger.getSummary()).toMatchObject({ trainingSourceCount: 0, journalCount: 0 });
      const committed = ledger.commitConnectedMiniTextIngest(source, journal, () => undefined);
      expect(committed).toMatchObject({ trainingSourceCount: 1, journalCount: 1, learnedRecords: 2, learnedParameterSteps: 3 });
      expect(ledger.commitConnectedMiniTextIngest(source, journal, () => undefined)).toEqual(committed);
      expect(() => ledger.commitConnectedMiniTextIngest({ ...source, learnedParameterSteps: 2 }, journal, () => undefined)).toThrow(/conflict/i);
      expect(() => ledger.commitConnectedMiniTextIngest({ ...source, rawTextRetained: true }, journal, () => undefined)).toThrow();
    } finally { ledger.close(); }
  } finally { await rm(directory, { recursive: true, force: true }); }
});

it("atomically projects CSV rows as CSV rather than plain text or media", async () => {
  const directory = await mkdtemp(join(tmpdir(), "mini-csv-activity-"));
  try {
    const ledger = await BrainActivityLedger.open(directory, "mini-csv-owner");
    try {
      const time = "2030-01-02T03:04:05.000Z";
      const source: TrainingSource = { id: "a".repeat(64), name: "lesson.csv", kind: "csv", bytes: 9,
        learnedIdeas: 0, learnedConcepts: 0, learnedSynapses: 0, learnedRecords: 2, learnedParameterSteps: 16,
        parametersChanged: true, policy: "encode", rawTextRetained: false, importedAt: time, contentHash: "b".repeat(64) };
      const journal: JournalEntry = { id: "c".repeat(64), kind: "learning", createdAt: time, summary: "Learned from lesson.csv." };
      const commit = (candidate: TrainingSource) => ledger.commitConnectedMiniCsvIngest(candidate, journal, 14, () => undefined);
      expect(() => commit({ ...source, kind: "text" })).toThrow(/exact encoded CSV/i);
      expect(ledger.getSummary()).toMatchObject({ trainingSourceCount: 0, journalCount: 0 });
      const saved = commit(source);
      expect(saved).toMatchObject({ trainingSourceCount: 1, journalCount: 1, learnedRecords: 2, learnedParameterSteps: 16 });
      expect(commit(source)).toEqual(saved);
    } finally { ledger.close(); }
  } finally { await rm(directory, { recursive: true, force: true }); }
});

it("atomically projects an exact JSONL reading and supervised dialogue total", async () => {
  const directory = await mkdtemp(join(tmpdir(), "mini-jsonl-activity-"));
  try {
    const ledger = await BrainActivityLedger.open(directory, "mini-jsonl-owner");
    try {
      const time = "2030-01-02T03:04:05.000Z";
      const source: TrainingSource = { id: "a".repeat(64), name: "lesson.ndjson", kind: "json", bytes: 115,
        learnedIdeas: 0, learnedConcepts: 0, learnedSynapses: 0, learnedRecords: 2, learnedParameterSteps: 5,
        parametersChanged: true, policy: "encode", rawTextRetained: false, importedAt: time, contentHash: "b".repeat(64) };
      const journal: JournalEntry = { id: "c".repeat(64), kind: "learning", createdAt: time, summary: "Learned from lesson.ndjson." };
      const coverage = { sourceBytes: 115, normalizedBytes: 34, records: 2, windows: 3,
        dialogueRecords: 1, dialoguePairs: 2, targetWindows: 4, targetTokens: 9 };
      expect(() => ledger.commitConnectedMiniJsonlIngest({ ...source, learnedParameterSteps: 7 }, journal, coverage, () => undefined))
        .toThrow(/JSON Lines.*updates/);
      expect(ledger.getSummary()).toMatchObject({ trainingSourceCount: 0, journalCount: 0 });
      const commit = () => ledger.commitConnectedMiniJsonlIngest(source, journal, coverage, () => undefined);
      const once = commit();
      expect(once).toMatchObject({ trainingSourceCount: 1, journalCount: 1, learnedRecords: 2, learnedParameterSteps: 5 });
      expect(commit()).toEqual(once);
    } finally { ledger.close(); }
  } finally { await rm(directory, { recursive: true, force: true }); }
});

it("does not project Parquet activity with missing or double-counted optimizer steps", async () => {
  const directory = await mkdtemp(join(tmpdir(), "mini-parquet-activity-"));
  try {
    const ledger = await BrainActivityLedger.open(directory, "mini-parquet-owner");
    try {
      const time = "2030-01-02T03:04:05.000Z";
      const source: TrainingSource = { id: "d".repeat(64), name: "lesson.parquet", kind: "parquet", bytes: 896,
        learnedIdeas: 0, learnedConcepts: 0, learnedSynapses: 0, learnedRecords: 2, learnedParameterSteps: 4,
        parametersChanged: true, policy: "encode", rawTextRetained: false, importedAt: time, contentHash: "b".repeat(64) };
      const journal: JournalEntry = { id: "e".repeat(64), kind: "learning", createdAt: time, summary: "Learned from lesson.parquet." };
      const coverage = { sourceBytes: 896, normalizedBytes: 48, records: 2, windows: 2,
        dialogueRecords: 1, dialoguePairs: 2, targetWindows: 4, targetTokens: 9 };
      for (const learnedParameterSteps of [2, 6])
        expect(() => ledger.commitConnectedMiniParquetIngest({ ...source, learnedParameterSteps }, journal, coverage, () => undefined))
          .toThrow(/Parquet.*updates/);
      expect(ledger.getSummary()).toMatchObject({ trainingSourceCount: 0, journalCount: 0 });
      const commit = () => ledger.commitConnectedMiniParquetIngest(source, journal, coverage, () => undefined);
      const once = commit();
      expect(once).toMatchObject({ trainingSourceCount: 1, journalCount: 1, learnedRecords: 2, learnedParameterSteps: 4 });
      expect(commit()).toEqual(once);
    } finally { ledger.close(); }
  } finally { await rm(directory, { recursive: true, force: true }); }
});
