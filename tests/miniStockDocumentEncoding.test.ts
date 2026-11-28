import { createHash } from "node:crypto";
import { mkdtemp, readFile, realpath, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { describe, expect, it } from "vitest";
import { BrainActivityLedger } from "../src/main/brainActivityLedger";
import { DatasetManifestStore } from "../src/main/dataIngestion";
import * as documents from "../src/main/miniConnectedFileEncode";
import type { JournalEntry, TrainingSource } from "../src/shared/types";

describe("stock Connected Mini document Encode", () => {
  it("gives Arrow's original IPC suffixes a distinct native receipt and trace", () => {
    expect(documents).toHaveProperty("isConnectedMiniArrowName");
    expect(["lesson.arrow", "lesson.FEATHER", "lesson.ipc", "lesson.parquet"].map(name => documents.isConnectedMiniArrowName(name)))
      .toEqual([true, true, true, false]);
    expect(documents.connectedMiniFileProfile("arrow", "lesson.ipc")).toMatchObject({
      nativeFormat: "omni-mini-connected-file-arrow", payload: "arrowIngestion", traceSuffix: "arrow-ipc-rows-v1",
      traceKind: "connected-mini-file-arrow-ingestion", hostJournalSuffix: "main-arrow-ipc-journal-v1"
    });
    expect(documents.connectedMiniAliasKind("arrow")).toBe("arrow");
  });

  it("permits admitted compression without confusing Arrow coverage with broken source or target counts", () => {
    expect(documents).toHaveProperty("checkedConnectedMiniArrowCoverage");
    const coverage = { sourceBytes: 128, normalizedBytes: 50_000, records: 4, windows: 21,
      dialogueRecords: 1, dialoguePairs: 1, targetWindows: 1, targetTokens: 14 };
    expect(documents.checkedConnectedMiniArrowCoverage(coverage, 128)).toEqual(coverage);
    expect(() => documents.checkedConnectedMiniArrowCoverage(coverage, 129)).toThrow(/Arrow.*inexact/);
    expect(() => documents.checkedConnectedMiniArrowCoverage({ ...coverage, dialoguePairs: 0 }, 128)).toThrow(/Arrow.*inexact/);
  });

  it("validates PDF's original extent, complete nonempty pages, and distinct native receipt", () => {
    expect(documents).toHaveProperty("checkedConnectedMiniPdfCoverage");
    const coverage = { sourceBytes: 853, normalizedBytes: 21, records: 2, windows: 2 };
    expect(documents.checkedConnectedMiniPdfCoverage(coverage, 853)).toEqual(coverage);
    expect(() => documents.checkedConnectedMiniPdfCoverage({ ...coverage, normalizedBytes: 1 }, 853)).toThrow(/PDF.*inexact/);
    expect(() => documents.checkedConnectedMiniPdfCoverage(coverage, 852)).toThrow(/PDF.*inexact/);
    expect(documents.connectedMiniFileProfile("pdf", "lesson.pdf")).toMatchObject({
      nativeFormat: "omni-mini-connected-file-pdf", traceSuffix: "pdf-text-pages-v1", payload: "pdfIngestion"
    });
  });

  it("gives standalone SQLite an exact native receipt without a Parquet or legacy snapshot alias", () => {
    expect(documents).toHaveProperty("checkedConnectedMiniSqliteCoverage");
    expect(documents.connectedMiniFileProfile("sqlite", "lesson.db")).toMatchObject({
      nativeFormat: "omni-mini-connected-file-sqlite", traceSuffix: "sqlite-inline-rows-v1", payload: "sqliteIngestion"
    });
    const coverage = { sourceBytes: 8192, normalizedBytes: 11, records: 2, windows: 2 };
    expect(documents.checkedConnectedMiniSqliteCoverage(coverage, 8192)).toEqual(coverage);
    expect(() => documents.checkedConnectedMiniSqliteCoverage(coverage, 8193)).toThrow(/SQLite.*inexact/);
  });

  it("keeps the standalone SQLite original, but does not change the default snapshot manifest", async () => {
    const root = await realpath(await mkdtemp(join(tmpdir(), "mini-original-sqlite-")));
    try {
      const path = join(root, "lesson.sqlite3"), db = new DatabaseSync(path);
      try { db.exec("CREATE TABLE entries(text TEXT); INSERT INTO entries VALUES ('one original row')"); }
      finally { db.close(); }
      const original = await readFile(path), sha = createHash("sha256").update(original).digest("hex");
      const store = new DatasetManifestStore(id => join(root, id), { preserveOriginalSqlite: async id => id === "mini" });
      const mini = await store.create("mini", [path]), basic = await store.create("basic", [path]);
      const selected = (await store.entries("mini", mini.id).next()).value;
      const snapshot = (await store.entries("basic", basic.id).next()).value;
      expect(selected).toMatchObject({ format: "sqlite", path, bytes: original.length, contentSha256: sha });
      expect(selected).not.toHaveProperty("snapshotKind");
      expect(snapshot).toMatchObject({ format: "sqlite", sourcePath: path, snapshotKind: "sqlite" });
      expect(snapshot?.path).not.toBe(path);
      expect(documents).toHaveProperty("isOwnedConnectedMiniSqliteSnapshot");
      expect(documents.isOwnedConnectedMiniSqliteSnapshot(join(root, "basic"), basic.id, snapshot!.path, snapshot!.contentSha256!)).toBe(true);
      expect(documents.isOwnedConnectedMiniSqliteSnapshot(join(root, "basic"), basic.id, path, sha)).toBe(false);
      expect(documents.isOwnedConnectedMiniSqliteSnapshot(join(root, "basic"), basic.id, snapshot!.path, "0".repeat(64))).toBe(false);
    } finally { await rm(root, { recursive: true, force: true }); }
  });

  it("persists each stock document as its own one-time host source and rejects changed coverage", async () => {
    const root = await realpath(await mkdtemp(join(tmpdir(), "mini-stock-ledger-")));
    const ledger = await BrainActivityLedger.open(root, "mini");
    try {
      const createdAt = "2026-11-27T09:13:00.000Z", coverage = { sourceBytes: 8192, normalizedBytes: 21, records: 2, windows: 2 };
      for (const [index, name, kind] of [[0, "lesson.ipc", "arrow"], [1, "lesson.pdf", "pdf"], [2, "lesson.db", "sqlite"]] as const) {
        const sourceId = String(index + 1).repeat(64), fileHash = String(index + 6).repeat(64);
        const source: TrainingSource = { id: sourceId, name, path: join(root, name), kind, bytes: coverage.sourceBytes,
          learnedIdeas: 0, learnedConcepts: 0, learnedSynapses: 0, learnedRecords: 2, learnedParameterSteps: kind === "arrow" ? 3 : 2,
          importedAt: createdAt, parametersChanged: true, rawTextRetained: false, contentHash: fileHash, policy: "encode" };
        const profile = documents.connectedMiniFileProfile(kind, name);
        const journal: JournalEntry = { id: createHash("sha256").update(`${sourceId}\0${profile.hostJournalSuffix}`).digest("hex"),
          kind: "learning", createdAt, summary: `Learned from ${name}.` };
        const project = (input: TrainingSource) => kind === "arrow" ? ledger.commitConnectedMiniArrowIngest(input, journal,
          { ...coverage, dialogueRecords: 1, dialoguePairs: 1, targetWindows: 1, targetTokens: 5 }, () => undefined)
          : kind === "pdf" ? ledger.commitConnectedMiniPdfIngest(input, journal, coverage, () => undefined)
            : ledger.commitConnectedMiniSqliteIngest(input, journal, coverage, () => undefined);
        expect(() => project({ ...source, learnedRecords: 1 })).toThrow(/original (rows|pages)/);
        const committed = project(source);
        expect(project(source)).toEqual(committed);
      }
      expect([...ledger.trainingSources()].map(({ kind, learnedRecords, learnedParameterSteps }) => [kind, learnedRecords, learnedParameterSteps]).sort())
        .toEqual([["arrow", 2, 3], ["pdf", 2, 2], ["sqlite", 2, 2]]);
    } finally { ledger.close(); await rm(root, { recursive: true, force: true }); }
  });
});
