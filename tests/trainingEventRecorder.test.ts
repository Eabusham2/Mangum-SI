/** Operational SQLite fixtures only; no model/worker is created or loaded. */
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BrainActivityLedger } from "../src/main/brainActivityLedger";
import { TrainingEventRecorder } from "../src/main/trainingEventRecorder";
import { trainingLogDetail, trainingLogRows } from "../src/shared/trainingEventLog";
import type { JournalEntry, RuntimeJob } from "../src/shared/types";
import { BuildInitializationCoordinator } from "../src/main/buildInitializationCoordinator";

const roots: string[] = [];
afterEach(async () => { await Promise.all(roots.splice(0).map(root => rm(root, { recursive: true, force: true }))); });
const job = (state: RuntimeJob["state"], at: number, progress: number): RuntimeJob => ({ id: "real-observed-job", brainId: "fixture",
  kind: "ingestion", state, progress, label: `Measured ${progress}`, createdAt: new Date(1000).toISOString(), updatedAt: new Date(at).toISOString() });

describe("retained training event timeline", () => {
  it("retains actual owner-bound events through close/reopen, keyset pages, and sampling", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-training-log-fixture-")); roots.push(root);
    const recorder = new TrainingEventRecorder(async (brainId, entries) => {
      const ledger = await BrainActivityLedger.open(root, brainId);
      try { ledger.appendJournals(entries); } finally { ledger.close(); }
    });
    recorder.observe(job("queued", 1000, 0));
    recorder.observe(job("queued", 1000, 0));
    recorder.observe(job("running", 1100, 0.01234));
    recorder.observe(job("running", 1200, 0.02));
    recorder.observe(job("running", 2200, 0.33333));
    recorder.observe(job("complete", 2300, 1));
    await recorder.flush();
    const reopened = await BrainActivityLedger.open(root, "fixture");
    try {
      expect(reopened.integrity().journalCount).toBe(4);
      const latest = reopened.journalPage(undefined, 2), older = reopened.journalPage(latest.nextCursor, 2);
      expect(latest.totalEntries).toBe(4); expect(latest.nextCursor).toBeTruthy(); expect(older.nextCursor).toBeUndefined();
      const rows = trainingLogRows([...latest.entries, ...older.entries]);
      expect(rows.map(row => row.sample?.state)).toEqual(["queued", "running", "running", "complete"]);
      expect(rows.map(row => row.entry.createdAt)).toEqual([1000, 1100, 2200, 2300].map(at => new Date(at).toISOString()));
      expect(rows.every(row => row.sample?.brainId === "fixture" && row.sample.jobId === "real-observed-job")).toBe(true);
      expect(rows[2]?.detail).toContain("33.33%"); expect(rows[3]?.detail).toContain("100%");
      expect(recorder.warning("fixture")).toBeUndefined();
    } finally { reopened.close(); }
  });
  it("does not invent historical rows, source content, or events for nonlearning jobs", async () => {
    const saved: JournalEntry[] = [], persist = vi.fn(async (_owner: string, entries: JournalEntry[]) => { saved.push(...entries); });
    const recorder = new TrainingEventRecorder(persist);
    recorder.observe({ ...job("running", 1000, 0.1), kind: "image", output: { prompt: "secret source" } });
    recorder.observe({ ...job("running", 1000, 0.1), output: { source: "secret source" } });
    await recorder.flush(); expect(saved).toHaveLength(1); expect(JSON.stringify(saved)).not.toContain("secret source");
    expect(trainingLogRows([])).toEqual([]); expect(trainingLogDetail({ ...saved[0]!, detail: "invalid" })).toBeUndefined();
  });
  it("reports incomplete logging when persistence fails instead of claiming a successful log", async () => {
    const onWarning = vi.fn(), recorder = new TrainingEventRecorder(async () => { throw new Error("Disk reserve reached"); }, onWarning);
    recorder.observe(job("running", 1000, 0.5)); await recorder.flush();
    expect(recorder.warning("fixture")).toMatch(/incomplete.*Disk reserve reached/);
    expect(onWarning).toHaveBeenCalledWith("fixture", expect.stringContaining("Disk reserve reached"));
  });
  it("retains actual owned core stages, never an ownerless event or an engine-complete readiness claim", async () => {
    const rows: JournalEntry[] = [], recorder = new TrainingEventRecorder(async (_owner, entries) => { rows.push(...entries); });
    const event = { sequence: 1, phase: "readiness" as const, progress: 0.99, label: "Core finalized", updatedAt: new Date(1000).toISOString() };
    recorder.observeBuild("owned-operation", event);
    recorder.observeBuild("owned-operation", { ...event, brainId: "fixture" });
    recorder.observeBuild("owned-operation", { ...event, brainId: "fixture", phase: "complete", progress: 1 });
    await recorder.flush(); expect(rows).toHaveLength(2);
    expect(rows.map(row => trainingLogDetail(row)?.state)).toEqual(["running", "complete"]);
  });
  it("bounds pending writes without silently overwriting the beginning of retained history", async () => {
    let release!: () => void;
    const gate = new Promise<void>(resolve => { release = resolve; }), rows: JournalEntry[] = [];
    const recorder = new TrainingEventRecorder(async (_owner, entries) => { await gate; rows.push(...entries); });
    for (let index = 0; index < 300; index++) recorder.observe({ ...job("running", 1000 + index * 1000, index / 300), id: `measured-${index}` });
    expect(recorder.warning("fixture")).toMatch(/incomplete.*bounded writer/);
    release(); await recorder.flush();
    expect(rows).toHaveLength(129);
    expect(trainingLogDetail(rows[0]!)?.jobId).toBe("measured-0");
    expect(trainingLogDetail(rows.at(-1)!)?.jobId).toBe("measured-128");
  });
  it("binds coordinator core samples only to the already known operation owner", async () => {
    const rows: JournalEntry[] = [], repository = { appendJournalProjection: vi.fn(async (_brainId: string, entries: JournalEntry[]) => { rows.push(...entries); }) };
    const coordinator = new BuildInitializationCoordinator(repository as never, {} as never, {} as never, {} as never, {} as never);
    const recorder = coordinator as unknown as { recordFoundation(brainId: string, event: object): void; trainingLog: TrainingEventRecorder };
    const event = { type: "build-progress", brainId: "fixture", sequence: 1, progress: 0.5, message: "Actual core work", data: { phase: "language-foundation" } };
    recorder.recordFoundation("", event);
    recorder.recordFoundation("fixture", { ...event, brainId: "foreign" });
    recorder.recordFoundation("fixture", event);
    await recorder.trainingLog.flush();
    expect(rows).toHaveLength(1);
    expect(trainingLogDetail(rows[0]!)).toMatchObject({ brainId: "fixture", kind: "training", state: "running", phase: "language-foundation", progress: 0.5 });
    expect(rows[0]!.summary).toBe("Actual core work");
  });
});
