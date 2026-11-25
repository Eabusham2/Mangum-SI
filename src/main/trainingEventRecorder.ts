import { randomUUID } from "node:crypto";
import type { BuildProgressEvent, JournalEntry, RuntimeJob } from "../shared/types";
import { trainingLogEvent, type TrainingLogEvent } from "../shared/trainingEventLog";

type PersistEvents = (brainId: string, entries: JournalEntry[]) => Promise<unknown>;
const MAX_PENDING = 128;

/** Retains phase/state changes and at most one actual progress sample per second.
 * The hashed activity ledger supplies durable ordering and paged retrieval. */
export class TrainingEventRecorder {
  private readonly last = new Map<string, { signature: string; boundary: string; at: number }>();
  private readonly pending: Array<{ brainId: string; entry: JournalEntry }> = [];
  private readonly errors = new Map<string, string>();
  private flushing?: Promise<void>;

  constructor(private readonly persist?: PersistEvents, private readonly onWarning?: (brainId: string, warning: string) => void) {}

  warning(brainId: string): string | undefined { return this.errors.get(brainId); }

  private warn(brainId: string, warning: string): void {
    if (this.errors.get(brainId) === warning) return;
    this.errors.set(brainId, warning);
    try { this.onWarning?.(brainId, warning); } catch { /* A detached UI listener cannot stop retaining other events. */ }
  }

  observe(job: RuntimeJob): void {
    if (!this.persist || !["training", "ingestion", "crawl", "teacher"].includes(job.kind)) return;
    this.record(trainingLogEvent(job), job.label, job.updatedAt);
  }

  observeBuild(operationId: string, event: BuildProgressEvent): void {
    if (!event.brainId || !this.persist || !event.updatedAt) return;
    this.record({ format: "omni-training-event", version: 1, jobId: operationId, brainId: event.brainId,
      kind: "training", state: event.phase === "complete" ? "complete" : "running", phase: event.phase,
      progress: event.progress, ...(Number.isSafeInteger(event.data?.recordsVisited) ? { recordsCompleted: event.data!.recordsVisited } : {}),
      ...(event.elapsedMs !== undefined ? { elapsedMs: Math.floor(event.elapsedMs) } : {}) }, event.label, event.updatedAt);
  }

  private record(sample: TrainingLogEvent, label: string, updatedAt: string): void {
    const at = Date.parse(updatedAt); if (!Number.isFinite(at)) return;
    const boundary = JSON.stringify([sample.state, sample.phase, sample.error]);
    const signature = JSON.stringify([sample, label]);
    const key = `${sample.brainId}:${sample.jobId}`, previous = this.last.get(key);
    if (previous?.signature === signature || previous?.boundary === boundary && at - previous.at < 1000) return;
    if (this.pending.length >= MAX_PENDING) {
      this.warn(sample.brainId, "Training log is incomplete: its bounded writer could not retain further events while storage was busy."); return;
    }
    this.last.delete(key); this.last.set(key, { signature, boundary, at });
    // Only deduplication metadata is bounded; committed history is never trimmed.
    if (this.last.size > 256) this.last.delete(this.last.keys().next().value!);
    this.pending.push({ brainId: sample.brainId, entry: { id: `training-${randomUUID()}`, createdAt: updatedAt,
      kind: "learning", summary: label, detail: JSON.stringify(sample) } });
    this.start();
  }

  private start(): void {
    if (this.flushing || !this.persist) return;
    this.flushing = this.drain().finally(() => { this.flushing = undefined; if (this.pending.length) this.start(); });
  }

  private async drain(): Promise<void> {
    while (this.pending.length) {
      const owner = this.pending[0]!.brainId, batch: JournalEntry[] = [];
      while (this.pending[0]?.brainId === owner && batch.length < 32) batch.push(this.pending.shift()!.entry);
      try { await this.persist!(owner, batch); }
      catch (error) {
        this.warn(owner, `Training log is incomplete: ${error instanceof Error ? error.message : "saved event write failed"}`);
      }
    }
  }

  async flush(): Promise<void> { while (this.flushing) await this.flushing; }
}
