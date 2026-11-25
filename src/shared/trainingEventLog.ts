import type { JournalEntry, JournalLedgerEntry, RuntimeJob } from "./types";
import { measuredProgressPercent } from "./measuredProgress";

export interface TrainingLogEvent {
  format: "omni-training-event";
  version: 1;
  jobId: string;
  brainId: string;
  state: RuntimeJob["state"];
  kind: RuntimeJob["kind"];
  phase?: string;
  progress: number;
  recordsCompleted?: number;
  bytesCompleted?: number;
  elapsedMs?: number;
  error?: string;
}

/** A compact operational sample. No source text, model state, or credentials. */
export function trainingLogEvent(job: RuntimeJob): TrainingLogEvent {
  return { format: "omni-training-event", version: 1, jobId: job.id, brainId: job.brainId,
    state: job.state, kind: job.kind, progress: Number.isFinite(job.progress) ? Math.max(0, Math.min(1, job.progress)) : 0,
    ...(job.error ? { error: job.error.slice(0, 2000) } : {}),
    ...(job.phase || job.telemetry?.stage ? { phase: job.phase ?? job.telemetry!.stage } : {}),
    ...(job.telemetry ? { recordsCompleted: job.telemetry.recordsCompleted, bytesCompleted: job.telemetry.bytesCompleted,
      elapsedMs: job.telemetry.elapsedMs } : {}) };
}

export function trainingLogDetail(entry: JournalEntry): TrainingLogEvent | undefined {
  if (entry.kind !== "learning" || !entry.detail) return undefined;
  let value: TrainingLogEvent;
  try { value = JSON.parse(entry.detail) as TrainingLogEvent; } catch { return undefined; }
  if (!value || value.format !== "omni-training-event" || value.version !== 1 ||
    typeof value.jobId !== "string" || typeof value.brainId !== "string" ||
    !["queued", "running", "cancelling", "complete", "failed", "cancelled"].includes(value.state) ||
    !["training", "ingestion", "crawl", "teacher"].includes(value.kind) ||
    !Number.isFinite(value.progress) || value.progress < 0 || value.progress > 1 ||
    value.error !== undefined && typeof value.error !== "string" ||
    [value.recordsCompleted, value.bytesCompleted, value.elapsedMs].some(count => count !== undefined && (!Number.isSafeInteger(count) || count < 0))) return undefined;
  return value;
}

export function trainingLogRows(entries: readonly JournalLedgerEntry[]) {
  return entries.filter(row => row.entry.kind === "learning" || row.entry.kind === "consolidation")
    .sort((left, right) => Date.parse(left.entry.createdAt) - Date.parse(right.entry.createdAt) || left.sequence - right.sequence)
    .map(row => {
      const sample = trainingLogDetail(row.entry);
      return { ...row, sample,
        detail: sample ? `${sample.state} · ${measuredProgressPercent(sample.progress, sample.state === "complete")}%${
          sample.recordsCompleted !== undefined ? ` · ${sample.recordsCompleted.toLocaleString()} records visited` : ""}${sample.error ? ` · ${sample.error}` : ""}` : row.entry.detail };
    });
}
