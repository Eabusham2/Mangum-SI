import type { ScheduledAutomationReference } from "./automation";
import type { TriggerWatchRuntime, TriggerWatchSpec } from "./triggers";
/** Operational clocks and scheduled task data; never neural personality instructions. */
export interface HostClockSnapshot {
  epochMilliseconds: number;
  utc: string;
  local: string;
  timeZone: string;
  utcOffsetMinutes: number;
  monotonicMilliseconds: number;
  sessionId: string;
}

export interface StopwatchLap { number: number; elapsedMs: number; lapMs: number; recordedAt: string }
export interface StopwatchRecord {
  id: string; brainId: string; label: string; revision: number;
  state: "running" | "paused"; elapsedMs: number; lapCount: number;
  recordedAt: string; sessionId: string;
  pauseReason?: "user" | "restart" | "copied-instance" | "shutdown";
  /** After a hard restart, time since the last durable checkpoint is excluded, not guessed. */
  excludedUnmeasuredGap?: boolean;
}

export type ScheduleKind = "timer" | "at" | "event";
export interface ScheduleRecord {
  id: string; brainId: string; label: string; revision: number;
  kind: ScheduleKind; state: "active" | "paused" | "cancelled" | "finished";
  delivery: "notify" | "wake" | "automation"; task: string; timeZone: string;
  automation?: ScheduledAutomationReference;
  loadWhenDue: boolean;
  dueAt?: string; remainingMs?: number; repeatMs?: number; eventKey?: string;
  missedPolicy: "coalesce" | "skip"; nextIndex: number;
  /** Creating/editing/resuming the exact task authorizes only this saved scope. */
  authorizationRevision: string;
  createdAt: string; updatedAt: string;
  pauseReason?: "user" | "copied-instance";
  pendingPaused?: boolean;
  lineage?: Array<{ brainId: string; scheduleId: string }>;
  trigger?: TriggerWatchSpec;
  watchRuntime?: TriggerWatchRuntime;
}

export interface ScheduledOccurrence {
  id: string; brainId: string; scheduleId: string; index: number;
  turnId: string; input: string; inputSha256: string;
  delivery: "notify" | "wake" | "automation"; label: string;
  automation?: ScheduledAutomationReference;
  authorizationRevision: string; scheduleRevision: number; loadWhenDue: boolean;
  dueAt: string; createdAt: string; updatedAt: string; missedIntervals: number;
  state: "pending" | "dispatching" | "running" | "committed" | "notified" | "delegated" | "cancelled" | "review-required";
  delegatedRunId?: string;
  waitingFor?: "load" | "busy" | "permission" | "shutdown" | "retained-turn" | "review";
  notificationRequestedAt?: string;
  detail?: string; eventId?: string; eventData?: unknown;
  dispatchClaimedAt?: string;
  copiedUnstarted?: boolean;
  originBrainId?: string;
  /** A self-wait's first wake is quiet; ordinary reminders keep notifications. */
  selfWaitId?: string;
}

export const CLOCK_SELF_WAIT_META_KEY = "selfWait";
export interface ClockSelfWaitAssociation {
  format: "omni-clock-self-wait"; version: 1; id: string; brainId: string;
  scheduleId: string; scheduleRevision: number; expectedNextIndex: number;
  kind: "timer" | "trigger"; statusText?: string; originTurnId?: string;
  createdAt: string; dormant?: boolean;
}
export interface ClockSelfWaitSummary {
  id: string; brainId: string; scheduleId: string; scheduleRevision: number;
  originTurnId?: string;
  kind: "timer" | "trigger"; state: "waiting" | "ready" | "blocked" | "continuing";
  dueAt?: string; remainingMs?: number; statusText?: string;
  waitingFor?: ScheduledOccurrence["waitingFor"]; detail?: string;
}
export interface ClockSelfWaitReceipt {
  format: "omni-self-wait"; scheduleId: string; selfWait: ClockSelfWaitSummary;
}
/** Portable inert ownership metadata. It cannot grant Load, tool or source access. */
export function validateClockSelfWaitAssociation(value: unknown, brainId: string): ClockSelfWaitAssociation {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid saved self-wait association.");
  const row = value as Record<string, unknown>, id = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
  if (Object.keys(row).some(key => !["format", "version", "id", "brainId", "scheduleId", "scheduleRevision", "expectedNextIndex", "kind", "statusText", "originTurnId", "createdAt", "dormant"].includes(key)) ||
      row.format !== "omni-clock-self-wait" || row.version !== 1 || row.brainId !== brainId ||
      typeof row.id !== "string" || !/^[a-f0-9]{64}$/.test(row.id) || typeof row.scheduleId !== "string" || !id.test(row.scheduleId) ||
      !Number.isSafeInteger(row.scheduleRevision) || Number(row.scheduleRevision) < 1 || !Number.isSafeInteger(row.expectedNextIndex) || Number(row.expectedNextIndex) < 0 ||
      !["timer", "trigger"].includes(String(row.kind)) || typeof row.createdAt !== "string" || !Number.isFinite(Date.parse(row.createdAt)) ||
      row.originTurnId !== undefined && (typeof row.originTurnId !== "string" || !id.test(row.originTurnId)) ||
      row.dormant !== undefined && typeof row.dormant !== "boolean" ||
      row.statusText !== undefined && (typeof row.statusText !== "string" || row.statusText.includes("\0") || /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/u.test(row.statusText)) ||
      row.kind === "trigger" && (typeof row.statusText !== "string" || !row.statusText.trim()))
    throw new Error("Saved self-wait lost its exact owner, source or occurrence identity.");
  return row as unknown as ClockSelfWaitAssociation;
}

export interface ScheduleCreateRequest {
  label: string; kind: ScheduleKind; delivery: "notify" | "wake" | "automation";
  automation?: ScheduledAutomationReference;
  task?: string; delayMs?: number; at?: string; timeZone?: string;
  repeatMs?: number; eventKey?: string; missedPolicy?: "coalesce" | "skip";
  loadWhenDue?: boolean;
}
export interface ScheduleEditRequest {
  scheduleId: string; expectedRevision: number;
  label?: string; task?: string; delivery?: "notify" | "wake" | "automation";
  automation?: ScheduledAutomationReference;
  at?: string; delayMs?: number; timeZone?: string; repeatMs?: number;
  missedPolicy?: "coalesce" | "skip";
  loadWhenDue?: boolean;
}
export interface ClockPageQuery { after?: string; limit?: number }
export interface ClockPage<T> { entries: T[]; total: number; nextAfter?: string }
export interface ClockWorkspaceSnapshot {
  brainId: string; clock: HostClockSnapshot; schedulerRunning: boolean;
  counts: { schedules: number; stopwatches: number; pending: number; reviewRequired: number };
  /** The application must be running; this is not an OS boot/wake guarantee. */
  processResidentRequired: true;
  selfWait?: ClockSelfWaitSummary;
}
export interface ClockWorkspaceEvent { brainId: string; type: "changed"; at: string }
export interface NativeInferenceRate {
  turnId: string; at: string; outputTokens: number; outputElapsedMs: number; tokensPerSecond: number | null;
  source: "native-output-stream"; scope: "one-turn-cumulative";
  recordId?: string;
}
export interface ClockWorkspaceApi {
  now(timeZone?: string): Promise<HostClockSnapshot>;
  snapshot(brainId: string): Promise<ClockWorkspaceSnapshot>;
  schedules(brainId: string, query?: ClockPageQuery): Promise<ClockPage<ScheduleRecord>>;
  stopwatches(brainId: string, query?: ClockPageQuery): Promise<ClockPage<StopwatchRecord>>;
  occurrences(brainId: string, query?: ClockPageQuery): Promise<ClockPage<ScheduledOccurrence>>;
  laps(brainId: string, stopwatchId: string, after?: number): Promise<{ entries: StopwatchLap[]; nextAfter?: number }>;
  rates(brainId: string, query?: ClockPageQuery): Promise<ClockPage<NativeInferenceRate>>;
  onEvent(listener: (event: ClockWorkspaceEvent) => void): () => void;
}
