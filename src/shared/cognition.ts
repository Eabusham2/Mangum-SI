const BEST_WORK_BRANCH_STATES = ["queued", "running", "ready", "discarded", "selected", "failed"] as const;
const MAX_BEST_WORK_BRANCHES = 17; // Ordinary continuation plus at most sixteen alternatives.
const MAX_DRAFT_PREVIEW_LENGTH = 8_192;

export interface BestWorkBranchProgress {
  index: number;
  state: typeof BEST_WORK_BRANCH_STATES[number];
  text?: string;
  tokens?: number;
  passes?: number;
  previewTruncated?: boolean;
}

export interface CognitionProgress {
  phase: "ponder" | "best-work";
  active: boolean;
  passes?: number;
  step?: number;
  branch?: number;
  admittedBranches?: number;
  completedBranches?: number;
  episodeId?: string;
  branches?: BestWorkBranchProgress[];
  selectedBranch?: number;
  totalCandidateTokens?: number;
  tokensPerSecond?: number;
  elapsedMs?: number;
  delta?: number;
  entropy?: number;
  ordinary?: boolean;
  schedulerYield?: boolean;
  selectedAction?: "talk" | "tool" | "imagine" | "agent" | "ponder" | "learn" | "evolve" | "stop";
  stopReason?: string;
  concurrency?: string;
}

export function validBestWorkEpisodeId(value: unknown): value is string {
  return typeof value === "string" && /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(value);
}

function isCount(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}

function normalizeBranches(value: unknown): BestWorkBranchProgress[] | undefined {
  if (!Array.isArray(value) || value.length > MAX_BEST_WORK_BRANCHES) return undefined;
  const seen = new Set<number>();
  const branches: BestWorkBranchProgress[] = [];
  for (const item of value) {
    if (!item || typeof item !== "object" || Array.isArray(item)) return undefined;
    const row = item as Record<string, unknown>;
    if (!isCount(row.index) || row.index >= MAX_BEST_WORK_BRANCHES || seen.has(row.index) ||
        typeof row.state !== "string" || !BEST_WORK_BRANCH_STATES.some(state => state === row.state) ||
        row.text !== undefined && typeof row.text !== "string" || row.tokens !== undefined && !isCount(row.tokens) ||
        row.passes !== undefined && !isCount(row.passes) ||
        row.previewTruncated !== undefined && typeof row.previewTruncated !== "boolean") return undefined;
    seen.add(row.index);
    const branch: BestWorkBranchProgress = { index: row.index, state: row.state as BestWorkBranchProgress["state"] };
    if (typeof row.text === "string") {
      const truncated = row.text.length > MAX_DRAFT_PREVIEW_LENGTH;
      branch.text = truncated ? row.text.slice(-MAX_DRAFT_PREVIEW_LENGTH).replace(/^[\uDC00-\uDFFF]/, "") : row.text;
      if (truncated || row.previewTruncated === true) branch.previewTruncated = true;
    }
    if (typeof row.tokens === "number") branch.tokens = row.tokens;
    if (typeof row.passes === "number") branch.passes = row.passes;
    branches.push(branch);
  }
  return branches;
}

/** Operational measurements only: never a completion event or instruction. */
export function normalizeCognitionProgress(value: unknown): CognitionProgress | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const record = value as Record<string, unknown>;
  if (record.phase !== "ponder" && record.phase !== "best-work") return undefined;
  if (record.active !== undefined && typeof record.active !== "boolean") return undefined;
  const result: CognitionProgress = { phase: record.phase, active: record.active !== false };
  for (const key of ["passes", "step", "branch", "admittedBranches", "completedBranches", "selectedBranch", "totalCandidateTokens"] as const) {
    const item = record[key];
    if (item === undefined) continue;
    if (!isCount(item)) return undefined;
    result[key] = item;
  }
  for (const key of ["elapsedMs", "delta", "entropy", "tokensPerSecond"] as const) {
    const item = record[key];
    if (item === undefined) continue;
    if (typeof item !== "number" || !Number.isFinite(item) || item < 0) return undefined;
    result[key] = item;
  }
  for (const key of ["ordinary", "schedulerYield"] as const) {
    if (record[key] === undefined) continue;
    if (typeof record[key] !== "boolean") return undefined;
    result[key] = record[key];
  }
  if (record.selectedAction !== undefined) {
    if (!["talk", "tool", "imagine", "agent", "ponder", "learn", "evolve", "stop"].includes(String(record.selectedAction))) return undefined;
    result.selectedAction = record.selectedAction as CognitionProgress["selectedAction"];
  }
  if (record.concurrency !== undefined) {
    if (typeof record.concurrency !== "string" ||
        !/^(cooperative-interleaved|parallel-cpu-decoder-waves|same-thread-owned-prefill-decode|owner-serialized-native-activity|no-ready-forwards|(?:serial|joined)-[a-z0-9-]{1,90})$/.test(record.concurrency)) return undefined;
    result.concurrency = record.concurrency;
  }
  if (record.stopReason !== undefined) {
    if (typeof record.stopReason !== "string" || !/^[a-z0-9][a-z0-9 -]{0,99}$/i.test(record.stopReason)) return undefined;
    result.stopReason = record.stopReason;
  }
  if (result.completedBranches !== undefined && result.admittedBranches !== undefined &&
      result.completedBranches > result.admittedBranches) return undefined;
  if (record.episodeId !== undefined) {
    if (result.phase !== "best-work" || !validBestWorkEpisodeId(record.episodeId)) return undefined;
    result.episodeId = record.episodeId;
  }
  if (record.branches !== undefined) {
    if (result.episodeId === undefined) return undefined;
    const branches = normalizeBranches(record.branches);
    if (!branches || result.admittedBranches !== undefined && branches.length > result.admittedBranches) return undefined;
    result.branches = branches;
  }
  if (result.episodeId !== undefined && (result.admittedBranches !== undefined && result.admittedBranches > MAX_BEST_WORK_BRANCHES ||
      result.selectedBranch !== undefined && result.selectedBranch >= MAX_BEST_WORK_BRANCHES)) return undefined;
  return result;
}
