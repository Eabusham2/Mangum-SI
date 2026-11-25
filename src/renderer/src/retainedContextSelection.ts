import type { InstanceLifecycleState } from "../../shared/instanceLifecycle";
import type { WorkingMemoryMode } from "../../shared/types";

export interface RetainedContextSelection {
  known: boolean;
  occupiedTokens?: number;
  minimumTokens?: number;
  draftError?: string;
  selectionError?: string;
  error?: string;
  blocked: boolean;
}

const count = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
const settledPhases = new Set<InstanceLifecycleState["phase"]>(["loaded", "unloaded", "suspended", "error"]);

function draftTokens(value: string): number | undefined {
  const clean = value.trim().replace(/^0+(?=\d)/, "");
  if (!/^\d+$/.test(clean) || clean.length > 16) return undefined;
  const parsed = Number(clean);
  return count(parsed) && parsed > 0 ? parsed : undefined;
}

/** Read-only bounds/validation; never rewrites a draft or grants fit authority. */
export function retainedContextSelection(input: {
  brainId: string;
  lifecycle?: Pick<InstanceLifecycleState, "brainId" | "phase" | "minimumContextTokens">;
  baselineTokens: number;
  mode: WorkingMemoryMode;
  manualDraft: string;
  selectedTokens?: number;
}): RetainedContextSelection {
  const state = input.lifecycle;
  if (!state || state.brainId !== input.brainId || !settledPhases.has(state.phase) || !count(state.minimumContextTokens)) {
    return { known: false, blocked: true,
      error: "Waiting for the instance’s retained-context measurement. No context reduction is assumed safe; your typed value is unchanged." };
  }
  const baseline = count(input.baselineTokens) && input.baselineTokens > 0 ? input.baselineTokens : 8;
  const occupiedTokens = state.minimumContextTokens;
  const minimumTokens = Math.max(baseline, occupiedTokens);
  const explain = `Keep at least ${minimumTokens.toLocaleString()} context tokens. The retained execution needs ${occupiedTokens.toLocaleString()}; your typed value is unchanged.`;
  const draft = input.mode === "manual" ? draftTokens(input.manualDraft) : undefined;
  const draftError = input.mode !== "manual" ? undefined : draft === undefined
    ? "Enter a positive whole-number context size within the supported exact range."
    : draft < minimumTokens ? explain : undefined;
  const selectionError = input.selectedTokens === undefined ? undefined : !count(input.selectedTokens)
    ? "The proposed context size is unavailable; wait for a fresh resource check."
    : input.selectedTokens < minimumTokens ? explain : undefined;
  return { known: true, occupiedTokens, minimumTokens, draftError, selectionError,
    error: draftError ?? selectionError, blocked: Boolean(draftError || selectionError) };
}
