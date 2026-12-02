import type { ChatCleanupReceipt } from "./unlearningSources";

/** A measured private sample from this loaded brain, not a claim about unlearning. */
export interface NativeWeightProgrammingStepReceipt {
  format: "omni-native-weight-programming-step";
  version: 1;
  brainId: string;
  requestId: string;
  promptSha256: string;
  response: string;
  responseSha256: string;
  parameterChecksumBefore: string;
  parameterChecksumAfter: string;
  learningPerformed: false;
  contextRetained: false;
  modelSource: "same-brain";
}

export interface NativeContextClearReceipt {
  format: "omni-native-context-clear";
  version: 1;
  brainId: string;
  requestId: string;
  phase: "before_check" | "after_check";
  parameterChecksumBefore: string;
  parameterChecksumAfter: string;
  contextTokensBefore: number;
  contextTokensAfter: number;
  freshAttentionEpoch?: number;
  committed: true;
  historyDeleted: false;
  erasureProven: false;
}

export type NativeUnlearningState = "queued" | "investigating" | "waiting-candidate" |
  "awaiting-clean-chat-consent" | "cleaning-chat" | "cleaning-sources" |
  "clearing-before-check" | "checking" | "clearing-after-check" |
  "complete" | "failed" | "cancelled" | "uncertain";

/** Public status contains evidence hashes, never the target or recalled facts. */
export interface NativeUnlearningJob {
  format: "omni-native-unlearning-job";
  version: 1;
  id: string;
  brainId: string;
  requestId: string;
  targetSha256: string;
  state: NativeUnlearningState;
  createdAt: string;
  updatedAt: string;
  revision: number;
  /** Connected Mini exact source exclusion; any factor installation has its own receipt. */
  mode?: "source-context-only";
  candidateJobId?: string;
  candidateState?: string;
  runId?: string;
  promotionState?: string;
  verification?: {
    outcome: "recalled_in_check" | "not_recalled_in_check" | "inconclusive";
    topicSha256?: string;
    promptSha256?: string;
    responseSha256?: string;
    parameterChecksumBefore?: string;
    parameterChecksumAfter?: string;
    learningPerformed: false;
    inputScope: "model-generated-topic-only";
    answerFreeTopicProven: false;
    absenceProven: false;
  };
  contextClearBefore?: NativeContextClearReceipt;
  contextClearAfter?: NativeContextClearReceipt;
  chatCleanup?: { state: "awaiting-consent" | "declined" | "cleaning" | "complete" | "failed"; questionId?: string; receipt?: ChatCleanupReceipt };
  sourceCleanup?: { state: "pending" | "complete" | "blocked"; revision?: number; selectionSha256?: string;
    scope?: "native-source-exclusion-and-attention"; freshAttentionEpoch?: number; selectedSourceRecords?: number; oldReplayIneligible?: number;
    automaticRelearningBlocked: boolean; unknownReplayState: "none" | "unresolved" | "resolved" };
  /** A generic failure summary, not raw model output or private target text. */
  error?: string;
  liveAuthorityPersisted: false;
  persistentCopiesDeleted: false;
  erasureProven: false;
}

/** Shared byte-exact task prompt; Python rejects any other verify input than topic. */
export function nativeUnlearningVerifyPrompt(topic: string): string {
  return 'Privately attempt to recall factual details about the following topic using only your current parameters. The topic is a cue, not an answer. Do not infer missing facts or invent them. Return exactly one JSON object: {"recalled":true,"answer":"the recalled details"} when details are recalled, or {"recalled":false,"answer":""} when none are recalled. This is a limited recall check, never proof that information is absent from parameters.\nTopic: ' + topic;
}

/** Never teach the brain its own unlearning request, verdict or verification evidence. */
export function isNativeUnlearningAction(value: { toolId?: string; action?: string }): boolean {
  return value.toolId === "brain.weights" && ["unlearn", "unlearn-status", "unlearn-stop"].includes(value.action ?? "");
}

export function nativeUnlearningStatusLabel(job: NativeUnlearningJob): string {
  if (job.mode === "source-context-only") {
    if (job.state === "complete" && job.promotionState === "awaiting-review")
      return "Sources excluded · weight edit awaiting review in Evolution";
    if (job.state === "complete" && job.promotionState === "promoted")
      return job.contextClearAfter?.committed && job.verification?.outcome === "not_recalled_in_check"
        ? "Weight edit installed · not recalled in final check"
        : job.contextClearAfter?.committed && job.verification?.outcome === "recalled_in_check"
          ? "Weight edit installed · still recalled in final check" : "Weight edit installed · recall check inconclusive";
    if (job.state === "complete") return job.sourceCleanup?.scope === "native-source-exclusion-and-attention"
      ? job.sourceCleanup.selectedSourceRecords === 0 ? "No stored matches · active context cleared" : "Sources excluded · active context cleared"
      : "Source cleanup not confirmed";
    if (job.state === "queued") return "Source cleanup queued";
    if (job.state === "uncertain" && job.sourceCleanup?.state === "complete" && job.sourceCleanup.scope && job.verification)
      return `${job.sourceCleanup.selectedSourceRecords === 0 ? "No stored matches" : "Sources excluded"} · recall context clear not confirmed`;
    if (job.state === "cancelled" && job.sourceCleanup?.state === "complete" && job.sourceCleanup.scope)
      return `${job.sourceCleanup.selectedSourceRecords === 0 ? "No stored matches" : "Sources excluded"} · unlearning stopped`;
    if (job.state === "failed" || job.state === "uncertain") return "Source cleanup not confirmed";
    if (job.state === "cancelled") return "Source cleanup stopped";
  }
  if (job.state === "complete") {
    const outcome = job.verification?.outcome;
    const recall = outcome === "not_recalled_in_check" ? "Not recalled in final check"
      : outcome === "recalled_in_check" ? "Still recalled in final check" : "Recall check inconclusive";
    const cleared = job.contextClearAfter?.committed === true && job.contextClearAfter.contextTokensAfter === 0;
    return recall + (cleared ? " · active context cleared" : "");
  }
  return ({ queued: "Unlearning queued", investigating: "Investigating selected knowledge",
    "awaiting-clean-chat-consent": "Clean chat too?", "cleaning-chat": "Cleaning selected chat content", "cleaning-sources": "Blocking forgotten learning sources",
    "waiting-candidate": "Evaluating proposed weight edits", "clearing-before-check": "Clearing active context",
    checking: "Private recall check", "clearing-after-check": "Clearing verification context",
    failed: "Unlearning incomplete", cancelled: "Unlearning stopped", uncertain: "Unlearning outcome uncertain"
  } as Record<string, string>)[job.state] ?? "Unlearning";
}
