import type { ToolExecutionResult, ToolInvocation } from "../shared/types";
import type { WebLearningPolicy } from "../shared/learning";
import type { HostActionOriginAuthority } from "../shared/hostActionAuthority";
import type { BestWorkDeferredEffect } from "./bestWorkDeferredEffect";
import type { VoiceTranscriptSource } from "../shared/voiceTranscript";

/** Host-owned correlation. This is never read from generated tool arguments. */
export interface LearningExecutionContext {
  brainId: string;
  taskId: string;
  claimId?: string;
  turnId: string;
  originalTaskId?: string;
  policy(): Promise<WebLearningPolicy>;
  observe(invocation: ToolInvocation, result: ToolExecutionResult): Promise<void>;
}

export type AwaitNativeCandidateReplyCommit = (signal: AbortSignal) => Promise<void>;

export interface ToolExecutionContext {
  /** Stable controller event identity, separate from one approval attempt. */
  actionEventId: string;
  /** Controller-owned correlation; never copied from generated arguments. */
  chatTurnId?: string;
  /** Exact native emitter identity supplied by the main action controller. */
  nativeActionId?: string;
  /** Main-owned embedded App identity; never accepted from model operands. */
  mcpAppViewId?: string;
  /** Live main-owned extension lease; never generated operands or persisted grants. */
  originAuthority?: HostActionOriginAuthority;
  /** One-use approval of the displayed invocation; never model/IPC operands. */
  exactCompanionApproval?: "direct" | "offline-plugin" | "connected-read" | "complete";
  /** Main's external-agent gateway only; never a tool argument. */
  helperAgentId?: string;
  bestWorkDeferredEffect?: BestWorkDeferredEffect;
  /** Main-owned live gate; the job receipt is allowed before the parent reply, its work is not. */
  awaitNativeCandidateReplyCommit?: AwaitNativeCandidateReplyCommit;
  /** Exact current raw-mic owner; never an operand, remote agent or delegated tool grant. */
  currentVoiceTranscriptSource?: () => VoiceTranscriptSource;
  learning?: LearningExecutionContext;
}
