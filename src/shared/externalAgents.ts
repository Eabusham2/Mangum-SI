import type { ExternalAdviceChannel, ExternalAdviceProvider } from "./externalAdvice";
import type { ToolExecutionResult, ToolInvocation } from "./types";

/** Foreign helpers exchange ordinary messages; they are never saved-brain forks. */
export type AgentContextPolicy = "rolling" | "truncate-middle";
export interface AgentContextLine { kind: "task" | "activity"; text: string }
export function isAgentContextPolicy(value: unknown): value is AgentContextPolicy {
  return value === "rolling" || value === "truncate-middle";
}
/** Bound UTF-16 characters without leaving half a surrogate at either cut. */
export function fitAgentContext(text: string, limit: number, policy: AgentContextPolicy): string {
  if (limit <= 0) return "";
  if (text.length <= limit) return text;
  const head = policy === "truncate-middle" && limit >= 3 ? Math.floor((limit - 1) / 2) : 0;
  const tail = limit - (head ? head + 1 : 0);
  return (head ? text.slice(0, head).replace(/[\uD800-\uDBFF]$/u, "") + "…" : "") +
    text.slice(-tail).replace(/^[\uDC00-\uDFFF]/u, "");
}
export type ExternalAgentState = "queued" | "running" | "waiting-tool" | "waiting-approval" | "waiting" |
  "complete" | "cancelled" | "failed" | "interrupted";

export interface ExternalAgentConnectionSelection { channel: ExternalAdviceChannel }
export interface ExternalAgentConnection {
  channel: ExternalAdviceChannel;
  provider: ExternalAdviceProvider;
  model: string;
  kind: "api" | "local" | "cli";
  /** Local server/model residency must be known to RCC; unknown is never zero. */
  localResidentBytes: number | null;
  /** Host-issued normalized connection identity; never supplied by the model. */
  resourceKey?: string;
}

export interface ExternalAgentToolCall {
  id: string;
  toolId: string;
  action: string;
  arguments: Record<string, unknown>;
  /** Opaque provider round-trip data. It is never tool input or authority. */
  providerMetadata?: { thoughtSignature: string };
}

export interface ExternalAgentToolSchema {
  toolId: string;
  action: string;
  title?: string;
  description?: string;
  inputSchema: Record<string, unknown>;
}

/** Only this typed conversation reaches the foreign provider. No permission tokens. */
export interface ExternalAgentModelMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
  toolCalls?: ExternalAgentToolCall[];
  toolCallId?: string;
}

export interface ExternalAgentModelTurnInput {
  messages: ExternalAgentModelMessage[];
  tools: ExternalAgentToolSchema[];
}

export interface ExternalAgentModelTurnResult {
  text: string;
  toolCalls: ExternalAgentToolCall[];
  finishReason?: string;
  /** False means the response is incomplete: pause and never dispatch its calls. */
  complete?: boolean;
  providerRequestId?: string;
}

/** A pre-response capacity refusal, never a general model or tool failure. */
export class ExternalAgentContextOverflow extends Error {
  constructor() { super("The helper context exceeds the model's input capacity."); this.name = "ExternalAgentContextOverflow"; }
}

/** Main-only configured connection; credentials and native CLI tools stay private. */
export interface ExternalAgentModelSession extends ExternalAgentConnection {
  /** Only the authorized host session can filter and redact a parent's visible context. */
  parentExcerpt?(lines: readonly AgentContextLine[], policy: AgentContextPolicy): Promise<{ text: string; binding: string }>;
  maxOutputTokens: number;
  assertCurrent(): Promise<void>;
  turn(input: ExternalAgentModelTurnInput, signal: AbortSignal,
    onDelta?: (delta: string) => void | Promise<void>): Promise<ExternalAgentModelTurnResult>;
  close(): void | Promise<void>;
}

export interface ExternalAgentMessage extends ExternalAgentModelMessage {
  id: string;
  turnId: string;
  createdAt: string;
}

export interface ExternalAgentToolEvent {
  id: string;
  turnId: string;
  /** Original provider call, retained unchanged for provider conversation links. */
  call: ExternalAgentToolCall;
  /** Main-resolved exact invocation, after gateway decoding and receipt checks.
   * Display metadata only; it grants no dispatch or approval authority. */
  invocation?: Omit<ToolInvocation, "approvalToken">;
  state: "requested" | "approval-required" | "complete" | "failed" | "interrupted";
  startedAt: string;
  finishedAt?: string;
  result?: ToolExecutionResult;
  error?: string;
}

export interface ExternalAgentPendingApproval {
  turnId: string;
  callId: string;
  /** Exact parent-owned invocation. Approval never accepts replacement arguments. */
  invocation: Omit<ToolInvocation, "approvalToken">;
  result: ToolExecutionResult;
}

export interface ExternalAgentSummary {
  id: string;
  brainId: string;
  objective: string;
  state: ExternalAgentState;
  connection?: ExternalAgentConnection;
  selection: ExternalAgentConnectionSelection;
  createdAt: string;
  updatedAt: string;
  revision: number;
  turns: number;
  lastText: string;
  detail?: string;
  error?: string;
  pendingApproval?: ExternalAgentPendingApproval;
  kind: "external";
  mergePolicy: "messages-only";
  automaticLearning: false;
}

export interface ExternalAgentRequest {
  id: string;
  kind: "start" | "send" | "steer" | "continue";
  text: string;
  createdAt: string;
}

export interface ExternalAgentHistory extends ExternalAgentSummary {
  parentContext?: { policy: AgentContextPolicy; end: number; sourceAgent?: string; digest?: string; limit?: number };
  format: "omni-external-agent-session";
  version: 1;
  messages: ExternalAgentMessage[];
  /** Cursor for provider input only; the original local ledger remains intact. */
  contextStart?: number;
  tools: ExternalAgentToolEvent[];
  requests: ExternalAgentRequest[];
  /** Undispatched proposals retained when the transparent step budget yields. */
  pendingCalls?: { turnId: string; calls: ExternalAgentToolCall[] };
  /** Incomplete provider proposals are evidence only and can never dispatch. */
  incompleteProposals?: Array<{ turnId: string; toolCalls: ExternalAgentToolCall[]; finishReason?: string }>;
}

export interface ExternalAgentStartInput {
  contextPolicy?: "none" | AgentContextPolicy;
  requestId: string;
  objective: string;
  connection?: ExternalAgentConnectionSelection;
}
export interface ExternalAgentSendInput { requestId: string; text: string }
export interface ExternalAgentContinueInput { requestId: string }

export interface ExternalAgentEvent {
  brainId: string;
  agent: ExternalAgentSummary;
  message?: ExternalAgentMessage;
  tool?: ExternalAgentToolEvent;
  /** Uncommitted streaming text, never a success or durable-message claim. */
  delta?: string;
}

export interface ExternalAgentApi {
  start(brainId: string, input: ExternalAgentStartInput): Promise<ExternalAgentSummary>;
  send(brainId: string, agentId: string, input: ExternalAgentSendInput): Promise<ExternalAgentSummary>;
  steer(brainId: string, agentId: string, input: ExternalAgentSendInput): Promise<ExternalAgentSummary>;
  continue(brainId: string, agentId: string, input: ExternalAgentContinueInput): Promise<ExternalAgentSummary>;
  approve(brainId: string, agentId: string, approvalToken: string): Promise<ExternalAgentSummary>;
  cancel(brainId: string, agentId: string): Promise<ExternalAgentSummary>;
  list(brainId: string): Promise<ExternalAgentSummary[]>;
  history(brainId: string, agentId: string): Promise<ExternalAgentHistory>;
  onEvent?(listener: (event: ExternalAgentEvent) => void): () => void;
}
