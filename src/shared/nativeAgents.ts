import type { AgentMergePreview, ArchitectureChoice } from "./types";

export interface NativeAgentSummary {
  id: string;
  parentId: string;
  name: string;
  rootId: string;
  architecture: ArchitectureChoice;
  state: "running" | "idle" | "unknown";
  kind: "native";
}
export interface NativeAgentMessageReceipt { childId: string; turnId: string; text: string; messageId?: string }
export interface AgentParentMessage {
  id: string; senderId: string; senderKind: "native" | "helper"; parentId: string; text: string;
  forkFrom?: "self" | "parent";
  state: "queued" | "dispatching" | "steered" | "delivered" | "interrupted";
}
export interface NativeAgentJobBase {
  id: string;
  requestId: string;
  parentId: string;
  childId: string;
  createdAt: string;
  updatedAt: string;
  detail?: string;
  error?: string;
  cancellationRequested?: boolean;
}
export interface NativeAgentMessageJob extends NativeAgentJobBase {
  kind: "message";
  text: string;
  state: "queued" | "sending" | "complete" | "failed" | "interrupted" | "cancelled";
  reply?: NativeAgentMessageReceipt;
}
export interface NativeAgentMergeJob extends NativeAgentJobBase {
  kind: "merge";
  state: "queued" | "previewing" | "applying" | "applied" | "failed" | "interrupted" | "cancelled";
  preview?: AgentMergePreview;
  result?: { brainId: string; updatedAt: string };
  sourceRetained: true;
  mergePolicy: "existing-reviewed-native-overlay";
}
export type NativeAgentJob = NativeAgentMessageJob | NativeAgentMergeJob;
export interface NativeAgentCoordinatorEvent { parentId: string; job?: NativeAgentJob; error?: string }
export interface NativeAgentsApi {
  list(parentId: string): Promise<NativeAgentSummary[]>;
  message(parentId: string, childId: string, input: { requestId: string; text: string }): Promise<NativeAgentMessageJob>;
  queueMerge(parentId: string, childId: string, input: { requestId: string }): Promise<NativeAgentMergeJob>;
  status(parentId: string, jobId: string): Promise<NativeAgentJob>;
  jobs(parentId: string): Promise<NativeAgentJob[]>;
  cancel(parentId: string, jobId: string): Promise<NativeAgentJob>;
  onEvent?(listener: (event: NativeAgentCoordinatorEvent) => void): () => void;
}
