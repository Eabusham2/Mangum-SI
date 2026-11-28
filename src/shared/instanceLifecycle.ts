/** Explicit learned-runtime lifecycle. Suspension is not chat cancellation. */
export type InstanceLifecyclePhase =
  | "unloaded" | "checking" | "loading" | "loaded"
  | "suspending" | "suspended" | "resuming" | "error";

export interface InstanceResumeFrontier {
  checkpointId: string;
  turnId: string;
  inputSha256: string;
  lastStreamSequence: number;
  sampledTokens: number;
  publishedTokens: number;
  phase: "native-text-token-boundary" | "native-private-search-boundary" | "native-chat-finalization-boundary";
  exactSupportedResume: true;
}

/** Neither phase grants a host effect or can activate another task scope. */
export function isLocalNonEffectResumeFrontier(frontier: InstanceResumeFrontier): boolean {
  return frontier.exactSupportedResume === true &&
    typeof frontier.checkpointId === "string" && /^[a-f0-9]{32}$/.test(frontier.checkpointId) &&
    typeof frontier.turnId === "string" && /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(frontier.turnId) &&
    typeof frontier.inputSha256 === "string" && /^[a-f0-9]{64}$/.test(frontier.inputSha256) &&
    Number.isSafeInteger(frontier.lastStreamSequence) && frontier.lastStreamSequence >= 0 &&
    (frontier.phase === "native-private-search-boundary" ? frontier.sampledTokens === 0 && frontier.publishedTokens === 0 :
      frontier.phase === "native-chat-finalization-boundary" &&
      Number.isSafeInteger(frontier.sampledTokens) && Number.isSafeInteger(frontier.publishedTokens) &&
      frontier.publishedTokens >= 0 && frontier.publishedTokens <= frontier.sampledTokens);
}

export interface InstanceReconnectRequirement {
  id: string;
  kind: "microphone" | "camera" | "screen" | "browser" | "remote-session" | "tool";
  label: string;
  reason: string;
  permissionRequired: boolean;
}

/** Exact ancestral frontiers execute through their registered regional owners. */
export interface InstanceInheritedExecutions {
  format: "omni-connected-execution-queue";
  pending: number;
  rootMutationHeld: boolean;
  activeExecutionId: string | null;
  minimumContextTokens: number;
  entries: Array<{ id: string; turnId: string; parentId: string;
    status: "queued" | "suspended" | "complete" | "stopped";
    backend: string; publishedText: string }>;
}

export interface InstanceLifecycleState {
  brainId: string;
  phase: InstanceLifecyclePhase;
  /** Off until the user explicitly opts in. */
  autoLoad: boolean;
  revision: number;
  updatedAt: string;
  learnedRuntimeResident: boolean;
  /** Latest Main-owned native observation. Missing is unknown, never zero. */
  minimumContextTokens?: number;
  resume?: InstanceResumeFrontier;
  /** A selected neural visual frame cannot release its saved reply via Auto-load. */
  explicitResumeRequired?: true;
  resumeCompatibility?: { compatible: boolean; reason?: string };
  inheritedExecutions?: InstanceInheritedExecutions;
  pausedJobIds: string[];
  reconnect: InstanceReconnectRequirement[];
  /** Waiting for a named safe boundary is not an unloaded success. */
  waitingFor?: { kind: "native-boundary" | "external-effect" | "checkpoint" | "resources"; label: string };
  error?: { code: string; message: string; recoverable: boolean };
}

export interface InstanceLoadRequest { brainId: string; expectedCheckpointId?: string; automatic?: true; }
export interface InstanceUnloadRequest { brainId: string; }
export interface InstanceAutoLoadRequest { brainId: string; enabled: boolean; }
