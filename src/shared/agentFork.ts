import type { BrainDocument } from "./types";

export interface AgentForkSettings {
  agentForkEnabled: boolean;
  agentMaxConcurrent: number;
  agentBranchOverrideEnabled: boolean;
}

export interface AgentForkPolicy {
  settings: AgentForkSettings;
  /** Host-issued SHA-256 revision of these three operational settings only. */
  revision: string;
}

export interface AgentForkSettingsUpdate {
  settings: AgentForkSettings;
  expectedRevision: string;
}

/** Agent slots exclude the main brain. Capacity is an estimate, not a new grant. */
export interface AgentForkStatus {
  brainId: string;
  rootBrainId: string;
  enabled: boolean;
  maxConcurrent: number;
  /** Occupied leases, including suspended children until verified cleanup. */
  activeAgents: number;
  capacity: number | null;
  availableSlots: number;
  allocationBytes: number | null;
  estimatedAgentBytes: number | null;
  /** Admission/continuation is blocked; this is not an Unload acknowledgement. */
  paused: boolean;
  reason?: string;
  canReduceAgents: boolean;
  /** Current main-brain policy, or null while it cannot be verified. */
  policy: AgentForkPolicy | null;
}

export interface AgentForkApi {
  native?: import("./nativeAgents").NativeAgentsApi;
  status(brainId: string): Promise<AgentForkStatus>;
  resume(brainId: string): Promise<AgentForkStatus>;
  configure(brainId: string, request: AgentForkSettingsUpdate): Promise<BrainDocument>;
  onChange?(listener: (status: AgentForkStatus) => void): () => void;
}
