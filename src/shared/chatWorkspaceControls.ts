import type { BrainConfig, BrainSummary, HardwareTier } from "./types";
import type { FullMergeProgress, FullMergeStartRequest } from "./fullMerge";
import type { DeviceResourceAllocation } from "./deviceResources";

export interface ChatResourcePatch {
  systemRamMode?: BrainConfig["systemRamMode"];
  systemRamSharePercent?: number;
  workingMemoryMode?: BrainConfig["workingMemoryMode"];
  contextWindowTokens?: number;
  ramAllocations?: DeviceResourceAllocation[];
}
export interface ChatResourceOperation {
  format: "omni-chat-resource-operation";
  id: string;
  brainId: string;
  state: "queued" | "applying" | "applied" | "failed" | "cancelled" | "interrupted";
  expectedConfigSha256: string;
  reviewedConfigSha256: string;
  appliedConfigSha256?: string;
  cancellationRequested?: boolean;
  updatedAt: string;
  error?: string;
  modelLoadedByAction: false;
  /** Optional Main-owned settings adapter; never code, a grant or a replay command. */
  settingOperation?: string;
  /** Public result from a Main-owned settings adapter, never an execution grant. */
  result?: unknown;
}
export interface ChatMergeParent {
  brainId: string;
  identitySha256: string;
  configSha256: string;
  name: string;
}
export interface ChatMergeReview {
  format: "omni-chat-merge-review";
  id: string;
  operationId: string;
  brainId: string;
  parents: ChatMergeParent[];
  summaries: BrainSummary[];
  config: BrainConfig;
  hardwareTier: HardwareTier;
  expiresAt: string;
}
export interface ChatMergeReceipt {
  format: "omni-chat-merge-request";
  id: string;
  operationId: string;
  brainId: string;
  state: "awaiting-human-confirmation" | "starting" | "expired" | "failed" | FullMergeProgress["state"];
  parentIds: string[];
  updatedAt: string;
  error?: string;
  progress?: FullMergeProgress;
  parentsPreserved: true;
}
export interface ChatWorkspaceControlApi {
  resourceStatus(brainId: string, operationId: string): Promise<ChatResourceOperation>;
  mergeReview(brainId: string, reviewId: string): Promise<ChatMergeReview>;
  confirmMerge(brainId: string, reviewId: string, request: FullMergeStartRequest): Promise<ChatMergeReceipt>;
  mergeStatus(brainId: string, reviewId: string): Promise<ChatMergeReceipt>;
}

const object = (properties: Record<string, unknown>, required = Object.keys(properties)) => ({
  type: "object", additionalProperties: false, properties, required
});
const hash = { type: "string", pattern: "^[a-f0-9]{64}$" };
const id = { type: "string", minLength: 1, maxLength: 128 };
export function chatWorkspaceToolSchemas(): Record<string, Record<string, Record<string, unknown>>> {
  const patch = object({
    systemRamMode: { type: "string", enum: ["auto", "manual"] },
    systemRamSharePercent: { type: "number", minimum: 30, maximum: 100 },
    workingMemoryMode: { type: "string", enum: ["auto", "extended", "manual"] },
    contextWindowTokens: { type: "integer", minimum: 8 },
    ramAllocations: { type: "array", items: object({ deviceId: id, enabled: { type: "boolean" },
      mode: { type: "string", enum: ["auto", "manual"] }, percent: { type: "number", minimum: 0, maximum: 100 },
      autoIncrease: { type: "boolean" } }) }
  }, []);
  return {
    "studio.resources": {
      inspect: object({}), review: object({ expectedConfigSha256: hash, patch }),
      apply: object({ reviewId: id, expectedConfigSha256: hash }),
      status: object({ operationId: id }), cancel: object({ operationId: id })
    },
    "studio.merge": {
      parents: object({}), prepare: object({ parents: { type: "array", minItems: 2,
        items: object({ brainId: id, identitySha256: hash, configSha256: hash }) }, name: { type: "string", minLength: 1, maxLength: 120 } }),
      status: object({ reviewId: id })
    }
  };
}
