import { createHash } from "node:crypto";
import type { AgentForkPolicy, AgentForkSettings, AgentForkSettingsUpdate } from "../shared/agentFork";

/** One operational policy revision shared by status reads and atomic saves. */
export function agentForkPolicy(config: Partial<AgentForkSettings>): AgentForkPolicy {
  if (!config || typeof config !== "object" || Array.isArray(config)) throw new Error("Agent policy is unavailable.");
  const settings: AgentForkSettings = {
    agentForkEnabled: config.agentForkEnabled ?? false,
    agentMaxConcurrent: config.agentMaxConcurrent ?? 1,
    agentBranchOverrideEnabled: config.agentBranchOverrideEnabled ?? false
  };
  if (typeof settings.agentForkEnabled !== "boolean" || typeof settings.agentBranchOverrideEnabled !== "boolean" ||
      !Number.isSafeInteger(settings.agentMaxConcurrent) || settings.agentMaxConcurrent < 1)
    throw new Error("Agent settings need explicit enabled options and a positive whole-number maximum.");
  const revision = createHash("sha256").update(JSON.stringify(["omni-agent-policy-v1", settings.agentForkEnabled,
    settings.agentMaxConcurrent, settings.agentBranchOverrideEnabled])).digest("hex");
  return Object.freeze({ settings: Object.freeze(settings), revision });
}

export function requireAgentForkSettingsUpdate(value: unknown): AgentForkSettingsUpdate {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Review current agent settings before saving.");
  const request = value as Record<string, unknown>;
  if (Object.keys(request).some(key => !["settings", "expectedRevision"].includes(key)) ||
      typeof request.expectedRevision !== "string" || !/^[a-f0-9]{64}$/.test(request.expectedRevision))
    throw new Error("A current agent settings revision is required before saving.");
  const selected = request.settings;
  if (!selected || typeof selected !== "object" || Array.isArray(selected)) throw new Error("Invalid agent settings.");
  const settings = selected as Record<string, unknown>;
  if (Object.keys(settings).length !== 3 || Object.keys(settings).some(key => !["agentForkEnabled", "agentMaxConcurrent", "agentBranchOverrideEnabled"].includes(key)) ||
      typeof settings.agentForkEnabled !== "boolean" || typeof settings.agentBranchOverrideEnabled !== "boolean" ||
      typeof settings.agentMaxConcurrent !== "number" || !Number.isSafeInteger(settings.agentMaxConcurrent) || settings.agentMaxConcurrent < 1)
    throw new Error("Invalid agent settings.");
  return { expectedRevision: request.expectedRevision, settings: agentForkPolicy(settings as unknown as AgentForkSettings).settings };
}

export class AgentForkPolicyConflictError extends Error {
  readonly code = "AGENT_FORK_SETTINGS_CHANGED";
  constructor() {
    super("Agent settings changed in another window. Review the latest values and save again; your stale changes were not applied.");
    this.name = "AgentForkPolicyConflictError";
  }
}
