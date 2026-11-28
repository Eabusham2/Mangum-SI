import type { FreshAttentionBoundary } from "../shared/types";

export const MINI_CONNECTED_ATTENTION_FIELD = "fresh_attention_boundary";
const FIELDS = ["format", "formatVersion", "operationId", "epoch", "createdAt", "messagesPreserved", "tracesPreserved", "synapsesPreserved",
  "replayEntries", "parameterChecksum", "fastSynapseChecksum", "substrateContentSha256", "cleared"] as const;
const CLEARED = ["recentTokens", "currentPromptTokens", "residentWorkingMemory", "pagedWorkingMemory", "lifecycleScratch", "activeFocus",
  "activatedNeurons", "recalledAssemblies", "substrateEligibilityTraces", "liquidStateUnits", "rawHistoryMessages", "automaticTraceInfluence",
  "recallAuditEntries", "noveltyStreak", "legacyRawAttentionOverlay", "routerMembraneUnits", "routerSpikeUnits", "routerPreTraceUnits", "routerPostTraceUnits"] as const;
const record = (value: unknown): Record<string, unknown> | undefined => value && typeof value === "object" && !Array.isArray(value)
  ? value as Record<string, unknown> : undefined;
const closed = (value: Record<string, unknown>, keys: readonly string[]) => Object.keys(value).length === keys.length && keys.every(key => Object.hasOwn(value, key));
const count = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
const sha = (value: unknown) => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);

export function checkedMiniConnectedFreshAttention(raw: unknown): FreshAttentionBoundary {
  const value = record(raw), cleared = record(value?.cleared);
  if (!value || !cleared || !closed(value, FIELDS) || !closed(cleared, CLEARED) || !CLEARED.every(key => count(cleared[key])) ||
      value.format !== "omni-fresh-attention-boundary" || value.formatVersion !== 1 || !count(value.epoch) || value.epoch < 1 ||
      typeof value.operationId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(value.operationId) || typeof value.createdAt !== "string" ||
      !Number.isFinite(Date.parse(value.createdAt)) || ![value.messagesPreserved, value.tracesPreserved, value.synapsesPreserved, value.replayEntries].every(count) ||
      ![value.parameterChecksum, value.fastSynapseChecksum, value.substrateContentSha256].every(sha))
    throw new Error("Connected Mini Fresh Attention has no exact committed attention boundary.");
  return value as unknown as FreshAttentionBoundary;
}
