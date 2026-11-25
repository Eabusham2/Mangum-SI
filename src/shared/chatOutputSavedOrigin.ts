/** Closed transport data only. Actual pending-RPC and saved-file capabilities
 * are required separately; these records never grant neural work or effects. */
export interface ChatOutputSavedOriginAttempt {
  format: "omni-chat-saved-origin-attempt"; version: 1;
  attemptNonce: string; brainId: string; checkpointId: string;
  sourceParentSha256: string; manifestSha256: string;
}
export interface ChatOutputSavedOriginRefusal {
  format: "omni-chat-saved-origin-refusal"; version: 1;
  attemptNonce: string; requestId: string; method: "resume_chat"; brainId: string; checkpointId: string;
  sourceParentSha256: string; manifestSha256: string;
  stage: "before-source-and-finisher"; cleanup: "settled";
}
export const CHAT_OUTPUT_SAVED_ORIGIN_REFUSAL_CODE = -32026;
export function checkedChatOutputSavedOriginRefusal(value: unknown): Readonly<ChatOutputSavedOriginRefusal> {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Saved-origin refusal has no closed record.");
  const row = value as Record<string, unknown>, fields = ["format", "version", "attemptNonce", "requestId", "method", "brainId",
    "checkpointId", "sourceParentSha256", "manifestSha256", "stage", "cleanup"];
  const id = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/, sha = /^[a-f0-9]{64}$/;
  if (Object.keys(row).length !== fields.length || fields.some(field => !Object.hasOwn(row, field)) ||
      row.format !== "omni-chat-saved-origin-refusal" || row.version !== 1 || row.method !== "resume_chat" ||
      row.stage !== "before-source-and-finisher" || row.cleanup !== "settled" ||
      ["requestId", "brainId"].some(field => typeof row[field] !== "string" || !id.test(row[field] as string)) ||
      ["attemptNonce", "sourceParentSha256", "manifestSha256"].some(field => typeof row[field] !== "string" || !sha.test(row[field] as string)) ||
      typeof row.checkpointId !== "string" || !/^[a-f0-9]{32}$/.test(row.checkpointId))
    throw new Error("Saved-origin refusal changed its exact pre-finisher transport shape.");
  return Object.freeze({ ...row }) as unknown as Readonly<ChatOutputSavedOriginRefusal>;
}
