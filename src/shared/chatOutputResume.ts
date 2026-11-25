import type { ChatOutputDelivery } from "./chatOutputDelivery";

/** Closed identity only. It cannot issue a Main/Worker continuation owner. */
export interface ChatOutputResume {
  readonly format: "omni-chat-output-resume";
  readonly version: 1;
  readonly brainId: string;
  readonly storagePath: string;
  readonly originalRequestId: string;
  readonly originalMethod: ChatOutputDelivery["originalMethod"];
  readonly turnId: string;
  readonly inputSha256: string;
  readonly executionId: string | null;
  readonly resumeId: string;
}

const fields = ["format", "version", "brainId", "storagePath", "originalRequestId", "originalMethod", "turnId", "inputSha256", "executionId", "resumeId"] as const;
const identifier = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/, sha = /^[a-f0-9]{64}$/, resume = /^[a-f0-9]{32}$/;
export function checkedChatOutputResume(value: unknown): Readonly<ChatOutputResume> {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Chat output resume needs its closed original identity.");
  const row = value as Record<string, unknown>;
  if (Object.keys(row).sort().join(",") !== [...fields].sort().join(",") || row.format !== "omni-chat-output-resume" || row.version !== 1 ||
      ["brainId", "originalRequestId", "turnId"].some(key => typeof row[key] !== "string" || !identifier.test(row[key] as string)) ||
      typeof row.storagePath !== "string" || !row.storagePath || row.storagePath.includes("\0") ||
      typeof row.originalMethod !== "string" || !["chat", "resume_chat", "resume_inherited_chat"].includes(row.originalMethod) ||
      typeof row.inputSha256 !== "string" || !sha.test(row.inputSha256) || typeof row.resumeId !== "string" || !resume.test(row.resumeId) ||
      !(row.executionId === null || typeof row.executionId === "string" && identifier.test(row.executionId)) ||
      (row.originalMethod === "resume_inherited_chat") !== (row.executionId !== null))
    throw new Error("Chat output resume changed its exact original request/turn/source identity.");
  return Object.freeze({ ...row }) as unknown as Readonly<ChatOutputResume>;
}

export function sameChatOutputResume(left: Readonly<ChatOutputResume>, right: Readonly<ChatOutputResume>): boolean {
  return fields.every(field => left[field] === right[field]);
}
