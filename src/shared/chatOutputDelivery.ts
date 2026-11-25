/** Closed identity only. Serialized data never issues result/source custody. */
export interface ChatOutputDelivery {
  format: "omni-chat-result-delivery";
  version: 1;
  brainId: string;
  originalRequestId: string;
  originalMethod: "chat" | "resume_chat" | "resume_inherited_chat";
  turnId: string;
  inputSha256: string;
  executionId: string | null;
  turnReceiptSha256: string;
  parentSha256: string;
  resultSha256: string;
}

const identifier = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const digest = /^[a-f0-9]{64}$/;
const fields = ["format", "version", "brainId", "originalRequestId", "originalMethod", "turnId", "inputSha256",
  "executionId", "turnReceiptSha256", "parentSha256", "resultSha256"] as const;
const record = (value: unknown): Record<string, unknown> => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Chat output delivery needs its exact source record.");
  return value as Record<string, unknown>;
};
const exact = (value: Record<string, unknown>, names: readonly string[]): boolean =>
  Object.keys(value).sort().join(",") === [...names].sort().join(",");

export function checkedChatOutputDelivery(value: unknown, brainId?: string): Readonly<ChatOutputDelivery> {
  const row = record(value);
  if (!exact(row, fields) || row.format !== "omni-chat-result-delivery" || row.version !== 1 ||
      ["brainId", "originalRequestId", "turnId"].some(key => typeof row[key] !== "string" || !identifier.test(row[key] as string)) ||
      brainId !== undefined && row.brainId !== brainId ||
      typeof row.originalMethod !== "string" || !["chat", "resume_chat", "resume_inherited_chat"].includes(row.originalMethod) ||
      ["inputSha256", "turnReceiptSha256", "parentSha256", "resultSha256"].some(key => typeof row[key] !== "string" || !digest.test(row[key] as string)) ||
      !(row.executionId === null || typeof row.executionId === "string" && identifier.test(row.executionId)) ||
      (row.originalMethod === "resume_inherited_chat") !== (row.executionId !== null)) {
    throw new Error("Chat output delivery changed its actual original request/turn/root source.");
  }
  return Object.freeze({ ...row }) as unknown as Readonly<ChatOutputDelivery>;
}

export function sameChatOutputDelivery(left: Readonly<ChatOutputDelivery>, right: Readonly<ChatOutputDelivery>): boolean {
  return fields.every(key => left[key] === right[key]);
}

export function chatOutputDeliveryKey(value: Readonly<ChatOutputDelivery>): string {
  const target = checkedChatOutputDelivery(value);
  return JSON.stringify(fields.map(key => target[key]));
}

export function checkedChatOutputRetry(value: unknown, expected: Readonly<ChatOutputDelivery>): unknown {
  const row = record(value);
  if (!exact(row, [...fields, "result"]) || row.format !== "omni-chat-result-delivery-ack")
    throw new Error("Chat output retry has no exact original result acknowledgement.");
  const { result, ...header } = row;
  if (!sameChatOutputDelivery(checkedChatOutputDelivery({ ...header, format: "omni-chat-result-delivery" }), expected) ||
      !sameChatOutputDelivery(checkedChatOutputDelivery(record(result).chatDelivery), expected))
    throw new Error("Chat output retry selected another original result.");
  return result;
}

export function checkedChatOutputReceipt(value: unknown, expected: Readonly<ChatOutputDelivery>): void {
  const row = record(value);
  if (!exact(row, [...fields, "retired"]) || row.format !== "omni-chat-result-delivery-receipt-ack" || row.retired !== true)
    throw new Error("Chat output has no actual durable Main receipt acknowledgement.");
  const { retired: _retired, ...header } = row;
  if (!sameChatOutputDelivery(checkedChatOutputDelivery({ ...header, format: "omni-chat-result-delivery" }), expected))
    throw new Error("Chat output Main receipt acknowledged another original result.");
}
