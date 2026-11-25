import { checkedChatOutputDelivery, type ChatOutputDelivery } from "./chatOutputDelivery";

/** Identity/metadata only; actual Main/Worker objects issue review authority. */
export type ChatOutputRamSource = Readonly<{ kind: "committed-body"; delivery: Readonly<ChatOutputDelivery> }> |
  Readonly<{ kind: "retained-output"; originalRequestId: string; originalMethod: ChatOutputDelivery["originalMethod"];
    turnId: string; inputSha256: string; executionId: string | null; resumeId: string }>;
export interface ChatOutputRamQuery {
  readonly format: "omni-chat-output-ram-source"; readonly version: 1;
  readonly brainId: string; readonly storagePath: string; readonly source: ChatOutputRamSource;
}
export interface ChatOutputRamAuthorityData {
  readonly format: "omni-chat-output-ram-source-ack"; readonly version: 1; readonly brainId: string;
  readonly sourceSha256: string; readonly policySha256: string; readonly reviewKey: string;
  readonly workerPid: number; readonly budget: number; readonly epoch: number; readonly mainPid: number; readonly mainSession: string;
}
export interface ChatOutputRamReviewBody {
  readonly kind: "increase" | "restoration"; readonly sourceSha256: string; readonly policySha256: string;
  readonly oldEpoch: number; readonly newEpoch: number; readonly oldBudget: number; readonly newBudget: number;
  readonly ramPercent: number; readonly mainPid: number; readonly mainSession: string; readonly workerPid: number;
}
export function chatOutputRamCanonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(chatOutputRamCanonical).join(",")}]`;
  if (value && typeof value === "object") return `{${Object.keys(value).sort().map(key =>
    `${JSON.stringify(key)}:${chatOutputRamCanonical((value as Record<string, unknown>)[key])}`).join(",")}}`;
  return JSON.stringify(value);
}
export function checkedChatOutputRamAuthority(value: unknown): Readonly<ChatOutputRamAuthorityData> {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("RAM source has no exact Worker metadata acknowledgement.");
  const row = value as Record<string, unknown>, fields = ["format", "version", "brainId", "sourceSha256", "policySha256", "reviewKey", "workerPid", "budget", "epoch", "mainPid", "mainSession"];
  if (Object.keys(row).sort().join(",") !== fields.sort().join(",") || row.format !== "omni-chat-output-ram-source-ack" || row.version !== 1 ||
      typeof row.brainId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(row.brainId) ||
      ["sourceSha256", "policySha256", "reviewKey"].some(key => typeof row[key] !== "string" || !/^[a-f0-9]{64}$/.test(row[key] as string)) ||
      ["workerPid", "mainPid", "budget", "epoch"].some(key => !Number.isSafeInteger(row[key]) || Number(row[key]) < 1) ||
      typeof row.mainSession !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(row.mainSession))
    throw new Error("RAM source changed its exact original policy/epoch acknowledgement.");
  return Object.freeze({ ...row }) as unknown as Readonly<ChatOutputRamAuthorityData>;
}
export function checkedChatOutputRamQuery(value: ChatOutputRamQuery): ChatOutputRamQuery {
  if (!value || value.format !== "omni-chat-output-ram-source" || value.version !== 1 || !value.storagePath ||
      Object.keys(value).sort().join(",") !== "brainId,format,source,storagePath,version") throw new Error("RAM query changed its exact source fields.");
  const source = value.source;
  if (source.kind === "committed-body") {
    if (Object.keys(source).sort().join(",") !== "delivery,kind") throw new Error("RAM query changed its actual committed source fields.");
    checkedChatOutputDelivery(source.delivery, value.brainId);
  } else if (source.kind !== "retained-output" || Object.keys(source).sort().join(",") !== "executionId,inputSha256,kind,originalMethod,originalRequestId,resumeId,turnId")
    throw new Error("RAM query has no exact retained source kind.");
  return value;
}
