import { checkedChatOutputRamAuthority, type ChatOutputRamAuthorityData, type ChatOutputRamReviewBody } from "./chatOutputRam";

export interface BestWorkCheckpointRamQuery {
  readonly format: "omni-best-work-checkpoint-ram-source";
  readonly version: 1;
  readonly brainId: string;
  readonly storagePath: string;
  readonly source: Readonly<{ kind: "selected-start"; turnId: string; checkpointId: string;
    actionId: string; inheritedExecutionId: string | null }>;
}
export type BestWorkCheckpointRamAuthority = Readonly<Omit<ChatOutputRamAuthorityData, "format"> & {
  format: "omni-best-work-checkpoint-ram-source-ack";
}>;

export function checkedBestWorkCheckpointRamAuthority(value: unknown): BestWorkCheckpointRamAuthority {
  if (!value || typeof value !== "object" || Array.isArray(value) ||
      (value as Record<string, unknown>).format !== "omni-best-work-checkpoint-ram-source-ack")
    throw new Error("Best Work RAM source has no exact Worker acknowledgement.");
  const checked = checkedChatOutputRamAuthority({ ...value, format: "omni-chat-output-ram-source-ack" });
  return Object.freeze({ ...checked, format: "omni-best-work-checkpoint-ram-source-ack" });
}

export function requireBestWorkCheckpointRamAck(value: unknown, query: BestWorkCheckpointRamQuery,
  token: string, body: ChatOutputRamReviewBody): void {
  const row = value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};
  if (Object.keys(row).sort().join(",") !== "brainId,budget,epoch,format,kind,reviewToken,sourceSha256,version" ||
      row.format !== "omni-best-work-checkpoint-ram-review-ack" || row.version !== 1 || row.brainId !== query.brainId ||
      row.kind !== body.kind || row.reviewToken !== token || row.sourceSha256 !== body.sourceSha256 ||
      row.epoch !== body.newEpoch || row.budget !== body.newBudget)
    throw new Error("Best Work RAM change needs its exact signed Worker acknowledgement.");
}
