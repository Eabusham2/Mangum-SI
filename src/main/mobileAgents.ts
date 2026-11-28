import type { ExternalAgentSummary } from "../shared/externalAgents";
import type { NativeAgentJob, NativeAgentSummary } from "../shared/nativeAgents";
import type { ExternalAgentService } from "./externalAgentService";
import type { CompanionNativeMergePreview, NativeAgentCoordinator } from "./nativeAgentCoordinator";
import type { StudioNativeForkOrigin } from "./studioNativeFork";
import type { BrainDocument } from "../shared/types";

export interface MobileAgentsHost {
  native: Pick<NativeAgentCoordinator, "list" | "jobs" | "canMessage" | "messageCompanion" | "stopCompanionMessage" |
    "previewCompanionMerge" | "queueCompanionMerge" | "stopCompanionMerge" | "ownsCompanionMerge">;
  helper: Pick<ExternalAgentService, "list" | "cancel">;
  createFork?(brainId: string, name: string, operationId: string, origin: StudioNativeForkOrigin):
    Promise<Pick<BrainDocument, "id" | "name" | "lineage">>;
}

type Command = { command: "message-native"; childId: string; requestId: string; text: string }
  | { command: "stop-native-message"; jobId: string }
  | { command: "review-native-merge"; childId: string }
  | { command: "confirm-native-merge"; childId: string; reviewId: string }
  | { command: "stop-native-merge"; jobId: string }
  | { command: "stop-helper"; helperId: string }
  | { command: "create-native-fork"; reviewId: string; name: string };

const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/u;
const id = (value: unknown): value is string => typeof value === "string" && ID.test(value);
const hasFields = (value: Record<string, unknown>, names: string[]) =>
  Object.keys(value).length === names.length && names.every(key => Object.hasOwn(value, key));

export function checkedMobileAgentCommand(body: Record<string, unknown>): Command | undefined {
  const { command, childId, requestId, text, jobId, helperId } = body;
  if (body.confirmed !== true) return;
  if (command === "message-native" && hasFields(body, ["command", "confirmed", "childId", "requestId", "text"]) &&
      id(childId) && id(requestId) && typeof text === "string" && text.trim() && !text.includes("\0") &&
      Buffer.byteLength(text) <= 4096) return { command, childId, requestId, text: text.trim() };
  if (command === "stop-native-message" && hasFields(body, ["command", "confirmed", "jobId"]) && id(jobId))
    return { command, jobId };
  if (command === "review-native-merge" && hasFields(body, ["command", "confirmed", "childId"]) && id(childId))
    return { command, childId };
  if (command === "confirm-native-merge" && hasFields(body, ["command", "confirmed", "childId", "reviewId"]) && id(childId) && id(body.reviewId))
    return { command, childId, reviewId: body.reviewId };
  if (command === "stop-native-merge" && hasFields(body, ["command", "confirmed", "jobId"]) && id(jobId))
    return { command, jobId };
  if (command === "stop-helper" && hasFields(body, ["command", "confirmed", "helperId"]) && id(helperId))
    return { command, helperId };
  if (command === "create-native-fork" && hasFields(body, ["command", "confirmed", "reviewId", "name"]) &&
      id(body.reviewId) && typeof body.name === "string" && body.name.length <= 120 &&
      body.name.trim() && !/[\u0000-\u001f\u007f]/u.test(body.name))
    return { command, reviewId: body.reviewId, name: body.name.trim() };
}

export function mobileNativeAgent(row: NativeAgentSummary) {
  return { id: row.id, name: row.name.slice(0, 120), state: row.state };
}

export function mobileAgentJob(row: NativeAgentJob, mergeOwned = false) {
  return { id: row.id, childId: row.childId, kind: row.kind, state: row.state, updatedAt: row.updatedAt,
    canStop: !row.cancellationRequested && (row.kind === "message" ? ["queued", "sending"].includes(row.state)
      : mergeOwned && ["queued", "previewing"].includes(row.state)) };
}

export function mobileNativeMergeReview(review: CompanionNativeMergePreview, reviewId: string, expiresAt: number) {
  const { parentId, childId, sourceName, targetName, preview } = review;
  const { newConcepts, newIdeas, newSynapses, newEvidence, newFiles, fileBytes, learnedMiniRoles } = preview;
  const retainedContextAdded = preview.substrate.retainedContext?.addedTokens ?? 0;
  const conflicts = preview.conflicts.length;
  if ([newConcepts, newIdeas, newSynapses, newEvidence, newFiles, fileBytes, retainedContextAdded, learnedMiniRoles ?? 0].some(value =>
    !Number.isSafeInteger(value) || value < 0)) throw new Error("Unverified native merge counts.");
  return { id: reviewId, parentId, childId, sourceName: sourceName.slice(0, 120), targetName: targetName.slice(0, 120),
    expiresAt: new Date(expiresAt).toISOString(), newConcepts, newIdeas, newSynapses, newEvidence, newFiles, fileBytes, retainedContextAdded,
    ...(learnedMiniRoles === undefined ? {} : { learnedMiniRoles }), conflicts, canApply: conflicts === 0 && learnedMiniRoles !== 0,
    sourceRetained: true, weightsAveraged: false };
}

export function mobileHelper(row: ExternalAgentSummary) {
  // Never return connection configuration, provider material, text or pending approvals.
  return { id: row.id, channel: row.selection.channel, state: row.state, updatedAt: row.updatedAt,
    canStop: ["queued", "running", "waiting-tool", "waiting-approval", "waiting"].includes(row.state) };
}

export function recentMobileAgentRows<T extends { canStop: boolean; updatedAt: string }>(rows: T[]): T[] {
  return rows.sort((a, b) => Number(b.canStop) - Number(a.canStop) || b.updatedAt.localeCompare(a.updatedAt)).slice(0, 100);
}
