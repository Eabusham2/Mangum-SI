import type { BrainRepository } from "./brainRepository";
import { createHash } from "node:crypto";
import { isDeepStrictEqual } from "node:util";
import type {
  ChatTaskAttachmentHandle,
  ChatTaskAttachmentReadResult,
  ChatTaskAttachmentResolved,
  ChatTaskAttachmentSelection,
  ChatTaskMediaSelection,
  ChatOutputAttachmentReceipt,
  TaskFolderTraversal
} from "../shared/taskAttachments";
import {
  TaskAttachmentStore,
  inferredMimeType,
  canonicalTaskAttachmentValue,
  type TaskAttachmentPrivateSource,
  type TaskAttachmentStageBytes,
  type TaskAttachmentStagePath
} from "./taskAttachmentStore";
import { TaskAttachmentReadVerifier } from "./taskAttachmentReadVerifier";

const SAFE_ID = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/;

export interface TaskAttachmentActionContext { actionEventId: string }

/** Only an already verified current-task source may become a whole-media selection. */
export function createTaskMediaSelection(brainId: string, turnId: string, context: TaskAttachmentActionContext | undefined,
  attachment: ChatTaskAttachmentResolved, inheritedTask?: ChatTaskMediaSelection["inheritedTask"]): ChatTaskMediaSelection {
  if (!context || !/^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$/.test(context.actionEventId))
    throw new Error("Media inspection requires its actual current action identity.");
  if (attachment.brainId !== brainId || !["image", "audio", "video"].includes(attachment.kind))
    throw new Error("Inspect selects one whole attached image, audio clip, or video; use read for file bytes.");
  const body = { format: "omni-task-media-selection" as const, version: 1 as const, brainId, turnId,
    actionEventId: context.actionEventId, attachment: { ...attachment },
    observation: { state: "pending-native-perception" as const, rawSourceTextInjected: false as const, parametersChanged: false as const },
    ...(inheritedTask ? { inheritedTask: structuredClone(inheritedTask) } : {}) };
  return { ...body, selectionSha256: createHash("sha256").update(canonicalTaskAttachmentValue(body), "utf8").digest("hex") };
}

export function requireWholeTaskMediaArguments(args: Record<string, unknown>): void {
  if (Object.keys(args).some(key => key !== "attachmentId") || args.attachmentId !== undefined && typeof args.attachmentId !== "string")
    throw new Error("Inspect requires a whole selected media attachmentId, not byte ranges, folder members, or host paths.");
}

/** A completed inspect can be queued behind a native boundary. Recheck the
 * exact original Main selection at delivery; never use a path from its body. */
export async function reaffirmTaskMediaSelection(service: Pick<TaskAttachmentService, "execute">,
  brainId: string, turnId: string, args: Record<string, unknown>, context: TaskAttachmentActionContext,
  original: unknown, signal: AbortSignal): Promise<void> {
  requireWholeTaskMediaArguments(args);
  const current = await service.execute(brainId, turnId, "inspect", args, signal, context);
  signal.throwIfAborted();
  if (!isDeepStrictEqual(current, original)) throw new Error("The original task-media selection changed before native delivery.");
}

function requireId(value: string, label: string): string {
  if (!SAFE_ID.test(value)) throw new Error(`Invalid ${label}.`);
  return value;
}

function numberArgument(value: unknown, fallback: number): number {
  if (value === undefined) return fallback;
  if (typeof value !== "number" || !Number.isSafeInteger(value)) throw new Error("Attachment read range must use safe integers.");
  return value;
}

/** Main-owned task attachment registry. Staging bytes never invokes neural ingestion. */
export class TaskAttachmentService {
  private readonly activeStages = new Map<string, AbortController>();

  constructor(private readonly repository: BrainRepository,
    private readonly readVerifier = new TaskAttachmentReadVerifier()) {}

  private async store(brainId: string): Promise<TaskAttachmentStore> {
    const brain = await this.repository.get(requireId(brainId, "attachment brain id"));
    const store = new TaskAttachmentStore(this.repository.brainDirectory(brain.id), brain.id, this.readVerifier);
    await store.initialize();
    return store;
  }

  private stageKey(brainId: string, requestId: string): string {
    return `${requireId(brainId, "attachment brain id")}\0${requireId(requestId, "attachment request id")}`;
  }

  private async stagedOperation<T>(
    brainId: string,
    requestId: string,
    operation: (store: TaskAttachmentStore, signal: AbortSignal) => Promise<T>
  ): Promise<T> {
    const key = this.stageKey(brainId, requestId), store = await this.store(brainId);
    if (this.activeStages.has(key)) throw new Error("This attachment selection is already being staged.");
    const controller = new AbortController();
    this.activeStages.set(key, controller);
    try { return await operation(store, controller.signal); }
    finally { if (this.activeStages.get(key) === controller) this.activeStages.delete(key); }
  }

  async requestHandles(brainId: string, requestId: string): Promise<ChatTaskAttachmentHandle[] | undefined> {
    return (await this.store(brainId)).requestHandles(requireId(requestId, "attachment request id"));
  }

  async stagePaths(
    brainId: string,
    requestId: string,
    paths: readonly TaskAttachmentStagePath[],
    selection: ChatTaskAttachmentSelection,
    signal?: AbortSignal,
    onProgress?: (progress: Readonly<TaskFolderTraversal>) => void
  ): Promise<ChatTaskAttachmentHandle[]> {
    signal?.throwIfAborted();
    const existing = await this.requestHandles(brainId, requestId);
    if (existing) return existing;
    return this.stagedOperation(brainId, requestId, async (store, stageSignal) => {
      const abort = (): void => { this.activeStages.get(this.stageKey(brainId, requestId))?.abort(signal?.reason); };
      signal?.addEventListener("abort", abort, { once: true }); if (signal?.aborted) abort();
      try { return await store.stagePaths(requestId, paths, selection, stageSignal, onProgress); }
      finally { signal?.removeEventListener("abort", abort); }
    });
  }

  async stageBytes(
    brainId: string,
    request: Omit<TaskAttachmentStageBytes, "source"> & { requestId: string; source: TaskAttachmentPrivateSource },
    signal?: AbortSignal
  ): Promise<ChatTaskAttachmentHandle> {
    const existing = await this.requestHandles(brainId, request.requestId);
    if (existing) {
      if (existing.length !== 1) throw new Error("Attachment byte request has a different committed shape.");
      return existing[0]!;
    }
    return this.stagedOperation(brainId, request.requestId, async (store, stageSignal) => {
      const abort = (): void => {
        if (!stageSignal.aborted) (this.activeStages.get(this.stageKey(brainId, request.requestId)))?.abort(signal?.reason);
      };
      signal?.addEventListener("abort", abort, { once: true });
      if (signal?.aborted) abort();
      try { return await store.stageBytes(request.requestId, request, stageSignal); }
      finally { signal?.removeEventListener("abort", abort); }
    });
  }

  cancelStage(brainId: string, requestId: string): boolean {
    const controller = this.activeStages.get(this.stageKey(brainId, requestId));
    if (!controller || controller.signal.aborted) return false;
    controller.abort(new DOMException("Attachment staging cancelled.", "AbortError"));
    return true;
  }

  async list(brainId: string, state?: "staged"): Promise<ChatTaskAttachmentHandle[]> {
    return (await this.store(brainId)).list(false, state);
  }

  async handlesForTurn(brainId: string, turnId: string): Promise<ChatTaskAttachmentHandle[]> {
    return (await this.store(brainId)).handlesForTurn(requireId(turnId, "attachment turn id"));
  }

  async handlesByIds(brainId: string, attachmentIds: readonly string[]): Promise<ChatTaskAttachmentHandle[]> {
    const ids = attachmentIds.map((id) => requireId(id, "attachment id"));
    if (new Set(ids).size !== ids.length) throw new Error("Attachment identities are duplicated.");
    return (await this.store(brainId)).handlesByIds(ids);
  }

  async remove(brainId: string, attachmentId: string): Promise<boolean> {
    return (await this.store(brainId)).removeStaged(requireId(attachmentId, "attachment id"));
  }

  async publishOutputFile(brainId: string, turnId: string, requestId: string, input: {
    path: string; displayName: string; contentSha256: string; bytes: number; originalPath?: string;
  }, signal: AbortSignal, assertCurrent: () => Promise<void>): Promise<ChatOutputAttachmentReceipt> {
    requireId(turnId, "output turn id"); requireId(requestId, "output request id");
    const bindingTurnId = `output-${createHash("sha256").update(JSON.stringify([brainId, turnId, requestId])).digest("hex")}`;
    const store = await this.store(brainId);
    signal.throwIfAborted(); await assertCurrent(); signal.throwIfAborted();
    let handles = await store.requestHandles(bindingTurnId);
    if (!handles) handles = await store.stagePaths(bindingTurnId, [{ path: input.path, displayName: input.displayName,
      mimeType: inferredMimeType(input.displayName), source: { kind: "local-file", selectedAt: new Date().toISOString(),
        outputBinding: { brainId, turnId, requestId, bindingTurnId },
        ...(input.originalPath ? { originalPath: input.originalPath } : {}) } }], "files", signal);
    const selected = handles[0];
    if (handles.length !== 1 || !selected || selected.contentSha256 !== input.contentSha256 || selected.bytes !== input.bytes ||
        selected.displayName !== input.displayName || selected.mimeType !== inferredMimeType(input.displayName))
      throw new Error("Output request was reused for different immutable file bytes or a different name.");
    signal.throwIfAborted(); await assertCurrent(); signal.throwIfAborted();
    await store.bindToTurn(bindingTurnId, [selected.id]);
    const [attachment] = await store.handlesForTurn(bindingTurnId);
    if (!attachment) throw new Error("The retained output binding was not committed.");
    return { format: "omni-chat-output-attachment", version: 1, brainId, turnId, requestId, bindingTurnId,
      attachment, ingestionStarted: false, parametersChanged: false };
  }

  async saveRetainedCopy(brainId: string, attachmentId: string, expectedSha256: string, destination: string): Promise<void> {
    return (await this.store(brainId)).saveRetainedCopy(requireId(attachmentId, "attachment id"), expectedSha256, destination);
  }

  async retainedHandleForUser(brainId: string, attachmentId: string, expectedSha256: string): Promise<ChatTaskAttachmentHandle> {
    return (await this.store(brainId)).retainedHandleForUser(attachmentId, expectedSha256);
  }

  async outputHandleForUser(brainId: string, receipt: ChatOutputAttachmentReceipt): Promise<ChatTaskAttachmentHandle> {
    if (!receipt || receipt.format !== "omni-chat-output-attachment" || receipt.version !== 1) throw new Error("Invalid output receipt.");
    for (const id of [receipt.brainId, receipt.turnId, receipt.requestId]) requireId(id, "output receipt identity");
    const binding = `output-${createHash("sha256").update(JSON.stringify([receipt.brainId, receipt.turnId, receipt.requestId])).digest("hex")}`;
    if (receipt.bindingTurnId !== binding || !receipt.attachment || !/^[a-f0-9]{64}$/.test(receipt.attachment.contentSha256)) throw new Error("Output receipt lost its exact binding.");
    return (await this.store(brainId)).outputHandleForUser(binding, receipt.attachment.contentSha256);
  }

  async bindToTurn(brainId: string, turnId: string, attachmentIds: readonly string[]): Promise<ChatTaskAttachmentResolved[]> {
    return (await this.store(brainId)).bindToTurn(requireId(turnId, "attachment turn id"), attachmentIds);
  }

  async listForTurn(brainId: string, turnId: string): Promise<ChatTaskAttachmentResolved[]> {
    return (await this.store(brainId)).listForTurn(requireId(turnId, "attachment turn id"));
  }

  async resolveForTurn(brainId: string, turnId: string, attachmentId: string, signal?: AbortSignal): Promise<ChatTaskAttachmentResolved> {
    signal?.throwIfAborted();
    return (await this.store(brainId)).resolveForTurn(
      requireId(turnId, "attachment turn id"), requireId(attachmentId, "attachment id"), signal
    );
  }

  async readForTurn(
    brainId: string,
    turnId: string,
    attachmentId: string,
    offset?: number,
    maxBytes?: number,
    signal?: AbortSignal,
    entryPath?: string
  ): Promise<ChatTaskAttachmentReadResult> {
    signal?.throwIfAborted();
    return (await this.store(brainId)).readForTurn(
      requireId(turnId, "attachment turn id"), requireId(attachmentId, "attachment id"),
      numberArgument(offset, 0), numberArgument(maxBytes, 64 * 1024), signal, entryPath
    );
  }

  async execute(
    brainId: string,
    turnId: string | undefined,
    action: string,
    args: Record<string, unknown>,
    signal: AbortSignal,
    context?: TaskAttachmentActionContext
  ): Promise<unknown> {
    if (!turnId) throw new Error("Task attachments are available only to their owning chat turn.");
    signal.throwIfAborted();
    const attachments = await this.listForTurn(brainId, turnId);
    const publicAttachments = await this.handlesForTurn(brainId, turnId);
    signal.throwIfAborted();
    if (action === "list") return { attachments: publicAttachments };
    if (action !== "read" && action !== "inspect") throw new Error("Unknown task attachment action.");
    if (action === "inspect") requireWholeTaskMediaArguments(args);
    const requested = typeof args.attachmentId === "string" ? args.attachmentId : undefined;
    const attachmentId = requested ?? (attachments.length === 1 ? attachments[0]!.attachmentId : undefined);
    if (!attachmentId) throw new Error("Choose one attachmentId from the current task before reading.");
    if (action === "inspect") {
      const attachment = await this.resolveForTurn(brainId, turnId, attachmentId, signal);
      signal.throwIfAborted();
      return createTaskMediaSelection(brainId, turnId, context, attachment);
    }
    const result = await this.readForTurn(
      brainId, turnId, attachmentId,
      args.offset === undefined ? undefined : numberArgument(args.offset, 0),
      args.maxBytes === undefined ? undefined : numberArgument(args.maxBytes, 64 * 1024), signal,
      args.entryPath === undefined ? undefined : typeof args.entryPath === "string" ? args.entryPath : (() => { throw new Error("Folder entryPath must be a string."); })()
    );
    signal.throwIfAborted();
    return result;
  }
}
