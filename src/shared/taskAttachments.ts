import type { ExperienceUploadKind } from "./uploadSupport";
import type { InheritedTaskFileReadResult } from "./inheritedTaskFiles";

export const TASK_ATTACHMENT_FORMAT = "omni-chat-task-attachment" as const;
export const TASK_ATTACHMENT_VERSION = 1 as const;

export type ChatTaskAttachmentKind = "file" | "image" | "audio" | "video";
export type ChatTaskAttachmentState = "staged" | "bound" | "retired";
export type ChatTaskAttachmentSelection = ExperienceUploadKind | "folder";

export interface TaskFolderEntry {
  path: string;
  kind: "file" | "directory";
  mimeType: string;
  bytes: number;
  contentSha256?: string;
}

export interface TaskFolderTraversal {
  discoveredFiles: number;
  processedFiles: number;
  discoveredDirectories: number;
  processedDirectories: number;
  sourceBytes: number;
  copiedBytes: number;
  rejectedEntries: number;
  complete: boolean;
  manifestSha256: string;
}

export interface ChatTaskAttachmentStageProgress {
  brainId: string;
  requestId: string;
  phase: "copying" | "sealing";
  traversal: TaskFolderTraversal;
}

/** Renderer-safe projection. Host paths and private source provenance never cross preload. */
export interface ChatTaskAttachmentHandle {
  format: typeof TASK_ATTACHMENT_FORMAT;
  version: typeof TASK_ATTACHMENT_VERSION;
  id: string;
  brainId: string;
  displayName: string;
  kind: ChatTaskAttachmentKind;
  mimeType: string;
  contentSha256: string;
  manifestSha256: string;
  bytes: number;
  state: ChatTaskAttachmentState;
  turnId?: string;
  createdAt: string;
  updatedAt: string;
  /** Staging alone never starts ingestion or asserts a neural mutation. */
  ingestionStarted: false;
  parametersChanged: false;
}

export interface ChatTaskAttachmentStageRequest {
  brainId: string;
  requestId: string;
  selection: ChatTaskAttachmentSelection;
}

export interface ChatTaskAttachmentDroppedRequest {
  brainId: string;
  requestId: string;
}

export interface ChatTaskAttachmentReadResult {
  format: "omni-chat-task-attachment-read";
  version: 1;
  attachment: ChatTaskAttachmentHandle;
  offset: number;
  returnedBytes: number;
  totalBytes: number;
  encoding: "utf8" | "base64";
  content: string;
  nextOffset?: number;
  /** Manifest cursors are entry ordinals; an explicit member uses byte offsets. */
  folder?: { cursorUnit: "entries" | "bytes"; traversal: TaskFolderTraversal; entryPath?: string; entrySha256?: string; entryMimeType?: string };
}

export interface ChatTaskAttachmentResolved {
  brainId: string;
  turnId: string;
  attachmentId: string;
  displayName: string;
  kind: ChatTaskAttachmentKind;
  mimeType: string;
  contentSha256: string;
  manifestSha256: string;
  bytes: number;
  /** Main/native-only path relative to the selected brain root. */
  relativePath: string;
}

/** Exact whole-media selection for a native observation, not a perception receipt.
 * Main/native only: renderer APIs continue to expose path-free handles. */
export interface ChatTaskMediaSelection {
  format: "omni-task-media-selection";
  version: 1;
  brainId: string;
  turnId: string;
  actionEventId: string;
  attachment: ChatTaskAttachmentResolved;
  selectionSha256: string;
  observation: {
    state: "pending-native-perception";
    rawSourceTextInjected: false;
    parametersChanged: false;
  };
  inheritedTask?: InheritedTaskFileReadResult["inheritedTask"];
}

export interface ChatTaskAttachmentsApi {
  stage(request: ChatTaskAttachmentStageRequest): Promise<ChatTaskAttachmentHandle[] | null>;
  stageDropped(request: ChatTaskAttachmentDroppedRequest, files: unknown[]): Promise<ChatTaskAttachmentHandle[]>;
  cancelStage(brainId: string, requestId: string): Promise<boolean>;
  onStageProgress?(listener: (event: ChatTaskAttachmentStageProgress) => void): () => void;
  list(brainId: string, state?: "staged"): Promise<ChatTaskAttachmentHandle[]>;
  forTurn(brainId: string, turnId: string): Promise<ChatTaskAttachmentHandle[]>;
  byIds(brainId: string, attachmentIds: string[]): Promise<ChatTaskAttachmentHandle[]>;
  remove(brainId: string, attachmentId: string): Promise<boolean>;
  /** Explicit user action: save the immutable retained copy, never its original path. */
  saveCopy?(brainId: string, attachmentId: string, contentSha256: string): Promise<{ saved: boolean }>;
  outputForUser?(brainId: string, receipt: ChatOutputAttachmentReceipt): Promise<ChatTaskAttachmentHandle>;
}

export interface ChatOutputAttachmentReceipt {
  format: "omni-chat-output-attachment";
  version: 1;
  brainId: string;
  turnId: string;
  requestId: string;
  /** Separate immutable file binding; it never changes the human input's attachment set. */
  bindingTurnId: string;
  attachment: ChatTaskAttachmentHandle;
  ingestionStarted: false;
  parametersChanged: false;
}
