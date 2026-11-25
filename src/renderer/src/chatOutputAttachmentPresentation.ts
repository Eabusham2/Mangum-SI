import type { ActionEvent } from "../../shared/types";
import type { ChatOutputAttachmentReceipt } from "../../shared/taskAttachments";

/** Only the dedicated completed file-attach action is eligible; arbitrary tool JSON is not a file link. */
export function outputAttachmentFromAction(event: ActionEvent): ChatOutputAttachmentReceipt | undefined {
  if (!["system.files", "windows.files"].includes(event.action.toolId ?? "") || event.action.action !== "attach" ||
      !event.execution || !["complete", "failed"].includes(event.execution.state)) return;
  const value = event.execution.output as Partial<ChatOutputAttachmentReceipt> | undefined;
  if (event.execution.state === "failed" && (value as { attachmentPublished?: boolean } | undefined)?.attachmentPublished !== true) return;
  const file = value?.attachment;
  if (!value || value.format !== "omni-chat-output-attachment" || value.version !== 1 ||
      typeof value.brainId !== "string" || typeof value.turnId !== "string" || typeof value.requestId !== "string" ||
      typeof value.bindingTurnId !== "string" || !file || file.format !== "omni-chat-task-attachment" || file.version !== 1 ||
      file.brainId !== value.brainId || file.turnId !== value.bindingTurnId || file.state !== "bound" ||
      !/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/.test(file.id) || !/^[a-f0-9]{64}$/.test(file.contentSha256) ||
      !/^[a-f0-9]{64}$/.test(file.manifestSha256) || !Number.isSafeInteger(file.bytes) || file.bytes < 0 ||
      typeof file.displayName !== "string" || !file.displayName || value.ingestionStarted !== false || value.parametersChanged !== false) return;
  return value as ChatOutputAttachmentReceipt;
}
