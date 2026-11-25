import type { ActionEvent, ChatResult, ToolExecutionResult } from "../shared/types";

const object = (value: unknown): Record<string, unknown> | undefined => value && typeof value === "object" && !Array.isArray(value)
  ? value as Record<string, unknown> : undefined;

/** Presentation copy only. Exact selections and checksums remain intact in
 * the authoritative Main execution/native observation/durable evidence. */
export function publicMediaSelectionExecution(execution: ToolExecutionResult): ToolExecutionResult {
  if (!(execution.toolId === "task.attachments" && execution.action === "inspect" ||
        execution.toolId === "web.fetch" && execution.action === "inspect-image")) return execution;
  const output = object(execution.output), attachment = object(output?.attachment);
  const expected = execution.toolId === "task.attachments" ? "omni-task-media-selection" : "omni-web-image-selection";
  if (output?.format !== expected || output.version !== 1 || !attachment || !Object.hasOwn(attachment, "relativePath")) return execution;
  const { relativePath: _path, ...visibleAttachment } = attachment;
  return { ...execution, output: { ...output, attachment: visibleAttachment } };
}

export function publicMediaSelectionAction(event: ActionEvent): ActionEvent {
  if (!event.execution || event.action.toolId !== event.execution.toolId || event.action.action !== event.execution.action) return event;
  const execution = publicMediaSelectionExecution(event.execution);
  return execution === event.execution ? event : { ...event, execution };
}

export function publicMediaSelectionResult(result: ChatResult): ChatResult {
  if (!result.actionEvents?.length) return result;
  const actionEvents = result.actionEvents.map(publicMediaSelectionAction);
  return actionEvents.some((event, index) => event !== result.actionEvents![index]) ? { ...result, actionEvents } : result;
}
