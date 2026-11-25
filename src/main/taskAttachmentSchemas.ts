import type { ChatTaskAttachmentResolved } from "../shared/taskAttachments";

/** Main-owned task addresses for native argument selection, never a prompt or
 * an ambient file grant. A media action cannot pick unrelated history IDs. */
export function scopeTaskAttachmentSchema<T extends { actions: readonly string[]; actionInputSchemas?: Record<string, Record<string, unknown>> }>(
  schema: T, attachments: readonly Pick<ChatTaskAttachmentResolved, "attachmentId" | "kind">[]
): T {
  const ids = attachments.map(file => file.attachmentId);
  const mediaIds = attachments.filter(file => ["image", "audio", "video"].includes(file.kind)).map(file => file.attachmentId);
  const inputs = { ...schema.actionInputSchemas };
  for (const [action, allowed] of [["read", ids], ["inspect", mediaIds]] as const) {
    const original = inputs[action];
    if (!original || !allowed.length) { delete inputs[action]; continue; }
    inputs[action] = { ...original, properties: { ...(original.properties as Record<string, unknown>),
      attachmentId: { type: "string", enum: allowed } } };
  }
  return { ...schema, actions: schema.actions.filter(action => action !== "inspect" || mediaIds.length > 0), actionInputSchemas: inputs };
}
