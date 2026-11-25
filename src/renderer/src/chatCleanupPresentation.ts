import { CHAT_CLEANED_PLACEHOLDER, codePointOffsets, type ChatCleanupReceipt } from "../../shared/unlearningSources";
import type { ActionEvent, ChatMessage } from "../../shared/types";

export type ChatCleanupPart = { kind: "text"; text: string } | {
  kind: "marker"; id: string; removedTokens: number; placeholder: typeof CHAT_CLEANED_PLACEHOLDER;
};
export interface ChatCleanupPresentation { parts: ChatCleanupPart[]; fullBlock: boolean; invalid?: true }

/** Only the cleaned stored text supplies content. Never reuse an old reply
 * projection, attachment card or model-authored lookalike as a cleanup marker. */
export function chatCleanupPresentation(message: ChatMessage): ChatCleanupPresentation | undefined {
  const marker = message.chatCleanup;
  if (!marker) return undefined;
  try {
    if (marker.format !== "omni-chat-cleanup-marker" || marker.version !== 1 || marker.presentationOnly !== true ||
        !marker.operationId || !marker.tokenizerFingerprint || marker.countingBasis !== "sum-native-encode-removed-text-no-special-tokens" ||
        !Array.isArray(marker.blocks) || !marker.blocks.length) throw new Error("Invalid cleanup marker.");
    const ranges = codePointOffsets(message.content, marker.blocks), ids = new Set<string>(), parts: ChatCleanupPart[] = [];
    let cursor = 0;
    for (let index = 0; index < marker.blocks.length; index++) {
      const block = marker.blocks[index]!, range = ranges[index]!;
      if (!block.id || ids.has(block.id) || block.placeholder !== CHAT_CLEANED_PLACEHOLDER ||
          !["span", "suffix"].includes(block.kind) || !Number.isSafeInteger(block.removedTokens) || block.removedTokens < 0 ||
          message.content.slice(range.start, range.end) !== CHAT_CLEANED_PLACEHOLDER) throw new Error("Invalid cleanup block.");
      ids.add(block.id);
      if (range.start > cursor) parts.push({ kind: "text", text: message.content.slice(cursor, range.start) });
      parts.push({ kind: "marker", id: block.id, removedTokens: block.removedTokens, placeholder: CHAT_CLEANED_PLACEHOLDER });
      cursor = range.end;
    }
    if (cursor < message.content.length) parts.push({ kind: "text", text: message.content.slice(cursor) });
    return { parts, fullBlock: parts.length === 1 && parts[0]?.kind === "marker" };
  } catch {
    // Malformed metadata is not permission to redisplay an older projection.
    return { parts: [], fullBlock: true, invalid: true };
  }
}

/** Presentation-only retirement of frames created before a committed cleanup.
 * Fresh authoritative history is reloaded; prior asynchronous results cannot
 * merge stale messages/actions back into the cleaned snapshot. */
export class ChatCleanupPresentationFence {
  private epoch = 0;
  private cutoff = -Infinity;
  private operations = new Map<string, number>();
  private retiredTurns = new Set<string>();
  constructor(readonly brainId: string) {}
  snapshot(): number { return this.epoch; }
  current(epoch: number): boolean { return epoch === this.epoch; }
  applied(receipt: ChatCleanupReceipt): boolean {
    return receipt.brainId === this.brainId && (this.operations.get(receipt.operationId) ?? -1) >= receipt.sourceFenceRevision;
  }
  commit(receipt: ChatCleanupReceipt, createdAt: string, turnIds: Iterable<string>): boolean {
    if (receipt.format !== "omni-chat-cleanup-receipt" || receipt.version !== 1 || receipt.brainId !== this.brainId ||
        receipt.committed !== true || !receipt.operationId || !Number.isSafeInteger(receipt.sourceFenceRevision) || receipt.sourceFenceRevision < 1)
      return false;
    if (this.applied(receipt)) return false;
    const time = Date.parse(createdAt);
    if (!Number.isFinite(time)) return false;
    this.operations.set(receipt.operationId, receipt.sourceFenceRevision); this.epoch++; this.cutoff = Math.max(this.cutoff, time);
    for (const turnId of turnIds) this.retiredTurns.add(turnId);
    return true;
  }
  acceptsTurn(turnId: string): boolean { return !this.retiredTurns.has(turnId); }
  acceptsAction(event: ActionEvent): boolean {
    return event.brainId === this.brainId && (!this.epoch ||
      (!event.chatTurnId || !this.retiredTurns.has(event.chatTurnId)) && Date.parse(event.createdAt) > this.cutoff);
  }
}
