import type { ChatStreamEvent, ChatStreamSubscriptionOptions } from "../shared/types";
import { checkedChatOutputDesktopReceipt, type ChatOutputDesktopReceipt } from "../shared/chatOutputDesktop";

/** A single native event listener routes rich replies to their one actual
 * presentation owner. Other retained brain tabs/voice observers never receive
 * additional bridge clones or acknowledge another tab's body as discarded. */
export class DesktopChatStreamRouter {
  private listeners: readonly { listener: (event: ChatStreamEvent) => void; options: Readonly<ChatStreamSubscriptionOptions> }[] = [];
  constructor(private readonly discard: (receipt: Readonly<ChatOutputDesktopReceipt>) => Promise<void>,
    private readonly notice: (error: unknown) => void = console.warn) {}
  subscribe(listener: (event: ChatStreamEvent) => void, options: ChatStreamSubscriptionOptions = {}): () => void {
    const { brainId, committedReplies = false } = options;
    if (brainId !== undefined && (typeof brainId !== "string" || !brainId || brainId.length > 128) ||
        typeof committedReplies !== "boolean" || committedReplies && !brainId)
      throw new Error("Rich chat streams require their exact brain presentation owner.");
    if (committedReplies && this.listeners.some(entry => entry.options.committedReplies && entry.options.brainId === brainId))
      throw new Error("This brain already has a native reply presentation subscriber.");
    const entry = { listener, options: Object.freeze({ brainId, committedReplies }) };
    this.listeners = [...this.listeners, entry];
    return () => {
      const index = this.listeners.indexOf(entry);
      if (index !== -1) this.listeners = this.listeners.filter(candidate => candidate !== entry);
    };
  }
  receive(value: ChatStreamEvent): void {
    if (value.type === "chat-reply-committed") {
      const receipt = value.desktopOutputCopy && checkedChatOutputDesktopReceipt(value.desktopOutputCopy);
      if (receipt && (receipt.brainId !== value.brainId || receipt.turnId !== value.turnId))
        throw new Error("Desktop stream copy belongs to another turn.");
      const owner = this.listeners.find(entry => entry.options.committedReplies && entry.options.brainId === value.brainId);
      if (owner) {
        try { owner.listener(receipt ? { ...value, desktopOutputCopy: receipt } : value); }
        catch (error) { this.report(error); } // Unknown adoption stays owned in Main.
      } else if (receipt) void this.discard(receipt).catch(error => this.report(error));
      return;
    }
    // Each dispatch sees the order at its start, even when listeners
    // subscribe, unsubscribe or deliver another event synchronously.
    for (const entry of this.listeners) {
      if (entry.options.brainId && entry.options.brainId !== value.brainId) continue;
      try { entry.listener(value); } catch (error) { this.report(error); }
    }
  }
  private report(error: unknown): void { try { this.notice(error); } catch { /* Never turn diagnostics into an adoption. */ } }
}
