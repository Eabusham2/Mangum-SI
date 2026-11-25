/** Actual preload routing class; inert callbacks, not Electron or React. */
import { describe, expect, it, vi } from "vitest";
import { DesktopChatStreamRouter } from "../src/preload/chatStreamRouter";
import type { ChatReplyCommittedStreamEvent, ChatStreamEvent } from "../src/shared/types";

const token = (sequence: number): ChatStreamEvent => ({ type: "chat-token", id: `token-${sequence}`, brainId: "brain",
  turnId: "turn", sequence, createdAt: "now", delta: "next" });

const reply = (): ChatReplyCommittedStreamEvent => ({ type: "chat-reply-committed", id: "event", brainId: "brain", turnId: "turn",
  sequence: 1, createdAt: "2026-10-29T00:00:00Z", humanMessage: { id: "human", role: "human", content: "hello", createdAt: "now" },
  brainMessage: { id: "reply", role: "brain", content: "reply", createdAt: "now" }, pendingActions: 0,
  desktopOutputCopy: { format: "omni-desktop-chat-copy", version: 1, sinkId: "sink", nonce: "nonce", brainId: "brain", turnId: "turn", resultSha256: "a".repeat(64) } });

describe("brain-scoped native desktop stream routing", () => {
  it("does not clone a rich reply into unrelated retained tabs or voice observers", () => {
    const discard = vi.fn(async () => undefined), router = new DesktopChatStreamRouter(discard);
    const correct = vi.fn(), other = vi.fn(), voice = vi.fn();
    router.subscribe(correct, { brainId: "brain", committedReplies: true });
    router.subscribe(other, { brainId: "other", committedReplies: true }); router.subscribe(voice);
    const event = reply(); router.receive(event);
    expect(correct).toHaveBeenCalledOnce(); expect(correct.mock.calls[0]![0].brainMessage).toBe(event.brainMessage);
    expect(other).not.toHaveBeenCalled(); expect(voice).not.toHaveBeenCalled(); expect(discard).not.toHaveBeenCalled();
    router.receive({ type: "chat-token", id: "token", brainId: "brain", turnId: "turn", sequence: 2, createdAt: "now", delta: "next" });
    expect(voice).toHaveBeenCalledOnce(); expect(correct).toHaveBeenCalledTimes(2); expect(other).not.toHaveBeenCalled();
  });
  it("explicitly discards an admitted late reply after its exact presentation owner unsubscribes", async () => {
    const discard = vi.fn(async () => undefined), router = new DesktopChatStreamRouter(discard), listener = vi.fn();
    const unsubscribe = router.subscribe(listener, { brainId: "brain", committedReplies: true }); unsubscribe();
    const event = reply(); router.receive(event); await Promise.resolve();
    expect(listener).not.toHaveBeenCalled(); expect(discard).toHaveBeenCalledWith(event.desktopOutputCopy);
  });
  it("refuses duplicate rich owners and mismatched turn receipts, retaining uncertain callback failures", async () => {
    const discard = vi.fn(async () => undefined), notice = vi.fn(), router = new DesktopChatStreamRouter(discard, notice);
    router.subscribe(() => { throw new Error("unknown UI adoption"); }, { brainId: "brain", committedReplies: true });
    expect(() => router.subscribe(vi.fn(), { brainId: "brain", committedReplies: true })).toThrow(/already has/);
    expect(() => router.subscribe(vi.fn(), { committedReplies: true })).toThrow(/exact brain/);
    expect(() => router.receive({ ...reply(), turnId: "foreign" })).toThrow(/another turn/);
    router.receive(reply()); await Promise.resolve(); expect(notice).toHaveBeenCalledOnce(); expect(discard).not.toHaveBeenCalled();
  });
  it("keeps the in-flight order when listeners change and dispatch recursively", () => {
    const router = new DesktopChatStreamRouter(async () => undefined);
    const seen: string[] = [];
    let stopSecond: () => void;
    router.subscribe(event => {
      seen.push(`first:${event.sequence}`);
      if (event.sequence !== 1) return;
      stopSecond();
      router.subscribe(nested => seen.push(`new:${nested.sequence}`), { brainId: "brain" });
      router.receive(token(2));
    });
    stopSecond = router.subscribe(event => seen.push(`second:${event.sequence}`), { brainId: "brain" });
    router.receive(token(1));
    stopSecond();
    router.receive(token(3));
    expect(seen).toEqual(["first:1", "first:2", "new:2", "second:1", "first:3", "new:3"]);
  });
  it("does not remove a replacement committed owner or another registration of the same callback", () => {
    const router = new DesktopChatStreamRouter(async () => undefined);
    const listener = vi.fn(), replacement = vi.fn();
    const removeFirst = router.subscribe(listener);
    router.subscribe(listener);
    removeFirst(); removeFirst();
    router.receive(token(1));
    expect(listener).toHaveBeenCalledOnce();

    const removeOld = router.subscribe(listener, { brainId: "brain", committedReplies: true });
    removeOld();
    router.subscribe(replacement, { brainId: "brain", committedReplies: true });
    removeOld();
    router.receive(reply());
    expect(replacement).toHaveBeenCalledOnce();
    expect(listener).toHaveBeenCalledOnce();
  });
});
