import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import { CHAT_CLEANED_PLACEHOLDER, type ChatCleanupMarker, type ChatCleanupReceipt } from "../src/shared/unlearningSources";
import type { ActionEvent, ChatMessage } from "../src/shared/types";
import { ChatCleanupContent, ChatCleanupNote } from "../src/renderer/src/ChatCleanupContent";
import { chatCleanupPresentation, ChatCleanupPresentationFence } from "../src/renderer/src/chatCleanupPresentation";

const literal = CHAT_CLEANED_PLACEHOLDER;
function message(content = literal): ChatMessage {
  const marker: ChatCleanupMarker = { format: "omni-chat-cleanup-marker", version: 1, operationId: "cleanup-one",
    blocks: [{ id: "block-one", start: 0, end: Array.from(literal).length, removedTokens: 37, placeholder: literal, kind: "suffix" }],
    tokenizerFingerprint: "actual-native-tokenizer", countingBasis: "sum-native-encode-removed-text-no-special-tokens", presentationOnly: true };
  return { id: "message-one", role: "human", content, createdAt: "2026-11-08T10:00:00Z", turnId: "removed-turn", chatCleanup: marker };
}
function receipt(): ChatCleanupReceipt {
  return { format: "omni-chat-cleanup-receipt", version: 1, brainId: "brain-one", operationId: "cleanup-one", removedTokens: 37,
    replacedBlocks: 1, removedMessages: 2, tokenizerFingerprint: "actual-native-tokenizer",
    countingBasis: "sum-native-encode-removed-text-no-special-tokens", sourceFenceRevision: 1, selectionSha256: "a".repeat(64), committed: true };
}
function action(createdAt = "2026-11-08T09:00:00Z"): ActionEvent {
  return { id: "old-action", brainId: "brain-one", chatTurnId: "removed-turn", createdAt, updatedAt: "2026-11-08T12:00:00Z", state: "complete",
    action: { kind: "tool", source: "brain", toolId: "system.files", action: "read", arguments: { path: "removed-private-path" } } };
}

describe("committed chat cleanup rendering (components only)", () => {
  it("renders a full suffix block as one host note with a separate measured count and no fake author", () => {
    const row = message(), presentation = chatCleanupPresentation(row)!;
    const html = renderToStaticMarkup(<ChatCleanupNote presentation={presentation} />);
    expect(presentation.fullBlock).toBe(true);
    expect(html.split(literal)).toHaveLength(2); expect(html).toContain("37 tokens removed");
    expect(html).toContain('role="note"'); expect(html).not.toContain("human-avatar"); expect(html).not.toContain("message__meta");
    expect(html).not.toContain("task-attachment"); expect(html).not.toContain("Copy response");
  });

  it("preserves unrelated mixed-message text and Unicode while rendering each actual marker exactly once", () => {
    const prefix = "😀 Kept ", middle = " still kept ", end = " end";
    const row = message(prefix + literal + middle + literal + end);
    row.chatCleanup!.blocks = [
      { id: "one", start: Array.from(prefix).length, end: Array.from(prefix + literal).length, removedTokens: 8, placeholder: literal, kind: "span" },
      { id: "two", start: Array.from(prefix + literal + middle).length, end: Array.from(prefix + literal + middle + literal).length,
        removedTokens: 0, placeholder: literal, kind: "span" }
    ];
    const presentation = chatCleanupPresentation(row)!;
    const html = renderToStaticMarkup(<ChatCleanupContent presentation={presentation} />);
    expect(presentation.fullBlock).toBe(false); expect(html.split(literal)).toHaveLength(3);
    expect(html).toContain("😀 Kept "); expect(html).toContain(" still kept "); expect(html).toContain(" end");
    expect(html).toContain("8 tokens removed"); expect(html).toContain("0 tokens removed");
  });

  it("does not turn ordinary model-authored lookalike text into a measured host marker", () => {
    const row = message(); delete row.chatCleanup;
    expect(chatCleanupPresentation(row)).toBeUndefined();
  });

  it.each(["bounds", "literal", "count", "unit", "duplicate"])("fails closed on invalid %s metadata without redisplaying removed source text", kind => {
    const row = message("private old content");
    if (kind === "bounds") row.chatCleanup!.blocks[0]!.end = 999;
    if (kind === "literal") row.chatCleanup!.blocks[0]!.end = 7;
    if (kind === "count") row.chatCleanup!.blocks[0]!.removedTokens = -1;
    if (kind === "unit") row.chatCleanup!.countingBasis = "estimated" as ChatCleanupMarker["countingBasis"];
    if (kind === "duplicate") row.chatCleanup!.blocks.push({ ...row.chatCleanup!.blocks[0]! });
    const html = renderToStaticMarkup(<ChatCleanupNote presentation={chatCleanupPresentation(row)!} />);
    expect(html).not.toContain("private old content"); expect(html).toContain("Cleaned content is unavailable.");
  });

  it("joins the marker before any old reply projection, author controls, attachments or ponder cards", () => {
    const source = readFileSync(new URL("../src/renderer/src/App.tsx", import.meta.url), "utf8");
    const bubble = source.slice(source.indexOf("function MessageBubble("), source.indexOf("function CortexOrb("));
    expect(bubble.indexOf("if (cleanup?.fullBlock) return <ChatCleanupNote")).toBeLessThan(bubble.indexOf("const isBrain"));
    expect(bubble).toContain("? <ChatCleanupContent presentation={cleanup} /> : contentProjection ?? message.content");
    expect(source).toContain("chatCleanupPresentation(entry.message)?.fullBlock ? null : entry.message.ponderSelfReports");
    expect(source).toContain("!fullCleanedTurns.has(event.chatTurnId");
  });
});

describe("cleanup presentation generation fence", () => {
  it("rejects late pre-cleanup pages, results, action revisions and retired stream turns", () => {
    const fence = new ChatCleanupPresentationFence("brain-one"), oldPage = fence.snapshot(), oldResult = fence.snapshot();
    expect(fence.commit(receipt(), "2026-11-08T11:00:00Z", ["removed-turn"])).toBe(true);
    expect(fence.current(oldPage)).toBe(false); expect(fence.current(oldResult)).toBe(false);
    expect(fence.acceptsAction(action())).toBe(false); expect(fence.acceptsTurn("removed-turn")).toBe(false);
    expect(fence.current(fence.snapshot())).toBe(true);
    expect(fence.acceptsAction({ ...action("2026-11-08T12:00:00Z"), id: "fresh-action", chatTurnId: "fresh-turn" })).toBe(true);
  });

  it("accepts only a committed same-brain notification once", () => {
    const fence = new ChatCleanupPresentationFence("brain-one");
    expect(fence.commit({ ...receipt(), brainId: "other-brain" }, "2026-11-08T11:00:00Z", [])).toBe(false);
    expect(fence.commit({ ...receipt(), committed: false } as unknown as ChatCleanupReceipt, "2026-11-08T11:00:00Z", [])).toBe(false);
    expect(fence.snapshot()).toBe(0);
    expect(fence.commit(receipt(), "2026-11-08T11:00:00Z", [])).toBe(true);
    expect(fence.commit(receipt(), "2026-11-08T11:01:00Z", [])).toBe(false);
    expect(fence.applied({ ...receipt(), selectionSha256: "b".repeat(64) })).toBe(true);
    expect(fence.snapshot()).toBe(1);
  });
});
