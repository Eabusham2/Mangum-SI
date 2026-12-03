import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { ChatDirectionStrip, chatDirectionStatus, type ChatDirectionStripItem } from "../src/renderer/src/ChatDirectionStrip";
import { chatDirectionRevisionText, chatDirectionStripItem, isSteerDirectionMessage, mergeChatDirections } from "../src/renderer/src/chatDirectionPresentation";
import type { SteerDirectionRecord } from "../src/shared/steerDirections";
import type { ChatMessage } from "../src/shared/types";
import { visitChatDirectionTurns } from "../src/renderer/src/chatDirectionQueries";

const direction: ChatDirectionStripItem = { id: "successor", content: "Keep the current task, but use the second source.",
  state: "pending", inputReceived: false, dormant: false, dismissed: false };
describe("receipt-based steer presentation", () => {
  it("does not equate started/pending or copied records with native receipt", () => {
    expect(chatDirectionStatus(direction)).toBe("Waiting");
    expect(chatDirectionStatus({ ...direction, state: "failed" })).toBe("Not received");
    expect(chatDirectionStatus({ ...direction, state: "failed", inputReceived: true })).toBe("Received · reply did not finish");
    expect(chatDirectionStatus({ ...direction, dormant: true })).toBe("Saved copy · not resent");
  });
  it("renders a compact expandable strip and dismisses display, not recorded learning", () => {
    const html = renderToStaticMarkup(<ChatDirectionStrip items={[direction]} total={1} busy={false} canSteer
      hasOlder={false} onOlder={() => undefined} onDismiss={async () => undefined} onRevise={async () => undefined} />);
    expect(html).toContain("Steering directions"); expect(html).toContain(direction.content);
    expect(html).toContain("recorded input and learning remain saved"); expect(html).toContain("Waiting");
    expect(html).not.toContain("textarea"); expect(html).not.toContain("successor</");
  });
  it("does not silently show dismissed records again or remove pagination for retained history", () => {
    const html = renderToStaticMarkup(<ChatDirectionStrip items={[{ ...direction, dismissed: true }]} total={10} busy={false} canSteer={false}
      hasOlder onOlder={() => undefined} onDismiss={async () => undefined} onRevise={async () => undefined} />);
    expect(html).not.toContain(direction.content); expect(html).toContain("Earlier directions");
  });
});

const record: SteerDirectionRecord = { format: "omni-steer-direction", version: 1, id: "direction", brainId: "brain",
  sequence: 1, turnId: "successor", predecessorTurnId: "original-task", bindingSha256: "a".repeat(64), state: "pending", revision: 1,
  createdAt: "2026-10-13T12:00:00Z", updatedAt: "2026-10-13T12:00:00Z",
  source: { brainId: "brain", turnId: "successor", predecessorTurnId: "original-task", createdAt: "2026-10-13T12:00:00Z",
    content: "Keep working, use the second source", attachmentIds: [], inputKind: "text" } };
const human: ChatMessage = { id: "pending-successor", turnId: "successor", role: "human", content: record.source.content, createdAt: record.source.createdAt };
describe("only exact successor directions move above the composer", () => {
  it("keeps the original task and unrelated equal text in the normal timeline", () => {
    expect(isSteerDirectionMessage(human, [record])).toBe(true);
    expect(isSteerDirectionMessage({ ...human, id: "steered-original-task", turnId: "original-task" }, [record])).toBe(false);
    expect(isSteerDirectionMessage({ ...human, id: "other", turnId: "other" }, [record])).toBe(false);
    expect(isSteerDirectionMessage({ ...human, createdAt: "2026-10-13T13:00:00Z" }, [record])).toBe(false);
    expect(isSteerDirectionMessage({ ...human, role: "brain" }, [record])).toBe(false);
  });
  it("correlates the actual current human receipt even when the strip was dismissed", () => {
    const saved = { ...record, humanMessageId: "actual-human", dismissedAt: "2026-10-13T12:01:00Z" };
    expect(isSteerDirectionMessage({ ...human, id: "actual-human" }, [saved])).toBe(true);
    expect(isSteerDirectionMessage({ ...human, id: "different-human" }, [saved])).toBe(false);
  });
  it("keeps newest revisions and rejects silently replaced immutable bindings", () => {
    const newer = { ...record, revision: 3, state: "received" as const };
    expect(mergeChatDirections([newer], [record])).toEqual([newer]);
    expect(() => mergeChatDirections([record], [{ ...record, bindingSha256: "b".repeat(64), revision: 4 }])).toThrow(/immutable/);
  });
  it("uses an audio label only for display without manufacturing a transcript or changing the source", () => {
    const audio = { ...record, source: { ...record.source, content: "", inputKind: "native-audio" as const } };
    expect(chatDirectionStripItem(audio).content).toBe("Voice direction");
    expect(audio.source.content).toBe(""); expect(chatDirectionStripItem(audio).inputReceived).toBe(false);
  });
  it("uses only the exact saved human projection after a merge without rekeying the native source", () => {
    const merged = { ...record, turnId: "new-execution", humanTurnId: "saved-human-turn", humanMessageId: "saved-human" };
    expect(isSteerDirectionMessage({ ...human, id: "saved-human", turnId: "saved-human-turn" }, [merged])).toBe(true);
    expect(isSteerDirectionMessage({ ...human, id: "saved-human", turnId: "new-execution" }, [merged])).toBe(false);
    expect(merged.source.turnId).toBe("successor");
  });
  it("never converts an audio display label into revision text", () => {
    const audio = { ...record, source: { ...record.source, content: "", inputKind: "native-audio" as const } };
    const item = chatDirectionStripItem(audio);
    expect(item.content).toBe("Voice direction");
    expect(chatDirectionRevisionText(item)).toBe("");
    expect(chatDirectionRevisionText(chatDirectionStripItem(record))).toBe(record.source.content);
  });
});

describe("exact direction lookup covers history without stale ownership", () => {
  it("visits all201 unique displayed turns in100/100/1 batches", async () => {
    const ids = Array.from({ length: 201 }, (_, i) => `turn-${i}`), visited: string[] = [];
    const forTurns = vi.fn(async (brainId: string, batch: string[]): Promise<SteerDirectionRecord[]> => {
      expect(brainId).toBe("brain-A"); expect(batch.length).toBeLessThanOrEqual(100); visited.push(...batch); return [];
    });
    const accept = vi.fn();
    await visitChatDirectionTurns({ forTurns }, "brain-A", [...ids, ids[0]!], accept, () => true);
    expect(visited).toEqual(ids); expect(forTurns.mock.calls.map(([, batch]) => batch.length)).toEqual([100, 100, 1]);
    expect(accept).toHaveBeenCalledTimes(3);
  });
  it("does not accept a late old-instance read or issue its next batch", async () => {
    let current = true;
    const forTurns = vi.fn(async (): Promise<SteerDirectionRecord[]> => { current = false; return []; });
    const accept = vi.fn();
    await visitChatDirectionTurns({ forTurns }, "brain-A", Array.from({ length: 201 }, (_, i) => `turn-${i}`), accept, () => current);
    expect(forTurns).toHaveBeenCalledTimes(1); expect(accept).not.toHaveBeenCalled();
  });
  it("does not start a stale query and propagates a current query error", async () => {
    const forTurns = vi.fn(async (): Promise<SteerDirectionRecord[]> => { throw new Error("Exact host query failed"); });
    await visitChatDirectionTurns({ forTurns }, "brain-A", ["turn"], () => {}, () => false);
    expect(forTurns).not.toHaveBeenCalled();
    await expect(visitChatDirectionTurns({ forTurns }, "brain-A", ["turn"], () => {}, () => true)).rejects.toThrow("Exact host query failed");
  });
});
