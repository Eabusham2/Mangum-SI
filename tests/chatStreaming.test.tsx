import { describe, expect, it } from "vitest";
import {
  createTextFrameBatcher,
  mergeChatActionEvent,
  patchChatActionPreview
} from "../src/renderer/src/chatStreaming";
import type { ActionEvent } from "../src/shared/types";
import {
  appendStreamedReply,
  EMPTY_STREAMED_REPLY,
  startStreamedReply,
  compactMessageTokens,
  messageTokenPresentation
} from "../src/renderer/src/messageTokens";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { MessageTokenCount } from "../src/renderer/src/MessageTokenCount";

function actionEvent(overrides: Partial<ActionEvent> = {}): ActionEvent {
  return {
    id: "action-1",
    brainId: "brain-1",
    action: {
      kind: "imagine",
      source: "brain",
      toolId: "modality.imagine",
      action: "generate",
      arguments: { modality: "image" }
    },
    state: "running",
    createdAt: "2026-08-10T00:00:00.000Z",
    updatedAt: "2026-08-10T00:00:01.000Z",
    ...overrides
  };
}

describe("renderer chat streaming state", () => {
  it("does not rerender for a duplicate action envelope", () => {
    const event = actionEvent({ progress: 0.25, statusLabel: "Forming latents" });
    const current = [event];
    const next = mergeChatActionEvent(current, { ...event });
    expect(next).toBe(current);
  });

  it("applies ordered lightweight preview patches without losing media", () => {
    const initial = [actionEvent()];
    const withMedia = patchChatActionPreview(initial, "action-1", {
      revision: 0,
      progress: 0.2,
      mimeType: "image/png",
      dataUrl: "data:image/png;base64,b25jZQ=="
    });
    const metadataOnly = patchChatActionPreview(withMedia, "action-1", {
      revision: 1,
      progress: 0.7,
      statusLabel: "Refining details"
    });

    expect(metadataOnly[0]?.preview).toEqual({
      revision: 1,
      progress: 0.7,
      statusLabel: "Refining details",
      mimeType: "image/png",
      dataUrl: "data:image/png;base64,b25jZQ=="
    });
    expect(metadataOnly[0]).toMatchObject({
      progress: 0.7,
      statusLabel: "Refining details"
    });
    expect(
      patchChatActionPreview(metadataOnly, "action-1", {
        revision: 1,
        dataUrl: "data:image/png;base64,c3RhbGU="
      })
    ).toBe(metadataOnly);

    const lightweightAction = actionEvent({
      progress: 0.9,
      updatedAt: "2026-08-10T00:00:02.000Z"
    });
    expect(mergeChatActionEvent(metadataOnly, lightweightAction)[0]?.preview)
      .toEqual(metadataOnly[0]?.preview);
  });

});

function frameBatcherFixture(limit?: number) {
  const callbacks = new Map<number, () => void>(), commits: string[] = [];
  let next = 0;
  const batcher = createTextFrameBatcher(delta => commits.push(delta), callback => {
    const id = ++next; callbacks.set(id, () => { callbacks.delete(id); callback(); }); return id;
  }, id => { callbacks.delete(id); }, limit);
  return { batcher, callbacks, commits, frame() { const first = callbacks.values().next().value; first?.(); } };
}
describe("chat text frame batching", () => {
  it("publishes many deltas in one default frame and flushes a terminal delta immediately", () => {
    const { batcher, callbacks, commits, frame } = frameBatcherFixture();
    const burst = "Observed output 😀\n".repeat(1000);
    for (let index = 0; index < burst.length; index += 500) batcher.push(burst.slice(index, index + 500));
    expect(callbacks.size).toBe(1); expect(commits).toEqual([]); frame();
    expect(commits).toEqual([burst]); expect(callbacks.size).toBe(0);
    batcher.push(" terminal");
    batcher.flush();
    expect(commits).toEqual([burst, " terminal"]);
    expect(callbacks.size).toBe(0);
  });
  it("spreads an explicitly paced decoder burst across frames", () => {
    const { batcher, callbacks, commits, frame } = frameBatcherFixture(4);
    batcher.push("abcdefghijkl");
    frame();
    expect(commits).toEqual(["abcd"]);
    expect(callbacks.size).toBe(1);
    frame();
    frame();
    expect(commits).toEqual(["abcd", "efgh", "ijkl"]);
    expect(callbacks.size).toBe(0);
  });
  it("keeps explicitly requested pacing independent and never splits a surrogate pair", () => {
    const { batcher, commits, frame } = frameBatcherFixture(2); batcher.push("a😀bc"); frame();
    expect(commits).toEqual(["a😀"]); frame(); expect(commits).toEqual(["a😀", "bc"]);
  });
  it("flushes a paced suffix immediately on the terminal boundary and clears its scheduled work", () => {
    const { batcher, callbacks, commits, frame } = frameBatcherFixture(2); batcher.push("abcdef"); frame(); batcher.flush();
    expect(commits).toEqual(["ab", "cdef"]); expect(callbacks.size).toBe(0);
    batcher.push("new"); batcher.reset(); expect(callbacks.size).toBe(0); expect(commits.join("")).toBe("abcdef");
  });
  it("refuses invalid pacing budgets instead of scheduling a never-draining loop", () => {
    for (const limit of [0, -1, NaN, Number.NEGATIVE_INFINITY]) expect(() => frameBatcherFixture(limit)).toThrow();
  });
  it("keeps the badge on the actual committed text through resume, terminal flush and reset", () => {
    let reply = startStreamedReply("Resumed: \ud83d"), pending: (() => void) | undefined;
    const batcher = createTextFrameBatcher(delta => { reply = appendStreamedReply(reply, delta); }, callback => {
      pending = callback; return 1;
    }, () => { pending = undefined; });
    batcher.push("\ude00!");
    expect(reply.tokenCount).toBe(Buffer.byteLength("Resumed: \ud83d", "utf8"));
    pending?.();
    expect(reply.text).toBe("Resumed: 😀!");
    expect(reply.tokenCount).toBe(Buffer.byteLength(reply.text, "utf8"));
    batcher.push(" 🧠"); batcher.flush();
    expect(reply.text).toBe("Resumed: 😀! 🧠");
    expect(reply.tokenCount).toBe(Buffer.byteLength(reply.text, "utf8"));
    batcher.push("unpublished"); batcher.reset(); reply = EMPTY_STREAMED_REPLY;
    expect(pending).toBeUndefined();
    expect(reply).toMatchObject({ text: "", tokenCount: 0 });
  });
});

/** Inert formatter/render contracts only: no model, tokenizer worker or chat. */
describe("compact message text tokens", () => {
  it.each([
    [0, "0"], [1, "1"], [98, "98"], [999, "999"], [1000, "1K"], [1234, "1.2K"],
    [999_949, "999.9K"], [999_950, "1M"], [1_234_567, "1.2M"],
    [1_234_567_890, "1.2B"], [1_234_567_890_123, "1.2T"]
  ])("formats %s as %s", (count, label) => { expect(compactMessageTokens(count as number)).toBe(label); });

  it.each([-1, 1.5, NaN, Infinity, Number.MAX_SAFE_INTEGER + 1])("does not present an invalid count %s", count => {
    expect(() => compactMessageTokens(count)).toThrow(/exact nonnegative integer/);
  });

  it.each(["", "a", "hello world", "A😀B", "مرحبا", "e\u0301", "\ncode\t\0"]) (
    "counts exact UTF8 text tokens without framing or normalization: %j", content => {
      expect(messageTokenPresentation(content).count).toBe(Buffer.byteLength(content, "utf8"));
    });

  it("renders a quiet compact count with its exact accessible/hover value", () => {
    const html = renderToStaticMarkup(<MessageTokenCount content={"a".repeat(1234)} />);
    expect(html).toContain('class="message__token-count"');
    expect(html).toContain('data-message-tokens="1234"');
    expect(html).toContain('title="Message text: 1,234 tokens"');
    expect(html).toContain('aria-label="Message text: 1,234 tokens"');
    expect(html).toContain(">1.2K tokens</span>");
    expect(renderToStaticMarkup(<MessageTokenCount content="x" />)).toContain(">1 token</span>");
    expect(renderToStaticMarkup(<MessageTokenCount content="" />)).toContain(">0 tokens</span>");
    expect(renderToStaticMarkup(<MessageTokenCount count={1234} />)).toBe(html);
  });

  it("counts every prefix of a resumed reply exactly, even across split and lone surrogates", () => {
    const deltas = ["", "\udc00", "a", "\ud83d", "x", "\udc00", "\ud83d", "\ude00", "مرحبا", "🧠", "\0", "\ud800"];
    let text = "A\ud83d";
    let state = startStreamedReply(text);
    for (const delta of deltas) {
      const next = appendStreamedReply(state, delta);
      if (!delta) expect(next).toBe(state);
      state = next; text += delta;
      expect(state.text).toBe(text);
      expect(state.tokenCount).toBe(Buffer.byteLength(text, "utf8"));
    }
  });
});
