/** Inert formatter/render contracts only: no model, tokenizer worker or chat. */
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { appendStreamedReply, compactMessageTokens, messageTokenPresentation, startStreamedReply } from "../src/renderer/src/messageTokens";
import { MessageTokenCount } from "../src/renderer/src/MessageTokenCount";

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

  it("uses the saved message body and actual streamed text for both conversation paths", () => {
    const app = readFileSync("src/renderer/src/App.tsx", "utf8");
    expect(app).toContain("<MessageTokenCount content={message.content} />");
    expect(app).toContain("<MessageTokenCount count={partialTokenCount} />");
    expect(app).toContain("partialReplyRef.current = appendStreamedReply(partialReplyRef.current, delta)");
    expect(app).toContain("partialReplyRef.current = startStreamedReply(attachment.publishedText)");
    expect(app).toContain("<MessageTokenCount content={output.content} />");
    const bubble = app.slice(app.indexOf("function MessageBubble("), app.indexOf("function CortexOrb("));
    expect(bubble.indexOf("<MessageTokenCount")).toBeGreaterThan(bubble.indexOf('className="message__actions"'));
    expect(bubble.indexOf("cleanup?.fullBlock")).toBeLessThan(bubble.indexOf("<MessageTokenCount"));
  });
});
