import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import { ChatToolActivitySummary } from "../src/renderer/src/ChatToolActivitySummary";
import { Icon } from "../src/renderer/src/icons";
import type { ToolIcon } from "../src/shared/toolIcons";
import { ToolGlyph } from "../src/renderer/src/ToolGlyph";

describe("compact action-specific tool summary", () => {
  it("keeps the existing compact styles and adds a local, decorative action icon", () => {
    const html = renderToStaticMarkup(<ChatToolActivitySummary activity={{ title: "Set an alarm", detail: "7:30 AM" }} icon="clock" stateLabel="Done" />);
    expect(html).toContain('class="chat-action-card__icon"');
    expect(html).toContain('class="chat-action-card__summary-copy"');
    expect(html).toContain("Set an alarm"); expect(html).toContain("7:30 AM");
    expect(html).toContain('aria-hidden="true"'); expect(html).not.toMatch(/<img|https?:|Used .*tool/);
    expect(renderToStaticMarkup(<Icon name="pencil" />)).not.toBe(renderToStaticMarkup(<Icon name="clock" />));
  });
  it("escapes custom tool names and preserves state, detail and child work", () => {
    const html = renderToStaticMarkup(<ChatToolActivitySummary activity={{ title: '<script>Read chat</script>', detail: 'name & notes' }}
      icon="chat" stateLabel="Needs approval" childStatus="Waiting" />);
    expect(html).toContain("&lt;script&gt;Read chat&lt;/script&gt;"); expect(html).not.toContain("<script>");
    expect(html).toContain("Needs approval · name &amp; notes · Waiting");
  });
  it("renders an authored built-in or custom local path without creating tool-owned elements", () => {
    const chosen = renderToStaticMarkup(<ToolGlyph declaredIcon={{ kind: "builtin", name: "clock" }} fallback="code" />);
    expect(chosen).toBe(renderToStaticMarkup(<Icon name="clock" size={15} />));
    const custom = renderToStaticMarkup(<ChatToolActivitySummary activity={{ title: "Read notes" }} icon="file" stateLabel="Done"
      declaredIcon={{ kind: "svg", paths: ["M3 12 L9 18 L21 6"] }} />);
    expect(custom).toContain('d="M3 12 L9 18 L21 6"');
    expect(custom).toContain('viewBox="0 0 24 24"');
    expect(custom).not.toMatch(/<img|<script|href=|onload=|foreignObject/);
    const invalid = { kind: "svg", paths: ['M0 0" onload="bad()'] } as ToolIcon;
    expect(renderToStaticMarkup(<ToolGlyph declaredIcon={invalid} fallback="file" />))
      .toBe(renderToStaticMarkup(<Icon name="file" size={15} />));
  });
  it("wires descriptors and icons into the existing timeline rather than a second tool UI", () => {
    const app = readFileSync(new URL("../src/renderer/src/App.tsx", import.meta.url), "utf8");
    expect(app).toContain("<ToolActivityDescriptions brainId={brain.id}");
    expect(app).toContain("useToolActivityDescription(event.brainId, event.action.toolId)");
    expect(app).toContain("chatToolActivity(event, description)");
    expect(app).toContain("chatToolActivityIcon(event, description)");
    expect(app).toContain("chatToolDeclaredIcon(event, description)");
    expect(app).toContain("<ChatToolActivityDetails");
    expect(app).toContain("<ChatToolActivitySummary event={event}");
  });
});
