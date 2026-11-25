import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ChatSelfWaitStatus, completedSelfWaitTurn, isVisibleScheduledWake, selfWaitDuration, selfWaitLabel } from "../src/renderer/src/ChatSelfWaitStatus";
import type { ClockSelfWaitSummary } from "../src/shared/clock";
import { chatMessageSelfWaitId, chatNoReplyPresentation } from "../src/renderer/src/chatTurnPresentation";
import type { ActionEvent, ChatMessage, ChatStreamEvent } from "../src/shared/types";

const wait: ClockSelfWaitSummary = { id: "wait-one", brainId: "owner", scheduleId: "schedule-one", scheduleRevision: 1,
  kind: "timer", state: "waiting", remainingMs: 62000, dueAt: "2030-01-01T00:01:02Z" };

describe("quiet self-wait footer", () => {
  it("uses actual saved Clock action receipts for late-EOS history, not tool prose", () => {
    const event: ActionEvent = { id: "action", brainId: "owner", chatTurnId: "origin-turn", createdAt: "2030-01-01T00:00:00Z",
      updatedAt: "2030-01-01T00:00:00Z", state: "complete", action: { kind: "tool", source: "brain", toolId: "studio.schedule", action: "wait", arguments: {} },
      execution: { id: "execution", toolId: "studio.schedule", action: "wait", state: "complete", startedAt: "2030-01-01T00:00:00Z",
        output: { format: "omni-self-wait", selfWait: { brainId: "owner", id: "a".repeat(64) } } } };
    expect(completedSelfWaitTurn(event)).toBe("origin-turn");
    expect(completedSelfWaitTurn({ ...event, state: "running" })).toBeUndefined();
    expect(completedSelfWaitTurn({ ...event, action: { ...event.action, toolId: "mcp.reader" } })).toBeUndefined();
    expect(completedSelfWaitTurn({ ...event, execution: { ...event.execution!, output: "omni-self-wait" } })).toBeUndefined();
  });
  it("opens live output only for an exact Main-authored scheduled start in this brain", () => {
    const occurrenceId = "a".repeat(64);
    const event: ChatStreamEvent = { type: "chat-state", state: "started", id: "stream-frame", brainId: "owner",
      turnId: `scheduled-${occurrenceId}`, sequence: 0, createdAt: "2030-01-01T00:00:00Z",
      scheduledWake: { scheduleId: "schedule-one", occurrenceId, selfWaitId: "b".repeat(64) } };
    expect(isVisibleScheduledWake(event, "owner", null)).toBe(true);
    expect(isVisibleScheduledWake(event, "other", null)).toBe(false);
    expect(isVisibleScheduledWake(event, "owner", "human-turn")).toBe(false);
    expect(isVisibleScheduledWake({ ...event, scheduledWake: undefined }, "owner", null)).toBe(false);
    expect(isVisibleScheduledWake({ ...event, turnId: "another-turn" }, "owner", null)).toBe(false);
    expect(isVisibleScheduledWake({ ...event, state: "queued" }, "owner", null)).toBe(false);
  });
  it("recognizes durable native wait metadata without inventing no-reply labels", () => {
    const message: ChatMessage = { id: "saved", role: "brain", content: "", createdAt: "2030-01-01T00:00:00Z", generationEnd: "no-reply" };
    expect(chatNoReplyPresentation(message)).toBeDefined();
    const native = { ...message, self_wait_id: "a".repeat(64) };
    expect(chatMessageSelfWaitId(native)).toBe("a".repeat(64)); expect(chatNoReplyPresentation(native)).toBeUndefined();
    expect(chatMessageSelfWaitId({ ...message, selfWaitId: "clock-wait-one" })).toBe("clock-wait-one");
    expect(chatMessageSelfWaitId({ ...native, role: "human" })).toBeUndefined();
    expect(chatMessageSelfWaitId({ ...native, self_wait_id: "invalid\nidentity" })).toBeUndefined();
  });
  it("counts down using elapsed monotonic time rather than changing wall clocks", () => {
    expect(selfWaitLabel(wait, 0)).toBe("Coming back in 1m 2s");
    expect(selfWaitLabel(wait, 1500)).toBe("Coming back in 1m 1s");
    expect(selfWaitLabel(wait, 61000)).toBe("Coming back in 1s");
    expect(selfWaitLabel(wait, -1000)).toBe("Coming back in 1m 2s");
    expect(selfWaitDuration(90061000)).toBe("1d 1h 1m 1s");
  });

  it("never stays at zero while actual wake admission is pending", () => {
    expect(selfWaitLabel(wait, 62001)).toBe("Coming back when the saved wakeup is ready…");
    expect(selfWaitLabel({ ...wait, state: "ready", remainingMs: 0 }, 0)).not.toContain("0s");
    for (const [waitingFor, text] of [["load", "waiting for Load"], ["busy", "waiting for current work"],
      ["permission", "waiting for access"], ["review", "review needed"], ["retained-turn", "saved response"]] as const)
      expect(selfWaitLabel({ ...wait, state: "blocked", waitingFor }, 100000)).toContain(text);
  });

  it("shows the actual model-authored trigger condition as ordinary escaped text", () => {
    const trigger: ClockSelfWaitSummary = { ...wait, kind: "trigger", statusText: '<script>alert("not executable")</script> completes' };
    expect(selfWaitLabel(trigger, 500000)).toBe('Triggering itself when <script>alert("not executable")</script> completes');
    const html = renderToStaticMarkup(<ChatSelfWaitStatus wait={trigger} sampledAt={0} onRetry={() => undefined} />);
    expect(html).toContain("Triggering itself when &lt;script&gt;"); expect(html).not.toContain("<script>");
    expect(html).not.toContain("typing"); expect(html).not.toContain("dialog");
    expect(html).toContain('class="chat-tool-status"');
  });

  it("does not duplicate the live responding UI or fabricate a wait when none is saved", () => {
    expect(selfWaitLabel({ ...wait, state: "continuing" }, 0)).toBeUndefined();
    expect(renderToStaticMarkup(<ChatSelfWaitStatus wait={{ ...wait, state: "continuing" }} sampledAt={0} onRetry={() => undefined} />)).toBe("");
    expect(renderToStaticMarkup(<ChatSelfWaitStatus sampledAt={0} onRetry={() => undefined} />)).toBe("");
  });

  it("offers a small refresh status rather than pretending failed reads are completed wakeups", () => {
    const html = renderToStaticMarkup(<ChatSelfWaitStatus wait={wait} sampledAt={0} error="Waiting status unavailable" onRetry={() => undefined} />);
    expect(html).toContain("Waiting status unavailable"); expect(html).toContain(">Refresh</button>");
    expect(html).not.toContain("Coming back in"); expect(html).not.toContain("role=\"alert\"");
  });
});
