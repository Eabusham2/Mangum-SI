import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ScheduleRecord, ScheduledOccurrence } from "../src/shared/clock";
import type { TriggerSource, TriggerWatchSpec } from "../src/shared/triggers";
import { ClockWorkspacePanel } from "../src/renderer/src/ClockWorkspacePanel";
import { triggerSourceLabel } from "../src/renderer/src/triggerPresentation";

// Renderer presentation fixture: seed the panel's read state for an inert server render. Effects
// and click handlers do not run; no desktop connection or neural owner exists.
const seed = vi.hoisted(() => ({ active: false, cursor: 0, values: [] as unknown[] }));
vi.mock("react", async original => {
  const actual = await original<typeof import("react")>();
  return { ...actual, useState: (initial: unknown) => {
    const position = seed.cursor++;
    return actual.useState(seed.active && position < seed.values.length ? seed.values[position] : initial);
  } };
});

const now = "2030-01-02T03:04:05.000Z";
const trigger: TriggerWatchSpec = { version: 1,
  source: { kind: "tool", toolId: "mcp:mail:list", action: "call", arguments: {}, everyMs: 60000,
    itemsPath: ["messages"], idPath: ["id"], retrySafe: true }, mode: "new", fireInitially: false };
function schedule(changes: Partial<ScheduleRecord> = {}): ScheduleRecord {
  return { id: "watch-one", brainId: "fixture", label: "New mail", revision: 1,
    kind: "event", state: "active", delivery: "wake", task: "Review the observed message",
    timeZone: "UTC", loadWhenDue: false, missedPolicy: "coalesce", nextIndex: 0,
    eventKey: "internal-watch-key-do-not-present", authorizationRevision: "fixture-authority",
    createdAt: now, updatedAt: now, trigger, ...changes };
}
function occurrence(changes: Partial<ScheduledOccurrence> = {}): ScheduledOccurrence {
  return { id: "occurrence-one", brainId: "fixture", scheduleId: "watch-one", index: 1,
    turnId: "saved-turn-one", input: "Review the observed message", inputSha256: "a".repeat(64),
    delivery: "wake", label: "New mail", authorizationRevision: "fixture-authority", scheduleRevision: 1,
    loadWhenDue: false, dueAt: now, createdAt: now, updatedAt: now, missedIntervals: 0,
    state: "review-required", waitingFor: "review", eventId: "observed-message-one", ...changes };
}
function render(schedules: ScheduleRecord[], occurrences: ScheduledOccurrence[] = []): string {
  seed.cursor = 0; seed.active = true;
  seed.values = [undefined, { entries: schedules, total: schedules.length }, { entries: [], total: 0 },
    { entries: occurrences, total: occurrences.length }];
  try { return renderToStaticMarkup(createElement(ClockWorkspacePanel, { brainId: "fixture" })); }
  finally { seed.active = false; }
}

describe("event watches in the existing clock panel", () => {
  beforeEach(() => { vi.stubGlobal("window", { omni: { clock: {} } }); });
  afterEach(() => { seed.active = false; seed.values = []; vi.unstubAllGlobals(); });

  it.each<[TriggerSource, string]>([
    [{ kind: "event", topic: "build.finished" }, "Topic: build.finished"],
    [trigger.source, "mcp:mail:list · call"],
    [{ kind: "app", everyMs: 1000, match: { name: "Editor" } }, "App opened: Editor"],
    [{ kind: "app", everyMs: 1000, event: "closed", match: { path: "/Apps/Editor" } }, "App closed: /Apps/Editor"],
    [{ kind: "app", everyMs: 1000, event: "opened", match: { name: "Editor", path: "/Apps/Editor" } }, "App opened: Editor · /Apps/Editor"]
  ])("labels a %j source without exposing the internal subscription key", (source, expected) => {
    expect(triggerSourceLabel(source)).toBe(expected);
    const html = render([schedule({ trigger: { ...trigger, source } })]);
    expect(html).toContain(expected);
    expect(html).toContain("<summary>Event source</summary>");
    expect(html).not.toContain("internal-watch-key-do-not-present");
    expect(html).toContain("Cancel watch");
  });

  it.each(["waiting", "error", "approval-required", "review-required"] as const)(
    "keeps %s source status and authored details available in the existing disclosure", state => {
      const detail = `Source ${state}: inspect current access`;
      const html = render([schedule({ watchRuntime: { status: { state, detail, at: now } } })]);
      expect(html).toContain(detail);
      expect(html).toContain("&quot;retrySafe&quot;: true");
      expect(html).toContain("&quot;messages&quot;");
      expect(html).toContain(">Review access</button>");
    }
  );

  it("preserves paused/cancelled controls without adding another watch management surface", () => {
    const paused = render([schedule({ state: "paused" })]);
    expect(paused).toContain(">Resume</button>");
    expect(paused).not.toContain(">Pause</button>");
    const cancelled = render([schedule({ state: "cancelled" })]);
    expect(cancelled).toContain("<summary>Event source</summary>");
    expect(cancelled).not.toContain("Cancel watch");
    expect(cancelled).not.toContain(">Review access</button>");
  });

  it("renders incoming event data as escaped inspectable text, not executable markup", () => {
    const html = render([schedule()], [occurrence({ eventData: { subject: '<script>alert("untrusted")</script>' } })]);
    expect(html).toContain("<summary>Event details</summary>");
    expect(html).toContain("observed-message-one");
    expect(html).toContain("&lt;script&gt;alert");
    expect(html).not.toContain("<script>");
    expect(html).toContain("Review &amp; continue saved task");
  });

  it.each([null, false, 0, ""])("does not hide a present falsy event payload (%j)", eventData => {
    const html = render([], [occurrence({ eventData })]);
    expect(html).toContain("<summary>Event details</summary>");
  });

  it("does not invent event details for a timer occurrence without a payload", () => {
    expect(render([], [occurrence()])).not.toContain("<summary>Event details</summary>");
  });
});
