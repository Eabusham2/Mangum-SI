import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { ActionEvent } from "../src/shared/types";
import {
  chatToolActivity,
  completedToolOutput,
  fileDiffRows,
  fileDiffSummary,
  fileWritePreview,
  toolTextResult,
  chatToolActivityIcon,
  chatToolActivityStateLabel,
  chatToolDeclaredIcon,
  type ChatToolDescription
} from "../src/renderer/src/chatToolActivity";
import { ChatToolActivityDetails } from "../src/renderer/src/ChatToolActivityDetails";
import { ChatToolActivitySummary } from "../src/renderer/src/ChatToolActivitySummary";
import type { ToolIcon } from "../src/shared/toolIcons";

const event = (output: unknown = {}): ActionEvent => ({ id: "recorded-action", brainId: "owner", state: "complete", createdAt: "2026-11-07T00:00:00Z", updatedAt: "2026-11-07T00:00:00Z",
  action: { kind: "tool", source: "brain", toolId: "system.files", action: "write", arguments: { path: "/project/main.ts", content: "not evidence" } },
  execution: { id: "recorded-execution", state: "complete", toolId: "system.files", action: "write", startedAt: "2026-11-07T00:00:00Z", output } });
const preview = () => ({ format: "omni-file-edit-preview", version: 1, path: "/project/main.ts", consistency: "observed-before-write",
  before: { state: "text", text: "old\n", bytes: 4, sha256: "b".repeat(64) }, after: { text: "new\n", bytes: 4, sha256: "a".repeat(64) } });
const write = () => event({ sha256: "a".repeat(64), bytes: 4, editPreview: preview() });
function observedChange(before: string | null, after: string): ActionEvent {
  const encoder = new TextEncoder(), bytes = encoder.encode(after).byteLength;
  return event({ sha256: "a".repeat(64), bytes, editPreview: { ...preview(),
    before: before === null ? { state: "absent", bytes: 0 } : { state: "text", text: before, bytes: encoder.encode(before).byteLength, sha256: "b".repeat(64) },
    after: { text: after, bytes, sha256: "a".repeat(64) } } });
}

describe("recorded chat tool activity", () => {
  it("uses specific intent/progress/result labels without promoting a failed or unmatched result", () => {
    expect(chatToolActivity(write())).toEqual({ title: "Edited file", detail: "/project/main.ts" });
    expect(chatToolActivity({ ...write(), state: "running" }).title).toBe("Editing file");
    for (const state of ["proposed", "approval-required", "stopped", "failed"] as const) {
      expect(chatToolActivity({ ...write(), state }).title).toBe("Edit file");
      expect(fileWritePreview({ ...write(), state })).toBeUndefined();
    }
    const wrong = { ...write(), execution: { ...write().execution!, action: "read" } };
    expect(completedToolOutput(wrong)).toBeUndefined();
    expect(chatToolActivity(wrong).title).toBe("Edit file");
    expect(fileWritePreview(wrong)).toBeUndefined();
  });
  it("accepts only bounded matching recorded edit receipts, not arguments or old disk contents", () => {
    expect(fileWritePreview(write())).toEqual(preview());
    expect(fileWritePreview(event())).toBeUndefined();
    for (const change of [{ format: "other" }, { version: 2 }, { after: { ...preview().after, sha256: "c".repeat(64) } },
      { before: { state: "text", text: "x".repeat(65_537) } }, { before: { state: "text" } }, { before: { state: "absent", text: "not absent" } },
      { before: { state: "unavailable", reason: {} } }]) {
      expect(fileWritePreview(event({ sha256: "a".repeat(64), bytes: 4, editPreview: { ...preview(), ...change } }))).toBeUndefined();
    }
    const old = write(); old.action.arguments.path = "/project/sub/../main.ts";
    expect(fileWritePreview(old)?.path).toBe("/project/main.ts");
  });
  it("compares actual lines including empty files and newline-only changes in linear bounded hunks", () => {
    expect(fileDiffRows("head\nold\ntail\n", "head\nnew\ntail\n").rows).toEqual([
      { kind: "context", value: "head\n", before: 1, after: 1 }, { kind: "removed", value: "old\n", before: 2 },
      { kind: "added", value: "new\n", after: 2 }, { kind: "context", value: "tail\n", before: 3, after: 3 }
    ]);
    expect(fileDiffRows("", "created\n").rows).toEqual([{ kind: "added", value: "created\n", after: 1 }]);
    expect(fileDiffRows("same\n", "same").rows.map(row => [row.kind, row.value])).toEqual([["removed", "same\n"], ["added", "same"]]);
    expect(fileDiffRows("same", "same")).toEqual({ rows: [], omittedRows: 0 });
    expect(fileDiffRows("x".repeat(65_537), "y").rows).toEqual([]);
    const many = fileDiffRows("\n".repeat(65_536), "x\n".repeat(32_768));
    expect(many.rows).toHaveLength(600); expect(many.omittedRows).toBe(98_304 - 600);
  });
  it("defers hidden command formatting and bounds even large recorded streams", () => {
    const command = event({ stdout: "x".repeat(2_097_152), stderr: "y".repeat(2_097_152), exitCode: 0 });
    command.action.toolId = command.execution!.toolId = "system.shell";
    const html = renderToStaticMarkup(<ChatToolActivityDetails event={command} />);
    expect(html).toContain("Command output"); expect(html).not.toContain("<pre"); expect(html.length).toBeLessThan(200);
    expect(toolTextResult(command)?.content.length).toBe(65_536);
    expect(toolTextResult(command)?.note).toContain("Display shortened");
  });
  it("renders escaped, keyboard-native collapsed disclosure and defers file bodies until opened", () => {
    const changed = write(); (changed.execution!.output as { editPreview: { path: string } }).editPreview.path = "<script>alert(1)</script>";
    const html = renderToStaticMarkup(<ChatToolActivityDetails event={changed} />);
    expect(html).toContain("<details"); expect(html).toContain("<summary>View changes — &lt;script&gt;");
    expect(html).not.toContain("<script>"); expect(html).not.toContain("<pre");
    expect(renderToStaticMarkup(<ChatToolActivityDetails event={event()} />)).toBe("");
  });
  it("presents read ranges, search entries, command output and paused agent outcomes from matching results", () => {
    const read = event({ format: "omni-file-page", encoding: "utf8", content: "page", offset: 4, bytes: 4, complete: false, source: { displayName: "readme.txt" } });
    read.action.action = read.execution!.action = "read-segment";
    expect(chatToolActivity(read)).toEqual({ title: "Read file", detail: "readme.txt" });
    expect(toolTextResult(read)).toMatchObject({ label: "Read content", content: "page", note: "Bytes 4–8 · More file content available" });
    const search = event({ format: "omni-file-search-page", matches: [{ path: "/project/one.ts" }], hasMore: true });
    search.action.action = search.execution!.action = "search";
    expect(toolTextResult(search)).toMatchObject({ label: "Search results", content: "/project/one.ts", note: "More results available" });
    const command = event({ stdout: "out", stderr: "err", exitCode: 0 }); command.action.toolId = command.execution!.toolId = "system.shell";
    expect(toolTextResult(command)).toMatchObject({ label: "Command output", content: "out\nerr", note: "Exit code 0" });
    const agent = event({ state: "paused", results: [{ ordinal: 0, state: "paused", reason: "allocation" }] });
    agent.action.toolId = agent.execution!.toolId = "agent.fork";
    expect(chatToolActivity(agent).title).toBe("Agent work paused");
    expect(toolTextResult(agent)).toMatchObject({ content: "Agent 1: paused — allocation", note: "Paused; the objective is not complete" });
  });
});

describe("complete recorded file-change totals", () => {
  it("counts full replacement hunks independently from the shortened 600-row display", () => {
    const before = "\n".repeat(65_536), after = "x\n".repeat(32_768), change = observedChange(before, after);
    expect(fileDiffRows(before, after).rows).toHaveLength(600);
    expect(fileDiffSummary(change)).toEqual({ added: 32_768, removed: 65_536 });
  });
  it("uses actual observed newlines, empty/created files and UTF-8 byte completeness", () => {
    expect(fileDiffSummary(observedChange("head\nold\ntail\n", "head\nnew\ntail\n"))).toEqual({ added: 1, removed: 1 });
    expect(fileDiffSummary(observedChange(null, "new\nsecond"))).toEqual({ added: 2, removed: 0 });
    expect(fileDiffSummary(observedChange(null, ""))).toEqual({ added: 0, removed: 0 });
    expect(fileDiffSummary(observedChange("a\nb", ""))).toEqual({ added: 0, removed: 2 });
    expect(fileDiffSummary(observedChange("same\n", "same"))).toEqual({ added: 1, removed: 1 });
    expect(fileDiffSummary(observedChange("same", "same"))).toEqual({ added: 0, removed: 0 });
    expect(fileDiffSummary(observedChange("你\n", "好\n"))).toEqual({ added: 1, removed: 1 });
  });
  it("never reports exact-looking totals for missing, unavailable, oversized or incomplete text", () => {
    const base = preview();
    for (const patch of [
      { before: { state: "unavailable", bytes: 90000, reason: "Previous file not captured" } },
      { before: { ...base.before, bytes: 100 } }, { before: { state: "text", text: "old\n" } },
      { before: { state: "absent", bytes: 3 } }, { after: { ...base.after, text: "n" } },
      { after: { sha256: base.after.sha256, bytes: 4 } }
    ]) expect(fileDiffSummary(event({ sha256: base.after.sha256, bytes: 4, editPreview: { ...base, ...patch } }))).toBeUndefined();
    expect(fileDiffSummary(observedChange("old", "🙂".repeat(20000)))).toBeUndefined();
    expect(fileDiffSummary({ ...write(), state: "running" })).toBeUndefined();
    const unmatched = write(); unmatched.execution!.action = "read"; expect(fileDiffSummary(unmatched)).toBeUndefined();
  });
  it("shows green/red signed totals beside completed activity and View changes with a readable legend", () => {
    const change = observedChange("old\n", "new\nsecond\n");
    const compact = renderToStaticMarkup(<ChatToolActivitySummary event={change} activity={{ title: "Edited file", detail: "/project/main.ts" }} icon="pencil" stateLabel="Done" />);
    const details = renderToStaticMarkup(<ChatToolActivityDetails event={change} />);
    for (const html of [compact, details]) {
      expect(html).toContain('class="chat-file-diff-counts__added"'); expect(html).toContain('+2</span>');
      expect(html).toContain('class="chat-file-diff-counts__removed"'); expect(html).toContain('−1</span>');
      expect(html).toContain('aria-label="2 lines added, 1 line removed"');
    }
    expect(details).toContain("View changes"); expect(details).not.toContain("<pre");
  });
});

/** Pure presentation fixtures: no tools, browser, clock, file or provider runs. */
const at = "2026-11-18T00:00:00Z";
function activityEvent(toolId: string, action: string, args: Record<string, unknown> = {}, output: unknown = {}, state: ActionEvent["state"] = "complete"): ActionEvent {
  return { id: "action", brainId: "owner", state, createdAt: at, updatedAt: at,
    action: { kind: "tool", source: "brain", toolId, action, arguments: args },
    execution: { id: "execution", toolId, action, state: "complete", startedAt: at, finishedAt: at, output } };
}
function title(toolId: string, action: string, output: unknown = {}, state: ActionEvent["state"] = "complete", args: Record<string, unknown> = {}) {
  return chatToolActivity(activityEvent(toolId, action, args, output, state)).title;
}

describe("action-specific tool activity from matching receipts", () => {
  it("distinguishes time lookup, timer/alarm creation, cancellation and event watching", () => {
    expect(title("system.time", "now")).toBe("Checked current time");
    expect(title("studio.schedule", "create", {}, "running", { kind: "timer" })).toBe("Setting timer");
    expect(title("studio.schedule", "create", { kind: "timer", state: "active" })).toBe("Set timer");
    expect(title("studio.schedule", "create", { kind: "at", state: "active" })).toBe("Set alarm");
    const cancelled = activityEvent("studio.schedule", "cancel", {}, { kind: "timer", state: "cancelled" });
    expect(chatToolActivity(cancelled).title).toBe("Cancelled timer"); expect(chatToolActivityStateLabel(cancelled)).toBe("Cancelled");
    expect(title("studio.schedule", "edit", { kind: "timer", state: "active" })).toBe("Updated timer");
    expect(title("studio.schedule", "watch", { state: "active", trigger: {} })).toBe("Created event watch");
    expect(title("studio.schedule", "signal")).toBe("Sent event signal");
    expect(title("studio.schedule", "resume-occurrence", { state: "pending" })).toBe("Queued saved wakeup");
  });

  it("shows a saved quiet wait without claiming its future task completed", () => {
    const waiting = activityEvent("studio.schedule", "wait", { delayMs: 1000 }, { format: "omni-self-wait", selfWait: { state: "waiting", statusText: "the build finishes" } });
    expect(chatToolActivity(waiting)).toEqual({ title: "Wait scheduled", detail: "the build finishes" });
    expect(chatToolActivityStateLabel(waiting)).toBe("Waiting");
    expect(title("studio.schedule", "wait", { format: "omni-self-wait-superseded" })).toBe("Wait superseded");
    expect(title("studio.schedule", "wait", { format: "omni-self-wait-retired" })).toBe("Wait ended");
  });

  it("treats stopwatch running/paused states as observed clock state rather than a failed command", () => {
    const started = activityEvent("studio.stopwatch", "start", {}, { state: "running", elapsedMs: 0 });
    expect(chatToolActivity(started).title).toBe("Started stopwatch"); expect(chatToolActivityStateLabel(started)).toBe("In progress");
    expect(title("studio.stopwatch", "pause", { state: "paused" })).toBe("Paused stopwatch");
    expect(title("studio.stopwatch", "lap", { state: "running" })).toBe("Recorded stopwatch lap");
    expect(title("studio.stopwatch", "performance")).toBe("Read measured performance");
  });

  it("uses compact chat/history verbs and keeps read separate from search", () => {
    expect(title("brain.history", "read", {}, "running")).toBe("Reading chat");
    expect(title("brain.history", "read")).toBe("Read chat");
    const search = activityEvent("brain.history", "search", { query: "my earlier request" }, { entries: [] });
    expect(chatToolActivity(search)).toEqual({ title: "Searched chat", detail: "my earlier request" });
    expect(chatToolActivityIcon(search)).toBe("search"); expect(chatToolActivityIcon(activityEvent("brain.history", "read"))).toBe("chat");
  });

  it.each(["proposed", "approval-required", "failed", "stopped"] as const)("keeps %s work as intent, not invented completed history", state => {
    const pending = activityEvent("studio.schedule", "create", { kind: "timer" }, { kind: "timer", state: "active" }, state);
    expect(chatToolActivity(pending).title).toBe("Set timer");
    expect(completedToolOutput(pending)).toBeUndefined(); expect(chatToolActivityStateLabel(pending)).toBeUndefined();
    expect(title("brain.history", "search", { entries: [] }, state)).toBe("Search chat");
  });

  it("does not promote an unrelated result or its paused/error status", () => {
    const mismatch = activityEvent("web.search", "search", { query: "chosen query" }, { state: "paused" });
    mismatch.execution!.action = "fetch";
    expect(chatToolActivity(mismatch)).toEqual({ title: "Search the web", detail: "chosen query" });
    expect(chatToolActivityStateLabel(mismatch)).toBeUndefined();
  });

  it("uses separate web, browser, calendar, map and device-location actions", () => {
    expect(title("web.search", "search", {}, "running")).toBe("Searching the web");
    expect(title("web.fetch", "fetch", { status: 200 })).toBe("Read webpage");
    expect(title("web.fetch", "inspect-image")).toBe("Inspected web image");
    expect(title("browser.automation", "open")).toBe("Opened webpage");
    expect(title("browser.automation", "task", {}, "running")).toBe("Running browser task");
    expect(title("integration.calendar", "events")).toBe("Read calendar events");
    expect(title("integration.calendar", "create", { format: "omni-calendar", data: { operationId: "actual-operation", state: "complete" } })).toBe("Created calendar event");
    const uncertain = activityEvent("integration.calendar", "update", {}, { format: "omni-calendar", data: { operationId: "actual-operation", state: "outcome-unknown" } });
    expect(chatToolActivity(uncertain).title).toBe("Update calendar event"); expect(chatToolActivityStateLabel(uncertain)).toBe("Outcome unknown");
    expect(title("maps.search", "reverse")).toBe("Looked up coordinates"); expect(title("maps.display", "show")).toBe("Displayed map");
    expect(title("system.location", "current", { gpsSourceVerified: false })).toBe("Read device location");
  });

  it.each([
    [{ state: "queued" }, "Queued"], [{ state: "running" }, "In progress"], [{ state: "paused" }, "Paused"],
    [{ ok: false }, "Reported error"], [{ success: false }, "Reported error"], [{ isError: true }, "Reported error"],
    [{ error: "Provider refused" }, "Reported error"], [{ configured: false }, "Needs configuration"],
    [{ connected: false }, "Needs connection"], [{ state: "needs_configuration" }, "Needs configuration"],
    [{ operationComplete: false }, "Pending"], [{ completed: false }, "Pending"], [{ resourcePaused: true }, "Paused"]
  ] as const)("does not turn a completed adapter's %j into task success", (output, label) => {
    const actual = activityEvent("plugin.jobs", "create", {}, output);
    expect(chatToolActivity(actual).title).toBe("Create"); expect(chatToolActivityStateLabel(actual)).toBe(label);
  });

  it("distinguishes model-added tools, disabled existing packages and command errors", () => {
    expect(title("studio.tools", "create", { state: "registered", enabled: true, instanceEnabled: true })).toBe("Added tool");
    const disabled = activityEvent("studio.tools", "activate", {}, { state: "disabled", enabled: false });
    expect(chatToolActivity(disabled).title).toBe("Activate tool"); expect(chatToolActivityStateLabel(disabled)).toBe("Disabled");
    const failed = activityEvent("system.shell", "run", { command: "inert-test" }, { exitCode: 2 });
    expect(chatToolActivity(failed).title).toBe("Run command"); expect(chatToolActivityStateLabel(failed)).toBe("Exit code 2");
    expect(title("system.shell", "capabilities")).toBe("Checked command support");
  });

  it("keeps an accepted MCP background task pending until a result receipt exists", () => {
    const id = "mcp.connected.worker";
    const task = activityEvent(id, "call-task", {}, { format: "omni-mcp-task", version: 1, wireVersion: "mcp-2025-11-25",
      operationComplete: false, management: "current-session", untrustedTaskData: true,
      record: { format: "omni-mcp-task-record", authority: "historical-not-live", taskRef: "123e4567-e89b-12d3-a456-426614174000",
        source: { brainId: "owner", toolId: id }, creation: "accepted", remote: { status: "working" } } });
    expect(chatToolActivity(task).title).toBe("Remote task · in progress");
    expect(chatToolActivityStateLabel(task)).toBe("In progress");
    const description = { id, label: "Search Adobe assets" };
    expect(chatToolActivity(task, description).title).toBe("Search Adobe assets");
    const output = task.execution!.output as { record: { remote: { status: string } } };
    output.record.remote.status = "completed";
    expect(chatToolActivity(task).title).toBe("Remote task · result available");
    expect(chatToolActivity(task, description).title).toBe("Search Adobe assets");
    expect(chatToolActivityStateLabel(task)).toBe("Result available");
  });

  it("labels created files only from a matching bounded absent-before receipt", () => {
    const write = activityEvent("system.files", "write", { path: "/project/new.ts", create: true }, { sha256: "a".repeat(64), bytes: 3,
      editPreview: { format: "omni-file-edit-preview", version: 1, path: "/project/new.ts", consistency: "observed-before-write",
        before: { state: "absent" }, after: { sha256: "a".repeat(64), bytes: 3, text: "new" } } });
    expect(chatToolActivity(write).title).toBe("Created file"); expect(chatToolActivityIcon(write)).toBe("pencil");
    const argsOnly = activityEvent("system.files", "write", { path: "/project/new.ts", create: true }, { created: true });
    expect(chatToolActivity(argsOnly).title).toBe("Saved file");
    const wrong = structuredClone(write); wrong.execution!.toolId = "windows.files";
    expect(chatToolActivity(wrong).title).toBe("Edit file");
  });

  it("uses matching custom metadata with natural first-word changes, and neutral unknown verbs", () => {
    const actual = activityEvent("plugin.notes", "read_saved", {}, {}, "running");
    const description: ChatToolDescription = { id: "plugin.notes", label: "My notes", actionTitles: { read_saved: "Read stored notes" } };
    expect(chatToolActivity(actual, description).title).toBe("Reading stored notes");
    expect(chatToolActivity({ ...actual, state: "complete" }, description).title).toBe("Read stored notes");
    expect(chatToolActivityIcon(actual, description)).toBe("file");
    const unknown = activityEvent("plugin.sprite", "rotateSprites");
    expect(chatToolActivity(unknown).title).toBe("Rotate Sprites");
    expect(chatToolActivity(unknown).title).not.toBe("Tool action");
  });

  it.each([
    ["Read chat", "chat"], ["Edit a file", "pencil"], ["Set an alarm", "clock"], ["Search inbox", "search"],
    ["Send a message", "send"], ["Run command", "terminal"]
  ] as const)("infers only a fixed local icon from the matching authored title %s", (label, icon) => {
    const actual = activityEvent("mcp.connected.tool", "call");
    expect(chatToolActivityIcon(actual, { id: actual.action.toolId!, label })).toBe(icon);
    expect(chatToolActivity(actual, { id: actual.action.toolId!, label }).title).not.toBe("Call");
    expect(chatToolActivityIcon(actual, { id: "different-tool", label })).toBe("code");
    expect(chatToolActivityIcon(actual, { id: actual.action.toolId!, label: "https://untrusted.invalid/icon.svg" })).toBe("code");
  });

  it("prefers an exact action's validated declared icon over the tool's default icon", () => {
    const actual = activityEvent("plugin.authored", "read");
    const description: ChatToolDescription = { id: "plugin.authored", label: "Authored helper", icon: { kind: "builtin", name: "brain" },
      actionIcons: { read: { kind: "builtin", name: "file" } } };
    expect(chatToolDeclaredIcon(actual, description)).toEqual({ kind: "builtin", name: "file" });
    expect(chatToolDeclaredIcon(activityEvent("plugin.authored", "other"), description)).toEqual({ kind: "builtin", name: "brain" });
    expect(chatToolDeclaredIcon(actual, { ...description, id: "unrelated-tool" })).toBeUndefined();
    expect(chatToolDeclaredIcon(actual)).toBeUndefined();
  });

  it("accepts inert custom path data but rejects external SVG/remote-image payloads", () => {
    const actual = activityEvent("plugin.authored", "run"), icon: ToolIcon = { kind: "svg", paths: ["M3 3 L21 21"] };
    expect(chatToolDeclaredIcon(actual, { id: "plugin.authored", label: "Custom glyph", icon })).toEqual(icon);
    for (const malformed of [{ kind: "url", url: "https://untrusted.invalid/logo.svg" },
      { kind: "svg", paths: ['M3 3" onload="alert(1)'] }, { kind: "svg", paths: ["<script>alert(1)</script>"] },
      { kind: "builtin", name: "https://untrusted.invalid/logo.png" }]) {
      expect(chatToolDeclaredIcon(actual, { id: "plugin.authored", label: "Invalid glyph", icon: malformed as ToolIcon })).toBeUndefined();
    }
  });

  it("falls back from an invalid declared action glyph without trusting inherited action keys", () => {
    const actual = activityEvent("plugin.authored", "read"), base: ToolIcon = { kind: "builtin", name: "brain" };
    const invalid = { kind: "svg", paths: ["url(https://untrusted.invalid/path)"] } as ToolIcon;
    expect(chatToolDeclaredIcon(actual, { id: "plugin.authored", label: "Helper", icon: base, actionIcons: { read: invalid } })).toEqual(base);
    const inherited = Object.create({ read: { kind: "builtin", name: "clock" } });
    expect(chatToolDeclaredIcon(actual, { id: "plugin.authored", label: "Helper", icon: base, actionIcons: inherited })).toEqual(base);
  });
});
