/** Pure presentation fixtures: no tools, browser, clock, file or provider runs. */
import { describe, expect, it } from "vitest";
import type { ActionEvent } from "../src/shared/types";
import { chatToolActivity, chatToolActivityIcon, chatToolActivityStateLabel, chatToolDeclaredIcon, completedToolOutput, type ChatToolDescription } from "../src/renderer/src/chatToolActivity";
import type { ToolIcon } from "../src/shared/toolIcons";

const at = "2026-11-18T00:00:00Z";
function event(toolId: string, action: string, args: Record<string, unknown> = {}, output: unknown = {}, state: ActionEvent["state"] = "complete"): ActionEvent {
  return { id: "action", brainId: "owner", state, createdAt: at, updatedAt: at,
    action: { kind: "tool", source: "brain", toolId, action, arguments: args },
    execution: { id: "execution", toolId, action, state: "complete", startedAt: at, finishedAt: at, output } };
}
function title(toolId: string, action: string, output: unknown = {}, state: ActionEvent["state"] = "complete", args: Record<string, unknown> = {}) {
  return chatToolActivity(event(toolId, action, args, output, state)).title;
}

describe("action-specific tool activity from matching receipts", () => {
  it("distinguishes time lookup, timer/alarm creation, cancellation and event watching", () => {
    expect(title("system.time", "now")).toBe("Checked current time");
    expect(title("studio.schedule", "create", {}, "running", { kind: "timer" })).toBe("Setting timer");
    expect(title("studio.schedule", "create", { kind: "timer", state: "active" })).toBe("Set timer");
    expect(title("studio.schedule", "create", { kind: "at", state: "active" })).toBe("Set alarm");
    const cancelled = event("studio.schedule", "cancel", {}, { kind: "timer", state: "cancelled" });
    expect(chatToolActivity(cancelled).title).toBe("Cancelled timer"); expect(chatToolActivityStateLabel(cancelled)).toBe("Cancelled");
    expect(title("studio.schedule", "edit", { kind: "timer", state: "active" })).toBe("Updated timer");
    expect(title("studio.schedule", "watch", { state: "active", trigger: {} })).toBe("Created event watch");
    expect(title("studio.schedule", "signal")).toBe("Sent event signal");
    expect(title("studio.schedule", "resume-occurrence", { state: "pending" })).toBe("Queued saved wakeup");
  });

  it("shows a saved quiet wait without claiming its future task completed", () => {
    const waiting = event("studio.schedule", "wait", { delayMs: 1000 }, { format: "omni-self-wait", selfWait: { state: "waiting", statusText: "the build finishes" } });
    expect(chatToolActivity(waiting)).toEqual({ title: "Wait scheduled", detail: "the build finishes" });
    expect(chatToolActivityStateLabel(waiting)).toBe("Waiting");
    expect(title("studio.schedule", "wait", { format: "omni-self-wait-superseded" })).toBe("Wait superseded");
    expect(title("studio.schedule", "wait", { format: "omni-self-wait-retired" })).toBe("Wait ended");
  });

  it("treats stopwatch running/paused states as observed clock state rather than a failed command", () => {
    const started = event("studio.stopwatch", "start", {}, { state: "running", elapsedMs: 0 });
    expect(chatToolActivity(started).title).toBe("Started stopwatch"); expect(chatToolActivityStateLabel(started)).toBe("In progress");
    expect(title("studio.stopwatch", "pause", { state: "paused" })).toBe("Paused stopwatch");
    expect(title("studio.stopwatch", "lap", { state: "running" })).toBe("Recorded stopwatch lap");
    expect(title("studio.stopwatch", "performance")).toBe("Read measured performance");
  });

  it("uses compact chat/history verbs and keeps read separate from search", () => {
    expect(title("brain.history", "read", {}, "running")).toBe("Reading chat");
    expect(title("brain.history", "read")).toBe("Read chat");
    const search = event("brain.history", "search", { query: "my earlier request" }, { entries: [] });
    expect(chatToolActivity(search)).toEqual({ title: "Searched chat", detail: "my earlier request" });
    expect(chatToolActivityIcon(search)).toBe("search"); expect(chatToolActivityIcon(event("brain.history", "read"))).toBe("chat");
  });

  it.each(["proposed", "approval-required", "failed", "stopped"] as const)("keeps %s work as intent, not invented completed history", state => {
    const pending = event("studio.schedule", "create", { kind: "timer" }, { kind: "timer", state: "active" }, state);
    expect(chatToolActivity(pending).title).toBe("Set timer");
    expect(completedToolOutput(pending)).toBeUndefined(); expect(chatToolActivityStateLabel(pending)).toBeUndefined();
    expect(title("brain.history", "search", { entries: [] }, state)).toBe("Search chat");
  });

  it("does not promote an unrelated result or its paused/error status", () => {
    const mismatch = event("web.search", "search", { query: "chosen query" }, { state: "paused" });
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
    const uncertain = event("integration.calendar", "update", {}, { format: "omni-calendar", data: { operationId: "actual-operation", state: "outcome-unknown" } });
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
    const actual = event("plugin.jobs", "create", {}, output);
    expect(chatToolActivity(actual).title).toBe("Create"); expect(chatToolActivityStateLabel(actual)).toBe(label);
  });

  it("distinguishes model-added tools, disabled existing packages and command errors", () => {
    expect(title("studio.tools", "create", { state: "registered", enabled: true, instanceEnabled: true })).toBe("Added tool");
    const disabled = event("studio.tools", "activate", {}, { state: "disabled", enabled: false });
    expect(chatToolActivity(disabled).title).toBe("Activate tool"); expect(chatToolActivityStateLabel(disabled)).toBe("Disabled");
    const failed = event("system.shell", "run", { command: "inert-test" }, { exitCode: 2 });
    expect(chatToolActivity(failed).title).toBe("Run command"); expect(chatToolActivityStateLabel(failed)).toBe("Exit code 2");
    expect(title("system.shell", "capabilities")).toBe("Checked command support");
  });

  it("keeps an accepted MCP background task pending until a result receipt exists", () => {
    const id = "mcp.connected.worker";
    const task = event(id, "call-task", {}, { format: "omni-mcp-task", version: 1, wireVersion: "mcp-2025-11-25",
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
    const write = event("system.files", "write", { path: "/project/new.ts", create: true }, { sha256: "a".repeat(64), bytes: 3,
      editPreview: { format: "omni-file-edit-preview", version: 1, path: "/project/new.ts", consistency: "observed-before-write",
        before: { state: "absent" }, after: { sha256: "a".repeat(64), bytes: 3, text: "new" } } });
    expect(chatToolActivity(write).title).toBe("Created file"); expect(chatToolActivityIcon(write)).toBe("pencil");
    const argsOnly = event("system.files", "write", { path: "/project/new.ts", create: true }, { created: true });
    expect(chatToolActivity(argsOnly).title).toBe("Saved file");
    const wrong = structuredClone(write); wrong.execution!.toolId = "windows.files";
    expect(chatToolActivity(wrong).title).toBe("Edit file");
  });

  it("uses matching custom metadata with natural first-word changes, and neutral unknown verbs", () => {
    const actual = event("plugin.notes", "read_saved", {}, {}, "running");
    const description: ChatToolDescription = { id: "plugin.notes", label: "My notes", actionTitles: { read_saved: "Read stored notes" } };
    expect(chatToolActivity(actual, description).title).toBe("Reading stored notes");
    expect(chatToolActivity({ ...actual, state: "complete" }, description).title).toBe("Read stored notes");
    expect(chatToolActivityIcon(actual, description)).toBe("file");
    const unknown = event("plugin.sprite", "rotateSprites");
    expect(chatToolActivity(unknown).title).toBe("Rotate Sprites");
    expect(chatToolActivity(unknown).title).not.toBe("Tool action");
  });

  it.each([
    ["Read chat", "chat"], ["Edit a file", "pencil"], ["Set an alarm", "clock"], ["Search inbox", "search"],
    ["Send a message", "send"], ["Run command", "terminal"]
  ] as const)("infers only a fixed local icon from the matching authored title %s", (label, icon) => {
    const actual = event("mcp.connected.tool", "call");
    expect(chatToolActivityIcon(actual, { id: actual.action.toolId!, label })).toBe(icon);
    expect(chatToolActivity(actual, { id: actual.action.toolId!, label }).title).not.toBe("Call");
    expect(chatToolActivityIcon(actual, { id: "different-tool", label })).toBe("code");
    expect(chatToolActivityIcon(actual, { id: actual.action.toolId!, label: "https://untrusted.invalid/icon.svg" })).toBe("code");
  });

  it("prefers an exact action's validated declared icon over the tool's default icon", () => {
    const actual = event("plugin.authored", "read");
    const description: ChatToolDescription = { id: "plugin.authored", label: "Authored helper", icon: { kind: "builtin", name: "brain" },
      actionIcons: { read: { kind: "builtin", name: "file" } } };
    expect(chatToolDeclaredIcon(actual, description)).toEqual({ kind: "builtin", name: "file" });
    expect(chatToolDeclaredIcon(event("plugin.authored", "other"), description)).toEqual({ kind: "builtin", name: "brain" });
    expect(chatToolDeclaredIcon(actual, { ...description, id: "unrelated-tool" })).toBeUndefined();
    expect(chatToolDeclaredIcon(actual)).toBeUndefined();
  });

  it("accepts inert custom path data but rejects external SVG/remote-image payloads", () => {
    const actual = event("plugin.authored", "run"), icon: ToolIcon = { kind: "svg", paths: ["M3 3 L21 21"] };
    expect(chatToolDeclaredIcon(actual, { id: "plugin.authored", label: "Custom glyph", icon })).toEqual(icon);
    for (const malformed of [{ kind: "url", url: "https://untrusted.invalid/logo.svg" },
      { kind: "svg", paths: ['M3 3" onload="alert(1)'] }, { kind: "svg", paths: ["<script>alert(1)</script>"] },
      { kind: "builtin", name: "https://untrusted.invalid/logo.png" }]) {
      expect(chatToolDeclaredIcon(actual, { id: "plugin.authored", label: "Invalid glyph", icon: malformed as ToolIcon })).toBeUndefined();
    }
  });

  it("falls back from an invalid declared action glyph without trusting inherited action keys", () => {
    const actual = event("plugin.authored", "read"), base: ToolIcon = { kind: "builtin", name: "brain" };
    const invalid = { kind: "svg", paths: ["url(https://untrusted.invalid/path)"] } as ToolIcon;
    expect(chatToolDeclaredIcon(actual, { id: "plugin.authored", label: "Helper", icon: base, actionIcons: { read: invalid } })).toEqual(base);
    const inherited = Object.create({ read: { kind: "builtin", name: "clock" } });
    expect(chatToolDeclaredIcon(actual, { id: "plugin.authored", label: "Helper", icon: base, actionIcons: inherited })).toEqual(base);
  });
});
