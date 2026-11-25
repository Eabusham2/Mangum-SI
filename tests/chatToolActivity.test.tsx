import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { ActionEvent } from "../src/shared/types";
import { chatToolActivity, completedToolOutput, fileDiffRows, fileDiffSummary, fileWritePreview, toolTextResult } from "../src/renderer/src/chatToolActivity";
import { ChatToolActivityDetails } from "../src/renderer/src/ChatToolActivityDetails";
import { ChatToolActivitySummary } from "../src/renderer/src/ChatToolActivitySummary";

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
