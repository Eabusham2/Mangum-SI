import { createHash } from "node:crypto";
import { describe, expect, it, vi } from "vitest";
import { publishedPonderHistoryFields } from "../src/main/historyPonderReports";
import { ToolExecutor } from "../src/main/toolExecutor";
import type { BrainService, RuntimeJobManager } from "../src/main/brainService";
import type { PonderSelfReport } from "../src/shared/ponderSelfReport";

const sha = (value: string) => createHash("sha256").update(value).digest("hex");
const report = (text: string, partial = false): PonderSelfReport => ({
  format: "omni-ponder-self-report", version: 1, id: "b".repeat(64), actionId: "a".repeat(32),
  phase: "pre-speech", text, state: partial ? "partial" : "complete", emittedBytes: Buffer.byteLength(text),
  ...(partial ? {} : { textSha256: sha(text) }), modelEmitted: true, selfReportNotChainOfThought: true,
  hiddenPromptUsed: false, inferenceCompletedBeforePublication: true
});

describe("published Ponder in own conversation history", () => {
  it("returns exact emitted complete and interrupted prefixes, not hidden fields", () => {
    const complete = report("visible reasoning report 🧭"), partial = report("published prefix", true);
    expect(publishedPonderHistoryFields({ ponderSelfReports: [complete, partial], privateLatents: "not speech" }))
      .toEqual({ ponderSelfReports: [complete, partial] });
    expect(publishedPonderHistoryFields({ content: "ordinary text", privateThought: "not speech" })).toEqual({});
    expect(publishedPonderHistoryFields({ ponder_self_reports: [complete] })).toEqual({ ponderSelfReports: [complete] });
  });

  it("rejects changed or unpublished reports rather than inventing or silently dropping text", () => {
    const saved = report("published");
    expect(() => publishedPonderHistoryFields({ ponderSelfReports: [{ ...saved, text: "modified" }] })).toThrow();
    expect(() => publishedPonderHistoryFields({ ponderSelfReports: [{ ...saved, modelEmitted: false }] })).toThrow();
    expect(() => publishedPonderHistoryFields({ ponderSelfReports: [{ ...saved, state: "publishing" }] })).toThrow();
    expect(() => publishedPonderHistoryFields({ ponderSelfReports: "not an array" })).toThrow();
    expect(() => publishedPonderHistoryFields({ ponderSelfReports: [saved], ponder_self_reports: [report("different")] })).toThrow(/disagree/);
    expect(publishedPonderHistoryFields({ ponderSelfReports: [saved], ponder_self_reports: [saved] }))
      .toEqual({ ponderSelfReports: [saved] });
  });

  it.each(["read", "search"])("includes message and legacy trace publication through the production %s method", async action => {
    const complete = report("only the report contains the lighthouse"), partial = report("interrupted visible", true);
    const searchConversation = vi.fn(async () => ({ entries: [
      { sequence: 1, message: { id: "reply", role: "brain", content: "ordinary answer", ponderSelfReports: [complete] } },
      { sequence: 2, trace: { id: "trace", input: "visible action", steps: [], ponder_self_reports: [partial], privateThought: "never expose" } },
      { sequence: 3, message: { id: "queue", role: "human", content: "not delivered", deliveryReceipt: { presentationOnly: true } } }
    ], totalEntries: 2, nextBeforeSequence: 8 }));
    const executor = new ToolExecutor({ repository: { searchConversation } } as unknown as BrainService,
      {} as RuntimeJobManager, undefined, { execute: vi.fn() });
    const history = executor as unknown as { history(id: string, action: string, args: object, signal: AbortSignal): Promise<{ entries: Array<Record<string, unknown>> }> };
    const result = await history.history("owned-brain", action, { query: "lighthouse", includeActions: true }, new AbortController().signal);
    expect(searchConversation).toHaveBeenCalledWith("owned-brain", action === "search" ? "lighthouse" : "", undefined, 40);
    expect(result.entries.find(entry => entry.id === "reply")?.ponderSelfReports).toEqual([complete]);
    expect(result.entries.find(entry => entry.id === "trace")?.ponderSelfReports).toEqual([partial]);
    expect(JSON.stringify(result)).not.toContain("never expose");
    expect(JSON.stringify(result)).not.toContain("not delivered");
    expect(result).toMatchObject({ privateReasoningIncluded: false, nextCursor: "8" });
    const messagesOnly = await history.history("owned-brain", "read", { includeActions: false }, new AbortController().signal);
    expect(messagesOnly.entries).toHaveLength(1);
    expect(messagesOnly.entries[0]!.ponderSelfReports).toEqual([complete]);
  });
});
