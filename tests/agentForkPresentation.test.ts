import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  AgentForkSubmissionGate,
  agentForkCompletionPresentation,
  agentForkActionLabel
} from "../src/renderer/src/agentForkPresentation";

describe("approved agent-fork UI state", () => {
  it("does not label a settled dispatch as completed agent work when its receipt is paused", () => {
    const event = { action: { toolId: "agent.fork" }, execution: { toolId: "agent.fork", state: "complete", output: { state: "paused" } } } as Parameters<typeof agentForkActionLabel>[0];
    expect(agentForkActionLabel(event)).toContain("Agent work paused");
    expect(agentForkActionLabel({ ...event, execution: { ...event.execution!, output: { state: "complete" } } })).toBeUndefined();
    expect(agentForkActionLabel({ ...event, execution: { ...event.execution!, toolId: "other" } })).toBeUndefined();
  });
  it("admits one approval submission until the exact operation settles", () => {
    const gate = new AgentForkSubmissionGate();
    expect(gate.begin()).toBe(true);
    expect(gate.begin()).toBe(false);
    gate.finish();
    expect(gate.begin()).toBe(true);
  });

  it("reports a created fork even when its follow-up subagent turn fails", () => {
    expect(agentForkCompletionPresentation({
      state: "failed",
      error: "worker restarted during the subagent reply"
    }, 1)).toEqual({
      tone: "partial",
      message:
        "1 isolated fork was created, but subagent work did not complete: " +
        "worker restarted during the subagent reply"
    });
  });

  it("uses the shared chat approval path, disarming the one-use token before dispatch", () => {
    const app = readFileSync(
      resolve(import.meta.dirname, "../src/renderer/src/App.tsx"),
      "utf8"
    );
    // The separate manual agent/lineage form was retired; model forks use the
    // same exact action approval as other permissioned chat tools.
    const approval = app.slice(app.indexOf("const approvePendingTool ="), app.indexOf("const approvePendingTool =") + 4000);
    expect(approval.includes("approvingActionIdsRef.current.has(selected.actionEventId)")).toBe(true);
    expect(approval.indexOf("setPendingTool((current) =>")).toBeLessThan(approval.indexOf("await window.omni.chat.approveAction("));
    expect(approval.includes("approvalToken: approval.approvalToken")).toBe(true);
    expect(approval.includes("await loadLatestConversation()")).toBe(true);
    expect(approval.includes("approvingActionIdsRef.current.delete(approval.actionEventId)")).toBe(true);
  });
});
