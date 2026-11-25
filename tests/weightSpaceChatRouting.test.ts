import { describe, expect, it, vi } from "vitest";
import { ChatActionController } from "../src/main/chatActionController";
import { ToolExecutor } from "../src/main/toolExecutor";
import type { ActionEvent } from "../src/shared/types";

describe("native RSI weight action host routing", () => {
  it("uses distinct actual action identities for separate weight edits in the same chat turn", async () => {
    const host = Object.create(ToolExecutor.prototype) as ToolExecutor;
    const execute = vi.fn(async (..._args: unknown[]) => ({ state: "queued" }));
    host.setWeightSpaceToolService({ execute });
    const signal = new AbortController().signal;
    const authority = { revision: "policy", signal, assertCurrent: async () => undefined };
    const invocation = { brainId: "brain", toolId: "brain.weights", action: "propose", arguments: {} };
    const dispatch = host as unknown as { dispatch(...args: unknown[]): Promise<unknown> };
    await dispatch.dispatch(invocation, signal, "same-turn", undefined, "auto", "first-event", undefined, "same-turn", undefined, undefined, authority);
    await dispatch.dispatch(invocation, signal, "same-turn", undefined, "auto", "second-event", undefined, "same-turn", undefined, undefined, authority);
    expect(execute.mock.calls.map(call => call[3])).toEqual(["first-event", "second-event"]);
  });
  it.each(["propose", "assist", "unlearn"])("keeps %s on the permissioned weight capability rather than the source-evolution bypass", async action => {
    const host = Object.create(ChatActionController.prototype) as ChatActionController;
    const state = host as unknown as Record<string, unknown>;
    const execute = vi.fn(async (_invocation: unknown) => ({ id: "receipt", brainId: "brain", state: "complete", output: { queued: true } }));
    const sourceEvolution = vi.fn(async () => { throw new Error("Source evolution must not receive weight actions"); });
    const event: ActionEvent = { id: "event", brainId: "brain", neuralActionId: "a".repeat(32),
      createdAt: "2026-11-08T00:00:00Z", updatedAt: "2026-11-08T00:00:00Z", state: "proposed",
      action: { kind: "evolve", source: "brain", toolId: "brain.weights", action,
        arguments: { ...(action === "unlearn" ? { target: "synthetic selected topic" } : { objective: "Inspect and improve a measured failure" }), organic: true, assemblyIds: ["internal"] } } };
    const turns = new WeakMap<object, string>(); turns.set(event, "turn");
    Object.assign(state, { service: {}, tools: { execute }, evolution: { start: sourceEvolution },
      actionChatTurns: turns, activeTurns: new Map(), bestWorkDeferredEffects: new WeakMap(), rememberPendingApprovedAction: vi.fn() });
    await (host as unknown as { executeAction(event: ActionEvent, onUpdate: () => void, requestId: string, approvalToken?: string, userUtterance?: string): Promise<unknown> })
      .executeAction(event, () => undefined, "turn", undefined, "Attempt to forget the selected topic");
    expect(sourceEvolution).not.toHaveBeenCalled(); expect(execute).toHaveBeenCalledOnce();
    expect(execute.mock.calls[0]?.[0]).toMatchObject({ toolId: "brain.weights", action,
      arguments: action === "unlearn" ? { target: "synthetic selected topic" } : { objective: "Inspect and improve a measured failure" } });
    const invocation = execute.mock.calls[0]?.[0] as unknown as { arguments: Record<string, unknown> };
    expect(invocation.arguments.organic).toBeUndefined(); expect(invocation.arguments.assemblyIds).toBeUndefined();
    if (action === "propose") expect(invocation.arguments.provenance).toMatchObject({ neuralActionId: event.neuralActionId, chatTurnId: "turn", actionEventId: event.id });
    else expect(invocation.arguments.provenance).toBeUndefined();
    expect(event.state).toBe("complete");
  });
});
