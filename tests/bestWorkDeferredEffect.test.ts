import { describe, expect, it, vi } from "vitest";
import { ChatActionController, type ActionChatService, type ActionToolExecutor } from "../src/main/chatActionController";
import { issueBestWorkDeferredEffect, requireBestWorkDeferredEffect, retireBestWorkDeferredEffect } from "../src/main/bestWorkDeferredEffect";
import { createChatToolObservation } from "../src/main/chatToolObservation";
import type { ActionEvent, ChatResult, ChatStreamEvent, StructuredAction, ToolExecutionResult } from "../src/shared/types";

const actionId = "a".repeat(32), checkpointId = "b".repeat(32);
const action: StructuredAction = { source: "brain", actionId, kind: "agent", toolId: "agent.fork", action: "spawn",
  bestWorkDeferredResult: true, arguments: { objective: "Review the fixtures", organic: true, assemblyIds: [] } };

const inheritedExecutionId = "c".repeat(64);

function fixture(approval: boolean, decline = false, options: { inherited?: boolean; recovered?: "present" | "missing";
  beforeAuthorizedReturn?: () => Promise<void>; retainEvidence?: ActionChatService["queueCompletedActionEvidence"];
  refuseObservation?: boolean } = {}) {
  let writerHeld = true, receipt: unknown;
  const expiresAt = new Date(Date.now() + 60_000).toISOString();
  const finished = new Date().toISOString();
  const execution: ActionToolExecutor["execute"] = async (invocation, _progress, _request, _completed, context) => {
    expect(writerHeld).toBe(false);
    expect(invocation.arguments).toEqual({ objective: "Review the fixtures" });
    const permit = context?.bestWorkDeferredEffect;
    expect(permit).toMatchObject({ brainId: "brain", turnId: "turn", actionId, checkpointId });
    expect(permit?.inheritedExecutionId).toBe(options.inherited ? inheritedExecutionId : undefined);
    const common = { toolId: "agent.fork", action: "spawn", startedAt: finished };
    if (approval && !invocation.approvalToken) return { ...common, id: "approval", state: "approval-required", approvalToken: "nonce", approvalExpiresAt: expiresAt };
    requireBestWorkDeferredEffect(permit!, true);
    await options.beforeAuthorizedReturn?.();
    return { ...common, id: "actual-execution", state: "complete", dispatchStarted: true, finishedAt: finished,
      output: { state: "queued", forkId: "child", jobId: "job" } };
  };
  const execute = vi.fn(execution);
  const cancel = vi.fn(() => 0);
  const createReply = async (stream: Parameters<ActionChatService["chat"]>[3], handoff: Parameters<ActionChatService["chat"]>[12]): Promise<ChatResult> => {
    if (!options.recovered) stream!({ type: "chat-action", sequence: 1, actionId, action });
    await new Promise<void>(resolve => setImmediate(resolve));
    expect(execute).not.toHaveBeenCalled();
    writerHeld = false;
    const permit = issueBestWorkDeferredEffect({ brainId: "brain", turnId: "turn", actionId, checkpointId,
      ...(options.inherited ? { inheritedExecutionId } : {}) }, () => {
      if (writerHeld) throw new Error("The parent writer was not released.");
    });
    try { await handoff!(permit); } finally { retireBestWorkDeferredEffect(permit); }
    expect(receipt).toEqual(decline ? "no result" : { state: "queued", forkId: "child", jobId: "job" });
    return { brain: { messages: [] } as unknown as ChatResult["brain"],
      humanMessage: { id: "human", turnId: "turn", role: "human", content: "Ask an agent", createdAt: finished },
      brainMessage: { id: "reply", turnId: "turn", role: "brain", content: "Queued job", createdAt: finished },
      trace: { id: "trace" } as ChatResult["trace"], proposedActions: [action] };
  };
  const record = vi.fn(async () => undefined);
  const recovered = vi.fn<NonNullable<ActionChatService["recoverCompletedNativeEffect"]>>(async () => options.recovered === "present" ? {
    id: "retained-execution", toolId: "agent.fork", action: "spawn", state: "complete", dispatchStarted: true,
    startedAt: finished, finishedAt: finished, output: { state: "queued", forkId: "child", jobId: "job" },
    recoveredEffectReceipt: { evidenceId: "d".repeat(64), originalActionEventId: "original-event", originalBrainId: "brain" }
  } as ToolExecutionResult : undefined);
  const controller = new ChatActionController({
    chat: (...args) => createReply(args[3], args[12]),
    resumeInheritedTurn: async (_brain, execution, _signal, stream, _wait, handoff) => {
      expect(execution).toBe(inheritedExecutionId);
      return createReply(stream, handoff);
    },
    instanceInheritedResumePresentation: async () => ({ brainId: "brain", inheritedExecutionId, input: "Ask an agent",
      frontier: { checkpointId, phase: "native-text-token-boundary", exactSupportedResume: true, turnId: "turn",
        inputSha256: "1".repeat(64), lastStreamSequence: 0, sampledTokens: 0, publishedTokens: 0 },
      hostAttached: false, publishedText: "", priorActions: options.recovered ? [action] : [] }),
    recoverCompletedNativeEffect: recovered, recordConversationActions: record,
    queueCompletedActionEvidence: options.retainEvidence,
    settleChatActionWithoutResult: async (_brain, _turn, identifier) => {
      expect(identifier).toBe(actionId);
      receipt = "no result";
      return true;
    },
    observeChatActionResult: async (brainId, turnId, event, output) => {
      const observation = createChatToolObservation(brainId, turnId, event, output, () => true)!;
      receipt = JSON.parse(observation.payloadJson).output;
      return { brainId, turnId, observationId: observation.observationId, accepted: !options.refuseObservation,
        ...(options.refuseObservation ? { reason: "not-admitted" } : {}) };
    } }, { execute, cancel }, { start: vi.fn() });
  return { controller, execute, record, recovered, cancel };
}

describe("selected Best Work native action handoff", () => {
  it("requires the original live one-use permit", () => {
    const permit = issueBestWorkDeferredEffect({ brainId: "brain", turnId: "turn", actionId, checkpointId }, () => undefined);
    expect(() => requireBestWorkDeferredEffect({ ...permit })).toThrow(/stale/);
    requireBestWorkDeferredEffect(permit, true);
    expect(() => requireBestWorkDeferredEffect(permit, true)).toThrow(/already dispatched/);
    retireBestWorkDeferredEffect(permit);
    expect(() => requireBestWorkDeferredEffect(permit)).toThrow(/stale/);
  });

  it("returns a real Spawn receipt under the same logical reply without retrying the effect", async () => {
    const f = fixture(false);
    const result = await f.controller.send("brain", "Ask an agent", undefined, "turn");
    expect(result.brainMessage.content).toBe("Queued job");
    expect(f.execute).toHaveBeenCalledOnce();
  });

  it("holds the same checkpoint if its actual result was not admitted, without dispatching again", async () => {
    const f = fixture(false, false, { refuseObservation: true });
    await expect(f.controller.send("brain", "Ask an agent", undefined, "turn")).rejects.toThrow(/exact result.*retained/i);
    expect(f.execute).toHaveBeenCalledOnce();
  });

  it("awaits the ordinary Ask approval before returning the selected action receipt", async () => {
    const f = fixture(true);
    let resolve!: (event: ActionEvent) => void;
    const approvedProposal = new Promise<ActionEvent>(done => { resolve = done; });
    f.controller.on("stream", (event: ChatStreamEvent) => {
      if (event.type === "chat-action" && event.actionEvent.state === "approval-required") resolve(event.actionEvent);
    });
    const reply = f.controller.send("brain", "Ask an agent", undefined, "turn");
    const pending = await approvedProposal;
    expect(f.execute).toHaveBeenCalledOnce();
    await f.controller.approveAction({ brainId: "brain", actionEventId: pending.id, approvalToken: "nonce" });
    expect((await reply).brainMessage.content).toBe("Queued job");
    expect(f.execute).toHaveBeenCalledTimes(2); // Preflight Ask + one authorized dispatch.
  });

  it("cancels an approved selected effect under the original turn and waits for that exact attempt", async () => {
    let dispatch!: () => void, release!: () => void, replySettled = false;
    const dispatched = new Promise<void>(done => { dispatch = done; });
    const held = new Promise<void>(done => { release = done; });
    const retain = vi.fn<NonNullable<ActionChatService["queueCompletedActionEvidence"]>>(async () => ({}) as never);
    const f = fixture(true, false, { beforeAuthorizedReturn: async () => { dispatch(); await held; }, retainEvidence: retain });
    let show!: (event: ActionEvent) => void;
    const proposed = new Promise<ActionEvent>(done => { show = done; });
    f.controller.on("stream", (event: ChatStreamEvent) => {
      if (event.type === "chat-action" && event.actionEvent.state === "approval-required") show(event.actionEvent);
    });
    const reply = f.controller.send("brain", "Ask an agent", undefined, "turn");
    const outcome = reply.then(() => { replySettled = true; return true; }, () => { replySettled = true; return false; });
    const event = await proposed;
    const approval = f.controller.approveAction({ brainId: "brain", actionEventId: event.id, approvalToken: "nonce" });
    let stopped: Promise<number> | undefined;
    try {
      await dispatched;
      stopped = f.controller.cancelAndWait("brain", "turn");
      await new Promise<void>(resolve => setImmediate(resolve));
      expect(f.cancel).toHaveBeenCalledWith("brain", "turn");
      expect(f.execute.mock.calls[1]?.[2]).toBe("turn");
      expect(replySettled).toBe(false);
    } finally { release(); await approval; await outcome; await stopped; }
    expect(await outcome).toBe(false);
    expect(f.execute).toHaveBeenCalledTimes(2);
    expect(retain).toHaveBeenCalledOnce();
    expect(retain.mock.calls[0]?.[2]).toEqual({ state: "queued", forkId: "child", jobId: "job" });
  });

  it("resumes after a real decline without launching a fork or inventing a receipt", async () => {
    const f = fixture(true, true);
    let resolve!: (event: ActionEvent) => void;
    const proposed = new Promise<ActionEvent>(done => { resolve = done; });
    f.controller.on("stream", (event: ChatStreamEvent) => {
      if (event.type === "chat-action" && event.actionEvent.state === "approval-required") resolve(event.actionEvent);
    });
    const reply = f.controller.send("brain", "Ask an agent", undefined, "turn");
    const pending = await proposed;
    await f.controller.declineAction({ brainId: "brain", actionEventId: pending.id, approvalToken: "nonce" });
    await reply;
    expect(f.execute).toHaveBeenCalledOnce(); // Preflight Ask only.
  });

  it("preserves the inherited reply owner when authorizing one selected Spawn", async () => {
    const f = fixture(false, false, { inherited: true });
    expect((await f.controller.resumeInheritedInstanceTurn("brain", inheritedExecutionId)).brainMessage.content).toBe("Queued job");
    expect(f.execute).toHaveBeenCalledOnce();
  });

  it("recovers an exact terminal Spawn result from a saved inherited reply without dispatch", async () => {
    const f = fixture(false, false, { inherited: true, recovered: "present" });
    await f.controller.resumeInheritedInstanceTurn("brain", inheritedExecutionId);
    expect(f.recovered).toHaveBeenCalledWith({ brainId: "brain", toolId: "agent.fork", action: "spawn",
      arguments: { objective: "Review the fixtures" } }, { turnId: "turn", neuralActionId: actionId });
    expect(f.execute).not.toHaveBeenCalled();
  });

  it("keeps a saved proposal without a terminal result held, without executing it again", async () => {
    const f = fixture(false, false, { inherited: true, recovered: "missing" });
    await expect(f.controller.resumeInheritedInstanceTurn("brain", inheritedExecutionId)).rejects.toThrow(/awaits its original terminal receipt/);
    expect(f.execute).not.toHaveBeenCalled();
  });
});
