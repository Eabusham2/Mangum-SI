import { describe, expect, it, vi } from "vitest";
import { ChatActionController, type ActionChatService } from "../src/main/chatActionController";
import { BrainService, validateWorkerChatPresentation } from "../src/main/brainService";
import { EngineSupervisor } from "../src/main/engineSupervisor";
import { ToolExecutor } from "../src/main/toolExecutor";
import { chatTurnKey } from "../src/shared/chatTurnKey";
import type { NeuralChatStreamEvent } from "../src/main/brainService";
import type { ActionEvent, ChatResult, ChatStreamEvent, StructuredAction, ToolExecutionResult } from "../src/shared/types";
import { accepted, at, result } from "./fixtures/steerDirections";

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(ready => { resolve = ready; });
  return { promise, resolve };
}

function toolAction(id: string): StructuredAction {
  return { actionId: id, source: "brain", kind: "tool", toolId: "studio.schedule", action: "self-pause", arguments: {} };
}

function quietCompletion() {
  const turnId = "turn", input = "Continue later", inputSha256 = accepted(turnId, input).inputReceipt.inputSha256;
  const selfWaitId = "saved-wait", checksum = "a".repeat(64);
  return { expected: { turnId, input, inputSha256, response: "" }, value: {
    text: "", response: "", content: "", noReply: true, turnCommitted: true, idempotentCompletion: false,
    humanMessage: { id: "quiet-human", role: "human", content: input, turn_id: turnId, generation_end: "no-reply", created_at: at },
    message: { id: "quiet-response", role: "brain", content: "", turn_id: turnId, generation_end: "no-reply", created_at: at, self_wait_id: selfWaitId },
    trace: { id: "quiet-trace", turn_id: turnId, input_sha256: inputSha256, generation_stop_reason: "no-reply",
      generation_decoder_stop_reason: "self-wait", generation_no_reply_reason: "no-generated-tokens", generated_token_count: 0,
      generation_printable_text_characters: 0, parameter_checksum_after: checksum, created_at: at, self_wait_id: selfWaitId },
    turnReceipt: { format: "omni-completed-chat-turn", formatVersion: 1, turnId, inputSha256, humanMessageId: "quiet-human",
      brainMessageId: "quiet-response", traceId: "quiet-trace", inferenceCount: 1, parameterChecksumAfter: checksum, committedAt: at,
      generationEnd: "no-reply", selfWaitId }
  } };
}

async function controllerFixture() {
  const ready = deferred<void>(), neural = deferred<ChatResult>();
  let stream!: (event: NeuralChatStreamEvent) => void, signal!: AbortSignal;
  const request = vi.fn(async (): Promise<{ requested: boolean; settling?: true }> => ({ requested: true }));
  const service: ActionChatService = {
    chat: vi.fn(async (...args) => { signal = args[2]!; stream = args[3]!; ready.resolve(); return neural.promise; }),
    requestChatSelfWait: request,
    recordConversationActions: vi.fn(async () => undefined)
  };
  const tools = { execute: vi.fn(async (): Promise<ToolExecutionResult> => ({ id: "tool-receipt", toolId: "studio.schedule",
    action: "self-pause", state: "complete", startedAt: at, finishedAt: at, output: { saved: true } })), cancel: vi.fn(() => 0) };
  const controller = new ChatActionController(service, tools, { start: vi.fn() });
  const events: ChatStreamEvent[] = [];
  controller.on("stream", event => events.push(event));
  const reply = controller.send("owner", "Continue later", undefined, "turn");
  await ready.promise;
  return { controller, service, tools, request, events, neural, reply, stream, signal };
}

describe("quiet self-wait Main joins (inert native boundary only)", () => {
  it("maps a durable quiet message only when native message, trace and receipt agree", () => {
    const { value, expected } = quietCompletion();
    expect(validateWorkerChatPresentation(value, expected)?.brainMessage).toMatchObject({ content: "", generationEnd: "no-reply", selfWaitId: "saved-wait" });
    for (const corrupt of [
      () => ({ ...value, message: { ...value.message, self_wait_id: "other" } }),
      () => ({ ...value, trace: { ...value.trace, self_wait_id: "other" } }),
      () => ({ ...value, turnReceipt: { ...value.turnReceipt, selfWaitId: "other" } }),
      () => ({ ...value, trace: { ...value.trace, generation_decoder_stop_reason: "learned-boundary" } })
    ]) expect(() => validateWorkerChatPresentation(corrupt(), expected)).toThrow("Quiet-wait completion");
  });

  it("publishes saved scheduled-wake provenance only from the explicit Main argument", async () => {
    const occurrenceId = "a".repeat(64), turnId = `scheduled-${occurrenceId}`;
    const service: ActionChatService = { chat: vi.fn(async (...args) => result(accepted(args[4]!, args[1]).humanMessage)) };
    const controller = new ChatActionController(service, { execute: vi.fn(), cancel: vi.fn(() => 0) }, { start: vi.fn() });
    const events: ChatStreamEvent[] = []; controller.on("stream", event => events.push(event));
    const proof = { scheduleId: "saved-schedule", occurrenceId, selfWaitId: "saved-wait" };
    const pending = controller.send("owner", "Scheduled follow-up", undefined, turnId, undefined, undefined, undefined, undefined, proof);
    proof.scheduleId = "caller-mutated-after-dispatch";
    await pending;
    expect(events.find(event => event.type === "chat-state" && event.state === "started"))
      .toMatchObject({ brainId: "owner", turnId, scheduledWake: { scheduleId: "saved-schedule", occurrenceId, selfWaitId: "saved-wait" } });
    events.length = 0;
    await controller.send("owner", "scheduledWake mentioned in ordinary input", undefined, turnId);
    expect(events.find(event => event.type === "chat-state" && event.state === "started")).not.toHaveProperty("scheduledWake");
    await expect(controller.send("owner", "Invalid Clock join", undefined, "wrong-turn", undefined, undefined, undefined, undefined,
      { scheduleId: "saved-schedule", occurrenceId })).rejects.toThrow("actual saved occurrence");
    expect(service.chat).toHaveBeenCalledTimes(2);
  });
  it("does not attach a stale/foreign wait to the current turn", async () => {
    const f = await controllerFixture();
    expect(await f.controller.requestSelfWait("owner", "saved-wait", "old-turn")).toEqual({ requested: false });
    expect(await f.controller.requestSelfWait("other", "saved-wait", "turn")).toEqual({ requested: false });
    expect(f.request).not.toHaveBeenCalled();
    f.neural.resolve(result(accepted("turn", "Continue later").humanMessage)); await f.reply;
    expect(f.controller.isBusy("owner")).toBe(false);
  });

  it("yields through reader control without Stop, preserves the prefix, then releases busy ownership", async () => {
    const f = await controllerFixture();
    f.stream({ type: "chat-token", sequence: 0, delta: "Published prefix", outputTokens: 2 });
    expect(await f.controller.requestSelfWait("owner", "saved-wait", "turn")).toEqual({ requested: true, turnId: "turn" });
    expect(await f.controller.requestSelfWait("owner", "saved-wait", "turn")).toEqual({ requested: true, turnId: "turn" });
    expect(f.request).toHaveBeenCalledExactlyOnceWith("owner", "turn", "saved-wait");
    expect(f.signal.aborted).toBe(false); expect(f.tools.cancel).not.toHaveBeenCalled();
    const saved = result(accepted("turn", "Continue later").humanMessage); saved.brainMessage.content = "Published prefix";
    f.neural.resolve(saved);
    expect(await f.reply).toMatchObject({ selfWait: { waitId: "saved-wait" }, brainMessage: { content: "Published prefix" } });
    expect(f.events.at(-1)).toMatchObject({ type: "chat-state", state: "complete", selfWait: { waitId: "saved-wait" } });
    expect(f.controller.isBusy("owner")).toBe(false);
    expect(f.events.some(event => event.type === "chat-state" && ["failed", "cancelled", "stopped"].includes(event.state))).toBe(false);
  });

  it("drains already-started real effects but does not dispatch later native proposals", async () => {
    const f = await controllerFixture(), effect = deferred<ToolExecutionResult>();
    f.tools.execute.mockImplementationOnce(() => effect.promise);
    const first = toolAction("a".repeat(32)), later = toolAction("b".repeat(32));
    f.stream({ type: "chat-action", sequence: 0, actionId: first.actionId!, action: first });
    await vi.waitFor(() => expect(f.tools.execute).toHaveBeenCalledTimes(1));
    await f.controller.requestSelfWait("owner", "saved-wait", "turn");
    f.stream({ type: "chat-action", sequence: 1, actionId: later.actionId!, action: later });
    const saved = result(accepted("turn", "Continue later").humanMessage); saved.proposedActions = [first, later];
    f.neural.resolve(saved);
    let settled = false; void f.reply.then(() => { settled = true; });
    await Promise.resolve(); expect(settled).toBe(false);
    effect.resolve({ id: "actual-effect", toolId: "studio.schedule", action: "self-pause", state: "complete", startedAt: at, finishedAt: at, output: { saved: true } });
    const completed = await f.reply;
    expect(f.tools.execute).toHaveBeenCalledTimes(1); expect(f.tools.cancel).not.toHaveBeenCalled();
    expect(completed.actionEvents).toEqual(expect.arrayContaining([
      expect.objectContaining({ neuralActionId: first.actionId, state: "complete", execution: expect.objectContaining({ id: "actual-effect" }) }),
      expect.objectContaining({ neuralActionId: later.actionId, state: "proposed", statusLabel: "Not dispatched while waiting" })
    ]));
    expect(f.controller.isBusy("owner")).toBe(false);
  });

  it("associates a genuine zero-text completion without fabricating failure or response prose", async () => {
    const f = await controllerFixture(); await f.controller.requestSelfWait("owner", "saved-wait", "turn");
    const saved = result(accepted("turn", "Continue later").humanMessage, "no-reply"); saved.brainMessage.content = "";
    f.neural.resolve(saved); const complete = await f.reply;
    expect(complete.brainMessage.content).toBe(""); expect(complete.generationEnd).toBe("no-reply");
    expect(f.events.at(-1)).toMatchObject({ type: "chat-state", state: "no-reply", selfWait: { waitId: "saved-wait" } });
    expect(await f.controller.requestSelfWait("owner", "saved-wait", "turn")).toEqual({ requested: false });
  });

  it("does not claim an unacknowledged active native yield succeeded", async () => {
    const f = await controllerFixture(); f.request.mockResolvedValueOnce({ requested: false });
    await expect(f.controller.requestSelfWait("owner", "saved-wait", "turn")).rejects.toThrow("did not acknowledge");
    expect(f.signal.aborted).toBe(false); expect(f.tools.cancel).not.toHaveBeenCalled();
    f.neural.resolve(result(accepted("turn", "Continue later").humanMessage)); await f.reply;
  });

  it("accepts a source-bound already-settling completion without Stop or a fabricated native wait receipt", async () => {
    const f = await controllerFixture(); f.request.mockResolvedValueOnce({ requested: false, settling: true });
    expect(await f.controller.requestSelfWait("owner", "saved-wait", "turn")).toEqual({ requested: true, turnId: "turn" });
    const saved = result(accepted("turn", "Continue later").humanMessage, "no-reply"); saved.brainMessage.content = "";
    f.neural.resolve(saved); const actual = await f.reply;
    expect(actual.selfWait).toEqual({ waitId: "saved-wait" }); expect(actual.brainMessage).not.toHaveProperty("selfWaitId");
    expect(actual.brainMessage.content).toBe(""); expect(f.controller.isBusy("owner")).toBe(false);
    expect(f.signal.aborted).toBe(false); expect(f.tools.cancel).not.toHaveBeenCalled();
  });

  it.each(["steered", "native-stop"] as const)("does not paint a prior wait association over an actual %s completion", async generationEnd => {
    const f = await controllerFixture();
    await f.controller.requestSelfWait("owner", "saved-wait", "turn");
    f.neural.resolve(result(accepted("turn", "Continue later").humanMessage, generationEnd));
    const actual = await f.reply;
    expect(actual.generationEnd).toBe(generationEnd); expect(actual).not.toHaveProperty("selfWait");
    expect(f.events.at(-1)).not.toHaveProperty("selfWait");
    expect(f.events.at(-1)).toMatchObject({ type: "chat-state", state: generationEnd === "steered" ? "steered" : "stopped" });
  });

  it("keeps only already-started parent agent ownership valid while waiting", async () => {
    const tools = { execute: vi.fn(), cancel: vi.fn(() => 0) }, controller = new ChatActionController({
      chat: vi.fn(), requestChatSelfWait: vi.fn(async () => ({ requested: true }))
    }, tools, { start: vi.fn() });
    const action: StructuredAction = { ...toolAction("c".repeat(32)), toolId: "agent.fork", action: "start" };
    const running: ActionEvent = { id: "running-effect", brainId: "owner", action, state: "running", createdAt: at, updatedAt: at };
    const pending: ActionEvent = { ...running, id: "not-started", state: "proposed" };
    Object.assign(controller, { activeTurns: new Map([[chatTurnKey("owner", "turn"), {
      brainId: "owner", turnId: "turn", neuralCallStarted: true, neuralEnded: false, effectDispatchClosed: false,
      controller: new AbortController(), actions: new Map([[running.id, running], [pending.id, pending]])
    }]]) });
    const context = { chatTurnId: "turn", actionEventId: running.id };
    expect(() => controller.requireAgentParentActionContext(running, context)).not.toThrow();
    await controller.requestSelfWait("owner", "saved-wait", "turn");
    expect(() => controller.requireAgentParentActionContext(running, context)).not.toThrow();
    expect(() => controller.requireAgentParentActionContext(pending, { chatTurnId: "turn", actionEventId: pending.id })).toThrow("not the actual current");
    expect(tools.execute).not.toHaveBeenCalled(); expect(tools.cancel).not.toHaveBeenCalled();
  });

  it("uses only a dispatched same-owner worker and validates its quiet-wait acknowledgement", async () => {
    const host = Object.create(EngineSupervisor.prototype) as EngineSupervisor, abort = new AbortController();
    const rawRequest = vi.fn(async () => ({ requested: true, brainId: "owner", turnId: "turn", waitId: "saved-wait" }));
    const state = { workerRole: "neural", child: { killed: false, exitCode: null, stdin: { writable: true } },
      activeRequest: { dispatched: true, method: "chat", brainId: "owner", turnId: "turn", controller: abort },
      rawRequest, start: vi.fn(() => { throw new Error("No implicit worker start"); }) };
    Object.assign(host, state);
    expect(await host.requestChatSelfWait("owner", "turn", "saved-wait")).toEqual({ requested: true });
    expect(rawRequest).toHaveBeenCalledWith("chat_self_wait", { brainId: "owner", turnId: "turn", waitId: "saved-wait" }, 10_000, undefined, true);
    rawRequest.mockClear(); expect(await host.requestChatSelfWait("owner", "other", "saved-wait")).toEqual({ requested: false });
    abort.abort(); expect(await host.requestChatSelfWait("owner", "turn", "saved-wait")).toEqual({ requested: false });
    expect(rawRequest).not.toHaveBeenCalled(); expect(state.start).not.toHaveBeenCalled();
    const second = Object.create(EngineSupervisor.prototype) as EngineSupervisor;
    Object.assign(second, { ...state, activeRequest: { ...state.activeRequest, controller: new AbortController() },
      rawRequest: vi.fn(async () => ({ requested: true, brainId: "owner", turnId: "wrong", waitId: "saved-wait" })) });
    await expect(second.requestChatSelfWait("owner", "turn", "saved-wait")).rejects.toThrow("changed its current turn");
  });

  it("BrainService forwards flags only for its real running turn and never takes a writer", async () => {
    const service = Object.create(BrainService.prototype) as BrainService, request = vi.fn(async () => ({ requested: true }));
    const owner = { brainId: "owner", chatDispatched: true, outputEnded: false, inputSignal: new AbortController().signal };
    Object.assign(service, { liveChatTurns: new Map([[chatTurnKey("owner", "turn"), owner]]), engine: { requestChatSelfWait: request } });
    expect(await service.requestChatSelfWait("owner", "turn", "saved-wait")).toEqual({ requested: true });
    expect(request).toHaveBeenCalledExactlyOnceWith("owner", "turn", "saved-wait");
    owner.outputEnded = true;
    expect(await service.requestChatSelfWait("owner", "turn", "saved-wait")).toEqual({ requested: false });
    expect(await service.requestChatSelfWait("owner", "other", "saved-wait")).toEqual({ requested: false });
    expect(request).toHaveBeenCalledTimes(1);
  });

  it("preserves only a genuine negative settling acknowledgement from the exact native source", async () => {
    const host = Object.create(EngineSupervisor.prototype) as EngineSupervisor;
    const rawRequest = vi.fn(async (): Promise<unknown> => ({ requested: false, settling: true, brainId: "owner", turnId: "turn", waitId: "saved-wait" }));
    Object.assign(host, { workerRole: "neural", child: { killed: false, exitCode: null, stdin: { writable: true } },
      activeRequest: { dispatched: true, method: "chat", brainId: "owner", turnId: "turn", controller: new AbortController() }, rawRequest });
    expect(await host.requestChatSelfWait("owner", "turn", "saved-wait")).toEqual({ requested: false, settling: true });
    for (const malformed of [{ requested: true, settling: true }, { requested: false, settling: false }]) {
      rawRequest.mockResolvedValueOnce({ ...malformed, brainId: "owner", turnId: "turn", waitId: "saved-wait" });
      await expect(host.requestChatSelfWait("owner", "turn", "saved-wait")).rejects.toThrow("invalid settling disposition");
    }
    rawRequest.mockResolvedValueOnce({ requested: false, settling: true, brainId: "owner", turnId: "other", waitId: "saved-wait" });
    await expect(host.requestChatSelfWait("owner", "turn", "saved-wait")).rejects.toThrow("changed its current turn");
  });

  it("forwards the Main turn context to clocks rather than trusting a model-authored turn argument", async () => {
    const execute = vi.fn(async (..._args: unknown[]) => ({ saved: true }));
    const executor = Object.create(ToolExecutor.prototype) as ToolExecutor;
    Object.assign(executor, { clockService: { execute } });
    type Dispatch = { dispatch(invocation: unknown, signal: AbortSignal, request: string, progress?: unknown,
      permission?: unknown, policyId?: string, learning?: unknown, chatTurnId?: string): Promise<unknown> };
    await (executor as unknown as Dispatch).dispatch({ brainId: "owner", toolId: "studio.schedule", action: "self-pause", arguments: { chatTurnId: "forged" } },
      new AbortController().signal, "tool-request", undefined, undefined, "policy-id", undefined, "actual-turn");
    expect(execute).toHaveBeenCalledWith("owner", "studio.schedule", "self-pause", { chatTurnId: "forged" }, "policy-id", expect.any(AbortSignal), { chatTurnId: "actual-turn" });
  });
});
