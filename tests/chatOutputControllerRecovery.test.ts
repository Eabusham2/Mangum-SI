/** Actual Controller orchestration with inert Service continuation/tool
 * endpoints. NOT private Source issuance, Worker, RAM or durable-save proof. */
import { describe, expect, it, vi } from "vitest";
import { ChatActionController, type ActionChatService } from "../src/main/chatActionController";
import type { ChatOutputPendingContinuation, NeuralChatStreamEvent } from "../src/main/brainService";
import type { ChatResult, ChatStreamEvent, StructuredAction } from "../src/shared/types";

const native = (actionId: string, query = "same operands"): StructuredAction => ({ kind: "tool", source: "brain", actionId,
  toolId: "web.search", action: "search", arguments: { query } });
const a = "a".repeat(32), b = "b".repeat(32);
const reply = (actions: StructuredAction[] = []): ChatResult => ({ brain: { id: "brain", messages: [] } as unknown as ChatResult["brain"],
  humanMessage: { id: "human", role: "human", content: "input", createdAt: "now" },
  brainMessage: { id: "reply", role: "brain", content: "exact original", createdAt: "now" },
  trace: { id: "trace" } as ChatResult["trace"], proposedActions: actions });
const tool = () => ({ execute: vi.fn(async () => ({ id: "effect", toolId: "web.search", action: "search", state: "complete" as const,
  startedAt: "now", finishedAt: "now", output: { sources: [] } })), cancel: vi.fn(() => 0) });
type Stream = ((event: NeuralChatStreamEvent) => void) | undefined;
function heldFixture(stop = false) {
  const originalError = new Error("inert exact-source pressure"), action = native(a), result = reply(stop ? [action, native(b)] : [action]);
  let recover!: () => void;
  const recovery = new Promise<void>(resolve => { recover = resolve; });
  const cap = { brainId: "brain", turnId: "turn", require: vi.fn(), waitForRecovery: vi.fn(() => recovery),
    continue: vi.fn(async (_signal?: AbortSignal, stream?: Stream) => {
      stream?.({ type: "chat-action", sequence: 1, actionId: a, action }); return result;
    }) } as unknown as ChatOutputPendingContinuation;
  const service: ActionChatService = {
    chat: vi.fn(async (_id, _input, _signal, stream) => {
      stream?.({ type: "chat-action", sequence: 0, actionId: a, action }); throw originalError;
    }),
    pendingChatOutputDisposition: vi.fn((error, brainId, turnId) => error === originalError && brainId === "brain" && turnId === "turn" ? cap : undefined),
    learnStructuredExperience: vi.fn(async () => ({})), recordConversationActions: vi.fn(async () => undefined)
  };
  const tools = tool(), controller = new ChatActionController(service, tools, { start: vi.fn() });
  const events: ChatStreamEvent[] = []; controller.on("stream", event => events.push(event));
  return { cap, service, tools, controller, events, recover, result };
}

describe("same-invocation retained output Controller", () => {
  it("waits for recovery without polling and resumes only the retained finisher while reusing the original action execution", async () => {
    const f = heldFixture(), pending = f.controller.send("brain", "input", undefined, "turn");
    await vi.waitFor(() => expect(f.events.some(event => event.type === "chat-output-recovery" && event.state === "held")).toBe(true));
    expect(f.service.chat).toHaveBeenCalledOnce(); expect(f.tools.execute).toHaveBeenCalledOnce(); expect(f.cap.continue).not.toHaveBeenCalled();
    await Promise.resolve(); expect(f.cap.waitForRecovery).toHaveBeenCalledOnce();
    f.recover(); const result = await pending;
    expect(f.service.chat).toHaveBeenCalledOnce(); expect(f.cap.continue).toHaveBeenCalledOnce(); expect(f.tools.execute).toHaveBeenCalledOnce();
    expect(result.brainMessage.content).toBe("exact original"); expect(result.actionEvents).toHaveLength(1);
    expect(f.events.filter(event => event.type === "chat-output-recovery").map(event => event.state)).toEqual(["held", "resuming"]);
  });

  it("keeps a stopped held reply and completed effect, but never dispatches a new proposal or starts later learning", async () => {
    const f = heldFixture(true), pending = f.controller.send("brain", "input", undefined, "turn");
    await vi.waitFor(() => expect(f.cap.waitForRecovery).toHaveBeenCalledOnce());
    f.controller.cancel("brain", "turn");
    expect(f.tools.cancel).toHaveBeenCalledWith("brain", "turn"); expect(f.cap.continue).not.toHaveBeenCalled();
    f.recover(); const result = await pending;
    expect(f.service.chat).toHaveBeenCalledOnce(); expect(f.tools.execute).toHaveBeenCalledOnce();
    expect(result.brainMessage.content).toBe("exact original");
    expect(result.actionEvents?.find(event => event.action.actionId === b)).toMatchObject({ state: "stopped" });
    expect(f.service.learnStructuredExperience).not.toHaveBeenCalled();
    expect(f.cap.continue).toHaveBeenCalledWith(undefined, expect.any(Function));
  });

  it("does not treat renderer-shaped error flags as a private retained invocation", async () => {
    const error = Object.assign(new Error("not issued"), { retainedOutput: true, brainId: "brain", turnId: "turn" });
    const service: ActionChatService = { chat: vi.fn(async () => { throw error; }), pendingChatOutputDisposition: vi.fn(() => undefined) };
    const tools = tool(), controller = new ChatActionController(service, tools, { start: vi.fn() });
    await expect(controller.send("brain", "input", undefined, "turn")).rejects.toBe(error);
    expect(service.chat).toHaveBeenCalledOnce(); expect(tools.execute).not.toHaveBeenCalled();
  });

  it("keeps distinct native identities with equal operands and refuses changed operands under a repeated identity", async () => {
    const actions = [native(a), native(b)], result = reply(actions), tools = tool();
    const service: ActionChatService = { chat: vi.fn(async (_id, _input, _signal, stream) => {
      actions.forEach((action, sequence) => stream?.({ type: "chat-action", sequence, actionId: action.actionId!, action })); return result;
    }) };
    const controller = new ChatActionController(service, tools, { start: vi.fn() });
    expect((await controller.send("brain", "input", undefined, "turn")).actionEvents).toHaveLength(2); expect(tools.execute).toHaveBeenCalledTimes(2);
    const driftTools = tool(), drift = new ChatActionController({ chat: vi.fn(async (_id, _input, _signal, stream) => {
      stream?.({ type: "chat-action", sequence: 0, actionId: a, action: native(a) });
      stream?.({ type: "chat-action", sequence: 1, actionId: a, action: native(a, "changed") }); return result;
    }) }, driftTools, { start: vi.fn() });
    await expect(drift.send("brain", "input", undefined, "turn")).rejects.toThrow(/identity changed/);
    expect(driftTools.execute).toHaveBeenCalledOnce();
  });

  it("retains every privately flagged uncorrelated proposal for review without inventing an approval/effect token", async () => {
    const actions = [native(a), native(b)].map(({ actionId: _id, ...action }) => action), result = reply(actions), tools = tool();
    const service: ActionChatService = { chat: vi.fn(async () => result),
      chatOutputActionDisposition: vi.fn((actualResult, action) => {
        if (actualResult !== result || !actions.includes(action)) throw new Error("foreign review fixture");
        return { state: "review" as const, reason: "inert private disposition endpoint" };
      }), recordConversationActions: vi.fn(async () => undefined) };
    const controller = new ChatActionController(service, tools, { start: vi.fn() }), output = await controller.send("brain", "input", undefined, "turn");
    expect(output.actionEvents).toHaveLength(2); expect(tools.execute).not.toHaveBeenCalled();
    expect(output.actionEvents?.every(event => event.state === "proposed" && event.statusLabel?.startsWith("Review required") && !event.execution)).toBe(true);
    expect(service.recordConversationActions).toHaveBeenCalledOnce();
  });
});
