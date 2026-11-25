/** Actual Main packet/controller methods with SYNTHETIC service/executor data.
 * No native engine, generation, file/artifact authentication or learning runs.
 * Inbox acceptance in these controls is not neural consumption/effect authority.
 */
import { createHash } from "node:crypto";
import { describe, expect, it, vi } from "vitest";
import { ChatActionController } from "../src/main/chatActionController";
import { normalizeStructuredAction } from "../src/main/actionProtocol";
import { ChatObservationResourcePause, createChatToolObservation, liveNeuralObservationAction } from "../src/main/chatToolObservation";
import type { NeuralChatStreamEvent, StructuredNeuralExperience } from "../src/main/brainService";
import type { ActionEvent, ChatResult, StructuredAction, ToolExecutionResult } from "../src/shared/types";

const time = "2026-11-01T00:00:00.000Z";
const imagine = (): StructuredAction => ({ kind: "imagine", source: "brain", actionId: "a".repeat(32),
  toolId: "modality.imagine", action: "generate", arguments: { modality: "image", organic: true } });
const execution = (output: unknown): ToolExecutionResult => ({ id: "synthetic-media-execution",
  toolId: "modality.imagine", action: "generate", state: "complete", startedAt: time, finishedAt: time, output });
function event(output: unknown): ActionEvent {
  return { id: "synthetic-action-event", brainId: "brain", neuralActionId: "a".repeat(32),
    action: imagine(), state: "complete", createdAt: time, updatedAt: time, execution: execution(output) };
}
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return { promise, resolve };
}
function result(action: StructuredAction): ChatResult {
  return { brain: { messages: [] } as unknown as ChatResult["brain"],
    humanMessage: { id: "human", turnId: "turn", role: "human", content: "synthetic test input", createdAt: time },
    brainMessage: { id: "brain-message", turnId: "turn", role: "brain", content: "synthetic completion", createdAt: time },
    trace: { id: "synthetic-trace" } as ChatResult["trace"], proposedActions: [action] };
}
async function controllerFixture(refuse = false, action = imagine()) {
  const neural = deferred<ChatResult>(), media = deferred<ToolExecutionResult>(), offered = deferred<void>(), ready = deferred<void>();
  let stream!: (value: NeuralChatStreamEvent) => void;
  const observe = vi.fn(async (brainId: string, turnId: string, actual: ActionEvent, output: unknown) => {
    const packet = createChatToolObservation(brainId, turnId, actual, output, () => true);
    expect(packet?.toolId).toBe(action.kind === "learn" ? "data.learn" : action.toolId);
    offered.resolve();
    if (refuse) throw new Error("synthetic inbox resource refusal");
    return { brainId, turnId, observationId: packet!.observationId, accepted: true };
  });
  const service = {
    chat: vi.fn((_brain: string, _input: string, _signal?: AbortSignal, listener?: (value: NeuralChatStreamEvent) => void) => {
      stream = listener!; ready.resolve(); return neural.promise;
    }),
    observeChatActionResult: observe,
    learnStructuredExperience: vi.fn(async (_brain: string, _experience: StructuredNeuralExperience) => ({})),
    recordConversationActions: vi.fn(async () => undefined)
  };
  const tools = { execute: vi.fn(() => media.promise), cancel: vi.fn(() => 0) };
  const controller = new ChatActionController(service, tools, { start: vi.fn() });
  const reply = controller.send("brain", "synthetic test input", undefined, "turn");
  await ready.promise; // The actual controller has asynchronous admission before service.chat.
  stream({ type: "chat-action", sequence: 0, actionId: action.actionId!, action });
  return { action, service, tools, media, neural, offered, reply, stream };
}

describe("native imagination live observation routing (synthetic data, no engine)", () => {
  it.each([
    { kind: "agent" as const, toolId: "agent.fork", action: "start", arguments: { backend: "helper", objective: "Inspect the report" } },
    { kind: "learn" as const, toolId: "data.learn", action: "start", arguments: { inputs: [{ kind: "text", text: "Fixture material" }] } }
  ])("returns a selected $kind submission receipt before the original reply finishes", async target => {
    const action = normalizeStructuredAction({ ...imagine(), ...target, bestWorkInlineResult: true }, "brain")!;
    const f = await controllerFixture(false, action);
    await vi.waitFor(() => expect(f.tools.execute).toHaveBeenCalledOnce());
    const output = { id: "synthetic-queued-work", state: "queued" };
    f.media.resolve({ ...execution(output), toolId: target.toolId, action: target.action });
    await f.offered.promise;
    expect(f.service.observeChatActionResult).toHaveBeenCalledOnce();
    f.neural.resolve(result(f.action));
    await f.reply;
    expect(f.tools.execute).toHaveBeenCalledOnce(); // Same eventual commit, no second submission.
  });

  it("keeps an unmarked helper and a native self-fork out of the live result lane", () => {
    const helper: StructuredAction = { ...imagine(), kind: "agent", toolId: "agent.fork", action: "start", arguments: { backend: "helper" } };
    expect(liveNeuralObservationAction(helper)).toBe(false);
    expect(liveNeuralObservationAction({ ...helper, bestWorkInlineResult: true, arguments: { backend: "native" } })).toBe(false);
    expect(liveNeuralObservationAction({ ...helper, bestWorkInlineResult: true, source: "human" })).toBe(false);
  });
  it("offers exact completed media data without changing its action kind or inventing consumption", () => {
    const output = { artifactId: "synthetic-only", caption: "retained image العربية" };
    const actual = event(output);
    const packet = createChatToolObservation("brain", "turn", actual, output, () => true)!;
    expect(actual.action.kind).toBe("imagine");
    expect(packet).toMatchObject({ toolId: "modality.imagine", action: "generate", neuralActionId: actual.neuralActionId,
      executionId: actual.execution!.id });
    expect(JSON.parse(packet.payloadJson)).toEqual({ outputPresent: true, output });
    expect(packet.payloadSha256).toBe(createHash("sha256").update(packet.payloadJson).digest("hex"));
    expect(packet).not.toHaveProperty("consumed");
    expect(packet).not.toHaveProperty("effectPermission");
  });

  it("admits only the exact native imagination route while preserving ordinary tool eligibility", () => {
    expect(liveNeuralObservationAction(imagine())).toBe(true);
    expect(liveNeuralObservationAction({ ...imagine(), kind: "tool", toolId: "web.search", action: "search" })).toBe(true);
    for (const action of [
      { ...imagine(), toolId: "web.search" }, { ...imagine(), action: "preview" },
      { ...imagine(), kind: "ponder" as const }, { ...imagine(), kind: "agent" as const }
    ]) {
      const actual = { ...event(undefined), action };
      const admit = vi.fn(() => true);
      expect(createChatToolObservation("brain", "turn", actual, undefined, admit)).toBeUndefined();
      expect(admit).not.toHaveBeenCalled();
    }
  });

  it("does not turn preview, approval, cancellation or an undispatched failure into observed media", () => {
    const output = { previewOnly: true };
    const complete = event(output);
    const cases: ActionEvent[] = [
      { ...complete, state: "running", execution: undefined },
      { ...complete, state: "approval-required", execution: { ...execution(output), state: "approval-required" } },
      { ...complete, state: "failed", execution: { ...execution(output), state: "failed" } },
      { ...complete, state: "stopped" }, { ...complete, cancellationRequested: true },
      { ...complete, neuralActionId: undefined }, { ...complete, execution: undefined }
    ];
    for (const actual of cases) {
      const admit = vi.fn(() => true);
      expect(createChatToolObservation("brain", "turn", actual, output, admit)).toBeUndefined();
      expect(admit).not.toHaveBeenCalled();
    }
  });

  it("reports a genuinely dispatched failure as failure data, not a generated artifact", () => {
    const actual: ActionEvent = { ...event(undefined), state: "failed", execution: {
      ...execution(undefined), state: "failed", dispatchStarted: true, error: "synthetic codec failure" } };
    const packet = createChatToolObservation("brain", "turn", actual, undefined, () => true)!;
    expect(JSON.parse(packet.payloadJson)).toEqual({ outputPresent: false, executionState: "failed",
      dispatchStarted: true, executionError: "synthetic codec failure" });
  });

  it("retains exact execution/output identity and admission checks for the newly eligible route", () => {
    const output = { synthetic: "media result" }, actual = event(output);
    expect(() => createChatToolObservation("brain", "turn", actual, { ...output }, () => true)).toThrow("execution binding");
    expect(() => createChatToolObservation("brain", "turn", { ...actual,
      execution: { ...execution(output), action: "preview" } }, output, () => true)).toThrow("execution binding");
    const admit = vi.fn(() => false);
    expect(() => createChatToolObservation("brain", "turn", actual, output, admit)).toThrow(ChatObservationResourcePause);
    expect(admit).toHaveBeenCalledOnce();
    expect(actual.execution!.output).toBe(output);
  });

  it("offers a completed same-turn imagine once before reply completion without rerunning final actions", async () => {
    const f = await controllerFixture();
    const output = { synthetic: "completed image data" };
    f.media.resolve(execution(output));
    await f.offered.promise;
    expect(f.service.observeChatActionResult).toHaveBeenCalledOnce();
    expect(f.service.observeChatActionResult.mock.calls[0]![3]).toBe(output);
    f.stream({ type: "chat-action", sequence: 1, actionId: f.action.actionId!, action: f.action });
    expect(f.service.learnStructuredExperience).not.toHaveBeenCalled();
    f.neural.resolve(result(f.action));
    await f.reply;
    expect(f.tools.execute).toHaveBeenCalledOnce();
    expect(f.service.observeChatActionResult).toHaveBeenCalledOnce();
  });

  it("keeps completed imagination output when live observation is refused", async () => {
    const f = await controllerFixture(true);
    f.media.resolve(execution({ synthetic: "completed image data" }));
    await f.offered.promise;
    f.neural.resolve(result(f.action));
    const completed = await f.reply;
    expect(completed.actionEvents?.[0]?.state).toBe("complete");
    expect(completed.brainMessage.content).toBe("synthetic completion");
    expect(f.tools.execute).toHaveBeenCalledOnce();
  });

  it("does not offer a late imagination result after the neural output boundary closes", async () => {
    const f = await controllerFixture();
    f.stream({ type: "chat-phase", sequence: 1, phase: "reply-complete-learning", replyComplete: true,
      turnCommitted: false, learning: true, saving: true });
    f.media.resolve(execution({ synthetic: "late completed image data" }));
    f.neural.resolve(result(f.action));
    await f.reply;
    expect(f.service.observeChatActionResult).not.toHaveBeenCalled();
    expect(f.tools.execute).toHaveBeenCalledOnce();
  });
});
