import { expect, it, vi } from "vitest";
import { ChatActionController } from "../src/main/chatActionController";
import { isNativeUnlearningAction, nativeUnlearningVerifyPrompt } from "../src/shared/nativeUnlearning";
import type { ActionEvent } from "../src/shared/types";
import type { NativeUnlearningJob } from "../src/shared/nativeUnlearning";
import { chatToolActivity, toolTextResult } from "../src/renderer/src/chatToolActivity";

it.each(["unlearn", "unlearn-status", "unlearn-stop"])("never relearns %s through route, result or live observation", async action => {
  const host = Object.create(ChatActionController.prototype) as ChatActionController;
  const service = { observeChatActionResult: vi.fn(), queueCompletedActionEvidence: vi.fn(), learnToolRouteOutcome: vi.fn() };
  Object.assign(host, { service });
  const event: ActionEvent = { id: "event", brainId: "brain", state: "complete", createdAt: "now", updatedAt: "now",
    action: { kind: action === "unlearn" ? "evolve" : "tool", source: "brain", toolId: "brain.weights", action,
      arguments: { target: "synthetic selected topic" } },
    execution: { id: "execution", toolId: "brain.weights", action, state: "complete", startedAt: "now", output: { state: "queued" } } };
  const privateHost = host as unknown as {
    offerLiveToolObservation(turn: unknown, event: ActionEvent, output: unknown): Promise<void>;
    retainCompletedEvidence(event: ActionEvent, output: unknown, utterance?: string): Promise<boolean>;
    learnConfirmedToolRoute(event: ActionEvent, utterance?: string): Promise<unknown>;
  };
  await privateHost.offerLiveToolObservation({}, event, event.execution?.output);
  expect(await privateHost.retainCompletedEvidence(event, event.execution?.output, "forget the selected topic")).toBe(true);
  expect(await privateHost.learnConfirmedToolRoute(event, "forget the selected topic")).toBeUndefined();
  for (const method of Object.values(service)) expect(method).not.toHaveBeenCalled();
});

it("keeps normal weight inspection learning separate from the unlearning exception", () => {
  expect(isNativeUnlearningAction({ toolId: "brain.weights", action: "inspect" })).toBe(false);
  expect(isNativeUnlearningAction({ toolId: "system.files", action: "unlearn" })).toBe(false);
  expect(nativeUnlearningVerifyPrompt("the selected topic")).toContain("never proof that information is absent from parameters");
  expect(nativeUnlearningVerifyPrompt("the selected topic")).toContain('\nTopic: the selected topic');
});

it("updates the existing card without mutating its original execution receipt or relearning progress", () => {
  const host = Object.create(ChatActionController.prototype) as ChatActionController;
  const recordConversationActions = vi.fn(async () => undefined), publishAction = vi.fn();
  const originalOutput = Object.freeze({ state: "queued", initialReceipt: true });
  const event: ActionEvent = { id: "event", brainId: "brain", state: "complete", createdAt: "now", updatedAt: "now",
    action: { kind: "evolve", source: "brain", toolId: "brain.weights", action: "unlearn", arguments: { target: "synthetic selected topic" } },
    execution: { id: "execution", toolId: "brain.weights", action: "unlearn", state: "complete", startedAt: "now", output: originalOutput } };
  Object.assign(host, { nativeUnlearningActions: new Map([["brain:event", event]]), activeTurns: new Map(),
    service: { recordConversationActions }, publishAction });
  const job: NativeUnlearningJob = { format: "omni-native-unlearning-job", version: 1, id: "job", brainId: "brain", requestId: "event",
    targetSha256: "a".repeat(64), state: "checking", createdAt: "now", updatedAt: "later", revision: 1,
    liveAuthorityPersisted: false, persistentCopiesDeleted: false, erasureProven: false };
  host.observeNativeUnlearning(job);
  expect(event.state).toBe("running"); expect(event.execution?.output).toBe(originalOutput);
  expect(chatToolActivity(event).title).toBe("Private recall check");
  host.observeNativeUnlearning({ ...job, state: "complete", revision: 2, promotionState: "no-edit-proposed",
    verification: { outcome: "not_recalled_in_check", learningPerformed: false, inputScope: "model-generated-topic-only",
      answerFreeTopicProven: false, absenceProven: false } });
  expect(event.state).toBe("complete"); expect(event.execution?.output).toBe(originalOutput);
  expect(event.statusLabel).toBe("Not recalled in final check");
  const details = toolTextResult(event)!;
  expect(details.content).toContain("no-edit-proposed");
  expect(details.note).toContain("does not prove");
  expect(details.content).not.toContain("synthetic selected topic");
  expect(publishAction).toHaveBeenCalledTimes(2); expect(recordConversationActions).toHaveBeenCalledTimes(2);
  host.observeNativeUnlearning({ ...job, revision: 1 });
  expect(event.state).toBe("complete");
});

it("does not make completed unlearning dispatch block its own managed candidate replacement", async () => {
  let boundary: ((brainId: string, report: (value: unknown) => void) => Promise<void>) | undefined;
  const service = { addInstanceSuspendBoundary: (callback: typeof boundary) => { boundary = callback; } };
  const host = new ChatActionController(service as never, { hasPendingOrActive: () => false } as never, {} as never);
  const event: ActionEvent = { id: "event", brainId: "brain", state: "running", createdAt: "now", updatedAt: "now",
    action: { kind: "evolve", source: "brain", toolId: "brain.weights", action: "unlearn", arguments: {} },
    execution: { id: "execution", toolId: "brain.weights", action: "unlearn", state: "complete", startedAt: "now", output: { state: "queued" } } };
  (host as unknown as { activeTurns: Map<string, unknown> }).activeTurns.set("turn", { brainId: "brain", actions: new Map([["event", event]]) });
  const report = vi.fn();
  await boundary!("brain", report);
  expect(report).not.toHaveBeenCalled();
});

it("forwards Stop to the retained unlearning action after its chat turn ended", () => {
  const cancel = vi.fn(() => 1);
  const host = new ChatActionController({} as never, { cancel } as never, {} as never);
  const event = { id: "event", brainId: "brain", chatTurnId: "ended-turn" } as ActionEvent;
  Object.assign(host, { nativeUnlearningActions: new Map([["brain:event", event]]) });
  expect(host.cancel("brain", "ended-turn")).toBe(1);
  expect(cancel).toHaveBeenCalledWith("brain", "event");
});

it("does not let an autonomous cycle invent an unlearning request", async () => {
  const host = Object.create(ChatActionController.prototype) as ChatActionController;
  const execute = vi.fn();
  Object.assign(host, { service: {}, tools: { execute } });
  const event: ActionEvent = { id: "event", brainId: "brain", state: "proposed", createdAt: "now", updatedAt: "now",
    action: { kind: "evolve", source: "organic", toolId: "brain.weights", action: "unlearn", arguments: { target: "invented target" } } };
  await expect((host as unknown as { executeAction(event: ActionEvent, update: () => void): Promise<unknown> })
    .executeAction(event, () => undefined)).rejects.toThrow("explicit user request");
  expect(execute).not.toHaveBeenCalled();
});
