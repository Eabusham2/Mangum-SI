import { expect, it, vi } from "vitest";
import { ChatActionController } from "../src/main/chatActionController";
import type { ActionEvent } from "../src/shared/types";
import { chatTurnKey } from "../src/shared/chatTurnKey";

it("declines one exact pending chat proposal without dispatch, learning, deletion or cross-owner authority", async () => {
  const event: ActionEvent = { id: "proposal", brainId: "owner", action: { kind: "tool", source: "brain", toolId: "system.shell", action: "run", arguments: { command: "fixture" } },
    state: "approval-required", createdAt: new Date().toISOString(), updatedAt: new Date().toISOString(), execution: {
      id: "execution", toolId: "system.shell", action: "run", state: "approval-required", startedAt: new Date().toISOString(), approvalToken: "exact-token" } };
  const requests = new Map([[event.id, { event, expiresAt: Date.now() + 30000 }]]);
  const invalidateApproval = vi.fn(), record = vi.fn(async () => undefined), publish = vi.fn(), execute = vi.fn();
  const settle = vi.fn(async () => true), observe = vi.fn();
  event.neuralActionId = "a".repeat(32);
  const turn = { brainId: "owner", turnId: "turn", actions: new Map([[event.id, event]]), controller: new AbortController() };
  const controller = Object.assign(Object.create(ChatActionController.prototype), {
    pendingApprovedActions: requests, activeTurns: new Map([["turn", turn]]), tools: { invalidateApproval, execute },
    service: { recordConversationActions: record, settleChatActionWithoutResult: settle, observeChatActionResult: observe }, publish
  }) as ChatActionController;
  await expect(controller.declineAction({ brainId: "other", actionEventId: event.id, approvalToken: "exact-token" })).rejects.toThrow(/unavailable/);
  await expect(controller.declineAction({ brainId: "owner", actionEventId: event.id, approvalToken: "wrong-token" })).rejects.toThrow(/unavailable/);
  expect(requests.size).toBe(1); expect(invalidateApproval).not.toHaveBeenCalled();
  const result = await controller.declineAction({ brainId: "owner", actionEventId: event.id, approvalToken: "exact-token" });
  expect(result.state).toBe("stopped"); expect(result.statusLabel).toMatch(/no new action dispatched/);
  expect(result.action.arguments).toEqual({ command: "fixture" }); expect(requests.size).toBe(0);
  expect(invalidateApproval).toHaveBeenCalledWith("owner", "exact-token"); expect(record).toHaveBeenCalledWith("owner", [event]); expect(publish).toHaveBeenCalledTimes(1);
  expect(execute).not.toHaveBeenCalled();
  expect(settle).toHaveBeenCalledExactlyOnceWith("owner", "turn", event.neuralActionId);
  expect(observe).not.toHaveBeenCalled();
  await expect(controller.approveAction({ brainId: "owner", actionEventId: event.id, approvalToken: "exact-token" })).rejects.toThrow(/unavailable/);
});

it("lets a mobile owner decline only the exact visible host review without exporting its approval token", async () => {
  const now = new Date().toISOString(), expiresAt = Date.now() + 30_000;
  const event: ActionEvent = {
    id: "proposal", brainId: "owner", chatTurnId: "turn",
    action: { kind: "tool", source: "brain", toolId: "system.files", action: "read", arguments: { path: "fixture.txt" } },
    state: "approval-required", createdAt: now, updatedAt: now,
    execution: { id: "execution", toolId: "system.files", action: "read", state: "approval-required",
      startedAt: now, approvalToken: "internal-token" }
  };
  const active = { brainId: "owner", turnId: "turn", controller: new AbortController(), actions: new Map([[event.id, event]]) };
  const execute = vi.fn(), invalidateApproval = vi.fn();
  const controller: ChatActionController = Object.assign(Object.create(ChatActionController.prototype), {
    activeTurns: new Map([[chatTurnKey("owner", "turn"), active]]),
    pendingApprovedActions: new Map([[event.id, { event, expiresAt }]]),
    tools: { execute, invalidateApproval }, service: {}, publish: vi.fn()
  });

  expect(controller.mobileActionReview("owner", "other-turn", event.id)).toBeUndefined();
  const review = controller.mobileActionReview("owner", "turn", event.id)!;
  expect(review).toMatchObject({ actionEventId: "proposal", toolId: "system.files", action: "read",
    argumentDetails: '{\n  "path": "fixture.txt"\n}', expiresAt: new Date(expiresAt).toISOString() });
  expect(JSON.stringify(review)).not.toContain("internal-token");
  event.execution!.output = { kind: "administrator-access", detail: "A separate Studio-only consent." };
  expect(controller.mobileActionReview("owner", "turn", event.id)).toBeUndefined();
  await expect(controller.resolveMobileActionReview("owner", "turn", event.id, review.reviewId, "approve")).rejects.toThrow(/review/i);
  delete event.execution!.output;
  await expect(controller.resolveMobileActionReview("owner", "turn", event.id, "0".repeat(64), "approve")).rejects.toThrow(/review/i);
  await expect(controller.resolveMobileActionReview("owner", "turn", event.id, review.reviewId, "decline")).resolves.toBe("stopped");
  await expect(controller.resolveMobileActionReview("owner", "turn", event.id, review.reviewId, "approve")).rejects.toThrow(/review/i);
  expect(execute).not.toHaveBeenCalled();
  expect(invalidateApproval).toHaveBeenCalledExactlyOnceWith("owner", "internal-token");
});
