import { expect, it, vi } from "vitest";
import { ChatActionController } from "../src/main/chatActionController";
import type { ActionEvent, ApprovedChatActionRequest } from "../src/shared/types";
import { chatTurnKey } from "../src/shared/chatTurnKey";
import type { PluginApprovalReview } from "../src/shared/plugins";
import type { HostActionOriginAuthority } from "../src/shared/hostActionAuthority";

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

it("shows the immutable plugin and exact offline delegated action to the owning companion", async () => {
  const now = new Date().toISOString(), expiresAt = Date.now() + 30_000;
  const outer = { toolId: "plugin.math-fixture.compute", action: "run" };
  const plugin: PluginApprovalReview = { kind: "plugin-nested-operation", pluginId: "math-fixture",
    pluginName: "Math fixture", contentSha256: "b".repeat(64), outer,
    resolved: { toolId: "utility.calculate", action: "evaluate", arguments: { expression: "12 * 3" } },
    permissionSources: [{ toolId: outer.toolId, level: "ask", inherited: false },
      { toolId: "utility.calculate", level: "full", inherited: true }] };
  const event: ActionEvent = { id: "delegated", brainId: "owner", chatTurnId: "turn",
    action: { kind: "tool", source: "brain", ...outer, arguments: { number: 12 } },
    state: "approval-required", createdAt: now, updatedAt: now,
    execution: { id: "execution", ...outer, state: "approval-required", startedAt: now,
      approvalToken: "host-only-token", output: plugin } };
  const turn = { brainId: "owner", turnId: "turn", controller: new AbortController(), actions: new Map([[event.id, event]]) };
  const approve = vi.fn(async (_request: ApprovedChatActionRequest, _origin?: HostActionOriginAuthority) => ({ actionEvent: { state: "complete" } }));
  const controller: ChatActionController = Object.assign(Object.create(ChatActionController.prototype), {
    activeTurns: new Map([[chatTurnKey("owner", "turn"), turn]]),
    pendingApprovedActions: new Map([[event.id, { event, expiresAt }]]), approveAction: approve
  });
  expect(controller.mobileActionReview("other", "turn", event.id)).toBeUndefined();
  const review = controller.mobileActionReview("owner", "turn", event.id)!;
  expect(review).toMatchObject({ actionEventId: event.id, ...outer });
  expect(JSON.parse(review.argumentDetails)).toEqual({
    proposed: { ...outer, arguments: { number: 12 } },
    plugin: { id: "math-fixture", name: "Math fixture", contentSha256: "b".repeat(64) },
    resolved: { toolId: "utility.calculate", action: "evaluate", arguments: { expression: "12 * 3" } },
    permissionSources: plugin.permissionSources
  });
  expect(JSON.stringify(review)).not.toContain("host-only-token");
  const authority = { revision: "pairing-origin", signal: new AbortController().signal, assertCurrent: async () => undefined };
  plugin.resolved.arguments = { expression: "12 * 9" };
  expect(controller.mobileActionReview("owner", "turn", event.id)?.reviewId).not.toBe(review.reviewId);
  await expect(controller.resolveMobileActionReview("owner", "turn", event.id, review.reviewId, "approve", authority)).rejects.toThrow(/review/);
  expect(approve).not.toHaveBeenCalled();
  const replacement = controller.mobileActionReview("owner", "turn", event.id)!;
  await expect(controller.resolveMobileActionReview("owner", "turn", event.id, replacement.reviewId, "approve")).rejects.toThrow(/pairing/);
  await expect(controller.resolveMobileActionReview("owner", "turn", event.id, replacement.reviewId, "approve", authority)).resolves.toBe("complete");
  expect(approve).toHaveBeenCalledExactlyOnceWith({ brainId: "owner", actionEventId: event.id, approvalToken: "host-only-token" },
    expect.objectContaining({ revision: authority.revision, signal: authority.signal }));
  const assertLive = approve.mock.calls[0]![1]!.assertCurrent;
  await expect(assertLive()).resolves.toBeUndefined();

  plugin.resolved = { toolId: "system.shell", action: "run", arguments: { command: "never run", elevated: true } };
  plugin.permissionSources[1] = { toolId: "system.shell", level: "ask", inherited: true };
  expect(controller.mobileActionReview("owner", "turn", event.id)).toBeUndefined();
  plugin.resolved = { toolId: "utility.convert", action: "units", arguments: { value: 3, from: "m", to: "cm" } };
  plugin.permissionSources[1] = { toolId: "utility.convert", level: "ask", inherited: true };
  expect(controller.mobileActionReview("owner", "turn", event.id)).toBeDefined();
  plugin.permissionSources.push({ toolId: "system.elevation", level: "ask", inherited: true });
  expect(controller.mobileActionReview("owner", "turn", event.id)).toBeUndefined();
  delete event.execution!.output;
  expect(controller.mobileActionReview("owner", "turn", event.id)).toBeUndefined();
  turn.controller.abort();
  await expect(assertLive()).rejects.toThrow(/originating.*changed/i);
});

it("requires the same live pairing through an ordinary companion approval", async () => {
  const now = new Date().toISOString(), expiresAt = Date.now() + 30_000;
  const event: ActionEvent = { id: "ordinary", brainId: "owner", chatTurnId: "turn",
    action: { kind: "tool", source: "brain", toolId: "system.files", action: "read", arguments: { path: "fixture.txt" } },
    state: "approval-required", createdAt: now, updatedAt: now,
    execution: { id: "execution", toolId: "system.files", action: "read", state: "approval-required",
      startedAt: now, approvalToken: "host-token" } };
  const turn = { brainId: "owner", turnId: "turn", controller: new AbortController(), actions: new Map([[event.id, event]]) };
  const approve = vi.fn(async (_request: ApprovedChatActionRequest, _origin?: HostActionOriginAuthority) => ({ actionEvent: { state: "complete" } }));
  const controller: ChatActionController = Object.assign(Object.create(ChatActionController.prototype), {
    activeTurns: new Map([[chatTurnKey("owner", "turn"), turn]]),
    pendingApprovedActions: new Map([[event.id, { event, expiresAt }]]), approveAction: approve
  });
  const review = controller.mobileActionReview("owner", "turn", event.id)!;
  await expect(controller.resolveMobileActionReview("owner", "turn", event.id, review.reviewId, "approve")).rejects.toThrow(/pairing/i);
  expect(approve).not.toHaveBeenCalled();
  const lifetime = new AbortController(), guard = vi.fn(async () => lifetime.signal.throwIfAborted());
  const pairing = { revision: "ordinary-pairing", signal: lifetime.signal, assertCurrent: guard };
  await expect(controller.resolveMobileActionReview("owner", "turn", event.id, review.reviewId, "approve", pairing)).resolves.toBe("complete");
  const forwarded = approve.mock.calls[0]?.[1];
  expect(forwarded).toMatchObject({ revision: pairing.revision, signal: lifetime.signal, reviewKind: "direct" });
  lifetime.abort(new Error("pairing retired"));
  await expect(forwarded!.assertCurrent()).rejects.toThrow(/retired/i);
});

it("shows both exact permissions for a connected read without exposing write or credential reviews", async () => {
  const now = new Date().toISOString();
  const event: ActionEvent = { id: "connected-read", brainId: "owner", chatTurnId: "turn",
    action: { kind: "tool", source: "brain", toolId: "user.vault", action: "read", arguments: { path: "notes/fixture.md" } },
    state: "approval-required", createdAt: now, updatedAt: now,
    execution: { id: "execution", toolId: "user.vault", action: "read", state: "approval-required", startedAt: now,
      approvalToken: "host-token", output: { kind: "connected-app-access", detail: "exact connected read",
        permissionSources: [{ toolId: "user.vault", level: "ask" }, { toolId: "system.files", level: "full" }] } } };
  const turn = { brainId: "owner", turnId: "turn", controller: new AbortController(), actions: new Map([[event.id, event]]) };
  const approve = vi.fn(async (_request: ApprovedChatActionRequest, _origin?: HostActionOriginAuthority) => ({ actionEvent: { state: "complete" } }));
  const controller: ChatActionController = Object.assign(Object.create(ChatActionController.prototype), {
    activeTurns: new Map([[chatTurnKey("owner", "turn"), turn]]),
    pendingApprovedActions: new Map([[event.id, { event, expiresAt: Date.now() + 30_000 }]]), approveAction: approve
  });
  const review = controller.mobileActionReview("owner", "turn", event.id)!;
  expect(review).toBeDefined();
  expect(JSON.parse(review.argumentDetails)).toMatchObject({
    proposed: { toolId: "user.vault", action: "read", arguments: { path: "notes/fixture.md" } },
    permissionSources: [{ toolId: "user.vault", level: "ask" }, { toolId: "system.files", level: "full" }]
  });
  const authority = { revision: "reader", signal: new AbortController().signal, assertCurrent: async () => undefined };
  await expect(controller.resolveMobileActionReview("owner", "turn", event.id, review.reviewId, "approve", authority)).resolves.toBe("complete");
  expect(approve.mock.calls[0]?.[1]).toMatchObject({ reviewKind: "connected-read" });
  event.action.action = event.execution!.action = "write";
  expect(controller.mobileActionReview("owner", "turn", event.id)).toBeUndefined();
  event.action.toolId = event.execution!.toolId = "adobe.creative-cloud";
  event.action.action = event.execution!.action = "library";
  event.action.arguments = { clientId: "saved-profile", expectedRevision: 2, libraryId: "library-1" };
  event.execution!.output = { kind: "connected-app-access", detail: "exact connected read",
    permissionSources: [{ toolId: "adobe.creative-cloud", level: "ask" }, { toolId: "web.fetch", level: "full" }] };
  expect(controller.mobileActionReview("owner", "turn", event.id)).toBeDefined();
  event.action.arguments = { ...event.action.arguments, accessToken: "never display" };
  expect(controller.mobileActionReview("owner", "turn", event.id)).toBeUndefined();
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
  const pairing = { revision: "decline-pairing", signal: new AbortController().signal, assertCurrent: async () => undefined };
  await expect(controller.resolveMobileActionReview("owner", "turn", event.id, review.reviewId, "decline", pairing)).resolves.toBe("stopped");
  await expect(controller.resolveMobileActionReview("owner", "turn", event.id, review.reviewId, "approve")).rejects.toThrow(/review/i);
  expect(execute).not.toHaveBeenCalled();
  expect(invalidateApproval).toHaveBeenCalledExactlyOnceWith("owner", "internal-token");
});
