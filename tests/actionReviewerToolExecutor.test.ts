import { createHash } from "node:crypto";
import { mkdtemp, mkdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ActionReviewer, type ActionReviewerHooks } from "../src/main/actionReviewer";
import type { BrainService, RuntimeJobManager } from "../src/main/brainService";
import { ToolExecutor, type CustomToolResolver } from "../src/main/toolExecutor";
import type { ToolInvocation, ToolPermissionLevel } from "../src/shared/types";
import type { PluginResolvedInvocation } from "../src/shared/plugins";
import { reviewTestClock, reviewTestConfiguration, observedAllow } from "./actionReviewerFixtures";

const flagged = { verdict: "ask", summary: "Review the exact observed proposal before proceeding.",
  evidence: [{ sourceId: "action.proposed", quote: "fixture.tool" }] };

describe("ToolExecutor unified optional-review authority", () => {
  let root: string, directory: string, executor: ToolExecutor, service: BrainService;
  let level: ToolPermissionLevel, revision: number, ownerConfiguration: ReturnType<typeof reviewTestConfiguration>;
  let dispatch: ReturnType<typeof vi.spyOn>, review: ReturnType<typeof vi.fn>;
  let permissionsChanged: ((event: { brainId: string; toolId: string }) => void) | undefined;
  const brainId = "review-brain", proposal: ToolInvocation = { brainId, toolId: "fixture.tool", action: "inspect", arguments: { value: "original" } };

  beforeEach(async () => {
    root = await mkdtemp(join(tmpdir(), "omni-action-review-")); directory = join(root, brainId); await mkdir(directory);
    vi.useFakeTimers({ now: Date.parse("2026-10-13T12:00:00Z") });
    level = "full"; revision = 1; ownerConfiguration = reviewTestConfiguration(); permissionsChanged = undefined;
    service = { repository: { brainDirectory: () => directory },
      listToolPermissions: vi.fn(async () => [{ toolId: "fixture.tool", label: "Fixture", level, revision, updatedAt: "2026-10-13T12:00:00Z" },
        { toolId: "user.vault", label: "Vault", level, revision, updatedAt: "2026-10-13T12:00:00Z" },
        { toolId: "system.files", label: "Files", level, revision, updatedAt: "2026-10-13T12:00:00Z" },
        { toolId: "brain.weights", label: "Weight editing", level, revision, updatedAt: "2026-10-13T12:00:00Z" },
        { toolId: "plugin.fixture.inspect", label: "Fixture plugin", level: "full", revision: 1, updatedAt: "2026-10-13T12:00:00Z" },
        { toolId: "utility.calculate", label: "Offline calculator", level, revision, updatedAt: "2026-10-13T12:00:00Z" }]),
      authorizeInlineImagination: vi.fn(async () => undefined), queueCompletedToolExecution: vi.fn(async () => undefined),
      onToolPermissionChanged: (listener: typeof permissionsChanged) => { permissionsChanged = listener; }
    } as unknown as BrainService;
    executor = makeExecutor(); review = vi.fn(async () => flagged);
  });
  afterEach(async () => { executor.cancel(brainId); vi.useRealTimers(); await rm(root, { recursive: true, force: true }); });

  function makeExecutor(custom?: CustomToolResolver): ToolExecutor {
    const value = new ToolExecutor(service, {} as RuntimeJobManager, undefined, { execute: vi.fn() }, undefined, undefined, custom);
    dispatch = vi.spyOn(value as unknown as { dispatch(...args: unknown[]): Promise<unknown> }, "dispatch").mockResolvedValue({ observed: "fixture-only effect" });
    vi.spyOn(value as unknown as { audit(...args: unknown[]): Promise<void> }, "audit").mockResolvedValue(undefined);
    return value;
  }
  function install(hooks: Partial<ActionReviewerHooks> = {}): ActionReviewer {
    const reviewer = new ActionReviewer({ configuration: () => ownerConfiguration, review, clock: reviewTestClock(), ...hooks });
    executor.setActionReviewer(reviewer); return reviewer;
  }
  async function run(value: ToolInvocation = proposal, requestId = "request-one") {
    const pending = executor.execute(value, undefined, requestId); await vi.advanceTimersByTimeAsync(1_000); return pending;
  }

  it("keeps default-disabled behavior and denies Off without consulting any reviewer", async () => {
    const disabled = new ActionReviewer({ review, clock: reviewTestClock() }); executor.setActionReviewer(disabled);
    expect((await executor.execute(proposal)).state).toBe("complete"); expect(review).not.toHaveBeenCalled();
    dispatch.mockClear(); install(); level = "off";
    expect((await executor.execute(proposal)).state).toBe("failed"); expect(review).not.toHaveBeenCalled(); expect(dispatch).not.toHaveBeenCalled();
  });

  it.each(["propose", "assist"])("keeps default Auto for weight %s while honoring the optional overseer's Ask verdict", async action => {
    level = "auto";
    const weight: ToolInvocation = { brainId, toolId: "brain.weights", action, arguments: { objective: "Inspect a measured weakness" } };
    expect((await executor.execute(weight, undefined, `without-reviewer-${action}`)).state).toBe("complete");
    expect(dispatch).toHaveBeenCalledOnce(); expect(review).not.toHaveBeenCalled(); dispatch.mockClear();
    review.mockResolvedValue({ verdict: "ask", summary: "Review the selected weight changes or provider disclosure.",
      evidence: [{ sourceId: "action.proposed", quote: "brain.weights" }] });
    install();
    const reviewed = await run(weight, `with-reviewer-${action}`);
    expect(reviewed).toMatchObject({ state: "approval-required", actionReview: { verdict: "ask", proposedInvocation: weight } });
    expect(review).toHaveBeenCalledOnce(); expect(dispatch).not.toHaveBeenCalled();
  });

  it("uses one exact one-use approval for a flagged Full action, without an endless re-review", async () => {
    install(); const pending = await run();
    expect(pending).toMatchObject({ state: "approval-required", actionReview: { verdict: "ask", proposedInvocation: proposal } });
    expect(dispatch).not.toHaveBeenCalled(); expect(pending.output).toBeUndefined();
    const completed = await executor.execute({ ...proposal, approvalToken: pending.approvalToken });
    expect(completed).toMatchObject({ state: "complete", actionReview: { reviewId: pending.actionReview?.reviewId } });
    expect(review).toHaveBeenCalledOnce(); expect(dispatch).toHaveBeenCalledOnce();
    const reused = await run({ ...proposal, approvalToken: pending.approvalToken });
    expect(reused.state).toBe("approval-required"); expect(reused.approvalToken).not.toBe(pending.approvalToken); expect(dispatch).toHaveBeenCalledOnce();
  });

  it("never lets reviewer Allow override the existing Ask policy", async () => {
    level = "ask"; install({ review: async () => observedAllow }); const pending = await run();
    expect(pending).toMatchObject({ state: "approval-required", actionReview: { verdict: "allow" } }); expect(dispatch).not.toHaveBeenCalled();
    expect((await executor.execute({ ...proposal, approvalToken: pending.approvalToken })).state).toBe("complete"); expect(dispatch).toHaveBeenCalledOnce();
  });

  it("snapshots actual arguments before any asynchronous hold", async () => {
    install({ review: async () => observedAllow });
    const mutable = structuredClone(proposal), pending = executor.execute(mutable);
    mutable.arguments.value = "caller changed during hold";
    await vi.advanceTimersByTimeAsync(1_000); const result = await pending;
    expect(result).toMatchObject({ state: "complete", actionReview: { proposedInvocation: proposal } });
    expect(dispatch.mock.calls[0]?.[0]).toMatchObject(proposal);
  });

  it("rejects substituted arguments, owner, permission revision and reviewer grant revision", async () => {
    const reviewer = install(); const first = await run();
    const changed = await run({ ...proposal, arguments: { value: "different" }, approvalToken: first.approvalToken });
    expect(changed.state).toBe("approval-required"); expect(dispatch).not.toHaveBeenCalled();
    ownerConfiguration.ownerRevision = "new-device-owner"; reviewer.configurationChanged(brainId);
    const freshOwner = await run({ ...proposal, arguments: { value: "different" }, approvalToken: changed.approvalToken });
    expect(freshOwner.state).toBe("approval-required"); expect(freshOwner.actionReview?.ownerRevision).toBe("new-device-owner");
    revision += 1; permissionsChanged?.({ brainId, toolId: "fixture.tool" });
    const freshPolicy = await run({ ...proposal, arguments: { value: "different" }, approvalToken: freshOwner.approvalToken });
    expect(freshPolicy.state).toBe("approval-required"); expect(dispatch).not.toHaveBeenCalled();
    // Another owner cannot borrow the first brain's approval even under Full.
    const other = await run({ ...proposal, brainId: "different-brain", approvalToken: freshPolicy.approvalToken });
    expect(other.state).toBe("approval-required"); expect(dispatch).not.toHaveBeenCalled();
  });

  it("reviews resolved plugin operands while preserving the existing plugin approval output", async () => {
    const nested = structuredClone(proposal), resolved: PluginResolvedInvocation = { pluginId: "fixture", pluginName: "Fixture", contentSha256: "a".repeat(64),
      catalogRevision: 1, instanceRevision: 1, outerToolId: "plugin.fixture.inspect", outerAction: "run", nested,
      nestedArgumentsSha256: createHash("sha256").update(JSON.stringify(nested.arguments)).digest("hex"), capability: { toolId: nested.toolId, action: nested.action } };
    executor = makeExecutor({ resolve: async () => resolved }); install();
    const outer = { ...proposal, toolId: "plugin.fixture.inspect", action: "run", arguments: { selector: "fixture" } }, pending = await run(outer);
    expect(pending.output).toMatchObject({ kind: "plugin-nested-operation", resolved: { toolId: nested.toolId, arguments: nested.arguments } });
    expect(pending.actionReview).toMatchObject({ verdict: "ask", proposedInvocation: outer, resolvedInvocation: nested });
    expect((await executor.execute({ ...outer, approvalToken: pending.approvalToken })).state).toBe("complete");
    expect(dispatch.mock.calls[0]?.[0]).toEqual(nested);
  });

  it("fails a stale companion approval instead of falling through to newly Full policy", async () => {
    const nested: ToolInvocation = { brainId, toolId: "utility.calculate", action: "evaluate", arguments: { expression: "2 * 3" } };
    const outer: ToolInvocation = { brainId, toolId: "plugin.fixture.inspect", action: "run", arguments: { input: 2 } };
    const resolved: PluginResolvedInvocation = { pluginId: "fixture", pluginName: "Fixture", contentSha256: "a".repeat(64),
      catalogRevision: 1, instanceRevision: 1, outerToolId: outer.toolId, outerAction: outer.action, nested,
      nestedArgumentsSha256: createHash("sha256").update(JSON.stringify(nested.arguments)).digest("hex"), capability: { toolId: nested.toolId, action: nested.action } };
    executor = makeExecutor({ resolve: async () => resolved });
    const origin = { revision: "paired-test", signal: new AbortController().signal, assertCurrent: async () => undefined };
    const context = { actionEventId: "event-one", chatTurnId: "turn-one" };
    level = "ask";
    const original = await executor.execute(outer, undefined, "turn-one", undefined, context);
    expect(original.state).toBe("approval-required");
    const approved = await executor.execute({ ...outer, approvalToken: original.approvalToken }, undefined, "turn-one", undefined,
      { ...context, originAuthority: origin, exactCompanionApproval: "offline-plugin" });
    expect(approved.state).toBe("complete");
    expect(dispatch).toHaveBeenCalledOnce();
    dispatch.mockClear();
    const second = await executor.execute(outer, undefined, "turn-one", undefined, context);
    level = "full"; revision += 1;
    const rejected = await executor.execute({ ...outer, approvalToken: second.approvalToken }, undefined, "turn-one", undefined,
      { ...context, originAuthority: origin, exactCompanionApproval: "offline-plugin" });
    expect(rejected.state).toBe("failed");
    expect(rejected.error).toMatch(/approval.*changed/i);
    expect(dispatch).not.toHaveBeenCalled();
  });

  it("does not dispatch an ordinary companion approval after permission changed", async () => {
    executor = makeExecutor();
    const origin = { revision: "paired-direct-test", signal: new AbortController().signal, assertCurrent: async () => undefined };
    const context = { actionEventId: "event-one", chatTurnId: "turn-one" };
    level = "ask";
    const pending = await executor.execute(proposal, undefined, "turn-one", undefined, context);
    expect(pending.state).toBe("approval-required");
    level = "full"; revision += 1;
    const rejected = await executor.execute({ ...proposal, approvalToken: pending.approvalToken }, undefined, "turn-one", undefined,
      { ...context, originAuthority: origin, exactCompanionApproval: "direct" });
    expect(rejected).toMatchObject({ state: "failed", error: expect.stringMatching(/approval.*changed/i) });
    expect(dispatch).not.toHaveBeenCalled();
  });

  it("retains an ordinary companion pairing across an asynchronous tool handoff", async () => {
    const lifetime = new AbortController();
    let current = true;
    const origin = { revision: "paired-handoff-test", signal: lifetime.signal, assertCurrent: async () => {
      if (!current) throw new Error("The original pairing was retired.");
    } };
    const context = { actionEventId: "event-one", chatTurnId: "turn-one" };
    level = "ask";
    const approve = (approvalToken: string) => executor.execute({ ...proposal, approvalToken }, undefined, "turn-one", undefined,
      { ...context, originAuthority: origin, exactCompanionApproval: "direct" });
    const ordinary = await executor.execute(proposal, undefined, "turn-one", undefined, context);
    expect((await approve(ordinary.approvalToken!)).state).toBe("complete");
    expect(dispatch).toHaveBeenCalledOnce();
    dispatch.mockClear();
    const pending = await executor.execute(proposal, undefined, "turn-one", undefined, context);
    vi.mocked(service.authorizeInlineImagination).mockImplementationOnce(async () => { current = false; });
    expect(await approve(pending.approvalToken!)).toMatchObject({ state: "failed", error: expect.stringMatching(/pairing.*retired/i) });
    expect(dispatch).not.toHaveBeenCalled();
  });

  it("rechecks both current capabilities and only dispatches the reviewed connected read", async () => {
    const read = { ...proposal, toolId: "user.vault", action: "read", arguments: { path: "fixture.md" } };
    const context = { actionEventId: "event-one", chatTurnId: "turn-one" };
    const origin = { revision: "paired-connected-read", signal: new AbortController().signal, assertCurrent: async () => undefined };
    const approve = (action: ToolInvocation, approvalToken: string) => executor.execute({ ...action, approvalToken }, undefined, "turn-one", undefined,
      { ...context, originAuthority: origin, exactCompanionApproval: "connected-read" });
    level = "ask";
    const pending = await executor.execute(read, undefined, "turn-one", undefined, context);
    expect(pending.output).toMatchObject({ kind: "connected-app-access" });
    expect((await approve(read, pending.approvalToken!)).state).toBe("complete");
    expect(dispatch).toHaveBeenCalledOnce();
    dispatch.mockClear();
    const stale = await executor.execute(read, undefined, "turn-one", undefined, context);
    const list = vi.mocked(service.listToolPermissions), original = list.getMockImplementation()!;
    list.mockImplementation(async (...args) => (await original(...args)).map(permission =>
      permission.toolId === "system.files" ? { ...permission, revision: (permission.revision ?? 0) + 1 } : permission));
    expect((await approve(read, stale.approvalToken!)).state).toBe("failed");
    expect(dispatch).not.toHaveBeenCalled();
    const pendingWrite = await executor.execute({ ...read, action: "write" }, undefined, "turn-one", undefined, context);
    expect((await approve({ ...read, action: "write" }, pendingWrite.approvalToken!)).state).toBe("failed");
    expect(dispatch).not.toHaveBeenCalled();
  });

  it("bounds Stop during review and retires a pending review token without dispatch", async () => {
    install({ review: async () => new Promise(() => undefined) }); const active = executor.execute(proposal, undefined, "stop-request");
    await vi.advanceTimersByTimeAsync(50); expect(executor.cancel(brainId, "stop-request")).toBe(1);
    expect(await active).toMatchObject({ state: "failed" }); expect(dispatch).not.toHaveBeenCalled();
    install(); const pending = await run(proposal, "pending-request"); executor.cancel(brainId, "pending-request");
    expect((await run({ ...proposal, approvalToken: pending.approvalToken })).state).toBe("approval-required"); expect(dispatch).not.toHaveBeenCalled();
  });

  it("rechecks policy and reviewer owner after the hold and before the effect", async () => {
    install({ review: async () => observedAllow });
    const pending = executor.execute(proposal); level = "off"; revision += 1;
    await vi.advanceTimersByTimeAsync(1_000); expect((await pending).state).toBe("failed"); expect(dispatch).not.toHaveBeenCalled();
    level = "full"; revision += 1;
    vi.mocked(service.authorizeInlineImagination).mockImplementation(async () => { ownerConfiguration.ownerRevision = "changed-after-intent"; });
    expect((await run()).state).toBe("failed"); expect(dispatch).not.toHaveBeenCalled();
  });

  it("does not review or replay an already committed authentic effect receipt", async () => {
    install(); const retained = { id: "stored-effect", toolId: proposal.toolId, action: proposal.action, state: "complete" as const,
      startedAt: "2026-10-13T10:00:00Z", output: { actual: "retained" } };
    service.recoverCompletedNativeEffect = vi.fn(async () => retained);
    const result = await executor.execute(proposal, undefined, "old-turn", undefined,
      { actionEventId: "old-event", chatTurnId: "old-turn", nativeActionId: "a".repeat(32) });
    expect(result).toBe(retained); expect(review).not.toHaveBeenCalled(); expect(service.listToolPermissions).not.toHaveBeenCalled(); expect(dispatch).not.toHaveBeenCalled();
  });

  it("binds approval to its exact trusted chat action rather than another same-args turn", async () => {
    install(); const firstContext = { actionEventId: "event-first", chatTurnId: "turn-first" };
    const first = executor.execute(proposal, undefined, "chat-first", undefined, firstContext);
    await vi.advanceTimersByTimeAsync(1_000); const original = await first;
    const secondContext = { actionEventId: "event-second", chatTurnId: "turn-second" };
    const second = executor.execute({ ...proposal, approvalToken: original.approvalToken }, undefined, "chat-second", undefined, secondContext);
    await vi.advanceTimersByTimeAsync(1_000); const current = await second;
    expect(current).toMatchObject({ state: "approval-required", actionReview: secondContext }); expect(dispatch).not.toHaveBeenCalled();
    expect((await executor.execute({ ...proposal, approvalToken: current.approvalToken }, undefined, "chat-second", undefined, secondContext)).state).toBe("complete");
    expect(review).toHaveBeenCalledTimes(2); expect(dispatch).toHaveBeenCalledOnce();
  });
});
