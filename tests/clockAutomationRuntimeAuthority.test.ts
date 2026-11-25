/** Composition closures only: no brain, worker, host notification, timer or external effect. */
import { describe, expect, it, vi } from "vitest";
import { createClockRuntime } from "../src/main/clockRuntime";
import { createAutomationRuntime } from "../src/main/automationRuntime";
import type { ClockServiceOptions } from "../src/main/clockService";
import type { AutomationServiceOptions } from "../src/main/automationService";
import type { ToolPermissionRecord } from "../src/shared/types";
import type { ScheduledOccurrence } from "../src/shared/clock";

function fixture(toolId: string) {
  let permission: ToolPermissionRecord = { toolId, label: toolId, level: "full", revision: 11, updatedAt: "2026-10-20T12:00:00.000Z" };
  const forbidden = vi.fn(() => { throw new Error("This authority fixture must not open or run a brain or external action."); });
  const service = { listToolPermissions: async () => [permission], requireRuntimeAdmissionOpen: vi.fn(),
    queryNativeTurnStatus: forbidden, addInstanceRecoveryBoundary: vi.fn(), onInstanceLifecycle: vi.fn(),
    onToolPermissionChanged: vi.fn(), queueCompletedToolExecution: forbidden, loadInstance: forbidden,
    instanceLifecycle: { isLoaded: () => false, canRun: () => false } };
  const tools = { setClockService: vi.fn(), setAutomationService: vi.fn(), execute: forbidden, cancel: vi.fn(), cancelAndWait: vi.fn(), invalidateApproval: vi.fn() };
  return { repository: { root: "/inert-authority-fixture", get: forbidden, brainDirectory: forbidden }, service, tools, forbidden,
    actions: { isBusy: () => false, send: forbidden, on: vi.fn() }, isLearning: () => false, notify: forbidden,
    checkResources: forbidden, reserveWrite: forbidden, onError: forbidden,
    clock: { setAutomationDelegate: vi.fn() },
    setPermission: (patch: Partial<ToolPermissionRecord>) => { permission = { ...permission, ...patch }; } };
}

describe("monotonic clock and automation authority composition", () => {
  it("passes only the real saved occurrence as Main wake provenance", async () => {
    const f = fixture("studio.schedule"), send = vi.fn(async () => { throw new Error("Fixture stops before any native output"); });
    const runtime = createClockRuntime({ ...f, actions: { ...f.actions, send } } as unknown as Parameters<typeof createClockRuntime>[0]);
    try {
      const occurrence: ScheduledOccurrence = { id: "a".repeat(64), brainId: "brain-one", scheduleId: "saved-schedule", index: 0,
        turnId: `scheduled-${"a".repeat(64)}`, input: "Continue the saved task", inputSha256: "b".repeat(64), delivery: "wake",
        label: "Return", authorizationRevision: "c".repeat(64), scheduleRevision: 1, loadWhenDue: false,
        dueAt: "2030-01-01T00:00:00Z", createdAt: "2030-01-01T00:00:00Z", updatedAt: "2030-01-01T00:00:00Z",
        missedIntervals: 0, state: "pending", selfWaitId: "d".repeat(64) };
      const wake = (runtime as unknown as { options: ClockServiceOptions }).options.wake;
      await expect(wake(occurrence)).rejects.toThrow("Fixture stops");
      expect(send).toHaveBeenCalledWith(occurrence.brainId, occurrence.input, undefined, occurrence.turnId, undefined, undefined,
        undefined, undefined, { scheduleId: occurrence.scheduleId, occurrenceId: occurrence.id, selfWaitId: occurrence.selfWaitId });
      expect(f.forbidden).not.toHaveBeenCalled();
    } finally { runtime.stop(); }
  });
  it("does not revive a scheduled grant after same-millisecond Off/On changes", async () => {
    const f = fixture("studio.schedule");
    const runtime = createClockRuntime(f as unknown as Parameters<typeof createClockRuntime>[0]);
    try {
      const authority = (runtime as unknown as { options: ClockServiceOptions }).options.authority;
      const original = await authority("brain-one");
      f.setPermission({ level: "off", revision: 12 }); expect((await authority("brain-one")).enabled).toBe(false);
      f.setPermission({ level: "full", revision: 13 }); const restored = await authority("brain-one");
      expect(restored.enabled).toBe(true); expect(restored.revision).not.toBe(original.revision);
      expect(await authority("brain-one")).toEqual(restored);
      expect(f.forbidden).not.toHaveBeenCalled();
    } finally { runtime.stop(); }
  });
  it("does not revive independent action activation after the same-millisecond ABA", async () => {
    const f = fixture("studio.automation");
    const runtime = createAutomationRuntime(f as unknown as Parameters<typeof createAutomationRuntime>[0]);
    const authority = (runtime as unknown as { options: AutomationServiceOptions }).options.authority;
    const original = await authority("brain-one");
    f.setPermission({ level: "off", revision: 12 }); expect((await authority("brain-one")).enabled).toBe(false);
    f.setPermission({ level: "full", revision: 13 }); const restored = await authority("brain-one");
    expect(restored.enabled).toBe(true); expect(restored.revision).not.toBe(original.revision);
    expect(await authority("brain-one")).toEqual(restored);
    expect(f.forbidden).not.toHaveBeenCalled();
  });
});
