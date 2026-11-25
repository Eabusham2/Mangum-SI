import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { afterEach, describe, expect, it, vi } from "vitest";
import Ajv from "ajv";
import { ToolExecutor } from "../src/main/toolExecutor";
import { UtilityService } from "../src/main/utilityService";
import { IntegrationResources } from "../src/main/integrationResources";
import { BrainService, type RuntimeJobManager } from "../src/main/brainService";
import { DEFAULT_TOOL_PERMISSIONS } from "../src/main/brainRepository";
import { hostClockSnapshot } from "../src/main/hostClock";
import type { BrainDocument, ToolInvocation, ToolPermissionRecord } from "../src/shared/types";
import { declaredCalendarCapabilityPack } from "../src/main/calendarCapabilityPack";
import { declaredUtilityCapabilityPack } from "../src/main/utilityCapabilityPack";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function fixture(toolId: string) {
  const root = await mkdtemp(join(tmpdir(), "omni-everyday-tools-")); roots.push(root);
  const directory = join(root, "inert-owner"); await mkdir(directory);
  let permission: ToolPermissionRecord = { toolId, label: toolId, level: "ask", revision: 1, updatedAt: "2026-10-25T00:00:00Z" };
  const host = { repository: { brainDirectory: () => directory }, listToolPermissions: async () => [permission], authorizeInlineImagination: async () => undefined } as unknown as BrainService;
  const executor = new ToolExecutor(host, {} as RuntimeJobManager);
  vi.spyOn(executor as unknown as { audit(...args: unknown[]): Promise<void> }, "audit").mockResolvedValue(undefined);
  const utility = new UtilityService(); executor.setUtilityService(utility);
  const calls: Array<{ action: string; args: unknown }> = [];
  executor.setCalendarService({ execute: async (_brain, action, args, _request, signal, context) => {
    await context.assertCurrent(); signal.throwIfAborted(); calls.push({ action, args }); await context.assertCurrent();
    return { format: "omni-calendar", version: 1, action, observedAt: "2026-10-25T00:00:00Z", data: { synthetic: true }, untrustedTaskData: true };
  } }, new IntegrationResources({ admitTransfer: async () => ({ release: async () => undefined }) }));
  const invocation: ToolInvocation = { brainId: "inert-owner", toolId, action: "evaluate", arguments: { expression: "6 * 7" } };
  return { executor, utility, calls, invocation,
    permission(level: ToolPermissionRecord["level"]) { permission = { ...permission, level, revision: (permission.revision ?? 0) + 1 }; } };
}

describe("calendar/everyday native tool integration without a model or real account", () => {
  it("keeps calculator Off/Ask enforcement and feeds a genuine computed result to ordinary retention", async () => {
    const f = await fixture("utility.calculate"), evaluate = vi.spyOn(f.utility, "execute"), completed = vi.fn(async () => undefined);
    f.permission("off"); expect((await f.executor.execute(f.invocation)).state).toBe("failed"); expect(evaluate).not.toHaveBeenCalled();
    f.permission("ask"); const pending = await f.executor.execute(f.invocation); expect(pending.state).toBe("approval-required"); expect(evaluate).not.toHaveBeenCalled();
    const result = await f.executor.execute({ ...f.invocation, approvalToken: pending.approvalToken }, undefined, undefined, completed);
    expect(result).toMatchObject({ state: "complete", output: { format: "omni-utility-calculation", value: 42 } });
    expect(completed).toHaveBeenCalledExactlyOnceWith(result);
  });
  it("exact calendar approval binds the full requested event and a revoked grant blocks dispatch", async () => {
    const f = await fixture("integration.calendar");
    const invocation: ToolInvocation = { ...f.invocation, action: "create", arguments: { connectionId: "synthetic", expectedRevision: 1, calendarId: "primary",
      event: { title: "Synthetic event", start: "2030-01-01T10:00:00Z", end: "2030-01-01T11:00:00Z" } } };
    const pending = await f.executor.execute(invocation); expect(pending.state).toBe("approval-required"); expect(f.calls).toHaveLength(0);
    const changed = { ...invocation, approvalToken: pending.approvalToken, arguments: { ...invocation.arguments, calendarId: "another" } };
    const newReview = await f.executor.execute(changed); expect(newReview.state).toBe("approval-required"); expect(f.calls).toHaveLength(0);
    const result = await f.executor.execute({ ...changed, approvalToken: newReview.approvalToken });
    expect(result.state).toBe("complete"); expect(f.calls).toEqual([{ action: "create", args: changed.arguments }]);
    f.permission("off"); expect((await f.executor.execute(changed)).state).toBe("failed"); expect(f.calls).toHaveLength(1);
  });
  it("registers current date/time/location, reminders/stopwatch, all calendars and closed common-tool schemas", () => {
    const host = { externalToolSchemas: new Map() } as unknown as BrainService;
    const tools = BrainService.prototype.neuralToolSchemas.call(host, { toolPermissions: DEFAULT_TOOL_PERMISSIONS } as BrainDocument);
    const find = (id: string) => tools.find(row => row.id === id)!;
    for (const [id, actions] of Object.entries({ "system.time": ["now"], "system.location": ["current"],
      "studio.schedule": ["create", "pause", "resume", "cancel"], "studio.stopwatch": ["start", "status", "lap", "pause"],
      "integration.calendar": ["connections", "calendars", "events", "event", "create", "update", "delete"],
      "utility.calculate": ["evaluate"], "utility.convert": ["list", "units", "time", "duration"] }))
      expect(find(id)?.actions).toEqual(expect.arrayContaining(actions));
    const ajv = new Ajv();
    for (const pack of [declaredCalendarCapabilityPack(), declaredUtilityCapabilityPack()]) for (const row of pack.records) {
      expect(ajv.compile(find(row.toolId!).actionInputSchemas![row.action!]!)(row.arguments)).toBe(true);
      expect(pack.executedHostActions).toBe(false);
    }
    expect(ajv.compile(find("integration.calendar").actionInputSchemas!.create!)({ connectionId: "c", calendarId: "a", event: {} })).toBe(false);
    for (const id of ["integration.calendar", "utility.calculate", "utility.convert"]) expect(DEFAULT_TOOL_PERMISSIONS.find(row => row.toolId === id)?.level).toBe("ask");
  });
  it("reads date/time and IANA zone from an actual clock source without conflating monotonic duration", () => {
    const timestamp = Date.parse("2030-01-02T12:34:56.789Z");
    const result = hostClockSnapshot({ wallMs: () => timestamp, monotonicMs: () => 123.5, sessionId: "inert" }, "Asia/Tokyo");
    expect(result).toMatchObject({ epochMilliseconds: timestamp, utc: "2030-01-02T12:34:56.789Z", timeZone: "Asia/Tokyo", utcOffsetMinutes: 540, monotonicMilliseconds: 123.5 });
    expect(result.local).toContain("21:34:56");
  });
});
