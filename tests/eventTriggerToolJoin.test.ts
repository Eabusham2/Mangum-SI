import Ajv from "ajv";
import { mkdtemp, mkdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ToolExecutor } from "../src/main/toolExecutor";
import { BrainService, type RuntimeJobManager } from "../src/main/brainService";
import { DEFAULT_TOOL_PERMISSIONS } from "../src/main/brainRepository";
import { declaredClockCapabilityPack } from "../src/main/clockCapabilityPack";
import { triggerScheduleActionSchemas } from "../src/shared/triggerToolSchemas";
import { validateTriggerWatchSpec, triggerConditionMatches } from "../src/shared/triggers";
import { triggerSourceLabel } from "../src/renderer/src/triggerPresentation";
import type { ToolInvocation, ToolPermissionRecord } from "../src/shared/types";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-app-list-tool-")); roots.push(root);
  const directory = join(root, "fixture-brain"); await mkdir(directory);
  let permission: ToolPermissionRecord = { toolId: "system.apps", label: "Running apps", level: "ask", revision: 1, updatedAt: "2030-01-02T00:00:00Z" };
  const service = { repository: { brainDirectory: () => directory }, listToolPermissions: async () => [permission],
    authorizeInlineImagination: async () => undefined } as unknown as BrainService;
  const executor = new ToolExecutor(service, {} as RuntimeJobManager);
  vi.spyOn(executor as unknown as { audit(...args: unknown[]): Promise<void> }, "audit").mockResolvedValue(undefined);
  const observed = { observedAt: "2030-01-02T00:00:00Z", scope: "running-processes", processResidentRequired: true,
    applications: [{ id: "42:start-one", pid: 42, name: "Synthetic app", path: "/fixture/app", startedAt: "2030-01-01T00:00:00Z" }] };
  const list = vi.fn(async (_brainId: string, signal: AbortSignal, current: () => Promise<void>) => {
    await current(); signal.throwIfAborted(); return observed;
  });
  executor.setSystemAppsService({ list });
  const invocation: ToolInvocation = { brainId: "fixture-brain", toolId: "system.apps", action: "list", arguments: {} };
  return { executor, invocation, list, observed,
    permission(level: ToolPermissionRecord["level"]) { permission = { ...permission, level, revision: (permission.revision ?? 0) + 1 }; } };
}

describe("event-trigger model and current-permission tool joins, no brains/providers", () => {
  it("keeps process metadata Off/Ask/one-use approval boundaries without shell or screen access", async () => {
    const f = await fixture();
    f.permission("off"); expect((await f.executor.execute(f.invocation)).state).toBe("failed"); expect(f.list).not.toHaveBeenCalled();
    f.permission("ask"); const approval = await f.executor.execute(f.invocation);
    expect(approval.state).toBe("approval-required"); expect(f.list).not.toHaveBeenCalled();
    const request = { ...f.invocation, approvalToken: approval.approvalToken };
    await expect(f.executor.execute(request)).resolves.toMatchObject({ state: "complete", output: f.observed });
    expect(f.list).toHaveBeenCalledOnce();
    expect((await f.executor.execute(request)).state).toBe("approval-required");
    expect(DEFAULT_TOOL_PERMISSIONS.find(row => row.toolId === "system.apps")?.level).toBe("ask");
  });

  it("rechecks access after reading metadata and rejects commands/window operands", async () => {
    const f = await fixture(); f.permission("auto");
    f.list.mockImplementationOnce(async () => { f.permission("off"); return f.observed; });
    const revoked = await f.executor.execute(f.invocation);
    expect(revoked.state).toBe("failed"); expect(revoked.output).toBeUndefined();
    expect(JSON.stringify(revoked)).not.toContain("Synthetic app");
    f.permission("auto");
    for (const invocation of [{ ...f.invocation, action: "open" }, { ...f.invocation, arguments: { command: "not-a-process-list" } },
      { ...f.invocation, arguments: { windows: true } }]) {
      const result = await f.executor.execute(invocation);
      expect(result.state).toBe("failed"); expect(result.error).toMatch(/read-only list with no arguments/);
    }
    expect(f.list).toHaveBeenCalledOnce();
  });

  it("uses full shared nested source schemas in the live registry and declared lessons", async () => {
    const inputs = triggerScheduleActionSchemas();
    const service = { listToolPermissions: vi.fn(async () => [{ toolId: "studio.schedule", label: "Schedules", level: "off" as const, updatedAt: "2030-01-01T00:00:00Z" }]),
      externalToolSchemas: new Map(), engine: { request() { throw new Error("no neural request"); } } };
    const descriptions = await BrainService.prototype.describeTools.call(service as unknown as BrainService, "brain");
    expect(descriptions.tools[0]?.actions).toEqual(expect.arrayContaining(["watch", "watch-update", "watch-sources"]));
    expect(descriptions.tools[0]?.actionInputSchemas?.watch).toEqual(inputs.watch);
    const pack = declaredClockCapabilityPack();
    expect(pack.schemas.find(row => row.id === "studio.schedule")?.actionInputSchemas.watch).toEqual(inputs.watch);
    for (const row of pack.records.filter(row => row.toolId === "studio.schedule" && row.action === "watch"))
      expect(() => validateTriggerWatchSpec(row.arguments.trigger)).not.toThrow();
    expect(pack.schemas.some(row => row.id === "system.apps" && row.actions.includes("list"))).toBe(true);
  });

  it("rejects malformed nested specs and validates MCP text decoding, item paths and cursor shape", () => {
    const validate = new Ajv({ strict: false }).compile(triggerScheduleActionSchemas().watch!);
    const source = { kind: "tool", toolId: "configured:reader", action: "call", arguments: {}, everyMs: 5000,
      resultPath: ["content", 0, "text"], parseJson: true, itemsPath: ["workflow_runs"], idPath: ["id"],
      cursor: { inputPath: ["cursor"], outputPath: ["nextCursor"] } };
    const valid = { label: "Workflow", trigger: { version: 1, source, condition: { all: [
      { path: ["status"], operator: "eq", value: "completed" }, { not: { path: ["conclusion"], operator: "eq", value: "success" } }
    ] }, mode: "change", fireInitially: false }, delivery: "wake", task: "Review the event" };
    expect(validate(valid)).toBe(true);
    const spec = validateTriggerWatchSpec(valid.trigger);
    expect(spec.source).toMatchObject({ kind: "tool", retrySafe: false });
    for (const retrySafe of [true, false]) {
      const input = { ...valid, trigger: { ...valid.trigger, source: { ...source, retrySafe } } };
      expect(validate(input)).toBe(true);
      expect(validateTriggerWatchSpec(input.trigger).source).toMatchObject({ kind: "tool", retrySafe });
    }
    expect(triggerConditionMatches(spec.condition, { status: "completed", conclusion: "failure" })).toBe(true);
    for (const changed of [{ source: { ...source, everyMs: 0 } }, { source: { ...source, idPath: ["__proto__"] } },
      { source: { kind: "app", everyMs: 10, match: {} } }, { condition: { all: [] } }, { source: { ...source, parseJson: "true" } },
      { source: { ...source, retrySafe: "true" } },
      { source: { ...source, cursor: { inputPath: [], outputPath: ["nextCursor"] } } }])
      expect(validate({ ...valid, trigger: { ...valid.trigger, ...changed } })).toBe(false);
    expect(() => validateTriggerWatchSpec({ ...valid.trigger, source: { ...source, retrySafe: "true" } })).toThrow(/retry safety/i);
    expect(validate({ ...valid, trigger: { ...valid.trigger, source: { ...source,
      cursor: { inputPath: ["cursor"], outputPath: [] } }, condition: { path: [], operator: "exists" } } })).toBe(true);
    expect(validate({ label: "Wrong flat shape", source, delivery: "wake" })).toBe(false);
  });

  it("presents the existing schedule source without leaking internal event keys into its label", () => {
    expect(triggerSourceLabel({ kind: "event", topic: "build.finished" })).toBe("Topic: build.finished");
    expect(triggerSourceLabel({ kind: "tool", toolId: "custom:source", action: "read", arguments: {}, everyMs: 5 })).toBe("custom:source · read");
    expect(triggerSourceLabel({ kind: "app", event: "closed", everyMs: 5, match: { name: "Editor" } })).toBe("App closed: Editor");
  });
});
