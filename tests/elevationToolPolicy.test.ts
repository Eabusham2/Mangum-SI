import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { createHash } from "node:crypto";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DEFAULT_TOOL_PERMISSIONS } from "../src/main/brainRepository";
import type { BrainService, RuntimeJobManager } from "../src/main/brainService";
import { ElevationOperationError, type SystemElevationService } from "../src/main/elevationService";
import { ToolExecutor, type CustomToolResolver } from "../src/main/toolExecutor";
import type { ElevationReceipt } from "../src/shared/elevation";
import type { PluginResolvedInvocation } from "../src/shared/plugins";
import type { ToolInvocation, ToolPermissionLevel } from "../src/shared/types";

// Directory-only policy/process fixtures. No BrainRepository.create, engine, model or real shell.
describe("dedicated administrator access composes with current tool authority", () => {
  const brainId = "elevation-policy-fixture";
  let root: string, executor: ToolExecutor, service: BrainService;
  let permissions: Map<string, { level: ToolPermissionLevel; revision: number }>;
  let changed: ((event: { brainId: string; toolId: string }) => void) | undefined;
  let elevation: Pick<SystemElevationService, "execute" | "capabilities">;
  const invocation = (): ToolInvocation => ({ brainId, toolId: "system.shell", action: "run", arguments: { command: "never executed", cwd: "/tmp", elevated: true } });
  const receipt = (): ElevationReceipt => ({ format: "omni.elevation.receipt", version: 1, requestId: "inert", requestSha256: "a".repeat(64),
    commandSha256: "b".repeat(64), platform: "linux", adapter: "linux-polkit", state: "complete", startedAt: "2026-10-20T00:00:00Z", finishedAt: "2026-10-20T00:00:01Z",
    helperLaunched: true, elevatedActionStarted: true, actionMayHaveOccurred: true, retrySafe: false, stopGuaranteed: false, outputMode: "separate-text", stdout: "inert", stderr: "", truncated: false, exitCode: 0 });
  function policy(toolId: string, level: ToolPermissionLevel): void {
    permissions.set(toolId, { level, revision: (permissions.get(toolId)?.revision ?? 0) + 1 });
    changed?.({ brainId, toolId });
  }
  function compose(customTools?: CustomToolResolver): ToolExecutor {
    const result = new ToolExecutor(service, {} as RuntimeJobManager, undefined, { execute: vi.fn() }, undefined, undefined, customTools);
    result.setElevationService(elevation);
    vi.spyOn(result as unknown as { audit(): Promise<void> }, "audit").mockResolvedValue(undefined);
    return result;
  }
  beforeEach(async () => {
    root = await mkdtemp(join(tmpdir(), "omni-admin-policy-fixture-")); await mkdir(join(root, brainId));
    permissions = new Map([["system.shell", { level: "full", revision: 1 }], ["system.elevation", { level: "off", revision: 1 }]]);
    service = { repository: { brainDirectory: () => join(root, brainId) },
      listToolPermissions: vi.fn(async () => [...permissions].map(([toolId, row]) => ({ toolId, label: toolId, ...row, updatedAt: "2026-10-20T00:00:00Z" }))),
      onToolPermissionChanged: (listener: typeof changed) => { changed = listener; },
      authorizeInlineImagination: vi.fn(async () => undefined), queueCompletedToolExecution: vi.fn(async () => undefined)
    } as unknown as BrainService;
    elevation = { capabilities: vi.fn(async () => ({ platform: "linux", adapter: "linux-polkit" as const, available: true,
      authorization: "os-consent-required" as const, permissionToolId: "system.elevation" as const, detail: "Inert adapter only." })),
      execute: vi.fn(async (_request, _signal, guard) => { await guard(); return receipt(); }) };
    executor = compose();
  });
  afterEach(async () => { executor.cancel(brainId); await rm(root, { recursive: true, force: true }); });

  it("adds an Off-default permission-only row without granting administrator authority to the shell", async () => {
    expect(DEFAULT_TOOL_PERMISSIONS.find(row => row.toolId === "system.elevation")).toMatchObject({ level: "off", label: "Administrator access" });
    const result = await executor.execute(invocation());
    expect(result).toMatchObject({ state: "failed", error: expect.stringContaining("Administrator access is Off") });
    expect(elevation.execute).not.toHaveBeenCalled();
  });

  it.each(["ask", "auto"] as const)("%s elevation needs one exact app approval even with Full shell", async level => {
    policy("system.elevation", level);
    const pending = await executor.execute(invocation(), undefined, "exact-elevated");
    expect(pending).toMatchObject({ state: "approval-required", output: { kind: "administrator-access", osConsentRequired: true,
      permissionSources: expect.arrayContaining([{ toolId: "system.elevation", level }]) } });
    expect(elevation.execute).not.toHaveBeenCalled();
    const result = await executor.execute({ ...invocation(), approvalToken: pending.approvalToken }, undefined, "exact-elevated");
    expect(result).toMatchObject({ state: "complete", output: { state: "complete" } }); expect(elevation.execute).toHaveBeenCalledOnce();
  });

  it("Always only skips the additional app approval; it still uses the OS-consent adapter", async () => {
    policy("system.elevation", "full");
    expect(await executor.execute(invocation())).toMatchObject({ state: "complete" });
    expect(elevation.execute).toHaveBeenCalledOnce();
    policy("system.shell", "ask");
    expect(await executor.execute(invocation())).toMatchObject({ state: "approval-required" });
    expect(elevation.execute).toHaveBeenCalledOnce();
  });

  it("does not let administrator authority override disabled shell access", async () => {
    policy("system.elevation", "full"); policy("system.shell", "off");
    expect(await executor.execute(invocation())).toMatchObject({ state: "failed", error: expect.stringContaining("disabled") });
    expect(elevation.execute).not.toHaveBeenCalled();
  });

  it("invalidates exact approval on an elevation revision and on substituted command data", async () => {
    policy("system.elevation", "ask");
    const pending = await executor.execute(invocation());
    const changedCommand = { ...invocation(), arguments: { ...invocation().arguments, command: "different inert text" }, approvalToken: pending.approvalToken };
    expect(await executor.execute(changedCommand)).toMatchObject({ state: "approval-required" });
    policy("system.elevation", "off"); policy("system.elevation", "ask");
    expect(await executor.execute({ ...invocation(), approvalToken: pending.approvalToken })).toMatchObject({ state: "approval-required" });
    expect(elevation.execute).not.toHaveBeenCalled();
  });

  it("rechecks elevation authority inside the awaited adapter before its first effect", async () => {
    policy("system.elevation", "full"); let effect = false;
    vi.mocked(elevation.execute).mockImplementation(async (_request, _signal, guard) => { policy("system.elevation", "off"); await guard(); effect = true; return receipt(); });
    expect(await executor.execute(invocation())).toMatchObject({ state: "failed" }); expect(effect).toBe(false);
  });

  it("preserves an uncertain Stop receipt instead of replacing it with a generic cancellation", async () => {
    policy("system.elevation", "full");
    vi.mocked(elevation.execute).mockImplementation(async (_request, _signal) => {
      executor.cancel(brainId);
      throw new ElevationOperationError("The elevated action may still be running.", { ...receipt(), state: "uncertain", error: "The elevated action may still be running." });
    });
    expect(await executor.execute(invocation())).toMatchObject({ state: "failed", dispatchStarted: true,
      error: "The elevated action may still be running.", output: { state: "uncertain", actionMayHaveOccurred: true, retrySafe: false } });
  });

  it("keeps ordinary current-user run unchanged and rejects a string elevation flag", async () => {
    const shell = vi.spyOn(executor as unknown as { shell(...args: unknown[]): Promise<unknown> }, "shell").mockResolvedValue({ exitCode: 0, stdout: "inert ordinary", stderr: "" });
    const ordinary = invocation(); delete ordinary.arguments.elevated;
    expect(await executor.execute(ordinary)).toMatchObject({ state: "complete", output: { stdout: "inert ordinary" } });
    expect(shell).toHaveBeenCalledOnce(); expect(elevation.execute).not.toHaveBeenCalled();
    expect(await executor.execute({ ...ordinary, arguments: { ...ordinary.arguments, elevated: "true" } })).toMatchObject({ state: "failed", error: expect.stringContaining("must be a boolean") });
    expect(shell).toHaveBeenCalledOnce();
  });

  it("capability inspection is read-only and does not require the administrator grant", async () => {
    expect(await executor.execute({ brainId, toolId: "system.shell", action: "capabilities", arguments: {} })).toMatchObject({ state: "complete", output: { available: true, authorization: "os-consent-required" } });
    expect(elevation.execute).not.toHaveBeenCalled();
  });

  it("a custom tool still requires outer, nested shell AND elevation policies", async () => {
    permissions.set("plugin.fixture.admin", { level: "full", revision: 1 }); policy("system.elevation", "ask");
    const nested = invocation();
    const resolved = { pluginId: "fixture", pluginName: "Fixture", contentSha256: "a".repeat(64), catalogRevision: 1, instanceRevision: 1,
      nested, nestedArgumentsSha256: createHash("sha256").update(JSON.stringify(nested.arguments)).digest("hex"), capability: { toolId: nested.toolId, action: nested.action } } as unknown as PluginResolvedInvocation;
    executor = compose({ resolve: vi.fn(async () => resolved) });
    const outer: ToolInvocation = { brainId, toolId: "plugin.fixture.admin", action: "run", arguments: {} };
    const pending = await executor.execute(outer);
    expect(pending).toMatchObject({ state: "approval-required", output: { kind: "plugin-nested-operation",
      permissionSources: expect.arrayContaining([{ toolId: "system.elevation", level: "ask", inherited: true }]) } });
    policy("system.elevation", "off");
    expect(await executor.execute({ ...outer, approvalToken: pending.approvalToken })).toMatchObject({ state: "failed", error: expect.stringContaining("Administrator access is Off") });
    expect(elevation.execute).not.toHaveBeenCalled();
  });
});
