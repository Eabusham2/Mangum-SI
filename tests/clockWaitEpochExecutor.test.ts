/** Tool permission/delegation race fixtures only; no native brain or provider. */
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { BrainService, RuntimeJobManager } from "../src/main/brainService";
import { ToolExecutor, type CustomToolResolver } from "../src/main/toolExecutor";
import type { PluginResolvedInvocation } from "../src/shared/plugins";
import type { ToolInvocation, ToolPermissionLevel, ToolPermissionRecord } from "../src/shared/types";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
function deferred() { let resolve!: () => void; const promise = new Promise<void>(done => { resolve = done; }); return { promise, resolve }; }
const owner = "wait-owner", at = "2026-11-18T00:00:00Z";
const invocation: ToolInvocation = { brainId: owner, toolId: "studio.schedule", action: "self-pause", arguments: { delayMs: 1000, task: "Continue the same task" } };

async function fixture(level: ToolPermissionLevel = "full", resolver?: CustomToolResolver) {
  const root = await mkdtemp(join(tmpdir(), "omni-wait-epoch-")); roots.push(root);
  const directory = join(root, owner); await mkdir(directory);
  const permissions: ToolPermissionRecord[] = ["studio.schedule", "plugin.fixture.wait"].map(toolId => ({ toolId, label: toolId, level, revision: 1, updatedAt: at }));
  const listPermissions = vi.fn(async () => permissions);
  const service = { repository: { brainDirectory: () => directory }, listToolPermissions: listPermissions,
    authorizeInlineImagination: vi.fn(async () => undefined), queueCompletedToolExecution: vi.fn(async () => undefined) } as unknown as BrainService;
  const executor = new ToolExecutor(service, {} as RuntimeJobManager, undefined, undefined, undefined, undefined, resolver);
  vi.spyOn(executor as unknown as { audit(): Promise<void> }, "audit").mockResolvedValue(undefined);
  let epoch = 0;
  const clock = { getSelfWaitEpoch: vi.fn((brainId: string) => { expect(brainId).toBe(owner); return epoch; }),
    execute: vi.fn(async (...args: unknown[]) => ({ capturedEpoch: (args[6] as { selfWaitEpoch?: number }).selfWaitEpoch })) };
  Object.assign(executor, { clockService: clock });
  return { executor, clock, listPermissions, permissions, interrupt: () => { epoch += 1; } };
}

describe("Clock wait epoch capture before ToolExecutor awaits", () => {
  it("keeps the original owner epoch across delayed permission and ignores a model-supplied epoch", async () => {
    const f = await fixture(), permission = deferred();
    f.listPermissions.mockImplementationOnce(async () => { await permission.promise; return f.permissions; });
    const actualInvocation = { ...invocation, arguments: { ...invocation.arguments, selfWaitEpoch: 999 } };
    const pending = f.executor.execute(actualInvocation, undefined, "older-wait-tool", undefined, { actionEventId: "older-action", chatTurnId: "older-turn" });
    // execute has already suspended at its first await; capture must precede it.
    expect(f.clock.getSelfWaitEpoch).toHaveBeenCalledExactlyOnceWith(owner);
    f.interrupt(); permission.resolve();
    expect(await pending).toMatchObject({ state: "complete", output: { capturedEpoch: 0 } });
    expect(f.clock.execute.mock.calls[0]?.[6]).toEqual({ chatTurnId: "older-turn", selfWaitEpoch: 0 });
    expect(f.clock.getSelfWaitEpoch).toHaveBeenCalledTimes(1);
  });

  it("carries the outer owner's original epoch through an awaited plugin delegate", async () => {
    const gate = deferred(); let first = true;
    const outer: ToolInvocation = { brainId: owner, toolId: "plugin.fixture.wait", action: "run", arguments: {} };
    const resolved: PluginResolvedInvocation = { pluginId: "fixture", pluginName: "Inert wait delegate", contentSha256: "a".repeat(64),
      catalogRevision: 1, instanceRevision: 1, outerToolId: outer.toolId, outerAction: outer.action, nested: invocation,
      nestedArgumentsSha256: createHash("sha256").update(JSON.stringify(invocation.arguments)).digest("hex"),
      capability: { toolId: invocation.toolId, action: invocation.action } };
    const resolve = vi.fn(async () => { if (first) { first = false; await gate.promise; } return structuredClone(resolved); });
    const f = await fixture("full", { resolve });
    const pending = f.executor.execute(outer, undefined, "older-plugin-wait", undefined, { actionEventId: "outer-action", chatTurnId: "outer-turn" });
    expect(f.clock.getSelfWaitEpoch).toHaveBeenCalledExactlyOnceWith(owner);
    await vi.waitFor(() => expect(resolve).toHaveBeenCalledTimes(1));
    f.interrupt(); gate.resolve();
    expect(await pending).toMatchObject({ state: "complete", output: { capturedEpoch: 0 } });
    expect(f.clock.execute.mock.calls[0]?.slice(0, 3)).toEqual([owner, "studio.schedule", "self-pause"]);
    expect(f.clock.execute.mock.calls[0]?.[6]).toEqual({ chatTurnId: "outer-turn", selfWaitEpoch: 0 });
    expect(f.clock.getSelfWaitEpoch).toHaveBeenCalledTimes(1);
  });

  it("captures the new epoch for a fresh explicit approval invocation after interruption", async () => {
    const f = await fixture("ask");
    const pending = await f.executor.execute(invocation);
    expect(pending.state).toBe("approval-required"); expect(f.clock.execute).not.toHaveBeenCalled();
    f.interrupt();
    const approved = await f.executor.execute({ ...invocation, approvalToken: pending.approvalToken });
    expect(approved).toMatchObject({ state: "complete", output: { capturedEpoch: 1 } });
    expect(f.clock.execute.mock.calls[0]?.[6]).toEqual({ selfWaitEpoch: 1 });
    expect(f.clock.getSelfWaitEpoch).toHaveBeenCalledTimes(2);
  });
});
