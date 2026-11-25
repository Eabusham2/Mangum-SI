import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { BrainService, RuntimeJobManager } from "../src/main/brainService";
import { ToolExecutor, type PermissionDecision } from "../src/main/toolExecutor";
import type { ToolInvocation, ToolPermissionLevel } from "../src/shared/types";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function fixture(local: ToolPermissionLevel = "full") {
  const root = await mkdtemp(join(tmpdir(), "omni-inherited-policy-")); roots.push(root); await mkdir(join(root, "child"));
  const invocation: ToolInvocation = { brainId: "child", toolId: "brain.substrate", action: "apply", arguments: { planId: "fake", reviewSha256: "a".repeat(64) } };
  let inherited: PermissionDecision | undefined = { level: "full", revision: "parent:1" };
  const service = { repository: { brainDirectory: () => join(root, "child") },
    listToolPermissions: vi.fn(async () => [{ toolId: invocation.toolId, level: local, revision: 1, updatedAt: "2026-11-15T12:00:00Z" }]),
    authorizeInlineImagination: vi.fn(async () => undefined), queueCompletedToolExecution: vi.fn(async () => undefined)
  } as unknown as BrainService;
  const executor = new ToolExecutor(service, {} as RuntimeJobManager, undefined, { execute: vi.fn() });
  vi.spyOn(executor as unknown as { audit(): Promise<void> }, "audit").mockResolvedValue(undefined);
  const execute = vi.fn(async () => ({ state: "queued", syntheticOnly: true })); executor.setSparseSubstrateService({ execute });
  const ceiling = vi.fn(async () => inherited); executor.setToolPermissionCeiling(ceiling);
  return { executor, execute, invocation, ceiling, set: (value: PermissionDecision | undefined) => { inherited = value; } };
}

describe("live inherited tool permission ceiling (no engine, provider or tool effects)", () => {
  it("uses the current stricter parent permission and cannot reuse an approval after revocation", async () => {
    const f = await fixture(); f.set({ level: "ask", revision: "parent:1" });
    const waiting = await f.executor.execute(f.invocation);
    expect(waiting.state).toBe("approval-required"); expect(waiting.approvalToken).toBeTruthy(); expect(f.execute).not.toHaveBeenCalled();
    f.set({ level: "off", revision: "parent:2" });
    expect(await f.executor.execute({ ...f.invocation, approvalToken: waiting.approvalToken })).toMatchObject({ state: "failed" });
    expect(f.execute).not.toHaveBeenCalled();
  });
  it("does not widen a child's Off choice even if the inherited source is Full", async () => {
    const f = await fixture("off");
    expect(await f.executor.execute(f.invocation)).toMatchObject({ state: "failed" });
    expect(f.execute).not.toHaveBeenCalled();
  });
  it("requires a fresh approval when source authority changes without changing its level", async () => {
    const f = await fixture(); f.set({ level: "ask", revision: "parent:1" });
    const first = await f.executor.execute(f.invocation); f.set({ level: "ask", revision: "parent:2" });
    const second = await f.executor.execute({ ...f.invocation, approvalToken: first.approvalToken });
    expect(second.state).toBe("approval-required"); expect(second.approvalToken).not.toBe(first.approvalToken);
    expect(f.execute).not.toHaveBeenCalled();
  });
  it("rechecks inherited authority before dispatch and leaves child-owned tools on their normal permission path", async () => {
    const f = await fixture(); let reads = 0;
    f.ceiling.mockImplementation(async () => ++reads === 1 ? { level: "full", revision: "parent:1" } : { level: "off", revision: "parent:2" });
    expect(await f.executor.execute(f.invocation)).toMatchObject({ state: "failed" }); expect(f.execute).not.toHaveBeenCalled();
    const own = await fixture(); own.set(undefined);
    expect(await own.executor.execute(own.invocation)).toMatchObject({ state: "complete" }); expect(own.execute).toHaveBeenCalledOnce();
  });
});
