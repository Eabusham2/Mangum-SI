/** Directory-only approval/delegation fixtures; no engine, brain or authored code runs. */
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrainService, RuntimeJobManager } from "../src/main/brainService";
import type { DeviceInputResult } from "../src/main/deviceInput";
import { ToolExecutor, type CustomToolResolver, type ModelToolService } from "../src/main/toolExecutor";
import { ModelToolPublicationError } from "../src/main/modelToolService";
import type { PluginResolvedInvocation } from "../src/shared/plugins";
import type { ToolInvocation, ToolPermissionLevel } from "../src/shared/types";

const brainId = "creator-owner", at = "2026-11-18T00:00:00Z";
const body = { name: "Authored helper", description: "An inert fixture", source: "full SDK source text stays visible for human review" };
const create = (): ToolInvocation => ({ brainId, toolId: "studio.tools", action: "create", arguments: { definition: structuredClone(body) } });
const sha = (value: unknown) => createHash("sha256").update(JSON.stringify(value)).digest("hex");
function deferred<T>() { let resolve!: (value: T) => void; const promise = new Promise<T>(done => { resolve = done; }); return { promise, resolve }; }

describe("model tool creation uses exact explicit human approval", () => {
  let root: string, executor: ToolExecutor, service: BrainService, backend: ModelToolService;
  let policy: Map<string, { level: ToolPermissionLevel; revision: number }>;
  let changed: ((event: { brainId: string; toolId: string }) => void) | undefined;
  let catalogRevision: number;
  function setPermission(id: string, level: ToolPermissionLevel): void {
    policy.set(id, { level, revision: (policy.get(id)?.revision ?? 0) + 1 }); changed?.({ brainId, toolId: id });
  }
  function compose(resolver?: CustomToolResolver, externalExecute = vi.fn(async () => ({ ordinary: true }))) {
    const deviceInput = { execute: vi.fn(async (): Promise<DeviceInputResult> => ({ ok: false, state: "unavailable", action: "invalid",
      audit: { id: "inert-device", action: "invalid", state: "unavailable", platform: "linux", backend: "unavailable",
        startedAt: at, completedAt: at, durationMs: 0, request: {} } })) };
    const result = new ToolExecutor(service, {} as RuntimeJobManager, undefined, deviceInput, { hasTool: () => true, execute: externalExecute }, undefined, resolver);
    result.setModelToolService(backend);
    vi.spyOn(result as unknown as { audit(): Promise<void> }, "audit").mockResolvedValue(undefined);
    return result;
  }
  beforeEach(async () => {
    root = await mkdtemp(join(tmpdir(), "omni-tool-author-")); await mkdir(join(root, brainId)); catalogRevision = 1;
    policy = new Map([["studio.tools", { level: "full", revision: 1 }]]);
    service = { repository: { brainDirectory: () => join(root, brainId) },
      listToolPermissions: vi.fn(async () => [...policy].map(([toolId, row]) => ({ toolId, label: toolId, ...row, updatedAt: at }))),
      onToolPermissionChanged: (listener: typeof changed) => { changed = listener; },
      authorizeInlineImagination: vi.fn(async () => undefined), queueCompletedToolExecution: vi.fn(async () => undefined)
    } as unknown as BrainService;
    backend = { prepare: vi.fn(async (_owner, args, action = "create") => ({ action, definition: structuredClone(args), expectedCatalogRevision: catalogRevision })),
      execute: vi.fn(async (_owner, action, _args, _request, signal, guard) => { await guard(); signal.throwIfAborted(); return { action, added: true }; }) };
    executor = compose();
  });
  afterEach(async () => { executor.cancel(brainId); await rm(root, { recursive: true, force: true }); });

  it.each(["ask", "auto", "full"] as const)("requires human Add approval under %s before creating any tool", async level => {
    setPermission("studio.tools", level);
    const invocation = create(), pending = await executor.execute(invocation);
    expect(pending).toMatchObject({ state: "approval-required", output: { kind: "model-tool-addition", review: { definition: invocation.arguments } } });
    expect(backend.execute).not.toHaveBeenCalled();
    expect(await executor.execute({ ...invocation, approvalToken: pending.approvalToken })).toMatchObject({ state: "complete", output: { added: true } });
    expect(backend.execute).toHaveBeenCalledTimes(1);
    expect(await executor.execute({ ...invocation, approvalToken: pending.approvalToken })).toMatchObject({ state: "approval-required" });
    expect(backend.execute).toHaveBeenCalledTimes(1);
  });

  it("blocks Off, invalid operands and unknown actions before issuing an approval", async () => {
    setPermission("studio.tools", "off");
    expect(await executor.execute(create())).toMatchObject({ state: "failed", error: expect.stringContaining("disabled") });
    expect(backend.prepare).not.toHaveBeenCalled();
    setPermission("studio.tools", "full");
    expect(await executor.execute({ ...create(), action: "self-approve" })).toMatchObject({ state: "failed", error: expect.stringContaining("create, activate and list") });
    vi.mocked(backend.prepare).mockRejectedValueOnce(new Error("Invalid authored definition"));
    expect(await executor.execute(create())).toMatchObject({ state: "failed", error: "Invalid authored definition" });
    expect(backend.execute).not.toHaveBeenCalled();
  });

  it("leaves list governed by ordinary tool permission without requiring an Add review", async () => {
    expect(await executor.execute({ brainId, toolId: "studio.tools", action: "list", arguments: {} })).toMatchObject({ state: "complete" });
    expect(backend.prepare).not.toHaveBeenCalled();
    setPermission("studio.tools", "ask");
    expect(await executor.execute({ brainId, toolId: "studio.tools", action: "list", arguments: {} })).toMatchObject({ state: "approval-required" });
    expect(backend.execute).toHaveBeenCalledTimes(1);
  });

  it("binds approval to exact arguments, current policy and the current prepared activation snapshot", async () => {
    const invocation: ToolInvocation = { brainId, toolId: "studio.tools", action: "activate", arguments: { id: "saved", contentSha256: "a".repeat(64) } };
    const pending = await executor.execute(invocation);
    expect(pending.output).toMatchObject({ kind: "model-tool-activation" });
    catalogRevision++;
    expect(await executor.execute({ ...invocation, approvalToken: pending.approvalToken })).toMatchObject({ state: "approval-required" });
    expect(backend.execute).not.toHaveBeenCalled();
    const current = await executor.execute(invocation);
    setPermission("studio.tools", "off"); setPermission("studio.tools", "full");
    expect(await executor.execute({ ...invocation, approvalToken: current.approvalToken })).toMatchObject({ state: "approval-required" });
    const changedArgs = { ...invocation, arguments: { ...invocation.arguments, contentSha256: "b".repeat(64) }, approvalToken: current.approvalToken };
    expect(await executor.execute(changedArgs)).toMatchObject({ state: "approval-required" });
    expect(backend.execute).not.toHaveBeenCalled();
  });

  it("rechecks the prepared source snapshot inside publication, before any tool is added", async () => {
    const invocation = create(), pending = await executor.execute(invocation); let published = false;
    vi.mocked(backend.execute).mockImplementation(async (_owner, _action, _args, _request, _signal, guard) => {
      catalogRevision++; await guard(); published = true; return {};
    });
    expect(await executor.execute({ ...invocation, approvalToken: pending.approvalToken })).toMatchObject({ state: "failed", error: expect.stringContaining("changed before dispatch") });
    expect(published).toBe(false);
  });

  it("uses canonical review content without treating object key order as a changed proposal", async () => {
    vi.mocked(backend.prepare).mockResolvedValue({ source: "same immutable bytes", expectedCatalogRevision: 1 });
    const invocation = create(), pending = await executor.execute(invocation);
    vi.mocked(backend.prepare).mockResolvedValue({ expectedCatalogRevision: 1, source: "same immutable bytes" });
    expect(await executor.execute({ ...invocation, approvalToken: pending.approvalToken })).toMatchObject({ state: "complete" });
    expect(backend.execute).toHaveBeenCalledTimes(1);
  });

  it("does not accept another brain's or an expired addition approval", async () => {
    const invocation = create(), pending = await executor.execute(invocation);
    expect(await executor.execute({ ...invocation, brainId: "other-owner", approvalToken: pending.approvalToken })).toMatchObject({ state: "approval-required" });
    const current = await executor.execute(invocation), now = Date.now(), clock = vi.spyOn(Date, "now");
    try {
      clock.mockReturnValue(now + 61_000);
      expect(await executor.execute({ ...invocation, approvalToken: current.approvalToken })).toMatchObject({ state: "approval-required" });
    } finally { clock.mockRestore(); }
    expect(backend.execute).not.toHaveBeenCalled();
  });

  it("rechecks Off and Stop while inert preparation is awaiting, without publishing or returning approval", async () => {
    const started = deferred<void>(), continueReview = deferred<void>();
    vi.mocked(backend.prepare).mockImplementationOnce(async () => { started.resolve(); await continueReview.promise; return { source: "inert" }; });
    const pending = executor.execute(create(), undefined, "preparation-request");
    await started.promise; executor.cancel(brainId); continueReview.resolve();
    expect(await pending).toMatchObject({ state: "failed" }); expect(backend.execute).not.toHaveBeenCalled();
    vi.mocked(backend.prepare).mockImplementationOnce(async () => { setPermission("studio.tools", "off"); return { source: "inert" }; });
    expect(await executor.execute(create())).toMatchObject({ state: "failed" }); expect(backend.execute).not.toHaveBeenCalled();
  });

  it("cannot bypass explicit Add approval through a Full-authority plugin delegate", async () => {
    const outer: ToolInvocation = { brainId, toolId: "plugin.fixture.author", action: "run", arguments: {} };
    setPermission(outer.toolId, "full");
    const resolved: PluginResolvedInvocation = { pluginId: "fixture", pluginName: "Manual plugin", contentSha256: "a".repeat(64),
      catalogRevision: 1, instanceRevision: 1, outerToolId: outer.toolId, outerAction: outer.action, nested: create(),
      nestedArgumentsSha256: sha(create().arguments), capability: { toolId: "studio.tools", action: "create" } };
    executor = compose({ resolve: vi.fn(async () => structuredClone(resolved)) });
    const pending = await executor.execute(outer);
    expect(pending).toMatchObject({ state: "approval-required", output: { kind: "model-tool-addition",
      pluginReview: { kind: "plugin-nested-operation", outer: { toolId: outer.toolId }, resolved: { toolId: "studio.tools", action: "create" } } } });
    expect(backend.execute).not.toHaveBeenCalled();
    expect(await executor.execute({ ...outer, approvalToken: pending.approvalToken })).toMatchObject({ state: "complete" });
  });

  it("rejects a creator delegate whose dispatch brain differs from its reviewed owner", async () => {
    const outer: ToolInvocation = { brainId, toolId: "plugin.fixture.author", action: "run", arguments: {} };
    setPermission(outer.toolId, "full");
    const resolve = vi.fn(async () => ({ pluginId: "fixture", pluginName: "Faulty owner delegate", contentSha256: "a".repeat(64),
      catalogRevision: 1, instanceRevision: 1, outerToolId: outer.toolId, outerAction: outer.action,
      nested: { ...create(), brainId: "different-owner" }, nestedArgumentsSha256: sha(create().arguments), capability: { toolId: "studio.tools", action: "create" } }));
    executor = compose({ resolve });
    expect(await executor.execute(outer)).toMatchObject({ state: "failed", error: expect.stringContaining("same brain") });
    expect(backend.prepare).not.toHaveBeenCalled(); expect(backend.execute).not.toHaveBeenCalled();
  });

  it("retains actual partial publication receipts even if Stop follows the effect", async () => {
    const invocation = create(), pending = await executor.execute(invocation), output = { added: true, authorityPublished: false, state: "partial" };
    vi.mocked(backend.execute).mockImplementation(async () => {
      executor.cancel(brainId);
      throw Object.assign(Object.create(ModelToolPublicationError.prototype), { message: "Publication interrupted after registration", output });
    });
    expect(await executor.execute({ ...invocation, approvalToken: pending.approvalToken })).toMatchObject({ state: "failed", dispatchStarted: true, output });
  });

  it("does not add a creator-specific approval to ordinary manual plugin delegates", async () => {
    const outer: ToolInvocation = { brainId, toolId: "plugin.fixture.read", action: "read", arguments: {} };
    setPermission(outer.toolId, "full"); setPermission("fixture.external", "full");
    const nested: ToolInvocation = { brainId, toolId: "fixture.external", action: "read", arguments: {} };
    const resolve = vi.fn(async () => ({ pluginId: "fixture", pluginName: "Manual plugin", contentSha256: "a".repeat(64),
      catalogRevision: 1, instanceRevision: 1, outerToolId: outer.toolId, outerAction: outer.action, nested,
      nestedArgumentsSha256: sha({}), capability: { toolId: nested.toolId, action: nested.action } }));
    executor = compose({ resolve });
    expect(await executor.execute(outer)).toMatchObject({ state: "complete", output: { ordinary: true } });
    expect(backend.prepare).not.toHaveBeenCalled(); expect(backend.execute).not.toHaveBeenCalled();
  });
});
