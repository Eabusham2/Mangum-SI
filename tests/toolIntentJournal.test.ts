import { randomUUID } from "node:crypto";
import { mkdir, mkdtemp, readFile, readdir, realpath, rm, symlink, unlink } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { persistAuthorizedToolIntent, nativeToolExecutionIdentity, nativeToolInvocationSha256,
  requireNoUnresolvedNativeToolIntent } from "../src/main/toolIntentJournal";
import { savedToolIntentFiles } from "../src/main/savedToolIntents";
import { ToolExecutor } from "../src/main/toolExecutor";
import type { BrainService, RuntimeJobManager } from "../src/main/brainService";
import type { ToolExecutionResult, ToolInvocation } from "../src/shared/types";
import { vi } from "vitest";

describe("durable pre-effect tool intent", () => {
  it("retains a trusted native claim and refuses an uncertain restart without raw user operands", async () => {
    const directory = await mkdtemp(join(tmpdir(), "omni-native-intent-")), owner = join(directory, "fixture");
    await mkdir(owner);
    try {
      const invocation = { brainId: "fixture", toolId: "web.fetch", action: "fetch", arguments: { url: "https://private-fixture.invalid" } };
      const nativeEffect = { format: "omni-main-native-tool-intent" as const, version: 1 as const,
        brainId: "fixture", chatTurnId: "original-turn", nativeActionId: "a".repeat(32), actionEventId: "original-event",
        invocationSha256: nativeToolInvocationSha256(invocation) };
      const executionId = randomUUID();
      const path = await persistAuthorizedToolIntent(owner, invocation, { id: executionId, requestId: "request", startedAt: new Date().toISOString(),
        permission: "auto", permissionRevision: "revision", nativeEffect });
      expect(path).toBe(join(await realpath(owner), "engine", "operational-tool-intents", `${executionId}.json`));
      const files = await savedToolIntentFiles(join(owner, "engine"));
      expect(files.size).toBe(2);
      const claim = JSON.parse(await readFile(files.get(`${nativeToolExecutionIdentity(nativeEffect)}.json`)!, "utf8"));
      expect(claim.nativeClaim).toMatchObject({ executionId, format: "omni-main-native-tool-intent-claim" });
      expect(await readFile(path, "utf8")).not.toContain("https://private-fixture.invalid");
      await expect(requireNoUnresolvedNativeToolIntent(owner, invocation, nativeEffect, async () => undefined)).rejects.toThrow("execution is uncertain");
      await expect(requireNoUnresolvedNativeToolIntent(owner, { ...invocation, arguments: { url: "https://changed.invalid" } }, nativeEffect,
        async () => undefined)).rejects.toThrow("changed its operands");
      await expect(requireNoUnresolvedNativeToolIntent(owner, invocation, { ...nativeEffect, chatTurnId: "another-turn" }, async () => undefined)).resolves.toBeUndefined();
      await unlink(path);
      await expect(savedToolIntentFiles(join(owner, "engine"))).rejects.toThrow("lost its exact original authorized intent");
    } finally { await rm(directory, { recursive: true, force: true }); }
  });

  it("claims a native action once across concurrent independently authorized attempts", async () => {
    const directory = await mkdtemp(join(tmpdir(), "omni-native-intent-race-")), owner = join(directory, "fixture");
    await mkdir(owner);
    try {
      const invocation = { brainId: "fixture", toolId: "web.fetch", action: "fetch", arguments: { url: "https://fixture.invalid" } };
      const nativeEffect = { format: "omni-main-native-tool-intent" as const, version: 1 as const,
        brainId: "fixture", chatTurnId: "same-turn", nativeActionId: "b".repeat(32), actionEventId: "event",
        invocationSha256: nativeToolInvocationSha256(invocation) };
      const results = await Promise.allSettled([1, 2].map(() => persistAuthorizedToolIntent(owner, invocation,
        { id: randomUUID(), requestId: "request", startedAt: new Date().toISOString(), permission: "auto", permissionRevision: "revision", nativeEffect })));
      expect(results.filter(result => result.status === "fulfilled")).toHaveLength(1);
      expect(results.filter(result => result.status === "rejected")).toHaveLength(1);
      expect((await savedToolIntentFiles(join(owner, "engine"))).size).toBe(3); // both attempts + one immutable claim
    } finally { await rm(directory, { recursive: true, force: true }); }
  });

  it("does not dispatch a native effect again after its outcome spool failed", async () => {
    const directory = await mkdtemp(join(tmpdir(), "omni-native-intent-dispatch-")), owner = join(directory, "fixture");
    await mkdir(owner);
    const service = {
      repository: { brainDirectory: () => owner },
      listToolPermissions: async () => [{ toolId: "web.fetch", level: "auto", updatedAt: "revision" }],
      recoverCompletedNativeEffect: async (invocation: ToolInvocation, source: { turnId: string; neuralActionId: string }) => {
        await requireNoUnresolvedNativeToolIntent(owner, invocation,
          { brainId: "fixture", chatTurnId: source.turnId, nativeActionId: source.neuralActionId }, async () => undefined);
        return undefined;
      },
      authorizeInlineImagination: vi.fn(async () => undefined),
      queueCompletedToolExecution: vi.fn(async () => { throw new Error("inert terminal spool failure"); })
    } as unknown as BrainService;
    const executor = new ToolExecutor(service, {} as RuntimeJobManager, undefined, { execute: vi.fn() });
    vi.spyOn(executor as unknown as { audit(): Promise<void> }, "audit").mockResolvedValue(undefined);
    const dispatch = vi.spyOn(executor as unknown as { dispatch(): Promise<unknown> }, "dispatch").mockResolvedValue({ inert: true });
    const invocation = { brainId: "fixture", toolId: "web.fetch", action: "fetch", arguments: { url: "https://fixture.invalid" } };
    const context = { chatTurnId: "turn", nativeActionId: "c".repeat(32), actionEventId: "event" };
    try {
      const first = await executor.execute(invocation, undefined, "request-1", undefined, context);
      expect(first.state).toBe("complete");
      expect(first.error).toContain("terminal spool failure");
      const retry = await executor.execute(invocation, undefined, "request-2", undefined, context);
      expect(retry).toMatchObject({ state: "failed", error: expect.stringContaining("execution is uncertain") });
      expect(dispatch).toHaveBeenCalledOnce();
      expect(retry.id).not.toBe(first.id); // attempt/audit ownership is not collapsed
    } finally { await rm(directory, { recursive: true, force: true }); }
  });

  it("can settle an original native inline dispatch from actual file custody after a reply is lost", async () => {
    const directory = await mkdtemp(join(tmpdir(), "omni-inline-lost-ack-")), owner = join(directory, "fixture");
    await mkdir(owner);
    let executionId = "";
    const context = { chatTurnId: "turn", nativeActionId: "c".repeat(32), actionEventId: "event" };
    const service = { repository: { brainDirectory: () => owner },
      listToolPermissions: async () => [{ toolId: "modality.imagine", level: "auto", updatedAt: "revision" }],
      authorizeInlineImagination: vi.fn(async (_invocation: ToolInvocation, id: string) => { executionId = id; }),
      recoverCompletedNativeEffect: vi.fn(async () => executionId ? ({ id: executionId, toolId: "modality.imagine", action: "generate",
        state: "complete", startedAt: new Date().toISOString(), finishedAt: new Date().toISOString(), dispatchStarted: true,
        output: { mediaUrl: "omni-media://original" }, recoveredEffectReceipt: { evidenceId: "f".repeat(64),
          originalBrainId: "fixture", originalActionEventId: context.actionEventId } }) : undefined),
      queueCompletedToolExecution: vi.fn(async () => undefined)
    } as unknown as BrainService;
    const executor = new ToolExecutor(service, {} as RuntimeJobManager, undefined, { execute: vi.fn() });
    vi.spyOn(executor as unknown as { audit(): Promise<void> }, "audit").mockResolvedValue(undefined);
    const dispatch = vi.spyOn(executor as unknown as { dispatch(): Promise<unknown> }, "dispatch").mockRejectedValue(new Error("original Worker reply lost"));
    const invocation = { brainId: "fixture", toolId: "modality.imagine", action: "generate",
      arguments: { modality: "image", chatTurnId: context.chatTurnId, neuralActionId: context.nativeActionId } };
    try {
      const execution = await executor.execute(invocation, undefined, "request", undefined, context);
      expect(execution).toMatchObject({ id: executionId, state: "complete", output: { mediaUrl: "omni-media://original" } });
      expect(dispatch).toHaveBeenCalledOnce();
      expect(service.recoverCompletedNativeEffect).toHaveBeenCalledTimes(2);
      expect(service.queueCompletedToolExecution).toHaveBeenCalledOnce();
    } finally { await rm(directory, { recursive: true, force: true }); }
  });

  it("writes a synced independent receipt without retaining raw argument values", async () => {
    const directory = await mkdtemp(join(tmpdir(), "omni-intent-fixture-"));
    try {
      const owner = join(directory, "fixture");
      await mkdir(owner);
      const path = await persistAuthorizedToolIntent(owner, {
        brainId: "fixture", toolId: "mcp.example", action: "call",
        arguments: { content: "actual-user-content", authorization: "host-secret" }
      }, { id: randomUUID(), requestId: "turn-fixture", startedAt: new Date().toISOString(), permission: "auto", permissionRevision: "revision" });
      const text = await readFile(path, "utf8");
      expect(text).not.toContain("actual-user-content");
      expect(text).not.toContain("host-secret");
      expect(JSON.parse(text)).toMatchObject({ state: "authorized-before-side-effects", requestId: "turn-fixture", rawArgumentValuesRetained: false });
      expect(JSON.parse(text).argumentSha256).toMatch(/^[a-f0-9]{64}$/);
    } finally { await rm(directory, { recursive: true, force: true }); }
  });

  it("rejects Off and redirected journal storage before a dispatch can begin", async () => {
    const directory = await mkdtemp(join(tmpdir(), "omni-intent-fixture-"));
    const outside = await mkdtemp(join(tmpdir(), "omni-intent-outside-"));
    const invocation = { brainId: "fixture", toolId: "web.fetch", action: "fetch", arguments: { url: "https://example.org" } };
    try {
      const owner = join(directory, "fixture");
      await mkdir(owner);
      await expect(persistAuthorizedToolIntent(owner, invocation, { id: randomUUID(), requestId: "fixture", startedAt: "now", permission: "off", permissionRevision: "rev" })).rejects.toThrow("Disabled");
      await expect(persistAuthorizedToolIntent(owner, { ...invocation, brainId: "another-brain" }, { id: randomUUID(), requestId: "fixture", startedAt: "now", permission: "full", permissionRevision: "rev" })).rejects.toThrow("brain owner");
      await expect(persistAuthorizedToolIntent(owner, invocation, { id: randomUUID(), requestId: "wrong\ncontrol", startedAt: "now", permission: "full", permissionRevision: "rev" })).rejects.toThrow("request ownership");
      await symlink(outside, join(owner, "engine"), process.platform === "win32" ? "junction" : "dir");
      await expect(persistAuthorizedToolIntent(owner, invocation, { id: randomUUID(), requestId: "fixture", startedAt: "now", permission: "full", permissionRevision: "rev" })).rejects.toThrow("real directory");
    } finally {
      await rm(directory, { recursive: true, force: true });
      await rm(outside, { recursive: true, force: true });
    }
  });

  it("method-fixture dispatch requires actual permission and an existing durable intent", async () => {
    const directory = await mkdtemp(join(tmpdir(), "omni-intent-method-"));
    const owner = join(directory, "fixture");
    await mkdir(owner);
    let level: "off" | "ask" | "auto" | "full" = "ask";
    const boundaries: string[] = [];
    const service = {
      repository: { brainDirectory: () => owner },
      listToolPermissions: async () => [{ toolId: "web.fetch", level, updatedAt: "revision" }],
      // Production calls this guard for every admitted tool. For ordinary
      // web.fetch it is a no-op, after the synced intent and fresh permissions.
      authorizeInlineImagination: vi.fn(async (invocation: ToolInvocation, executionId: string, requestId: string, intentPath: string) => {
        expect(invocation.toolId).toBe("web.fetch");
        expect(JSON.parse(await readFile(intentPath, "utf8"))).toMatchObject({
          id: executionId, requestId, state: "authorized-before-side-effects"
        });
        boundaries.push("authorized");
      }),
      queueCompletedToolExecution: vi.fn(async (_invocation: ToolInvocation, result: ToolExecutionResult) => {
        expect(result).toMatchObject({ state: "complete", dispatchStarted: true,
          output: { body: "fixture only; no request sent" } });
        boundaries.push("retained");
      })
    } as unknown as BrainService;
    const executor = new ToolExecutor(service, {} as RuntimeJobManager, undefined, { execute: vi.fn() });
    const audit = vi.spyOn(executor as unknown as { audit(): Promise<void> }, "audit").mockImplementation(async () => { boundaries.push("audited"); });
    const dispatch = vi.spyOn(executor as unknown as { dispatch(): Promise<unknown> }, "dispatch").mockImplementation(async () => {
      const receipts = await readdir(join(owner, "engine", "operational-tool-intents"));
      expect(receipts.length).toBeGreaterThan(0);
      expect(JSON.parse(await readFile(join(owner, "engine", "operational-tool-intents", receipts.at(-1)!), "utf8"))).toMatchObject({ brainId: "fixture", state: "authorized-before-side-effects" });
      boundaries.push("dispatched");
      return { body: "fixture only; no request sent" };
    });
    const invocation = { brainId: "fixture", toolId: "web.fetch", action: "fetch", arguments: { url: "https://example.org" } };
    try {
      const ask = await executor.execute(invocation, undefined, "turn-fixture");
      expect(ask.state).toBe("approval-required");
      expect(dispatch).not.toHaveBeenCalled();
      const approved = await executor.execute({ ...invocation, approvalToken: ask.approvalToken }, undefined, "turn-fixture");
      expect(approved.state).toBe("complete");
      expect(approved.error).toBeUndefined();
      expect(dispatch).toHaveBeenCalledOnce();
      expect(boundaries).toEqual(["authorized", "dispatched", "retained", "audited"]);
      level = "off";
      expect((await executor.execute(invocation)).state).toBe("failed");
      expect(dispatch).toHaveBeenCalledOnce();
      level = "full";
      expect((await executor.execute(invocation)).state).toBe("complete");
      expect(dispatch).toHaveBeenCalledTimes(2);
      level = "auto";
      expect((await executor.execute(invocation)).state).toBe("complete");
      expect(dispatch).toHaveBeenCalledTimes(3);
      expect(audit).toHaveBeenCalled();
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
});
