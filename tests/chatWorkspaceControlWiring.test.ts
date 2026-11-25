import { readFileSync } from "node:fs";
import { describe, expect, it, vi } from "vitest";
import { BrainService, type RuntimeJobManager } from "../src/main/brainService";
import { ToolExecutor } from "../src/main/toolExecutor";
import { DEFAULT_TOOL_PERMISSIONS } from "../src/main/brainRepository";
import type { ChatWorkspaceControlService } from "../src/main/chatWorkspaceControlService";
import { chatWorkspaceToolSchemas } from "../src/shared/chatWorkspaceControls";
import { declaredWorkspaceControlCapabilityPack } from "../src/main/workspaceControlCapabilityPack";
import type { OmniApi } from "../src/shared/types";
import { IPC } from "../src/shared/ipc";

const bridge = vi.hoisted(() => ({ expose: vi.fn(), invoke: vi.fn(), on: vi.fn(), off: vi.fn() }));
vi.mock("electron", () => ({ contextBridge: { exposeInMainWorld: bridge.expose },
  ipcRenderer: { invoke: bridge.invoke, on: bridge.on, removeListener: bridge.off }, webUtils: { getPathForFile: vi.fn() } }));
import "../src/preload/index";

describe("RAM/context and whole-merge production wiring (inert)", () => {
  it("advertises only the approved action families with normal default permission and exact nested schemas", () => {
    const schemas = BrainService.prototype.neuralToolSchemas.call({ externalToolSchemas: new Map() } as unknown as BrainService,
      { toolPermissions: DEFAULT_TOOL_PERMISSIONS } as never);
    const declared = chatWorkspaceToolSchemas();
    expect(schemas.find(value => value.id === "studio.resources")).toMatchObject({ grant: "ask", actions: Object.keys(declared["studio.resources"]!), actionInputSchemas: declared["studio.resources"] });
    expect(schemas.find(value => value.id === "studio.merge")).toMatchObject({ grant: "ask", actions: ["parents", "prepare", "status"], actionInputSchemas: declared["studio.merge"] });
    expect(Object.keys(declared["studio.merge"]!)).not.toEqual(expect.arrayContaining(["confirm", "delete", "duplicate", "export", "import"]));
    const pack = declaredWorkspaceControlCapabilityPack();
    expect(pack).toMatchObject({ id: "chat-ram-context-whole-merge-1", executedHostActions: false });
    for (const [tool, actions] of Object.entries(declared)) for (const action of Object.keys(actions)) {
      expect(pack.records.some(record => record.toolId === tool && record.action === action)).toBe(true);
    }
  });

  it("uses actual ToolExecutor dispatch with live host authority, not a local settings bypass", async () => {
    const execute = vi.fn(async () => ({ state: "queued" }));
    const executor = new ToolExecutor({} as BrainService, {} as RuntimeJobManager);
    executor.setWorkspaceControls({ execute } as unknown as ChatWorkspaceControlService);
    const signal = new AbortController().signal, authority = { revision: "permission-revision", signal, assertCurrent: vi.fn(async () => undefined) };
    const dispatch = executor as unknown as { dispatch(...args: unknown[]): Promise<unknown> };
    expect(await dispatch.dispatch({ brainId: "one", toolId: "studio.resources", action: "inspect", arguments: {} }, signal,
      "request", undefined, "ask", "policy", undefined, "turn", undefined, authority.assertCurrent, authority)).toEqual({ state: "queued" });
    expect(execute).toHaveBeenCalledExactlyOnceWith("studio.resources", "one", "inspect", {}, signal, authority);
    await expect(dispatch.dispatch({ brainId: "one", toolId: "studio.merge", action: "prepare", arguments: {} }, signal)).rejects.toThrow("Permissioned");
  });

  it("exposes only trusted-renderer review/confirmation/status routes with exact owner and operation ids", async () => {
    const controls = (bridge.expose.mock.calls.find(([name]) => name === "omni")![1] as OmniApi).brain.workspaceControls!;
    const request = { operationId: "bound-operation" } as import("../src/shared/fullMerge").FullMergeStartRequest;
    await controls.resourceStatus("owner", "settings-operation"); await controls.mergeReview("owner", "review");
    await controls.confirmMerge("owner", "review", request); await controls.mergeStatus("owner", "review");
    expect(bridge.invoke.mock.calls).toEqual(expect.arrayContaining([
      [IPC.brain.chatResourceStatus, "owner", "settings-operation"], [IPC.brain.chatMergeReview, "owner", "review"],
      [IPC.brain.chatMergeConfirm, "owner", "review", request], [IPC.brain.chatMergeStatus, "owner", "review"]
    ]));
    const source = readFileSync("src/main/ipc.ts", "utf8");
    expect(source).toContain("dependencies.requireTrustedSender(event); return listener(event, ...args)");
    expect(source).toContain("handle(IPC.brain.chatMergeConfirm");
  });

  it("checks current config inside the real writer and merge source identities inside the real all-parent freeze", () => {
    const source = readFileSync("src/main/brainService.ts", "utf8");
    const update = source.slice(source.indexOf("async updateConfig("), source.indexOf("async setOnlineLearning("));
    expect(update.indexOf("withBrainWrite")).toBeLessThan(update.indexOf("assertResourceConfiguration(current.config, guard)"));
    expect(update).toContain("config.contextWindowTokens < native.minimumContextTokens");
    expect(update).toContain("if (runtimeLoaded) await this.engine.request");
    expect(update).toContain("}, guard?.signal)");
    const freeze = source.slice(source.indexOf("withParentsFrozen: async"), source.indexOf("sealParent: async"));
    expect(freeze.indexOf("fullMergeReviewGuard.getStore()?.()")).toBeLessThan(freeze.indexOf("await this.unloadInstance(id)"));
    expect(freeze.indexOf("withBrainWrite")).toBeLessThan(freeze.lastIndexOf("fullMergeReviewGuard.getStore()?.()"));
    expect(freeze.lastIndexOf("fullMergeReviewGuard.getStore()?.()")).toBeLessThan(freeze.indexOf("return action()"));
    const main = readFileSync("src/main/index.ts", "utf8");
    expect(main).toContain("tools.setWorkspaceControls(workspaceControls)");
    expect(main).toContain("workspaceControlRuntime?.close()");
  });
});
