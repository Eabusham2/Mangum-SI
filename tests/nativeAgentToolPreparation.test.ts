import { describe, expect, it, vi } from "vitest";
import { combinedAgentPermissionCeiling, invalidateInheritedAgentTools, nativeAgentToolPreparation } from "../src/main/nativeAgentToolPreparation";
import type { BrainDocument, ToolPermissionRecord } from "../src/shared/types";

function fixture() {
  let enabled = true;
  let level = "full";
  const child = { id: "child", lineage: { parentId: "parent" }, config: {} } as BrainDocument;
  const parent = { id: "parent", lineage: {}, config: { agentForkEnabled: true } } as BrainDocument;
  const calls: string[] = [], runnable = vi.fn();
  const mcp = vi.fn(async (_parent: string, _child: string, signal: AbortSignal, current: () => Promise<void>) => {
    signal.throwIfAborted(); await current(); calls.push("mcp");
  });
  const plugins = vi.fn(async (_child: string, _parent: string, signal: AbortSignal, current: () => Promise<void>) => {
    signal.throwIfAborted(); await current(); calls.push("plugins");
  });
  const prepare = nativeAgentToolPreparation({ brain: async id => id === "child" ? child : parent,
    permissions: async () => [{ toolId: "agent.fork", level: enabled ? "ask" : "off" }, { toolId: "system.files", level, revision: 1 }] as ToolPermissionRecord[],
    requireRunnable: runnable, mcp, plugins });
  return { child, parent, calls, mcp, plugins, prepare, runnable, revoke: () => { enabled = false; }, setLevel: (value: string) => { level = value; } };
}

describe("native agent tool preparation (fake metadata/subsystems only)", () => {
  it("prepares both tool families with exact parent/child owners and live guards", async () => {
    const f = fixture(), signal = new AbortController().signal;
    await f.prepare("child", "parent", signal);
    expect(f.calls).toEqual(["mcp", "plugins"]);
    expect(f.mcp).toHaveBeenCalledWith("parent", "child", signal, expect.any(Function));
    expect(f.plugins).toHaveBeenCalledWith("child", "parent", signal, expect.any(Function));
  });
  it("does not initialize tools for another parent or a cancelled operation", async () => {
    const f = fixture();
    await expect(f.prepare("child", "other", new AbortController().signal)).rejects.toThrow("another parent");
    const stopped = new AbortController(); stopped.abort(new Error("Stopped"));
    await expect(f.prepare("child", "parent", stopped.signal)).rejects.toThrow("Stopped");
    expect(f.mcp).not.toHaveBeenCalled(); expect(f.plugins).not.toHaveBeenCalled();
  });
  it("stops before plugin activation if the parent disables agents during MCP setup", async () => {
    const f = fixture(); f.mcp.mockImplementationOnce(async () => { f.revoke(); });
    await expect(f.prepare("child", "parent", new AbortController().signal)).rejects.toThrow("no longer enabled");
    expect(f.plugins).not.toHaveBeenCalled();
  });
  it("does not continue when either subsystem loses its permission/resource guard", async () => {
    const f = fixture(); f.mcp.mockRejectedValueOnce(new Error("MCP access revoked"));
    await expect(f.prepare("child", "parent", new AbortController().signal)).rejects.toThrow("MCP access revoked");
    expect(f.plugins).not.toHaveBeenCalled();
    const second = fixture(); second.runnable.mockImplementation(() => { throw new Error("RCC paused"); });
    await expect(second.prepare("child", "parent", new AbortController().signal)).rejects.toThrow("RCC paused");
    expect(second.mcp).not.toHaveBeenCalled();
  });
  it("keeps a live ceiling for inherited tools without blocking newly approved child-owned tools", async () => {
    const f = fixture(); await f.prepare("child", "parent", new AbortController().signal);
    const before = await f.prepare.permission("child", "system.files"); expect(before?.level).toBe("full");
    f.setLevel("ask"); const narrowed = await f.prepare.permission("child", "system.files");
    expect(narrowed?.level).toBe("ask"); expect(narrowed?.revision).not.toBe(before?.revision);
    expect(await f.prepare.permission("child", "plugin.new-child-tool")).toBeUndefined();
    expect(f.prepare.affected("parent", "system.files")).toEqual([{ brainId: "child", toolId: "system.files" }]);
    f.revoke(); expect((await f.prepare.permission("child", "system.files"))?.level).toBe("off");
  });
  it("combines live ceilings without widening a stricter source or losing revision changes", () => {
    expect(combinedAgentPermissionCeiling(undefined)).toBeUndefined();
    const first = combinedAgentPermissionCeiling({ level: "full", revision: "parent:1" }, { level: "ask", revision: "plugin:1" });
    expect(first?.level).toBe("ask");
    expect(combinedAgentPermissionCeiling({ level: "full", revision: "parent:2" }, { level: "ask", revision: "plugin:1" })?.revision).not.toBe(first?.revision);
    expect(combinedAgentPermissionCeiling({ level: "off", revision: "parent:3" }, { level: "full", revision: "plugin:2" })?.level).toBe("off");
  });
  it("retires each affected descendant once across identity and remapped tool families", () => {
    const retire = vi.fn();
    const identity = (brainId: string, toolId: string) => brainId === "parent" ? [{ brainId: "child", toolId }] : [];
    const dynamic = (brainId: string, toolId: string) => brainId === "child" ? [{ brainId: "grandchild", toolId: `mapped-${toolId}` }] : [];
    invalidateInheritedAgentTools("parent", "plugin.test", [identity, identity, dynamic], retire);
    expect(retire.mock.calls).toEqual([["child", ["plugin.test"]], ["grandchild", ["mapped-plugin.test"]]]);
  });
  it("rebuilds nested identity ceilings from trusted saved markers after restart", async () => {
    let rootLevel = "full", rootRevision = 1;
    const saved = new Map([ ["child", "root"], ["grandchild", "child"] ]);
    const prepare = nativeAgentToolPreparation({ parentFor: id => saved.get(id),
      brain: async id => ({ id, lineage: { parentId: saved.get(id) }, config: { agentForkEnabled: true } }) as BrainDocument,
      permissions: async id => [{ toolId: "agent.fork", level: "ask", revision: 1 },
        { toolId: "system.files", level: id === "root" ? rootLevel : "full", revision: id === "root" ? rootRevision : 1 }] as ToolPermissionRecord[],
      requireRunnable: () => {}, mcp: async () => {}, plugins: async () => {} });
    // The middle child is not prepared again in this process.
    await prepare("grandchild", "child", new AbortController().signal);
    expect((await prepare.permission("grandchild", "system.files"))?.level).toBe("full");
    rootLevel = "off"; rootRevision++;
    expect((await prepare.permission("grandchild", "system.files"))?.level).toBe("off");
    rootLevel = "ask"; rootRevision++;
    expect((await prepare.permission("grandchild", "system.files"))?.level).toBe("ask");
  });
});
