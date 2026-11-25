import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PluginCatalog } from "../src/main/pluginCatalog";
import { modelToolDelegatedExample, modelToolJavascriptExample } from "../src/shared/modelToolAuthoring";
import { inheritedRuntimeToolId, InheritedPluginToolPolicy, prepareInheritedPluginRuntimeTools } from "../src/main/pluginAgentInheritance";
import type { PluginRuntimeSession, PluginRuntimeToolDefinition } from "../src/shared/pluginRuntime";
import type { ToolPermissionLevel, ToolPermissionRecord } from "../src/shared/types";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
describe("trusted model-tool inheritance metadata", () => {
  it("preserves exact model-tool ownership for descendants without transferring the original publication", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-plugin-agent-")); roots.push(root);
    const catalog = new PluginCatalog(root), pkg = modelToolJavascriptExample();
    const installed = await catalog.installModelTool("parent", pkg);
    await catalog.inheritModelTool("parent", "child", pkg.manifest.id, installed.contentSha256);
    await catalog.inheritModelTool("child", "grandchild", pkg.manifest.id, installed.contentSha256);
    const reopened = new PluginCatalog(root);
    for (const owner of ["parent", "child", "grandchild"]) {
      expect(await reopened.ownsModelTool(owner, pkg.manifest.id, installed.contentSha256)).toBe(true);
      expect(await reopened.modelTools(owner)).toEqual([{ pluginId: pkg.manifest.id, contentSha256: installed.contentSha256 }]);
    }
    await reopened.removeBrainState("child");
    expect(await reopened.ownsModelTool("child", pkg.manifest.id, installed.contentSha256)).toBe(false);
    expect(await reopened.ownsModelTool("parent", pkg.manifest.id, installed.contentSha256)).toBe(true);
  });
  it("does not let an imported/manual package or a false source mint a model-tool marker", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-plugin-agent-manual-")); roots.push(root);
    const catalog = new PluginCatalog(root), pkg = modelToolJavascriptExample();
    const installed = await catalog.install(pkg, "model-authored claimed label");
    await catalog.inheritModelTool("parent", "child", pkg.manifest.id, installed.contentSha256);
    expect(await catalog.modelTools("child")).toEqual([]);
    await expect(catalog.inheritModelTool("child", "child", pkg.manifest.id, installed.contentSha256)).rejects.toThrow(/different target/);
  });
});

function fixture(level: ToolPermissionLevel = "ask", existingLevel?: ToolPermissionLevel) {
  const pkg = modelToolJavascriptExample(), contentSha256 = "a".repeat(64);
  const parent: PluginRuntimeSession = { format: "omni-plugin-runtime-session", version: 1, brainId: "parent", pluginId: pkg.manifest.id,
    contentSha256, moduleId: "text-tools", sessionId: "parent-session", catalogRevision: 1, instanceRevision: 2, state: "active", startedAt: "2030-01-01T00:00:00Z" };
  const definition: PluginRuntimeToolDefinition = { id: "measure", title: "Measure text", description: "Inert fixture",
    actions: [{ id: "measure", description: "Measure", inputSchema: { type: "object" } }] };
  const parentTool = inheritedRuntimeToolId("parent", parent, definition), childTool = inheritedRuntimeToolId("child", parent, definition);
  const permission = (toolId: string, level: ToolPermissionLevel): ToolPermissionRecord => ({ toolId, label: "Fixture", level, updatedAt: "2030-01-01T00:00:00Z" });
  const rows = new Map<string, ToolPermissionRecord[]>([["parent", [permission(parentTool, level)]], ["child", existingLevel ? [permission(childTool, existingLevel)] : []]]);
  const childSessions: PluginRuntimeSession[] = [];
  const service = {
    listToolPermissions: vi.fn(async (owner: string) => structuredClone(rows.get(owner)!)),
    ensureToolPermission: vi.fn(async (owner: string, toolId: string, level: ToolPermissionLevel) => {
      if (!rows.get(owner)!.some(row => row.toolId === toolId)) rows.get(owner)!.push(permission(toolId, level));
      return structuredClone(rows.get(owner)!);
    }),
    setToolPermission: vi.fn(async (owner: string, toolId: string, level: ToolPermissionLevel) => {
      rows.get(owner)!.find(row => row.toolId === toolId)!.level = level; return structuredClone(rows.get(owner)!);
    })
  };
  const plugins = {
    list: vi.fn(async () => [{ pluginId: pkg.manifest.id, enabled: true, activeContentSha256: contentSha256, revision: 1 }]),
    instance: vi.fn(async (_owner: string) => ({ enabled: true, contentSha256, revision: 2, capabilities: [] as Array<{ toolId: string; enabled: boolean; actions: string[] }> })),
    package: vi.fn(async () => pkg)
  };
  const runtime = {
    list: vi.fn(async (owner: string) => ({ sessions: owner === "parent" ? [structuredClone(parent)] : structuredClone(childSessions), total: owner === "parent" ? 1 : childSessions.length })),
    describeTool: vi.fn((id: string) => id === parentTool ? { definition } : undefined),
    activate: vi.fn(async (request: { brainId: string }) => {
      expect(rows.get("child")!.find(row => row.toolId === childTool)?.level).toBe(existingLevel === "off" ? "off" : level);
      const child = { ...parent, brainId: request.brainId, sessionId: "child-session" }; childSessions.push(child); return child;
    }),
    stop: vi.fn(async (_owner: string, id: string) => { const selected = childSessions.find(row => row.sessionId === id)!; selected.state = "stopped"; return selected; })
  };
  const ports = { service, plugins, runtime } as unknown as Parameters<typeof prepareInheritedPluginRuntimeTools>[0];
  const prepare = (signal = new AbortController().signal) => prepareInheritedPluginRuntimeTools(ports, "child", "parent", signal);
  return { parent, parentTool, childTool, rows, childSessions, service, plugins, runtime, prepare, ports };
}

describe("inherited runtime registration, no code/brain/provider execution", () => {
  it("does not inspect plugin packages for unrelated built-in tool permissions", async () => {
    const f = fixture(), portable = vi.fn(async () => []), parentFor = vi.fn(() => "parent");
    const policy = new InheritedPluginToolPolicy({ ...f.ports, parentFor, plugins: { ...f.plugins, portable } } as never);
    expect(await policy.permission("child", "system.time")).toBeUndefined();
    expect(portable).not.toHaveBeenCalled(); expect(parentFor).not.toHaveBeenCalled(); expect(f.plugins.list).not.toHaveBeenCalled();
    expect(policy.affected("parent", "system.time")).toEqual([]);
  });
  it.each(["off", "ask", "auto", "full"] as const)("remaps %s to the child identity before activation", async level => {
    const f = fixture(level); await f.prepare();
    expect(f.childTool).not.toBe(f.parentTool); expect(f.runtime.activate).toHaveBeenCalledTimes(1);
    expect(f.rows.get("child")!.find(row => row.toolId === f.childTool)?.level).toBe(level);
    expect(f.rows.get("child")!.some(row => row.toolId === f.parentTool)).toBe(false);
    expect(f.runtime.stop).not.toHaveBeenCalled();
  });
  it("does not raise a stricter child grant and narrows a stale broader grant", async () => {
    const off = fixture("full", "off"); await off.prepare(); expect(off.service.setToolPermission).not.toHaveBeenCalled();
    const narrowed = fixture("ask", "full"); await narrowed.prepare();
    expect(narrowed.service.setToolPermission).toHaveBeenCalledWith("child", narrowed.childTool, "ask", expect.any(String));
  });
  it("does not activate a disabled or unselected inherited package", async () => {
    const f = fixture(); f.plugins.instance.mockResolvedValue({ enabled: false, contentSha256: "a".repeat(64), revision: 2, capabilities: [] });
    await f.prepare(); expect(f.runtime.activate).not.toHaveBeenCalled(); expect(f.service.ensureToolPermission).not.toHaveBeenCalled();
  });
  it("joins a newly started child runtime if parent authority changes during activation", async () => {
    const f = fixture(), activate = f.runtime.activate.getMockImplementation()!;
    f.runtime.activate.mockImplementation(async request => { const result = await activate(request); f.parent.state = "stopped"; return result; });
    await expect(f.prepare()).rejects.toThrow(/Parent plugin tools changed/);
    expect(f.runtime.stop).toHaveBeenCalledExactlyOnceWith("child", "child-session");
  });
  it("does no work after cancellation", async () => {
    const f = fixture(), controller = new AbortController(); controller.abort(new Error("stop"));
    await expect(f.prepare(controller.signal)).rejects.toThrow("stop"); expect(f.runtime.activate).not.toHaveBeenCalled();
    expect(f.runtime.list).not.toHaveBeenCalled();
  });
  it("rechecks the parent's current grant and active module on every inherited dynamic call", async () => {
    const f = fixture("full"), policy = new InheritedPluginToolPolicy({ ...f.ports,
      plugins: { ...f.plugins, portable: async () => [] } } as never);
    await policy.prepare("child", "parent", new AbortController().signal);
    expect(policy.affected("parent", f.parentTool)).toEqual([{ brainId: "child", toolId: f.childTool }]);
    expect(policy.affected("parent", "extension.unrelated")).toEqual([]);
    expect(policy.affectedPlugin("parent", f.parent.pluginId, f.parent.moduleId)).toEqual([{ brainId: "child", toolId: f.childTool }]);
    expect(policy.affectedPlugin("unrelated", f.parent.pluginId)).toEqual([]);
    const before = await policy.permission("child", f.childTool); expect(before?.level).toBe("full");
    f.rows.get("parent")![0]!.level = "off";
    const revoked = await policy.permission("child", f.childTool); expect(revoked?.level).toBe("off"); expect(revoked?.revision).not.toBe(before?.revision);
    f.rows.get("parent")![0]!.level = "full"; f.parent.state = "stopped";
    expect((await policy.permission("child", f.childTool))?.level).toBe("off");
    expect(await policy.permission("child", "extension.new-child-owned-tool")).toBeUndefined();
  });
  it("binds inherited static tools without starting a runtime and fails closed on parent package/capability changes", async () => {
    const f = fixture(), pkg = modelToolDelegatedExample(), toolId = `plugin.${pkg.manifest.id}.${pkg.manifest.tools[0]!.id}`;
    const contentSha256 = "a".repeat(64);
    f.plugins.list.mockResolvedValue([{ pluginId: pkg.manifest.id, enabled: true, activeContentSha256: contentSha256, revision: 1 }]);
    f.plugins.package.mockResolvedValue(pkg);
    f.runtime.list.mockResolvedValue({ sessions: [], total: 0 });
    f.rows.set("parent", [{ toolId, label: "Static", level: "auto", updatedAt: "2030-01-01T00:00:00Z" }]);
    const policy = new InheritedPluginToolPolicy({ ...f.ports,
      plugins: { ...f.plugins, portable: async () => [{ sourceBrainId: "parent", pluginId: pkg.manifest.id, contentSha256 }] } } as never);
    await policy.prepare("child", "parent", new AbortController().signal);
    expect(f.runtime.activate).not.toHaveBeenCalled(); expect((await policy.permission("child", toolId))?.level).toBe("auto");
    f.plugins.instance.mockImplementation(async owner => ({ enabled: true, contentSha256, revision: 3,
      capabilities: owner === "parent" ? [] : [{ toolId: "system.time", actions: ["now"], enabled: true }] }));
    expect((await policy.permission("child", toolId))?.level).toBe("off");
    f.plugins.list.mockResolvedValue([{ pluginId: pkg.manifest.id, enabled: false, activeContentSha256: contentSha256, revision: 4 }]);
    expect((await policy.permission("child", toolId))?.level).toBe("off");
  });
  it("does not let a later dormant hash overwrite the current static selection", async () => {
    const f = fixture(), pkg = modelToolDelegatedExample(), toolId = `plugin.${pkg.manifest.id}.${pkg.manifest.tools[0]!.id}`;
    const contentSha256 = "a".repeat(64);
    f.plugins.list.mockResolvedValue([{ pluginId: pkg.manifest.id, enabled: true, activeContentSha256: contentSha256, revision: 1 }]);
    f.plugins.package.mockResolvedValue(pkg); f.runtime.list.mockResolvedValue({ sessions: [], total: 0 });
    f.rows.set("parent", [{ toolId, label: "Static", level: "full", updatedAt: "2030-01-01T00:00:00Z" }]);
    const policy = new InheritedPluginToolPolicy({ ...f.ports, plugins: { ...f.plugins, portable: async () => [
      { sourceBrainId: "parent", pluginId: pkg.manifest.id, contentSha256 },
      { sourceBrainId: "parent", pluginId: pkg.manifest.id, contentSha256: "b".repeat(64) }
    ] } } as never);
    await policy.prepare("child", "parent", new AbortController().signal);
    expect((await policy.permission("child", toolId))?.level).toBe("full");
    expect(f.plugins.package).toHaveBeenCalledWith(pkg.manifest.id, contentSha256);
    expect(f.plugins.package).not.toHaveBeenCalledWith(pkg.manifest.id, "b".repeat(64));
  });
  it.each(["static", "dynamic"] as const)("restores nested %s ceilings after restart and obeys ancestor Off/Ask", async kind => {
    const f = fixture("full"), pkg = kind === "static" ? modelToolDelegatedExample() : modelToolJavascriptExample();
    const source = { ...f.parent, pluginId: pkg.manifest.id }, contentSha256 = source.contentSha256;
    const definition = f.runtime.describeTool(f.parentTool)!.definition;
    const toolId = (owner: string) => kind === "static" ? `plugin.${pkg.manifest.id}.${pkg.manifest.tools[0]!.id}`
      : inheritedRuntimeToolId(owner, source, definition);
    for (const owner of ["parent", "child", "grandchild"]) f.rows.set(owner, [{ toolId: toolId(owner), label: "Inherited", level: "full", updatedAt: "2030-01-01T00:00:00Z" }]);
    f.plugins.list.mockResolvedValue([{ pluginId: pkg.manifest.id, enabled: true, activeContentSha256: contentSha256, revision: 1 }]);
    f.plugins.package.mockResolvedValue(pkg);
    const parentFor = (owner: string) => ({ grandchild: "child", child: "parent" } as Record<string, string>)[owner];
    const describeTool = vi.fn((id: string) => ["parent", "child", "grandchild"].some(owner => toolId(owner) === id) ? { definition } : undefined);
    const policy = new InheritedPluginToolPolicy({ ...f.ports, parentFor,
      plugins: { ...f.plugins, portable: async (owner: string) => parentFor(owner) ? [{ sourceBrainId: parentFor(owner), pluginId: pkg.manifest.id, contentSha256 }] : [] },
      runtime: { ...f.runtime, describeTool, activeToolSession: (owner: string) => ({ ...source, brainId: owner, sessionId: `${owner}-session` }) }
    } as never);
    const initial = await policy.permission("grandchild", toolId("grandchild")); expect(initial?.level).toBe("full");
    f.rows.get("parent")![0]!.level = "ask";
    const ask = await policy.permission("grandchild", toolId("grandchild")); expect(ask?.level).toBe("ask"); expect(ask?.revision).not.toBe(initial?.revision);
    f.rows.get("parent")![0]!.level = "off";
    expect((await policy.permission("grandchild", toolId("grandchild")))?.level).toBe("off");
    expect(f.runtime.activate).not.toHaveBeenCalled(); expect(f.service.ensureToolPermission).not.toHaveBeenCalled();
    expect(await policy.permission("grandchild", "plugin.new-child-tool.action")).toBeUndefined();
  });
  it("fails closed on a cyclic trusted fork relation", async () => {
    const f = fixture(), pkg = modelToolDelegatedExample(), toolId = `plugin.${pkg.manifest.id}.${pkg.manifest.tools[0]!.id}`;
    const contentSha256 = f.parent.contentSha256;
    f.plugins.list.mockResolvedValue([{ pluginId: pkg.manifest.id, enabled: true, activeContentSha256: contentSha256, revision: 1 }]);
    f.plugins.package.mockResolvedValue(pkg);
    const parentFor = (owner: string) => owner === "child" ? "parent" : "child";
    const policy = new InheritedPluginToolPolicy({ ...f.ports, parentFor,
      plugins: { ...f.plugins, portable: async (owner: string) => [{ sourceBrainId: parentFor(owner), pluginId: pkg.manifest.id, contentSha256 }] }
    } as never);
    await expect(policy.permission("child", toolId)).rejects.toThrow(/cycle/);
  });
});
