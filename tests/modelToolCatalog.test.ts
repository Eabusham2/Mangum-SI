/** Catalog/metadata fixtures only; no brain, native module or authored code runs. */
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import { PluginCatalog } from "../src/main/pluginCatalog";
import { PluginService } from "../src/main/pluginService";
import type { OmniPluginPackage } from "../src/shared/plugins";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function catalog() { const root = await mkdtemp(join(tmpdir(), "omni-model-tool-catalog-")); roots.push(root); return new PluginCatalog(root); }
function definition(): OmniPluginPackage {
  return { format: "omni-plugin-package", formatVersion: 1, manifest: { id: "modeltool.fixture", version: "1.0.0", name: "Fixture reader",
    description: "Synthetic typed tool", author: "Fixture", license: "MIT", documentation: "Inert catalog contract.",
    capabilities: [{ toolId: "system.files", actions: ["read", "stat"], reason: "Read selected file metadata." }],
    tools: [{ id: "reader", title: "Read and inspect", description: "Typed fixture actions", actions: [
      { id: "read", inputSchema: { type: "object", properties: { path: { type: "string" } } },
        delegate: { toolId: "system.files", action: "read", arguments: { forward: ["path"] } } },
      { id: "inspect", inputSchema: { type: "object", properties: { path: { type: "string" }, detail: { type: "boolean" } } },
        delegate: { toolId: "system.files", action: "stat", arguments: { forward: ["path"] } } }
    ] }], panels: [], themes: [], trainingFormats: [] } };
}

it("atomically binds approved immutable model packages to their actual brain owner", async () => {
  const store = await catalog(), value = definition();
  const first = await store.installModelTool("owner-one", value);
  expect(first.entry.enabled).toBe(false);
  expect(await store.ownsModelTool("owner-one", first.entry.pluginId, first.contentSha256)).toBe(true);
  expect(await store.ownsModelTool("owner-two", first.entry.pluginId, first.contentSha256)).toBe(false);
  expect(await store.modelTools("owner-one")).toEqual([{ pluginId: first.entry.pluginId, contentSha256: first.contentSha256 }]);
  expect(await store.modelTools("owner-two")).toEqual([]);
  expect((await store.installModelTool("owner-one", value)).installed).toBe(false);
  await expect(store.installModelTool("owner-two", value)).rejects.toThrow(/already owned/);
  const changed = definition(); changed.manifest.description = "Another immutable definition";
  await expect(store.installModelTool("owner-one", changed)).rejects.toThrow(/already owned/);
  expect(await store.modelTools("owner-one")).toEqual([{ pluginId: first.entry.pluginId, contentSha256: first.contentSha256 }]);
});

it("does not infer ownership from a reserved-looking name, source label or imported package", async () => {
  const store = await catalog(), first = await store.install(definition(), "Approved model tool · owner-one");
  expect(await store.ownsModelTool("owner-one", first.entry.pluginId, first.contentSha256)).toBe(false);
  await expect(store.installModelTool("owner-one", definition())).rejects.toThrow(/manual package/);
  const origin = await catalog(), approved = await origin.installModelTool("owner-one", definition());
  const destination = await catalog(); await destination.install(approved.package, "Approved model tool · owner-one");
  expect(await destination.modelTools("owner-one")).toEqual([]);
  expect(await origin.ownsModelTool("owner-one", approved.entry.pluginId, approved.contentSha256)).toBe(true);
});

it("rejects unsupported source/foreign owner bytes without creating an ownership marker", async () => {
  const store = await catalog();
  await expect(store.installModelTool("../foreign", definition())).rejects.toThrow(/brain id/);
  await expect(store.installModelTool("owner-one", { ...definition(), unexpectedExecutable: "not a supported package field" })).rejects.toThrow();
  expect(await store.modelTools("owner-one")).toEqual([]);
});

it("publishes each delegated action's actual schema through the existing plugin registry", async () => {
  const store = await catalog(), register = vi.fn();
  const plugins = new PluginService(store, { registerExternalToolSchemas: register, unregisterExternalToolSchemas: vi.fn(),
    listToolPermissions: async () => [], setToolPermission: async () => [] });
  await plugins.initialize();
  const value = definition(), installed = await plugins.installModelTool("owner-one", value);
  await plugins.setEnabled(installed.entry.pluginId, true, installed.contentSha256, installed.entry.revision);
  expect(register).toHaveBeenLastCalledWith([expect.objectContaining({
    id: "plugin.modeltool.fixture.reader", actions: ["read", "inspect"], actionInputSchemas: {
      read: value.manifest.tools[0]!.actions[0]!.inputSchema, inspect: value.manifest.tools[0]!.actions[1]!.inputSchema
    }
  })]);
});

it("publishes approved instance access without overwriting a concurrent human Off", async () => {
  const store = await catalog(), setPermission = vi.fn(async () => []);
  let level: "ask" | "off" = "ask", reads = 0;
  const plugins = new PluginService(store, { registerExternalToolSchemas: vi.fn(), unregisterExternalToolSchemas: vi.fn(),
    listToolPermissions: async () => {
      const snapshot = [{ toolId: "plugin.modeltool.fixture.reader", label: "Reader", level, revision: ++reads, updatedAt: new Date(0).toISOString() }];
      level = "off"; return snapshot;
    }, setToolPermission: setPermission });
  await plugins.initialize(); const installed = await plugins.installModelTool("owner-one", definition());
  await plugins.setEnabled(installed.entry.pluginId, true, installed.contentSha256, installed.entry.revision);
  const access = await plugins.setModelToolInstanceAccess({ brainId: "owner-one", pluginId: installed.entry.pluginId,
    contentSha256: installed.contentSha256, enabled: true, capabilities: [{ toolId: "system.files", actions: ["read", "stat"], enabled: true }],
    toolPermissions: [{ toolId: "plugin.modeltool.fixture.reader", level: "ask" }], requestId: "approved-model-tool-access" });
  expect(setPermission).not.toHaveBeenCalled();
  expect(access.toolPermissions[0]?.level).toBe("off");
  await expect(plugins.setModelToolInstanceAccess({ brainId: "other-owner", pluginId: installed.entry.pluginId,
    contentSha256: installed.contentSha256, enabled: true, capabilities: [], toolPermissions: [], requestId: "foreign" })).rejects.toThrow(/does not own/);
});

it("keeps a wrapper bound to its own package revision while another tool is added", async () => {
  const store = await catalog();
  const plugins = new PluginService(store, { registerExternalToolSchemas: vi.fn(), unregisterExternalToolSchemas: vi.fn(),
    listToolPermissions: async () => [{ toolId: "plugin.modeltool.fixture.reader", label: "Reader", level: "ask", revision: 1, updatedAt: new Date(0).toISOString() }],
    setToolPermission: async () => [] });
  await plugins.initialize(); const installed = await plugins.installModelTool("owner-one", definition());
  await plugins.setEnabled(installed.entry.pluginId, true, installed.contentSha256, installed.entry.revision);
  await plugins.setModelToolInstanceAccess({ brainId: "owner-one", pluginId: installed.entry.pluginId,
    contentSha256: installed.contentSha256, enabled: true, capabilities: [{ toolId: "system.files", actions: ["read", "stat"], enabled: true }],
    toolPermissions: [], requestId: "enable-wrapper" });
  const invocation = { brainId: "owner-one", toolId: "plugin.modeltool.fixture.reader", action: "read", arguments: { path: "/inert/path" } };
  const before = await plugins.resolve(invocation);
  const other = definition(); other.manifest.id = "unrelated.package";
  await plugins.installPackage(other);
  expect(await plugins.resolve(invocation)).toEqual(before);
  const current = (await plugins.list()).find(row => row.pluginId === installed.entry.pluginId)!;
  await plugins.setEnabled(current.pluginId, false, current.activeContentSha256, current.revision);
  await expect(plugins.resolve(invocation)).rejects.toThrow(/globally enabled/);
});

it("atomically rejects publication or cleanup over a newer instance selection", async () => {
  const store = await catalog();
  const plugins = new PluginService(store, { registerExternalToolSchemas: vi.fn(), unregisterExternalToolSchemas: vi.fn(),
    listToolPermissions: async () => [], setToolPermission: async () => [] });
  await plugins.initialize(); const installed = await plugins.installModelTool("owner-one", definition());
  const enabled = await plugins.setEnabled(installed.entry.pluginId, true, installed.contentSha256, installed.entry.revision);
  const request = { brainId: "owner-one", pluginId: installed.entry.pluginId, contentSha256: installed.contentSha256,
    enabled: true, capabilities: [{ toolId: "system.files", actions: ["read", "stat"], enabled: true }], toolPermissions: [], requestId: "first-selection" };
  const initial = await plugins.setModelToolInstanceAccess(request, { catalogRevision: enabled.revision, instanceRevision: null });
  await expect(plugins.setModelToolInstanceAccess({ ...request, requestId: "stale-absent" }, { catalogRevision: enabled.revision, instanceRevision: null })).rejects.toThrow(/newer selection/);
  const changed = await plugins.setModelToolInstanceAccess({ ...request, enabled: false, requestId: "human-off" },
    { catalogRevision: enabled.revision, instanceRevision: initial.revision });
  await expect(plugins.setModelToolInstanceAccess({ ...request, requestId: "stale-enable" },
    { catalogRevision: enabled.revision, instanceRevision: initial.revision })).rejects.toThrow(/newer selection/);
  expect((await plugins.instance("owner-one", installed.entry.pluginId))?.revision).toBe(changed.revision);
  expect((await plugins.instance("owner-one", installed.entry.pluginId))?.enabled).toBe(false);
});
