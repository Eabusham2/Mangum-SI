/** SQLite/policy metadata CAS only. No neural worker or code module runs. */
import { mkdtemp, realpath, rm } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PluginCatalog } from "../src/main/pluginCatalog";
import { PluginService } from "../src/main/pluginService";
import type { PluginInstanceAccessRequest, OmniPluginPackage } from "../src/shared/plugins";
import type { ToolPermissionRecord, ToolPermissionLevel } from "../src/shared/types";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const packageValue = (version = "1.0.0"): OmniPluginPackage => ({ format: "omni-plugin-package", formatVersion: 1, manifest: {
  id: "fixture.cas", version, name: "CAS fixture", description: "Metadata fixture", author: "Test", license: "MIT", documentation: "Inert metadata.",
  capabilities: [{ toolId: "system.time", actions: ["now"], reason: "Read clock" }], tools: [{ id: "clock", title: "Clock", description: "Read time",
    actions: [{ id: "read", delegate: { toolId: "system.time", action: "now", arguments: { forward: [] } } }] }], panels: [], themes: [], trainingFormats: [] } });

async function fixture() {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-plugin-settings-cas-"))); roots.push(root);
  const catalog = new PluginCatalog(join(root, "plugins"));
  let counter = 2;
  let rows: ToolPermissionRecord[] = [
    { toolId: "studio.configure", label: "Settings", level: "ask", revision: 1, updatedAt: "2026-11-15T00:00:00Z" },
    { toolId: "plugin.fixture.cas.clock", label: "Clock", level: "off", revision: 2, updatedAt: "2026-11-15T00:00:00Z" }
  ];
  let hook: ((level: ToolPermissionLevel) => Promise<void>) | undefined;
  const permissions = () => structuredClone(rows);
  const humanOff = () => { rows = rows.map(row => row.toolId === "plugin.fixture.cas.clock" ? { ...row, level: "off", revision: ++counter } : row); };
  const authority = { registerExternalToolSchemas: vi.fn(), unregisterExternalToolSchemas: vi.fn(), listToolPermissions: vi.fn(async () => permissions()),
    setToolPermission: vi.fn(async (_brain: string, id: string, level: ToolPermissionLevel, _request: string, expected?: number) => {
      if (expected !== Math.max(...rows.map(row => row.revision!))) throw new Error("Newer host policy must be retained");
      rows = rows.map(row => row.toolId === id ? { ...row, level, revision: ++counter } : row);
      const snapshot = permissions(); if (hook) await hook(level); return snapshot;
    }) };
  const plugins = new PluginService(catalog, authority); await plugins.initialize();
  const installed = await plugins.installPackage(packageValue());
  await plugins.setEnabled(installed.entry.pluginId, true, installed.contentSha256, installed.entry.revision);
  const entry = async () => (await plugins.list())[0]!;
  const request = (requestId = "settings-request"): PluginInstanceAccessRequest => ({ brainId: "brain-a", pluginId: installed.entry.pluginId,
    contentSha256: installed.contentSha256, enabled: true, capabilities: [{ toolId: "system.time", actions: ["now"], enabled: true }],
    toolPermissions: [{ toolId: "plugin.fixture.cas.clock", level: "ask" }], requestId });
  // A synthetic owned parser lease proves lifecycle admission without running
  // a parser, neural worker, provider, or a real learning operation.
  const lease = new AbortController();
  (plugins as unknown as { activeTrainingFormats: Set<{ brainId: string; pluginId: string; controller: AbortController }> })
    .activeTrainingFormats.add({ brainId: "brain-a", pluginId: installed.entry.pluginId, controller: lease });
  return { catalog, plugins, authority, installed, entry, request, permissions, humanOff, cancellationSignal: lease.signal,
    setHook: (value: typeof hook) => { hook = value; } };
}

describe("settings-source catalog and policy compare-and-swap", () => {
  it("checks expected activation revision inside the real catalog transaction", async () => {
    const f = await fixture(), next = await f.plugins.installPackage(packageValue("1.1.0")), before = await f.entry();
    const original = f.catalog.package.bind(f.catalog); let raced = false;
    vi.spyOn(f.catalog, "package").mockImplementation(async (id, hash) => {
      const value = await original(id, hash);
      if (hash === next.contentSha256 && !raced) { raced = true; await f.catalog.setEnabled(id, false, before.activeContentSha256, before.revision); }
      return value;
    });
    await expect(f.plugins.activate(before.pluginId, next.contentSha256, before.revision)).rejects.toThrow(/changed before activation/);
    expect(await f.entry()).toMatchObject({ activeContentSha256: before.activeContentSha256, enabled: false });
    expect(f.cancellationSignal.aborted).toBe(false);
    expect(f.authority.setToolPermission).not.toHaveBeenCalled();
    // Existing manual callers retain the original two-argument behavior.
    await expect(f.plugins.activate(before.pluginId, next.contentSha256)).resolves.toMatchObject({ activeContentSha256: next.contentSha256, enabled: false });
    expect(f.cancellationSignal.aborted).toBe(true);
  });
  it("rejects a stale host policy before staging or editing any permission", async () => {
    const f = await fixture(), entry = await f.entry();
    const before = f.catalog.revision();
    await expect(f.plugins.setInstanceAccess(f.request(), { catalogRevision: entry.revision, instanceRevision: null, policyRevision: 1 })).rejects.toThrow(/permissions changed/);
    expect(f.authority.setToolPermission).not.toHaveBeenCalled(); expect(await f.plugins.instance("brain-a", entry.pluginId)).toBeNull();
    expect(f.cancellationSignal.aborted).toBe(false); expect(f.catalog.revision()).toBe(before);
  });
  it("defers cancellation for reviewed global enable CAS without changing manual calls", async () => {
    const f = await fixture(), entry = await f.entry();
    const original = f.catalog.package.bind(f.catalog); let raced = false, newRevision = 0;
    vi.spyOn(f.catalog, "package").mockImplementation(async (id, hash) => {
      const value = await original(id, hash);
      if (!raced) { raced = true; await f.catalog.setEnabled(id, false, entry.activeContentSha256, entry.revision); newRevision = f.catalog.revision(); }
      return value;
    });
    await expect(f.plugins.setEnabled(entry.pluginId, true, entry.activeContentSha256, entry.revision, true)).rejects.toThrow(/active plugin version changed/);
    expect(f.cancellationSignal.aborted).toBe(false); expect(f.catalog.revision()).toBe(newRevision);
    expect(f.authority.setToolPermission).not.toHaveBeenCalled(); expect(await f.entry()).toMatchObject({ enabled: false });
    // Manual callers keep their pre-existing eager revocation behavior.
    await expect(f.plugins.setEnabled(entry.pluginId, false, entry.activeContentSha256, entry.revision)).rejects.toThrow(/active plugin version changed/);
    expect(f.cancellationSignal.aborted).toBe(true);
  });
  it("rejects a stale instance revision at the first real catalog publication", async () => {
    const f = await fixture(), entry = await f.entry();
    const userOff = await f.catalog.setInstanceAccess({ ...f.request(), enabled: false });
    const before = f.catalog.revision();
    await expect(f.plugins.setInstanceAccess(f.request(), { catalogRevision: entry.revision, instanceRevision: null, policyRevision: 2 })).rejects.toThrow(/selection changed/);
    expect(f.authority.setToolPermission).not.toHaveBeenCalled();
    expect(await f.plugins.instance("brain-a", entry.pluginId)).toMatchObject({ revision: userOff.revision, enabled: false });
    expect(f.cancellationSignal.aborted).toBe(false); expect(f.catalog.revision()).toBe(before);
  });
  it("a newer catalog selection during access preparation causes no lease abort or writes", async () => {
    const f = await fixture(), entry = await f.entry();
    const original = f.catalog.package.bind(f.catalog); let raced = false, newRevision = 0;
    vi.spyOn(f.catalog, "package").mockImplementation(async (id, hash) => {
      const value = await original(id, hash);
      if (!raced) { raced = true; await f.catalog.setEnabled(id, false, entry.activeContentSha256, entry.revision); newRevision = f.catalog.revision(); }
      return value;
    });
    await expect(f.plugins.setInstanceAccess(f.request(), { catalogRevision: entry.revision, instanceRevision: null, policyRevision: 2 })).rejects.toThrow(/selection changed/);
    expect(f.cancellationSignal.aborted).toBe(false); expect(f.authority.setToolPermission).not.toHaveBeenCalled();
    expect(await f.plugins.instance("brain-a", entry.pluginId)).toBeNull(); expect(f.catalog.revision()).toBe(newRevision);
  });
  it("fails closed if the separate host-policy store changes after admission", async () => {
    const f = await fixture(), entry = await f.entry();
    const original = f.catalog.package.bind(f.catalog); let reads = 0, humanRevision = 0;
    vi.spyOn(f.catalog, "package").mockImplementation(async (id, hash) => {
      const value = await original(id, hash);
      // Service source/policy read precedes the catalog's own source read.
      if (++reads === 2) { f.humanOff(); humanRevision = f.permissions().find(row => row.toolId === "plugin.fixture.cas.clock")!.revision!; }
      return value;
    });
    await expect(f.plugins.setInstanceAccess(f.request(), { catalogRevision: entry.revision, instanceRevision: null, policyRevision: 2 })).rejects.toThrow(/Newer host policy/);
    expect(await f.plugins.instance("brain-a", entry.pluginId)).toMatchObject({ enabled: false });
    expect(f.permissions().find(row => row.toolId === "plugin.fixture.cas.clock")).toMatchObject({ level: "off", revision: humanRevision });
    // This is deliberately a staged, fail-closed cross-store update, not a
    // claim that policy and plugin catalog share an atomic commit/lease lock.
    expect(f.cancellationSignal.aborted).toBe(true);
  });
  it("publishes reviewed choices only after all exact catalog/instance/policy checks", async () => {
    const f = await fixture(), entry = await f.entry();
    const access = await f.plugins.setInstanceAccess(f.request(), { catalogRevision: entry.revision, instanceRevision: null, policyRevision: 2 });
    expect(f.cancellationSignal.aborted).toBe(true);
    expect(access.enabled).toBe(true); expect(access.contentSha256).toBe(f.installed.contentSha256);
    expect(f.permissions().find(row => row.toolId === "plugin.fixture.cas.clock")?.level).toBe("ask");
    expect(f.permissions().find(row => row.toolId === "studio.configure")?.level).toBe("ask");
  });
  it("a newer user instance selection wins over final publication and rollback", async () => {
    const f = await fixture(), entry = await f.entry(); let userRevision = 0, once = false;
    f.setHook(async level => {
      if (level !== "ask" || once) return; once = true;
      userRevision = (await f.catalog.setInstanceAccess({ ...f.request("human-off"), enabled: false,
        toolPermissions: [{ toolId: "plugin.fixture.cas.clock", level: "off" }] })).revision;
    });
    await expect(f.plugins.setInstanceAccess(f.request(), { catalogRevision: entry.revision, instanceRevision: null, policyRevision: 2 })).rejects.toThrow(/selection changed/);
    expect(await f.plugins.instance("brain-a", entry.pluginId)).toMatchObject({ enabled: false, revision: userRevision, toolPermissions: [{ level: "off" }] });
    expect(f.permissions().find(row => row.toolId === "plugin.fixture.cas.clock")?.level).toBe("off");
  });
  it("a newer human permission Off is never rolled back to the reviewed Ask", async () => {
    const f = await fixture(), entry = await f.entry(); let once = false, humanRevision = 0;
    f.setHook(async level => { if (level === "ask" && !once) { once = true; f.humanOff(); humanRevision = f.permissions().find(row => row.toolId === "plugin.fixture.cas.clock")!.revision!; } });
    await expect(f.plugins.setInstanceAccess(f.request(), { catalogRevision: entry.revision, instanceRevision: null, policyRevision: 2 })).rejects.toThrow(/policy changed/);
    expect(await f.plugins.instance("brain-a", entry.pluginId)).toMatchObject({ enabled: false });
    expect(f.permissions().find(row => row.toolId === "plugin.fixture.cas.clock")).toMatchObject({ level: "off", revision: humanRevision });
  });
});
