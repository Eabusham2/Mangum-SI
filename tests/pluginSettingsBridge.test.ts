/** App-setting adapter components only; no engine, brain, provider or native code. */
import { describe, expect, it, vi } from "vitest";
import { PluginSettingsBridge, pluginSettingsOperations } from "../src/main/pluginSettingsBridge";
import { canonicalPluginPackage } from "../src/main/pluginCatalog";
import type { PluginSettingsBridgeOptions } from "../src/main/pluginSettingsBridge";
import type { OmniPluginPackage } from "../src/shared/plugins";

const value = (): OmniPluginPackage => ({ format: "omni-plugin-package", formatVersion: 1, manifest: {
  id: "fixture.settings", version: "1.0.0", name: "Settings fixture", description: "Fixture", author: "Test", license: "MIT", documentation: "Source fixture",
  capabilities: [{ toolId: "system.time", actions: ["now"], reason: "Read time" }],
  tools: [{ id: "clock", title: "Clock", description: "Read time", actions: [{ id: "read", delegate: { toolId: "system.time", action: "now", arguments: { forward: [] } } }] }],
  runtimeModules: [{ id: "feature", title: "Feature", description: "Fixture", script: "throw new Error('never execute in metadata tests')", events: [], ui: { kinds: [], slots: [] }, dynamicTools: false }],
  backendModules: [{ id: "native", title: "Native", description: "Fixture", language: "python", source: "raise RuntimeError('never execute')",
    settingsSchema: { type: "object", properties: { enabledMode: { type: "boolean" } }, additionalProperties: false }, defaults: { enabledMode: false } }],
  applicationModules: [{ id: "application", title: "Application", description: "Fixture", language: "javascript", source: "throw new Error('never execute')",
    settingsSchema: { type: "object", properties: { enabledMode: { type: "boolean" } }, additionalProperties: false }, defaults: { enabledMode: false } }],
  panels: [], themes: [], trainingFormats: [] } });

function fixture() {
  const source = canonicalPluginPackage(value()), now = "2026-11-15T00:00:00Z";
  const entry = { pluginId: source.package.manifest.id, name: "Fixture", description: "Fixture", enabled: true,
    activeContentSha256: source.sha256, activeVersion: "1.0.0", revision: 7, updatedAt: now,
    versions: [{ version: "1.0.0", contentSha256: source.sha256, installedAt: now, sourceLabel: "Fixture" }] };
  const access = { brainId: "brain-a", pluginId: entry.pluginId, contentSha256: source.sha256, enabled: true, revision: 3, updatedAt: now,
    capabilities: [{ toolId: "system.time", actions: ["now"], enabled: true }], toolPermissions: [{ toolId: "plugin.fixture.settings.clock", level: "off" as const }] };
  const state = (moduleId: string) => ({ revision: 2, selections: [{ moduleId, enabled: false, values: { enabledMode: false } }], effective: false });
  const plugins = { list: vi.fn(async () => [structuredClone(entry)]), package: vi.fn(async () => structuredClone(source.package)),
    instance: vi.fn(async () => structuredClone(access)), setEnabled: vi.fn(async () => ({ changed: true })), activate: vi.fn(async () => ({ changed: true, enabled: false })),
    edit: vi.fn(async () => ({ installed: true })), setInstanceAccess: vi.fn(async () => ({ changed: true })) };
  const session = { brainId: "brain-a", sessionId: "session-a", pluginId: entry.pluginId, contentSha256: source.sha256, moduleId: "feature", state: "active" };
  const runtime = { list: vi.fn(async () => ({ sessions: [structuredClone(session)], total: 1 })),
    activate: vi.fn(async () => session), stop: vi.fn(async () => ({ ...session, state: "stopped" })) };
  const backend = { inspect: vi.fn(async () => state("native")), configure: vi.fn(async () => state("native")), revoke: vi.fn(async () => state("native")) };
  const application = { inspect: vi.fn(async () => state("application")), configure: vi.fn(async () => state("application")),
    revoke: vi.fn(async () => state("application")), invoke: vi.fn(async () => { throw new Error("Arbitrary actions are not settings"); }) };
  const permissions = vi.fn(async () => [{ toolId: "studio.configure", label: "Settings", level: "ask", revision: 8, updatedAt: now },
    { toolId: "plugin.fixture.settings.clock", label: "Clock", level: "off", revision: 6, updatedAt: now }]);
  const current = vi.fn(async () => undefined), signal = new AbortController().signal;
  const bridge = new PluginSettingsBridge({ plugins, runtime, backend, application, permissions } as unknown as PluginSettingsBridgeOptions);
  const identity = { pluginId: entry.pluginId, contentSha256: source.sha256 };
  const prepare = (operation: string, args: unknown) => bridge.prepare("brain-a", operation, args, signal, current);
  const execute = (operation: string, args: unknown) => bridge.execute("brain-a", operation, args, "actual-request", signal, current);
  return { bridge, plugins, runtime, backend, application, permissions, current, source, entry, access, session, identity, prepare, execute };
}

describe("permissioned plugin settings bridge", () => {
  it("retains an acknowledged self-stop receipt when that stop retires its caller", async () => {
    const f = fixture(); let retired = false;
    f.current.mockImplementation(async () => { if (retired) throw new Error("calling feature stopped"); });
    f.runtime.stop.mockImplementation(async () => { retired = true; return { ...f.session, state: "stopped" }; });
    await expect(f.execute("runtime.stop", { sessionId: f.session.sessionId })).resolves.toMatchObject({ state: "stopped" });
    expect(f.runtime.stop).toHaveBeenCalledExactlyOnceWith("brain-a", f.session.sessionId);
  });
  it("marks every mutation for mandatory human review and keeps source creation on studio.tools", async () => {
    expect(pluginSettingsOperations.filter(item => item.mutates).every(item => item.requiresHumanReview)).toBe(true);
    expect(pluginSettingsOperations.some(item => item.id === "create")).toBe(false);
    const f = fixture(), listed = await f.execute("list", {}) as { sourceCreation: unknown };
    expect(listed.sourceCreation).toEqual({ toolId: "studio.tools", action: "create", exactSourceHumanReview: true });
    expect(f.plugins.setEnabled).not.toHaveBeenCalled(); expect(f.backend.configure).not.toHaveBeenCalled(); expect(f.application.configure).not.toHaveBeenCalled();
  });
  it("prepares stable exact-source/global restoration review without enabling code", async () => {
    const f = fixture(), args = { ...f.identity, enabled: true, expectedRevision: 7 };
    const one = await f.prepare("enable", args), two = await f.prepare("enable", args);
    expect(one).toEqual(two);
    expect(one).toMatchObject({ kind: "omni-settings-review", scope: "installation", plugin: {
      package: f.source.package, restoresExistingSelections: true, globalApplicationSettings: { revision: 2 }, currentBrainBackendSettings: { revision: 2 }
    } });
    expect(f.plugins.setEnabled).not.toHaveBeenCalled(); expect(f.runtime.activate).not.toHaveBeenCalled();
  });
  it("rejects model approvals, foreign owners, credentials and arbitrary application calls", async () => {
    const f = fixture();
    await expect(f.execute("enable", { ...f.identity, enabled: true, expectedRevision: 7, approved: true })).rejects.toThrow();
    await expect(f.execute("backend.configure", { ...f.identity, expectedRevision: 2, selections: [], brainId: "other" })).rejects.toThrow();
    for (const operation of ["application.invoke", "credentials", "create", "files.export"]) await expect(f.execute(operation, {})).rejects.toThrow(/Unknown plugin settings/);
    expect(f.application.invoke).not.toHaveBeenCalled();
  });
  it("rechecks source/catalog identities and forwards CAS for global changes", async () => {
    const f = fixture(); await f.execute("enable", { ...f.identity, enabled: false, expectedRevision: 7 });
    expect(f.plugins.setEnabled).toHaveBeenCalledWith(f.entry.pluginId, false, f.source.sha256, 7, true);
    await f.execute("activate", { ...f.identity, expectedRevision: 7 });
    expect(f.plugins.activate).toHaveBeenCalledWith(f.entry.pluginId, f.source.sha256, 7);
    f.entry.revision = 8;
    await expect(f.execute("enable", { ...f.identity, enabled: true, expectedRevision: 7 })).rejects.toThrow(/catalog changed/);
    expect(f.plugins.setEnabled).toHaveBeenCalledTimes(1);
  });
  it("reviews exact edited source but installs it inactive without selecting or enabling it", async () => {
    const f = fixture(), edited = value(); edited.manifest.version = "1.1.0"; edited.manifest.description = "Human-reviewed source change";
    const args = { pluginId: f.entry.pluginId, baseContentSha256: f.source.sha256, expectedRevision: 7, package: edited };
    const review = await f.prepare("edit", args);
    expect(review).toMatchObject({ plugin: { proposedPackage: { parentSha256: f.source.sha256, manifest: { version: "1.1.0" } }, activationStartsCode: false } });
    await f.execute("edit", args);
    expect(f.plugins.edit).toHaveBeenCalledWith(f.entry.pluginId, f.source.sha256, expect.objectContaining({ parentSha256: f.source.sha256 }));
    expect(f.plugins.activate).not.toHaveBeenCalled(); expect(f.plugins.setEnabled).not.toHaveBeenCalled();
  });
  it("binds per-brain choices to the host actor and exact catalog/instance/policy revisions", async () => {
    const f = fixture(), args = { ...f.identity, expectedCatalogRevision: 7, expectedInstanceRevision: 3, expectedPolicyRevision: 8,
      enabled: true, capabilities: f.access.capabilities, toolPermissions: [{ toolId: "plugin.fixture.settings.clock", level: "ask" }] };
    await f.execute("instance.configure", args);
    expect(f.plugins.setInstanceAccess).toHaveBeenCalledWith(expect.objectContaining({ brainId: "brain-a", requestId: expect.stringMatching(/^plugin-settings-[a-f0-9]{64}$/),
      toolPermissions: [{ toolId: "plugin.fixture.settings.clock", level: "ask" }] }), { catalogRevision: 7, instanceRevision: 3, policyRevision: 8 });
    await expect(f.prepare("instance.configure", { ...args, toolPermissions: [{ toolId: "studio.configure", level: "full" }] })).rejects.toThrow(/declared plugin/);
    await expect(f.prepare("instance.configure", { ...args, expectedPolicyRevision: 7 })).rejects.toThrow(/permissions changed/);
  });
  it("keeps unregistered plugin tools explicitly Off in review metadata", async () => {
    const f = fixture(); f.permissions.mockResolvedValue([{ toolId: "studio.configure", label: "Settings", level: "ask", revision: 8, updatedAt: "2026-11-15T00:00:00Z" }]);
    const data = await f.execute("instance", f.identity);
    expect(data).toMatchObject({ toolPermissions: [{ toolId: "plugin.fixture.settings.clock", level: "off", revision: null, registered: false }] });
  });
  it("starts only declared already-enabled isolated runtimes and stops only owned sessions", async () => {
    const f = fixture(); await f.execute("runtime.start", { ...f.identity, moduleId: "feature", expectedCatalogRevision: 7, expectedInstanceRevision: 3 });
    expect(f.runtime.activate).toHaveBeenCalledWith(expect.objectContaining({ brainId: "brain-a", moduleId: "feature", expectedCatalogRevision: 7, expectedInstanceRevision: 3 }));
    await f.execute("runtime.stop", { sessionId: "session-a" }); expect(f.runtime.stop).toHaveBeenCalledWith("brain-a", "session-a");
    await expect(f.execute("runtime.stop", { sessionId: "foreign-session" })).rejects.toThrow(/does not belong/);
    f.access.enabled = false;
    await expect(f.execute("runtime.start", { ...f.identity, moduleId: "feature", expectedCatalogRevision: 7, expectedInstanceRevision: 3 })).rejects.toThrow(/Enable this exact/);
    expect(f.plugins.setInstanceAccess).not.toHaveBeenCalled();
  });
  it.each(["backend", "application"])("forwards validated %s module settings through the existing guarded API", async category => {
    const f = fixture(), moduleId = category === "backend" ? "native" : "application";
    const args = { ...f.identity, expectedRevision: 2, selections: [{ moduleId, enabled: true, values: { enabledMode: true } }] };
    await f.execute(`${category}.configure`, args);
    if (category === "backend") expect(f.backend.configure).toHaveBeenCalledWith({ ...args, brainId: "brain-a" });
    else expect(f.application.configure).toHaveBeenCalledWith(args);
    await expect(f.execute(`${category}.configure`, { ...args, expectedRevision: 1 })).rejects.toThrow(/settings changed/);
  });
  it("honors current permission/cancellation before any plugin mutation", async () => {
    const f = fixture(); f.current.mockRejectedValue(new Error("Permission became Off"));
    await expect(f.execute("enable", { ...f.identity, expectedRevision: 7, enabled: false })).rejects.toThrow(/became Off/);
    expect(f.plugins.setEnabled).not.toHaveBeenCalled();
    const signal = AbortSignal.abort();
    await expect(f.bridge.execute("brain-a", "enable", { ...f.identity, expectedRevision: 7, enabled: false }, "actual", signal, async () => undefined)).rejects.toThrow();
  });
});
