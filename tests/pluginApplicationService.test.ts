/** Full-app trusted-module components only; no brain, cloud, provider or window starts. */
import { EventEmitter } from "node:events";
import { mkdtemp, readFile, rm, stat, symlink, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { afterEach, describe, expect, it, vi } from "vitest";
import { canonicalPluginPackage } from "../src/main/pluginCatalog";
import { PluginApplicationService } from "../src/main/pluginApplicationService";
import { normalizePluginApplicationModule } from "../src/main/pluginApplicationValidation";
import type { PluginApplicationConfigureRequest, PluginApplicationModuleDefinition } from "../src/shared/pluginApplication";
import type { OmniPluginPackage, PluginCatalogEntry, PluginEvent } from "../src/shared/plugins";

const directories: string[] = [], services: PluginApplicationService[] = [];
afterEach(async () => {
  for (const service of services.splice(0)) await service.close();
  for (const directory of directories.splice(0)) await rm(directory, { recursive: true, force: true });
});
const definition = (source = `module.exports.activate = ctx => {
  ctx.services.state.log.push("activate");
  ctx.patch(ctx.services.state, "value", ctx.settings.value);
  return () => ctx.services.state.log.push("dispose");
};
module.exports.invoke = (ctx, action, args) => ({ action, args,
  value:ctx.services.state.value, platform:ctx.require("node:path").basename("/a/b"), module:ctx.moduleId });`, id = "application-mode"): PluginApplicationModuleDefinition => ({
  id, title: "Application mode", description: "Trusted fixture code", language: "javascript", source,
  settingsSchema: { type: "object", properties: { value: { type: "integer" } }, required: ["value"], additionalProperties: false },
  defaults: { value: 1 }
});
const packageValue = (modules?: PluginApplicationModuleDefinition[]): OmniPluginPackage => ({ format: "omni-plugin-package", formatVersion: 1,
  manifest: { id: "fixture.application", version: "1.0.0", name: "Fixture", description: "Application fixture", author: "Test", license: "MIT",
    documentation: "Application module documentation.", capabilities: [], tools: [], panels: [], themes: [], trainingFormats: [],
    ...(modules === undefined ? {} : { applicationModules: modules }) } });

async function fixture(modules = [definition()], globallyEnabled = true) {
  const directory = await mkdtemp(join(tmpdir(), "omni-application-")); directories.push(directory);
  let current = canonicalPluginPackage(packageValue(modules));
  const packages = new Map([[current.sha256, current.package]]), now = "2026-11-14T00:00:00Z";
  const entry: PluginCatalogEntry = { pluginId: current.package.manifest.id, name: "Fixture", description: "Fixture", enabled: globallyEnabled,
    activeVersion: "1.0.0", activeContentSha256: current.sha256, revision: 1, updatedAt: now,
    versions: [{ version: "1.0.0", contentSha256: current.sha256, installedAt: now, sourceLabel: "Fixture" }] };
  const listeners = new Set<(event: PluginEvent) => void>();
  let installed = true;
  const plugins = { list: vi.fn(async () => installed ? [structuredClone(entry)] : []),
    package: vi.fn(async (_id: string, hash: string) => structuredClone(packages.get(hash)!)),
    onEvent: vi.fn((listener: (event: PluginEvent) => void) => { listeners.add(listener); return () => { listeners.delete(listener); }; }) };
  const state = { value: 0, log: [] as string[], fail: false }, app = new EventEmitter(), windows: object[] = [{ id: "first-window" }];
  const created = new EventEmitter();
  const statePath = join(directory, "private", "settings.json");
  const bindings = { state, cloud: { run: () => "original" } };
  const options = { plugins, statePath, services: () => bindings, app,
    windows: { all: () => windows, subscribe: (listener: (window: unknown) => void) => { created.on("window", listener); return () => { created.removeListener("window", listener); }; } },
    admit: vi.fn(async (_bytes: number, _purpose: string) => undefined), checkWrite: vi.fn(async (_bytes: number) => undefined) };
  const service = new PluginApplicationService(options); services.push(service); await service.initialize();
  const emit = () => { for (const listener of listeners) listener({ type: "catalog", pluginId: entry.pluginId,
    contentSha256: entry.activeContentSha256, catalogRevision: ++entry.revision, at: now }); };
  const request = (overrides: Partial<PluginApplicationConfigureRequest> = {}): PluginApplicationConfigureRequest => ({ pluginId: entry.pluginId,
    contentSha256: current.sha256, expectedRevision: 0, selections: modules.map(module => ({ moduleId: module.id, enabled: true, values: { value: 7 } })), ...overrides });
  return { directory, service, options, plugins, entry, state, app, windows, created, statePath, bindings, emit, request,
    hash: () => current.sha256,
    disable: () => { entry.enabled = false; emit(); }, enable: () => { entry.enabled = true; emit(); },
    remove: () => { installed = false; emit(); },
    replace: (next = [definition('module.exports.activate=ctx=>{ctx.services.state.value=99;};')]) => {
      current = canonicalPluginPackage(packageValue(next)); packages.set(current.sha256, current.package);
      entry.activeContentSha256 = current.sha256; entry.versions.push({ version: "1.0.0", contentSha256: current.sha256, installedAt: now, sourceLabel: "Edit" }); emit();
    } };
}

describe("application module declarations", () => {
  it("preserves omitted-field canonical hashes and never evaluates source during normalization", () => {
    const old = canonicalPluginPackage(packageValue());
    expect(old.package.manifest).not.toHaveProperty("applicationModules");
    expect(canonicalPluginPackage(JSON.parse(old.json)).sha256).toBe(old.sha256);
    const next = canonicalPluginPackage(packageValue([definition("throw new Error('source must not run while importing')\r\n")]));
    expect(next.sha256).not.toBe(old.sha256);
    expect(next.package.manifest.applicationModules?.[0]?.source).not.toContain("\r");
    expect(canonicalPluginPackage(JSON.parse(next.json)).sha256).toBe(next.sha256);
  });
  it("validates local schemas/defaults and supports concise module declarations", () => {
    expect(normalizePluginApplicationModule({ ...definition(), settingsSchema: undefined, defaults: undefined })).toMatchObject({
      language: "javascript", defaults: {}, settingsSchema: { type: "object", additionalProperties: true } });
    for (const patch of [{ language: "python" }, { source: "x\0" }, { defaults: { value: "7" } },
      { settingsSchema: { type: "object", $ref: "https://not-a-local-reference.invalid" } }])
      expect(() => normalizePluginApplicationModule({ ...definition(), ...patch })).toThrow();
    expect(() => canonicalPluginPackage(packageValue([definition(), definition()]))).toThrow(/unique|duplicate/i);
  });
});

describe("explicit full-application lifecycle", () => {
  it("starts Off; opening or saving disabled code never runs it", async () => {
    const f = await fixture();
    expect(await f.service.inspect(f.entry.pluginId, f.hash())).toMatchObject({ revision: 0, effective: false,
      selections: [{ moduleId: "application-mode", enabled: false, values: { value: 1 } }] });
    await f.service.configure(f.request({ selections: [{ moduleId: "application-mode", enabled: false, values: { value: 7 } }] }));
    expect(f.state.log).toEqual([]); expect(f.state.value).toBe(0);
  });
  it("runs explicit globally enabled code with real services, Node require and typed invocation", async () => {
    const f = await fixture();
    const snapshot = await f.service.configure(f.request());
    expect(snapshot).toMatchObject({ effective: true, revision: 1 }); expect(snapshot).not.toHaveProperty("nativeCodeApprovalRequired");
    expect(f.state.value).toBe(7);
    await expect(f.service.invoke({ pluginId: f.entry.pluginId, contentSha256: f.hash(), moduleId: "application-mode", action: "inspect", args: { optional: true } }))
      .resolves.toEqual({ action: "inspect", args: { optional: true }, value: 7, platform: "b", module: "application-mode" });
    await f.service.revoke(f.entry.pluginId, f.hash(), 1);
    expect(f.state.value).toBe(0); expect(f.state.log).toEqual(["activate", "dispose"]);
  });
  it("keeps full-app selections dormant while global access is off, then reconciles global disable", async () => {
    const f = await fixture([definition()], false);
    expect(await f.service.configure(f.request())).toMatchObject({ effective: false }); expect(f.state.value).toBe(0);
    f.enable(); await f.service.inspect(f.entry.pluginId, f.hash()); expect(f.state.value).toBe(7);
    f.disable(); const snapshot = await f.service.inspect(f.entry.pluginId, f.hash());
    expect(snapshot.effective).toBe(false); expect(f.state.value).toBe(0);
    await expect(f.service.invoke({ pluginId: f.entry.pluginId, contentSha256: f.hash(), moduleId: "application-mode", action: "inspect" })).rejects.toThrow(/not currently enabled/);
  });
  it("binds state to exact source hash and retires the old version without enabling a new one", async () => {
    const f = await fixture(); await f.service.configure(f.request()); const old = f.hash();
    f.replace();
    expect(await f.service.inspect(f.entry.pluginId, f.hash())).toMatchObject({ effective: false, revision: 0 });
    expect(f.state.value).toBe(0);
    await expect(f.service.invoke({ pluginId: f.entry.pluginId, contentSha256: old, moduleId: "application-mode", action: "inspect" })).rejects.toThrow(/not currently enabled/);
    f.remove(); await expect(f.service.inspect(f.entry.pluginId, old)).rejects.toThrow(/not installed/);
  });
  it("uses CAS and persists private settings without copying source or capabilities into them", async () => {
    const f = await fixture(); const first = f.service.configure(f.request()), stale = f.service.configure(f.request());
    await expect(first).resolves.toMatchObject({ revision: 1 }); await expect(stale).rejects.toThrow(/changed elsewhere/);
    const text = await readFile(f.statePath, "utf8");
    expect(text).not.toContain("module.exports"); expect(text).not.toContain("approval");
    expect(JSON.parse(text).records[0]).toMatchObject({ contentSha256: f.hash(), revision: 1 });
    if (process.platform !== "win32") {
      expect((await stat(f.statePath)).mode & 0o777).toBe(0o600);
      expect((await stat(join(f.directory, "private"))).mode & 0o777).toBe(0o700);
    }
    await f.service.close();
    const reopened = new PluginApplicationService(f.options); services.push(reopened); await reopened.initialize();
    expect(f.state.value).toBe(7); expect((await reopened.inspect(f.entry.pluginId, f.hash())).revision).toBe(1);
  });
  it("validates complete settings before changing state or starting code", async () => {
    const f = await fixture();
    for (const patch of [{ selections: [] }, { selections: [{ moduleId: "unknown", enabled: true, values: { value: 1 } }] },
      { selections: [{ moduleId: "application-mode", enabled: true, values: { value: "wrong" } }] }])
      await expect(f.service.configure(f.request(patch as Partial<PluginApplicationConfigureRequest>))).rejects.toThrow();
    expect(f.state.value).toBe(0); expect(f.state.log).toEqual([]);
    expect((await f.service.inspect(f.entry.pluginId, f.hash())).revision).toBe(0);
  });
  it("cleans partial activation in reverse order and redacts source failures without repeatedly executing them", async () => {
    const f = await fixture([definition(`ctx.patch(ctx.services.state,"value",42);
      module.exports.activate=ctx=>{ctx.onCleanup(()=>ctx.services.state.log.push("cleanup")); throw new Error("PRIVATE_SOURCE_SECRET");};`)]);
    const snapshot = await f.service.configure(f.request()); expect(snapshot.effective).toBe(false);
    expect(snapshot.detail).toMatch(/failed/); expect(JSON.stringify(snapshot)).not.toContain("PRIVATE_SOURCE_SECRET");
    expect(f.state.value).toBe(0); expect(f.state.log).toEqual(["cleanup"]);
    await f.service.inspect(f.entry.pluginId, f.hash()); expect(f.state.log).toEqual(["cleanup"]);
  });
  it("keeps layered patches valid when a lower module is disabled first", async () => {
    const f = await fixture([definition('module.exports.activate=ctx=>ctx.patch(ctx.services.state,"value",10);', "first"),
      definition('module.exports.activate=ctx=>ctx.patch(ctx.services.state,"value",20);', "second")]);
    await f.service.configure(f.request()); expect(f.state.value).toBe(20);
    await f.service.configure(f.request({ expectedRevision: 1, selections: [{ moduleId: "first", enabled: false, values: { value: 7 } },
      { moduleId: "second", enabled: true, values: { value: 7 } }] }));
    expect(f.state.value).toBe(20);
    await f.service.revoke(f.entry.pluginId, f.hash(), 2); expect(f.state.value).toBe(0);
  });
  it("managed wrappers stop calling a disabled lower wrapper without clobbering the upper one", async () => {
    const f = await fixture([definition('module.exports.activate=ctx=>{ctx.wrap(ctx.services.cloud,"run", original=>()=>original()+"+A");};', "first"),
      definition('module.exports.activate=ctx=>{ctx.wrap(ctx.services.cloud,"run", original=>()=>original()+"+B");};', "second")]);
    await f.service.configure(f.request()); expect(f.bindings.cloud.run()).toBe("original+A+B");
    await f.service.configure(f.request({ expectedRevision: 1, selections: [{ moduleId: "first", enabled: false, values: { value: 7 } },
      { moduleId: "second", enabled: true, values: { value: 7 } }] }));
    expect(f.bindings.cloud.run()).toBe("original+B");
    await f.service.revoke(f.entry.pluginId, f.hash(), 2); expect(f.bindings.cloud.run()).toBe("original");
  });
  it("restores wrappers and absent attributes without undoing unrelated direct mutations", async () => {
    const f = await fixture([definition(`module.exports.activate=ctx=>{
      ctx.wrap(ctx.services.cloud,"run", original=>()=>original()+"+addon");
      ctx.patch(ctx.services.cloud,"added",123);
    };`)]);
    await f.service.configure(f.request()); expect(f.bindings.cloud.run()).toBe("original+addon");
    expect(f.bindings.cloud).toHaveProperty("added", 123);
    f.state.value = 17;
    await f.service.revoke(f.entry.pluginId, f.hash(), 1);
    expect(f.bindings.cloud.run()).toBe("original"); expect(f.bindings.cloud).not.toHaveProperty("added"); expect(f.state.value).toBe(17);
  });
  it("binds existing and future windows plus app events and removes listeners on disable", async () => {
    const f = await fixture([definition(`module.exports.activate=ctx=>{
      ctx.on("custom",value=>ctx.services.state.log.push(value));
      ctx.onWindow(window=>ctx.services.state.log.push(window.id));
    };`)]);
    await f.service.configure(f.request()); await Promise.resolve();
    const second = { id: "second-window" }; f.windows.push(second); f.created.emit("window", second); f.app.emit("custom", "event"); await Promise.resolve(); await Promise.resolve();
    expect(f.state.log).toEqual(["first-window", "second-window", "event"]);
    await f.service.revoke(f.entry.pluginId, f.hash(), 1);
    expect(f.app.listenerCount("custom")).toBe(0); expect(f.created.listenerCount("window")).toBe(0);
  });
  it("does not activate source after shutdown starts during resource admission", async () => {
    const f = await fixture(); let entered!: () => void, release!: () => void;
    const pending = new Promise<void>(resolve => { entered = resolve; }), gate = new Promise<void>(resolve => { release = resolve; });
    f.options.admit.mockImplementation(async (_bytes, purpose) => { if (purpose === "activate trusted application module") { entered(); await gate; } });
    const configure = f.service.configure(f.request()); await pending;
    const close = f.service.close(); release();
    await configure; await close;
    expect(f.state.log).toEqual([]); expect(f.state.value).toBe(0);
  });
  it("retires failed event callbacks without leaking their private errors or repeatedly reactivating", async () => {
    const f = await fixture([definition('module.exports.activate=ctx=>{ctx.on("custom",()=>{throw new Error("PRIVATE_EVENT");});};')]);
    await f.service.configure(f.request()); f.app.emit("custom"); await Promise.resolve(); await Promise.resolve();
    const snapshot = await f.service.inspect(f.entry.pluginId, f.hash());
    expect(snapshot.effective).toBe(false); expect(snapshot.detail).toContain("failed");
    expect(JSON.stringify(snapshot)).not.toContain("PRIVATE_EVENT");
    expect(f.app.listenerCount("custom")).toBe(0);
  });
  it("holds cleanup failures for exact retry instead of reporting a finished teardown", async () => {
    const f = await fixture([definition('module.exports.activate=ctx=>()=>{if(ctx.services.state.fail)throw new Error("PRIVATE");ctx.services.state.log.push("retired");};')]);
    await f.service.configure(f.request()); f.state.fail = true;
    await expect(f.service.revoke(f.entry.pluginId, f.hash(), 1)).rejects.toThrow(/cleanup is incomplete/);
    f.state.fail = false;
    expect((await f.service.inspect(f.entry.pluginId, f.hash())).effective).toBe(false);
    expect(f.state.log).toEqual(["retired"]);
  });
  it("a current human revoke aborts an invoke waiting for its signal, but a stale revoke cannot", async () => {
    const f = await fixture([definition(`module.exports.activate=ctx=>()=>ctx.services.state.log.push("disposed");
      module.exports.invoke=ctx=>new Promise(resolve=>{
        ctx.services.cloud.run();
        ctx.signal.addEventListener("abort",()=>{ctx.services.state.log.push("aborted");resolve("stopped");},{once:true});
      });`)]);
    let entered!: () => void;
    const started = new Promise<void>(resolve => { entered = resolve; });
    f.bindings.cloud.run = () => { entered(); return "started"; };
    await f.service.configure(f.request());
    const running = f.service.invoke({ pluginId: f.entry.pluginId, contentSha256: f.hash(), moduleId: "application-mode", action: "wait" }).catch(error => error as Error);
    await started;
    await expect(f.service.revoke(f.entry.pluginId, f.hash(), 0)).rejects.toThrow(/changed elsewhere/);
    expect(f.state.log).toEqual([]);
    const disabled = f.service.revoke(f.entry.pluginId, f.hash(), 1);
    await expect(running).resolves.toBeInstanceOf(Error);
    await expect(disabled).resolves.toMatchObject({ effective: false, revision: 2, selections: [{ enabled: false }] });
    expect(f.state.log).toEqual(["aborted", "disposed"]);
  });
  it("changed private settings cannot authorize an early abort from a stale UI snapshot", async () => {
    const f = await fixture([definition(`module.exports.activate=()=>{};
      module.exports.invoke=ctx=>new Promise(resolve=>{
        ctx.services.cloud.run();
        ctx.signal.addEventListener("abort",()=>{ctx.services.state.log.push("aborted");resolve(null);},{once:true});
      });`)]);
    let entered!: () => void;
    const started = new Promise<void>(resolve => { entered = resolve; });
    f.bindings.cloud.run = () => { entered(); return "started"; };
    await f.service.configure(f.request());
    const running = f.service.invoke({ pluginId: f.entry.pluginId, contentSha256: f.hash(), moduleId: "application-mode", action: "wait" }).catch(error => error as Error);
    await started;
    const changed = JSON.parse(await readFile(f.statePath, "utf8")); changed.records[0].revision = 2;
    await writeFile(f.statePath, JSON.stringify(changed));
    await expect(f.service.revoke(f.entry.pluginId, f.hash(), 1)).rejects.toThrow(/changed elsewhere/);
    expect(f.state.log).toEqual([]);
    const closed = f.service.close(); await running; await closed;
    expect(f.state.log).toEqual(["aborted"]);
  });
  it("failed disable persistence cannot resurrect the revision already stopped by a valid human revoke", async () => {
    const f = await fixture(); await f.service.configure(f.request());
    f.options.checkWrite.mockRejectedValueOnce(new Error("Fixture storage unavailable"));
    await expect(f.service.revoke(f.entry.pluginId, f.hash(), 1)).rejects.toThrow(/storage unavailable/);
    expect(f.state.log).toEqual(["activate", "dispose"]); expect(f.state.value).toBe(0);
    expect(await f.service.inspect(f.entry.pluginId, f.hash())).toMatchObject({ effective: false, revision: 1 });
    expect(f.state.log).toEqual(["activate", "dispose"]);
    await expect(f.service.revoke(f.entry.pluginId, f.hash(), 1)).resolves.toMatchObject({ effective: false, revision: 2 });
  });
  it("a queued callback retirement cannot delete a newer session installed at the same module key", async () => {
    const f = await fixture([definition(`module.exports.activate=ctx=>{
      ctx.services.state.log.push("activate:"+ctx.settings.value);
      ctx.on("custom",async()=>{ctx.services.cloud.run();await ctx.services.cloud.wait();throw new Error("retire old callback");});
      return ()=>ctx.services.state.log.push("dispose:"+ctx.settings.value);
    };`)]);
    let entered!: () => void, release!: () => void;
    const started = new Promise<void>(resolve => { entered = resolve; }), gate = new Promise<void>(resolve => { release = resolve; });
    f.bindings.cloud.run = () => { entered(); return "started"; };
    Object.assign(f.bindings.cloud, { wait: () => gate });
    await f.service.configure(f.request()); f.app.emit("custom"); await started;
    const changed = f.service.configure(f.request({ expectedRevision: 1, selections: [{ moduleId: "application-mode", enabled: true, values: { value: 8 } }] }));
    release(); await changed;
    await expect(f.service.inspect(f.entry.pluginId, f.hash())).resolves.toMatchObject({ effective: true, revision: 2 });
    expect(f.state.log).toEqual(["activate:7", "dispose:7", "activate:8"]);
    expect(f.app.listenerCount("custom")).toBe(1);
  });
  it("denies post-close actions and never executes a malformed state file", async () => {
    const f = await fixture(); await f.service.configure(f.request());
    await writeFile(f.statePath, '"PRIVATE_SETTING_SECRET"');
    await expect(f.service.inspect(f.entry.pluginId, f.hash())).resolves.toMatchObject({ effective: false, detail: expect.stringContaining("unreadable"), recoveryToken: expect.stringMatching(/^[0-9a-f]{64}$/) });
    await f.service.close(); expect(f.state.value).toBe(0);
    await expect(f.service.inspect(f.entry.pluginId, f.hash())).rejects.toThrow(/closed/);
  });
  it.skipIf(process.platform === "win32")("rejects settings symlinks without reading the target", async () => {
    const f = await fixture(); await f.service.configure(f.request()); await f.service.close();
    const target = join(f.directory, "outside.json"); await writeFile(target, "PRIVATE_TARGET"); await rm(f.statePath); await symlink(target, f.statePath);
    const reopened = new PluginApplicationService(f.options); services.push(reopened);
    await expect(reopened.initialize()).resolves.toBeUndefined();
    expect(await reopened.inspect(f.entry.pluginId, f.hash())).toMatchObject({ effective: false, detail: expect.stringContaining("unreadable") });
    expect(await readFile(target, "utf8")).toBe("PRIVATE_TARGET");
  });
  it("launch safe mode keeps enabled preferences readable and disableable without executing source", async () => {
    const f = await fixture(); await f.service.configure(f.request()); await f.service.close();
    f.state.log = [];
    vi.stubEnv("OMNI_DISABLE_APPLICATION_ADDONS", "1");
    try {
      const safe = new PluginApplicationService(f.options); services.push(safe); await safe.initialize();
      const snapshot = await safe.inspect(f.entry.pluginId, f.hash());
      expect(snapshot).toMatchObject({ effective: false, revision: 1, selections: [{ enabled: true }], detail: expect.stringContaining("safe mode") });
      expect(f.state.log).toEqual([]); expect(f.state.value).toBe(0);
      expect(await safe.revoke(f.entry.pluginId, f.hash(), 1)).toMatchObject({ revision: 2, effective: false, selections: [{ enabled: false }] });
      expect(f.state.log).toEqual([]);
    } finally { vi.unstubAllEnvs(); }
  });
  it("fails closed on corrupt startup settings and explicitly resets only after making a private recovery backup", async () => {
    const f = await fixture(); await f.service.configure(f.request()); await f.service.close(); f.state.log = [];
    const corrupt = '"PRIVATE_CORRUPT_SETTINGS"'; await writeFile(f.statePath, corrupt);
    const recovering = new PluginApplicationService(f.options); services.push(recovering);
    await expect(recovering.initialize()).resolves.toBeUndefined();
    const snapshot = await recovering.inspect(f.entry.pluginId, f.hash());
    expect(snapshot.effective).toBe(false); expect(f.state.log).toEqual([]);
    expect(JSON.stringify(snapshot)).not.toContain("PRIVATE_CORRUPT_SETTINGS");
    await expect(recovering.reset({ expectedRecoveryToken: "0".repeat(64) })).rejects.toThrow(/changed/);
    expect(await readFile(f.statePath, "utf8")).toBe(corrupt);
    const reset = await recovering.reset({ expectedRecoveryToken: snapshot.recoveryToken! });
    expect(await readFile(reset.backupPath, "utf8")).toBe(corrupt);
    expect(JSON.parse(await readFile(f.statePath, "utf8")).records).toEqual([]);
    expect(await recovering.inspect(f.entry.pluginId, f.hash())).toMatchObject({ effective: false, revision: 0, selections: [{ enabled: false }] });
    expect(f.state.log).toEqual([]);
  });
});
