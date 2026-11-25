/** Native enablement/storage/dispatch source tests only: no Python, neural worker, or brain is run. */
import { cp, lstat, mkdtemp, mkdir, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, describe, expect, it, vi } from "vitest";
import { canonicalPluginPackage } from "../src/main/pluginCatalog";
import { PluginBackendService, BACKEND_CONFIGURATION_NAMESPACE, BACKEND_CONFIGURATION_KEY } from "../src/main/pluginBackendService";
import { PluginRuntimeStore, PLUGIN_RUNTIME_WORKSPACE } from "../src/main/pluginRuntimeStore";
import { backendModuleSourceSha256, normalizePluginBackendModule } from "../src/main/pluginBackendValidation";
import { runtimeHash, runtimeJson } from "../src/main/pluginRuntimeValidation";
import { sqliteFilename } from "../src/main/sqliteFilename";
import type { PluginBackendConfigureRequest, PluginBackendEnvelope, PluginBackendModuleDefinition } from "../src/shared/pluginBackend";
import type { PluginCatalogEntry, PluginInstanceAccess } from "../src/shared/plugins";

const roots: string[] = [], services: PluginBackendService[] = [];
afterEach(async () => { for (const service of services.splice(0)) await service.dispose(); for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const module = (source = "def activate(ctx):\n    import os\n    import torch\n"): PluginBackendModuleDefinition => ({
  id: "learning-mode", title: "Learning mode", description: "Native fixture source, never executed.", language: "python", source,
  settingsSchema: { type: "object", properties: { freeze: { type: "boolean" }, branches: { type: "integer", minimum: 1, maximum: 16 }, damping: { type: "number" } }, required: ["freeze", "branches", "damping"], additionalProperties: false },
  defaults: { freeze: false, branches: 4, damping: 1e-7 }
});
const packageValue = (definition?: PluginBackendModuleDefinition) => ({ format: "omni-plugin-package", formatVersion: 1, manifest: {
  id: "fixture.backend", version: "1.0.0", name: "Fixture", description: "Bounded native fixture", author: "Test", license: "MIT", documentation: "Native code documentation.",
  capabilities: [], tools: [], panels: [], themes: [], trainingFormats: [], ...(definition ? { backendModules: [definition] } : {})
} });
async function fixture() {
  const directory = await mkdtemp(join(tmpdir(), "omni-backend-fixture-")); roots.push(directory);
  const brainRoot = join(directory, "owner"); await mkdir(brainRoot);
  let current = canonicalPluginPackage(packageValue(module()));
  const entry: PluginCatalogEntry = { pluginId: "fixture.backend", name: "Fixture", description: "Source fixture", enabled: true, activeVersion: "1.0.0", activeContentSha256: current.sha256, revision: 3, updatedAt: "2026-10-25T00:00:00Z", versions: [{ version: "1.0.0", contentSha256: current.sha256, installedAt: "2026-10-25T00:00:00Z", sourceLabel: "Fixture" }] };
  const packages = new Map([[current.sha256, current.package]]);
  const access: PluginInstanceAccess = { brainId: "owner", pluginId: entry.pluginId, contentSha256: current.sha256, enabled: true, capabilities: [], toolPermissions: [], revision: 5, updatedAt: entry.updatedAt };
  const plugins = { list: vi.fn(async () => [structuredClone(entry)]), instance: vi.fn(async (brainId: string) => ({ ...structuredClone(access), brainId })), package: vi.fn(async (_pluginId: string, sha256?: string) => packages.get(sha256 ?? current.sha256) ?? current.package) };
  const assertConfigurable = vi.fn(async () => undefined), checkTransfer = vi.fn(async () => undefined), checkDisk = vi.fn(async () => undefined);
  const options = { plugins, installationRoot: join(directory, "private"), brainRoot: (id: string) => join(directory, id), assertConfigurable, checkTransfer, checkDisk };
  const service = new PluginBackendService(options); services.push(service);
  const request = (overrides: Partial<PluginBackendConfigureRequest> = {}): PluginBackendConfigureRequest => ({ brainId: "owner", pluginId: entry.pluginId, contentSha256: current.sha256,
    expectedRevision: 0, selections: [{ moduleId: "learning-mode", enabled: true, values: { freeze: true, branches: 8, damping: 1e-7 } }], ...overrides });
  return { service, options, directory, brainRoot, entry, access, plugins, request, assertConfigurable, checkTransfer, checkDisk,
    sha: () => current.sha256, replace: () => { current = canonicalPluginPackage(packageValue(module("def activate(ctx):\n    pass\n"))); packages.set(current.sha256, current.package); entry.versions.push({ version: "1.0.0", contentSha256: current.sha256, installedAt: entry.updatedAt, sourceLabel: "Fixture edit" }); entry.activeContentSha256 = current.sha256; access.contentSha256 = current.sha256; entry.revision++; access.revision++; } };
}
async function legacyFixture(approved: boolean, existingStore = true) {
  const f = await fixture(), store = await PluginRuntimeStore.open(f.brainRoot, "owner", { create: true });
  try { await store!.put(f.sha(), BACKEND_CONFIGURATION_NAMESPACE, BACKEND_CONFIGURATION_KEY,
    { format: "omni-trusted-backend-settings", version: 1, selections: f.request().selections }, 0); }
  finally { store!.close(); }
  const path = join(f.options.installationRoot, "native-backend-approvals.sqlite3");
  if (existingStore) {
    await mkdir(f.options.installationRoot);
    const db = new DatabaseSync(sqliteFilename(path), { allowExtension: false });
    try {
      db.exec("CREATE TABLE approvals(brain_id TEXT NOT NULL,plugin_id TEXT NOT NULL,plugin_hash TEXT NOT NULL,PRIMARY KEY(brain_id,plugin_id,plugin_hash))");
      db.exec("CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT NOT NULL)");
      db.prepare("INSERT INTO meta VALUES('format',?)").run("omni-device-native-backend-approvals-1");
      if (approved) db.prepare("INSERT INTO approvals VALUES(?,?,?)").run("owner", f.entry.pluginId, f.sha());
    } finally { db.close(); }
  }
  return { ...f, path };
}

describe("trusted native backend declarations", () => {
  it("preserves preexisting package hashes and keeps native source immutable but never imports it", () => {
    const old = canonicalPluginPackage(packageValue()); expect(old.json).toBe(runtimeJson(packageValue())); expect(old.package.manifest).not.toHaveProperty("backendModules");
    const next = canonicalPluginPackage(packageValue(module("raise RuntimeError('must not execute during import')\r\n")));
    expect(next.sha256).not.toBe(old.sha256); expect(next.package.manifest.backendModules?.[0]?.source.endsWith("\n")).toBe(true);
    expect(next.package.manifest.backendModules?.[0]?.source).not.toContain("\r");
    expect(backendModuleSourceSha256("print('native')")).toBe(runtimeHash("print('native')"));
  });
  it("honors locally validated author schemas without coercion, remote references, or unsafe keys", () => {
    const base = module();
    expect(() => normalizePluginBackendModule({ ...base, defaults: { ...base.defaults, branches: "8" } })).toThrow(/schema/);
    expect(() => normalizePluginBackendModule({ ...base, defaults: { ...base.defaults, extra: true } })).toThrow(/schema/);
    expect(() => normalizePluginBackendModule({ ...base, settingsSchema: { type: "object", additionalProperties: false, $ref: "https://example.invalid/schema" } })).toThrow(/local/);
    expect(normalizePluginBackendModule({ ...base, settingsSchema: { type: "object", additionalProperties: true }, defaults: { newMode: { arbitrary: "author-owned" } } }).defaults).toEqual({ newMode: { arbitrary: "author-owned" } });
    expect(() => normalizePluginBackendModule({ ...base, settingsSchema: { type: "object", additionalProperties: false, $async: true } })).toThrow(/synchronous/);
    expect(() => normalizePluginBackendModule({ ...base, extra: "unknown" })).toThrow(/unsupported/);
    expect(() => normalizePluginBackendModule({ ...base, source: "# lone surrogate \ud800" })).toThrow(/UTF-8/);
    const schema = { type: "object", properties: { id: { type: "string" } }, additionalProperties: false };
    expect(normalizePluginBackendModule({ ...base, settingsSchema: schema, defaults: { id: "legitimate setting" } }).defaults).toEqual({ id: "legitimate setting" });
  });
});

describe("per-brain exact-code native authority", () => {
  it("starts off without an approval step and enables only explicitly selected modules", async () => {
    const f = await fixture();
    expect(await f.service.inspect("owner", f.entry.pluginId, f.sha())).toMatchObject({ revision: 0, nativeCodeApprovalRequired: false, nativeCodeApproved: false, effective: false, selections: [{ enabled: false }] });
    const params = { brainId: "owner", text: "inert request" };
    expect(await f.service.requestParameters("chat", params)).toBe(params);
    expect(await f.service.configure(f.request())).toMatchObject({ revision: 1, nativeCodeApprovalRequired: false, nativeCodeApproved: true, effective: true });
    expect(await f.service.requestParameters("chat", params)).toHaveProperty("trustedBackendExtensions");
  });
  it("dispatches exact enabled active code without a review flag and hashes real settings including small numeric values", async () => {
    const f = await fixture(); await f.service.configure(f.request());
    const params = { brainId: "owner", text: "inert" }, output = await f.service.requestParameters("chat", params);
    expect(params).not.toHaveProperty("trustedBackendExtensions");
    const envelope = output.trustedBackendExtensions as PluginBackendEnvelope;
    expect(envelope.descriptors).toEqual([{ pluginId: f.entry.pluginId, contentSha256: f.sha(), moduleId: "learning-mode", language: "python", source: module().source,
      sourceSha256: runtimeHash(module().source), catalogRevision: 3, instanceRevision: 5, configurationRevision: 1, settings: { freeze: true, branches: 8, damping: 1e-7 } }]);
    const { canonicalJson, sha256, ...body } = envelope;
    expect(canonicalJson).toBe(runtimeJson(body)); expect(sha256).toBe(runtimeHash(canonicalJson)); expect(JSON.parse(canonicalJson)).toEqual(body);
    expect(f.checkTransfer).toHaveBeenCalledWith("owner", Buffer.byteLength(canonicalJson) * 2, undefined);
    for (const method of ["query_whole_brain", "state", "health", "router_activity", "cancel", "configure_video_runtime"]) expect(await f.service.requestParameters(method, params)).toBe(params);
  });
  it("uses normal enablement for copied or inherited settings without a second device-local approval", async () => {
    const f = await fixture(); await f.service.configure(f.request());
    await cp(f.brainRoot, join(f.directory, "copy"), { recursive: true });
    const copiedStore = await PluginRuntimeStore.open(join(f.directory, "copy"), "owner"); await copiedStore!.rekey("copy"); copiedStore!.close();
    const copied = await f.service.inspect("copy", f.entry.pluginId, f.sha());
    expect(copied).toMatchObject({ revision: 1, nativeCodeApprovalRequired: false, nativeCodeApproved: true, effective: true, selections: [{ enabled: true }] });
    expect(await f.service.requestParameters("train", { brainId: "copy" })).toHaveProperty("trustedBackendExtensions");
    const bytes = await readFile(join(f.brainRoot, PLUGIN_RUNTIME_WORKSPACE)); expect(bytes.includes(Buffer.from("native-backend-approvals"))).toBe(false); expect(bytes.includes(Buffer.from("approveNativeCode"))).toBe(false);
    const otherDevice = new PluginBackendService({ ...f.options, installationRoot: join(f.directory, "other-device") }); services.push(otherDevice);
    expect(await otherDevice.inspect("owner", f.entry.pluginId, f.sha())).toMatchObject({ revision: 1, nativeCodeApprovalRequired: false, nativeCodeApproved: true, effective: true });
    await f.service.dispose();
    const reopened = new PluginBackendService(f.options); services.push(reopened);
    expect(await reopened.inspect("owner", f.entry.pluginId, f.sha())).toMatchObject({ revision: 1, nativeCodeApproved: true, effective: true });
    // Removing the obsolete approval mechanism must never turn a saved Off
    // selection back on, including after another device or session opens it.
    await reopened.revoke("copy", f.entry.pluginId, f.sha(), 1);
    expect(await otherDevice.inspect("copy", f.entry.pluginId, f.sha())).toMatchObject({ revision: 2, nativeCodeApprovalRequired: false,
      nativeCodeApproved: false, effective: false, selections: [{ enabled: false }] });
    expect(await otherDevice.requestParameters("train", { brainId: "copy" })).not.toHaveProperty("trustedBackendExtensions");
  });
  it("disable is revision-bound, keeps values, and a new source hash starts off", async () => {
    const f = await fixture(); await f.service.configure(f.request({ approveNativeCode: true }));
    await expect(f.service.revoke("owner", f.entry.pluginId, f.sha(), 0)).rejects.toThrow(/changed/);
    expect(await f.service.revoke("owner", f.entry.pluginId, f.sha(), 1)).toMatchObject({ revision: 2, nativeCodeApproved: false, effective: false, selections: [{ enabled: false, values: { freeze: true, branches: 8, damping: 1e-7 } }] });
    expect(await f.service.requestParameters("chat", { brainId: "owner" })).not.toHaveProperty("trustedBackendExtensions");
    await expect(f.service.configure(f.request({ expectedRevision: 1, approveNativeCode: true }))).rejects.toThrow(/changed/);
    await f.service.configure(f.request({ expectedRevision: 2, approveNativeCode: true }));
    const previousHash = f.sha(); f.replace();
    await expect(f.service.inspect("owner", f.entry.pluginId, previousHash)).rejects.toThrow(/version changed/);
    expect(await f.service.inspect("owner", f.entry.pluginId, f.sha())).toMatchObject({ revision: 0, nativeCodeApproved: false, effective: false });
    expect(await f.service.requestParameters("chat", { brainId: "owner" })).not.toHaveProperty("trustedBackendExtensions");
  });
  it("lets humans edit dormant settings but requires both master and instance enabled exact versions", async () => {
    const f = await fixture(); f.entry.enabled = false;
    expect(await f.service.configure(f.request({ approveNativeCode: true }))).toMatchObject({ revision: 1, nativeCodeApproved: true, effective: false });
    expect(await f.service.requestParameters("ingest", { brainId: "owner" })).not.toHaveProperty("trustedBackendExtensions");
    f.entry.enabled = true; f.entry.revision++; f.access.enabled = false; f.access.revision++;
    expect(await f.service.requestParameters("ingest", { brainId: "owner" })).not.toHaveProperty("trustedBackendExtensions");
    f.access.enabled = true; f.access.contentSha256 = "b".repeat(64); f.access.revision++;
    expect(await f.service.requestParameters("ingest", { brainId: "owner" })).not.toHaveProperty("trustedBackendExtensions");
    f.access.contentSha256 = f.sha(); f.access.revision++;
    expect(await f.service.requestParameters("ingest", { brainId: "owner" })).toHaveProperty("trustedBackendExtensions");
  });
  it("serializes concurrent configuration CAS and refuses edits at a live neural boundary", async () => {
    const f = await fixture();
    const results = await Promise.allSettled([f.service.configure(f.request()), f.service.configure(f.request())]);
    expect(results.filter(result => result.status === "fulfilled")).toHaveLength(1); expect(results.filter(result => result.status === "rejected")).toHaveLength(1);
    f.assertConfigurable.mockRejectedValue(new Error("brain busy"));
    await expect(f.service.configure(f.request({ expectedRevision: 1, approveNativeCode: true }))).rejects.toThrow(/brain busy/);
    expect(await f.service.inspect("owner", f.entry.pluginId, f.sha())).toMatchObject({ revision: 1, nativeCodeApproved: true });
  });
  it("rechecks all source and permission revisions after awaited transfer admission", async () => {
    const f = await fixture(); await f.service.configure(f.request({ approveNativeCode: true }));
    f.checkTransfer.mockImplementation(async () => { f.entry.enabled = false; f.entry.revision++; });
    await expect(f.service.requestParameters("chat", { brainId: "owner" })).rejects.toThrow(/authority changed/);
    f.entry.enabled = true; f.entry.revision++; f.checkTransfer.mockImplementation(async () => { f.access.revision++; });
    await expect(f.service.requestParameters("train", { brainId: "owner" })).rejects.toThrow(/authority changed/);
  });
  it("rechecks disabled modules and configuration after admission rather than retaining an older enabled payload", async () => {
    const f = await fixture(); await f.service.configure(f.request({ approveNativeCode: true }));
    f.checkTransfer.mockImplementation(async () => { await f.service.revoke("owner", f.entry.pluginId, f.sha(), 1); });
    await expect(f.service.requestParameters("chat", { brainId: "owner" })).rejects.toThrow(/configuration changed/);
    await f.service.configure(f.request({ expectedRevision: 2, approveNativeCode: true }));
    f.checkTransfer.mockImplementation(async () => { await f.service.configure(f.request({ expectedRevision: 3 })); });
    await expect(f.service.requestParameters("chat", { brainId: "owner" })).rejects.toThrow(/configuration changed/);
  });
  it("rejects forged reserved source, mismatched immutable source, invalid settings and cancellation before dispatch", async () => {
    const f = await fixture();
    await expect(f.service.requestParameters("chat", { brainId: "owner", trustedBackendExtensions: {} })).rejects.toThrow(/trusted main/);
    const cancel = new AbortController(); cancel.abort(new Error("owned cancellation"));
    await expect(f.service.requestParameters("chat", { brainId: "owner" }, cancel.signal)).rejects.toThrow(/owned cancellation/);
    await expect(f.service.configure(f.request({ selections: [{ moduleId: "learning-mode", enabled: true, values: { ...module().defaults, branches: 99 } }] }))).rejects.toThrow(/schema/);
    f.plugins.package.mockResolvedValue(canonicalPluginPackage(packageValue(module("different source"))).package);
    await expect(f.service.inspect("owner", f.entry.pluginId, f.sha())).rejects.toThrow(/source does not match/);
  });
  it("stores backend settings in a namespace isolated from ordinary feature-runtime module IDs", async () => {
    const f = await fixture(); await f.service.configure(f.request());
    const store = await PluginRuntimeStore.open(f.brainRoot, "owner", { readOnly: true });
    try { expect(store!.value(f.sha(), BACKEND_CONFIGURATION_NAMESPACE, BACKEND_CONFIGURATION_KEY)).toMatchObject({ revision: 1, value: { selections: [{ enabled: true }] } }); store!.validate(); }
    finally { store!.close(); }
    expect(BACKEND_CONFIGURATION_NAMESPACE).not.toMatch(/^[a-z][a-z0-9-]{0,63}$/);
  });
  it("does not choose a conflicting merge parent and records an explicit new human-authored replacement", async () => {
    const f = await fixture(); await f.service.configure(f.request({ approveNativeCode: true }));
    const store = await PluginRuntimeStore.open(f.brainRoot, "owner");
    try { await store!.inheritConflict(f.sha(), BACKEND_CONFIGURATION_NAMESPACE, BACKEND_CONFIGURATION_KEY); } finally { store!.close(); }
    expect(await f.service.inspect("owner", f.entry.pluginId, f.sha())).toMatchObject({ revision: 0, effective: false, nativeCodeApproved: false,
      detail: expect.stringMatching(/no parent was chosen/), selections: [{ enabled: false }] });
    await expect(f.service.requestParameters("chat", { brainId: "owner" })).rejects.toThrow(/settings conflict/);
    expect(await f.service.revoke("owner", f.entry.pluginId, f.sha(), 0)).toMatchObject({ revision: 0, nativeCodeApproved: false, effective: false });
    expect(await f.service.configure(f.request({ approveNativeCode: true }))).toMatchObject({ revision: 1, effective: true });
    const current = await PluginRuntimeStore.open(f.brainRoot, "owner", { readOnly: true });
    try {
      current!.validate(); expect(current!.conflictCount(f.sha(), BACKEND_CONFIGURATION_NAMESPACE)).toBe(0);
      const authored = current!.history(0, 65536).events.find(event => event.kind === "human-authored-backend-settings")!;
      expect(authored.value).toMatchObject({ status: "proposed", source: { format: "omni-human-authored-backend-settings", selections: [{ enabled: true }] } });
      const record = authored.value as { source: unknown; sourceSha256: string }; expect(record.sourceSha256).toBe(runtimeHash(runtimeJson(record.source)));
    } finally { current!.close(); }
  });
  it("does not read, create or modify the retired approval store", async () => {
    const f = await fixture(); await mkdir(f.options.installationRoot);
    const path = join(f.options.installationRoot, "native-backend-approvals.sqlite3"), sentinel = "retired user-owned approval history";
    await writeFile(path, sentinel);
    await f.service.initialize(); await f.service.configure(f.request());
    expect(await f.service.requestParameters("chat", { brainId: "owner" })).toHaveProperty("trustedBackendExtensions");
    expect(await readFile(path, "utf8")).toBe(sentinel);
  });
});

describe("human manual/native add-on installation without a second approval", () => {
  it("verifies an exact manual package without running it and uses explicit enabled settings", async () => {
    const f = await fixture();
    await f.service.recordManualPackage(f.entry.pluginId, f.sha());
    expect(await f.service.inspect("owner", f.entry.pluginId, f.sha())).toMatchObject({ revision: 0, nativeCodeApprovalRequired: false, nativeCodeApproved: false, effective: false, selections: [{ enabled: false }] });
    expect(await f.service.requestParameters("chat", { brainId: "owner" })).not.toHaveProperty("trustedBackendExtensions");
    expect(await f.service.configure(f.request({ selections: [{ ...f.request().selections[0]!, enabled: false }] }))).toMatchObject({ revision: 1, nativeCodeApprovalRequired: false, nativeCodeApproved: false, effective: false });
    expect(await f.service.requestParameters("train", { brainId: "owner" })).not.toHaveProperty("trustedBackendExtensions");
    expect(await f.service.configure(f.request({ expectedRevision: 1 }))).toMatchObject({ revision: 2, nativeCodeApprovalRequired: false, nativeCodeApproved: true, effective: true });
    expect(await f.service.requestParameters("chat", { brainId: "owner" })).toHaveProperty("trustedBackendExtensions");
  });
  it("does not change enabled choices when manual source is verified and keeps disabled modules off", async () => {
    const f = await fixture();
    await f.service.configure(f.request());
    await f.service.recordManualPackage(f.entry.pluginId, f.sha());
    expect(await f.service.inspect("owner", f.entry.pluginId, f.sha())).toMatchObject({ revision: 1, nativeCodeApprovalRequired: false, nativeCodeApproved: true, effective: true, selections: [{ enabled: true }] });
    expect(await f.service.requestParameters("chat", { brainId: "owner" })).toHaveProperty("trustedBackendExtensions");
    await f.service.configure(f.request({ expectedRevision: 1 }));
    expect(await f.service.revoke("owner", f.entry.pluginId, f.sha(), 2)).toMatchObject({ revision: 3, nativeCodeApprovalRequired: false, nativeCodeApproved: false, effective: false });
    for (const method of ["chat", "train", "ingest"]) expect(await f.service.requestParameters(method, { brainId: "owner" })).not.toHaveProperty("trustedBackendExtensions");
    expect(await f.service.configure(f.request({ expectedRevision: 3 }))).toMatchObject({ revision: 4, nativeCodeApproved: true, effective: true });
  });
  it("preserves enabled settings across metadata copies without an installation-private grant", async () => {
    const f = await fixture(); await f.service.recordManualPackage(f.entry.pluginId, f.sha()); await f.service.configure(f.request());
    await cp(f.brainRoot, join(f.directory, "copy"), { recursive: true });
    const copied = await PluginRuntimeStore.open(join(f.directory, "copy"), "owner"); await copied!.rekey("copy"); copied!.close();
    expect(await f.service.inspect("copy", f.entry.pluginId, f.sha())).toMatchObject({ revision: 1, nativeCodeApprovalRequired: false, nativeCodeApproved: true, effective: true, selections: [{ enabled: true }] });
    expect(await f.service.requestParameters("chat", { brainId: "copy" })).toHaveProperty("trustedBackendExtensions");
    expect(await f.service.configure(f.request({ brainId: "copy", expectedRevision: 1 }))).toMatchObject({ revision: 2, nativeCodeApproved: true, effective: true });
    const bytes = await readFile(join(f.brainRoot, PLUGIN_RUNTIME_WORKSPACE)); expect(bytes.includes(Buffer.from("manual_packages"))).toBe(false); expect(bytes.includes(Buffer.from("nativeCodeApprovalRequired"))).toBe(false);
    const otherDevice = new PluginBackendService({ ...f.options, installationRoot: join(f.directory, "another-device") }); services.push(otherDevice);
    expect(await otherDevice.inspect("copy", f.entry.pluginId, f.sha())).toMatchObject({ revision: 2, nativeCodeApprovalRequired: false, nativeCodeApproved: true, effective: true });
    expect(await otherDevice.configure(f.request({ brainId: "copy", expectedRevision: 2 }))).toMatchObject({ revision: 3, nativeCodeApprovalRequired: false, nativeCodeApproved: true, effective: true });
  });
  it("records installed inactive versions exactly and does not trust changed code or a new checksum", async () => {
    const f = await fixture(), previous = f.sha();
    f.replace(); await f.service.recordManualPackage(f.entry.pluginId, previous);
    expect(await f.service.inspect("owner", f.entry.pluginId, f.sha())).toMatchObject({ nativeCodeApprovalRequired: false, nativeCodeApproved: false });
    const unknown = "e".repeat(64);
    await expect(f.service.recordManualPackage(f.entry.pluginId, unknown)).rejects.toThrow(/exact installed/);
    f.entry.versions.push({ version: "2.0.0", contentSha256: unknown, installedAt: f.entry.updatedAt, sourceLabel: "Unproven fixture" });
    await expect(f.service.recordManualPackage(f.entry.pluginId, unknown)).rejects.toThrow(/immutable source/);
    await f.service.recordManualPackage(f.entry.pluginId, f.sha());
    expect(await f.service.inspect("owner", f.entry.pluginId, f.sha())).toMatchObject({ nativeCodeApprovalRequired: false, nativeCodeApproved: false });
  });
  it("ignores retired device grants across reopen without migrating or changing their history", async () => {
    const f = await fixture(); await mkdir(f.options.installationRoot);
    const path = join(f.options.installationRoot, "native-backend-approvals.sqlite3"), old = new DatabaseSync(sqliteFilename(path), { allowExtension: false });
    try {
      old.exec("CREATE TABLE approvals(brain_id TEXT NOT NULL,plugin_id TEXT NOT NULL,plugin_hash TEXT NOT NULL,PRIMARY KEY(brain_id,plugin_id,plugin_hash))");
      old.exec("CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT NOT NULL)");
      old.prepare("INSERT INTO meta VALUES('format',?)").run("omni-device-native-backend-approvals-1");
      old.prepare("INSERT INTO approvals VALUES(?,?,?)").run("owner", f.entry.pluginId, f.sha());
    } finally { old.close(); }
    expect(await f.service.inspect("owner", f.entry.pluginId, f.sha())).toMatchObject({ revision: 0, nativeCodeApprovalRequired: false, nativeCodeApproved: false, effective: false });
    await f.service.recordManualPackage(f.entry.pluginId, f.sha()); await f.service.recordManualPackage(f.entry.pluginId, f.sha());
    await f.service.dispose();
    const persisted = new PluginBackendService(f.options); services.push(persisted);
    expect(await persisted.inspect("owner", f.entry.pluginId, f.sha())).toMatchObject({ nativeCodeApprovalRequired: false, nativeCodeApproved: false });
    const db = new DatabaseSync(sqliteFilename(path), { readOnly: true, allowExtension: false });
    try {
      expect(db.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='manual_packages'").get()).toBeUndefined();
      expect(Number(db.prepare("SELECT COUNT(*) AS n FROM approvals").get()?.n)).toBe(1);
    }
    finally { db.close(); }
  });
  it("rejects unsupported settings fields and leaves ordinary package imports free of approval storage", async () => {
    const f = await fixture();
    expect(() => f.service.configure({ ...f.request(), manuallyAdded: true } as PluginBackendConfigureRequest)).toThrow(/unsupported/);
    expect(() => f.service.configure({ ...f.request(), sourceLabel: "Manual import", nativeCodeApprovalRequired: false } as PluginBackendConfigureRequest)).toThrow(/unsupported/);
    await f.service.configure(f.request());
    expect(await f.service.requestParameters("chat", { brainId: "owner", manuallyAdded: true })).toHaveProperty("trustedBackendExtensions");
    expect(await f.service.inspect("owner", f.entry.pluginId, f.sha())).toMatchObject({ nativeCodeApprovalRequired: false, nativeCodeApproved: true });
    const ordinary = await fixture(), prepared = canonicalPluginPackage(packageValue());
    ordinary.entry.activeContentSha256 = prepared.sha256; ordinary.plugins.package.mockResolvedValue(prepared.package);
    await ordinary.service.recordManualPackage(ordinary.entry.pluginId, prepared.sha256);
    expect(await lstat(ordinary.options.installationRoot).catch((error: NodeJS.ErrnoException) => error.code)).toBe("ENOENT");
  });
});

describe("legacy effective-Off settings compatibility, without a new approval step", () => {
  it("keeps revoked legacy choices off until ordinary enable/save adopts version 2", async () => {
    const f = await legacyFixture(false), before = await readFile(f.path);
    expect(await f.service.inspect("owner", f.entry.pluginId, f.sha())).toMatchObject({ revision: 1,
      nativeCodeApprovalRequired: false, effective: false, selections: [{ enabled: false, values: { freeze: true, branches: 8, damping: 1e-7 } }],
      detail: expect.stringMatching(/Previously inactive/) });
    expect(await f.service.requestParameters("chat", { brainId: "owner" })).not.toHaveProperty("trustedBackendExtensions");
    expect(await f.service.configure(f.request({ expectedRevision: 1, approveNativeCode: false }))).toMatchObject({ revision: 2, effective: true });
    const store = await PluginRuntimeStore.open(f.brainRoot, "owner", { readOnly: true });
    try { expect(store!.value(f.sha(), BACKEND_CONFIGURATION_NAMESPACE, BACKEND_CONFIGURATION_KEY)?.value).toMatchObject({ version: 2 }); }
    finally { store!.close(); }
    expect(await readFile(f.path)).toEqual(before);
    // New explicit choices cannot regain an obsolete private-store dependency.
    await writeFile(f.path, "corrupted legacy store, deliberately never opened for version 2");
    expect(await f.service.inspect("owner", f.entry.pluginId, f.sha())).toMatchObject({ revision: 2, effective: true });
    expect(await f.service.requestParameters("chat", { brainId: "owner" })).toHaveProperty("trustedBackendExtensions");
  });
  it("preserves previously enabled legacy settings without changing their private history", async () => {
    const f = await legacyFixture(true), before = await readFile(f.path);
    expect(await f.service.inspect("owner", f.entry.pluginId, f.sha())).toMatchObject({ revision: 1, nativeCodeApprovalRequired: false, effective: true });
    expect(await f.service.requestParameters("chat", { brainId: "owner" })).toHaveProperty("trustedBackendExtensions");
    expect(await readFile(f.path)).toEqual(before);
  });
  it("needs no compatibility check on an installation without a retired store", async () => {
    const f = await legacyFixture(false, false);
    expect(await f.service.inspect("owner", f.entry.pluginId, f.sha())).toMatchObject({ revision: 1, nativeCodeApprovalRequired: false, effective: true });
    expect(await f.service.requestParameters("train", { brainId: "owner" })).toHaveProperty("trustedBackendExtensions");
    expect(await lstat(f.path).catch((error: NodeJS.ErrnoException) => error.code)).toBe("ENOENT");
  });
  it.each(["corrupt", "linked", "foreign-schema"])("does not resurrect old choices from a %s store or block a normal settings save", async (kind) => {
    if (kind === "linked" && process.platform === "win32") return;
    const f = await legacyFixture(true);
    if (kind === "corrupt") await writeFile(f.path, "not a SQLite database");
    else if (kind === "linked") {
      const target = join(f.directory, "retired-store-target"); await cp(f.path, target);
      await rm(f.path); await symlink(target, f.path);
    } else {
      const db = new DatabaseSync(sqliteFilename(f.path), { allowExtension: false });
      try { db.exec("CREATE TABLE unrelated_history(value TEXT)"); } finally { db.close(); }
    }
    expect(await f.service.inspect("owner", f.entry.pluginId, f.sha())).toMatchObject({ effective: false, nativeCodeApprovalRequired: false, selections: [{ enabled: false }] });
    expect(await f.service.requestParameters("chat", { brainId: "owner" })).not.toHaveProperty("trustedBackendExtensions");
    expect(await f.service.configure(f.request({ expectedRevision: 1 }))).toMatchObject({ revision: 2, effective: true });
    expect(await f.service.requestParameters("chat", { brainId: "owner" })).toHaveProperty("trustedBackendExtensions");
  });
});
