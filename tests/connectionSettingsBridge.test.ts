import { afterEach, describe, expect, it, vi } from "vitest";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ConnectionSettingsBridge, connectionSettingsOperations, type ConnectionSettingsBridgeOptions } from "../src/main/connectionSettingsBridge";
import { McpClientService, type McpSettingsSnapshot } from "../src/main/mcpClient";
import { McpRegistryStore, type McpRegistryDocument } from "../src/main/mcpRegistry";

// All adapters are inert. No provider, stdio process, native brain, account or real settings exist.
const signal = () => new AbortController().signal;
const current = () => Promise.resolve();
const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const map = () => ({ id: "map", expectedRevision: 1, label: "Private map", endpoint: "https://map.invalid/api/", attribution: "Map", attributionUrl: "https://map.invalid/license",
  enabled: true, retainedResultsAccepted: true, minimumIntervalMs: 1000, cacheTtlMs: 60000, timeoutMs: 30000 });
function fixture() {
  const maps = { list: vi.fn(async () => [{ ...map(), expectedRevision: undefined, revision: 1, credentialConfigured: true }]), save: vi.fn(async (value: Record<string, unknown>) => ({ ...value, revision: 2 })), remove: vi.fn(async () => undefined) };
  const calendars = { list: vi.fn(async () => [{ id: "calendar", revision: 3, provider: "google", label: "Calendar", enabled: true, readOnly: true, clientId: "public-client", connected: true }]),
    save: vi.fn(async (value: Record<string, unknown>) => ({ ...value, revision: 4 })), remove: vi.fn(async () => undefined), disconnect: vi.fn(async () => ({ disconnected: true })) };
  const remoteHosts = { list: vi.fn(async () => [{ id: "host", revision: 2, name: "Server", endpoint: "https://host.invalid", hasCredential: true }]),
    save: vi.fn(async (value: Record<string, unknown>) => ({ ...value, revision: 3, hasCredential: true })), remove: vi.fn(async () => undefined) };
  const modelCatalog = { page: vi.fn(async (selected: unknown) => ({ scope: selected, revision: 4, entries: [] })), save: vi.fn(async (value: Record<string, unknown>) => value), remove: vi.fn(async (value: Record<string, unknown>) => value),
    import: vi.fn(async (value: Record<string, unknown>) => value), export: vi.fn(async (value: Record<string, unknown>) => ({ ...value, credentialsIncluded: false, contents: "{}" })) };
  const snapshot: McpSettingsSnapshot = { expectedSettingsSha256: "a".repeat(64), enabled: true, instanceEnabled: true,
    servers: [{ id: "server", label: "Configured server", transport: "http", endpoint: "https://mcp.invalid/", enabled: true, defaultEnabled: true,
      scope: "all", accessOverride: "inherit", environmentKeys: [], toolSchemaSha256: "b".repeat(64) }] };
  const mcp = { settingsSnapshot: vi.fn(async () => structuredClone(snapshot)), configure: vi.fn(async (_request: unknown, expected: { assertCurrent(): Promise<void> }) => { await expected.assertCurrent(); }),
    rename: vi.fn(async (_brainId: string, _serverId: string, _label: string, expected: { assertCurrent(): Promise<void> }) => { await expected.assertCurrent(); return snapshot; }),
    add: vi.fn(async (request: Record<string, unknown>, expected: { assertCurrent(): Promise<void> }) => { await expected.assertCurrent(); return { registryId: request.id, connected: false, credentialConfigured: false, authentication: { state: "ready" }, tools: [{ privateBody: "not-in-settings-output" }] }; }),
    remove: vi.fn(async (_brainId: string, _serverId: string, expected: { assertCurrent(): Promise<void> }) => { await expected.assertCurrent(); return true; }) };
  const creativeCloud = { listClients: vi.fn(async () => [{ id: "adobe", revision: 1, label: "Adobe", clientId: "public", redirectUri: "https://client.invalid/callback", authentication: "native-pkce",
    enabled: true, offlineAccess: false, eligibleClientConfirmed: true, retainedResultsAccepted: true, account: { state: "linked", name: "Private name", email: "private@example.invalid" } }]),
    saveClient: vi.fn(async (value: Record<string, unknown>) => ({ ...value, revision: 2, account: { state: "linked", email: "private@example.invalid" } })),
    disconnect: vi.fn(async (_id: string, _revision: number) => ({ localDisconnected: true, providerRevocation: "not-needed" })), removeClient: vi.fn(async () => undefined) };
  const bridge = new ConnectionSettingsBridge({ maps, calendars, remoteHosts, modelCatalog, mcp, creativeCloud } as unknown as ConnectionSettingsBridgeOptions);
  const execute = (operation: string, args: Record<string, unknown>) => bridge.execute("owner", operation, args, "settings-call", signal(), current);
  const prepare = (operation: string, args: Record<string, unknown>) => bridge.prepare("owner", operation, args, signal(), current);
  return { bridge, execute, prepare, maps, calendars, remoteHosts, modelCatalog, mcp, snapshot, creativeCloud };
}

describe("reviewed nonsecret connection settings", () => {
  it("discovers only installed adapters and marks every write as requiring human review", () => {
    const f = fixture();
    expect(f.bridge.operations().some(operation => operation.id.startsWith("basemaps."))).toBe(false);
    expect(f.bridge.operations().map(operation => operation.id)).toEqual(expect.arrayContaining(["maps.save", "mcp.add", "remote-hosts.save", "model-catalog.page"]));
    expect(connectionSettingsOperations.filter(operation => operation.mutates).every(operation => operation.requiresHumanReview)).toBe(true);
    expect(connectionSettingsOperations.some(operation => /credential|authorize|connect$/.test(operation.id) && !operation.id.endsWith("disconnect"))).toBe(false);
  });
  it("routes actual map writes with current revision while retaining omitted credentials", async () => {
    const f = fixture();
    await f.prepare("maps.save", map()); expect(f.maps.save).not.toHaveBeenCalled();
    await f.execute("maps.save", { ...map(), label: "Renamed map" });
    expect(f.maps.save).toHaveBeenCalledExactlyOnceWith({ ...map(), label: "Renamed map" });
    expect(f.maps.save.mock.calls[0]![0]).not.toHaveProperty("bearerToken");
    await expect(f.execute("maps.save", { ...map(), endpoint: "https://other.invalid/api/" })).rejects.toThrow(/trusted settings form/);
    await expect(f.prepare("maps.save", { ...map(), expectedRevision: 0 })).rejects.toThrow(/current revision/);
    expect(f.maps.save).toHaveBeenCalledTimes(1);
  });
  it.each(["bearerToken", "password", "clientSecret", "credentials", "token", "brainId"])("rejects undeclared %s before reading or changing settings", async key => {
    const f = fixture(); await expect(f.execute("maps.save", { ...map(), [key]: "not accepted" })).rejects.toThrow(/unsupported|credential/);
    expect(f.maps.list).not.toHaveBeenCalled(); expect(f.maps.save).not.toHaveBeenCalled();
  });
  it("preserves existing calendar identity when optional identity operands are omitted", async () => {
    const f = fixture();
    await f.execute("calendars.save", { id: "calendar", expectedRevision: 3, provider: "google", label: "New label", enabled: true, readOnly: true });
    expect(f.calendars.save).toHaveBeenCalledExactlyOnceWith({ id: "calendar", expectedRevision: 3, provider: "google", clientId: "public-client", label: "New label", enabled: true, readOnly: true });
    await expect(f.prepare("calendars.save", { id: "calendar", expectedRevision: 3, provider: "outlook", label: "Other", enabled: true, readOnly: true })).rejects.toThrow(/credential identity/);
    await expect(f.prepare("calendars.save", { id: "new", expectedRevision: 0, provider: "caldav", label: "iCloud", endpoint: "https://caldav.icloud.com/", username: "person", enabled: true, readOnly: true })).rejects.toThrow(/trusted setup/);
  });
  it("renames a current remote profile without using or forwarding its private credential", async () => {
    const f = fixture(); await f.execute("remote-hosts.save", { id: "host", expectedRevision: 2, name: "GPU server" });
    expect(f.remoteHosts.save).toHaveBeenCalledExactlyOnceWith({ id: "host", expectedRevision: 2, name: "GPU server", endpoint: "https://host.invalid" });
    await expect(f.execute("remote-hosts.save", { id: "host", expectedRevision: 2, name: "GPU", endpoint: "https://different.invalid" })).rejects.toThrow();
    await expect(f.execute("remote-hosts.save", { id: "new", expectedRevision: 0, name: "GPU" })).rejects.toThrow(/trusted settings form/);
  });
  it("binds advice catalogs to the actual requesting brain and exposes no provider operation", async () => {
    const f = fixture(), scope = { owner: "advice", provider: "openai", channel: "assistant" };
    await f.execute("model-catalog.save", { scope, expectedRevision: 4, id: "model-id" });
    expect(f.modelCatalog.save).toHaveBeenCalledExactlyOnceWith({ scope: { ...scope, brainId: "owner" }, expectedRevision: 4, id: "model-id" });
    await expect(f.execute("model-catalog.save", { scope: { ...scope, brainId: "someone-else" }, expectedRevision: 4, id: "model-id" })).rejects.toThrow();
    const exported = await f.execute("model-catalog.export", { scope, expectedRevision: 4 });
    expect(exported).toMatchObject({ credentialsIncluded: false });
  });
  it("maintains app-wide connection catalogs without injecting a brain identity", async () => {
    const f = fixture(), scope = { owner: "connections", provider: "ollama", channel: "assistant", endpoint: "http://127.0.0.1:11434/v1" };
    await f.prepare("model-catalog.save", { scope, expectedRevision: 4, id: "shared-model" });
    expect(f.modelCatalog.save).not.toHaveBeenCalled();
    await f.execute("model-catalog.save", { scope, expectedRevision: 4, id: "shared-model" });
    expect(f.modelCatalog.save).toHaveBeenCalledExactlyOnceWith({ scope, expectedRevision: 4, id: "shared-model" });
    const exported = await f.execute("model-catalog.export", { scope, expectedRevision: 4 });
    expect(exported).toMatchObject({ scope, credentialsIncluded: false });
    expect(f.modelCatalog.page.mock.calls.every(([value]) => !(value as Record<string, unknown>).brainId)).toBe(true);
    await expect(f.execute("model-catalog.save", { scope: { ...scope, brainId: "someone-else" }, expectedRevision: 4, id: "shared-model" })).rejects.toThrow();
    await expect(f.execute("model-catalog.save", { scope: { ...scope, channel: undefined }, expectedRevision: 4, id: "shared-model" })).rejects.toThrow();
    expect(f.modelCatalog.save).toHaveBeenCalledOnce();
  });
  it("omits Adobe account identity data and keeps developer/client identity changes in trusted setup", async () => {
    const f = fixture(), listed = await f.execute("adobe.creative-cloud.list", {});
    expect(JSON.stringify(listed)).not.toContain("private@example.invalid"); expect(JSON.stringify(listed)).not.toContain("Private name");
    const { revision, account: _account, ...client } = (await f.creativeCloud.listClients())[0]!;
    await f.execute("adobe.creative-cloud.save", { ...client, label: "Renamed", expectedRevision: revision });
    expect(f.creativeCloud.saveClient.mock.calls[0]![0]).not.toHaveProperty("clientSecret");
    await expect(f.prepare("adobe.creative-cloud.save", { ...client, expectedRevision: revision, clientId: "new-client" })).rejects.toThrow(/trusted settings form/);
    await f.execute("adobe.creative-cloud.disconnect", { id: "adobe", expectedRevision: 1 });
    expect(f.creativeCloud.disconnect).toHaveBeenCalledExactlyOnceWith("adobe", 1);
    await expect(f.prepare("adobe.creative-cloud.disconnect", { id: "adobe", expectedRevision: 0 })).rejects.toThrow(/current revision/);
  });
  it("reviews exact new MCP source but neither starts nor connects during preparation", async () => {
    const f = fixture(), args = { expectedSettingsSha256: f.snapshot.expectedSettingsSha256, id: "local", label: "Local helper", transport: "stdio", command: "helper", args: ["--stdio"], scope: "instance", defaultEnabled: true };
    expect(await f.prepare("mcp.add", args)).toMatchObject({ startsProcessOrConnectsAfterApproval: true, sourceToStart: { brainId: "owner", command: "helper", args: ["--stdio"] } });
    expect(f.mcp.add).not.toHaveBeenCalled();
    const result = await f.execute("mcp.add", args);
    expect(result).toMatchObject({ serverId: "local", connected: false, trustedSignInRequired: true });
    expect(JSON.stringify(result)).not.toContain("privateBody");
    expect(f.mcp.add.mock.calls[0]![0]).not.toHaveProperty("environment");
    expect(f.mcp.add.mock.calls[0]![1]).toMatchObject({ brainId: "owner", settingsSha256: args.expectedSettingsSha256 });
    await expect(f.prepare("mcp.add", { ...args, args: ["--api-key", "not-a-real-key"] })).rejects.toThrow(/trusted setup/);
    await expect(f.prepare("mcp.add", { ...args, args: ["--token", "not-a-real-token"] })).rejects.toThrow(/trusted setup/);
    await expect(f.prepare("mcp.add", { ...args, expectedSettingsSha256: "c".repeat(64) })).rejects.toThrow(/changed/);
    await expect(f.prepare("mcp.add", { ...args, transport: "http", command: undefined, args: undefined, url: "https://mcp.invalid/?token=secret" })).rejects.toThrow();
    await expect(f.prepare("mcp.add", { ...args, environment: { KEY: "secret" } })).rejects.toThrow();
  });
  it("requires current MCP hashes and binds instance settings to this brain", async () => {
    const f = fixture();
    await f.execute("mcp.configure", { expectedSettingsSha256: f.snapshot.expectedSettingsSha256, target: "server-instance", serverId: "server", accessOverride: "off" });
    expect(f.mcp.configure.mock.calls[0]![0]).toEqual({ brainId: "owner", registryId: "server", accessOverride: "off" });
    await expect(f.execute("mcp.configure", { expectedSettingsSha256: "c".repeat(64), target: "global", enabled: false })).rejects.toThrow(/changed/);
    await expect(f.execute("mcp.remove", { expectedSettingsSha256: f.snapshot.expectedSettingsSha256, serverId: "hidden-other-owner" })).rejects.toThrow(/visible MCP server/);
  });
  it("stops before writes when cancelled or current permission changes while reading metadata", async () => {
    const f = fixture(), controller = new AbortController(); controller.abort(new Error("stopped"));
    await expect(f.bridge.execute("owner", "maps.save", map(), "req", controller.signal, current)).rejects.toThrow("stopped");
    expect(f.maps.list).not.toHaveBeenCalled();
    let calls = 0;
    await expect(f.bridge.execute("owner", "maps.save", map(), "req", signal(), async () => { if (++calls === 2) throw new Error("revoked"); })).rejects.toThrow("revoked");
    expect(f.maps.save).not.toHaveBeenCalled();
  });
});

describe("MCP settings publication CAS", () => {
  function facade() {
    const document: McpRegistryDocument = { format: "omni-mcp-registry", version: 2, enabled: true, settingsRevision: 2,
      instances: [{ brainId: "owner", enabled: true, overrides: {}, learnedSchemas: {} }], servers: [{ id: "server", label: "Server", transport: "http",
        url: "https://user:private@mcp.invalid/path?token=not-for-the-model", enabled: true, defaultEnabled: true, credentialId: "mcp:registry:server",
        namespaceByBrain: {}, environmentKeys: [], args: ["hidden-source-argument"], tools: [] }] };
    const save = vi.fn(async () => undefined), syncRuntimes = vi.fn();
    const host = { document, runtimes: new Map(), registryStore: { save }, syncRuntimes, attachBrain: async () => undefined,
      serialize: async <T>(work: () => Promise<T>) => work(),
      settingsProjection: (McpClientService.prototype as unknown as { settingsProjection(id: string): McpSettingsSnapshot }).settingsProjection,
      requireExpectedSettings: (McpClientService.prototype as unknown as { requireExpectedSettings(expected: unknown): Promise<void> }).requireExpectedSettings,
      publish: (McpClientService.prototype as unknown as { publish(document: McpRegistryDocument, current?: () => Promise<void>): Promise<void> }).publish };
    return { host, save, syncRuntimes };
  }
  it("returns stable metadata without URL credentials/query, raw source args or secret references", async () => {
    const f = facade(), result = await McpClientService.prototype.settingsSnapshot.call(f.host as unknown as McpClientService, "owner");
    expect(result.servers[0]!.endpoint).toBe("https://mcp.invalid/path");
    for (const privateValue of ["private", "not-for-the-model", "hidden-source-argument", "mcp:registry:server"]) expect(JSON.stringify(result)).not.toContain(privateValue);
    expect(result.expectedSettingsSha256).toMatch(/^[a-f0-9]{64}$/);
  });
  it("checks expected identity inside serialization and detects ABA publications", async () => {
    const f = facade(), before = f.host.settingsProjection("owner"), expected = { brainId: "owner", settingsSha256: before.expectedSettingsSha256 };
    f.host.document = { ...f.host.document, settingsRevision: 4 };
    await expect(McpClientService.prototype.configure.call(f.host as unknown as McpClientService, { enabled: false }, expected)).rejects.toThrow(/changed after inspection/);
    expect(f.save).not.toHaveBeenCalled();
    const fresh = f.host.settingsProjection("owner");
    await McpClientService.prototype.configure.call(f.host as unknown as McpClientService, { enabled: false }, { brainId: "owner", settingsSha256: fresh.expectedSettingsSha256 });
    expect(f.host.document).toMatchObject({ enabled: false, settingsRevision: 5 });
    expect(f.save).toHaveBeenCalledTimes(1);
  });
  it("retains legacy manual configure behavior with no expected-token parameter", async () => {
    const f = facade(); await McpClientService.prototype.configure.call(f.host as unknown as McpClientService, { enabled: false });
    expect(f.host.document.enabled).toBe(false); expect(f.save).toHaveBeenCalledTimes(1);
  });
  it("renames only displayed metadata while preserving source/credential fields", async () => {
    const f = facade(), expected = { brainId: "owner", settingsSha256: f.host.settingsProjection("owner").expectedSettingsSha256 };
    const source = structuredClone(f.host.document.servers[0]!);
    const value = await McpClientService.prototype.rename.call(f.host as unknown as McpClientService, "owner", "server", " Renamed ", expected);
    expect(f.host.document.servers[0]).toEqual({ ...source, label: "Renamed" });
    expect(value.servers[0]!.label).toBe("Renamed");
    expect(f.syncRuntimes).toHaveBeenCalledTimes(1); expect(f.save).toHaveBeenCalledTimes(1);
  });
  it("checks current authority before atomic file publication and loads legacy v2 revisions", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-settings-mcp-")); roots.push(root);
    const path = join(root, "mcp.json"), store = new McpRegistryStore(path);
    const initial: McpRegistryDocument = { format: "omni-mcp-registry", version: 2, enabled: true, servers: [], instances: [] };
    await store.save(initial);
    expect((await store.load(() => { throw new Error("No legacy server parser needed"); })).settingsRevision).toBe(0);
    await expect(store.save({ ...initial, enabled: false, settingsRevision: 1 }, async () => { throw new Error("permission revoked before commit"); })).rejects.toThrow(/revoked/);
    expect(JSON.parse(await readFile(path, "utf8"))).toEqual(initial);
  });
});
