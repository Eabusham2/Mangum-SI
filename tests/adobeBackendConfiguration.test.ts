import { chmod, mkdir, mkdtemp, realpath, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AdobeBackendConfiguration } from "../src/main/adobeBackendConfiguration";
import { AdobeDocumentService } from "../src/main/adobeDocumentService";
import { CreativeCloudService } from "../src/main/creativeCloudService";
import { SecureSecretStore } from "../src/main/secureSecretStore";
import { CREATIVE_CLOUD_REQUIRED_SCOPES } from "../src/shared/creativeCloud";

const roots: string[] = [], services: Array<{ close(): Promise<void> }> = [];
afterEach(async () => { for (const service of services.splice(0)) await service.close(); for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const registration = "synthetic-private-adobe-registration", clientSecret = "synthetic-private-client-secret", pdfSecret = "synthetic-private-pdf-secret";
const config = () => ({ format: "omni-adobe-backend", version: 1, creativeCloud: [{ id: "cc-main", label: "Adobe account", clientId: registration,
  redirectUri: "https://callback.example.invalid/adobe/callback", authentication: "web-app" as const, clientSecret, enabled: true, offlineAccess: false, eligibleClientConfirmed: true as const, retainedResultsAccepted: true as const }],
  pdfServices: [{ id: "pdf-main", label: "PDF backend", provider: "adobe-pdf-services" as const, region: "us" as const, enabled: true,
    cloudProcessingAccepted: true as const, retainedResultsAccepted: true as const, credentials: { clientId: "synthetic-private-pdf-client", clientSecret: pdfSecret } }] });
async function fixture(configuration?: unknown) {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-adobe-backend-"))); roots.push(root); const path = join(root, "device", "adobe-backend.json"); await mkdir(dirname(path), { mode: 0o700 });
  const save = async (value: unknown) => { await writeFile(path, typeof value === "string" ? value : JSON.stringify(value), { mode: 0o600 }); await chmod(path, 0o600); };
  if (configuration !== undefined) await save(configuration);
  const secrets = new SecureSecretStore(join(root, "device", "secret-store.json"), { available: () => false, encrypt: value => Buffer.from(value), decrypt: value => value.toString() });
  const authorize = vi.fn(async (input: { authorizationUrl: string; redirectUri: string; signal: AbortSignal }) => {
    const callback = new URL(input.redirectUri); callback.searchParams.set("state", new URL(input.authorizationUrl).searchParams.get("state")!); callback.searchParams.set("code", "synthetic-backend-test-code"); return callback.href;
  });
  const fetcher = vi.fn(async (input: string | URL | Request): Promise<Response> => {
    const url = String(input);
    if (url === "https://ims-na1.adobelogin.com/ims/token/v3") return Response.json({ access_token: "synthetic-only-account-token", token_type: "bearer", expires_in: 3600, scope: CREATIVE_CLOUD_REQUIRED_SCOPES.join(",") });
    if (url.startsWith("https://ims-na1.adobelogin.com/ims/userinfo/v2")) return Response.json({ sub: "fixture-subject", name: "Fixture person" });
    throw new Error("Unexpected synthetic provider route");
  });
  const options = { brainRoot: async (): Promise<string> => { throw new Error("Backend configuration cannot access a brain"); },
    admit: vi.fn(async () => { throw new Error("Backend configuration cannot borrow brain resource authority"); }), reserveWrite: vi.fn(async () => undefined), fetch: fetcher as typeof fetch };
  const pdf = new AdobeDocumentService(join(root, "device", "pdf.sqlite3"), secrets, options), cloud = new CreativeCloudService(join(root, "device", "cc.sqlite3"), secrets, { ...options, authorize }); services.push(pdf, cloud);
  const constructorOptions = { defaultPath: path, pdfService: pdf, creativeCloudService: cloud }, backend = new AdobeBackendConfiguration(constructorOptions);
  return { root, path, save, secrets, pdf, cloud, authorize, fetcher, options, constructorOptions, backend };
}

describe("private Adobe backend setup — local config only, no real accounts/providers", () => {
  it("keeps missing default setup unavailable even when old frontend-defined profiles exist", async () => {
    const f = await fixture(); await f.backend.initialize();
    await f.cloud.saveClient({ ...config().creativeCloud[0]!, expectedRevision: 0 }); await f.pdf.saveConnection({ ...config().pdfServices[0]!, expectedRevision: 0 });
    expect(await f.backend.availability()).toEqual({ configured: false, pdfConfigured: false, accounts: [] }); expect(await f.backend.pdfConnections()).toEqual([]);
    await expect(f.backend.require("creative-cloud")).rejects.toThrow(/not configured/); await expect(f.backend.require("pdf-services")).rejects.toThrow(/not configured/);
    expect(f.fetcher).not.toHaveBeenCalled(); expect(f.authorize).not.toHaveBeenCalled(); expect(f.options.admit).not.toHaveBeenCalled();
  });
  it("does not silently fall back when an explicit path is missing or relative", async () => {
    const f = await fixture(config()), absent = new AdobeBackendConfiguration({ ...f.constructorOptions, explicitPath: join(f.root, "absent.json") });
    await expect(absent.initialize()).rejects.toThrow(/file is unavailable/); expect(await absent.availability()).toEqual({ configured: false, pdfConfigured: false, accounts: [] });
    const relative = new AdobeBackendConfiguration({ ...f.constructorOptions, explicitPath: "private-config.json" }); await expect(relative.initialize()).rejects.toThrow(/must be absolute/);
    expect(await f.cloud.listClients()).toEqual([]); expect(f.fetcher).not.toHaveBeenCalled();
  });
  it("applies real local settings without provider I/O and exposes only selected safe account availability", async () => {
    const f = await fixture(config()); await f.backend.initialize(); const availability = await f.backend.availability();
    expect(availability).toEqual({ configured: true, pdfConfigured: true, accounts: [{ id: "cc-main", revision: 1, label: "Adobe account", account: { state: "disconnected" } }] });
    for (const privateValue of [registration, clientSecret, pdfSecret, config().creativeCloud[0]!.redirectUri, "clientSecretConfigured", "offlineAccess", "scopes"])
      expect(JSON.stringify(availability)).not.toContain(privateValue);
    expect(await f.backend.pdfConnections()).toMatchObject([{ id: "pdf-main", enabled: true, credentialConfigured: true }]);
    await f.backend.require("creative-cloud"); await f.backend.require("pdf-services"); expect(f.fetcher).not.toHaveBeenCalled(); expect(f.authorize).not.toHaveBeenCalled();
  });
  it("preserves identical configuration revisions, credentials and an already linked inert account across restart", async () => {
    const f = await fixture(config()); await f.backend.initialize(); await f.cloud.link("cc-main", 1);
    const clients = await f.cloud.listClients(), pdf = await f.pdf.listConnections(), calls = f.fetcher.mock.calls.length, linked = f.authorize.mock.calls.length;
    const reopened = new AdobeBackendConfiguration(f.constructorOptions); await reopened.initialize();
    expect(await f.cloud.listClients()).toEqual(clients); expect(await f.pdf.listConnections()).toEqual(pdf); expect(await reopened.availability()).toMatchObject({ configured: true, accounts: [{ revision: 1, account: { state: "linked", name: "Fixture person" } }] });
    expect(f.fetcher).toHaveBeenCalledTimes(calls); expect(f.authorize).toHaveBeenCalledTimes(linked);
  });
  it("retires changed account credentials and omitted profiles locally without revocation, sign-in or replay", async () => {
    const f = await fixture(config()); await f.backend.initialize(); await f.cloud.link("cc-main", 1); const calls = f.fetcher.mock.calls.length;
    const changed = config(); changed.creativeCloud[0]!.clientSecret = "synthetic-new-private-client-secret"; await f.save(changed);
    const updated = new AdobeBackendConfiguration(f.constructorOptions); await updated.initialize();
    expect(await updated.availability()).toMatchObject({ configured: true, accounts: [{ revision: 2, account: { state: "disconnected" } }] }); expect(f.fetcher).toHaveBeenCalledTimes(calls); expect(f.authorize).toHaveBeenCalledTimes(1);
    await f.save({ format: "omni-adobe-backend", version: 1, creativeCloud: [], pdfServices: [] }); const empty = new AdobeBackendConfiguration(f.constructorOptions); await empty.initialize();
    expect(await empty.availability()).toEqual({ configured: false, pdfConfigured: false, accounts: [] }); expect(await f.cloud.listClients()).toMatchObject([{ enabled: false }]); expect(await f.pdf.listConnections()).toMatchObject([{ enabled: false }]);
    expect(f.fetcher).toHaveBeenCalledTimes(calls);
  });
  it("validates the whole closed schema before applying anything and never leaks JSON source snippets", async () => {
    const f = await fixture(`{"format":"omni-adobe-backend","version":1,"clientSecret":"${clientSecret}", broken }`);
    let failure: unknown; try { await f.backend.initialize(); } catch (error) { failure = error; }
    expect(String(failure)).toContain("invalid JSON"); expect(String(failure)).not.toContain(clientSecret); expect(await f.cloud.listClients()).toEqual([]);
    await f.save({ ...config(), arbitraryEndpoint: "https://evil.invalid" }); const unknown = new AdobeBackendConfiguration(f.constructorOptions); await expect(unknown.initialize()).rejects.toThrow(/unsupported or invalid fields/);
    const duplicate = config(); duplicate.creativeCloud.push({ ...duplicate.creativeCloud[0]! }); await f.save(duplicate); const duplicates = new AdobeBackendConfiguration(f.constructorOptions); await expect(duplicates.initialize()).rejects.toThrow(/unsupported or invalid fields/);
    await f.save("x".repeat(1024 * 1024 + 1)); const oversized = new AdobeBackendConfiguration(f.constructorOptions); await expect(oversized.initialize()).rejects.toThrow(/bounded regular file/);
    expect(await f.cloud.listClients()).toEqual([]); expect(await f.pdf.listConnections()).toEqual([]); expect(f.fetcher).not.toHaveBeenCalled();
  });
  it("requires a private regular file without symbolic links and changes only after a new startup owner", async () => {
    const f = await fixture(config()), link = join(f.root, "linked-config.json"); await symlink(f.path, link);
    const linked = new AdobeBackendConfiguration({ ...f.constructorOptions, explicitPath: link }); await expect(linked.initialize()).rejects.toThrow(/without symbolic links/);
    if (process.platform !== "win32") { await chmod(f.path, 0o644); const shared = new AdobeBackendConfiguration(f.constructorOptions); await expect(shared.initialize()).rejects.toThrow(/private to the current OS user/); await chmod(f.path, 0o600); }
    await f.backend.initialize(); await f.save({ format: "omni-adobe-backend", version: 1 }); expect(await f.backend.availability()).toMatchObject({ configured: true, pdfConfigured: true });
    const restarted = new AdobeBackendConfiguration(f.constructorOptions); await restarted.initialize(); expect(await restarted.availability()).toEqual({ configured: false, pdfConfigured: false, accounts: [] });
  });
});
