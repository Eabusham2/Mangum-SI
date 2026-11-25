import { createHash } from "node:crypto";
import { mkdtemp, mkdir, readFile, realpath, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { CreativeCloudService } from "../src/main/creativeCloudService";
import { SecureSecretStore } from "../src/main/secureSecretStore";
import type { AdobeDocumentExecutionContext } from "../src/main/adobeDocumentService";
import { CREATIVE_CLOUD_REQUIRED_SCOPES, type CreativeCloudClientSave, type CreativeCloudResult } from "../src/shared/creativeCloud";

const roots: string[] = [], services: CreativeCloudService[] = [];
afterEach(async () => { for (const service of services.splice(0)) await service.close(); for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const IMS = "https://ims-na1.adobelogin.com", API = "https://cc-libraries.adobe.io";
const access = "synthetic-adobe-cc-access", refresh = "synthetic-adobe-cc-refresh", refreshed = "synthetic-adobe-cc-refreshed";
const json = (value: unknown, status = 200) => new Response(JSON.stringify(value), { status, headers: { "Content-Type": "application/json" } });
const settings = (): CreativeCloudClientSave => ({ id: "eligible-client", expectedRevision: 0, label: "My Creative Cloud", clientId: "eligible-adobe-client-id", redirectUri: "https://callback.example.invalid/adobe/callback", authentication: "native-pkce", enabled: true, offlineAccess: true, eligibleClientConfirmed: true, retainedResultsAccepted: true });
const context = (): AdobeDocumentExecutionContext => ({ policyRevision: "fixture-only-policy", assertCurrent: vi.fn(async () => undefined) });
async function fixture() {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-creative-cloud-"))); roots.push(root); const brain = join(root, "brain"), path = join(root, "device", "adobe-accounts.sqlite3"); await mkdir(brain);
  const secrets = new SecureSecretStore(join(root, "device", "secrets.json"), { available: () => false, encrypt: value => Buffer.from(value), decrypt: value => value.toString() });
  let authorization: URL | undefined, time = Date.parse("2026-10-20T00:00:00.000Z"), loseAck = false, wrongState = false, revokeFails = false, asynchronous = false;
  const writes: Array<{ url: string; body: unknown }> = [], tokens: URLSearchParams[] = [];
  const authorize = vi.fn(async (input: { authorizationUrl: string; redirectUri: string; signal: AbortSignal }) => {
    authorization = new URL(input.authorizationUrl); const callback = new URL(input.redirectUri);
    callback.searchParams.set("state", wrongState ? "wrong-state" : authorization.searchParams.get("state")!); callback.searchParams.set("code", "synthetic-authorization-code"); return callback.href;
  });
  const fetcher = vi.fn(async (input: string | URL | Request, init?: RequestInit): Promise<Response> => {
    const url = String(input), headers = new Headers(init?.headers); expect(init).toMatchObject({ redirect: "manual", credentials: "omit" });
    if (url === `${IMS}/ims/token/v3`) {
      const body = new URLSearchParams(String(init?.body)); tokens.push(body);
      if (body.get("grant_type") === "authorization_code") {
        if (!headers.has("Authorization")) {
          expect(body.get("client_id")).toBe(settings().clientId); const verifier = body.get("code_verifier")!;
          expect(createHash("sha256").update(verifier).digest("base64url")).toBe(authorization!.searchParams.get("code_challenge"));
        } else expect(headers.get("Authorization")).toBe(`Basic ${Buffer.from(`${settings().clientId}:synthetic-existing-web-secret`).toString("base64")}`);
      } else expect(body.get("refresh_token")).toBe(refresh);
      return json({ access_token: body.get("grant_type") === "refresh_token" ? refreshed : access, refresh_token: refresh, token_type: "bearer", expires_in: 60, sub: "synthetic-user@AdobeID", scope: [...CREATIVE_CLOUD_REQUIRED_SCOPES, "offline_access"].join(",") });
    }
    if (url.startsWith(`${IMS}/ims/userinfo/v2`)) return json({ sub: "synthetic-user@AdobeID", name: "Synthetic user", email: "fixture@example.invalid" });
    if (url === `${IMS}/ims/revoke`) { if (revokeFails) return json({}, 503); return new Response(null); }
    expect(url.startsWith(API)).toBe(true); expect(headers.get("Authorization")).toMatch(/^Bearer synthetic-adobe-cc-(?:access|refreshed)$/); expect(headers.get("x-api-key")).toBe(settings().clientId);
    if (init?.method !== "GET") {
      writes.push({ url, body: init?.body ? JSON.parse(String(init.body)) : null });
      if (loseAck) throw new Error("Synthetic lost write acknowledgement");
      if (asynchronous) return json({ id: "operation-1", href: "/api/v1/operations/operation-1", retryAfter: 1 }, 202);
      return json({ id: "synthetic-library", name: "Synthetic created library" }, 201);
    }
    if (url.includes("/operations/")) return json({ name: "Synthetic renamed library" });
    return json({ total_count: 1, libraries: [{ id: "urn:aaid:sc:US:synthetic", name: "Synthetic library" }], _links: {} });
  });
  const dependencies = { authorize, fetch: fetcher as typeof fetch, brainRoot: async (id: string) => { if (id !== "brain") throw new Error("Wrong owner"); return brain; },
    admit: vi.fn(async () => undefined), reserveWrite: vi.fn(async () => undefined), now: () => time };
  const service = new CreativeCloudService(path, secrets, dependencies); services.push(service); await service.initialize();
  return { root, brain, path, service, secrets, dependencies, authorize, fetcher, writes, tokens, authorization: () => authorization, advance: (ms: number) => { time += ms; }, loseAck: () => { loseAck = true; }, wrongState: () => { wrongState = true; }, revokeFails: () => { revokeFails = true; }, asynchronous: () => { asynchronous = true; } };
}
const execute = (service: CreativeCloudService, action: string, args: Record<string, unknown>, requestId: string, ctx = context()) => service.execute("brain", action, args, requestId, new AbortController().signal, ctx);
const args = () => ({ clientId: "eligible-client", expectedRevision: 1 });

describe("Creative Cloud account/plugin adapter — inert OAuth/API, no real accounts", () => {
  it("supports entering a client later, never invents a built-in registration or connects on save", async () => {
    const f = await fixture(); expect(await f.service.listClients()).toEqual([]);
    expect(await execute(f.service, "accounts", {}, "accounts")).toMatchObject({ builtInClient: false, publicClientApprovalRequired: true, clients: [] });
    await expect(f.service.saveClient({ ...settings(), eligibleClientConfirmed: false } as never)).rejects.toThrow(/eligible/);
    await expect(f.service.saveClient({ ...settings(), redirectUri: "http://127.0.0.1:3210/callback" })).rejects.toThrow(/HTTPS/);
    const saved = await f.service.saveClient(settings()); expect(saved.account.state).toBe("disconnected"); expect(saved.scopes).toContain("offline_access");
    expect(f.authorize).not.toHaveBeenCalled(); expect(f.fetcher).not.toHaveBeenCalled();
  });
  it("links through IMS authorization-code PKCE, validates identity and keeps all tokens device-only", async () => {
    const f = await fixture(); await f.service.saveClient(settings()); const linked = await f.service.link("eligible-client", 1);
    expect(f.authorization()!.origin).toBe(IMS); expect(f.authorization()!.pathname).toBe("/ims/authorize/v2"); expect(f.authorization()!.searchParams.get("code_challenge_method")).toBe("S256");
    expect(linked.account).toMatchObject({ state: "linked", name: "Synthetic user", email: "fixture@example.invalid" });
    expect(JSON.stringify([linked, await f.service.listClients()])).not.toContain(access); expect((await readFile(f.path)).includes(Buffer.from(refresh))).toBe(false);
    const result = await execute(f.service, "libraries", { ...args(), start: 0, limit: 10 }, "list-libraries") as CreativeCloudResult;
    expect(result).toMatchObject({ state: "complete", action: "libraries", data: { total_count: 1 } });
    expect(f.fetcher.mock.calls.at(-1)![0]).toBe(`${API}/api/v1/libraries?start=0&limit=10`);
    const retained = await readFile(join(f.brain, "adobe", "creative-cloud", `${result.id}.json`), "utf8"); expect(retained).not.toContain(access); expect(retained).not.toContain(refresh); expect(JSON.parse(retained).data).toEqual(result.data);
  });
  it("rejects mismatched OAuth state before token exchange and rejects account/client authority changes", async () => {
    const f = await fixture(); await f.service.saveClient(settings()); f.wrongState(); await expect(f.service.link("eligible-client", 1)).rejects.toThrow(/callback/); expect(f.fetcher).not.toHaveBeenCalled();
    await expect(execute(f.service, "libraries", args(), "not-linked")).rejects.toThrow(/Connect your Adobe/);
    await expect(f.service.saveClient({ ...settings(), expectedRevision: 0 })).rejects.toThrow(/revision/);
  });
  it("supports an existing eligible confidential Web App without returning or exporting its secret", async () => {
    const f = await fixture();
    await expect(f.service.saveClient({ ...settings(), authentication: "web-app", clientSecret: undefined })).rejects.toThrow(/requires.*secret/);
    const saved = await f.service.saveClient({ ...settings(), authentication: "web-app", clientSecret: "synthetic-existing-web-secret" });
    expect(saved.clientSecretConfigured).toBe(true); expect(saved).not.toHaveProperty("clientSecret");
    const linked = await f.service.link("eligible-client", 1); expect(linked.account.state).toBe("linked"); expect(f.authorization()!.searchParams.has("code_challenge")).toBe(false);
    expect((await readFile(f.path)).includes(Buffer.from("synthetic-existing-web-secret"))).toBe(false);
  });
  it("cannot resurrect a cancelled account link from a late browser callback", async () => {
    const f = await fixture(); await f.service.saveClient(settings());
    let release!: (value: string) => void, started: { authorizationUrl: string; redirectUri: string; signal: AbortSignal } | undefined;
    f.authorize.mockImplementation(async input => { started = input; return new Promise<string>(resolve => { release = resolve; }); });
    const pending = f.service.link("eligible-client", 1), rejected = expect(pending).rejects.toThrow(/cancelled/);
    await vi.waitFor(() => expect(started).toBeDefined()); await f.service.cancelLink("eligible-client");
    const callback = new URL(started!.redirectUri); callback.searchParams.set("code", "late-code"); callback.searchParams.set("state", new URL(started!.authorizationUrl).searchParams.get("state")!); release(callback.href);
    await rejected; expect((await f.service.listClients())[0]!.account.state).toBe("disconnected"); expect(f.fetcher).not.toHaveBeenCalled();
  });
  it("refreshes an expired user grant only during an authorized request and exposes no refresh action to models", async () => {
    const f = await fixture(); await f.service.saveClient(settings()); await f.service.link("eligible-client", 1); f.advance(40_000);
    expect(f.tokens).toHaveLength(1); await execute(f.service, "libraries", args(), "refresh-libraries"); expect(f.tokens).toHaveLength(2); expect(f.tokens[1]!.get("grant_type")).toBe("refresh_token");
    await expect(execute(f.service, "link", args(), "model-link")).rejects.toThrow(/Unsupported/);
    await expect(execute(f.service, "refresh-token", args(), "model-refresh")).rejects.toThrow(/Unsupported/);
  });
  it("provides actual configured library edits and preserves asynchronous monitor identity without resubmitting", async () => {
    const f = await fixture(); await f.service.saveClient(settings()); await f.service.link("eligible-client", 1);
    const created = await execute(f.service, "create-color", { ...args(), libraryId: "urn:aaid:sc:US:library", name: "A color", red: 12, green: 45, blue: 78 }, "color-write") as CreativeCloudResult;
    expect(created.state).toBe("complete"); expect(f.writes[0]).toMatchObject({ url: `${API}/api/v1/libraries/urn%3Aaaid%3Asc%3AUS%3Alibrary/elements?invocation_mode=sync`, body: { type: "application/vnd.adobe.element.color+dcx", representations: [{ "color#data": { mode: "RGB", value: { r: 12, g: 45, b: 78 } } }] } });
    f.asynchronous(); const pending = await execute(f.service, "rename-library", { ...args(), libraryId: "urn:aaid:sc:US:library", name: "New name" }, "rename-write") as CreativeCloudResult;
    expect(pending.state).toBe("pending"); const complete = await execute(f.service, "operation-status", { resultId: pending.id }, "poll-renaming") as CreativeCloudResult;
    expect(complete).toMatchObject({ id: pending.id, state: "complete", data: { name: "Synthetic renamed library" } }); expect(f.writes).toHaveLength(2);
    expect(await execute(f.service, "result", { resultId: pending.id }, "review-result")).toEqual(complete);
  });
  it("never repeats an uncertain write, including after restart, and does not turn endpoint operands into generic OAuth access", async () => {
    const f = await fixture(); await f.service.saveClient(settings()); await f.service.link("eligible-client", 1); f.loseAck(); const request = { ...args(), name: "New library" };
    await expect(execute(f.service, "create-library", request, "lost-write")).rejects.toMatchObject({ output: { state: "outcome-unknown", automaticRetry: false } }); const count = f.fetcher.mock.calls.length;
    const resumed = new CreativeCloudService(f.path, f.secrets, f.dependencies); services.push(resumed); await resumed.initialize();
    expect(await execute(resumed, "create-library", request, "lost-write")).toMatchObject({ state: "outcome-unknown" }); expect(f.fetcher).toHaveBeenCalledTimes(count); expect(f.writes).toHaveLength(1);
    await expect(execute(resumed, "libraries", { ...args(), endpoint: "https://evil.invalid" }, "bad-endpoint")).rejects.toThrow(/unsupported/);
    await expect(execute(resumed, "library", { ...args(), libraryId: "../../token" }, "bad-id")).rejects.toThrow(/resource ids/); expect(f.writes).toHaveLength(1);
  });
  it("disconnects locally and revokes user grants, with an honest account-page fallback if Adobe is unavailable", async () => {
    const f = await fixture(); await f.service.saveClient(settings()); await f.service.link("eligible-client", 1);
    await expect(f.service.saveClient({ ...settings(), expectedRevision: 1, clientId: "another-client" })).rejects.toThrow(/Disconnect/);
    expect(await f.service.disconnect("eligible-client", 1)).toEqual({ localDisconnected: true, providerRevocation: "complete" });
    expect((await f.service.listClients())[0]!.account.state).toBe("disconnected"); await expect(execute(f.service, "libraries", args(), "after-disconnect")).rejects.toThrow(/Connect your Adobe/);
    await f.service.link("eligible-client", 1); f.revokeFails(); expect(await f.service.disconnect("eligible-client", 1)).toMatchObject({ localDisconnected: true, providerRevocation: "failed", message: expect.stringContaining("Connected applications") });
    expect((await f.service.listClients())[0]!.account.state).toBe("disconnected");
  });
  it("rejects current-owner revocation after provider headers and retains unknown-attempt evidence, not a completed result", async () => {
    const f = await fixture(); await f.service.saveClient(settings()); await f.service.link("eligible-client", 1); let allowed = true;
    const original = f.dependencies.fetch; f.dependencies.fetch = (async (url, init) => { const result = await original(url, init); if (String(url).startsWith(API)) allowed = false; return result; }) as typeof fetch;
    const guard = context(); guard.assertCurrent = async () => { if (!allowed) throw new Error("Synthetic owner revoked"); };
    await expect(execute(f.service, "create-library", { ...args(), name: "Proposed" }, "revoked", guard)).rejects.toMatchObject({ output: { state: "outcome-unknown" } });
    expect(f.writes).toHaveLength(1);
  });
});
