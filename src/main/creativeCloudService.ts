import { createHash, randomUUID, timingSafeEqual } from "node:crypto";
import { lstatSync } from "node:fs";
import { chmod, mkdir, open, rename, unlink } from "node:fs/promises";
import { dirname, join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { CREATIVE_CLOUD_REQUIRED_SCOPES, CREATIVE_CLOUD_TOOL_ACTIONS, type CreativeCloudClient, type CreativeCloudClientSave, type CreativeCloudDisconnectResult, type CreativeCloudResult } from "../shared/creativeCloud";
import type { SecureSecretStore } from "./secureSecretStore";
import type { AdobeDocumentExecutionContext } from "./adobeDocumentService";
import { createMcpPKCE } from "./mcpOAuthProtocol";
import { sqliteFilename } from "./sqliteFilename";
import { withAdobeWorkspaceBoundary } from "./adobePortability";

const IMS = "https://ims-na1.adobelogin.com", LIBRARIES = "https://cc-libraries.adobe.io", ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const BEARER = /^[A-Za-z0-9._~+/-]+=*$/, LIMIT = 8 * 1024 * 1024;
const hash = (value: string) => createHash("sha256").update(value).digest("hex");
const key = (value: unknown, label: string): string => { if (typeof value !== "string" || !ID.test(value)) throw new Error(`Invalid Creative Cloud ${label}.`); return value; };
const text = (value: unknown, label: string): string => { if (typeof value !== "string" || !value.trim() || value.length > 4096 || /[\r\n\0]/.test(value)) throw new Error(`Invalid Creative Cloud ${label}.`); return value.trim(); };
const object = (value: unknown): Record<string, unknown> => { if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Creative Cloud data must be an object."); return value as Record<string, unknown>; };
const exact = (value: Record<string, unknown>, fields: string[]): void => { if (Object.keys(value).some(name => !fields.includes(name))) throw new Error("Creative Cloud request contains unsupported fields or a caller-supplied endpoint/credential."); };
const integer = (value: unknown, minimum = 0, maximum = Number.MAX_SAFE_INTEGER): number => { if (!Number.isSafeInteger(value) || Number(value) < minimum || Number(value) > maximum) throw new Error("Creative Cloud range/revision must be an exact allowed integer."); return Number(value); };
const resource = (value: unknown): string => { const part = text(value, "resource id"); if (!/^[A-Za-z0-9][A-Za-z0-9:._-]*$/.test(part)) throw new Error("Creative Cloud resource ids cannot contain paths or query operands."); return encodeURIComponent(part); };
const redirectUri = (value: unknown): string => { const url = new URL(text(value, "registered redirect URI")); if (url.protocol !== "https:" || url.username || url.password || url.search || url.hash || url.pathname === "/") throw new Error("Adobe requires an exact registered HTTPS redirect URI with a callback path."); return url.href; };
interface StoredClient extends Omit<CreativeCloudClient, "clientSecretConfigured" | "account" | "credentialPersistence" | "scopes"> { epoch: number; clientSecretId?: string; accountCredentialId?: string }
interface AccountCredential { accessToken: string; refreshToken?: string; expiresAt: number; scopes: string[]; subject: string; name?: string; email?: string }
interface Operation { visible: CreativeCloudResult; monitor?: string }
interface RequestPlan { method: "GET" | "POST" | "PUT" | "DELETE"; url: string; body?: Record<string, unknown> }
export interface CreativeCloudServiceOptions {
  /** Opens only after an explicit trusted current-user link intent. */
  authorize(input: { authorizationUrl: string; redirectUri: string; signal: AbortSignal }): Promise<string>;
  brainRoot(brainId: string): Promise<string>;
  admit(brainId: string, bytes: number, purpose: string): Promise<void>;
  reserveWrite(root: string, bytes: number): Promise<void>;
  fetch?: typeof fetch;
  now?: () => number;
}
export class CreativeCloudEffectError extends Error {
  constructor(message: string, readonly output: CreativeCloudResult) { super(message); this.name = "CreativeCloudEffectError"; }
}

/** Eligible-client Adobe account linking plus the actual Libraries REST surface. */
export class CreativeCloudService {
  private readonly links = new Map<string, AbortController>();
  private readonly refreshes = new Map<string, Promise<{ client: StoredClient; account: AccountCredential }>>();
  private readonly active = new Map<string, { brainId: string; controller: AbortController; requestSha256: string; work: Promise<unknown> }>();
  constructor(private readonly path: string, private readonly secrets: Pick<SecureSecretStore, "get" | "set" | "remove" | "has" | "persistence">, private readonly options: CreativeCloudServiceOptions) {}
  private now(): number { return this.options.now?.() ?? Date.now(); }
  private database(): DatabaseSync {
    try { const info = lstatSync(this.path); if (!info.isFile() || info.isSymbolicLink()) throw new Error("Creative Cloud device storage is not a regular owned file."); }
    catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; }
    const db = new DatabaseSync(sqliteFilename(this.path)); db.exec("PRAGMA trusted_schema=OFF; PRAGMA busy_timeout=1000; PRAGMA cache_size=-512"); return db;
  }
  async initialize(): Promise<void> {
    await mkdir(dirname(this.path), { recursive: true, mode: 0o700 }); const db = this.database();
    try { db.exec("PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; CREATE TABLE IF NOT EXISTS creative_cloud_clients(id TEXT PRIMARY KEY, revision INTEGER NOT NULL, epoch INTEGER NOT NULL, body TEXT NOT NULL); CREATE TABLE IF NOT EXISTS creative_cloud_revisions(id TEXT PRIMARY KEY, revision INTEGER NOT NULL); CREATE TABLE IF NOT EXISTS creative_cloud_results(brain_id TEXT NOT NULL,request_id TEXT NOT NULL,id TEXT NOT NULL,request_sha256 TEXT NOT NULL,body TEXT NOT NULL,PRIMARY KEY(brain_id,request_id),UNIQUE(brain_id,id));"); await chmod(this.path, 0o600); }
    finally { db.close(); }
  }
  private client(idValue: string): StoredClient {
    const db = this.database(); try { const value = db.prepare("SELECT body FROM creative_cloud_clients WHERE id=?").get(key(idValue, "client id"))?.body;
      if (typeof value !== "string") throw new Error("Configure an eligible Adobe Creative Cloud client before connecting an account."); return JSON.parse(value) as StoredClient; } finally { db.close(); }
  }
  private writeClient(next: StoredClient, expected?: StoredClient): void {
    const db = this.database(); try {
      db.exec("BEGIN IMMEDIATE"); const prior = db.prepare("SELECT revision,epoch FROM creative_cloud_clients WHERE id=?").get(next.id);
      if (expected ? !prior || prior.revision !== expected.revision || prior.epoch !== expected.epoch : Boolean(prior)) throw new Error("Creative Cloud configuration/account changed; review its current state.");
      db.prepare("INSERT INTO creative_cloud_clients VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET revision=excluded.revision,epoch=excluded.epoch,body=excluded.body").run(next.id, next.revision, next.epoch, JSON.stringify(next));
      db.prepare("INSERT OR REPLACE INTO creative_cloud_revisions VALUES(?,?)").run(next.id, next.revision); db.exec("COMMIT");
    } catch (error) { try { db.exec("ROLLBACK"); } catch { /* original error */ } throw error; } finally { db.close(); }
  }
  private async account(client: StoredClient): Promise<AccountCredential | undefined> {
    const raw = client.accountCredentialId ? await this.secrets.get(client.accountCredentialId) : undefined;
    if (!raw) return undefined; const row = object(JSON.parse(raw));
    if (typeof row.accessToken !== "string" || !BEARER.test(row.accessToken) || typeof row.expiresAt !== "number" || !Number.isFinite(row.expiresAt) || typeof row.subject !== "string" || !Array.isArray(row.scopes)) throw new Error("The stored Adobe account credential is invalid.");
    return row as unknown as AccountCredential;
  }
  private async summary(value: StoredClient): Promise<CreativeCloudClient> {
    const { epoch: _epoch, clientSecretId, accountCredentialId: _accountCredentialId, ...visible } = value, account = await this.account(value);
    return { ...visible, clientSecretConfigured: clientSecretId ? await this.secrets.has(clientSecretId) : false, credentialPersistence: this.secrets.persistence(),
      scopes: [...CREATIVE_CLOUD_REQUIRED_SCOPES, ...(value.offlineAccess ? ["offline_access"] : [])],
      account: this.links.has(value.id) ? { state: "linking" } : !account ? { state: "disconnected" } : {
        state: account.expiresAt > this.now() || account.refreshToken ? "linked" : "expired", expiresAt: new Date(account.expiresAt).toISOString(),
        ...(account.name ? { name: account.name } : {}), ...(account.email ? { email: account.email } : {}) } };
  }
  async listClients(): Promise<CreativeCloudClient[]> {
    const db = this.database(); let ids: string[]; try { ids = db.prepare("SELECT id FROM creative_cloud_clients ORDER BY id").all().map(row => String(row.id)); } finally { db.close(); }
    return Promise.all(ids.map(idValue => this.summary(this.client(idValue))));
  }
  /** Main-only startup configuration. No OAuth, token refresh or remote revoke. */
  async configureBackendClients(values: readonly Omit<CreativeCloudClientSave, "expectedRevision">[]): Promise<void> {
    const selected = new Set(values.map(value => value.id)), existing = await this.listClients();
    const desired: Array<Omit<CreativeCloudClientSave, "expectedRevision">> = [...values, ...existing.filter(value => !selected.has(value.id)).map(value => ({ id: value.id, label: value.label, clientId: value.clientId,
      redirectUri: value.redirectUri, authentication: value.authentication, enabled: false, offlineAccess: value.offlineAccess, eligibleClientConfirmed: true as const, retainedResultsAccepted: true as const }))];
    for (const value of desired) {
      let prior: StoredClient | undefined; try { prior = this.client(value.id); } catch (error) { if (!String(error).includes("Configure an eligible")) throw error; }
      const secret = prior?.clientSecretId ? await this.secrets.get(prior.clientSecretId) : undefined;
      const sameSecret = value.authentication === "native-pkce" ? !prior?.clientSecretId : value.clientSecret === undefined ? true : value.clientSecret === null ? !prior?.clientSecretId : secret === value.clientSecret.trim();
      const same = prior && sameSecret && ["label", "clientId", "redirectUri", "authentication", "enabled", "offlineAccess", "eligibleClientConfirmed", "retainedResultsAccepted"]
        .every(name => prior![name as keyof StoredClient] === value[name as keyof typeof value]);
      if (same) continue;
      const accountIdentityChanged = prior && (!value.enabled || !sameSecret || prior.clientId !== value.clientId || prior.redirectUri !== value.redirectUri || prior.authentication !== value.authentication || prior.offlineAccess !== value.offlineAccess);
      if (prior?.accountCredentialId && accountIdentityChanged) {
        const next = { ...prior, epoch: prior.epoch + 1 }; delete next.accountCredentialId;
        this.writeClient(next, prior); await this.cancelLink(prior.id); await this.secrets.remove(prior.accountCredentialId); prior = next;
      }
      await this.saveClient({ ...value, expectedRevision: prior?.revision ?? 0 });
    }
  }
  async saveClient(value: CreativeCloudClientSave): Promise<CreativeCloudClient> {
    const raw = object(value); exact(raw, ["id", "expectedRevision", "label", "clientId", "redirectUri", "authentication", "clientSecret", "enabled", "offlineAccess", "eligibleClientConfirmed", "retainedResultsAccepted"]);
    const idValue = key(raw.id, "configuration id"), expectedRevision = integer(raw.expectedRevision);
    if (!["native-pkce", "web-app"].includes(String(raw.authentication)) || typeof raw.enabled !== "boolean" || typeof raw.offlineAccess !== "boolean" || raw.eligibleClientConfirmed !== true || raw.retainedResultsAccepted !== true)
      throw new Error("Review the eligible Adobe client, user-account scopes and complete result retention before saving.");
    let prior: StoredClient | undefined; try { prior = this.client(idValue); } catch (error) { if (!String(error).includes("Configure an eligible")) throw error; }
    if ((prior?.revision ?? 0) !== expectedRevision) throw new Error("Creative Cloud client changed; review its current revision.");
    const clientId = text(raw.clientId, "Adobe client id"), redirect = redirectUri(raw.redirectUri), authentication = raw.authentication as StoredClient["authentication"];
    if (prior?.accountCredentialId && (prior.clientId !== clientId || prior.redirectUri !== redirect || prior.authentication !== authentication || prior.offlineAccess !== raw.offlineAccess))
      throw new Error("Disconnect the linked Adobe account before changing its client, redirect, scopes or authentication method.");
    const db = this.database(); let last: number; try { last = Number(db.prepare("SELECT revision FROM creative_cloud_revisions WHERE id=?").get(idValue)?.revision ?? 0); } finally { db.close(); }
    const next: StoredClient = { id: idValue, revision: Math.max(expectedRevision, last) + 1, epoch: (prior?.epoch ?? 0) + 1,
      label: text(raw.label, "connection label"), clientId, redirectUri: redirect, authentication, enabled: raw.enabled, offlineAccess: raw.offlineAccess,
      eligibleClientConfirmed: true, retainedResultsAccepted: true, ...(prior?.clientSecretId ? { clientSecretId: prior.clientSecretId } : {}), ...(prior?.accountCredentialId ? { accountCredentialId: prior.accountCredentialId } : {}) };
    let created: string | undefined;
    if (authentication === "native-pkce" && raw.clientSecret !== undefined && raw.clientSecret !== null) throw new Error("A native Adobe PKCE client does not use a client secret.");
    if (authentication === "native-pkce" || raw.clientSecret === null) delete next.clientSecretId;
    else if (raw.clientSecret !== undefined) { created = `adobe-cc-client:${idValue}:${randomUUID()}`; await this.secrets.set(created, text(raw.clientSecret, "client secret")); next.clientSecretId = created; }
    if (next.enabled && authentication === "web-app" && !next.clientSecretId) throw new Error("This Adobe Web App client requires its own securely stored secret.");
    try { await this.options.reserveWrite(dirname(this.path), 16384); this.writeClient(next, prior); }
    catch (error) { if (created) await this.secrets.remove(created).catch(() => undefined); throw error; }
    this.links.get(idValue)?.abort(new Error("Adobe client configuration changed."));
    if (prior?.clientSecretId && prior.clientSecretId !== next.clientSecretId) await this.secrets.remove(prior.clientSecretId);
    return this.summary(next);
  }
  private assertClient(expected: StoredClient, signal: AbortSignal): StoredClient {
    signal.throwIfAborted(); const value = this.client(expected.id);
    if (!value.enabled || value.revision !== expected.revision || value.epoch !== expected.epoch) throw new Error("Creative Cloud connection/account authority changed."); return value;
  }
  private async responseJson(response: Response, maximum = LIMIT, admit?: (bytes: number) => Promise<void>, signal?: AbortSignal): Promise<Record<string, unknown>> {
    if (!response.body) return {}; const reader = response.body.getReader(), pieces: Uint8Array[] = []; let bytes = 0;
    const aborted = (): void => { void reader.cancel(signal?.reason).catch(() => undefined); }; signal?.addEventListener("abort", aborted, { once: true });
    try { for (;;) { signal?.throwIfAborted(); const part = await reader.read(); signal?.throwIfAborted(); if (part.done) break; bytes += part.value.byteLength; if (bytes > maximum) throw new Error("Adobe response exceeds the admitted metadata page."); await admit?.(bytes * 8 + 65536); pieces.push(part.value); }
      return object(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(Buffer.concat(pieces)))); }
    finally { signal?.removeEventListener("abort", aborted); await reader.cancel().catch(() => undefined); reader.releaseLock(); }
  }
  private async imsRequest(path: string, client: StoredClient, body: URLSearchParams | undefined, signal: AbortSignal, bearer?: string): Promise<Response> {
    this.assertClient(client, signal); const headers: Record<string, string> = { Accept: "application/json" };
    if (body) {
      headers["Content-Type"] = "application/x-www-form-urlencoded";
      if (client.authentication === "web-app") { const secret = client.clientSecretId ? await this.secrets.get(client.clientSecretId) : undefined; if (!secret) throw new Error("Adobe client secret is unavailable in this OS session."); headers.Authorization = `Basic ${Buffer.from(`${client.clientId}:${secret}`).toString("base64")}`; }
      else body.set("client_id", client.clientId);
    }
    if (bearer) headers.Authorization = `Bearer ${bearer}`;
    let response: Response;
    try { response = await (this.options.fetch ?? fetch)(`${IMS}${path}`, { method: body ? "POST" : "GET", headers, ...(body ? { body: body.toString() } : {}), redirect: "manual", credentials: "omit", signal: AbortSignal.any([signal, AbortSignal.timeout(30000)]) }); }
    catch { signal.throwIfAborted(); throw new Error("Adobe authentication could not be reached. No automatic retry occurred."); }
    try { this.assertClient(client, signal); } catch (error) { await response.body?.cancel().catch(() => undefined); throw error; }
    if (!response.ok) { await response.body?.cancel(); throw new Error(`Adobe authentication returned HTTP ${response.status}; credentials were not forwarded to redirects.`); } return response;
  }
  private async token(client: StoredClient, body: URLSearchParams, signal: AbortSignal, prior?: AccountCredential): Promise<AccountCredential> {
    const row = await this.responseJson(await this.imsRequest("/ims/token/v3", client, body, signal), 1024 * 1024, undefined, signal);
    if (typeof row.access_token !== "string" || !BEARER.test(row.access_token) || row.access_token.length > 64000 || typeof row.token_type !== "string" || row.token_type.toLowerCase() !== "bearer" || !Number.isSafeInteger(row.expires_in) || Number(row.expires_in) < 1 || Number(row.expires_in) > Number.MAX_SAFE_INTEGER / 1000)
      throw new Error("Adobe returned an invalid account token or lifetime.");
    if (row.refresh_token !== undefined && (typeof row.refresh_token !== "string" || !row.refresh_token || row.refresh_token.length > 64000 || /[\r\n\0]/.test(row.refresh_token))) throw new Error("Adobe returned an invalid refresh token.");
    const scopes = typeof row.scope === "string" ? row.scope.split(/[ ,]+/).filter(Boolean) : [...CREATIVE_CLOUD_REQUIRED_SCOPES, ...(client.offlineAccess ? ["offline_access"] : [])];
    if (CREATIVE_CLOUD_REQUIRED_SCOPES.some(scope => !scopes.includes(scope))) throw new Error("The Adobe account did not grant the required Libraries scopes.");
    let subject = typeof row.sub === "string" ? row.sub : prior?.subject;
    let name = prior?.name, email = prior?.email;
    if (!prior) {
      const profile = await this.responseJson(await this.imsRequest(`/ims/userinfo/v2?client_id=${encodeURIComponent(client.clientId)}`, client, undefined, signal, row.access_token), 1024 * 1024, undefined, signal);
      if (typeof profile.sub !== "string" || subject && subject !== profile.sub) throw new Error("Adobe account identity did not match its authorization response.");
      subject = profile.sub; if (typeof profile.name === "string") name = profile.name; if (typeof profile.email === "string") email = profile.email;
    }
    if (!subject) throw new Error("Adobe returned no account identity.");
    return { accessToken: row.access_token, expiresAt: this.now() + Number(row.expires_in) * 1000, scopes, subject,
      ...(client.offlineAccess && typeof row.refresh_token === "string" ? { refreshToken: row.refresh_token } : client.offlineAccess && prior?.refreshToken ? { refreshToken: prior.refreshToken } : {}), ...(name ? { name } : {}), ...(email ? { email } : {}) };
  }
  private async storeAccount(client: StoredClient, account: AccountCredential, signal: AbortSignal): Promise<StoredClient> {
    this.assertClient(client, signal); const credentialId = `adobe-cc-account:${client.id}:${randomUUID()}`;
    await this.secrets.set(credentialId, JSON.stringify(account));
    try { this.assertClient(client, signal); const next = { ...client, epoch: client.epoch + 1, accountCredentialId: credentialId }; this.writeClient(next, client); if (client.accountCredentialId) await this.secrets.remove(client.accountCredentialId); return next; }
    catch (error) { await this.secrets.remove(credentialId).catch(() => undefined); throw error; }
  }
  async link(idValue: string, expectedRevision: number): Promise<CreativeCloudClient> {
    const prior = this.client(idValue); if (prior.revision !== expectedRevision || !prior.enabled) throw new Error("Review the current enabled Adobe client before linking.");
    this.links.get(idValue)?.abort(new Error("Adobe sign-in was replaced."));
    const client = { ...prior, epoch: prior.epoch + 1 }; this.writeClient(client, prior);
    const controller = new AbortController(), signal = AbortSignal.any([controller.signal, AbortSignal.timeout(10 * 60_000)]); this.links.set(idValue, controller);
    const pkce = createMcpPKCE(), url = new URL(`${IMS}/ims/authorize/v2`);
    for (const [name, value] of Object.entries({ client_id: client.clientId, redirect_uri: client.redirectUri, response_type: "code", state: pkce.state,
      scope: [...CREATIVE_CLOUD_REQUIRED_SCOPES, ...(client.offlineAccess ? ["offline_access"] : [])].join(","),
      ...(client.authentication === "native-pkce" ? { code_challenge: pkce.challenge, code_challenge_method: "S256" } : {}) })) url.searchParams.set(name, value);
    try {
      const returned = new URL(await this.options.authorize({ authorizationUrl: url.href, redirectUri: client.redirectUri, signal })); this.assertClient(client, signal);
      const expected = new URL(client.redirectUri), state = returned.searchParams.get("state") ?? "", code = returned.searchParams.get("code");
      if (returned.origin !== expected.origin || returned.pathname !== expected.pathname || returned.hash || returned.searchParams.getAll("state").length !== 1 || Buffer.byteLength(state) !== Buffer.byteLength(pkce.state) || !timingSafeEqual(Buffer.from(state), Buffer.from(pkce.state)) ||
        returned.searchParams.has("error") || returned.searchParams.getAll("code").length !== 1 || typeof code !== "string" || !code || code.length > 64000 || /[\r\n\0]/.test(code) || returned.searchParams.has("iss") && returned.searchParams.get("iss") !== IMS)
        throw new Error("Adobe sign-in was declined or its callback did not match the pending account link.");
      const body = new URLSearchParams({ grant_type: "authorization_code", code, ...(client.authentication === "native-pkce" ? { code_verifier: pkce.verifier } : {}) });
      const account = await this.token(client, body, signal); const saved = await this.storeAccount(client, account, signal);
      if (this.links.get(idValue) === controller) this.links.delete(idValue); return this.summary(saved);
    } finally { if (this.links.get(idValue) === controller) this.links.delete(idValue); }
  }
  async cancelLink(idValue: string): Promise<void> { key(idValue, "configuration id"); this.links.get(idValue)?.abort(new Error("Adobe sign-in was cancelled.")); this.links.delete(idValue); }
  async disconnect(idValue: string, expectedRevision: number): Promise<CreativeCloudDisconnectResult> {
    const prior = this.client(idValue); if (prior.revision !== expectedRevision) throw new Error("Adobe client changed; review its current revision.");
    const account = await this.account(prior); const next = { ...prior, epoch: prior.epoch + 1 }; delete next.accountCredentialId;
    this.writeClient(next, prior); await this.cancelLink(idValue); if (prior.accountCredentialId) await this.secrets.remove(prior.accountCredentialId);
    if (!account) return { localDisconnected: true, providerRevocation: "not-needed" };
    try {
      const signal = AbortSignal.timeout(30000);
      for (const token of [...new Set([account.accessToken, account.refreshToken].filter((value): value is string => Boolean(value)))]) {
        const response = await this.imsRequest("/ims/revoke", next, new URLSearchParams({ token }), signal); await response.body?.cancel();
      }
      return { localDisconnected: true, providerRevocation: "complete" };
    } catch { return { localDisconnected: true, providerRevocation: "failed", message: "Disconnected locally. Adobe revocation could not be confirmed; revoke this app in Adobe Connected applications if needed." }; }
  }
  async removeClient(idValue: string, expectedRevision: number): Promise<void> {
    await this.disconnect(idValue, expectedRevision); const prior = this.client(idValue), db = this.database();
    try { db.exec("BEGIN IMMEDIATE"); db.prepare("DELETE FROM creative_cloud_clients WHERE id=? AND revision=? AND epoch=?").run(prior.id, prior.revision, prior.epoch); db.prepare("INSERT OR REPLACE INTO creative_cloud_revisions VALUES(?,?)").run(prior.id, prior.revision + 1); db.exec("COMMIT"); }
    catch (error) { try { db.exec("ROLLBACK"); } catch { /* original error */ } throw error; } finally { db.close(); }
    if (prior.clientSecretId) await this.secrets.remove(prior.clientSecretId);
  }
  private async authorized(client: StoredClient, signal: AbortSignal, assertCurrent: () => Promise<void>): Promise<{ client: StoredClient; account: AccountCredential }> {
    await assertCurrent(); this.assertClient(client, signal); if (this.links.has(client.id)) throw new Error("Creative Cloud sign-in is in progress; wait for the reviewed account link.");
    const account = await this.account(client); if (!account) throw new Error("Connect your Adobe account in Tools before using Creative Cloud.");
    if (account.expiresAt > this.now() + 30000) return { client, account };
    if (!account.refreshToken) throw new Error("Adobe sign-in expired. Reconnect the account in Tools.");
    const pending = this.refreshes.get(client.id); if (pending) { const result = await pending; await assertCurrent(); this.assertClient(result.client, signal); return result; }
    const work = (async () => { await assertCurrent(); const refreshed = await this.token(client, new URLSearchParams({ grant_type: "refresh_token", refresh_token: account.refreshToken! }), signal, account);
      await assertCurrent(); return { client: await this.storeAccount(client, refreshed, signal), account: refreshed }; })();
    this.refreshes.set(client.id, work); try { return await work; } finally { if (this.refreshes.get(client.id) === work) this.refreshes.delete(client.id); }
  }
  private plan(action: string, args: Record<string, unknown>): RequestPlan {
    const base = `${LIBRARIES}/api/v1/libraries`, path = args.libraryId !== undefined ? `${base}/${resource(args.libraryId)}` : base;
    const page = (maximum: number) => `start=${integer(args.start ?? 0)}&limit=${integer(args.limit ?? Math.min(maximum, 10), 1, maximum)}`;
    if (action === "libraries") { exact(args, ["clientId", "expectedRevision", "start", "limit"]); return { method: "GET", url: `${base}?${page(10)}` }; }
    if (action === "library") { exact(args, ["clientId", "expectedRevision", "libraryId"]); resource(args.libraryId); return { method: "GET", url: `${path}?selector=details` }; }
    if (action === "elements") { exact(args, ["clientId", "expectedRevision", "libraryId", "start", "limit"]); resource(args.libraryId); return { method: "GET", url: `${path}/elements?${page(100)}` }; }
    if (action === "element") { exact(args, ["clientId", "expectedRevision", "libraryId", "elementId"]); resource(args.libraryId); return { method: "GET", url: `${path}/elements/${resource(args.elementId)}?selector=representations` }; }
    if (action === "create-library") { exact(args, ["clientId", "expectedRevision", "name"]); return { method: "POST", url: `${base}?invocation_mode=sync`, body: { name: text(args.name, "library name") } }; }
    if (action === "rename-library") { exact(args, ["clientId", "expectedRevision", "libraryId", "name"]); resource(args.libraryId); return { method: "PUT", url: `${path}/metadata`, body: { name: text(args.name, "library name") } }; }
    if (action === "archive-element") { exact(args, ["clientId", "expectedRevision", "libraryId", "elementId"]); resource(args.libraryId); return { method: "DELETE", url: `${path}/elements/${resource(args.elementId)}` }; }
    if (action === "create-color") {
      exact(args, ["clientId", "expectedRevision", "libraryId", "name", "red", "green", "blue"]); resource(args.libraryId);
      const component = (value: unknown) => { if (typeof value !== "number" || !Number.isFinite(value) || value < 0 || value > 255) throw new Error("Creative Cloud RGB components must be between 0 and 255."); return value; };
      return { method: "POST", url: `${path}/elements?invocation_mode=sync`, body: { name: text(args.name, "color name"), type: "application/vnd.adobe.element.color+dcx",
        client: { deviceId: "omni-agi-studio", device: "Omni AGI Studio", app: "Omni AGI Studio" }, representations: [{ type: "application/vnd.adobe.color+json", relationship: "primary", "color#data": { mode: "RGB", value: { r: component(args.red), g: component(args.green), b: component(args.blue) }, type: "process" } }] } };
    }
    throw new Error("Unsupported Creative Cloud operation. This adapter does not claim arbitrary Photoshop/Illustrator document editing.");
  }
  private stored(brainId: string, resultId: string): Operation {
    const db = this.database(); try { const raw = db.prepare("SELECT body FROM creative_cloud_results WHERE brain_id=? AND id=?").get(key(brainId, "brain id"), key(resultId, "result id"))?.body;
      if (typeof raw !== "string") throw new Error("This Creative Cloud result does not belong to the current brain/device ledger."); return JSON.parse(raw) as Operation; } finally { db.close(); }
  }
  private byRequest(brainId: string, requestId: string): Operation | undefined {
    const db = this.database(); try { const raw = db.prepare("SELECT body FROM creative_cloud_results WHERE brain_id=? AND request_id=?").get(brainId, requestId)?.body; return typeof raw === "string" ? JSON.parse(raw) as Operation : undefined; } finally { db.close(); }
  }
  private async retain(operation: Operation): Promise<void> {
    const value = operation.visible, body = JSON.stringify(operation); await this.options.admit(value.brainId, Buffer.byteLength(body) * 8 + 65536, "Creative Cloud durable result"); await this.options.reserveWrite(dirname(this.path), Buffer.byteLength(body) * 4 + 8192);
    const db = this.database(); try {
      db.exec("BEGIN IMMEDIATE"); const prior = db.prepare("SELECT request_sha256 FROM creative_cloud_results WHERE brain_id=? AND request_id=?").get(value.brainId, value.requestId);
      if (prior && prior.request_sha256 !== value.requestSha256) throw new Error("Creative Cloud request id has different operands.");
      db.prepare("INSERT INTO creative_cloud_results VALUES(?,?,?,?,?) ON CONFLICT(brain_id,request_id) DO UPDATE SET body=excluded.body").run(value.brainId, value.requestId, value.id, value.requestSha256, body); db.exec("COMMIT");
    } catch (error) { try { db.exec("ROLLBACK"); } catch { /* original failure */ } throw error; } finally { db.close(); }
    const root = await this.options.brainRoot(value.brainId), { lstat, realpath } = await import("node:fs/promises");
    if (!(await lstat(root)).isDirectory() || (await realpath(root)) !== root || root.split(/[\\/]/).at(-1) !== value.brainId) throw new Error("Creative Cloud result owner directory is invalid.");
    await withAdobeWorkspaceBoundary(root, async () => {
      let directory = root; for (const name of ["adobe", "creative-cloud"]) { directory = join(directory, name); await mkdir(directory, { mode: 0o700 }).catch((error: NodeJS.ErrnoException) => { if (error.code !== "EEXIST") throw error; }); const info = await lstat(directory); if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Creative Cloud result storage crossed a link."); }
      await this.options.reserveWrite(root, Buffer.byteLength(JSON.stringify(value)) + 4096); const target = join(directory, `${value.id}.json`), temporary = `${target}.${randomUUID()}.tmp`, file = await open(temporary, "wx", 0o600);
      try { await file.writeFile(JSON.stringify(value), "utf8"); await file.sync(); } finally { await file.close(); }
      try { await rename(temporary, target); } finally { await unlink(temporary).catch(() => undefined); }
    });
  }
  async execute(brainId: string, action: string, args: Record<string, unknown>, requestId: string, signal: AbortSignal, context: AdobeDocumentExecutionContext): Promise<unknown> {
    key(brainId, "brain id"); key(requestId, "request id"); text(context?.policyRevision, "host policy revision");
    const guard = async () => { signal.throwIfAborted(); await context.assertCurrent(); signal.throwIfAborted(); }; await guard();
    if (!CREATIVE_CLOUD_TOOL_ACTIONS.includes(action as typeof CREATIVE_CLOUD_TOOL_ACTIONS[number])) throw new Error("Unsupported Creative Cloud action.");
    if (action === "accounts") { exact(args, []); return { provider: "adobe-creative-cloud-libraries", clients: await this.listClients(), builtInClient: false, publicClientApprovalRequired: true, desktopDocumentEditing: false }; }
    if (action === "result") {
      exact(args, ["resultId"]); const resultId = key(args.resultId, "result id");
      try { return this.stored(brainId, resultId).visible; }
      catch (error) {
        if (!String(error).includes("current brain/device ledger")) throw error;
        const { lstat, readFile, realpath } = await import("node:fs/promises"), root = await this.options.brainRoot(brainId), path = join(root, "adobe", "creative-cloud", `${resultId}.json`), info = await lstat(path);
        if (!info.isFile() || info.isSymbolicLink() || await realpath(path) !== path || info.size > LIMIT) throw new Error("Creative Cloud historical result is not a bounded safe receipt.");
        await this.options.admit(brainId, info.size * 8 + 65536, "Creative Cloud historical result"); const row = JSON.parse(await readFile(path, "utf8")) as CreativeCloudResult;
        await guard(); if (row.format !== "omni-creative-cloud-result" || row.brainId !== brainId || row.id !== resultId || row.authority !== "historical-not-live") throw new Error("Creative Cloud historical result belongs to another owner.");
        return { ...row, inherited: true, resumable: false };
      }
    }
    const controller = new AbortController(), activeSignal = AbortSignal.any([signal, controller.signal]), requestSha256 = hash(JSON.stringify({ action, args })), activeKey = JSON.stringify([brainId, requestId]);
    const existing = this.active.get(activeKey); if (existing) { if (existing.requestSha256 !== requestSha256) throw new Error("Creative Cloud request is already active with different operands."); const result = await existing.work; await guard(); return result; }
    const work = this.dispatch(brainId, action, args, requestId, requestSha256, activeSignal, context); this.active.set(activeKey, { brainId, controller, requestSha256, work });
    try { return await work; } finally { if (this.active.get(activeKey)?.work === work) this.active.delete(activeKey); }
  }
  private async dispatch(brainId: string, action: string, args: Record<string, unknown>, requestId: string, requestSha256: string, signal: AbortSignal, context: AdobeDocumentExecutionContext): Promise<unknown> {
    const guard = async () => { signal.throwIfAborted(); await context.assertCurrent(); signal.throwIfAborted(); };
    let operation: Operation | undefined, plan: RequestPlan;
    if (action === "operation-status") {
      exact(args, ["resultId"]); operation = this.stored(brainId, key(args.resultId, "result id")); if (operation.visible.state !== "pending" || !operation.monitor) return operation.visible;
      plan = { method: "GET", url: operation.monitor };
    } else {
      plan = this.plan(action, object(args)); const prior = this.byRequest(brainId, requestId);
      if (prior) { if (prior.visible.requestSha256 !== requestSha256) throw new Error("Creative Cloud request id has different operands."); return prior.visible; }
    }
    let client = this.client(operation?.visible.clientId ?? key(args.clientId, "configuration id"));
    if (client.revision !== (operation?.visible.clientRevision ?? integer(args.expectedRevision, 1))) throw new Error("Creative Cloud connection changed; review its current revision.");
    const authorized = await this.authorized(client, signal, guard); client = authorized.client; const account = authorized.account;
    await guard(); this.assertClient(client, signal);
    const endpoint = new URL(plan.url); if (endpoint.origin !== LIBRARIES || endpoint.username || endpoint.password || endpoint.hash) throw new Error("Creative Cloud returned an unreviewed operation monitor; no credential was forwarded.");
    operation ??= { visible: { format: "omni-creative-cloud-result", version: 1, id: randomUUID(), brainId, requestId, requestSha256, clientId: client.id, clientRevision: client.revision, action,
      state: "outcome-unknown", observedAt: new Date(this.now()).toISOString(), automaticRetry: false, untrustedTaskData: true, authority: "historical-not-live" } };
    // A private durable receipt precedes every external effect. On a lost ACK,
    // retrying the same request returns this state, never a duplicate write.
    await this.retain(operation); await guard(); this.assertClient(client, signal);
    try {
      const response = await (this.options.fetch ?? fetch)(endpoint.href, { method: plan.method, headers: { Accept: "application/json", Authorization: `Bearer ${account.accessToken}`, "x-api-key": client.clientId, "x-request-id": operation.visible.id,
        ...(plan.body ? { "Content-Type": "application/json" } : {}) }, ...(plan.body ? { body: JSON.stringify(plan.body) } : {}), redirect: "manual", credentials: "omit", signal: AbortSignal.any([signal, AbortSignal.timeout(30000)]) });
      await guard(); this.assertClient(client, signal); operation.visible.httpStatus = response.status;
      if (!response.ok) { await response.body?.cancel(); operation.visible.state = "failed"; operation.visible.message = `Creative Cloud returned HTTP ${response.status}; no automatic retry or redirect occurred.`; await this.retain(operation); throw new CreativeCloudEffectError(operation.visible.message, operation.visible); }
      const data = response.status === 204 ? {} : await this.responseJson(response, LIMIT, bytes => this.options.admit(brainId, bytes, "Creative Cloud response metadata"), signal);
      await guard(); this.assertClient(client, signal); const serialized = JSON.stringify(data);
      for (const secret of [account.accessToken, account.refreshToken]) if (secret && serialized.includes(secret)) throw new Error("Adobe reflected a private account token; result retention was refused.");
      operation.visible.observedAt = new Date(this.now()).toISOString(); operation.visible.data = data;
      if (response.status === 202) {
        const monitor = response.headers.get("location") ?? (typeof data.href === "string" ? data.href : operation.monitor);
        if (!monitor) throw new Error("Creative Cloud accepted asynchronous work without a pollable identity.");
        const url = new URL(monitor, LIBRARIES); if (url.origin !== LIBRARIES || url.username || url.password || url.hash) throw new Error("Creative Cloud returned an unsupported asynchronous monitor.");
        operation.monitor = url.href; operation.visible.state = "pending";
      } else { operation.visible.state = "complete"; delete operation.monitor; }
      await this.retain(operation); return operation.visible;
    } catch (error) {
      if (error instanceof CreativeCloudEffectError) throw error;
      operation.visible.message = error instanceof Error ? error.message : "Creative Cloud action was interrupted; no automatic retry occurred.";
      if (operation.visible.state !== "complete" && operation.visible.state !== "pending") operation.visible.state = "outcome-unknown";
      try { await this.retain(operation); } catch { /* preserve original possible-effect evidence */ }
      throw new CreativeCloudEffectError(operation.visible.message, operation.visible);
    }
  }
  async forget(brainId: string): Promise<void> {
    const owned = [...this.active.values()].filter(entry => entry.brainId === brainId);
    for (const entry of owned) entry.controller.abort(new Error("Creative Cloud action owner was retired; submitted cloud effects are not undone."));
    await Promise.allSettled(owned.map(entry => entry.work));
  }
  async close(): Promise<void> { for (const controller of this.links.values()) controller.abort(new Error("Studio is closing.")); for (const entry of this.active.values()) entry.controller.abort(new Error("Studio is closing.")); await Promise.allSettled([...this.active.values()].map(entry => entry.work)); }
}
