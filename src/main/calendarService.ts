import { createHash, randomUUID } from "node:crypto";
import { lstatSync } from "node:fs";
import { chmod, lstat, mkdir, open, realpath, rename, unlink } from "node:fs/promises";
import { dirname, join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { CALENDAR_ACTIONS, type CalendarConnection, type CalendarConnectionSave, type CalendarProvider, type CalendarToolContext, type CalendarToolResult } from "../shared/calendar";
import type { SecureSecretStore } from "./secureSecretStore";
import { sqliteFilename } from "./sqliteFilename";
import { withCalendarWorkspaceBoundary } from "./calendarPortability";
import { calendarCaldavDiscover, calendarCaldavEndpoint, calendarCaldavExecute, type CalendarCaldavCredential } from "./calendarCaldav";
import { calendarDate, calendarEtag, calendarEventInput, calendarExact, calendarId, calendarInteger, calendarObject, calendarRejectReflectedCredentials, calendarRestExecute, calendarStableId, calendarText, CalendarHttpError, type CalendarHttpContext, type CalendarRemoteArguments } from "./calendarProvider";
import { calendarOAuthCallback, calendarOAuthExchange, calendarOAuthStart, type CalendarAuthorizationRequest, type CalendarAuthorizationResult, type CalendarOAuthClient, type CalendarOAuthCredential } from "./calendarOAuth";

type Secrets = Pick<SecureSecretStore, "get" | "set" | "remove" | "has" | "persistence">;
interface StoredConnection extends Omit<CalendarConnection, "connected" | "credentialPersistence"> {
  epoch: number; accountId?: string; clientSecretId?: string; passwordId?: string;
}
type Credential = CalendarOAuthCredential | CalendarCaldavCredential;
type OperationState = "pending" | "complete" | "failed" | "uncertain";
interface Operation {
  id: string; brainId: string; requestId: string; fingerprint: string; connectionId: string; revision: number;
  provider: CalendarProvider; action: string; createdAt: string; updatedAt: string; state: OperationState;
  dispatched: boolean; result?: unknown; message?: string;
}
export interface CalendarServiceOptions {
  authorize(request: CalendarAuthorizationRequest): Promise<CalendarAuthorizationResult>;
  brainRoot?(brainId: string): Promise<string>;
  admit?(brainId: string, bytes: number, purpose: string): Promise<void>;
  reserveWrite?(root: string, bytes: number): Promise<void>;
  fetch?: typeof fetch;
  now?: () => number;
}
export class CalendarEffectError extends Error {
  constructor(message: string, readonly output: CalendarToolResult) { super(message); this.name = "CalendarEffectError"; }
}
const canonical = (value: unknown): unknown => Array.isArray(value) ? value.map(canonical) : value && typeof value === "object"
  ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => a.localeCompare(b)).map(([key, item]) => [key, canonical(item)])) : value;
const fingerprint = (action: string, args: unknown) => createHash("sha256").update(JSON.stringify(canonical({ action, args }))).digest("hex");
const isEffect = (action: string) => ["create", "update", "delete"].includes(action);

/** Device-private connection authority; native tool results remain ordinary learnable task data. */
export class CalendarService {
  private readonly connecting = new Map<string, AbortController>();
  private readonly refreshing = new Map<string, Promise<{ connection: StoredConnection; credential: Credential }>>();
  private readonly active = new Map<string, { brainId: string; fingerprint: string; controller: AbortController; work: Promise<CalendarToolResult> }>();
  private readonly shutdownController = new AbortController();
  constructor(private readonly path: string, private readonly secrets: Secrets, private readonly options: CalendarServiceOptions) {}
  private now(): number { return this.options.now?.() ?? Date.now(); }
  private database(): DatabaseSync {
    try { const info = lstatSync(this.path); if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1) throw new Error("Calendar device storage is not a private regular file."); }
    catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; }
    const db = new DatabaseSync(sqliteFilename(this.path)); db.exec("PRAGMA trusted_schema=OFF; PRAGMA busy_timeout=1000; PRAGMA cache_size=-512"); return db;
  }
  async initialize(): Promise<void> {
    await mkdir(dirname(this.path), { recursive: true, mode: 0o700 }); const db = this.database();
    try {
      db.exec("PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; CREATE TABLE IF NOT EXISTS calendar_connections(id TEXT PRIMARY KEY,revision INTEGER NOT NULL,epoch INTEGER NOT NULL,body TEXT NOT NULL); CREATE TABLE IF NOT EXISTS calendar_revisions(id TEXT PRIMARY KEY,revision INTEGER NOT NULL); CREATE TABLE IF NOT EXISTS calendar_operations(brain_id TEXT NOT NULL,request_id TEXT NOT NULL,body TEXT NOT NULL,PRIMARY KEY(brain_id,request_id));");
      // A process may have died after dispatch. Never silently retry those effects on restart.
      db.prepare("UPDATE calendar_operations SET body=json_set(body,'$.state',CASE WHEN json_extract(body,'$.dispatched') THEN 'uncertain' ELSE 'failed' END,'$.updatedAt',?,'$.message','The app stopped before an outcome was confirmed. Inspect the provider before deciding on a new request; nothing was automatically retried.') WHERE json_extract(body,'$.state')='pending'").run(new Date(this.now()).toISOString());
      await chmod(this.path, 0o600);
    } finally { db.close(); }
  }
  private connection(id: string, required = true): StoredConnection | undefined {
    const db = this.database(); try { const raw = db.prepare("SELECT body FROM calendar_connections WHERE id=?").get(calendarId(id))?.body;
      if (typeof raw !== "string") { if (required) throw new Error("Configure a calendar connection in Settings first."); return undefined; } return JSON.parse(raw) as StoredConnection;
    } finally { db.close(); }
  }
  private write(next: StoredConnection, prior?: StoredConnection): void {
    const db = this.database(); try {
      db.exec("BEGIN IMMEDIATE"); const current = db.prepare("SELECT revision,epoch FROM calendar_connections WHERE id=?").get(next.id);
      if (prior ? !current || current.revision !== prior.revision || current.epoch !== prior.epoch : Boolean(current)) throw new Error("Calendar connection changed; review its latest settings before continuing.");
      db.prepare("INSERT INTO calendar_connections VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET revision=excluded.revision,epoch=excluded.epoch,body=excluded.body").run(next.id, next.revision, next.epoch, JSON.stringify(next));
      db.prepare("INSERT OR REPLACE INTO calendar_revisions VALUES(?,?)").run(next.id, next.revision); db.exec("COMMIT");
    } catch (error) { try { db.exec("ROLLBACK"); } catch { /* Original error. */ } throw error; } finally { db.close(); }
  }
  private assertConnection(expected: StoredConnection, signal: AbortSignal): StoredConnection {
    signal.throwIfAborted(); this.shutdownController.signal.throwIfAborted(); const current = this.connection(expected.id)!;
    if (!current.enabled || current.revision !== expected.revision || current.epoch !== expected.epoch) throw new Error("Calendar connection/account authority changed.");
    return current;
  }
  private async visible(connection: StoredConnection): Promise<CalendarConnection> {
    const { epoch: _epoch, accountId, passwordId: _password, clientSecretId: _secret, ...data } = connection;
    return { ...data, connected: Boolean(accountId && await this.secrets.has(accountId)), credentialPersistence: this.secrets.persistence() };
  }
  async list(): Promise<CalendarConnection[]> {
    const db = this.database(); let rows: StoredConnection[];
    try { rows = db.prepare("SELECT body FROM calendar_connections ORDER BY id").all().map(row => JSON.parse(String(row.body)) as StoredConnection); } finally { db.close(); }
    return Promise.all(rows.map(row => this.visible(row)));
  }
  async save(value: CalendarConnectionSave): Promise<CalendarConnection> {
    this.shutdownController.signal.throwIfAborted(); const raw = calendarObject(value);
    calendarExact(raw, ["id", "expectedRevision", "provider", "label", "enabled", "readOnly", "clientId", "clientSecret", "endpoint", "username", "password"]);
    const id = calendarId(raw.id), expected = calendarInteger(raw.expectedRevision), prior = this.connection(id, false);
    if ((prior?.revision ?? 0) !== expected) throw new Error("Calendar settings changed; reload their current revision.");
    if (!["google", "outlook", "caldav"].includes(String(raw.provider)) || typeof raw.enabled !== "boolean" || typeof raw.readOnly !== "boolean") throw new Error("Choose a supported calendar provider and explicit enabled/read-only settings.");
    const provider = raw.provider as CalendarProvider, label = calendarText(raw.label, "connection label", 256);
    const next: StoredConnection = { id, revision: expected + 1, epoch: (prior?.epoch ?? 0) + 1, provider, label, enabled: raw.enabled, readOnly: raw.readOnly };
    const db = this.database(); try { next.revision = Math.max(next.revision, Number(db.prepare("SELECT revision FROM calendar_revisions WHERE id=?").get(id)?.revision ?? 0) + 1); } finally { db.close(); }
    if (provider === "caldav") {
      if (raw.clientId !== undefined || raw.clientSecret !== undefined) throw new Error("CalDAV uses its account and app-specific password, not OAuth client credentials.");
      next.endpoint = calendarCaldavEndpoint(raw.endpoint ?? "https://caldav.icloud.com/"); next.username = calendarText(raw.username, "CalDAV account", 1024);
      if (next.username.includes(":")) throw new Error("CalDAV account cannot contain a Basic-auth separator.");
    } else {
      if (raw.endpoint !== undefined || raw.username !== undefined || raw.password !== undefined) throw new Error("Google/Outlook use fixed provider endpoints and browser OAuth only.");
      next.clientId = calendarText(raw.clientId, "OAuth client id", 2048);
    }
    const sameIdentity = prior && prior.provider === next.provider && prior.clientId === next.clientId && prior.endpoint === next.endpoint && prior.username === next.username;
    if (sameIdentity) { next.clientSecretId = prior.clientSecretId; next.passwordId = prior.passwordId; }
    const created: string[] = []; let credentialChanged = false;
    try {
      if (raw.clientSecret !== undefined) {
        credentialChanged = true; delete next.clientSecretId;
        if (raw.clientSecret !== null) { const secret = calendarText(raw.clientSecret, "client secret", 30000), key = `calendar-client:${id}:${randomUUID()}`; await this.secrets.set(key, secret); created.push(key); next.clientSecretId = key; }
      }
      if (raw.password !== undefined) {
        credentialChanged = true; const password = calendarText(raw.password, "app-specific password", 30000), key = `calendar-password:${id}:${randomUUID()}`;
        await this.secrets.set(key, password); created.push(key); next.passwordId = key;
      }
      if (provider === "caldav" && !next.passwordId) throw new Error("Enter an app-specific password for this CalDAV account.");
      if (sameIdentity && !credentialChanged && prior?.readOnly === next.readOnly && next.enabled) next.accountId = prior.accountId;
      await this.options.reserveWrite?.(dirname(this.path), 16384); this.write(next, prior);
    } catch (error) { await Promise.all(created.map(key => this.secrets.remove(key).catch(() => false))); throw error; }
    await this.cancelConnect(id);
    for (const key of [prior?.accountId, prior?.clientSecretId, prior?.passwordId]) if (key && ![next.accountId, next.clientSecretId, next.passwordId].includes(key)) await this.secrets.remove(key);
    return this.visible(next);
  }
  private async account(connection: StoredConnection): Promise<Credential> {
    const raw = connection.accountId ? await this.secrets.get(connection.accountId) : undefined;
    if (!raw) throw new Error("Connect this calendar account in Settings before using it.");
    const value = calendarObject(JSON.parse(raw));
    if (connection.provider === "caldav") {
      if (value.kind !== "caldav" || typeof value.password !== "string" || typeof value.home !== "string") throw new Error("Stored CalDAV authorization is invalid.");
    } else if (value.kind !== "oauth" || typeof value.accessToken !== "string" || typeof value.expiresAt !== "number" || !Array.isArray(value.scopes)) throw new Error("Stored calendar authorization is invalid.");
    return value as unknown as Credential;
  }
  private oauthClient(connection: StoredConnection): CalendarOAuthClient {
    if (connection.provider === "caldav" || !connection.clientId) throw new Error("This connection is not configured for OAuth.");
    return { provider: connection.provider, clientId: connection.clientId, readOnly: connection.readOnly };
  }
  private async storeAccount(connection: StoredConnection, credential: Credential, signal: AbortSignal, incrementRevision = false): Promise<StoredConnection> {
    this.assertConnection(connection, signal); const accountId = `calendar-account:${connection.id}:${randomUUID()}`;
    await this.secrets.set(accountId, JSON.stringify(credential));
    try {
      this.assertConnection(connection, signal); const next = { ...connection, accountId, epoch: connection.epoch + 1, revision: connection.revision + (incrementRevision ? 1 : 0) };
      this.write(next, connection); if (connection.accountId) await this.secrets.remove(connection.accountId); return next;
    } catch (error) { await this.secrets.remove(accountId).catch(() => false); throw error; }
  }
  async connect(idValue: string, expectedRevision: number): Promise<CalendarConnection> {
    const id = calendarId(idValue), prior = this.connection(id)!;
    if (prior.revision !== calendarInteger(expectedRevision) || !prior.enabled) throw new Error("Review the current enabled calendar connection before connecting.");
    await this.cancelConnect(id); const connection = { ...prior, epoch: prior.epoch + 1 }; this.write(connection, prior);
    const controller = new AbortController(), signal = AbortSignal.any([controller.signal, this.shutdownController.signal, AbortSignal.timeout(10 * 60_000)]);
    this.connecting.set(id, controller);
    const context: CalendarHttpContext = { fetch: this.options.fetch, signal, assertCurrent: async () => { this.assertConnection(connection, signal); } };
    try {
      let credential: Credential;
      if (connection.provider === "caldav") {
        const password = connection.passwordId ? await this.secrets.get(connection.passwordId) : undefined;
        if (!password || !connection.endpoint || !connection.username) throw new Error("Enter this CalDAV account's app-specific password first.");
        const home = await calendarCaldavDiscover({ ...context, endpoint: connection.endpoint, username: connection.username, password, beforeEffect: async () => { throw new Error("Calendar connect may not mutate provider data."); } });
        credential = { kind: "caldav", password, home };
      } else {
        const client = this.oauthClient(connection), start = calendarOAuthStart(client);
        const result = await this.options.authorize({ ...start.request, signal }); this.assertConnection(connection, signal);
        const callback = calendarOAuthCallback(result, start.state), clientSecret = connection.clientSecretId ? await this.secrets.get(connection.clientSecretId) : undefined;
        credential = await calendarOAuthExchange(client, { ...callback, verifier: start.verifier }, context, this.now(), clientSecret);
      }
      const saved = await this.storeAccount(connection, credential, signal, true); return this.visible(saved);
    } finally { if (this.connecting.get(id) === controller) this.connecting.delete(id); }
  }
  async cancelConnect(idValue: string): Promise<void> { const id = calendarId(idValue); this.connecting.get(id)?.abort(new Error("Calendar sign-in was cancelled.")); this.connecting.delete(id); }
  async disconnect(idValue: string, expectedRevision: number): Promise<CalendarConnection> {
    const prior = this.connection(calendarId(idValue))!;
    if (prior.revision !== calendarInteger(expectedRevision)) throw new Error("Calendar settings changed; reload before disconnecting.");
    const next = { ...prior, revision: prior.revision + 1, epoch: prior.epoch + 1 }; delete next.accountId; delete next.passwordId;
    this.write(next, prior); await this.cancelConnect(prior.id);
    for (const key of [prior.accountId, prior.passwordId]) if (key) await this.secrets.remove(key);
    return this.visible(next);
  }
  async remove(idValue: string, expectedRevision: number): Promise<void> {
    const id = calendarId(idValue), prior = this.connection(id)!;
    if (prior.revision !== calendarInteger(expectedRevision)) throw new Error("Calendar settings changed; reload before removing.");
    const db = this.database(); try {
      db.exec("BEGIN IMMEDIATE"); const result = db.prepare("DELETE FROM calendar_connections WHERE id=? AND revision=? AND epoch=?").run(id, prior.revision, prior.epoch);
      if (!result.changes) throw new Error("Calendar connection changed during removal.");
      db.prepare("INSERT OR REPLACE INTO calendar_revisions VALUES(?,?)").run(id, prior.revision + 1); db.exec("COMMIT");
    } catch (error) { try { db.exec("ROLLBACK"); } catch { /* Original error. */ } throw error; } finally { db.close(); }
    await this.cancelConnect(id); for (const key of [prior.accountId, prior.passwordId, prior.clientSecretId]) if (key) await this.secrets.remove(key);
  }
  private async ready(connection: StoredConnection, signal: AbortSignal, context: CalendarToolContext): Promise<{ connection: StoredConnection; credential: Credential }> {
    this.assertConnection(connection, signal); const credential = await this.account(connection); this.assertConnection(connection, signal);
    if (credential.kind === "caldav" || credential.expiresAt > this.now() + 30_000) return { connection, credential };
    if (!credential.refreshToken) throw new Error("Calendar authorization expired; reconnect this account in Settings.");
    const key = `${connection.id}:${connection.epoch}`, pending = this.refreshing.get(key); if (pending) return pending;
    const work = (async () => {
      const client = this.oauthClient(connection), clientSecret = connection.clientSecretId ? await this.secrets.get(connection.clientSecretId) : undefined;
      const refreshed = await calendarOAuthExchange(client, { refreshToken: credential.refreshToken! }, { fetch: this.options.fetch, signal,
        assertCurrent: async () => { await context.assertCurrent(); this.assertConnection(connection, signal); } }, this.now(), clientSecret, credential);
      await context.assertCurrent(); const saved = await this.storeAccount(connection, refreshed, signal); return { connection: saved, credential: refreshed };
    })(); this.refreshing.set(key, work);
    try { return await work; } finally { if (this.refreshing.get(key) === work) this.refreshing.delete(key); }
  }
  private operation(brainId: string, requestId: string): Operation | undefined {
    const db = this.database(); try { const raw = db.prepare("SELECT body FROM calendar_operations WHERE brain_id=? AND request_id=?").get(brainId, requestId)?.body; return typeof raw === "string" ? JSON.parse(raw) as Operation : undefined; } finally { db.close(); }
  }
  private output(operation: Operation): CalendarToolResult {
    return { format: "omni-calendar", version: 1, action: operation.action, connectionId: operation.connectionId, provider: operation.provider, observedAt: operation.updatedAt, untrustedTaskData: true,
      data: { operationId: operation.id, requestId: operation.requestId, state: operation.state, dispatched: operation.dispatched, automaticRetry: false,
        ...(operation.result !== undefined ? { result: operation.result } : {}), ...(operation.message ? { message: operation.message } : {}) } };
  }
  private persistOperation(operation: Operation): void {
    const serialized = JSON.stringify(operation), db = this.database();
    try {
      db.exec("BEGIN IMMEDIATE"); const prior = db.prepare("SELECT body FROM calendar_operations WHERE brain_id=? AND request_id=?").get(operation.brainId, operation.requestId)?.body;
      if (typeof prior === "string" && (JSON.parse(prior) as Operation).fingerprint !== operation.fingerprint) throw new Error("Calendar request id is bound to different operands.");
      db.prepare("INSERT INTO calendar_operations VALUES(?,?,?) ON CONFLICT(brain_id,request_id) DO UPDATE SET body=excluded.body").run(operation.brainId, operation.requestId, serialized); db.exec("COMMIT");
    } catch (error) { try { db.exec("ROLLBACK"); } catch { /* Original error. */ } throw error; } finally { db.close(); }
  }
  private async retain(operation: Operation): Promise<void> {
    operation.updatedAt = new Date(this.now()).toISOString(); const serialized = JSON.stringify(operation);
    await this.options.admit?.(operation.brainId, Buffer.byteLength(serialized) * 8 + 65536, "Calendar durable result");
    await this.options.reserveWrite?.(dirname(this.path), Buffer.byteLength(serialized) * 2 + 8192);
    this.persistOperation(operation);
    if (this.options.brainRoot) {
      const root = await this.options.brainRoot(operation.brainId);
      if (!(await lstat(root)).isDirectory() || (await realpath(root)) !== root || root.split(/[\\/]/).at(-1) !== operation.brainId) throw new Error("Calendar result owner directory is invalid.");
      await withCalendarWorkspaceBoundary(root, async () => {
        const directory = join(root, "calendar-operations");
        await this.options.reserveWrite?.(root, Buffer.byteLength(serialized) * 2 + 8192);
        await mkdir(directory, { mode: 0o700 }).catch((error: NodeJS.ErrnoException) => { if (error.code !== "EEXIST") throw error; });
        const info = await lstat(directory); if (!info.isDirectory() || info.isSymbolicLink() || await realpath(directory) !== directory) throw new Error("Calendar result storage crossed a link.");
        const target = join(directory, `${operation.id}.json`), temporary = `${target}.${randomUUID()}.tmp`;
        try { const file = await open(temporary, "wx", 0o600); try { await file.writeFile(JSON.stringify({ ...this.output(operation), brainId: operation.brainId, authority: "historical-not-live" })); await file.sync(); } finally { await file.close(); } await rename(temporary, target); }
        finally { await unlink(temporary).catch(() => undefined); }
      });
    }
  }
  async execute(brainIdValue: string, action: string, value: unknown, requestIdValue: string, signal: AbortSignal, context: CalendarToolContext): Promise<CalendarToolResult> {
    const brainId = calendarId(brainIdValue), requestId = calendarText(requestIdValue, "request id", 256), args = calendarObject(value);
    if (!(CALENDAR_ACTIONS as readonly string[]).includes(action)) throw new Error("Unsupported calendar action.");
    signal.throwIfAborted(); this.shutdownController.signal.throwIfAborted(); await context.assertCurrent();
    if (action === "connections") {
      calendarExact(args, []); const data = await this.list(); await context.assertCurrent(); signal.throwIfAborted();
      return { format: "omni-calendar", version: 1, action, observedAt: new Date(this.now()).toISOString(), data, untrustedTaskData: true };
    }
    if (action === "operation") {
      calendarExact(args, ["requestId"]); const operation = this.operation(brainId, calendarText(args.requestId, "operation request id", 256));
      if (!operation) throw new Error("No calendar operation with that request id exists for this brain.");
      await context.assertCurrent(); signal.throwIfAborted(); return this.output(operation);
    }
    const allowed = ["connectionId", "expectedRevision", ...(action === "calendars" ? ["pageToken"] : ["calendarId"]),
      ...(action === "events" ? ["timeMin", "timeMax", "pageToken", "limit"] : []), ...(["event", "update", "delete"].includes(action) ? ["eventId"] : []),
      ...(["create", "update"].includes(action) ? ["event"] : []), ...(["update", "delete"].includes(action) ? ["etag"] : [])];
    calendarExact(args, allowed); const id = calendarId(args.connectionId), expectedRevision = calendarInteger(args.expectedRevision);
    const connection = this.connection(id)!;
    if (connection.revision !== expectedRevision || !connection.enabled) throw new Error("Calendar connection revision changed or is disabled; read connections before continuing.");
    if (isEffect(action) && connection.readOnly) throw new Error("This calendar connection is read-only; change it explicitly in Settings and reconnect before writing.");
    const remote: CalendarRemoteArguments = {};
    if (action !== "calendars") remote.calendarId = calendarText(args.calendarId, "calendar id", 8192);
    if (["event", "update", "delete"].includes(action)) remote.eventId = calendarText(args.eventId, "event id", 8192);
    if (["create", "update"].includes(action)) remote.event = calendarEventInput(args.event);
    if (["update", "delete"].includes(action)) remote.etag = calendarEtag(args.etag);
    if (args.pageToken !== undefined) remote.pageToken = calendarText(args.pageToken, "page token", 16000);
    if (action === "events") {
      remote.timeMin = calendarDate(args.timeMin); remote.timeMax = calendarDate(args.timeMax);
      if (Date.parse(remote.timeMax) <= Date.parse(remote.timeMin) || Date.parse(remote.timeMax) - Date.parse(remote.timeMin) > 366 * 86400_000) throw new Error("Read calendar events within a forward range of at most 366 days.");
      remote.limit = args.limit === undefined ? 100 : calendarInteger(args.limit, 1, 500);
    }
    const requestFingerprint = fingerprint(action, args), key = `${brainId}\0${requestId}`, active = this.active.get(key);
    if (active) { if (active.fingerprint !== requestFingerprint) throw new Error("Calendar request id is already bound to different operands."); const result = await active.work; await context.assertCurrent(); signal.throwIfAborted(); return result; }
    const retained = this.operation(brainId, requestId);
    if (retained) { if (retained.fingerprint !== requestFingerprint) throw new Error("Calendar request id is already bound to different operands."); await context.assertCurrent(); return this.output(retained); }
    const controller = new AbortController(), ownedSignal = AbortSignal.any([signal, controller.signal, this.shutdownController.signal, AbortSignal.timeout(120_000)]);
    const work = this.perform(brainId, action, remote, connection, requestId, requestFingerprint, ownedSignal, context);
    this.active.set(key, { brainId, fingerprint: requestFingerprint, controller, work });
    try { return await work; } finally { if (this.active.get(key)?.work === work) this.active.delete(key); }
  }
  private async perform(brainId: string, action: string, remote: CalendarRemoteArguments, initial: StoredConnection, requestId: string, requestFingerprint: string, signal: AbortSignal, authority: CalendarToolContext): Promise<CalendarToolResult> {
    let operation: Operation | undefined;
    try {
      const ready = await this.ready(initial, signal, authority), connection = ready.connection, credential = ready.credential;
      const clientSecret = connection.clientSecretId ? await this.secrets.get(connection.clientSecretId) : undefined;
      const sensitive = [credential.kind === "oauth" ? credential.accessToken : credential.password,
        credential.kind === "oauth" ? credential.refreshToken : Buffer.from(`${connection.username}:${credential.password}`).toString("base64"), clientSecret].filter((value): value is string => Boolean(value));
      const assertCurrent = async () => { signal.throwIfAborted(); await authority.assertCurrent(); this.assertConnection(connection, signal); };
      await assertCurrent();
      const context = { fetch: this.options.fetch, signal, assertCurrent, sensitive,
        admit: async (bytes: number) => { await this.options.admit?.(brainId, bytes, "Calendar result page"); },
        beforeEffect: async () => {
          await assertCurrent(); if (!operation) throw new Error("Calendar write has no retained request identity.");
          operation.dispatched = true; await this.retain(operation); await assertCurrent();
        } };
      const stableId = calendarStableId(brainId, requestId);
      if (isEffect(action)) {
        operation = { id: stableId, brainId, requestId, fingerprint: requestFingerprint, connectionId: connection.id, revision: connection.revision,
          provider: connection.provider, action, createdAt: new Date(this.now()).toISOString(), updatedAt: new Date(this.now()).toISOString(), state: "pending", dispatched: false };
        await this.retain(operation); await assertCurrent();
      }
      const data = connection.provider === "caldav" && credential.kind === "caldav"
        ? await calendarCaldavExecute(action, remote, stableId, credential, { ...context, endpoint: connection.endpoint!, username: connection.username!, password: credential.password }, this.now())
        : connection.provider !== "caldav" && credential.kind === "oauth"
          ? await calendarRestExecute(connection.provider, action, remote, stableId, { ...context, accessToken: credential.accessToken })
          : (() => { throw new Error("Calendar credential/provider mismatch."); })();
      calendarRejectReflectedCredentials(JSON.stringify(data), sensitive);
      await assertCurrent();
      if (operation) { operation.state = "complete"; operation.result = data; await this.retain(operation); await assertCurrent(); return this.output(operation); }
      return { format: "omni-calendar", version: 1, action, connectionId: connection.id, provider: connection.provider, observedAt: new Date(this.now()).toISOString(), data, untrustedTaskData: true };
    } catch (error) {
      if (!operation) throw error;
      const definiteRefusal = error instanceof CalendarHttpError && error.status >= 400 && error.status < 500 && ![408, 429].includes(error.status);
      operation.state = operation.dispatched && !definiteRefusal ? "uncertain" : "failed";
      operation.message = operation.state === "uncertain" ? "The provider may have applied this request. No automatic retry occurred. Inspect the event/provider before issuing a new request."
        : definiteRefusal ? (error as Error).message : "The calendar request did not complete. No automatic retry occurred.";
      delete operation.result; operation.updatedAt = new Date(this.now()).toISOString();
      // An already-dispatched request must remain non-replayable even if its ordinary
      // transfer lease was cancelled/revoked and cannot admit another result buffer.
      // This terminal identity-only record is bounded by validated ids, not provider data.
      this.persistOperation(operation); await this.retain(operation);
      // Revoked authority cannot return provider data, even through an error attachment.
      await authority.assertCurrent(); signal.throwIfAborted(); throw new CalendarEffectError(operation.message, this.output(operation));
    }
  }
  async forget(brainIdValue: string): Promise<void> {
    const brainId = calendarId(brainIdValue), work: Promise<unknown>[] = [];
    for (const active of this.active.values()) if (active.brainId === brainId) { active.controller.abort(new Error("Calendar brain owner was removed.")); work.push(active.work); }
    // Unload, revoked permission and recovery all pass here. Keep the durable idempotency
    // ledger: forgetting in-flight execution authority must never make an effect replayable.
    await Promise.allSettled(work);
  }
  async shutdown(): Promise<void> {
    this.shutdownController.abort(new Error("Calendar integration is shutting down."));
    for (const controller of this.connecting.values()) controller.abort(new Error("Calendar sign-in stopped.")); this.connecting.clear();
    await Promise.allSettled([...this.active.values()].map(active => active.work));
  }
}
