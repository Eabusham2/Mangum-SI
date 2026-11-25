import { createHash, randomUUID } from "node:crypto";
import { constants, lstatSync, type BigIntStats } from "node:fs";
import { chmod, link, lstat, mkdir, open, realpath, rename, unlink } from "node:fs/promises";
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { AdobeDocumentConnection, AdobeDocumentConnectionSave, AdobeDocumentJob, AdobeDocumentRead, AdobePdfOperation, AdobeRetainedDocument } from "../shared/adobeDocuments";
import { ADOBE_DOCUMENT_CAPABILITIES, adobeRequiredToolIds } from "../shared/adobeDocuments";
import { AdobePdfClient, AdobePdfHttpError, adobePdfDocumentIds, adobePdfRequest, checkedAdobePdfOperation, type AdobePdfAsset } from "./adobePdfClient";
import type { SecureSecretStore } from "./secureSecretStore";
import { sqliteFilename } from "./sqliteFilename";
import { withAdobeWorkspaceBoundary } from "./adobePortability";

const ID = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/, SHA = /^[a-f0-9]{64}$/, CHUNK = 64 * 1024, PAGE = 1024 * 1024;
const hash = (value: string | Uint8Array): string => createHash("sha256").update(value).digest("hex");
function id(value: unknown, label: string): string { if (typeof value !== "string" || !ID.test(value)) throw new Error(`Invalid Adobe ${label}.`); return value; }
function text(value: unknown, label: string): string { if (typeof value !== "string" || !value.trim() || value.length > 4096 || /[\r\n\0]/.test(value)) throw new Error(`Invalid Adobe ${label}.`); return value.trim(); }
function integer(value: unknown, label: string, minimum = 0, maximum = Number.MAX_SAFE_INTEGER): number {
  if (!Number.isSafeInteger(value) || Number(value) < minimum || Number(value) > maximum) throw new Error(`Invalid Adobe ${label}.`); return Number(value);
}
function object(value: unknown): Record<string, unknown> { if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Adobe arguments must be an object."); return value as Record<string, unknown>; }
function exact(value: Record<string, unknown>, fields: string[]): void { if (Object.keys(value).some(key => !fields.includes(key))) throw new Error("Adobe arguments include unsupported or credential-bearing fields."); }
function canonical(value: unknown): string {
  const normalize = (item: unknown): unknown => Array.isArray(item) ? item.map(normalize) : item && typeof item === "object"
    ? Object.fromEntries(Object.entries(item as Record<string, unknown>).sort(([a], [b]) => a.localeCompare(b)).map(([key, nested]) => [key, normalize(nested)])) : item;
  return JSON.stringify(normalize(value));
}
function fence(info: BigIntStats): string { return [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs, info.mode].join(":"); }
function inside(root: string, path: string): boolean { const local = relative(root, path); return local === "" || local !== ".." && !local.startsWith(`..${sep}`) && !isAbsolute(local); }
function absolute(value: unknown): string { const path = text(value, "file path"); if (!isAbsolute(path)) throw new Error("Adobe source/export paths must be absolute."); return resolve(path); }
function extension(mediaType: string): string {
  return ({ "application/pdf": "pdf", "application/json": "json", "application/zip": "zip", "application/msword": "doc",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx", "application/vnd.openxmlformats-officedocument.presentationml.presentation": "pptx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx", "application/rtf": "rtf", "text/rtf": "rtf" } as Record<string, string>)[mediaType] ?? "data";
}

interface StoredConnection extends Omit<AdobeDocumentConnection, "credentialConfigured" | "credentialPersistence"> { credentialId?: string }
interface StoredJob { visible: AdobeDocumentJob; endpoint: string; location?: string; assets: AdobePdfAsset[]; effectStage?: "uploading" | "submitting" }
export interface AdobeDocumentExecutionContext {
  /** Main-owned stable policy revision, never supplied by model/tool arguments. */
  policyRevision: string;
  /** Rechecks all adobeRequiredToolIds, exact approval/reviewer and action owner. */
  assertCurrent(): Promise<void>;
}
export interface AdobeDocumentServiceOptions {
  brainRoot(brainId: string): Promise<string>;
  admit(brainId: string, bytes: number, purpose: string): Promise<void>;
  reserveWrite(root: string, bytes: number): Promise<void>;
  fetch?: typeof fetch;
  now?: () => number;
}
export class AdobeDocumentEffectError extends Error {
  constructor(message: string, readonly output: AdobeDocumentJob) { super(message); this.name = "AdobeDocumentEffectError"; }
}

/**
 * Actual PDF Services operations, not an Adobe Express developer-docs proxy.
 * Device credentials/effect ledger stay outside brain exports. Inputs, outputs
 * and historical receipts are complete, retained brain files, never OS grants.
 */
export class AdobeDocumentService {
  private mutations: Promise<unknown> = Promise.resolve();
  private readonly active = new Map<string, { digest: string; promise: Promise<unknown>; brainId: string; action: string; controller: AbortController }>();
  private readonly connectionControllers = new Map<string, Set<AbortController>>();
  constructor(private readonly databasePath: string,
    private readonly secrets: Pick<SecureSecretStore, "get" | "set" | "remove" | "has" | "persistence">,
    private readonly options: AdobeDocumentServiceOptions) {}
  async initialize(): Promise<void> {
    await mkdir(dirname(this.databasePath), { recursive: true, mode: 0o700 });
    const db = this.database();
    try {
      db.exec("PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; CREATE TABLE IF NOT EXISTS adobe_connections(id TEXT PRIMARY KEY, revision INTEGER NOT NULL, body TEXT NOT NULL); CREATE TABLE IF NOT EXISTS adobe_revisions(id TEXT PRIMARY KEY, revision INTEGER NOT NULL); CREATE TABLE IF NOT EXISTS adobe_jobs(brain_id TEXT NOT NULL, request_id TEXT NOT NULL, id TEXT NOT NULL, request_sha256 TEXT NOT NULL, body TEXT NOT NULL, PRIMARY KEY(brain_id,request_id), UNIQUE(brain_id,id));");
      await chmod(this.databasePath, 0o600);
    } finally { db.close(); }
  }
  private database(): DatabaseSync {
    try { const info = lstatSync(this.databasePath); if (!info.isFile() || info.isSymbolicLink()) throw new Error("Adobe device storage must be a regular owned file."); }
    catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; }
    const db = new DatabaseSync(sqliteFilename(this.databasePath)); db.exec("PRAGMA trusted_schema=OFF; PRAGMA busy_timeout=1000; PRAGMA cache_size=-512"); return db;
  }
  private now(): string { return new Date(this.options.now?.() ?? Date.now()).toISOString(); }
  private async guard(brainId: string, signal: AbortSignal, context: AdobeDocumentExecutionContext): Promise<void> {
    id(brainId, "brain id"); text(context?.policyRevision, "host policy revision");
    if (typeof context?.assertCurrent !== "function") throw new Error("Adobe document operations require current host authority.");
    signal.throwIfAborted(); await context.assertCurrent(); signal.throwIfAborted();
  }
  private async checked(path: string, root?: string): Promise<BigIntStats> {
    const before = await lstat(path, { bigint: true });
    if (before.isSymbolicLink() || resolve(await realpath(path)) !== resolve(path) || root && !inside(root, path)) throw new Error("Adobe document storage/path crossed a symbolic link or its owner.");
    const after = await lstat(path, { bigint: true }); if (fence(before) !== fence(after)) throw new Error("Adobe document file changed during path resolution."); return after;
  }
  private async root(brainId: string): Promise<string> {
    id(brainId, "brain id"); const root = resolve(await this.options.brainRoot(brainId)), info = await this.checked(root);
    if (!info.isDirectory() || basename(root) !== brainId) throw new Error("Adobe retained files require the actual brain owner directory."); return root;
  }
  private async directory(root: string, segments: string[]): Promise<string> {
    let current = root;
    for (const segment of segments) {
      current = join(current, segment); await mkdir(current, { mode: 0o700 }).catch((error: NodeJS.ErrnoException) => { if (error.code !== "EEXIST") throw error; });
      if (!(await this.checked(current, root)).isDirectory()) throw new Error("Adobe retained file directory is not safe.");
    }
    return current;
  }
  private async ownedDirectory(brainId: string): Promise<{ root: string; directory: string }> {
    const root = await this.root(brainId), directory = await this.directory(root, ["adobe", "documents"]);
    return { root, directory };
  }
  private connection(idValue: string): StoredConnection {
    const db = this.database();
    try {
      const raw = db.prepare("SELECT body FROM adobe_connections WHERE id=?").get(id(idValue, "connection id"))?.body;
      if (typeof raw !== "string") throw new Error("Choose a configured Adobe document connection first."); return JSON.parse(raw) as StoredConnection;
    } finally { db.close(); }
  }
  private async summary(connection: StoredConnection): Promise<AdobeDocumentConnection> {
    const { credentialId, ...visible } = connection;
    return { ...visible, credentialConfigured: credentialId ? await this.secrets.has(credentialId) : false, credentialPersistence: this.secrets.persistence() };
  }
  async listConnections(): Promise<AdobeDocumentConnection[]> {
    const db = this.database(); let ids: string[];
    try { ids = db.prepare("SELECT id FROM adobe_connections ORDER BY id").all().map(row => String(row.id)); } finally { db.close(); }
    return Promise.all(ids.map(value => this.summary(this.connection(value))));
  }
  /** Main-only startup configuration; credentials never pass through renderer IPC. */
  async configureBackendConnections(values: readonly Omit<AdobeDocumentConnectionSave, "expectedRevision">[]): Promise<void> {
    const selected = new Set(values.map(value => value.id)), existing = await this.listConnections();
    const desired: Array<Omit<AdobeDocumentConnectionSave, "expectedRevision">> = [...values, ...existing.filter(value => !selected.has(value.id)).map(value => ({ id: value.id, label: value.label, provider: value.provider,
      region: value.region, enabled: false, cloudProcessingAccepted: true as const, retainedResultsAccepted: true as const, requestTimeoutMs: value.requestTimeoutMs }))];
    for (const value of desired) {
      let prior: StoredConnection | undefined; try { prior = this.connection(value.id); } catch (error) { if (!String(error).includes("configured Adobe")) throw error; }
      const secret = prior?.credentialId ? await this.secrets.get(prior.credentialId) : undefined;
      let sameCredential = value.credentials === undefined ? true : value.credentials === null ? !prior?.credentialId : false;
      if (value.credentials && secret) { const stored = object(JSON.parse(secret)); sameCredential = stored.clientId === value.credentials.clientId.trim() && stored.clientSecret === value.credentials.clientSecret.trim(); }
      const same = prior && sameCredential && ["label", "provider", "region", "enabled", "cloudProcessingAccepted", "retainedResultsAccepted"]
        .every(name => prior![name as keyof StoredConnection] === value[name as keyof typeof value]) && prior.requestTimeoutMs === (value.requestTimeoutMs ?? prior.requestTimeoutMs);
      if (!same) await this.saveConnection({ ...value, expectedRevision: prior?.revision ?? 0 });
    }
  }
  async saveConnection(value: AdobeDocumentConnectionSave): Promise<AdobeDocumentConnection> {
    const operation = this.mutations.then(async () => {
      const raw = object(value); exact(raw, ["id", "expectedRevision", "label", "provider", "region", "enabled", "cloudProcessingAccepted", "retainedResultsAccepted", "credentials", "requestTimeoutMs"]);
      const connectionId = id(raw.id, "connection id"), expected = integer(raw.expectedRevision, "connection revision");
      if (raw.provider !== "adobe-pdf-services" || !["us", "eu"].includes(String(raw.region)) || typeof raw.enabled !== "boolean" || raw.cloudProcessingAccepted !== true || raw.retainedResultsAccepted !== true)
        throw new Error("Review Adobe PDF Services cloud processing and retained results explicitly before saving this connection.");
      let prior: StoredConnection | undefined;
      try { prior = this.connection(connectionId); } catch (error) { if (!String(error).includes("configured Adobe")) throw error; }
      if ((prior?.revision ?? 0) !== expected) throw new Error("Adobe connection changed; review its current revision.");
      const db = this.database(); let last: number;
      try { last = Number(db.prepare("SELECT revision FROM adobe_revisions WHERE id=?").get(connectionId)?.revision ?? 0); } finally { db.close(); }
      const next: StoredConnection = { id: connectionId, revision: Math.max(last, expected) + 1, label: text(raw.label, "connection label"),
        provider: "adobe-pdf-services", region: raw.region as "us" | "eu", enabled: raw.enabled,
        cloudProcessingAccepted: true, retainedResultsAccepted: true,
        requestTimeoutMs: integer(raw.requestTimeoutMs ?? prior?.requestTimeoutMs ?? 60_000, "request timeout", 1, 2147483647), ...(prior?.credentialId ? { credentialId: prior.credentialId } : {}) };
      if (prior && prior.region !== next.region && raw.credentials === undefined) throw new Error("Changing Adobe processing region requires explicitly replacing or clearing its credential.");
      let created: string | undefined;
      if (raw.credentials === null) delete next.credentialId;
      else if (raw.credentials !== undefined) {
        const credentials = object(raw.credentials); exact(credentials, ["clientId", "clientSecret"]);
        const clientId = text(credentials.clientId, "client id"), clientSecret = text(credentials.clientSecret, "client secret");
        created = `adobe-pdf:${connectionId}:${randomUUID()}`; await this.secrets.set(created, JSON.stringify({ clientId, clientSecret })); next.credentialId = created;
      }
      if (next.enabled && !next.credentialId) throw new Error("Add the user's own Adobe PDF Services credential before enabling this connection.");
      try {
        await this.options.reserveWrite(dirname(this.databasePath), Buffer.byteLength(JSON.stringify(next)) * 4 + 8192);
        const write = this.database();
        try { write.exec("BEGIN IMMEDIATE"); write.prepare("INSERT OR REPLACE INTO adobe_connections VALUES(?,?,?)").run(next.id, next.revision, JSON.stringify(next)); write.prepare("INSERT OR REPLACE INTO adobe_revisions VALUES(?,?)").run(next.id, next.revision); write.exec("COMMIT"); }
        catch (error) { try { write.exec("ROLLBACK"); } catch { /* preserve failure */ } throw error; } finally { write.close(); }
      } catch (error) { if (created) await this.secrets.remove(created).catch(() => undefined); throw error; }
      for (const controller of this.connectionControllers.get(next.id) ?? []) controller.abort(new Error("Adobe connection changed; current access must be reviewed again."));
      if (prior?.credentialId && prior.credentialId !== next.credentialId) await this.secrets.remove(prior.credentialId);
      return this.summary(next);
    }); this.mutations = operation.catch(() => undefined); return operation;
  }
  async removeConnection(connectionId: string, expectedRevision: number): Promise<void> {
    const operation = this.mutations.then(async () => {
      const prior = this.connection(connectionId); if (prior.revision !== expectedRevision) throw new Error("Adobe connection changed; review its current revision.");
      const db = this.database();
      try { db.exec("BEGIN IMMEDIATE"); db.prepare("DELETE FROM adobe_connections WHERE id=?").run(prior.id); db.prepare("INSERT OR REPLACE INTO adobe_revisions VALUES(?,?)").run(prior.id, prior.revision + 1); db.exec("COMMIT"); }
      catch (error) { try { db.exec("ROLLBACK"); } catch { /* original failure */ } throw error; } finally { db.close(); }
      for (const controller of this.connectionControllers.get(prior.id) ?? []) controller.abort(new Error("Adobe connection was removed."));
      if (prior.credentialId) await this.secrets.remove(prior.credentialId);
    }); this.mutations = operation.catch(() => undefined); return operation;
  }
  private async client(brainId: string, connection: StoredConnection, signal: AbortSignal, context: AdobeDocumentExecutionContext): Promise<AdobePdfClient> {
    if (!connection.enabled || !connection.credentialId) throw new Error("The selected Adobe connection is disabled or has no device credential.");
    const secret = await this.secrets.get(connection.credentialId); if (!secret) throw new Error("Adobe credentials are unavailable in this OS session.");
    const credentials = object(JSON.parse(secret));
    const assertCurrent = async () => {
      await this.guard(brainId, signal, context); const current = this.connection(connection.id);
      if (!current.enabled || current.revision !== connection.revision || current.credentialId !== connection.credentialId || await this.secrets.get(connection.credentialId!) !== secret)
        throw new Error("Adobe connection, credential, enabled state or revision changed.");
      await this.guard(brainId, signal, context);
    };
    await assertCurrent();
    return new AdobePdfClient({ region: connection.region, clientId: text(credentials.clientId, "client id"), clientSecret: text(credentials.clientSecret, "client secret"),
      timeoutMs: connection.requestTimeoutMs, fetch: this.options.fetch, signal, assertCurrent,
      admit: (bytes, purpose) => this.options.admit(brainId, bytes, purpose) });
  }
  private async atomicJson(root: string, path: string, value: unknown): Promise<void> {
    const body = JSON.stringify(value); await this.options.reserveWrite(root, Buffer.byteLength(body) + 4096);
    const temporary = `${path}.${randomUUID()}.tmp`, file = await open(temporary, "wx", 0o600);
    try { await file.writeFile(body, "utf8"); await file.sync(); } finally { await file.close(); }
    try { await rename(temporary, path); } finally { await unlink(temporary).catch(() => undefined); }
  }
  private async document(brainId: string, documentId: string): Promise<AdobeRetainedDocument> {
    id(documentId, "document id"); const { root, directory } = await this.ownedDirectory(brainId), path = join(directory, `${documentId}.json`), info = await this.checked(path, root);
    if (!info.isFile() || info.size > BigInt(PAGE)) throw new Error("Adobe document descriptor is not bounded retained metadata.");
    const handle = await open(path, constants.O_RDONLY | (process.platform === "win32" ? 0 : constants.O_NOFOLLOW));
    try {
      const raw = await handle.readFile("utf8"); if (fence(await handle.stat({ bigint: true })) !== fence(info)) throw new Error("Adobe retained document metadata changed.");
      const value = JSON.parse(raw) as AdobeRetainedDocument;
      if (value.format !== "omni-adobe-document" || value.version !== 1 || value.id !== documentId || value.brainId !== brainId || !SHA.test(value.sha256) ||
        !Number.isSafeInteger(value.bytes) || value.bytes < 1 || value.relativePath !== `adobe/documents/${documentId}.data` || value.authority !== "historical-not-live")
        throw new Error("Adobe document descriptor does not bind its exact retained data/owner.");
      return value;
    } finally { await handle.close(); }
  }
  private async *content(document: AdobeRetainedDocument, signal: AbortSignal, context: AdobeDocumentExecutionContext): AsyncGenerator<Buffer> {
    const root = await this.root(document.brainId), path = join(root, ...document.relativePath.split("/")), info = await this.checked(path, root);
    if (!info.isFile() || info.size !== BigInt(document.bytes)) throw new Error("Adobe retained document size changed.");
    const handle = await open(path, constants.O_RDONLY | (process.platform === "win32" ? 0 : constants.O_NOFOLLOW)), digest = createHash("sha256"); let offset = 0;
    try {
      while (offset < document.bytes) {
        await this.guard(document.brainId, signal, context); await this.options.admit(document.brainId, CHUNK * 4, "Adobe checked document stream");
        const piece = Buffer.alloc(Math.min(CHUNK, document.bytes - offset)), read = await handle.read(piece, 0, piece.length, offset);
        if (!read.bytesRead) throw new Error("Adobe retained document ended before its exact byte coverage.");
        if (fence(await handle.stat({ bigint: true })) !== fence(info)) throw new Error("Adobe retained document changed during its read.");
        const actual = piece.subarray(0, read.bytesRead); digest.update(actual); offset += actual.length; yield actual;
      }
      if (digest.digest("hex") !== document.sha256 || fence(await this.checked(path, root)) !== fence(info)) throw new Error("Adobe retained document checksum changed.");
      await this.guard(document.brainId, signal, context);
    } finally { await handle.close(); }
  }
  private async verify(document: AdobeRetainedDocument, signal: AbortSignal, context: AdobeDocumentExecutionContext): Promise<void> {
    for await (const _piece of this.content(document, signal, context)) { /* full checksum before network or reuse */ }
  }
  private async retain(brainId: string, name: string, mediaType: string, content: AsyncIterable<Uint8Array>, expectedBytes: number,
    origin: AdobeRetainedDocument["origin"], signal: AbortSignal, context: AdobeDocumentExecutionContext): Promise<AdobeRetainedDocument> {
    const root = await this.root(brainId);
    return withAdobeWorkspaceBoundary(root, () => this.retainUnlocked(brainId, name, mediaType, content, expectedBytes, origin, signal, context));
  }
  private async retainUnlocked(brainId: string, name: string, mediaType: string, content: AsyncIterable<Uint8Array>, expectedBytes: number,
    origin: AdobeRetainedDocument["origin"], signal: AbortSignal, context: AdobeDocumentExecutionContext): Promise<AdobeRetainedDocument> {
    const { root, directory } = await this.ownedDirectory(brainId), documentId = randomUUID(), path = join(directory, `${documentId}.data`), temporary = `${path}.partial`;
    const file = await open(temporary, "wx", 0o600), digest = createHash("sha256"); let bytes = 0;
    try {
      for await (const piece of content) {
        await this.guard(brainId, signal, context); bytes += piece.byteLength;
        if (!Number.isSafeInteger(bytes) || bytes > expectedBytes) throw new Error("Adobe document response exceeded its declared byte coverage.");
        await this.options.reserveWrite(root, piece.byteLength + 4096); await this.options.admit(brainId, piece.byteLength * 4 + CHUNK, "Adobe document retention page");
        let offset = 0; while (offset < piece.byteLength) { const written = await file.write(piece, offset, piece.byteLength - offset); if (!written.bytesWritten) throw new Error("Adobe document retention made no progress."); offset += written.bytesWritten; }
        digest.update(piece);
      }
      if (bytes !== expectedBytes || !bytes) throw new Error("Adobe document response ended before its declared byte coverage.");
      await file.sync(); await this.guard(brainId, signal, context);
    } catch (error) { await file.close(); await unlink(temporary).catch(() => undefined); throw error; }
    await file.close();
    const document: AdobeRetainedDocument = { format: "omni-adobe-document", version: 1, id: documentId, brainId, name: text(name, "document name"), mediaType,
      bytes, sha256: digest.digest("hex"), relativePath: `adobe/documents/${documentId}.data`, createdAt: this.now(), origin,
      authority: "historical-not-live", untrustedTaskData: true };
    try { await link(temporary, path); await this.atomicJson(root, join(directory, `${documentId}.json`), document); }
    catch (error) { await unlink(path).catch(() => undefined); throw error; }
    finally { await unlink(temporary).catch(() => undefined); }
    return document;
  }
  private storedJob(brainId: string, jobId: string): StoredJob {
    const db = this.database();
    try { const body = db.prepare("SELECT body FROM adobe_jobs WHERE brain_id=? AND id=?").get(id(brainId, "brain id"), id(jobId, "job id"))?.body;
      if (typeof body !== "string") throw new Error("This Adobe job does not belong to the current brain/device ledger."); return JSON.parse(body) as StoredJob;
    } finally { db.close(); }
  }
  private displayedJob(job: StoredJob): AdobeDocumentJob {
    const visible = job.visible;
    if (visible.state !== "preparing" || this.active.get(canonical([visible.brainId, visible.requestId]))?.action === "submit") return visible;
    // Stop/crash may prevent a final receipt write. Preserve that intent as
    // evidence, but never describe its missing execution handle as still live.
    return { ...visible, state: "outcome-unknown", cloudWorkMayContinue: Boolean(job.location) || job.effectStage === "submitting",
      failure: { message: "The previous Adobe attempt was interrupted before its acknowledgement was retained. It was not resubmitted." } };
  }
  private async historicalJob(brainId: string, jobId: string): Promise<AdobeDocumentJob> {
    const root = await this.root(brainId), path = join(root, "adobe", "jobs", `${id(jobId, "job id")}.json`), info = await this.checked(path, root);
    if (!info.isFile() || info.size > 32n * 1024n * 1024n) throw new Error("Adobe historical job receipt is not bounded metadata.");
    await this.options.admit(brainId, Number(info.size) * 8 + CHUNK, "Adobe historical job receipt");
    const input = await open(path, constants.O_RDONLY | (process.platform === "win32" ? 0 : constants.O_NOFOLLOW));
    try {
      const value = JSON.parse(await input.readFile("utf8")) as AdobeDocumentJob;
      if (value.format !== "omni-adobe-document-job" || value.version !== 1 || value.id !== jobId || value.brainId !== brainId || value.authority !== "historical-not-live" || fence(await input.stat({ bigint: true })) !== fence(info)) throw new Error("Adobe historical job receipt changed or belongs to another owner.");
      return { ...value, inherited: true, resumable: false } as AdobeDocumentJob;
    } finally { await input.close(); }
  }
  private requestJob(brainId: string, requestId: string): StoredJob | undefined {
    const db = this.database();
    try { const body = db.prepare("SELECT body FROM adobe_jobs WHERE brain_id=? AND request_id=?").get(brainId, requestId)?.body; return typeof body === "string" ? JSON.parse(body) as StoredJob : undefined; }
    finally { db.close(); }
  }
  private async saveJob(job: StoredJob): Promise<void> {
    job.visible.updatedAt = this.now(); const body = JSON.stringify(job);
    await this.options.admit(job.visible.brainId, Buffer.byteLength(body) * 8 + PAGE, "Adobe durable job receipt");
    await this.options.reserveWrite(dirname(this.databasePath), Buffer.byteLength(body) * 4 + 8192);
    const db = this.database();
    try {
      db.exec("BEGIN IMMEDIATE"); const prior = db.prepare("SELECT request_sha256 FROM adobe_jobs WHERE brain_id=? AND request_id=?").get(job.visible.brainId, job.visible.requestId);
      if (prior && prior.request_sha256 !== job.visible.requestSha256) throw new Error("Adobe request identity already belongs to different operands.");
      db.prepare("INSERT INTO adobe_jobs VALUES(?,?,?,?,?) ON CONFLICT(brain_id,request_id) DO UPDATE SET body=excluded.body").run(job.visible.brainId, job.visible.requestId, job.visible.id, job.visible.requestSha256, body); db.exec("COMMIT");
    } catch (error) { try { db.exec("ROLLBACK"); } catch { /* original error */ } throw error; } finally { db.close(); }
    const root = await this.root(job.visible.brainId);
    await withAdobeWorkspaceBoundary(root, async () => { const receipts = await this.directory(root, ["adobe", "jobs"]); await this.atomicJson(root, join(receipts, `${job.visible.id}.json`), job.visible); });
    // The private ledger, not the portable mirror, owns future external effects.
  }
  private async submit(brainId: string, args: Record<string, unknown>, requestId: string, signal: AbortSignal, context: AdobeDocumentExecutionContext): Promise<AdobeDocumentJob> {
    exact(args, ["connectionId", "expectedRevision", "operation"]);
    const connection = this.connection(id(args.connectionId, "connection id"));
    if (connection.revision !== integer(args.expectedRevision, "connection revision", 1)) throw new Error("Adobe connection changed; review its current revision.");
    const operation = checkedAdobePdfOperation(args.operation), documents = await Promise.all(adobePdfDocumentIds(operation).map(value => this.document(brainId, value)));
    for (const document of documents) { if (document.mediaType !== "application/pdf") throw new Error("This Adobe operation accepts retained PDF inputs only."); await this.verify(document, signal, context); }
    const requestSha256 = hash(canonical({ brainId, connectionId: connection.id, connectionRevision: connection.revision, operation,
      documents: documents.map(document => ({ id: document.id, sha256: document.sha256, bytes: document.bytes })) }));
    const prior = this.requestJob(brainId, requestId);
    if (prior) {
      if (prior.visible.requestSha256 !== requestSha256) throw new Error("Adobe request id has different documents, settings or operation operands.");
      if (prior.visible.state === "preparing") {
        prior.visible.state = "outcome-unknown"; prior.visible.cloudWorkMayContinue = prior.effectStage === "submitting";
        prior.visible.failure = { message: "The previous Adobe attempt was interrupted before its acknowledgement was retained. It was not resubmitted." }; await this.saveJob(prior);
      }
      return prior.visible;
    }
    const job: StoredJob = { visible: { format: "omni-adobe-document-job", version: 1, id: randomUUID(), brainId, requestId, requestSha256,
      provider: "adobe-pdf-services", connectionId: connection.id, connectionRevision: connection.revision, operation, state: "preparing", createdAt: this.now(), updatedAt: this.now(),
      documents: [], cloudWorkMayContinue: false, automaticRetry: false, authority: "historical-not-live", untrustedTaskData: true }, endpoint: "", assets: [] };
    const client = await this.client(brainId, connection, signal, context), uploads = new Map<string, string>();
    await this.saveJob(job);
    try {
      for (const document of documents) {
        job.effectStage = "uploading"; await this.saveJob(job); await this.guard(brainId, signal, context);
        uploads.set(document.id, await client.upload(document.bytes, this.content(document, signal, context)));
      }
      const request = adobePdfRequest(operation, uploads); job.endpoint = request.endpoint; job.effectStage = "submitting"; job.visible.cloudWorkMayContinue = true;
      await this.saveJob(job); await this.guard(brainId, signal, context);
      job.location = await client.submit(request.endpoint, request.body); delete job.effectStage;
      job.visible.providerJob = { id: new URL(job.location).pathname.split("/").at(-2)!, operation: request.endpoint };
      job.visible.state = "submitted"; job.visible.submittedAt = this.now(); await this.saveJob(job); return job.visible;
    } catch (error) {
      // A retained provider job identity remains resumable even if mirroring
      // its acknowledged receipt failed. Never downgrade it to a fresh POST.
      const rejected = !job.location && error instanceof AdobePdfHttpError && error.status !== undefined && error.status >= 400 && error.status < 500;
      job.visible.state = job.location ? "submitted" : rejected ? "failed" : "outcome-unknown";
      job.visible.cloudWorkMayContinue = Boolean(job.location) || !rejected && job.effectStage === "submitting";
      job.visible.failure = { message: error instanceof Error ? error.message : "Adobe operation was interrupted.", ...(error instanceof AdobePdfHttpError && error.status ? { status: error.status } : {}) };
      try { await this.saveJob(job); } catch { /* private ledger/retention failure must not hide possible effects */ }
      throw new AdobeDocumentEffectError(job.visible.failure.message, job.visible);
    }
  }
  private async status(brainId: string, job: StoredJob, signal: AbortSignal, context: AdobeDocumentExecutionContext): Promise<AdobeDocumentJob> {
    if (["complete", "failed", "outcome-unknown"].includes(job.visible.state)) return job.visible;
    if (!job.location || !job.endpoint) throw new Error("Adobe job has no acknowledged provider identity; no resubmission occurred.");
    const connection = this.connection(job.visible.connectionId);
    if (connection.revision !== job.visible.connectionRevision) throw new Error("This Adobe job's connection revision changed. Its stored evidence remains available; no new credentials were forwarded.");
    const result = await (await this.client(brainId, connection, signal, context)).status(job.location, job.endpoint);
    await this.guard(brainId, signal, context);
    if (result.state === "failed") { job.visible.state = "failed"; job.visible.failure = result.failure; job.visible.cloudWorkMayContinue = false; }
    else if (result.state === "in-progress") job.visible.state = "in-progress";
    else { job.visible.state = "ready"; job.assets = result.assets; if (result.metadata) job.visible.metadata = result.metadata; job.visible.cloudWorkMayContinue = false; }
    await this.saveJob(job); return job.visible;
  }
  private async collect(brainId: string, job: StoredJob, signal: AbortSignal, context: AdobeDocumentExecutionContext): Promise<AdobeDocumentJob> {
    if (job.visible.state === "complete") { for (const value of job.visible.documents) await this.verify(value, signal, context); return job.visible; }
    if (job.visible.state !== "ready") throw new Error("Check the acknowledged Adobe job status until ready before collecting; collection never resubmits the operation.");
    const connection = this.connection(job.visible.connectionId);
    if (connection.revision !== job.visible.connectionRevision) throw new Error("Adobe job connection changed before collection.");
    const client = await this.client(brainId, connection, signal, context);
    for (const asset of job.assets) {
      if (job.visible.documents.some(document => document.origin.kind === "adobe-pdf-services" && document.origin.role === asset.role)) continue;
      const response = await client.download(asset); if (!response.body) throw new Error("Adobe output download returned no bytes.");
      const reader = response.body.getReader();
      const content = async function* (): AsyncGenerator<Uint8Array> { try { for (;;) { const part = await reader.read(); if (part.done) break; yield part.value; } } finally { await reader.cancel().catch(() => undefined); reader.releaseLock(); } };
      const document = await this.retain(brainId, `${job.visible.operation.kind}-${asset.role}.${extension(asset.mediaType)}`, asset.mediaType, content(), asset.bytes,
        { kind: "adobe-pdf-services", jobId: job.visible.id, connectionId: connection.id, connectionRevision: connection.revision, operation: job.visible.operation.kind,
          parents: adobePdfDocumentIds(job.visible.operation), role: asset.role }, signal, context);
      job.visible.documents.push(document); await this.saveJob(job);
    }
    job.visible.state = "complete"; await this.saveJob(job); return job.visible;
  }
  /** Calling this never changes configuration, authenticates by default or invents a provider. */
  async execute(brainId: string, action: string, args: Record<string, unknown>, requestId: string, signal: AbortSignal, context: AdobeDocumentExecutionContext): Promise<unknown> {
    id(requestId, "request id"); await this.guard(brainId, signal, context);
    const key = canonical([brainId, requestId]), digest = hash(canonical({ action, args })), existing = this.active.get(key);
    if (existing) { if (existing.digest !== digest) throw new Error("The active Adobe request has different operands."); const result = await existing.promise; await this.guard(brainId, signal, context); return result; }
    const controller = new AbortController(), combined = AbortSignal.any([signal, controller.signal]);
    const work = this.dispatch(brainId, action, object(args), requestId, combined, context);
    this.active.set(key, { digest, promise: work, brainId, action, controller });
    let connectionId: string | undefined;
    if (["submit", "status", "collect"].includes(action)) {
      try { connectionId = action === "submit" ? id(args.connectionId, "connection id") : this.storedJob(brainId, id(args.jobId, "job id")).visible.connectionId; }
      catch { /* dispatch reports the exact argument failure */ }
    }
    if (connectionId) { let controllers = this.connectionControllers.get(connectionId); if (!controllers) this.connectionControllers.set(connectionId, controllers = new Set()); controllers.add(controller); }
    try { return await work; }
    finally { if (this.active.get(key)?.promise === work) this.active.delete(key); if (connectionId) this.connectionControllers.get(connectionId)?.delete(controller); }
  }
  private async dispatch(brainId: string, action: string, args: Record<string, unknown>, requestId: string, signal: AbortSignal, context: AdobeDocumentExecutionContext): Promise<unknown> {
    await this.guard(brainId, signal, context);
    if (action === "connections") { exact(args, []); return { ...ADOBE_DOCUMENT_CAPABILITIES, connections: await this.listConnections(), requiredToolIds: adobeRequiredToolIds(action) }; }
    if (action === "submit") return this.submit(brainId, args, requestId, signal, context);
    if (["status", "collect", "job"].includes(action)) {
      exact(args, ["jobId"]); const jobId = id(args.jobId, "job id"); let job: StoredJob;
      try { job = this.storedJob(brainId, jobId); }
      catch (error) { if (action === "job" && String(error).includes("current brain/device ledger")) return this.historicalJob(brainId, jobId); throw error; }
      return action === "status" ? this.status(brainId, job, signal, context) : action === "collect" ? this.collect(brainId, job, signal, context) : this.displayedJob(job);
    }
    if (action === "jobs") {
      exact(args, ["offset", "limit"]); const offset = integer(args.offset ?? 0, "job offset"), limit = integer(args.limit ?? 20, "job page size", 1, 100), root = await this.root(brainId), db = this.database();
      const ids = new Set<string>(); try { for (const row of db.prepare("SELECT id FROM adobe_jobs WHERE brain_id=?").iterate(brainId)) ids.add(String(row.id)); } finally { db.close(); }
      const { readdir } = await import("node:fs/promises");
      for (const name of await readdir(join(root, "adobe", "jobs")).catch((error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return []; throw error; })) if (/^[a-f0-9-]{36}\.json$/i.test(name)) ids.add(name.slice(0, -5));
      const sorted = [...ids].sort(), jobs: AdobeDocumentJob[] = [];
      for (const jobId of sorted.slice(offset, offset + limit)) { try { jobs.push(this.displayedJob(this.storedJob(brainId, jobId))); } catch { jobs.push(await this.historicalJob(brainId, jobId)); } }
      return { jobs, ...(sorted.length > offset + limit ? { nextOffset: offset + limit } : {}) };
    }
    if (action === "list") {
      exact(args, ["offset", "limit"]); const offset = integer(args.offset ?? 0, "document offset"), limit = integer(args.limit ?? 20, "document page size", 1, 100), { directory } = await this.ownedDirectory(brainId);
      const { readdir } = await import("node:fs/promises"), names = (await readdir(directory)).filter(name => name.endsWith(".json")).sort(), selected = names.slice(offset, offset + limit);
      return { documents: await Promise.all(selected.map(name => this.document(brainId, name.slice(0, -5)))), ...(names.length > offset + limit ? { nextOffset: offset + limit } : {}) };
    }
    if (action === "import") {
      exact(args, ["path", "name", "expectedSha256"]); const path = absolute(args.path), info = await this.checked(path);
      if (!info.isFile() || info.size < 1n || info.size > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error("Adobe import requires a nonempty regular PDF file.");
      const handle = await open(path, constants.O_RDONLY | (process.platform === "win32" ? 0 : constants.O_NOFOLLOW)), sourceSha = createHash("sha256");
      const source = async function* (owner: AdobeDocumentService): AsyncGenerator<Buffer> {
        let offset = 0; try { while (offset < Number(info.size)) {
          await owner.guard(brainId, signal, context); await owner.options.admit(brainId, CHUNK * 4, "Adobe import file page");
          const bytes = Buffer.alloc(Math.min(CHUNK, Number(info.size) - offset)), part = await handle.read(bytes, 0, bytes.length, offset);
          if (!part.bytesRead || fence(await handle.stat({ bigint: true })) !== fence(info)) throw new Error("Adobe import source changed during its checked read.");
          const actual = bytes.subarray(0, part.bytesRead); if (offset === 0 && actual.subarray(0, 5).toString("ascii") !== "%PDF-") throw new Error("Adobe import is not a PDF document.");
          sourceSha.update(actual); offset += part.bytesRead; yield actual;
        }
        if (fence(await owner.checked(path)) !== fence(info)) throw new Error("Adobe import source path changed.");
        const actual = sourceSha.digest("hex"); if (args.expectedSha256 !== undefined && (typeof args.expectedSha256 !== "string" || !SHA.test(args.expectedSha256) || args.expectedSha256 !== actual)) throw new Error("Adobe import source checksum differs from the reviewed file.");
        } finally { await handle.close(); }
      };
      try { return await this.retain(brainId, args.name === undefined ? basename(path) : text(args.name, "document name"), "application/pdf", source(this), Number(info.size), { kind: "import", sourceName: basename(path) }, signal, context); }
      finally { await handle.close().catch(() => undefined); }
    }
    if (action === "read") {
      exact(args, ["documentId", "offset", "bytes"]); const document = await this.document(brainId, id(args.documentId, "document id")), offset = integer(args.offset ?? 0, "read offset", 0, document.bytes), bytes = integer(args.bytes ?? 64 * 1024, "read size", 1, PAGE);
      await this.options.admit(brainId, bytes * 8 + CHUNK, "Adobe retained result page");
      const data = Buffer.alloc(Math.min(bytes, document.bytes - offset)); let position = 0, retained = 0;
      for await (const piece of this.content(document, signal, context)) {
        const start = Math.max(0, offset - position), end = Math.min(piece.length, offset + data.length - position);
        if (end > start) { piece.copy(data, retained, start, end); retained += end - start; } position += piece.length;
      }
      if (retained !== data.length) throw new Error("Adobe result page ended early.");
      await this.guard(brainId, signal, context); const result: AdobeDocumentRead = { format: "omni-adobe-document-page", version: 1, document, offset, returnedBytes: data.length, content: data.toString("base64"), encoding: "base64", sha256: hash(data),
        ...(offset + data.length < document.bytes ? { nextOffset: offset + data.length } : {}), untrustedTaskData: true }; return result;
    }
    if (action === "export-file") {
      exact(args, ["documentId", "path"]); const document = await this.document(brainId, id(args.documentId, "document id")), path = absolute(args.path), parent = dirname(path);
      if (!(await this.checked(parent)).isDirectory()) throw new Error("Adobe export needs an existing destination directory.");
      await this.verify(document, signal, context); await this.options.reserveWrite(parent, document.bytes + 4096);
      const temporary = join(parent, `.omni-adobe-${randomUUID()}.partial`), handle = await open(temporary, "wx", 0o600); let bytes = 0;
      try { for await (const piece of this.content(document, signal, context)) { let offset = 0; while (offset < piece.length) { const written = await handle.write(piece, offset, piece.length - offset); if (!written.bytesWritten) throw new Error("Adobe export made no progress."); offset += written.bytesWritten; } bytes += piece.length; } await handle.sync(); }
      catch (error) { await handle.close(); await unlink(temporary).catch(() => undefined); throw error; } await handle.close();
      try { await this.guard(brainId, signal, context); await this.checked(parent); await link(temporary, path); }
      finally { await unlink(temporary).catch(() => undefined); }
      return { format: "omni-adobe-file-export", version: 1, documentId: document.id, path, bytes, sha256: document.sha256, originalModified: false, overwritten: false, authority: "historical-not-live" };
    }
    throw new Error("Unsupported Adobe document action.");
  }
  async forget(brainId: string): Promise<void> {
    const owned = [...this.active.values()].filter(entry => entry.brainId === brainId);
    for (const entry of owned) entry.controller.abort(new Error("Adobe action owner was unloaded or retired; cloud work already submitted may continue."));
    await Promise.allSettled(owned.map(entry => entry.promise));
  }
  async close(): Promise<void> { for (const entry of this.active.values()) entry.controller.abort(new Error("Adobe document service is closing; acknowledged cloud work may continue.")); await Promise.allSettled([...this.active.values()].map(entry => entry.promise)); }
}
