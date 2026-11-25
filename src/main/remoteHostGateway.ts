import { AsyncLocalStorage } from "node:async_hooks";
import { createHash, randomUUID, timingSafeEqual } from "node:crypto";
import { createServer, IncomingMessage, ServerResponse, type Server } from "node:http";
import { Socket } from "node:net";
import type { IpcMainInvokeEvent, WebContents } from "electron";
import { chmod, lstat, mkdir } from "node:fs/promises";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { IPC } from "../shared/ipc";
import type { RemoteHostCall, RemoteHostDownloadDescriptor, RemoteHostEvent, RemoteHostHealth, RemoteHostReply } from "../shared/remoteHosting";
import { decodeRemoteHostValue, encodeRemoteHostValue } from "../shared/remoteHostCodec";
import { RemoteHostFiles, RemoteHostFileError, remoteHostFilename, remoteHostIdentity } from "./remoteHostFiles";
import { sqliteFilename } from "./sqliteFilename";
import { requireDiskWrite } from "./diskSpace";
import type { ChatResult } from "../shared/types";
import { chatOutputCustodyFor } from "./chatOutputCustody";
import { NetworkChatOutputScope, type NonDesktopChatOutputRecovery } from "./chatOutputNonDesktop";

// Reviewed declared IPC families, not an arbitrary method-name bridge. Adding a
// new API family requires deliberately adding it here. Main handlers still own
// their ordinary permissions and exact instance/source checks.
const RPC_GROUPS = ["agentForks", "externalAgents", "cliModels", "pluginBackend", "pluginApplication", "calendars", "userProfile", "teaching", "starterMaterials", "modelCatalog", "adobeDocuments",
  "nativeOperationAuto", "wholeBrainInspection", "cachedDecoderExecution", "decoderExecution", "regionalExecution", "portable", "substrate",
  "pluginRuntime", "advice", "localTeacher", "processMemory", "voice", "automation", "clock", "learning", "brain", "chat", "questions",
  "mobile", "train", "teacher", "mcp", "maps", "data", "modality", "trace", "tool", "plugins", "artifacts", "agent", "evolution", "catalog"] as const;
export const REMOTE_HOST_RPC_CHANNELS: ReadonlySet<string> = new Set<string>([...RPC_GROUPS.flatMap(group => Object.values(IPC[group])), IPC.window.workStatus]);
export const REMOTE_HOST_DIALOG_CHANNEL = "omni:remote-host:dialog";
export const REMOTE_HOST_DOWNLOAD_CHANNEL = "omni:remote-host:download";
export const REMOTE_HOST_GAP_CHANNEL = "omni:remote-host:gap";
const PROTOCOL_SCHEMES = new Set(["omni-media:", "omni-mcp-app:", "omni-plugin-panel:", "omni-plugin-app:", "omni-html-artifact:"]);
const UPLOADED_PATH_CHANNELS = new Set<string>([IPC.chat.stageDroppedAttachments, IPC.data.ingestDropped]);
const RECEIPT_SCHEMA = "CREATE TABLE receipts(client_id TEXT NOT NULL,request_id TEXT NOT NULL,fingerprint TEXT NOT NULL,state TEXT NOT NULL,payload TEXT,sha256 TEXT,completed INTEGER,PRIMARY KEY(client_id,request_id))";
const META_SCHEMA = "CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT NOT NULL)";
const normalizeSql = (value: unknown): string => String(value).replace(/[\s;]/g, "").toLowerCase();
const digest = (value: string): string => createHash("sha256").update(value, "utf8").digest("hex");

interface Context { clientId: string; requestId: string; saves: Array<{ dialogId: string; path: string; name: string }>; }
interface PendingDialog { context: Context; kind: "open" | "save" | "message"; options: Record<string, unknown>; resolve(value: unknown): void; reject(error: Error): void; timer: NodeJS.Timeout; }
interface BufferedEvent { event: RemoteHostEvent; line: string; bytes: number; clientId?: string; }
interface Subscriber { response: ServerResponse; clientId: string; pending: Promise<void>; queued: number; closed: boolean; }
const outputKey = {}, authenticatedTransports = new WeakSet<AuthenticatedRemoteOutputTransport>();
const outputInvocations = new WeakSet<RemoteHostOutputInvocation>(), liveReplies = new WeakSet<RemoteHostOutputReply>();
const outputContext = new AsyncLocalStorage<RemoteHostOutputInvocation>();
const replayGap = (): RemoteHostReply => ({ ok: false, error: "This operation has a source-owned live reply, not a retained remote replay. Inspect saved host state; this request will not run or replay again." });

/** Issued ONLY after the actual Gateway bearer/loopback/origin checks. */
class AuthenticatedRemoteOutputTransport {
  #active = true;
  #scope?: RemoteHostOutputInvocation;
  readonly #socket: Socket;
  constructor(key: object, readonly gateway: RemoteHostGateway, readonly request: IncomingMessage, readonly response: ServerResponse) {
    if (key !== outputKey || !(request instanceof IncomingMessage) || !(response instanceof ServerResponse) ||
        !(request.socket instanceof Socket) || response.req !== request || response.socket !== request.socket)
      throw new Error("Remote output requires its actual authenticated HTTP pair.");
    this.#socket = request.socket; authenticatedTransports.add(this);
    Object.freeze(this);
  }
  require(gateway: RemoteHostGateway): void {
    if (!authenticatedTransports.has(this) || !this.#active || this.gateway !== gateway || this.response.req !== this.request || this.request.socket !== this.#socket)
      throw new Error("Remote output lost its actual authenticated request owner.");
  }
  attach(scope: RemoteHostOutputInvocation): void {
    this.require(this.gateway);
    if (this.#scope && this.#scope !== scope) throw new Error("Remote HTTP output has another original invocation.");
    this.#scope = scope;
  }
  async finish(): Promise<void> { await this.#scope?.finishTransport(); }
  expire(): void { this.#active = false; }
}

/** Private Main invocation, never a renderer parameter or fabricated PID.
 * This is COMPONENT-GATED until rich replay/artifact custody is implemented. */
export class RemoteHostOutputInvocation {
  #invoking = false;
  #event?: IpcMainInvokeEvent;
  #reply?: RemoteHostOutputReply;
  #result?: ChatResult;
  #recovery?: NonDesktopChatOutputRecovery;
  #retained = false;
  #blocked?: string;
  #finished = false;
  #publishing = false;
  readonly #network: NetworkChatOutputScope;
  readonly #brainId: string;
  readonly #turnId: string;
  readonly #input: string;
  readonly #channel: string;
  constructor(key: object, private readonly transport: AuthenticatedRemoteOutputTransport, call: RemoteHostCall,
    private readonly args: unknown[], private readonly retain: (scope: RemoteHostOutputInvocation) => void) {
    if (key !== outputKey || call.channel !== IPC.chat.send || !authenticatedTransports.has(transport))
      throw new Error("Remote output has no actual component invocation issuer.");
    transport.require(transport.gateway);
    if (typeof args[0] !== "string" || typeof args[1] !== "string" || typeof args[2] !== "string" || args[3] !== undefined)
      throw new Error("The component output qualifier accepts only an explicit text brain/turn, not other remote chat variants.");
    this.#brainId = args[0]; this.#input = args[1]; this.#turnId = args[2]; this.#channel = call.channel;
    this.#network = NetworkChatOutputScope.remote(transport.request, transport.response, this.#brainId, this.#turnId);
    outputInvocations.add(this); transport.attach(this); Object.freeze(this);
  }
  async run<T>(operation: () => Promise<T>): Promise<T> {
    this.transport.require(this.transport.gateway);
    if (!outputInvocations.has(this) || this.#invoking || this.#finished) throw new Error("Remote output invocation has expired or reentered.");
    this.#invoking = true;
    try { return await outputContext.run(this, operation); } finally { this.#invoking = false; }
  }
  bindHostDispatch(event: IpcMainInvokeEvent, channel: string, args: unknown[]): void {
    this.requireInvocation();
    if (channel !== this.#channel || args !== this.args || args[0] !== this.#brainId || args[1] !== this.#input || args[2] !== this.#turnId ||
        this.#event || !event || typeof event !== "object")
      throw new Error("Remote output cannot bind another Main dispatch/event.");
    this.#event = event;
  }
  private requireInvocation(): void {
    this.transport.require(this.transport.gateway);
    if (!outputInvocations.has(this) || outputContext.getStore() !== this || !this.#invoking || this.#finished)
      throw new Error("Remote output is outside its exact authenticated Main invocation.");
  }
  matchesIpc(event: IpcMainInvokeEvent): boolean {
    return outputInvocations.has(this) && this.#invoking && !this.#finished && outputContext.getStore() === this && this.#event === event;
  }
  isActive(): boolean { try { this.requireInvocation(); return true; } catch { return false; } }
  omitHostStreamTarget(sender: WebContents): boolean {
    this.requireInvocation(); return this.#event?.sender === sender;
  }
  /** Never enters legacy replay/JSON caches. A blocked component path remains
   * retained; it is not declared delivered or silently reset/reexecuted. */
  async publish(event: IpcMainInvokeEvent, result: ChatResult, recovery: NonDesktopChatOutputRecovery): Promise<unknown> {
    this.requireInvocation();
    if (!this.matchesIpc(event) || this.#reply || this.#publishing) throw new Error("Remote output changed its actual original IPC/result phase.");
    const core = chatOutputCustodyFor(result);
    if (!core) return result;
    const target = core.delivery();
    if (target.brainId !== this.#brainId || target.turnId !== this.#turnId || target.originalMethod !== "chat" ||
        !sameCleanRemoteInput(this.#input, result.humanMessage.content))
      throw new Error("Remote output changed its actual request brain, turn or input.");
    this.#result = result; this.#recovery = recovery; this.#publishing = true;
    try {
      if (this.#blocked) throw new Error(this.#blocked);
      // Synchronous registration/first integrity scan precedes the first await.
      await this.#network.prepareRemoteResult(result, recovery);
      if (this.#blocked) throw new Error(this.#blocked);
      return this.#reply = new RemoteHostOutputReply(outputKey, this);
    } catch (error) { this.retainResult(error); throw error; } finally { this.#publishing = false; }
  }
  belongsTo(gateway: RemoteHostGateway): boolean { return outputInvocations.has(this) && this.transport.gateway === gateway; }
  blockLegacyRelay(): void {
    if (!outputInvocations.has(this)) throw new Error("No actual component output owns this relay refusal.");
    this.#blocked = "This component output route cannot retain legacy event/replay copies. The original source is retained; inspect saved host state.";
  }
  retainResult(cause: unknown): void {
    if (!this.#result || !this.#recovery) return;
    const cap = this.#recovery.holdChatOutputForPresentation(this.#result, cause); cap.require();
    this.#retained = true; this.retain(this);
  }
  async write(reply: RemoteHostOutputReply, request: IncomingMessage, response: ServerResponse): Promise<void> {
    this.transport.require(this.transport.gateway);
    if (!liveReplies.has(reply) || reply !== this.#reply || this.#retained || this.#finished || this.#blocked ||
        request !== this.transport.request || response !== this.transport.response)
      throw new Error("Remote reply cannot publish on a different or repeated authenticated socket.");
    this.#network.requireWritable();
    response.writeHead(200, { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff" });
    await this.#network.writeRemoteResult();
    if (this.#blocked) { const error = new Error(this.#blocked); this.retainResult(error); throw error; }
    await this.finishTransport();
  }
  async finishTransport(): Promise<void> {
    if (this.#finished || this.#retained) return;
    // This is an actual socket finish/close boundary, NOT invocation expiry.
    try {
      await this.#network.finish(); this.#finished = true;
      this.#result = undefined; this.#recovery = undefined; this.#reply = undefined;
    } catch (error) { this.retainResult(error); throw error; }
  }
}

class RemoteHostOutputReply {
  constructor(key: object, private readonly scope: RemoteHostOutputInvocation) {
    if (key !== outputKey || !outputInvocations.has(scope)) throw new Error("Remote live reply has no actual output issuer.");
    liveReplies.add(this); Object.freeze(this);
  }
  async write(request: IncomingMessage, response: ServerResponse): Promise<void> { await this.scope.write(this, request, response); }
  retain(cause: unknown): void { this.scope.retainResult(cause); }
}
export function currentRemoteHostOutputInvocation(): RemoteHostOutputInvocation | undefined {
  const scope = outputContext.getStore();
  if (!scope) return undefined;
  // Existence is not publication authority; every operation rechecks active
  // invocation/event identity. Expired async descendants receive no new scope.
  return scope.isActive() ? scope : undefined;
}
export function currentRemoteHostOutputForIpc(event: IpcMainInvokeEvent): RemoteHostOutputInvocation | undefined {
  const scope = outputContext.getStore(); return scope?.matchesIpc(event) ? scope : undefined;
}
function sameCleanRemoteInput(raw: string, clean: string): boolean {
  let first = 0, last = raw.length - 1, at = 0;
  const ignored = (unit: string) => unit === "\0" || /\s/u.test(unit);
  while (first <= last && ignored(raw[first]!)) first++;
  while (last >= first && ignored(raw[last]!)) last--;
  for (let index = first; index <= last; index++) if (raw[index] !== "\0" && raw[index] !== clean[at++]) return false;
  return at === clean.length;
}

export interface RemoteHostGatewayOptions {
  token: string; port?: number; temporaryRoot: string;
  metadata: RemoteHostHealth | (() => RemoteHostHealth | Promise<RemoteHostHealth>);
  invoke(channel: string, args: unknown[], clientId: string, requestId: string): Promise<unknown>;
  protocol(request: Request): Promise<Response>;
  checkDisk?(path: string, bytes: number): Promise<void>;
  maxBodyBytes?: number; maxResultBytes?: number; maxUploadBytes?: number; maxTransfers?: number;
  maxEventBytes?: number; maxReplayBytes?: number; maxSubscriberBytes?: number;
  maxReceipts?: number; maxReceiptBytes?: number; maxConcurrentCalls?: number; dialogTimeoutMs?: number;
  /** Trusted COMPONENT qualifier only. Production/bootstrap deliberately does
   * not set this until rich replay/artifact custody is separately closed. */
  componentChatOutput?: "bounded-live-no-replay-v1";
}

function object(value: unknown): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new RemoteHostFileError(400, "Expected a structured remote request.");
  return value as Record<string, unknown>;
}
function keys(value: Record<string, unknown>, allowed: readonly string[]): void {
  if (Object.keys(value).some(key => !allowed.includes(key))) throw new RemoteHostFileError(400, "Remote request contains unsupported fields.");
}
function structured(value: unknown, depth = 0): unknown {
  if (depth > 96) throw new RemoteHostFileError(400, "Remote structured data is too deeply nested.");
  if (value === null || typeof value === "string" || typeof value === "boolean") return value;
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (Array.isArray(value)) return value.map(item => structured(item, depth + 1));
  const row = object(value), result: Record<string, unknown> = {};
  for (const key of Object.keys(row).sort()) {
    if (["__proto__", "prototype", "constructor"].includes(key) || key.includes("\0")) throw new RemoteHostFileError(400, "Unsafe structured remote key.");
    result[key] = structured(row[key], depth + 1);
  }
  return result;
}
function positive(value: number | undefined, fallback: number, label: string): number {
  const result = value ?? fallback; if (!Number.isSafeInteger(result) || result < 1) throw new Error(`Invalid remote-host ${label}.`); return result;
}
function sendJson(response: ServerResponse, status: number, value: unknown): void {
  if (response.destroyed || response.writableEnded) return;
  const body = JSON.stringify(value); response.writeHead(status, { "Content-Type": "application/json; charset=utf-8", "Content-Length": Buffer.byteLength(body), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff" }); response.end(body);
}
async function writeBlock(response: ServerResponse, block: string | Uint8Array): Promise<void> {
  if (response.destroyed || response.writableEnded) throw new Error("Remote receiver closed.");
  if (!response.write(block)) await new Promise<void>((resolve, reject) => {
    const cleanup = (): void => { response.off("drain", drain); response.off("close", closed); response.off("error", fail); };
    const drain = (): void => { cleanup(); resolve(); }, closed = (): void => { cleanup(); reject(new Error("Remote receiver closed.")); }, fail = (error: Error): void => { cleanup(); reject(error); };
    response.once("drain", drain); response.once("close", closed); response.once("error", fail);
  });
}

/** Entire existing Studio backend stays on the host; this bridge never creates a second model implementation. */
export class RemoteHostGateway {
  readonly #componentChatOutput: boolean;
  private server?: Server;
  private starting?: Promise<{ port: number; host: "127.0.0.1" }>;
  private database?: DatabaseSync;
  private closing = false;
  private readonly bearer: Buffer;
  private readonly context = new AsyncLocalStorage<Context>();
  private readonly pendingCalls = new Map<string, { fingerprint: string; promise: Promise<RemoteHostReply | RemoteHostOutputReply> }>();
  private readonly retainedComponentOutputs = new Set<RemoteHostOutputInvocation>();
  private readonly dialogs = new Map<string, PendingDialog>();
  private readonly subscribers = new Set<Subscriber>();
  private readonly replay: BufferedEvent[] = [];
  private replayBytes = 0;
  private sequence = 0;
  private readonly files: RemoteHostFiles;
  private readonly maxBody: number;
  private readonly maxResult: number;
  private readonly maxEvent: number;
  private readonly maxReplay: number;
  private readonly maxSubscriber: number;
  private readonly maxReceipts: number;
  private readonly maxReceiptBytes: number;
  private readonly maxCalls: number;
  private readonly dialogTimeout: number;

  constructor(private readonly options: RemoteHostGatewayOptions) {
    this.#componentChatOutput = options.componentChatOutput === "bounded-live-no-replay-v1";
    if (typeof options.token !== "string" || options.token.length < 32 || options.token.length > 4096 || /[\s\u0000-\u001f]/.test(options.token)) throw new Error("Remote-host bearer token needs at least 32 non-whitespace characters.");
    if (options.port !== undefined && (!Number.isSafeInteger(options.port) || options.port < 0 || options.port > 65535)) throw new Error("Invalid remote-host loopback port.");
    this.bearer = Buffer.from(`Bearer ${options.token}`);
    this.maxBody = positive(options.maxBodyBytes, 32 * 1024 * 1024, "JSON body limit");
    this.maxResult = positive(options.maxResultBytes, 32 * 1024 * 1024, "result limit");
    this.maxEvent = positive(options.maxEventBytes, 4 * 1024 * 1024, "event limit");
    this.maxReplay = positive(options.maxReplayBytes, 32 * 1024 * 1024, "event replay limit");
    this.maxSubscriber = positive(options.maxSubscriberBytes, 8 * 1024 * 1024, "event receiver limit");
    this.maxReceipts = positive(options.maxReceipts, 2048, "retained result count");
    this.maxReceiptBytes = positive(options.maxReceiptBytes, 64 * 1024 * 1024, "retained result bytes");
    this.maxCalls = positive(options.maxConcurrentCalls, 32, "concurrent calls");
    this.dialogTimeout = positive(options.dialogTimeoutMs, 24 * 60 * 60_000, "dialog deadline");
    this.files = new RemoteHostFiles(join(options.temporaryRoot, "files"), { maxUploadBytes: positive(options.maxUploadBytes, 1024 ** 4, "upload limit"), maxTransfers: positive(options.maxTransfers, 100000, "transfer catalog limit"), checkDisk: options.checkDisk });
  }
  hasDialogContext(): boolean { return Boolean(this.context.getStore()); }
  private safeError(error: unknown): string {
    const message = error instanceof Error ? error.message : "The remote operation could not return a result.";
    return message.split(this.options.token).join("[credential]").replace(/Bearer\s+[^\s,;]+/gi, "Bearer [credential]")
      .replace(/\b(api[_ -]?key|access[_ -]?token|refresh[_ -]?token|password|client[_ -]?secret|authorization)\s*[:=]\s*(?:"[^"]*"|'[^']*'|[^\s,;]+)/gi, "$1=[credential]")
      .replace(/\bsk-[a-zA-Z0-9_-]{12,}/g, "[credential]").replace(/[\u0000-\u001f\u007f]/g, " ").slice(0, 2000);
  }
  private async disk(bytes: number): Promise<void> { if (this.options.checkDisk) await this.options.checkDisk(this.options.temporaryRoot, bytes); else await requireDiskWrite(this.options.temporaryRoot, { operationWriteBytes: bytes }); }
  private async prepareReceipts(): Promise<void> {
    await mkdir(this.options.temporaryRoot, { recursive: true, mode: 0o700 });
    const root = await lstat(this.options.temporaryRoot); if (!root.isDirectory() || root.isSymbolicLink()) throw new Error("Remote-host state needs an owned private directory.");
    if (process.platform !== "win32") await chmod(this.options.temporaryRoot, 0o700);
    const path = join(this.options.temporaryRoot, "requests.sqlite3"), prior = await lstat(path).catch((error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return undefined; throw error; });
    if (prior && (!prior.isFile() || prior.isSymbolicLink() || prior.nlink !== 1)) throw new Error("Remote-host request receipts cannot be a linked file.");
    await this.disk(65536);
    const db = new DatabaseSync(sqliteFilename(path), { allowExtension: false });
    try {
      db.exec("PRAGMA trusted_schema=OFF; PRAGMA busy_timeout=2500; PRAGMA journal_mode=DELETE; PRAGMA cache_size=-256; PRAGMA temp_store=FILE;");
      const allowed = new Set([normalizeSql(RECEIPT_SCHEMA), normalizeSql(META_SCHEMA)]);
      for (const row of db.prepare("SELECT type,name,sql FROM sqlite_master").iterate()) {
        if (row.type === "index" && row.sql === null && String(row.name).startsWith("sqlite_autoindex_")) continue;
        if (row.type !== "table" || !allowed.has(normalizeSql(row.sql))) throw new Error("Unsupported remote-host receipt schema.");
      }
      if (!prior) { db.exec("BEGIN IMMEDIATE"); try { db.exec(RECEIPT_SCHEMA); db.exec(META_SCHEMA); db.prepare("INSERT INTO meta VALUES('format','omni-full-host-receipts-1')").run(); db.exec("COMMIT"); } catch (error) { db.exec("ROLLBACK"); throw error; } }
      if (db.prepare("SELECT value FROM meta WHERE key='format'").get()?.value !== "omni-full-host-receipts-1" || Number(db.prepare("SELECT COUNT(*) AS n FROM sqlite_master WHERE type='table'").get()?.n) !== 2 || Number(db.prepare("SELECT COUNT(*) AS n FROM meta").get()?.n) !== 1) throw new Error("Unsupported remote-host request storage.");
      if (process.platform !== "win32") await chmod(path, 0o600);
      this.database = db;
    } catch (error) { db.close(); throw error; }
    await this.files.prepare();
  }
  start(): Promise<{ port: number; host: "127.0.0.1" }> {
    if (this.closing) return Promise.reject(new Error("Remote-host gateway is closing."));
    if (this.starting) return this.starting;
    this.starting = (async () => {
      await this.prepareReceipts();
      if (this.closing) throw new Error("Remote-host transport closed before binding its loopback listener.");
      const server = createServer((request, response) => { void this.handle(request, response).catch(error => {
        if (response.headersSent) response.destroy(); else sendJson(response, error instanceof RemoteHostFileError ? error.status : 500, { ok: false, error: this.safeError(error) });
      }); });
      server.requestTimeout = 0; server.headersTimeout = 30_000; server.keepAliveTimeout = 5000; server.maxConnections = 128;
      await new Promise<void>((resolve, reject) => { const fail = (error: Error): void => { server.off("listening", ready); reject(error); }; const ready = (): void => { server.off("error", fail); resolve(); }; server.once("error", fail); server.once("listening", ready); server.listen(this.options.port ?? 0, "127.0.0.1"); });
      this.server = server; const address = server.address(); if (!address || typeof address === "string") throw new Error("Remote gateway did not bind loopback.");
      return { port: address.port, host: "127.0.0.1" as const };
    })().catch(error => { this.database?.close(); this.database = undefined; this.starting = undefined; throw error; });
    return this.starting;
  }
  private authenticate(request: IncomingMessage): void {
    const authorization = Buffer.from(typeof request.headers.authorization === "string" ? request.headers.authorization : "");
    if (authorization.length !== this.bearer.length || !timingSafeEqual(authorization, this.bearer)) throw new RemoteHostFileError(401, "Remote-host authentication required.");
    if (request.headers.origin !== undefined || !["127.0.0.1", "::ffff:127.0.0.1"].includes(request.socket.remoteAddress ?? "")) throw new RemoteHostFileError(403, "Use the trusted loopback client or an authenticated SSH tunnel.");
    const host = request.headers.host ?? "";
    if (!/^(?:127\.0\.0\.1|localhost)(?::\d{1,5})?$/.test(host)) throw new RemoteHostFileError(403, "Unrecognized loopback Host header.");
    if (this.closing) throw new RemoteHostFileError(503, "Remote-host transport is closing; no new operation was started.");
  }
  private async body(request: IncomingMessage): Promise<Record<string, unknown>> {
    if (!/^application\/json(?:\s*;|$)/i.test(String(request.headers["content-type"] ?? ""))) throw new RemoteHostFileError(415, "Send a JSON remote request.");
    const declared = request.headers["content-length"] === undefined ? undefined : Number(request.headers["content-length"]);
    if (declared !== undefined && (!Number.isSafeInteger(declared) || declared < 0 || declared > this.maxBody)) throw new RemoteHostFileError(413, "Remote JSON request is too large.");
    const chunks: Buffer[] = []; let bytes = 0;
    for await (const block of request) { const chunk = Buffer.isBuffer(block) ? block : Buffer.from(block); bytes += chunk.length; if (bytes > this.maxBody) throw new RemoteHostFileError(413, "Remote JSON request is too large."); chunks.push(chunk); }
    if (request.aborted || declared !== undefined && bytes !== declared) throw new RemoteHostFileError(400, "Remote JSON request was incomplete.");
    try { return object(structured(JSON.parse(Buffer.concat(chunks, bytes).toString("utf8")))); }
    catch (error) { if (error instanceof RemoteHostFileError) throw error; throw new RemoteHostFileError(400, "Remote request was not valid structured JSON."); }
  }
  private call(value: Record<string, unknown>, transport?: AuthenticatedRemoteOutputTransport): Promise<RemoteHostReply | RemoteHostOutputReply> {
    keys(value, ["clientId", "requestId", "channel", "args", "pathUploads"]);
    const clientId = remoteHostIdentity(value.clientId), requestId = remoteHostIdentity(value.requestId), channel = value.channel;
    if (typeof channel !== "string" || !REMOTE_HOST_RPC_CHANNELS.has(channel) || !Array.isArray(value.args)) throw new RemoteHostFileError(403, "This IPC operation is not available on the remote host.");
    let pathUploads: string[] | undefined;
    if (UPLOADED_PATH_CHANNELS.has(channel)) {
      if (!Array.isArray(value.pathUploads) || !value.pathUploads.length || value.pathUploads.length > 100000) throw new RemoteHostFileError(403, "Dropped client paths require their completed owned upload identities.");
      pathUploads = value.pathUploads.map(remoteHostIdentity);
    } else if (value.pathUploads !== undefined) throw new RemoteHostFileError(400, "Only declared dropped-file operations accept upload path handles.");
    const args = value.args, fingerprint = digest(JSON.stringify(structured({ channel, args, ...(pathUploads ? { pathUploads } : {}) }))), identity = `${clientId}/${requestId}`, db = this.database!;
    const active = this.pendingCalls.get(identity);
    if (active) {
      if (active.fingerprint !== fingerprint) throw new RemoteHostFileError(409, "A pending remote identity was reused with different arguments; nothing was repeated.");
      return active.promise.then(result => liveReplies.has(result as RemoteHostOutputReply) ? replayGap() : result);
    }
    const prior = db.prepare("SELECT fingerprint,state,payload,sha256 FROM receipts WHERE client_id=? AND request_id=?").get(clientId, requestId);
    if (prior) {
      if (prior.fingerprint !== fingerprint) throw new RemoteHostFileError(409, "A remote request identity was reused with different arguments; nothing was repeated.");
      if (typeof prior.payload === "string" && digest(prior.payload) === prior.sha256) return Promise.resolve(JSON.parse(prior.payload) as RemoteHostReply);
      return Promise.resolve({ ok: false, error: "The original operation may have completed, but its result is interrupted or expired. Inspect saved host state; this request will not be repeated." });
    }
    if (this.pendingCalls.size >= this.maxCalls) throw new RemoteHostFileError(429, "The host already has its configured maximum pending requests; no new operation was started.");
    // Reserve the identity synchronously, before awaiting a disk admission or
    // calling existing Studio code. Lost HTTP replies can never replay it.
    const operation = this.executeCall({ clientId, requestId, channel, args, ...(pathUploads ? { pathUploads } : {}) }, fingerprint, transport);
    this.pendingCalls.set(identity, { fingerprint, promise: operation }); void operation.finally(() => this.pendingCalls.delete(identity)).catch(() => undefined); return operation;
  }
  private async executeCall(call: RemoteHostCall, fingerprint: string, transport?: AuthenticatedRemoteOutputTransport): Promise<RemoteHostReply | RemoteHostOutputReply> {
    await this.disk(65536);
    if (this.closing || !this.database) return { ok: false, error: "The remote host closed before starting this operation." };
    // A same-ID request can arrive during disk admission; only one prepared
    // row is allowed and the in-memory reservation owns all subsequent retries.
    this.database.prepare("INSERT INTO receipts VALUES(?,?,?,'prepared',NULL,NULL,NULL)").run(call.clientId, call.requestId, fingerprint);
    const context: Context = { clientId: call.clientId, requestId: call.requestId, saves: [] };
    let reply: RemoteHostReply, operationCompleted = false;
    const downloads: RemoteHostDownloadDescriptor[] = [];
    let output: RemoteHostOutputInvocation | undefined;
    try {
      const decodedArgs = decodeRemoteHostValue(call.args, { maximumTextBytes: this.maxBody });
      if (!Array.isArray(decodedArgs)) throw new RemoteHostFileError(400, "Remote IPC arguments must decode to an array.");
      if (call.pathUploads) decodedArgs[1] = await this.files.resolveUploads(call.clientId, call.pathUploads);
      if (transport && call.channel === IPC.chat.send) output = new RemoteHostOutputInvocation(outputKey, transport, call, decodedArgs,
        scope => this.retainedComponentOutputs.add(scope));
      const invoke = () => this.options.invoke(call.channel, decodedArgs, call.clientId, call.requestId);
      const value = await this.context.run(context, () => output ? output.run(invoke) : invoke());
      operationCompleted = true;
      if (liveReplies.has(value as RemoteHostOutputReply)) {
        if (!output || context.saves.length) throw new Error("The component live reply cannot retain a remote download/replay artifact.");
        const marker = value as RemoteHostOutputReply, gap = JSON.stringify(replayGap());
        try {
          await this.disk(Buffer.byteLength(gap) + 65536);
          if (this.closing || !this.database) throw new Error("Remote output tombstone awaits its exact open receipt store.");
          this.database.prepare("UPDATE receipts SET state='settled',payload=?,sha256=?,completed=? WHERE client_id=? AND request_id=?")
            .run(gap, digest(gap), Date.now(), call.clientId, call.requestId);
          this.trimReceipts();
        } catch (error) { marker.retain(error); throw error; }
        return marker;
      }
      // A genuine Core value never receives a generic rich-JSON exemption.
      // Missing IPC integration in this component mode is a retained refusal.
      if (output && (chatOutputCustodyFor(value) || value && typeof value === "object" &&
          chatOutputCustodyFor(Object.getOwnPropertyDescriptor(value, "result")?.value)))
        throw new Error("The component output did not reach its exact private IPC publication boundary; source custody remains held.");
      for (const output of context.saves) {
        const download = await this.files.prepareDownload({ ...output, clientId: call.clientId, requestId: call.requestId });
        if (download) { const { path: _path, dev: _dev, ino: _ino, modifiedMs: _modifiedMs, ...descriptor } = download; downloads.push(descriptor); this.publish(REMOTE_HOST_DOWNLOAD_CHANNEL, [descriptor]); }
      }
      reply = { ok: true, value: value === undefined ? undefined : encodeRemoteHostValue(value, { maximumTextBytes: this.maxResult }), ...(downloads.length ? { downloads } : {}) };
    } catch (error) { output?.retainResult(error); reply = { ok: false, error: operationCompleted
      ? "The host operation may have completed, but its result could not be prepared for transport. Inspect saved host state; it will not be repeated."
      : this.safeError(error) }; }
    let payload: string;
    try { payload = JSON.stringify(reply); if (Buffer.byteLength(payload) > this.maxResult) throw new Error("Result exceeds transport budget"); }
    catch { reply = { ok: false, error: "The host operation may have completed, but its result cannot fit this transport. Inspect saved host state; it will not be repeated." }; payload = JSON.stringify(reply); }
    if (!this.closing && this.database) {
      try {
        await this.disk(Buffer.byteLength(payload) + 65536);
        if (!this.closing && this.database) {
          this.database.prepare("UPDATE receipts SET state='settled',payload=?,sha256=?,completed=? WHERE client_id=? AND request_id=?").run(payload, digest(payload), Date.now(), call.clientId, call.requestId);
          this.trimReceipts();
        }
      } catch { return { ok: false, error: "The host may have completed this operation, but could not durably retain its reply. Inspect saved state; it will not be repeated." }; }
    }
    return JSON.parse(payload) as RemoteHostReply;
  }
  private trimReceipts(): void {
    const rows = this.database!.prepare("SELECT rowid,length(CAST(payload AS BLOB)) AS bytes FROM receipts WHERE payload IS NOT NULL ORDER BY completed DESC,rowid DESC").all();
    let bytes = 0;
    for (let index = 0; index < rows.length; index++) { const row = rows[index]!; bytes += Number(row.bytes); if (index >= this.maxReceipts || bytes > this.maxReceiptBytes) this.database!.prepare("UPDATE receipts SET state='expired',payload=NULL,sha256=NULL WHERE rowid=?").run(row.rowid!); }
    // Identity tombstones intentionally survive payload eviction and restarts.
  }
  publish(channel: string, args: unknown[]): void {
    if (this.closing || !(REMOTE_HOST_RPC_CHANNELS.has(channel) || [REMOTE_HOST_DIALOG_CHANNEL, REMOTE_HOST_DOWNLOAD_CHANNEL].includes(channel))) return;
    const component = outputContext.getStore();
    if (component?.belongsTo(this)) { component.blockLegacyRelay(); return; }
    let encoded: string;
    try { encoded = JSON.stringify(encodeRemoteHostValue(args, { maximumTextBytes: this.maxEvent })); } catch { this.publishGap("A host event was not serializable."); return; }
    if (Buffer.byteLength(encoded) > this.maxEvent || encoded.includes(this.options.token)) { this.publishGap("A host event exceeded its safe transfer envelope."); return; }
    const event: RemoteHostEvent = { sequence: ++this.sequence, channel, args: JSON.parse(encoded) as unknown[] }, line = `${JSON.stringify(event)}\n`;
    const clientId = [REMOTE_HOST_DIALOG_CHANNEL, REMOTE_HOST_DOWNLOAD_CHANNEL].includes(channel) ? String(object(args[0]).clientId) : undefined;
    const item: BufferedEvent = { event, line, bytes: Buffer.byteLength(line), ...(clientId ? { clientId } : {}) };
    this.replay.push(item); this.replayBytes += item.bytes;
    while (this.replayBytes > this.maxReplay && this.replay.length) this.replayBytes -= this.replay.shift()!.bytes;
    for (const subscriber of this.subscribers) if (!clientId || subscriber.clientId === clientId) this.enqueue(subscriber, line);
  }
  private publishGap(reason: string): void {
    const sequence = ++this.sequence;
    for (const subscriber of this.subscribers) { this.enqueue(subscriber, `${JSON.stringify({ sequence, channel: REMOTE_HOST_GAP_CHANNEL, args: [{ reason, currentSequence: sequence }] })}\n`); void subscriber.pending.finally(() => subscriber.response.end()).catch(() => undefined); }
    this.replay.length = 0; this.replayBytes = 0;
  }
  private enqueue(subscriber: Subscriber, line: string): void {
    if (subscriber.closed) return;
    const bytes = Buffer.byteLength(line); subscriber.queued += bytes;
    if (subscriber.queued > this.maxSubscriber) { subscriber.closed = true; this.subscribers.delete(subscriber); subscriber.response.destroy(); return; }
    subscriber.pending = subscriber.pending.then(() => writeBlock(subscriber.response, line)).then(() => { subscriber.queued -= bytes; }).catch(() => { subscriber.closed = true; this.subscribers.delete(subscriber); subscriber.response.destroy(); });
  }
  private events(query: URLSearchParams, response: ServerResponse): void {
    const clientId = remoteHostIdentity(query.get("clientId")), fresh = query.get("after") === "latest";
    const after = fresh ? this.sequence : Number(query.get("after") ?? "0"), oldest = this.replay[0]?.event.sequence ?? this.sequence + 1;
    if (!Number.isSafeInteger(after) || after < 0 || after > this.sequence) throw new RemoteHostFileError(409, "Remote event cursor is invalid or belongs to a previous host session; refresh saved state without replaying operations.");
    response.writeHead(200, { "Content-Type": "application/x-ndjson; charset=utf-8", "Cache-Control": "no-store", "X-Accel-Buffering": "no", "X-Omni-Event-Cursor": String(after) }); response.flushHeaders();
    if (after < oldest - 1) { response.end(`${JSON.stringify({ sequence: this.sequence, channel: REMOTE_HOST_GAP_CHANNEL, args: [{ after, oldestAvailableSequence: oldest, currentSequence: this.sequence, reason: "Event replay expired. Refresh saved state; no operation was repeated." }] })}\n`); return; }
    const subscriber: Subscriber = { response, clientId, pending: Promise.resolve(), queued: 0, closed: false }; this.subscribers.add(subscriber);
    response.once("close", () => { subscriber.closed = true; this.subscribers.delete(subscriber); });
    // Replay is pulled through socket backpressure, not synchronously queued
    // wholesale. A healthy reconnect can consume a replay larger than the
    // live receiver queue without an endless overflow/reconnect cycle. New
    // live events chain behind this complete ordered replay.
    const retained = this.replay.filter(item => item.event.sequence > after && (!item.clientId || item.clientId === clientId));
    subscriber.pending = (async () => { for (const item of retained) await writeBlock(response, item.line); })()
      .catch(() => { subscriber.closed = true; this.subscribers.delete(subscriber); response.destroy(); });
  }
  dialog(kind: "open" | "save" | "message", options: Record<string, unknown>): Promise<unknown> {
    const context = this.context.getStore();
    if (!context || this.closing || !["open", "save", "message"].includes(kind)) return Promise.reject(new Error("A remote file or confirmation dialog needs its exact active client request."));
    if (outputContext.getStore()?.belongsTo(this)) return Promise.reject(new Error("The component live-output qualifier does not include remote dialog/artifact custody."));
    if (this.dialogs.size >= this.maxCalls * 4) return Promise.reject(new Error("Too many remote dialogs are awaiting their clients."));
    // Real Electron callers include optional fields such as filters: undefined.
    // Use the same lossless bounded codec as IPC rather than rejecting a valid
    // native dialog or converting it into a different selection.
    const safeOptions = object(decodeRemoteHostValue(encodeRemoteHostValue(options, { maximumTextBytes: this.maxBody }), { maximumTextBytes: this.maxBody })), dialogId = randomUUID();
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => { this.dialogs.delete(dialogId); reject(new Error("Remote client dialog expired without a user response.")); }, this.dialogTimeout); timer.unref();
      this.dialogs.set(dialogId, { context, kind, options: safeOptions, resolve, reject, timer });
      this.publish(REMOTE_HOST_DIALOG_CHANNEL, [{ clientId: context.clientId, requestId: context.requestId, dialogId, kind, options: safeOptions }]);
    });
  }
  private async dialogReply(value: Record<string, unknown>): Promise<void> {
    keys(value, ["clientId", "dialogId", "result"]); const clientId = remoteHostIdentity(value.clientId), dialogId = remoteHostIdentity(value.dialogId), dialog = this.dialogs.get(dialogId);
    if (!dialog || dialog.context.clientId !== clientId) throw new RemoteHostFileError(404, "Remote dialog is missing, already answered, or belongs to another client.");
    const result = object(value.result); let resolved: unknown;
    if (dialog.kind === "message") {
      keys(result, ["response", "checkboxChecked"]); const count = Array.isArray(dialog.options.buttons) ? dialog.options.buttons.length : 1;
      if (!Number.isSafeInteger(result.response) || (result.response as number) < 0 || (result.response as number) >= count || result.checkboxChecked !== undefined && typeof result.checkboxChecked !== "boolean") throw new RemoteHostFileError(400, "Invalid confirmation selection.");
      resolved = { response: result.response, checkboxChecked: result.checkboxChecked === true };
    } else {
      keys(result, dialog.kind === "open" ? ["canceled", "uploads"] : ["canceled", "name"]);
      if (typeof result.canceled !== "boolean") throw new RemoteHostFileError(400, "Remote file dialog needs an explicit canceled value.");
      if (result.canceled) resolved = dialog.kind === "open" ? { canceled: true, filePaths: [] } : { canceled: true, filePath: undefined };
      else if (dialog.kind === "open") {
        const filePaths = await this.files.resolveUploads(clientId, result.uploads); if (!filePaths.length) throw new RemoteHostFileError(400, "Select at least one complete uploaded input.");
        resolved = { canceled: false, filePaths };
      } else { const name = remoteHostFilename(result.name), path = await this.files.savePath(clientId, name); dialog.context.saves.push({ dialogId, path, name }); resolved = { canceled: false, filePath: path }; }
    }
    if (this.dialogs.get(dialogId) !== dialog) throw new RemoteHostFileError(409, "Remote dialog changed while preparing its inputs.");
    clearTimeout(dialog.timer); this.dialogs.delete(dialogId); dialog.resolve(resolved);
  }
  private async protocol(value: Record<string, unknown>, response: ServerResponse): Promise<void> {
    keys(value, ["url", "method", "headers"]);
    if (typeof value.url !== "string" || value.url.length > 65536) throw new RemoteHostFileError(400, "Invalid host protocol URL.");
    const url = new URL(value.url), method = value.method ?? "GET";
    if (!PROTOCOL_SCHEMES.has(url.protocol) || url.username || url.password || !["GET", "HEAD"].includes(String(method))) throw new RemoteHostFileError(403, "Only registered Studio media/app protocol reads can be proxied.");
    const headers = new Headers(), supplied = value.headers === undefined ? {} : object(value.headers);
    for (const [key, item] of Object.entries(supplied)) { if (!["range", "if-none-match", "if-modified-since", "accept"].includes(key.toLowerCase()) || typeof item !== "string" || item.length > 8192) throw new RemoteHostFileError(400, "Protocol request contains an unsupported header."); headers.set(key, item); }
    const abort = new AbortController(); response.once("close", () => abort.abort());
    const result = await this.options.protocol(new Request(url, { method: String(method), headers, signal: abort.signal }));
    const outgoing: Record<string, string> = {}; result.headers.forEach((value, key) => { if (!["connection", "transfer-encoding", "set-cookie", "keep-alive", "upgrade"].includes(key.toLowerCase())) outgoing[key] = value; });
    outgoing["cache-control"] = "no-store";
    response.writeHead(result.status, outgoing);
    if (method === "HEAD" || !result.body) { await result.body?.cancel(); response.end(); return; }
    const reader = result.body.getReader();
    const cancel = (): void => { void reader.cancel().catch(() => undefined); }; abort.signal.addEventListener("abort", cancel, { once: true });
    try { for (;;) { const next = await reader.read(); if (next.done) break; await writeBlock(response, next.value); } response.end(); }
    finally { abort.signal.removeEventListener("abort", cancel); await reader.cancel().catch(() => undefined); reader.releaseLock(); }
  }
  private async handle(request: IncomingMessage, response: ServerResponse): Promise<void> {
    this.authenticate(request); const url = new URL(request.url ?? "/", "http://127.0.0.1"), path = url.pathname;
    if (request.method === "GET" && path === "/v1/health") { sendJson(response, 200, typeof this.options.metadata === "function" ? await this.options.metadata() : this.options.metadata); return; }
    if (request.method === "GET" && path === "/v1/events") { this.events(url.searchParams, response); return; }
    if (request.method === "POST" && path === "/v1/call") {
      const transport = this.#componentChatOutput
        ? new AuthenticatedRemoteOutputTransport(outputKey, this, request, response) : undefined;
      try {
        const reply = await this.call(await this.body(request), transport);
        if (liveReplies.has(reply as RemoteHostOutputReply)) await (reply as RemoteHostOutputReply).write(request, response);
        else { sendJson(response, 200, reply); await transport?.finish(); }
      } finally { transport?.expire(); }
      return;
    }
    if (request.method === "POST" && path === "/v1/protocol") { await this.protocol(await this.body(request), response); return; }
    if (request.method === "POST" && path === "/v1/upload") { sendJson(response, 200, await this.files.upload(request, url.searchParams)); return; }
    if (request.method === "POST" && path === "/v1/upload/complete") {
      const value = await this.body(request); keys(value, ["clientId", "groupId", "files", "bytes"]);
      sendJson(response, 200, this.files.completeFolder(value as unknown as { clientId: string; groupId: string; files: number; bytes: number })); return;
    }
    if (request.method === "GET" && path === "/v1/download") { await this.files.download(url.searchParams.get("id") ?? "", url.searchParams.get("clientId") ?? "", response); return; }
    if (request.method === "POST" && path === "/v1/dialog/reply") { await this.dialogReply(await this.body(request)); sendJson(response, 200, { ok: true }); return; }
    throw new RemoteHostFileError(404, "Remote-host endpoint not found.");
  }
  async close(): Promise<void> {
    if (this.closing) return; this.closing = true;
    if (this.retainedComponentOutputs.size) {
      this.closing = false;
      throw new Error("The component remote output retains exact unresolved source/copy owners; no existing copy was retired by scope expiry.");
    }
    await this.starting?.catch(() => undefined);
    for (const [id, dialog] of this.dialogs) { clearTimeout(dialog.timer); dialog.reject(new Error("Remote host closed before the client dialog completed.")); this.dialogs.delete(id); }
    for (const subscriber of this.subscribers) { subscriber.closed = true; subscriber.response.end(); }
    this.subscribers.clear();
    const server = this.server; this.server = undefined;
    if (server) { const closed = new Promise<void>((resolve, reject) => server.close(error => error ? reject(error) : resolve())); server.closeAllConnections(); await closed; }
    await this.files.settleUploads(); this.database?.close(); this.database = undefined;
    // Already dispatched host operations are not cancelled/replayed because a
    // network connection closes. Their prepared receipt remains conservative.
  }
}
