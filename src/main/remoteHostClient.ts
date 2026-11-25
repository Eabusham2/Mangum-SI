import { createHash, randomUUID } from "node:crypto";
import type { RemoteHostCall, RemoteHostEvent, RemoteHostHealth, RemoteHostReply } from "../shared/remoteHosting";
import { decodeRemoteHostValue, encodeRemoteHostValue } from "../shared/remoteHostCodec";
import { IPC } from "../shared/ipc";

export function normalizeRemoteHostEndpoint(value: unknown): string {
  if (typeof value !== "string" || value.length > 4096 || /[\x00-\x20\x7f\\?#]/.test(value))
    throw new Error("Enter an HTTPS remote host address or a literal loopback HTTP address.");
  let url: URL;
  try { url = new URL(value); } catch { throw new Error("Remote host address is invalid."); }
  const authority = value.match(/^https?:\/\/(\[[^\]]+\]|[^/:?#]+)(?::\d+)?(?:\/|$)/i)?.[1];
  if (!authority || url.username || url.password || url.search || url.hash || !["https:", "http:"].includes(url.protocol)
      || url.protocol === "http:" && authority !== "127.0.0.1" && authority !== "[::1]")
    throw new Error("Remote hosts require HTTPS, except literal 127.0.0.1 or [::1]; URL credentials, queries and fragments are forbidden.");
  return url.href.replace(/\/+$/, "");
}
export function validateRemoteHostToken(value: unknown): string {
  if (typeof value !== "string" || !/^[\x21-\x7e]{16,8192}$/.test(value))
    throw new Error("Enter the remote host's bearer credential without spaces or line breaks.");
  return value;
}
export interface RemoteHostDialogContext {
  clientId: string; dialogId: string; requestId: string; channel?: string; signal: AbortSignal;
}
export interface RemoteHostUploadFile {
  kind: "file"; name: string; bytes: number; relativePath?: string;
  open(): ReadableStream<Uint8Array> | Promise<ReadableStream<Uint8Array>>;
}
export interface RemoteHostUploadDirectory {
  kind: "directory"; name: string;
  files: AsyncIterable<RemoteHostUploadFile & { relativePath: string }>;
}
export type RemoteHostUploadSelection = RemoteHostUploadFile | RemoteHostUploadDirectory;
export interface RemoteHostDownload {
  clientId: string; dialogId: string; requestId: string; downloadId: string;
  name: string; bytes: number; sha256: string;
}
export interface RemoteHostFileBridge {
  open(options: unknown, context: RemoteHostDialogContext): Promise<
    { canceled: true } | { canceled: false; selections: RemoteHostUploadSelection[] }>;
  save(options: unknown, context: RemoteHostDialogContext): Promise<
    { canceled: true } | { canceled: false; name: string; write(response: Response, metadata: RemoteHostDownload): Promise<void> }>;
  message(options: unknown, context: RemoteHostDialogContext): Promise<{ response: number; checkboxChecked?: boolean }>;
}
export interface RemoteHostClientOptions {
  endpoint: string; token: string; clientId?: string; fetch?: typeof fetch;
  fileBridge?: RemoteHostFileBridge;
}
export class RemoteHostDisconnectedError extends Error {
  constructor(message: string, readonly uncertainOutcome: boolean, readonly requestId?: string) {
    super(message); this.name = "RemoteHostDisconnectedError";
  }
}
export class RemoteHostOperationError extends Error {
  constructor(message: string, readonly requestId?: string) { super(message); this.name = "RemoteHostOperationError"; }
}
const UUID = /^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/i;
const SHA256 = /^[a-f0-9]{64}$/;
const MAX_JSON = 32 * 1024 * 1024;
const MAX_EVENT = 16 * 1024 * 1024;
const DROP_CHANNELS = new Set<string>([IPC.chat.stageDroppedAttachments, IPC.data.ingestDropped]);
const record = (value: unknown): Record<string, unknown> => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Remote host returned invalid structured data.");
  return value as Record<string, unknown>;
};
function safeName(value: unknown): string {
  if (typeof value !== "string" || !value || value.length > 255 || value === "." || value === ".." || /[\x00-\x1f\x7f/\\:]/.test(value))
    throw new Error("Transferred file name is not a safe basename.");
  return value;
}
function relativePath(value: unknown): string {
  if (typeof value !== "string" || !value || value.length > 4096 || value.startsWith("/") || /[\\\x00-\x1f\x7f:]/.test(value)
      || value.split("/").some(part => !part || part === "." || part === "..")) throw new Error("Selected folder contains an unsafe relative path.");
  return value;
}
function byteCount(value: unknown): number {
  if (!Number.isSafeInteger(value) || Number(value) < 0) throw new Error("Transferred byte count is invalid.");
  return Number(value);
}
async function readJson(response: Response, maximum = MAX_JSON): Promise<unknown> {
  if (!response.body) throw new Error("Remote host returned no response body.");
  const reader = response.body.getReader(), chunks: Uint8Array[] = [];
  let bytes = 0;
  try {
    while (true) {
      const item = await reader.read();
      if (item.done) break;
      bytes += item.value.byteLength;
      if (bytes > maximum) throw new Error("Remote host response exceeds the metadata allowance.");
      chunks.push(item.value);
    }
    return JSON.parse(Buffer.concat(chunks).toString("utf8")) as unknown;
  } catch (error) { await reader.cancel().catch(() => undefined); throw error; }
  finally { reader.releaseLock(); }
}

/** Full Studio client transport. Credentials never cross into the renderer. */
export class RemoteHostClient {
  readonly clientId: string;
  readonly endpoint: string;
  readonly #token: string;
  private readonly fetcher: typeof fetch;
  private readonly fileBridge?: RemoteHostFileBridge;
  private readonly closing = new AbortController();
  private eventController?: AbortController;
  private eventReady?: Promise<void>;
  private rejectEventReady?: (error: Error) => void;
  private eventFailure?: RemoteHostDisconnectedError;
  private readonly pending = new Map<string, { controller: AbortController; channel: string }>();
  private readonly dialogs = new Set<string>();
  private readonly saves = new Map<string, { requestId: string; name: string; write: (response: Response, metadata: RemoteHostDownload) => Promise<void> }>();
  private readonly downloads = new Map<string, { identity: string; requestId: string; work: Promise<void> }>();
  constructor(options: RemoteHostClientOptions) {
    this.endpoint = normalizeRemoteHostEndpoint(options.endpoint);
    this.#token = validateRemoteHostToken(options.token);
    this.clientId = options.clientId ?? randomUUID();
    if (!UUID.test(this.clientId)) throw new Error("Remote host client identifier is invalid.");
    this.fetcher = options.fetch ?? fetch;
    this.fileBridge = options.fileBridge;
  }
  private async request(path: string, init: RequestInit = {}): Promise<Response> {
    if (this.closing.signal.aborted) throw new RemoteHostDisconnectedError("This remote host connection is closed.", false);
    if (this.endpoint.startsWith("https:") && process.env.NODE_TLS_REJECT_UNAUTHORIZED === "0")
      throw new Error("Remote HTTPS hosts require certificate verification; insecure TLS overrides are not supported.");
    const headers = new Headers(init.headers);
    headers.set("authorization", "Bearer " + this.#token);
    const response = await this.fetcher(this.endpoint + path, { ...init, headers,
      redirect: "manual", credentials: "omit", cache: "no-store",
      signal: AbortSignal.any([this.closing.signal, ...(init.signal ? [init.signal] : [])]) });
    if (response.status >= 300 && response.status < 400) {
      await response.body?.cancel().catch(() => undefined);
      throw new Error("Remote host redirects are forbidden. Review its configured address.");
    }
    return response;
  }
  private json(path: string, value: unknown, signal?: AbortSignal): Promise<Response> {
    return this.request(path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(value), signal });
  }
  private errorText(value: unknown): string {
    if (typeof value !== "string") return "The remote host rejected this operation.";
    return value.split(this.#token).join("[redacted]").replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g, "").slice(0, 4096);
  }
  async health(): Promise<RemoteHostHealth> {
    try {
      const response = await this.request("/v1/health", { signal: AbortSignal.timeout(15_000) });
      if (!response.ok) throw new Error("Remote host health is unavailable.");
      const value = record(await readJson(response, 128 * 1024));
      if (value.format !== "omni-full-host" || value.version !== 1 || value.protocolVersion !== 1
          || typeof value.appVersion !== "string" || typeof value.hostName !== "string"
          || value.appVersion.length > 256 || value.hostName.length > 1024 || !Array.isArray(value.capabilities)
          || value.capabilities.length > 256 || value.capabilities.some(item => typeof item !== "string" || item.length > 256))
        throw new Error("Remote host uses an unsupported Studio protocol.");
      return { format: "omni-full-host", version: 1, protocolVersion: 1, appVersion: value.appVersion,
        hostName: value.hostName, capabilities: value.capabilities as string[] };
    } catch { throw new RemoteHostDisconnectedError("Could not verify the remote Omni host. No local backend was substituted.", false); }
  }
  async call(channel: string, args: unknown[]): Promise<unknown> {
    if (DROP_CHANNELS.has(channel)) throw new RemoteHostOperationError("Dropped client files must be uploaded through the selected-file transfer boundary, not passed as server paths.");
    return this.dispatchCall(channel, args);
  }
  /** Main-only selected-file boundary, not arbitrary path interpretation on the host. */
  async callWithFiles(channel: string, args: unknown[], selections: RemoteHostUploadSelection[]): Promise<unknown> {
    if (!DROP_CHANNELS.has(channel) || !Array.isArray(args) || args.length !== 2 || !Array.isArray(selections) || !selections.length)
      throw new RemoteHostOperationError("Only existing dropped-file actions can use selected upload transfers.");
    await this.awaitEvents();
    const context: RemoteHostDialogContext = { clientId: this.clientId, dialogId: randomUUID(), requestId: randomUUID(), channel,
      signal: AbortSignal.any([this.closing.signal, ...(this.eventController ? [this.eventController.signal] : [])]) };
    const uploads = await this.uploadSelections(selections, context);
    return this.dispatchCall(channel, [args[0], []], uploads);
  }
  private async dispatchCall(channel: string, args: unknown[], pathUploads?: string[]): Promise<unknown> {
    if (typeof channel !== "string" || !/^omni:[A-Za-z0-9:_-]{1,240}$/.test(channel) || !Array.isArray(args))
      throw new Error("Remote Studio call is invalid.");
    await this.awaitEvents();
    const requestId = randomUUID(), controller = new AbortController();
    const body: RemoteHostCall = { clientId: this.clientId, requestId, channel, args: encodeRemoteHostValue(args) as unknown[],
      ...(pathUploads ? { pathUploads } : {}) };
    this.pending.set(requestId, { controller, channel });
    let dispatched = false, confirmed = false;
    try {
      const serialized = JSON.stringify(body);
      if (Buffer.byteLength(serialized) > MAX_JSON) throw new RemoteHostOperationError("Remote Studio call exceeds the metadata allowance.", requestId);
      dispatched = true;
      const response = await this.request("/v1/call", { method: "POST", headers: { "content-type": "application/json" },
        body: serialized, signal: controller.signal });
      if (!response.ok) throw new RemoteHostDisconnectedError("The remote host did not confirm this operation. Its outcome may be uncertain; it was not retried.", true, requestId);
      const reply = record(await readJson(response)) as unknown as RemoteHostReply;
      if (reply.ok === false && typeof reply.error === "string") throw new RemoteHostOperationError(this.errorText(reply.error), requestId);
      // JSON omits undefined for the existing void IPC handlers.
      if (reply.ok !== true) throw new Error("Invalid remote reply.");
      confirmed = true;
      if (reply.downloads !== undefined) {
        if (!Array.isArray(reply.downloads) || reply.downloads.length > 1024) throw new Error("Invalid remote download receipts.");
        await Promise.all(reply.downloads.map(download => {
          if (download.clientId !== this.clientId || download.requestId !== requestId) throw new Error("Remote download reply belongs to another operation.");
          return this.handleDownload(download);
        }));
      }
      // An earlier event can have started the same download before the HTTP
      // reply arrived; its write/atomic local commit remains part of success.
      const known = [...this.downloads.values()].filter(item => item.requestId === requestId);
      await Promise.all(known.map(item => item.work));
      if ([...this.saves.values()].some(item => item.requestId === requestId))
        throw new Error("Remote host did not return a receipt for the chosen export destination.");
      return decodeRemoteHostValue(reply.value);
    } catch (error) {
      if (error instanceof RemoteHostOperationError || error instanceof RemoteHostDisconnectedError) throw error;
      if (confirmed) throw new RemoteHostOperationError("The remote host completed its operation, but its result or exported file was not verified and saved locally. Nothing was retried.", requestId);
      throw new RemoteHostDisconnectedError(dispatched
        ? "Disconnected before the remote operation was confirmed. It may still have run; nothing was retried or run locally."
        : "This remote operation was not submitted. No local backend was substituted.", dispatched, requestId);
    } finally { this.pending.delete(requestId); }
  }
  /** No automatic reconnect: gaps/disconnects are explicit, never operation replay. */
  events(listener: (event: RemoteHostEvent) => void, options: { after?: number; onError?: (error: RemoteHostDisconnectedError) => void } = {}): () => void {
    if (this.eventController) throw new Error("This remote client already owns an event subscription.");
    if (this.closing.signal.aborted) throw new RemoteHostDisconnectedError("This remote host connection is closed.", false);
    const after = options.after ?? "latest";
    if (after !== "latest" && (!Number.isSafeInteger(after) || after < 0)) throw new Error("Remote event cursor is invalid.");
    const controller = new AbortController();
    this.eventController = controller;
    let ready!: () => void, rejectReady!: (error: Error) => void;
    const readiness = new Promise<void>((resolve, reject) => { ready = resolve; rejectReady = reject; });
    this.eventReady = readiness; this.rejectEventReady = rejectReady;
    void readiness.catch(() => undefined);
    const fail = () => {
      const error = new RemoteHostDisconnectedError("The remote event connection was interrupted or lost history. Running outcomes may be uncertain; refresh the remote host before continuing.", this.pending.size > 0);
      rejectReady(error);
      if (controller.signal.aborted || this.closing.signal.aborted) return;
      this.eventFailure = error;
      for (const item of this.pending.values()) item.controller.abort();
      controller.abort();
      options.onError?.(error);
    };
    void this.consumeEvents(after, controller, listener, fail, ready).catch(fail).finally(() => {
      if (this.eventController === controller) this.eventController = undefined;
    });
    return () => {
      rejectReady(new RemoteHostDisconnectedError("This remote event subscription was closed before readiness.", false));
      controller.abort();
      if (this.eventController === controller) this.eventController = undefined;
      if (this.eventReady === readiness) { this.eventReady = undefined; this.rejectEventReady = undefined; }
    };
  }
  private async awaitEvents(): Promise<void> {
    if (this.eventReady) await this.eventReady;
    if (this.eventFailure) throw this.eventFailure;
  }
  private async consumeEvents(after: number | "latest", controller: AbortController, listener: (event: RemoteHostEvent) => void,
    fail: () => void, ready: () => void): Promise<void> {
    const response = await this.request(`/v1/events?clientId=${this.clientId}&after=${after}`, { signal: controller.signal });
    if (!response.ok || !response.body) throw new Error("Remote events unavailable.");
    const baseline = after === "latest" ? Number(response.headers.get("x-omni-event-cursor")) : after;
    if (after === "latest" && (!response.headers.has("x-omni-event-cursor") || !Number.isSafeInteger(baseline) || baseline < 0))
      throw new Error("Remote event host did not declare its fresh sequence boundary.");
    this.eventFailure = undefined;
    ready();
    const reader = response.body.getReader(), decoder = new TextDecoder("utf-8", { fatal: true });
    let pending = "", sequence = baseline;
    try {
      while (true) {
        const chunk = await reader.read();
        if (chunk.done) throw new Error("Remote event stream ended.");
        pending += decoder.decode(chunk.value, { stream: true });
        let newline: number;
        while ((newline = pending.indexOf("\n")) >= 0) {
          const line = pending.slice(0, newline); pending = pending.slice(newline + 1);
          if (!line.trim()) continue;
          if (Buffer.byteLength(line) > MAX_EVENT) throw new Error("Remote event exceeds its allowance.");
          const item = record(JSON.parse(line));
          if (!Number.isSafeInteger(item.sequence) || Number(item.sequence) < 0 || typeof item.channel !== "string"
              || item.channel.length > 256 || !Array.isArray(item.args)) throw new Error("Remote event is invalid.");
          if (item.channel === "omni:remote-host:gap") throw new Error("Remote event history has a gap.");
          if (Number(item.sequence) <= sequence) continue;
          sequence = Number(item.sequence);
          const args = decodeRemoteHostValue(item.args) as unknown[];
          if (item.channel === "omni:remote-host:dialog") void this.handleDialog(args[0]).catch(fail);
          else if (item.channel === "omni:remote-host:download") void this.handleDownload(args[0]).catch(fail);
          else listener({ sequence, channel: item.channel, args });
        }
        if (Buffer.byteLength(pending) > MAX_EVENT) throw new Error("Remote event line exceeds its allowance.");
      }
    } finally { await reader.cancel().catch(() => undefined); reader.releaseLock(); }
  }
  async protocol(request: { url: string; method?: string; headers?: Record<string, string> }): Promise<Response> {
    if (typeof request.url !== "string" || request.url.length > 16384 || !/^omni-[a-z0-9-]+:\/\//.test(request.url)
        || request.method !== undefined && !["GET", "HEAD"].includes(request.method)) throw new Error("Remote media request is invalid.");
    try {
      return await this.json("/v1/protocol", { url: request.url, method: request.method ?? "GET", headers: request.headers ?? {} });
    } catch { throw new RemoteHostDisconnectedError("Remote media is disconnected. No local media backend was substituted.", false); }
  }
  private async handleDialog(raw: unknown): Promise<void> {
    const value = record(raw);
    if (value.clientId !== this.clientId) return;
    if (typeof value.dialogId !== "string" || !UUID.test(value.dialogId) || typeof value.requestId !== "string" || !UUID.test(value.requestId))
      throw new Error("Remote dialog identity is invalid.");
    if (this.dialogs.has(value.dialogId)) return;
    this.dialogs.add(value.dialogId);
    if (this.dialogs.size > 4096) this.dialogs.delete(this.dialogs.values().next().value!);
    const call = this.pending.get(value.requestId);
    if (!call) throw new Error("Remote dialog has no active caller.");
    const context: RemoteHostDialogContext = { clientId: this.clientId, dialogId: value.dialogId, requestId: value.requestId,
      channel: call.channel, signal: AbortSignal.any([this.closing.signal, call.controller.signal]) };
    let result: unknown;
    if (!this.fileBridge) {
      // Button index 1 is not necessarily Cancel (it could be Approve).
      if (value.kind === "message") throw new Error("A client-side confirmation dialog is required for this remote operation.");
      result = { canceled: true };
    }
    else if (value.kind === "open") {
      const choice = await this.fileBridge.open(value.options, context);
      if (choice.canceled) result = { canceled: true };
      else result = { canceled: false, uploads: await this.uploadSelections(choice.selections, context) };
    } else if (value.kind === "save") {
      const choice = await this.fileBridge.save(value.options, context);
      if (choice.canceled) result = { canceled: true };
      else {
        const name = safeName(choice.name);
        this.saves.set(value.dialogId, { requestId: value.requestId, name, write: choice.write });
        result = { canceled: false, name };
      }
    } else if (value.kind === "message") result = await this.fileBridge.message(value.options, context);
    else throw new Error("Remote dialog kind is unsupported.");
    context.signal.throwIfAborted();
    const response = await this.json("/v1/dialog/reply", { clientId: this.clientId, dialogId: value.dialogId, result }, context.signal);
    if (!response.ok) { await response.body?.cancel(); throw new Error("Remote dialog reply was not acknowledged."); }
    await response.body?.cancel();
  }
  private async transferJson(path: string, init: RequestInit): Promise<Record<string, unknown>> {
    const response = await this.request(path, init);
    if (!response.ok) { await response.body?.cancel(); throw new Error("Remote file transfer was not acknowledged; nothing was retried."); }
    return record(await readJson(response, 128 * 1024));
  }
  private async uploadSelections(selections: RemoteHostUploadSelection[], context: RemoteHostDialogContext): Promise<string[]> {
    const uploads: string[] = [];
    for (const selection of selections) {
      context.signal.throwIfAborted();
      if (selection.kind === "file") uploads.push((await this.upload(selection, context)).uploadId);
      else {
        const groupId = randomUUID(), rootName = safeName(selection.name);
        const root = await this.transferJson("/v1/upload?" + new URLSearchParams({ clientId: this.clientId, name: rootName, rootName, groupId, kind: "directory" }),
          { method: "POST", body: new Uint8Array(), headers: { "content-length": "0" }, signal: context.signal });
        let files = 0, bytes = 0;
        for await (const file of selection.files) {
          await this.upload(file, context, { groupId, rootName, relativePath: relativePath(file.relativePath) });
          files++; bytes += file.bytes;
          if (!Number.isSafeInteger(bytes)) throw new Error("Selected folder byte count is too large.");
        }
        const completed = await this.transferJson("/v1/upload/complete", { method: "POST", headers: { "content-type": "application/json" },
          body: JSON.stringify({ clientId: this.clientId, groupId, files, bytes }), signal: context.signal });
        if (completed.uploadId !== root.uploadId || typeof completed.uploadId !== "string" || !UUID.test(completed.uploadId)) throw new Error("Remote folder receipt changed.");
        uploads.push(completed.uploadId);
      }
    }
    return uploads;
  }
  private async upload(file: RemoteHostUploadFile, context: RemoteHostDialogContext,
    directory?: { groupId: string; rootName: string; relativePath: string }): Promise<{ uploadId: string }> {
    const name = safeName(file.name), bytes = byteCount(file.bytes), hash = createHash("sha256");
    if (directory && directory.relativePath.split("/").at(-1) !== name) throw new Error("Selected folder filename and path differ.");
    context.signal.throwIfAborted();
    const source = await file.open(), reader = source.getReader();
    let count = 0, complete = false;
    const body = new ReadableStream<Uint8Array>({
      pull: async controller => {
        try {
          context.signal.throwIfAborted();
          const item = await reader.read();
          if (item.done) {
            if (count !== bytes) throw new Error("Selected file changed size while streaming.");
            complete = true; reader.releaseLock(); controller.close(); return;
          }
          count += item.value.byteLength;
          if (count > bytes) throw new Error("Selected file grew while streaming.");
          hash.update(item.value); controller.enqueue(item.value);
        } catch (error) { await reader.cancel().catch(() => undefined); controller.error(error); }
      },
      cancel: async reason => { await reader.cancel(reason).catch(() => undefined); },
    });
    try {
      const query = new URLSearchParams({ clientId: this.clientId, name, ...(directory ?? {}) });
      const receipt = await this.transferJson("/v1/upload?" + query, { method: "POST", body,
        headers: { "content-type": "application/octet-stream", "content-length": String(bytes) }, signal: context.signal,
        ...{ duplex: "half" } } as RequestInit);
      if (!complete || receipt.bytes !== count || receipt.sha256 !== hash.digest("hex") || typeof receipt.uploadId !== "string" || !UUID.test(receipt.uploadId))
        throw new Error("Remote upload size or checksum was not confirmed.");
      return { uploadId: receipt.uploadId };
    } finally { if (!complete) await reader.cancel().catch(() => undefined); }
  }
  private handleDownload(raw: unknown): Promise<void> {
    const value = record(raw);
    if (value.clientId !== this.clientId) return Promise.resolve();
    const dialogId = String(value.dialogId), requestId = String(value.requestId), downloadId = String(value.downloadId);
    const name = safeName(value.name), bytes = byteCount(value.bytes);
    if (!UUID.test(dialogId) || !UUID.test(requestId) || !UUID.test(downloadId) || typeof value.sha256 !== "string" || !SHA256.test(value.sha256))
      throw new Error("Remote download identity is invalid.");
    const metadata: RemoteHostDownload = { clientId: this.clientId, dialogId, requestId, downloadId, name, bytes, sha256: value.sha256 };
    const identity = JSON.stringify(metadata), prior = this.downloads.get(downloadId);
    if (prior) {
      if (prior.identity !== identity) throw new Error("Remote download identity changed across event/reply receipts.");
      return prior.work;
    }
    const work = this.performDownload(metadata);
    this.downloads.set(downloadId, { identity, requestId, work });
    void work.catch(() => undefined);
    return work;
  }
  private async performDownload(value: RemoteHostDownload): Promise<void> {
    const { dialogId, requestId, downloadId, bytes } = value;
    const pending = this.saves.get(dialogId);
    if (!pending || pending.requestId !== requestId || value.name !== pending.name) throw new Error("Remote download has no exact chosen save destination.");
    this.saves.delete(dialogId);
    const response = await this.request(`/v1/download?id=${downloadId}&clientId=${this.clientId}`);
    if (!response.ok || !response.body) { await response.body?.cancel(); throw new Error("Remote exported file could not be downloaded."); }
    const reader = response.body.getReader(), hash = createHash("sha256");
    let count = 0, complete = false;
    const body = new ReadableStream<Uint8Array>({
      pull: async controller => {
        try {
          const item = await reader.read();
          if (item.done) {
            if (count !== bytes || hash.digest("hex") !== value.sha256) throw new Error("Remote download size or checksum changed.");
            complete = true; reader.releaseLock(); controller.close(); return;
          }
          count += item.value.byteLength;
          if (count > bytes) throw new Error("Remote download exceeded its declared size.");
          hash.update(item.value); controller.enqueue(item.value);
        } catch (error) { await reader.cancel().catch(() => undefined); controller.error(error); }
      },
      cancel: async reason => { await reader.cancel(reason).catch(() => undefined); },
    });
    try {
      await pending.write(new Response(body, { headers: { "content-type": response.headers.get("content-type") ?? "application/octet-stream",
        "content-length": String(bytes) } }), value);
      if (!complete) throw new Error("Local writer did not consume and verify the complete exported file.");
    } finally { if (!complete) await reader.cancel().catch(() => undefined); }
  }
  close(): void {
    this.closing.abort();
    this.rejectEventReady?.(new RemoteHostDisconnectedError("This remote host connection was closed before readiness.", false));
    this.eventController?.abort();
    for (const item of this.pending.values()) item.controller.abort();
    this.pending.clear(); this.saves.clear(); this.downloads.clear();
  }
}
