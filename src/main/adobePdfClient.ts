import { Readable } from "node:stream";
import type { AdobePageRange, AdobePdfOperation } from "../shared/adobeDocuments";

const JSON_BYTES = 16 * 1024 * 1024;
const ID = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/;
const ASSET = /^urn:aaid:AS:[A-Za-z0-9-]+:[A-Za-z0-9-]+$/;
const API = { us: "https://pdf-services-ue1.adobe.io", eu: "https://pdf-services-ew1.adobe.io" } as const;
const STORAGE = {
  us: "dcplatformstorageservice-prod-us-east-1.s3-accelerate.amazonaws.com",
  eu: "dcplatformstorageservice-prod-eu-west-1.s3.amazonaws.com"
} as const;

export interface AdobePdfClientOptions {
  region: "us" | "eu";
  clientId: string;
  clientSecret: string;
  timeoutMs: number;
  fetch?: typeof fetch;
  signal: AbortSignal;
  /** Exact host-owned action/profile/credential authority, before and after I/O. */
  assertCurrent(): Promise<void>;
  admit(bytes: number, purpose: string): Promise<void>;
}
export interface AdobePdfAsset { id: string; bytes: number; mediaType: string; role: "document" | "content" | "resources" }
export type AdobePdfStatus = { state: "in-progress" } |
  { state: "failed"; failure: { message: string; status?: number; code?: string } } |
  { state: "ready"; assets: AdobePdfAsset[]; metadata?: Record<string, unknown> };

export class AdobePdfHttpError extends Error {
  constructor(message: string, readonly status?: number) { super(message); this.name = "AdobePdfHttpError"; }
}

function object(value: unknown, label: string): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error(`Adobe ${label} must be an object.`);
  return value as Record<string, unknown>;
}
function fields(value: Record<string, unknown>, allowed: readonly string[]): void {
  if (Object.keys(value).some(key => !allowed.includes(key))) throw new Error("Adobe operation has unsupported fields; arbitrary URLs, credentials and callback endpoints are not accepted.");
}
function bool(value: unknown, label: string): boolean | undefined {
  if (value === undefined) return undefined;
  if (typeof value !== "boolean") throw new Error(`Invalid Adobe ${label}.`); return value;
}
function strings<T extends string>(value: unknown, allowed: readonly T[], label: string): T[] | undefined {
  if (value === undefined) return undefined;
  if (!Array.isArray(value) || !value.length || value.some(item => typeof item !== "string" || !allowed.includes(item as T)) || new Set(value).size !== value.length)
    throw new Error(`Invalid Adobe ${label}.`);
  return [...value] as T[];
}
function docId(value: unknown): string {
  if (typeof value !== "string" || !ID.test(value)) throw new Error("Invalid retained Adobe document id."); return value;
}
function ranges(value: unknown): AdobePageRange[] {
  if (!Array.isArray(value) || !value.length) throw new Error("Adobe page ranges must not be empty.");
  return value.map(raw => {
    const item = object(raw, "page range"); fields(item, ["start", "end"]);
    if (!Number.isSafeInteger(item.start) || !Number.isSafeInteger(item.end) || Number(item.start) < 1 || Number(item.end) < Number(item.start))
      throw new Error("Adobe page ranges use inclusive positive one-based start/end pages.");
    return { start: Number(item.start), end: Number(item.end) };
  });
}

/** Closed schemas deliberately exclude provider callbacks/external-storage URLs. */
export function checkedAdobePdfOperation(value: unknown): AdobePdfOperation {
  const raw = object(value, "operation");
  if (raw.kind === "combine") {
    fields(raw, ["kind", "documents"]);
    if (!Array.isArray(raw.documents) || !raw.documents.length) throw new Error("Choose at least one document/range for the ordered PDF assembly.");
    return { kind: raw.kind, documents: raw.documents.map(part => {
      const row = object(part, "assembly part"); fields(row, ["documentId", "ranges"]);
      return { documentId: docId(row.documentId), ...(row.ranges !== undefined ? { ranges: ranges(row.ranges) } : {}) };
    }) };
  }
  const documentId = docId(raw.documentId);
  switch (raw.kind) {
    case "inspect": {
      fields(raw, ["kind", "documentId", "pageLevel"]); const pageLevel = bool(raw.pageLevel, "page-level option");
      return { kind: raw.kind, documentId, ...(pageLevel !== undefined ? { pageLevel } : {}) };
    }
    case "extract": {
      fields(raw, ["kind", "documentId", "elements", "renditions", "includeStyling", "getCharBounds", "tableFormat"]);
      const elements = strings(raw.elements, ["text", "tables"] as const, "extraction elements");
      const renditions = strings(raw.renditions, ["tables", "figures"] as const, "extraction renditions");
      const includeStyling = bool(raw.includeStyling, "styling option"), getCharBounds = bool(raw.getCharBounds, "character-bound option");
      if (raw.tableFormat !== undefined && raw.tableFormat !== "csv" && raw.tableFormat !== "xlsx") throw new Error("Choose csv or xlsx for Adobe table extraction.");
      return { kind: raw.kind, documentId, ...(elements ? { elements } : {}), ...(renditions ? { renditions } : {}),
        ...(includeStyling !== undefined ? { includeStyling } : {}), ...(getCharBounds !== undefined ? { getCharBounds } : {}),
        ...(raw.tableFormat !== undefined ? { tableFormat: raw.tableFormat as "csv" | "xlsx" } : {}) };
    }
    case "export":
      fields(raw, ["kind", "documentId", "targetFormat"]);
      if (typeof raw.targetFormat !== "string" || !["doc", "docx", "pptx", "xlsx", "rtf"].includes(raw.targetFormat)) throw new Error("Unsupported Adobe PDF export format.");
      return { kind: raw.kind, documentId, targetFormat: raw.targetFormat as Extract<AdobePdfOperation, { kind: "export" }>["targetFormat"] };
    case "pages":
      fields(raw, ["kind", "documentId", "actions"]);
      if (!Array.isArray(raw.actions) || !raw.actions.length) throw new Error("Choose at least one PDF page edit.");
      return { kind: raw.kind, documentId, actions: raw.actions.map(part => {
        const row = object(part, "page edit");
        if (row.kind === "delete") { fields(row, ["kind", "ranges"]); return { kind: row.kind, ranges: ranges(row.ranges) }; }
        fields(row, ["kind", "angle", "ranges"]);
        if (row.kind !== "rotate" || ![90, 180, 270].includes(Number(row.angle)) || typeof row.angle !== "number") throw new Error("Adobe rotation uses 90, 180 or 270 degrees.");
        return { kind: row.kind, angle: row.angle as 90 | 180 | 270, ranges: ranges(row.ranges) };
      }) };
    case "fill-form": {
      fields(raw, ["kind", "documentId", "fields"]); const form = object(raw.fields, "form data");
      const serialized = JSON.stringify(form);
      if (Buffer.byteLength(serialized) > JSON_BYTES || serialized.includes("\u0000")) throw new Error("Adobe form data exceeds the admitted JSON envelope.");
      return { kind: raw.kind, documentId, fields: JSON.parse(serialized) as Record<string, unknown> };
    }
    default: throw new Error("Unsupported Adobe document operation.");
  }
}

export function adobePdfDocumentIds(operation: AdobePdfOperation): string[] {
  return operation.kind === "combine" ? [...new Set(operation.documents.map(part => part.documentId))] : [operation.documentId];
}
export function adobePdfRequest(operation: AdobePdfOperation, assets: ReadonlyMap<string, string>): { endpoint: string; body: Record<string, unknown> } {
  const asset = (id: string): string => { const value = assets.get(id); if (!value || !ASSET.test(value)) throw new Error("Adobe input upload is not bound to this retained document."); return value; };
  if (operation.kind === "combine") return { endpoint: "combinepdf", body: { assets: operation.documents.map(part => ({ assetID: asset(part.documentId), ...(part.ranges ? { pageRanges: part.ranges } : {}) })) } };
  const assetID = asset(operation.documentId);
  switch (operation.kind) {
    case "inspect": return { endpoint: "pdfproperties", body: { assetID, pageLevel: operation.pageLevel ?? false } };
    case "extract": return { endpoint: "extractpdf", body: { assetID, elementsToExtract: operation.elements ?? ["text"],
      ...(operation.renditions ? { renditionsToExtract: operation.renditions } : {}),
      ...(operation.includeStyling !== undefined ? { includeStyling: operation.includeStyling } : {}),
      ...(operation.getCharBounds !== undefined ? { getCharBounds: operation.getCharBounds } : {}),
      ...(operation.tableFormat ? { tableOutputFormat: operation.tableFormat } : {}) } };
    case "export": return { endpoint: "exportpdf", body: { assetID, targetFormat: operation.targetFormat } };
    case "pages": return { endpoint: "pagemanipulation", body: { assetID, pageActions: operation.actions.map(part => part.kind === "rotate"
      ? { rotate: { angle: part.angle, pageRanges: part.ranges } } : { delete: { pageRanges: part.ranges } }) } };
    case "fill-form": return { endpoint: "setformdata", body: { assetID, jsonFormFieldsData: operation.fields } };
  }
}

/** Fixed official REST endpoints; signed storage URLs never receive Adobe credentials. */
export class AdobePdfClient {
  private token?: string;
  constructor(private readonly options: AdobePdfClientOptions) {}
  private async guard(): Promise<void> { this.options.signal.throwIfAborted(); await this.options.assertCurrent(); this.options.signal.throwIfAborted(); }
  private storageUrl(value: unknown): string {
    if (typeof value !== "string") throw new Error("Adobe did not return a signed storage URI.");
    const url = new URL(value);
    if (url.protocol !== "https:" || url.hostname !== STORAGE[this.options.region] || url.port || url.username || url.password || url.hash)
      throw new Error("Adobe returned an unreviewed storage host; no credentials or document bytes were forwarded.");
    return url.href;
  }
  checkedStatusUrl(value: unknown, endpoint: string): string {
    if (typeof value !== "string") throw new Error("Adobe did not return the submitted job status URI.");
    const url = new URL(value);
    if (url.origin !== API[this.options.region] || url.search || url.hash || url.username || url.password ||
      !new RegExp(`^/operation/${endpoint}/[A-Za-z0-9._-]+/status$`).test(url.pathname))
      throw new Error("Adobe returned an unexpected status destination; its credentials were not forwarded.");
    return url.href;
  }
  private async request(url: string, init: RequestInit, authenticated: boolean): Promise<Response> {
    await this.guard();
    const timeout = AbortSignal.timeout(this.options.timeoutMs), signal = AbortSignal.any([this.options.signal, timeout]);
    let response: Response;
    try {
      response = await (this.options.fetch ?? fetch)(url, { ...init, redirect: "manual", credentials: "omit", signal,
        headers: { ...Object.fromEntries(new Headers(init.headers).entries()),
          ...(authenticated ? { Authorization: `Bearer ${await this.accessToken()}`, "x-api-key": this.options.clientId } : {}) } });
    } catch (error) {
      this.options.signal.throwIfAborted();
      throw new AdobePdfHttpError(timeout.aborted ? "Adobe request timed out; no automatic retry was made." : "Adobe request failed before a response was received; no automatic retry was made.");
    }
    try { await this.guard(); } catch (error) { await response.body?.cancel().catch(() => undefined); throw error; }
    if (!response.ok) {
      await response.body?.cancel().catch(() => undefined);
      throw new AdobePdfHttpError(response.status >= 300 && response.status < 400
        ? "Adobe redirected the request; credentials and document bytes were not forwarded."
        : `Adobe returned HTTP ${response.status}; no automatic retry was made.`, response.status);
    }
    return response;
  }
  private async json(response: Response, privateToken = false): Promise<Record<string, unknown>> {
    if (!response.body) throw new Error("Adobe returned no JSON body.");
    const pieces: Uint8Array[] = []; let bytes = 0; const reader = response.body.getReader();
    const aborted = (): void => { void reader.cancel(this.options.signal.reason).catch(() => undefined); };
    this.options.signal.addEventListener("abort", aborted, { once: true });
    try {
      for (;;) {
        await this.guard(); const part = await reader.read(); if (part.done) break;
        bytes += part.value.byteLength; if (bytes > (privateToken ? 64 * 1024 : JSON_BYTES)) throw new Error("Adobe JSON response exceeds the bounded metadata envelope.");
        await this.options.admit(bytes * 8 + 65536, "Adobe document response metadata"); pieces.push(part.value);
      }
      await this.guard();
      const raw = new TextDecoder("utf-8", { fatal: true }).decode(Buffer.concat(pieces));
      if (!privateToken) for (const secret of [this.options.clientId, this.options.clientSecret, this.token]) if (secret && raw.includes(secret)) throw new Error("Adobe reflected a private credential; the response was withheld.");
      return object(JSON.parse(raw), "response");
    } finally { this.options.signal.removeEventListener("abort", aborted); await reader.cancel().catch(() => undefined); reader.releaseLock(); }
  }
  private async accessToken(): Promise<string> {
    if (this.token) return this.token;
    const body = new URLSearchParams({ client_id: this.options.clientId, client_secret: this.options.clientSecret });
    const response = await this.request(`${API[this.options.region]}/token`, { method: "POST", headers: { "Content-Type": "application/x-www-form-urlencoded" }, body }, false);
    // Token JSON is private by definition. It is not passed through document JSON retention.
    const row = await this.json(response, true);
    if (typeof row.access_token !== "string" || !row.access_token || row.access_token.length > 64000 || /[\r\n\0]/.test(row.access_token) || row.token_type !== "Bearer")
      throw new Error("Adobe returned an invalid bearer token.");
    this.token = row.access_token; return this.token;
  }
  async upload(bytes: number, content: AsyncIterable<Uint8Array>): Promise<string> {
    const metadata = await this.json(await this.request(`${API[this.options.region]}/assets`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ mediaType: "application/pdf" })
    }, true));
    if (typeof metadata.assetID !== "string" || !ASSET.test(metadata.assetID)) throw new Error("Adobe returned an invalid source asset id.");
    const url = this.storageUrl(metadata.uploadUri);
    const body = Readable.from(content);
    try {
      const response = await this.request(url, { method: "PUT", headers: { "Content-Type": "application/pdf", "Content-Length": String(bytes) }, body: body as unknown as BodyInit,
        duplex: "half" } as RequestInit, false);
      await response.body?.cancel(); await this.guard(); return metadata.assetID;
    } finally { body.destroy(); }
  }
  async submit(endpoint: string, body: Record<string, unknown>): Promise<string> {
    if (!["pdfproperties", "extractpdf", "exportpdf", "pagemanipulation", "combinepdf", "setformdata"].includes(endpoint)) throw new Error("Unsupported Adobe REST operation.");
    const response = await this.request(`${API[this.options.region]}/operation/${endpoint}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
    }, true);
    try { if (response.status !== 201) throw new Error("Adobe did not acknowledge creation of a job."); return this.checkedStatusUrl(response.headers.get("location"), endpoint); }
    finally { await response.body?.cancel().catch(() => undefined); }
  }
  async status(location: string, endpoint: string): Promise<AdobePdfStatus> {
    const row = await this.json(await this.request(this.checkedStatusUrl(location, endpoint), { method: "GET" }, true));
    if (row.status === "in progress") return { state: "in-progress" };
    if (row.status === "failed") {
      const error = object(row.error ?? {}, "failure");
      return { state: "failed", failure: { message: "Adobe reported that the document operation failed.",
        ...(typeof error.status === "number" && Number.isSafeInteger(error.status) ? { status: error.status } : {}),
        ...(typeof error.code === "string" && /^[A-Z0-9_]{1,128}$/.test(error.code) ? { code: error.code } : {}) } };
    }
    if (row.status !== "done") throw new Error("Adobe returned an unknown job state.");
    if (endpoint === "pdfproperties") return { state: "ready", assets: [], metadata: object(row.metadata, "PDF properties") };
    const assets: AdobePdfAsset[] = [];
    for (const [name, role] of [["asset", "document"], ["content", "content"], ["resource", "resources"]] as const) {
      if (row[name] === undefined) continue;
      const item = object(row[name], "result asset"), metadata = object(item.metadata, "result asset metadata");
      if (typeof item.assetID !== "string" || !ASSET.test(item.assetID) || !Number.isSafeInteger(metadata.size) || Number(metadata.size) < 1 || typeof metadata.type !== "string" || !/^[a-z0-9.+-]+\/[a-z0-9.+-]+$/i.test(metadata.type))
        throw new Error("Adobe result asset has no exact identity, size or media type.");
      if (item.downloadUri !== undefined) this.storageUrl(item.downloadUri);
      assets.push({ id: item.assetID, bytes: Number(metadata.size), mediaType: metadata.type, role });
    }
    if (!assets.length) throw new Error("Adobe completed a document operation without a supported output asset.");
    return { state: "ready", assets };
  }
  async download(asset: AdobePdfAsset): Promise<Response> {
    if (!ASSET.test(asset.id)) throw new Error("Invalid Adobe output asset.");
    const row = await this.json(await this.request(`${API[this.options.region]}/assets/${encodeURIComponent(asset.id)}`, { method: "GET" }, true));
    if (row.size !== asset.bytes || row.type !== asset.mediaType) throw new Error("Adobe output asset metadata changed before collection.");
    return this.request(this.storageUrl(row.downloadUri), { method: "GET" }, false);
  }
}
