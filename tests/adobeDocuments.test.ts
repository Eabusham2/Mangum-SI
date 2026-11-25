import { createHash } from "node:crypto";
import { mkdtemp, mkdir, readFile, realpath, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AdobeDocumentService, type AdobeDocumentExecutionContext } from "../src/main/adobeDocumentService";
import { AdobePdfClient, adobePdfRequest, checkedAdobePdfOperation } from "../src/main/adobePdfClient";
import { SecureSecretStore } from "../src/main/secureSecretStore";
import { sqliteFilename } from "../src/main/sqliteFilename";
import { adobeRequiredToolIds, type AdobeDocumentConnectionSave, type AdobeDocumentJob, type AdobeRetainedDocument } from "../src/shared/adobeDocuments";

const roots: string[] = [], services: AdobeDocumentService[] = [];
afterEach(async () => { for (const service of services.splice(0)) await service.close(); for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const pdf = Buffer.from("%PDF-1.7\nSynthetic inert source PDF, not a real Adobe response.\n%%EOF\n");
const output = Buffer.from("%PDF-1.7\nSynthetic inert transformed PDF.\n%%EOF\n");
const sha = (bytes: Uint8Array) => createHash("sha256").update(bytes).digest("hex");
const credentials = { clientId: "synthetic-adobe-client-id", clientSecret: "synthetic-adobe-client-secret" };
const token = "synthetic-adobe-access-token";
const sourceAsset = "urn:aaid:AS:UE1:11111111-1111-1111-1111-111111111111", resultAsset = "urn:aaid:AS:UE1:22222222-2222-2222-2222-222222222222";
const api = "https://pdf-services-ue1.adobe.io", storage = "https://dcplatformstorageservice-prod-us-east-1.s3-accelerate.amazonaws.com";
const json = (value: unknown, options: ResponseInit = {}) => new Response(JSON.stringify(value), { ...options, headers: { "Content-Type": "application/json", ...options.headers } });
const context = (): AdobeDocumentExecutionContext => ({ policyRevision: "fixture-policy-1", assertCurrent: vi.fn(async () => undefined) });
const save = (): AdobeDocumentConnectionSave => ({ id: "pdf-service", expectedRevision: 0, label: "Synthetic PDF fixture", provider: "adobe-pdf-services", region: "us", enabled: true,
  cloudProcessingAccepted: true, retainedResultsAccepted: true, credentials });
function mockAdobe() {
  let lostSubmitAck = false, failed = false, reflected = false, rejectSubmit = false;
  const uploaded: Buffer[] = [], posted: Array<{ endpoint: string; body: unknown }> = [];
  const fetcher = vi.fn(async (input: string | URL | Request, init?: RequestInit): Promise<Response> => {
    const url = String(input), headers = new Headers(init?.headers);
    expect(init).toMatchObject({ redirect: "manual", credentials: "omit" });
    if (url.startsWith(storage)) {
      expect(headers.has("Authorization")).toBe(false); expect(headers.has("x-api-key")).toBe(false);
      if (init?.method === "PUT") { const pieces: Uint8Array[] = []; for await (const piece of init.body as unknown as AsyncIterable<Uint8Array>) pieces.push(piece); uploaded.push(Buffer.concat(pieces)); return new Response(null); }
      return new Response(Uint8Array.from(output).buffer, { headers: { "Content-Type": "application/pdf" } });
    }
    if (url === `${api}/token`) { expect(headers.has("Authorization")).toBe(false); expect(String(init?.body)).toContain("client_secret="); return json({ access_token: token, token_type: "Bearer", expires_in: 86399 }); }
    expect(headers.get("Authorization")).toBe(`Bearer ${token}`); expect(headers.get("x-api-key")).toBe(credentials.clientId);
    if (url === `${api}/assets`) return json({ assetID: sourceAsset, uploadUri: `${storage}/input?X-Amz-Signature=synthetic-private-signed-url` });
    if (url.startsWith(`${api}/assets/`)) return json({ downloadUri: `${storage}/output?X-Amz-Signature=synthetic-private-signed-url`, size: output.length, type: "application/pdf" });
    if (init?.method === "POST" && url.startsWith(`${api}/operation/`)) {
      const endpoint = url.slice(`${api}/operation/`.length); posted.push({ endpoint, body: JSON.parse(String(init.body)) });
      if (lostSubmitAck) throw new Error("Synthetic lost acknowledgement after remote receipt");
      if (rejectSubmit) return json({}, { status: 400 });
      return new Response(null, { status: 201, headers: { location: `${api}/operation/${endpoint}/synthetic-job/status` } });
    }
    if (url.endsWith("/status")) {
      if (reflected) return json({ status: "done", metadata: { reflectedSecret: credentials.clientSecret } });
      if (failed) return json({ status: "failed", error: { status: 400, code: "CORRUPT_DOCUMENT", message: "This is deliberately not retained verbatim." } });
      if (url.includes("/pdfproperties/")) return json({ status: "done", metadata: { document: { page_count: 2, pdf_version: "1.7" } } });
      return json({ status: "done", asset: { assetID: resultAsset, metadata: { type: "application/pdf", size: output.length }, downloadUri: `${storage}/output?X-Amz-Signature=synthetic-private-signed-url` } });
    }
    throw new Error(`Unexpected inert Adobe fixture route: ${url}`);
  });
  return { fetcher, uploaded, posted, loseSubmitAck: () => { lostSubmitAck = true; }, fail: () => { failed = true; }, reflect: () => { reflected = true; }, rejectSubmit: () => { rejectSubmit = true; } };
}
async function fixture(options: Partial<ConstructorParameters<typeof AdobeDocumentService>[2]> = {}) {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-adobe-contract-"))); roots.push(root);
  const brain = join(root, "brain"), database = join(root, "device", "adobe.sqlite3"), source = join(root, "source.pdf"); await mkdir(brain); await writeFile(source, pdf);
  const mock = mockAdobe(), secrets = new SecureSecretStore(join(root, "device", "secrets.json"), { available: () => false, encrypt: value => Buffer.from(value), decrypt: value => value.toString() });
  const dependencies = { brainRoot: async (brainId: string) => { if (brainId !== "brain") throw new Error("Wrong fixture owner"); return brain; }, admit: vi.fn(async () => undefined),
    reserveWrite: vi.fn(async () => undefined), fetch: mock.fetcher as typeof fetch, ...options };
  const service = new AdobeDocumentService(database, secrets, dependencies); services.push(service); await service.initialize();
  return { root, brain, database, source, mock, secrets, service, dependencies };
}
const execute = (service: AdobeDocumentService, action: string, args: Record<string, unknown>, requestId: string, ctx = context(), signal = new AbortController().signal) => service.execute("brain", action, args, requestId, signal, ctx);
async function imported(f: Awaited<ReturnType<typeof fixture>>): Promise<AdobeRetainedDocument> { return execute(f.service, "import", { path: f.source, expectedSha256: sha(pdf) }, "import-source") as Promise<AdobeRetainedDocument>; }

describe("Adobe document adapter — inert official-protocol contracts, not live accounts or Photoshop", () => {
  it("has no active default, reports its real cloud-only capabilities, and keeps secrets outside retained results", async () => {
    const f = await fixture(); expect(await f.service.listConnections()).toEqual([]);
    expect(await execute(f.service, "connections", {}, "capabilities")).toMatchObject({ desktopApplicationControl: false, originalDocumentsModified: false, connections: [] });
    await expect(f.service.saveConnection({ ...save(), cloudProcessingAccepted: false } as never)).rejects.toThrow(/cloud processing/);
    const connection = await f.service.saveConnection(save()); expect(connection.credentialConfigured).toBe(true); expect(connection.credentialPersistence).toBe("session");
    expect(JSON.stringify([connection, await f.service.listConnections()])).not.toContain(credentials.clientSecret);
    expect((await readFile(f.database)).includes(Buffer.from(credentials.clientSecret))).toBe(false); expect(f.mock.fetcher).not.toHaveBeenCalled();
    expect(adobeRequiredToolIds("import")).toEqual(["adobe.document", "system.files"]); expect(adobeRequiredToolIds("submit")).toEqual(["adobe.document", "web.fetch"]);
  });
  it("retains complete imported bytes, pages them by exact hash, and exports only a new copy without overwriting", async () => {
    const f = await fixture(), document = await imported(f); expect(document).toMatchObject({ brainId: "brain", sha256: sha(pdf), bytes: pdf.length, mediaType: "application/pdf", authority: "historical-not-live" });
    expect(await readFile(join(f.brain, ...document.relativePath.split("/")))).toEqual(pdf);
    const first = await execute(f.service, "read", { documentId: document.id, bytes: 12 }, "read-page") as { content: string; sha256: string; nextOffset: number };
    expect(Buffer.from(first.content, "base64")).toEqual(pdf.subarray(0, 12)); expect(first.sha256).toBe(sha(pdf.subarray(0, 12))); expect(first.nextOffset).toBe(12);
    const target = join(f.root, "export.pdf"); expect(await execute(f.service, "export-file", { documentId: document.id, path: target }, "export-copy")).toMatchObject({ originalModified: false, overwritten: false, sha256: document.sha256 });
    await expect(execute(f.service, "export-file", { documentId: document.id, path: target }, "export-existing")).rejects.toThrow();
    expect(await readFile(target)).toEqual(pdf); expect(await readFile(f.source)).toEqual(pdf); expect(f.mock.fetcher).not.toHaveBeenCalled();
  });
  it("submits the actual page-edit endpoint, retains known job identity, and collects a complete new artifact once", async () => {
    const f = await fixture(); await f.service.saveConnection(save()); const document = await imported(f), ctx = context();
    const job = await execute(f.service, "submit", { connectionId: "pdf-service", expectedRevision: 1,
      operation: { kind: "pages", documentId: document.id, actions: [{ kind: "rotate", angle: 90, ranges: [{ start: 1, end: 2 }] }] } }, "rotate-request", ctx) as AdobeDocumentJob;
    expect(job.state).toBe("submitted"); expect(f.mock.uploaded).toEqual([pdf]);
    expect(f.mock.posted).toEqual([{ endpoint: "pagemanipulation", body: { assetID: sourceAsset, pageActions: [{ rotate: { angle: 90, pageRanges: [{ start: 1, end: 2 }] } }] } }]);
    const ready = await execute(f.service, "status", { jobId: job.id }, "poll-request", ctx) as AdobeDocumentJob; expect(ready.state).toBe("ready");
    const complete = await execute(f.service, "collect", { jobId: job.id }, "collect-request", ctx) as AdobeDocumentJob;
    expect(complete.state).toBe("complete"); expect(complete.documents).toHaveLength(1); const result = complete.documents[0]!;
    expect(result.origin).toMatchObject({ kind: "adobe-pdf-services", operation: "pages", jobId: job.id, parents: [document.id] });
    expect(await readFile(join(f.brain, ...result.relativePath.split("/")))).toEqual(output); const count = f.mock.fetcher.mock.calls.length;
    expect((await execute(f.service, "collect", { jobId: job.id }, "collect-retry") as AdobeDocumentJob).documents).toEqual(complete.documents); expect(f.mock.fetcher).toHaveBeenCalledTimes(count);
    const mirror = await readFile(join(f.brain, "adobe", "jobs", `${job.id}.json`), "utf8");
    for (const secret of [credentials.clientId, credentials.clientSecret, token, "X-Amz-Signature", "/token", "/status"]) expect(mirror).not.toContain(secret);
    expect(JSON.parse(mirror).state).toBe("complete"); expect(ctx.assertCurrent).toHaveBeenCalled(); expect(f.mock.posted).toHaveLength(1);
  });
  it("preserves unknown remote effects across restart and never repeats the POST on the same request", async () => {
    const f = await fixture(); await f.service.saveConnection(save()); const document = await imported(f), args = { connectionId: "pdf-service", expectedRevision: 1, operation: { kind: "export", documentId: document.id, targetFormat: "docx" } };
    f.mock.loseSubmitAck(); await expect(execute(f.service, "submit", args, "lost-ack")).rejects.toMatchObject({ output: { state: "outcome-unknown", cloudWorkMayContinue: true, automaticRetry: false } });
    const count = f.mock.fetcher.mock.calls.length, resumed = new AdobeDocumentService(f.database, f.secrets, f.dependencies); services.push(resumed); await resumed.initialize();
    expect(await execute(resumed, "submit", args, "lost-ack")).toMatchObject({ state: "outcome-unknown", cloudWorkMayContinue: true }); expect(f.mock.fetcher).toHaveBeenCalledTimes(count); expect(f.mock.posted).toHaveLength(1);
    await expect(execute(resumed, "submit", { ...args, operation: { ...args.operation, targetFormat: "pptx" } }, "lost-ack")).rejects.toThrow(/different/); expect(f.mock.posted).toHaveLength(1);
  });
  it("projects an aborted unacknowledged intent as unknown on later reads without rewriting evidence or contacting Adobe", async () => {
    const f = await fixture(); await f.service.saveConnection(save()); const document = await imported(f), controller = new AbortController();
    const interrupted = new AdobeDocumentService(f.database, f.secrets, { ...f.dependencies,
      admit: async () => { controller.signal.throwIfAborted(); },
      fetch: (async (url, init) => {
        const response = await f.mock.fetcher(url, init);
        if (init?.method === "POST" && String(url).startsWith(`${api}/operation/`)) { controller.abort(new Error("Synthetic Stop after provider receipt")); throw controller.signal.reason; }
        return response;
      }) as typeof fetch });
    services.push(interrupted); await interrupted.initialize();
    await expect(execute(interrupted, "submit", { connectionId: "pdf-service", expectedRevision: 1, operation: { kind: "inspect", documentId: document.id } }, "stopped-submit", context(), controller.signal))
      .rejects.toMatchObject({ output: { state: "outcome-unknown", cloudWorkMayContinue: true, automaticRetry: false } });
    const stored = () => { const db = new DatabaseSync(sqliteFilename(f.database)); try { return String(db.prepare("SELECT body FROM adobe_jobs WHERE brain_id=? AND request_id=?").get("brain", "stopped-submit")?.body); } finally { db.close(); } };
    const original = stored(), raw = JSON.parse(original) as { visible: AdobeDocumentJob; effectStage: string };
    expect(raw).toMatchObject({ effectStage: "submitting", visible: { state: "preparing", automaticRetry: false } });
    const mirror = join(f.brain, "adobe", "jobs", `${raw.visible.id}.json`), originalMirror = await readFile(mirror, "utf8"), count = f.mock.fetcher.mock.calls.length;
    const resumed = new AdobeDocumentService(f.database, f.secrets, f.dependencies); services.push(resumed); await resumed.initialize();
    const expected = { id: raw.visible.id, state: "outcome-unknown", cloudWorkMayContinue: true, automaticRetry: false, failure: { message: expect.stringContaining("not resubmitted") } };
    expect(await execute(resumed, "job", { jobId: raw.visible.id }, "read-stopped-job")).toMatchObject(expected);
    expect(await execute(resumed, "jobs", {}, "list-stopped-jobs")).toMatchObject({ jobs: [expected] });
    expect(stored()).toBe(original); expect(await readFile(mirror, "utf8")).toBe(originalMirror); expect(f.mock.fetcher).toHaveBeenCalledTimes(count); expect(f.mock.posted).toHaveLength(1);
  });
  it("returns real inspect metadata and provider failures without claiming file edits or successful completion", async () => {
    const f = await fixture(); await f.service.saveConnection(save()); const document = await imported(f);
    const job = await execute(f.service, "submit", { connectionId: "pdf-service", expectedRevision: 1, operation: { kind: "inspect", documentId: document.id, pageLevel: true } }, "inspect") as AdobeDocumentJob;
    expect(await execute(f.service, "status", { jobId: job.id }, "inspect-status")).toMatchObject({ state: "ready", metadata: { document: { page_count: 2 } }, documents: [] });
    expect(await execute(f.service, "collect", { jobId: job.id }, "inspect-collect")).toMatchObject({ state: "complete", documents: [] });
    const failed = await execute(f.service, "submit", { connectionId: "pdf-service", expectedRevision: 1, operation: { kind: "export", documentId: document.id, targetFormat: "docx" } }, "will-fail") as AdobeDocumentJob;
    f.mock.fail(); expect(await execute(f.service, "status", { jobId: failed.id }, "failed-status")).toMatchObject({ state: "failed", failure: { code: "CORRUPT_DOCUMENT", status: 400 }, cloudWorkMayContinue: false });
    await expect(execute(f.service, "collect", { jobId: failed.id }, "failed-collect")).rejects.toThrow(/until ready/);
  });
  it("distinguishes a definitive provider rejection from a lost acknowledgement without automatically retrying either", async () => {
    const f = await fixture(); await f.service.saveConnection(save()); const document = await imported(f); f.mock.rejectSubmit();
    await expect(execute(f.service, "submit", { connectionId: "pdf-service", expectedRevision: 1, operation: { kind: "inspect", documentId: document.id } }, "rejected-submit"))
      .rejects.toMatchObject({ output: { state: "failed", cloudWorkMayContinue: false, automaticRetry: false, failure: { status: 400 } } });
    expect(f.mock.posted).toHaveLength(1);
  });
  it("rejects stale/disabled credentials, arbitrary callback URLs, symbolic files and changed retained bytes before provider I/O", async () => {
    const f = await fixture(); await f.service.saveConnection(save()); const document = await imported(f);
    await expect(execute(f.service, "submit", { connectionId: "pdf-service", expectedRevision: 1, operation: { kind: "extract", documentId: document.id, callback: "https://evil.invalid" } }, "callback")).rejects.toThrow(/unsupported/);
    const link = join(f.root, "symlink.pdf"); await symlink(f.source, link); await expect(execute(f.service, "import", { path: link }, "import-link")).rejects.toThrow(/symbolic/);
    await f.service.saveConnection({ ...save(), expectedRevision: 1, enabled: false, credentials: undefined });
    await expect(execute(f.service, "submit", { connectionId: "pdf-service", expectedRevision: 1, operation: { kind: "inspect", documentId: document.id } }, "stale")).rejects.toThrow(/revision/);
    await expect(execute(f.service, "submit", { connectionId: "pdf-service", expectedRevision: 2, operation: { kind: "inspect", documentId: document.id } }, "disabled")).rejects.toThrow(/disabled/);
    await writeFile(join(f.brain, ...document.relativePath.split("/")), Buffer.alloc(pdf.length, 120));
    await expect(execute(f.service, "read", { documentId: document.id }, "changed-doc")).rejects.toThrow(/checksum/); expect(f.mock.fetcher).not.toHaveBeenCalled();
  });
  it("rechecks owner authority after response headers and blocks credential-bearing response retention", async () => {
    const f = await fixture(); await f.service.saveConnection(save()); const document = await imported(f);
    const ctx = context(); let allowed = true; ctx.assertCurrent = async () => { if (!allowed) throw new Error("Synthetic owner revoked"); };
    const ordinary = f.dependencies.fetch!;
    f.dependencies.fetch = (async (url, init) => { const response = await ordinary(url, init); if (String(url).endsWith("/assets")) allowed = false; return response; }) as typeof fetch;
    // A separate service uses the intentionally changed inert transport.
    const guarded = new AdobeDocumentService(f.database, f.secrets, f.dependencies); services.push(guarded); await guarded.initialize();
    await expect(execute(guarded, "submit", { connectionId: "pdf-service", expectedRevision: 1, operation: { kind: "inspect", documentId: document.id } }, "revoke-headers", ctx)).rejects.toMatchObject({ output: { state: "outcome-unknown" } });
    expect(f.mock.uploaded).toHaveLength(0); expect(f.mock.posted).toHaveLength(0);
    allowed = true; f.dependencies.fetch = ordinary;
    const job = await execute(f.service, "submit", { connectionId: "pdf-service", expectedRevision: 1, operation: { kind: "inspect", documentId: document.id } }, "reflected") as AdobeDocumentJob;
    f.mock.reflect(); await expect(execute(f.service, "status", { jobId: job.id }, "reflect-status")).rejects.toThrow(/private credential/);
    expect(await execute(f.service, "job", { jobId: job.id }, "retained-status")).toMatchObject({ state: "submitted" });
  });
  it("fails closed on unreviewed status/storage origins and never forwards service secrets", async () => {
    const fetcher = vi.fn(async (url: unknown) => String(url).endsWith("/token") ? json({ access_token: token, token_type: "Bearer", expires_in: 10 })
      : json({ assetID: sourceAsset, uploadUri: "https://evil.invalid/upload" }));
    const client = new AdobePdfClient({ region: "us", ...credentials, timeoutMs: 5000, fetch: fetcher as typeof fetch, signal: new AbortController().signal, assertCurrent: async () => undefined, admit: async () => undefined });
    expect(() => client.checkedStatusUrl("https://evil.invalid/operation/pdfproperties/id/status", "pdfproperties")).toThrow(/destination/);
    await expect(client.upload(pdf.length, (async function* () { yield pdf; })())).rejects.toThrow(/storage host/);
    expect(fetcher.mock.calls).toHaveLength(2); expect(fetcher.mock.calls.some(call => String(call[0]).includes("evil.invalid"))).toBe(false);
  });
  it("builds the six supported operations from exact documented operands rather than forwarding arbitrary JSON", () => {
    const assets = new Map([["doc", sourceAsset], ["second", resultAsset]]);
    expect(adobePdfRequest(checkedAdobePdfOperation({ kind: "extract", documentId: "doc", elements: ["text", "tables"], renditions: ["figures"], tableFormat: "csv" }), assets)).toEqual({ endpoint: "extractpdf", body: { assetID: sourceAsset, elementsToExtract: ["text", "tables"], renditionsToExtract: ["figures"], tableOutputFormat: "csv" } });
    expect(adobePdfRequest(checkedAdobePdfOperation({ kind: "fill-form", documentId: "doc", fields: { person: { name: "Synthetic" } } }), assets)).toEqual({ endpoint: "setformdata", body: { assetID: sourceAsset, jsonFormFieldsData: { person: { name: "Synthetic" } } } });
    expect(adobePdfRequest(checkedAdobePdfOperation({ kind: "combine", documents: [{ documentId: "second", ranges: [{ start: 2, end: 2 }] }, { documentId: "doc" }] }), assets)).toEqual({ endpoint: "combinepdf", body: { assets: [{ assetID: resultAsset, pageRanges: [{ start: 2, end: 2 }] }, { assetID: sourceAsset }] } });
    expect(() => checkedAdobePdfOperation({ kind: "pages", documentId: "doc", actions: [{ kind: "delete", ranges: [{ start: 0, end: 1 }] }] })).toThrow(/one-based/);
    expect(() => checkedAdobePdfOperation({ kind: "export", documentId: "doc", targetFormat: "exe" })).toThrow(/format/);
  });
});
