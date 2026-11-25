import { createHash } from "node:crypto";
import { cp, mkdir, mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { mergeAdobeWorkspace, rekeyAdobeWorkspace, safeAdobeWorkspacePath, validateAdobeWorkspace } from "../src/main/adobePortability";
import { adoptLearningWorkspace, snapshotLearningWorkspace } from "../src/main/learningWorkspacePortability";
import { AdobeDocumentService } from "../src/main/adobeDocumentService";
import { CreativeCloudService } from "../src/main/creativeCloudService";
import { SecureSecretStore } from "../src/main/secureSecretStore";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const documentId = "11111111-1111-4111-8111-111111111111", jobId = "22222222-2222-4222-8222-222222222222", resultId = "33333333-3333-4333-8333-333333333333";
const pdf = Buffer.from("%PDF-1.7\nExact private user content🙂\n%%EOF\n"), sha = (value: string | Uint8Array) => createHash("sha256").update(value).digest("hex");
async function temporary() { const root = await realpath(await mkdtemp(join(tmpdir(), "omni-adobe-custody-"))); roots.push(root); return root; }
async function fixture(root: string, owner: string, resultText = "Exact retained private details🙂") {
  const document = { format: "omni-adobe-document", version: 1, id: documentId, brainId: owner, name: "Private.pdf", mediaType: "application/pdf", bytes: pdf.length,
    sha256: sha(pdf), relativePath: `adobe/documents/${documentId}.data`, createdAt: "2026-10-20T00:00:00.000Z", origin: { kind: "import", sourceName: "Private.pdf" }, authority: "historical-not-live", untrustedTaskData: true };
  const job = { format: "omni-adobe-document-job", version: 1, id: jobId, brainId: owner, requestId: "request", requestSha256: "a".repeat(64), provider: "adobe-pdf-services", connectionId: "device-only-reference", connectionRevision: 1,
    operation: { kind: "fill-form", documentId, fields: { privateUserNote: "Full unsanitized context", clientSecret: "ordinary quoted field, not an operational key" } }, state: "submitted", createdAt: "2026-10-20T00:00:00.000Z", updatedAt: "2026-10-20T00:00:00.000Z", documents: [], cloudWorkMayContinue: true,
    automaticRetry: false, authority: "historical-not-live", untrustedTaskData: true };
  const result = { format: "omni-creative-cloud-result", version: 1, id: resultId, brainId: owner, requestId: "read-libraries", requestSha256: "b".repeat(64), clientId: "device-only-reference", clientRevision: 1, action: "libraries", state: "complete", observedAt: "2026-10-20T00:00:00.000Z",
    data: { text: resultText }, automaticRetry: false, authority: "historical-not-live", untrustedTaskData: true };
  for (const directory of ["documents", "jobs", "creative-cloud"]) await mkdir(join(root, "adobe", directory), { recursive: true });
  await writeFile(join(root, "adobe", "documents", `${documentId}.data`), pdf);
  for (const [directory, value] of [["documents", document], ["jobs", job], ["creative-cloud", result]] as const) await writeFile(join(root, "adobe", directory, `${value.id}.json`), JSON.stringify(value));
  return { document, job, result };
}

describe("Adobe retained workspace portability — data only, no brain/model or account", () => {
  it("copies complete unsanitized inputs/results through the existing host archive and keeps exact originals dormant", async () => {
    const source = await temporary(), packageRoot = await temporary(), target = await temporary(), original = await fixture(source, "source");
    const archived = await snapshotLearningWorkspace(source, packageRoot, "source"); expect(archived).toBeDefined();
    await adoptLearningWorkspace(archived!, target, "target"); await validateAdobeWorkspace(target, "target");
    expect(await readFile(join(target, original.document.relativePath))).toEqual(pdf);
    const copied = JSON.parse(await readFile(join(target, "adobe", "documents", `${documentId}.json`), "utf8")); expect(copied.brainId).toBe("target"); expect(copied.sha256).toBe(sha(pdf));
    const job = JSON.parse(await readFile(join(target, "adobe", "jobs", `${jobId}.json`), "utf8")); expect(job).toMatchObject({ brainId: "target", inherited: true, resumable: false, operation: original.job.operation });
    const raw = JSON.stringify(original.result); expect(await readFile(join(target, "adobe", "archives", `${sha(raw)}.json`), "utf8")).toBe(raw);
    expect(await readFile(join(source, "adobe", "documents", `${documentId}.json`), "utf8")).toBe(JSON.stringify(original.document));
  });
  it("rekeys idempotently and retains both conflicting receipt variants across merge/recovery without provider calls", async () => {
    const first = await temporary(), second = await temporary(), target = await temporary(); const a = await fixture(first, "a", "first actual evidence"), b = await fixture(second, "b", "second conflicting evidence");
    await rekeyAdobeWorkspace(first, "a", "target"); await rekeyAdobeWorkspace(first, "a", "target"); await rekeyAdobeWorkspace(second, "b", "target");
    await mergeAdobeWorkspace(first, target, "target"); await mergeAdobeWorkspace(second, target, "target"); await mergeAdobeWorkspace(second, target, "target"); await validateAdobeWorkspace(target, "target");
    for (const value of [a.result, b.result]) expect(await readFile(join(target, "adobe", "archives", `${sha(JSON.stringify(value))}.json`), "utf8")).toBe(JSON.stringify(value));
    expect(await readFile(join(target, "adobe", "documents", `${documentId}.data`))).toEqual(pdf);
  });
  it("allows local inherited document/result review but cannot turn a copied pending receipt into a cloud resume", async () => {
    const root = await temporary(), parent = join(root, "parent"), target = join(root, "target"); await mkdir(parent); await mkdir(target); await fixture(parent, "parent");
    await cp(join(parent, "adobe"), join(target, "adobe"), { recursive: true }); await rekeyAdobeWorkspace(target, "parent", "target");
    const secrets = new SecureSecretStore(join(root, "device", "secrets.json"), { available: () => false, encrypt: value => Buffer.from(value), decrypt: value => value.toString() }), fetcher = vi.fn(async () => { throw new Error("Inherited evidence attempted provider I/O"); });
    const options = { brainRoot: async () => target, admit: async () => undefined, reserveWrite: async () => undefined, fetch: fetcher as typeof fetch };
    const pdfService = new AdobeDocumentService(join(root, "device", "adobe.sqlite3"), secrets, options), cloud = new CreativeCloudService(join(root, "device", "cc.sqlite3"), secrets, { ...options, authorize: async () => { throw new Error("Copied login attempted"); } });
    await pdfService.initialize(); await cloud.initialize(); const signal = new AbortController().signal, context = { policyRevision: "current-review", assertCurrent: async () => undefined };
    try {
      expect(await pdfService.execute("target", "job", { jobId }, "review-job", signal, context)).toMatchObject({ inherited: true, resumable: false });
      expect(await pdfService.execute("target", "read", { documentId }, "review-document", signal, context)).toMatchObject({ returnedBytes: pdf.length });
      expect(await cloud.execute("target", "result", { resultId }, "review-result", signal, context)).toMatchObject({ inherited: true, resumable: false, data: { text: "Exact retained private details🙂" } });
      await expect(pdfService.execute("target", "status", { jobId }, "no-inherited-poll", signal, context)).rejects.toThrow(/device ledger/);
      await expect(cloud.execute("target", "operation-status", { resultId }, "no-inherited-resume", signal, context)).rejects.toThrow(/device ledger/);
      expect(await cloud.listClients()).toEqual([]); expect(await pdfService.listConnections()).toEqual([]); expect(fetcher).not.toHaveBeenCalled();
    } finally { await pdfService.close(); await cloud.close(); }
  });
  it("rejects private operational credentials, undeclared payloads and corrupted bytes rather than sanitizing human text", async () => {
    const root = await temporary(); await fixture(root, "source"); await validateAdobeWorkspace(root, "source");
    expect(safeAdobeWorkspacePath("adobe/oauth-tokens.sqlite3")).toBe(false); expect(safeAdobeWorkspacePath("adobe/../secrets.json")).toBe(false);
    const path = join(root, "adobe", "creative-cloud", `${resultId}.json`), row = JSON.parse(await readFile(path, "utf8")); row.accessToken = "must-not-be-portable"; await writeFile(path, JSON.stringify(row));
    await expect(validateAdobeWorkspace(root, "source")).rejects.toThrow(/private execution authority/); delete row.accessToken; await writeFile(path, JSON.stringify(row));
    await writeFile(join(root, "adobe", "documents", `${documentId}.data`), Buffer.alloc(pdf.length, 1)); await expect(validateAdobeWorkspace(root, "source")).rejects.toThrow(/checksum/);
  });
});
