import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { lstat, mkdir, opendir, readFile } from "node:fs/promises";
import { basename, dirname, join } from "node:path";
import { freemem } from "node:os";
import { getHeapStatistics } from "node:v8";
import { copyMutableFileIsolated, writeMutableFileIsolated } from "./mutableFileIsolation";

const UUID = "[a-f0-9-]{36}", SHA = /^[a-f0-9]{64}$/, OWNER = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
export interface AdobeCustodyHooks { signal?: AbortSignal; checkDisk?(bytes: number): Promise<void> }
const boundaries = new Map<string, Promise<unknown>>();
export async function withAdobeWorkspaceBoundary<T>(root: string, work: () => Promise<T>): Promise<T> {
  const previous = boundaries.get(root) ?? Promise.resolve(); const next = previous.catch(() => undefined).then(work); boundaries.set(root, next);
  try { return await next; } finally { if (boundaries.get(root) === next) boundaries.delete(root); }
}
export const safeAdobeWorkspacePath = (value: string): boolean => new RegExp(`^adobe/(?:documents/${UUID}\\.(?:json|data)|(?:jobs|creative-cloud)/${UUID}\\.json|archives/[a-f0-9]{64}\\.json)$`, "i").test(value);
const exists = (path: string) => lstat(path).then(() => true, (error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return false; throw error; });
async function digest(path: string, signal?: AbortSignal): Promise<string> { const sha = createHash("sha256"); for await (const piece of createReadStream(path)) { signal?.throwIfAborted(); sha.update(piece); } return sha.digest("hex"); }
async function json(path: string): Promise<{ raw: Buffer; row: Record<string, unknown> }> {
  const info = await lstat(path); if (!info.isFile() || info.isSymbolicLink()) throw new Error("Adobe retained metadata must be a regular file.");
  const needed = info.size * 12 + 65536;
  if (!Number.isSafeInteger(needed) || needed > freemem() || needed > getHeapStatistics().heap_size_limit - process.memoryUsage().heapUsed) throw new Error("Adobe history metadata awaits admitted transfer RAM.");
  const raw = await readFile(path), row = JSON.parse(raw.toString("utf8"));
  if (!row || typeof row !== "object" || Array.isArray(row)) throw new Error("Invalid Adobe retained metadata."); return { raw, row };
}
function retainedRow(row: Record<string, unknown>, owner?: string): void {
  if (owner !== undefined && row.brainId !== owner || typeof row.brainId !== "string" || !OWNER.test(row.brainId) || row.version !== 1 ||
    !["omni-adobe-document", "omni-adobe-document-job", "omni-creative-cloud-result"].includes(String(row.format)) ||
    row.authority !== "historical-not-live" || row.untrustedTaskData !== true ||
    ["accessToken", "refreshToken", "clientSecret", "credentialId", "accountCredentialId", "clientSecretId", "authorizationUrl", "monitor", "location"].some(field => row[field] !== undefined))
    throw new Error("Adobe history contains another owner or device/private execution authority.");
}
async function* files(root: string, prefix = "adobe"): AsyncGenerator<[string, string]> {
  const directory = join(root, ...prefix.split("/")); if (!await exists(directory)) return;
  const info = await lstat(directory); if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Adobe history directory is unsafe.");
  for await (const entry of await opendir(directory)) {
    const relative = `${prefix}/${entry.name}`, path = join(directory, entry.name);
    if (entry.isSymbolicLink()) throw new Error("Adobe history cannot carry symbolic links.");
    if (entry.isDirectory()) {
      if (prefix !== "adobe" || !["documents", "jobs", "creative-cloud", "archives"].includes(entry.name)) throw new Error("Adobe history contains an unsupported directory.");
      yield* files(root, relative);
    } else if (entry.isFile() && safeAdobeWorkspacePath(relative)) yield [relative, path];
    else throw new Error("Adobe history contains an unsupported or uncommitted payload.");
  }
}

/** Only retained data/receipts; OAuth/configuration/effect databases are not accepted. */
export async function validateAdobeWorkspace(root: string, owner: string, hooks: AdobeCustodyHooks = {}): Promise<void> {
  if (!OWNER.test(owner)) throw new Error("Invalid Adobe history owner.");
  const documents = new Map<string, { row: Record<string, unknown>; data?: string }>(), data = new Set<string>();
  for await (const [relative, path] of files(root)) {
    hooks.signal?.throwIfAborted();
    if (relative.startsWith("adobe/archives/")) { if (await digest(path, hooks.signal) !== basename(path, ".json")) throw new Error("Adobe original history archive checksum failed."); retainedRow((await json(path)).row); continue; }
    if (relative.endsWith(".data")) { data.add(relative); continue; }
    const { row } = await json(path);
    retainedRow(row, owner); if (row.id !== basename(path, ".json")) throw new Error("Adobe history record identity differs from its file.");
    if (relative.startsWith("adobe/documents/")) {
      if (row.format !== "omni-adobe-document" || typeof row.sha256 !== "string" || !SHA.test(row.sha256) || !Number.isSafeInteger(row.bytes) || Number(row.bytes) < 1 || row.relativePath !== `adobe/documents/${row.id}.data`)
        throw new Error("Adobe document history descriptor is invalid.");
      documents.set(String(row.relativePath), { row });
    } else if (relative.startsWith("adobe/jobs/") ? row.format !== "omni-adobe-document-job" : row.format !== "omni-creative-cloud-result") throw new Error("Adobe receipt history format is invalid.");
  }
  if (documents.size !== data.size || [...data].some(relative => !documents.has(relative))) throw new Error("Adobe retained document inventory is incomplete.");
  for (const [relative, { row }] of documents) { const path = join(root, ...relative.split("/")), info = await lstat(path);
    if (info.size !== row.bytes || await digest(path, hooks.signal) !== row.sha256) throw new Error("Adobe retained document bytes/checksum differ."); }
}

async function archive(root: string, raw: Buffer, hooks: AdobeCustodyHooks): Promise<string> {
  const sha = createHash("sha256").update(raw).digest("hex"), path = join(root, "adobe", "archives", `${sha}.json`);
  await hooks.checkDisk?.(raw.length + 4096); await mkdir(dirname(path), { recursive: true, mode: 0o700 });
  if (await exists(path)) { if (await digest(path, hooks.signal) !== sha) throw new Error("Adobe original history archive collision."); }
  else await writeMutableFileIsolated(path, raw); return sha;
}

/** Keep exact original JSON as well as a dormant destination-owned projection. */
export async function rekeyAdobeWorkspace(root: string, sourceOwner: string, owner: string, hooks: AdobeCustodyHooks = {}): Promise<void> {
  if (sourceOwner !== owner) {
    const observed = new Set<string>(); for await (const [relative, path] of files(root)) if (relative.endsWith(".json") && !relative.startsWith("adobe/archives/")) observed.add(String((await json(path)).row.brainId));
    if (observed.size === 1 && observed.has(owner)) { await validateAdobeWorkspace(root, owner, hooks); return; }
  }
  await validateAdobeWorkspace(root, sourceOwner, hooks); if (sourceOwner === owner) return;
  if (!OWNER.test(owner)) throw new Error("Invalid destination Adobe history owner.");
  for await (const [relative, path] of files(root)) {
    hooks.signal?.throwIfAborted(); if (!relative.endsWith(".json") || relative.startsWith("adobe/archives/")) continue;
    const { raw, row } = await json(path), originalSha256 = await archive(root, raw, hooks);
    const custody = Array.isArray(row.custody) ? row.custody : [];
    row.brainId = owner; row.custody = [...custody, { brainId: sourceOwner, originalSha256 }];
    if (row.format !== "omni-adobe-document") { row.inherited = true; row.resumable = false; }
    if (Array.isArray(row.documents)) row.documents = row.documents.map(value => value && typeof value === "object" ? { ...value, brainId: owner } : value);
    await hooks.checkDisk?.(Buffer.byteLength(JSON.stringify(row)) + 4096); await writeMutableFileIsolated(path, Buffer.from(JSON.stringify(row)));
  }
  await validateAdobeWorkspace(root, owner, hooks);
}

/** Preserve every variant; collisions never overwrite document bytes or start cloud work. */
export async function mergeAdobeWorkspace(source: string, target: string, owner: string, hooks: AdobeCustodyHooks = {}): Promise<void> {
  await validateAdobeWorkspace(source, owner, hooks); await validateAdobeWorkspace(target, owner, hooks);
  for await (const [relative, path] of files(source)) {
    hooks.signal?.throwIfAborted(); const destination = join(target, ...relative.split("/")), info = await lstat(path), sourceSha = await digest(path, hooks.signal);
    await hooks.checkDisk?.(info.size + 4096); await mkdir(dirname(destination), { recursive: true, mode: 0o700 });
    if (!await exists(destination)) { await copyMutableFileIsolated(path, destination, { expectedSha256: sourceSha, mode: 0o600 }); continue; }
    const targetSha = await digest(destination, hooks.signal); if (targetSha === sourceSha) continue;
    if (relative.endsWith(".data") || relative.startsWith("adobe/archives/")) throw new Error("Adobe inherited document/archive identity collision.");
    const incoming = await json(path), existing = await json(destination); await archive(target, incoming.raw, hooks); await archive(target, existing.raw, hooks);
    // Current history is only a view: all exact variants above remain retained.
    // Prefer the newest real receipt, stable by SHA when times are equal.
    const time = (row: Record<string, unknown>): number => Date.parse(String(row.updatedAt ?? row.observedAt ?? row.createdAt ?? "")) || 0;
    if (time(incoming.row) > time(existing.row) || time(incoming.row) === time(existing.row) && sourceSha < targetSha)
      await copyMutableFileIsolated(path, destination, { expectedSha256: sourceSha, mode: 0o600 });
  }
  await validateAdobeWorkspace(target, owner, hooks);
}
