import { createHash, randomUUID } from "node:crypto";
import { createReadStream } from "node:fs";
import { lstat, mkdir, opendir, realpath, rename, rm } from "node:fs/promises";
import { basename, join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { ProcessMemorySnapshot } from "../shared/processMemoryWorkspace";
import { PROCESS_MEMORY_WORKSPACE_FORMAT } from "../shared/processMemoryWorkspace";
import { PROCESS_MEMORY_MAX_BYTES } from "../shared/processMemory";
import { memoryAddress, memoryId, memoryIdentity, memoryKeys, memoryObject, memorySha, processMemoryCanonical, processMemoryHash } from "./processMemoryFormat";
import { copyMutableFileIsolated, snapshotMutableSqliteIsolated } from "./mutableFileIsolation";
import { sqliteFilename } from "./sqliteFilename";

export interface ProcessMemoryCustodyHooks { signal?: AbortSignal; checkDisk?(bytes: number): Promise<void> }
const boundary = new Map<string, Promise<unknown>>();
export async function withProcessMemoryWorkspaceBoundary<T>(root: string, work: () => Promise<T>): Promise<T> {
  const key = resolve(root), previous = boundary.get(key) ?? Promise.resolve(), next = previous.catch(() => undefined).then(work); boundary.set(key, next);
  try { return await next; } finally { if (boundary.get(key) === next) boundary.delete(key); }
}
const ID = "[A-Za-z0-9][A-Za-z0-9._-]{0,127}";
export const safeProcessMemoryWorkspacePath = (value: string): boolean => new RegExp(`^process-memory/(?:workspace\\.sqlite3|archives/[a-f0-9]{64}\\.sqlite3|${ID}/[0-9]+-[a-f0-9]{64}\\.data)$`).test(value);
const exists = (path: string) => lstat(path).then(() => true, (error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return false; throw error; });
async function regular(path: string): Promise<number> { const info = await lstat(path); if (!info.isFile() || info.isSymbolicLink() || await realpath(path) !== resolve(path)) throw new Error("Memory custody requires an exact regular file without links."); return info.size; }
async function directory(root: string, parts: string[]): Promise<string> {
  let path = resolve(root); const top = await lstat(path); if (!top.isDirectory() || top.isSymbolicLink() || await realpath(path) !== path) throw new Error("Memory custody requires a real destination directory.");
  for (const part of parts) { if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(part)) throw new Error("Invalid memory custody directory."); path = join(path, part); await mkdir(path, { mode: 0o700 }).catch((error: NodeJS.ErrnoException) => { if (error.code !== "EEXIST") throw error; }); const info = await lstat(path); if (!info.isDirectory() || info.isSymbolicLink() || await realpath(path) !== path) throw new Error("Memory custody destination crossed a link."); } return path;
}
async function digest(path: string, hooks: ProcessMemoryCustodyHooks): Promise<string> { const hash = createHash("sha256"); for await (const part of createReadStream(path)) { hooks.signal?.throwIfAborted(); hash.update(part); } return hash.digest("hex"); }
async function* files(root: string, prefix = "process-memory"): AsyncGenerator<[string, string]> {
  const path = join(root, ...prefix.split("/")); if (!await exists(path)) return; const info = await lstat(path); if (!info.isDirectory() || info.isSymbolicLink() || await realpath(path) !== resolve(path)) throw new Error("Memory custody directory crossed a link.");
  for await (const entry of await opendir(path)) {
    const relative = `${prefix}/${entry.name}`, file = join(path, entry.name);
    if (entry.isSymbolicLink()) throw new Error("Memory custody cannot carry links.");
    if (entry.isDirectory()) { if (prefix !== "process-memory" || entry.name !== "archives" && !new RegExp(`^${ID}$`).test(entry.name)) throw new Error("Unexpected memory custody directory."); yield* files(root, relative); }
    else if (entry.isFile() && (safeProcessMemoryWorkspacePath(relative) || prefix === "process-memory" && /^workspace\.sqlite3-(?:wal|shm|journal)$/.test(entry.name))) { if (!/workspace\.sqlite3-(?:wal|shm|journal)$/.test(relative)) yield [relative, file]; }
    else throw new Error("Memory custody contains an unknown/uncommitted payload.");
  }
}
const columns: Record<string, string[]> = { snapshots: ["id", "request_id", "body"], segments: ["snapshot_id", "id", "ordinal", "start", "end", "name", "revision"],
  pages: ["snapshot_id", "ordinal", "segment_id", "address", "length", "sha256", "observed_at"], groups: ["snapshot_id", "id", "name", "revision"], group_members: ["snapshot_id", "group_id", "segment_id"] };
function openIndex(path: string, writable = false): DatabaseSync {
  const db = new DatabaseSync(sqliteFilename(path), { readOnly: !writable });
  try {
    db.exec("PRAGMA trusted_schema=OFF; PRAGMA cache_size=-256; PRAGMA mmap_size=0;");
    const objects = db.prepare("SELECT type,name FROM sqlite_master WHERE name NOT LIKE 'sqlite_autoindex_%'").all();
    if (objects.length !== Object.keys(columns).length || objects.some(row => row.type !== "table" || !Object.hasOwn(columns, String(row.name)))) throw new Error("Memory index contains unsupported schema or execution state.");
    for (const [table, expected] of Object.entries(columns)) if (!same(db.prepare(`PRAGMA table_info(${table})`).all().map(row => String(row.name)), expected)) throw new Error("Memory index columns differ from the supported retained format.");
    if (db.prepare("PRAGMA quick_check").get()?.quick_check !== "ok") throw new Error("Memory index integrity failed."); return db;
  } catch (error) { db.close(); throw error; }
}
const same = (a: unknown, b: unknown) => processMemoryCanonical(a) === processMemoryCanonical(b);
function snapshotBody(value: unknown, owner?: string): ProcessMemorySnapshot {
  if (typeof value !== "string" || value.length > 65536) throw new Error("Memory snapshot metadata exceeds its envelope.");
  const row = memoryObject(JSON.parse(value)); memoryKeys(row, ["format", "id", "brainId", "requestId", "argumentsSha256", "requestedMode", "scope", "identity", "state", "startedAt", "finishedAt", "expectedBytes", "capturedBytes", "segmentCount", "pageCount", "excludedRegions", "contentSha256", "failure", "atomicSnapshot", "freshness", "liveAuthority", "inherited", "custody"]);
  memoryId(row.id); memoryId(row.brainId); memoryId(row.requestId); memorySha(row.argumentsSha256); if (row.identity !== undefined) memoryIdentity(row.identity);
  if (row.format !== PROCESS_MEMORY_WORKSPACE_FORMAT || owner !== undefined && row.brainId !== owner || !["auto", "full", "partial"].includes(String(row.requestedMode)) || !["readable", "ranges"].includes(String(row.scope)) || !["planning", "capturing", "complete", "partial", "cancelled"].includes(String(row.state)) || row.atomicSnapshot !== false || row.freshness !== "source-time-immutable" || row.liveAuthority !== false)
    throw new Error("Memory snapshot has invalid owner, state or inherited authority.");
  for (const field of ["expectedBytes", "capturedBytes", "segmentCount", "pageCount", "excludedRegions"]) if (!Number.isSafeInteger(row[field]) || Number(row[field]) < 0) throw new Error("Memory snapshot coverage is invalid.");
  if (typeof row.startedAt !== "string" || !Number.isFinite(Date.parse(row.startedAt)) || row.finishedAt !== undefined && (typeof row.finishedAt !== "string" || !Number.isFinite(Date.parse(row.finishedAt)))) throw new Error("Memory snapshot source time is invalid.");
  if (row.contentSha256 !== undefined) memorySha(row.contentSha256);
  if (row.inherited !== undefined && row.inherited !== true) throw new Error("Memory inherited projection must remain dormant.");
  if (row.custody !== undefined) { if (!Array.isArray(row.custody)) throw new Error("Invalid memory custody lineage."); for (const item of row.custody) { const lineage = memoryObject(item); memoryKeys(lineage, ["brainId", "snapshotId", "contentSha256", "workspaceSha256"]); memoryId(lineage.brainId); memoryId(lineage.snapshotId); memorySha(lineage.workspaceSha256); if (lineage.contentSha256 !== undefined) memorySha(lineage.contentSha256); } }
  return row as unknown as ProcessMemorySnapshot;
}
function commitment(db: DatabaseSync, snapshot: ProcessMemorySnapshot, sourceId = snapshot.id): string {
  const hash = createHash("sha256"); hash.update(processMemoryCanonical({ format: snapshot.format, id: snapshot.id, brainId: snapshot.brainId, identity: snapshot.identity ?? null, scope: snapshot.scope, expectedBytes: snapshot.expectedBytes, excludedRegions: snapshot.excludedRegions }));
  for (const row of db.prepare("SELECT id,ordinal,start,end FROM segments WHERE snapshot_id=? ORDER BY ordinal").iterate(sourceId)) hash.update(processMemoryCanonical(row));
  for (const row of db.prepare("SELECT ordinal,segment_id,address,length,sha256,observed_at FROM pages WHERE snapshot_id=? ORDER BY ordinal").iterate(sourceId)) hash.update(processMemoryCanonical({ ordinal: row.ordinal, segmentId: row.segment_id, address: row.address, length: row.length, sha256: row.sha256, observedAt: row.observed_at })); return hash.digest("hex");
}
function validateIndex(db: DatabaseSync, owner: string | undefined): void {
  if (db.prepare("SELECT 1 FROM snapshots WHERE length(body)>65536 LIMIT 1").get() || db.prepare("SELECT 1 FROM segments WHERE length(name)>4096 LIMIT 1").get() || db.prepare("SELECT 1 FROM groups WHERE length(name)>4096 LIMIT 1").get()) throw new Error("Memory metadata exceeds its bounded envelope.");
  for (const row of db.prepare("SELECT id,request_id,body FROM snapshots").iterate()) {
    const snapshot = snapshotBody(row.body, owner); if (snapshot.id !== row.id || snapshot.requestId !== row.request_id || snapshot.state === "complete" && (!snapshot.identity || !snapshot.contentSha256)) throw new Error("Memory snapshot lost its exact identity/content binding.");
    let expected = 0, captured = 0, count = 0, pages = 0, previousEnd = 0n;
    for (const segment of db.prepare("SELECT * FROM segments WHERE snapshot_id=? ORDER BY ordinal").iterate(snapshot.id)) {
      const segmentId = memoryId(segment.id), start = BigInt(memoryAddress(segment.start)), end = BigInt(memoryAddress(segment.end));
      if (segment.ordinal !== count++ || start < previousEnd || end <= start || segment.name !== null && (typeof segment.name !== "string" || segment.name.length > 4096) || !Number.isSafeInteger(segment.revision) || Number(segment.revision) < 0) throw new Error("Memory section graph is invalid."); expected += Number(end - start); previousEnd = end;
      let cursor = start;
      for (const page of db.prepare("SELECT * FROM pages WHERE snapshot_id=? AND segment_id=? ORDER BY ordinal").iterate(snapshot.id, segmentId)) {
        if (BigInt(memoryAddress(page.address)) !== cursor || !Number.isSafeInteger(page.length) || Number(page.length) < 1 || Number(page.length) > PROCESS_MEMORY_MAX_BYTES || cursor + BigInt(Number(page.length)) > end || !Number.isFinite(Date.parse(String(page.observed_at)))) throw new Error("Memory page scope/time is invalid.");
        memorySha(page.sha256); cursor += BigInt(Number(page.length)); captured += Number(page.length);
      }
      if (snapshot.state === "complete" && cursor !== end) throw new Error("Complete memory snapshot has a coverage gap.");
    }
    for (const page of db.prepare("SELECT ordinal FROM pages WHERE snapshot_id=? ORDER BY ordinal").iterate(snapshot.id)) if (page.ordinal !== pages++) throw new Error("Memory page ordinal graph is incomplete.");
    const unfinished = snapshot.state === "planning" || snapshot.state === "capturing";
    if ((unfinished ? snapshot.expectedBytes > expected || snapshot.capturedBytes > captured || snapshot.segmentCount > count || snapshot.pageCount > pages : expected !== snapshot.expectedBytes || captured !== snapshot.capturedBytes || count !== snapshot.segmentCount || pages !== snapshot.pageCount) || snapshot.state === "complete" && captured !== expected || snapshot.contentSha256 !== undefined && commitment(db, snapshot) !== snapshot.contentSha256) throw new Error("Memory coverage/content commitment failed.");
  }
  for (const table of ["segments", "pages", "groups", "group_members"]) if (db.prepare(`SELECT 1 FROM ${table} c LEFT JOIN snapshots s ON s.id=c.snapshot_id WHERE s.id IS NULL LIMIT 1`).get()) throw new Error("Memory metadata references an absent snapshot.");
  if (db.prepare("SELECT 1 FROM pages p LEFT JOIN segments s ON s.snapshot_id=p.snapshot_id AND s.id=p.segment_id WHERE s.id IS NULL LIMIT 1").get() ||
    db.prepare("SELECT 1 FROM group_members m LEFT JOIN groups g ON g.snapshot_id=m.snapshot_id AND g.id=m.group_id LEFT JOIN segments s ON s.snapshot_id=m.snapshot_id AND s.id=m.segment_id WHERE g.id IS NULL OR s.id IS NULL LIMIT 1").get()) throw new Error("Memory group/page relationship is invalid.");
}
export async function validateCapturedProcessMemoryWorkspace(path: string, owner?: string): Promise<void> { await regular(path); const db = openIndex(path); try { validateIndex(db, owner); } finally { db.close(); } }

/** Validate all exact byte references and SHA-sealed original indexes, no live grants. */
export async function validateProcessMemoryWorkspace(root: string, owner: string, hooks: ProcessMemoryCustodyHooks = {}): Promise<void> {
  memoryId(owner); const path = join(root, "process-memory", "workspace.sqlite3"); if (!await exists(path)) { for await (const _file of files(root)) throw new Error("Memory bytes have no custody index."); return; }
  await regular(path); const db = openIndex(path), referenced = new Set<string>(), bySha = new Map<string, number>();
  try {
    validateIndex(db, owner);
    for (const row of db.prepare("SELECT snapshot_id,ordinal,length,sha256 FROM pages").iterate()) { const relative = `process-memory/${row.snapshot_id}/${row.ordinal}-${row.sha256}.data`, file = join(root, ...relative.split("/")); if (await regular(file) !== row.length || await digest(file, hooks) !== row.sha256) throw new Error("Memory page bytes/hash do not match exact retained custody."); referenced.add(relative); bySha.set(String(row.sha256), Number(row.length)); }
    const archives = new Set<string>();
    for await (const [relative, file] of files(root)) { hooks.signal?.throwIfAborted(); if (relative.endsWith(".data") && !referenced.has(relative)) throw new Error("Memory workspace has an unindexed byte payload.");
      if (relative.startsWith("process-memory/archives/")) { const sha = basename(file, ".sqlite3"); if (await digest(file, hooks) !== sha) throw new Error("Original memory index archive checksum failed."); await validateCapturedProcessMemoryWorkspace(file);
        const archive = openIndex(file); try { for (const page of archive.prepare("SELECT length,sha256 FROM pages").iterate()) if (bySha.get(String(page.sha256)) !== page.length) throw new Error("Original memory archive bytes are not retained in the destination."); } finally { archive.close(); } archives.add(sha); }
    }
    for (const row of db.prepare("SELECT body FROM snapshots").iterate()) for (const lineage of snapshotBody(row.body, owner).custody ?? []) if (!archives.has(lineage.workspaceSha256)) throw new Error("Memory snapshot lost its exact original index archive.");
  } finally { db.close(); }
}

/** Freeze live mutation + backup committed WAL state; never copy active WAL naively. */
export async function captureProcessMemoryWorkspace(source: string, target: string, owner: string, hooks: ProcessMemoryCustodyHooks = {}): Promise<Map<string, string>> {
  if (resolve(source) === resolve(target)) throw new Error("Memory custody capture requires a separate frozen destination.");
  return withProcessMemoryWorkspaceBoundary(source, async () => {
    await validateProcessMemoryWorkspace(source, owner, hooks); const captured = new Map<string, string>();
    for await (const [relative, file] of files(source)) { hooks.signal?.throwIfAborted(); const destination = join(target, ...relative.split("/")), bytes = await regular(file); await hooks.checkDisk?.(bytes + 65536); await directory(target, relative.split("/").slice(0, -1));
      if (relative === "process-memory/workspace.sqlite3") await snapshotMutableSqliteIsolated(file, destination); else await copyMutableFileIsolated(file, destination, { expectedSha256: await digest(file, hooks), mode: 0o600 }); captured.set(relative, destination); }
    await validateProcessMemoryWorkspace(target, owner, hooks); return captured;
  });
}
async function archiveIndex(root: string, hooks: ProcessMemoryCustodyHooks, target = root): Promise<string> {
  const source = join(root, "process-memory", "workspace.sqlite3"), folder = await directory(target, ["process-memory", "archives"]), temporary = join(folder, `.capture-${randomUUID()}.sqlite3`);
  try { await hooks.checkDisk?.(await regular(source) + 65536); await snapshotMutableSqliteIsolated(source, temporary); const sha = await digest(temporary, hooks), destination = join(folder, `${sha}.sqlite3`);
    if (await exists(destination)) { if (await digest(destination, hooks) !== sha) throw new Error("Original memory index archive collision."); } else await rename(temporary, destination); return sha;
  } finally { await rm(temporary, { force: true }); }
}
function lineage(snapshot: ProcessMemorySnapshot, owner: string, original: string, id = snapshot.id): ProcessMemorySnapshot {
  return { ...snapshot, id, brainId: owner, requestId: processMemoryHash(`${owner}\0${snapshot.brainId}\0${snapshot.requestId}\0${id}`), inherited: true,
    custody: [...snapshot.custody ?? [], { brainId: snapshot.brainId, snapshotId: snapshot.id, ...(snapshot.contentSha256 ? { contentSha256: snapshot.contentSha256 } : {}), workspaceSha256: original }] };
}
function dormantProjection(db: DatabaseSync, snapshot: ProcessMemorySnapshot): ProcessMemorySnapshot {
  if (snapshot.state !== "planning" && snapshot.state !== "capturing") return snapshot;
  const projected: ProcessMemorySnapshot = { ...snapshot, state: "partial", expectedBytes: 0, capturedBytes: 0, segmentCount: 0, pageCount: 0, failure: "Inherited interrupted capture; no live memory read or context admission was resumed." };
  for (const row of db.prepare("SELECT start,end FROM segments WHERE snapshot_id=?").iterate(snapshot.id)) { projected.expectedBytes += Number(BigInt(String(row.end)) - BigInt(String(row.start))); projected.segmentCount++; }
  for (const row of db.prepare("SELECT length FROM pages WHERE snapshot_id=?").iterate(snapshot.id)) { projected.capturedBytes += Number(row.length); projected.pageCount++; } return projected;
}
/** Exact original index is sealed before any owner/content projection changes. */
export async function rekeyProcessMemoryWorkspace(root: string, sourceOwner: string, owner: string, hooks: ProcessMemoryCustodyHooks = {}): Promise<void> {
  const path = join(root, "process-memory", "workspace.sqlite3"); if (!await exists(path)) return;
  if (sourceOwner !== owner) { const probe = openIndex(path); let already: boolean; try { const owners = new Set<string>(); for (const row of probe.prepare("SELECT body FROM snapshots").iterate()) owners.add(snapshotBody(row.body).brainId); already = owners.size === 1 && owners.has(owner); } finally { probe.close(); } if (already) { await validateProcessMemoryWorkspace(root, owner, hooks); return; } }
  await validateProcessMemoryWorkspace(root, sourceOwner, hooks); if (sourceOwner === owner) return; memoryId(owner); const original = await archiveIndex(root, hooks), db = openIndex(path, true);
  try { db.exec("BEGIN IMMEDIATE"); for (const row of db.prepare("SELECT body FROM snapshots").iterate()) { hooks.signal?.throwIfAborted(); const prior = snapshotBody(row.body, sourceOwner), projected = lineage(dormantProjection(db, prior), owner, original); projected.contentSha256 = commitment(db, projected); db.prepare("UPDATE snapshots SET request_id=?,body=? WHERE id=?").run(projected.requestId, JSON.stringify(projected), projected.id); } db.exec("COMMIT"); }
  catch (error) { db.exec("ROLLBACK"); throw error; } finally { db.close(); }
  await validateProcessMemoryWorkspace(root, owner, hooks);
}
function semanticSnapshot(db: DatabaseSync, snapshot: ProcessMemorySnapshot, sourceId = snapshot.id): string {
  const { brainId: _owner, custody: _custody, inherited: _inherited, requestId: _request, ...body } = snapshot;
  const hash = createHash("sha256"); hash.update(processMemoryCanonical(body));
  for (const [table, select, order] of [["segments", "id,ordinal,start,end,name,revision", "ordinal"], ["pages", "ordinal,segment_id,address,length,sha256,observed_at", "ordinal"], ["groups", "id,name,revision", "id"], ["group_members", "group_id,segment_id", "group_id,segment_id"]]) {
    hash.update(table!); for (const row of db.prepare(`SELECT ${select} FROM ${table} WHERE snapshot_id=? ORDER BY ${order}`).iterate(sourceId)) hash.update(processMemoryCanonical(row));
  } return hash.digest("hex");
}
/** Shared ancestry deduplicates only proven identical state; variants never overwrite. */
export async function mergeProcessMemoryWorkspace(source: string, target: string, owner: string, hooks: ProcessMemoryCustodyHooks = {}): Promise<void> {
  await validateProcessMemoryWorkspace(source, owner, hooks); await validateProcessMemoryWorkspace(target, owner, hooks); const sourcePath = join(source, "process-memory", "workspace.sqlite3"); if (!await exists(sourcePath)) return;
  if (resolve(source) === resolve(target)) return;
  if (!await exists(join(target, "process-memory", "workspace.sqlite3"))) { await captureProcessMemoryWorkspace(source, target, owner, hooks); return; }
  const original = await archiveIndex(source, hooks, target); await archiveIndex(target, hooks);
  for await (const [relative, file] of files(source)) if (relative.startsWith("process-memory/archives/")) { const destination = join(target, ...relative.split("/")); await directory(target, ["process-memory", "archives"]); if (!await exists(destination)) { await hooks.checkDisk?.(await regular(file) + 4096); await copyMutableFileIsolated(file, destination, { expectedSha256: basename(file, ".sqlite3"), mode: 0o600 }); } }
  const incoming = openIndex(sourcePath), db = openIndex(join(target, "process-memory", "workspace.sqlite3"), true);
  try { for (const raw of incoming.prepare("SELECT body FROM snapshots ORDER BY id").iterate()) {
    hooks.signal?.throwIfAborted(); const snapshot = dormantProjection(incoming, snapshotBody(raw.body, owner)), priorRaw = db.prepare("SELECT body FROM snapshots WHERE id=?").get(snapshot.id);
    if (priorRaw && semanticSnapshot(incoming, snapshot) === semanticSnapshot(db, snapshotBody(priorRaw.body, owner))) continue;
    const id = priorRaw ? processMemoryHash(`memory-merge-variant\0${snapshot.id}\0${semanticSnapshot(incoming, snapshot)}`) : snapshot.id, previous = db.prepare("SELECT body FROM snapshots WHERE id=?").get(id), projected = lineage(snapshot, owner, original, id);
    projected.contentSha256 = commitment(incoming, projected, snapshot.id);
    if (previous) { if (semanticSnapshot(incoming, projected, snapshot.id) !== semanticSnapshot(db, snapshotBody(previous.body, owner))) throw new Error("Memory merge alias collides with different exact lineage/state."); continue; }
    await hooks.checkDisk?.(65536);
    for (const page of incoming.prepare("SELECT ordinal,length,sha256 FROM pages WHERE snapshot_id=? ORDER BY ordinal").iterate(snapshot.id)) { const from = join(source, "process-memory", snapshot.id, `${page.ordinal}-${page.sha256}.data`), to = join(target, "process-memory", id, `${page.ordinal}-${page.sha256}.data`); await directory(target, ["process-memory", id]); await hooks.checkDisk?.(Number(page.length) + 4096); if (await exists(to)) { if (await digest(to, hooks) !== page.sha256) throw new Error("Memory inherited page collision."); } else await copyMutableFileIsolated(from, to, { expectedSha256: String(page.sha256), mode: 0o600 }); }
    db.exec("BEGIN IMMEDIATE"); try {
      db.prepare("INSERT INTO snapshots VALUES(?,?,?)").run(projected.id, projected.requestId, JSON.stringify(projected));
      for (const [table, fields] of Object.entries(columns)) { if (table === "snapshots") continue; for (const row of incoming.prepare(`SELECT * FROM ${table} WHERE snapshot_id=?`).iterate(snapshot.id)) db.prepare(`INSERT INTO ${table}(${fields.join(",")}) VALUES(${fields.map(() => "?").join(",")})`).run(...fields.map(field => field === "snapshot_id" ? id : row[field]) as Array<string | number | null>); }
      projected.contentSha256 = commitment(db, projected); db.prepare("UPDATE snapshots SET body=? WHERE id=?").run(JSON.stringify(projected), id); db.exec("COMMIT");
    } catch (error) { db.exec("ROLLBACK"); throw error; }
  } } finally { incoming.close(); db.close(); }
  await validateProcessMemoryWorkspace(target, owner, hooks);
}
