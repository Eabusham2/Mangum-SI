import { constants, type BigIntStats } from "node:fs";
import { createHash } from "node:crypto";
import { link, lstat, mkdir, open, realpath, unlink } from "node:fs/promises";
import { basename, join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { ProcessMemorySegment, ProcessMemorySnapshot, ProcessMemorySnapshotPage } from "../shared/processMemoryWorkspace";
import { PROCESS_MEMORY_WORKSPACE_FORMAT } from "../shared/processMemoryWorkspace";
import { PROCESS_MEMORY_MAX_BYTES } from "../shared/processMemory";
import { memoryId, processMemoryCanonical, processMemoryHash } from "./processMemoryFormat";
import { sqliteFilename } from "./sqliteFilename";

const fileFence = (value: BigIntStats) => [value.dev, value.ino, value.size, value.mode, value.mtimeNs, value.ctimeNs].join(":");
export interface MemoryWorkspaceLease { release(): void | Promise<void> }
export interface MemoryWorkspaceStorageResources {
  admit(bytes: number, purpose: string): Promise<MemoryWorkspaceLease>;
  reserveWrite(bytes: number): Promise<void>;
}
/** Exact immutable byte files plus paged indexes; no OS handle/lease is stored. */
export class ProcessMemoryWorkspaceStore {
  private constructor(readonly root: string, private readonly db: DatabaseSync, private readonly resources: MemoryWorkspaceStorageResources) {}
  static async open(brainRoot: string, brainId: string, resources: MemoryWorkspaceStorageResources, create = true): Promise<ProcessMemoryWorkspaceStore | undefined> {
    const root = resolve(brainRoot), parent = await lstat(root);
    if (!parent.isDirectory() || parent.isSymbolicLink() || await realpath(root) !== root || basename(root) !== memoryId(brainId)) throw new Error("Memory workspace has no exact owned brain directory.");
    const directory = join(root, "process-memory");
    if (create) await mkdir(directory, { mode: 0o700 }).catch((error: NodeJS.ErrnoException) => { if (error.code !== "EEXIST") throw error; });
    else try { await lstat(directory); } catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined; throw error; }
    const info = await lstat(directory); if (!info.isDirectory() || info.isSymbolicLink() || await realpath(directory) !== directory) throw new Error("Memory workspace crossed a symbolic link.");
    const path = join(directory, "workspace.sqlite3");
    try { const file = await lstat(path); if (!file.isFile() || file.isSymbolicLink()) throw new Error("Memory workspace index is not a regular file."); } catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; if (!create) return undefined; }
    if (create) await resources.reserveWrite(65536);
    const db = new DatabaseSync(sqliteFilename(path), { readOnly: !create });
    try {
      db.exec("PRAGMA trusted_schema=OFF; PRAGMA cache_size=-256; PRAGMA mmap_size=0; PRAGMA busy_timeout=1000;");
      if (create) db.exec("PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; " +
        "CREATE TABLE IF NOT EXISTS snapshots(id TEXT PRIMARY KEY,request_id TEXT UNIQUE NOT NULL,body TEXT NOT NULL); " +
        "CREATE TABLE IF NOT EXISTS segments(snapshot_id TEXT NOT NULL,id TEXT NOT NULL,ordinal INTEGER NOT NULL,start TEXT NOT NULL,end TEXT NOT NULL,name TEXT,revision INTEGER NOT NULL,PRIMARY KEY(snapshot_id,id),UNIQUE(snapshot_id,ordinal)); " +
        "CREATE TABLE IF NOT EXISTS pages(snapshot_id TEXT NOT NULL,ordinal INTEGER NOT NULL,segment_id TEXT NOT NULL,address TEXT NOT NULL,length INTEGER NOT NULL,sha256 TEXT NOT NULL,observed_at TEXT NOT NULL,PRIMARY KEY(snapshot_id,ordinal)); " +
        "CREATE TABLE IF NOT EXISTS groups(snapshot_id TEXT NOT NULL,id TEXT NOT NULL,name TEXT NOT NULL,revision INTEGER NOT NULL,PRIMARY KEY(snapshot_id,id)); " +
        "CREATE TABLE IF NOT EXISTS group_members(snapshot_id TEXT NOT NULL,group_id TEXT NOT NULL,segment_id TEXT NOT NULL,PRIMARY KEY(snapshot_id,group_id,segment_id));");
      return new ProcessMemoryWorkspaceStore(directory, db, resources);
    } catch (error) { db.close(); throw error; }
  }
  close(): void { this.db.close(); }
  request(requestId: string): ProcessMemorySnapshot | undefined { const row = this.db.prepare("SELECT body FROM snapshots WHERE request_id=?").get(requestId); return row ? this.parse(row.body) : undefined; }
  private parse(value: unknown): ProcessMemorySnapshot {
    const row = JSON.parse(String(value)) as ProcessMemorySnapshot;
    if (row.format !== PROCESS_MEMORY_WORKSPACE_FORMAT || basename(join(this.root, "..")) !== row.brainId || !Number.isSafeInteger(row.capturedBytes) || !Number.isSafeInteger(row.pageCount)) throw new Error("Memory snapshot index has invalid custody."); return row;
  }
  snapshot(id: string): ProcessMemorySnapshot { const row = this.db.prepare("SELECT body FROM snapshots WHERE id=?").get(memoryId(id)); if (!row) throw new Error("Memory snapshot not found for this brain."); return this.parse(row.body); }
  save(value: ProcessMemorySnapshot): void { this.db.prepare("INSERT INTO snapshots VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET body=excluded.body").run(value.id, value.requestId, JSON.stringify(value)); }
  snapshots(after: string, limit: number): ProcessMemorySnapshot[] { return this.db.prepare("SELECT body FROM snapshots WHERE id>? ORDER BY id LIMIT ?").all(after, limit).map(row => this.parse(row.body)); }
  addSegment(snapshotId: string, value: ProcessMemorySegment): void { this.db.prepare("INSERT INTO segments VALUES(?,?,?,?,?,?,?)").run(snapshotId, value.id, value.ordinal, value.start, value.end, value.name, value.revision); }
  private segmentRow(row: Record<string, unknown>): ProcessMemorySegment { return { id: String(row.id), ordinal: Number(row.ordinal), start: String(row.start), end: String(row.end), name: row.name === null ? null : String(row.name), revision: Number(row.revision) }; }
  segment(snapshotId: string, id: string): ProcessMemorySegment { const row = this.db.prepare("SELECT * FROM segments WHERE snapshot_id=? AND id=?").get(snapshotId, memoryId(id)); if (!row) throw new Error("Memory segment not found in this snapshot."); return this.segmentRow(row); }
  *segments(snapshotId: string, segmentId?: string, groupId?: string): Generator<ProcessMemorySegment> {
    if (segmentId) { yield this.segment(snapshotId, segmentId); return; }
    const rows = groupId ? this.db.prepare("SELECT s.* FROM segments s JOIN group_members m ON m.snapshot_id=s.snapshot_id AND m.segment_id=s.id WHERE s.snapshot_id=? AND m.group_id=? ORDER BY s.ordinal").iterate(snapshotId, groupId)
      : this.db.prepare("SELECT * FROM segments WHERE snapshot_id=? ORDER BY ordinal").iterate(snapshotId);
    for (const row of rows) yield this.segmentRow(row);
  }
  segmentPage(snapshotId: string, after: number, limit: number): ProcessMemorySegment[] { return this.db.prepare("SELECT * FROM segments WHERE snapshot_id=? AND ordinal>=? ORDER BY ordinal LIMIT ?").all(snapshotId, after, limit).map(row => this.segmentRow(row)); }
  name(snapshotId: string, segmentId: string, name: string | null, expected: number): ProcessMemorySegment {
    if (this.db.prepare("UPDATE segments SET name=?,revision=revision+1 WHERE snapshot_id=? AND id=? AND revision=?").run(name, snapshotId, segmentId, expected).changes !== 1) throw new Error("Memory segment name changed; review its current revision."); return this.segment(snapshotId, segmentId);
  }
  *pages(snapshotId: string, segmentId?: string): Generator<ProcessMemorySnapshotPage> {
    const rows = segmentId ? this.db.prepare("SELECT * FROM pages WHERE snapshot_id=? AND segment_id=? ORDER BY ordinal").iterate(snapshotId, segmentId) : this.db.prepare("SELECT * FROM pages WHERE snapshot_id=? ORDER BY ordinal").iterate(snapshotId);
    for (const row of rows) yield { ordinal: Number(row.ordinal), segmentId: String(row.segment_id), address: String(row.address), length: Number(row.length), sha256: String(row.sha256), observedAt: String(row.observed_at) };
  }
  async writePage(snapshotId: string, value: ProcessMemorySnapshotPage, bytes: Buffer): Promise<void> {
    if (bytes.length !== value.length || bytes.length > PROCESS_MEMORY_MAX_BYTES || processMemoryHash(bytes) !== value.sha256) throw new Error("Memory page does not match its exact bytes.");
    const directory = join(this.root, memoryId(snapshotId)); await mkdir(directory, { mode: 0o700 }).catch((error: NodeJS.ErrnoException) => { if (error.code !== "EEXIST") throw error; });
    const info = await lstat(directory); if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Memory page directory is unsafe.");
    await this.resources.reserveWrite(bytes.length + 8192);
    const target = join(directory, `${value.ordinal}-${value.sha256}.data`), temporary = `${target}.partial`, file = await open(temporary, "wx", 0o600);
    try { await file.writeFile(bytes); await file.sync(); }
    catch (error) { try { await file.close(); } finally { await unlink(temporary).catch(() => undefined); } throw error; }
    await file.close();
    try {
      // Ordinal + hash are immutable; no existing committed page is replaced.
      try { await lstat(target); throw new Error("Memory snapshot page already exists."); } catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; }
      await link(temporary, target);
      try { this.db.prepare("INSERT INTO pages VALUES(?,?,?,?,?,?,?)").run(snapshotId, value.ordinal, value.segmentId, value.address, value.length, value.sha256, value.observedAt); }
      catch (error) { await unlink(target).catch(() => undefined); throw error; }
    } finally { await unlink(temporary).catch(() => undefined); }
  }
  async withPage<T>(snapshotId: string, page: ProcessMemorySnapshotPage, work: (bytes: Buffer) => Promise<T> | T): Promise<T> {
    if (!Number.isSafeInteger(page.ordinal) || page.ordinal < 0 || !Number.isSafeInteger(page.length) || page.length < 1 || page.length > PROCESS_MEMORY_MAX_BYTES || !/^[a-f0-9]{64}$/.test(page.sha256)) throw new Error("Invalid retained memory page metadata.");
    const path = join(this.root, memoryId(snapshotId), `${page.ordinal}-${page.sha256}.data`), info = await lstat(path, { bigint: true });
    if (!info.isFile() || info.isSymbolicLink() || info.size !== BigInt(page.length) || await realpath(path) !== path) throw new Error("Retained memory page is missing or changed.");
    const lease = await this.resources.admit(page.length * 8 + 65536, "exact retained DMA page");
    let file: Awaited<ReturnType<typeof open>> | undefined;
    try {
      file = await open(path, constants.O_RDONLY | (process.platform === "win32" ? 0 : constants.O_NOFOLLOW));
      const bytes = Buffer.alloc(page.length); let offset = 0;
      while (offset < bytes.length) { const result = await file.read(bytes, offset, bytes.length - offset, offset); if (!result.bytesRead) throw new Error("Retained memory page ended early."); offset += result.bytesRead; }
      if (fileFence(await file.stat({ bigint: true })) !== fileFence(info) || fileFence(await lstat(path, { bigint: true })) !== fileFence(info) || processMemoryHash(bytes) !== page.sha256) throw new Error("Retained memory page checksum/custody changed.");
      return await work(bytes);
    } finally { try { await file?.close(); } finally { await lease.release(); } }
  }
  contentSha256(snapshot: ProcessMemorySnapshot): string {
    const digest = createHash("sha256");
    digest.update(processMemoryCanonical({ format: snapshot.format, id: snapshot.id, brainId: snapshot.brainId, identity: snapshot.identity ?? null, scope: snapshot.scope, expectedBytes: snapshot.expectedBytes, excludedRegions: snapshot.excludedRegions }));
    for (const segment of this.segments(snapshot.id)) digest.update(processMemoryCanonical({ id: segment.id, ordinal: segment.ordinal, start: segment.start, end: segment.end }));
    for (const page of this.pages(snapshot.id)) digest.update(processMemoryCanonical(page));
    return digest.digest("hex");
  }
  group(snapshotId: string, groupId: string, after = 0, limit = 200): { id: string; name: string; revision: number; segmentIds: string[]; nextAfter?: number } {
    const row = this.db.prepare("SELECT * FROM groups WHERE snapshot_id=? AND id=?").get(snapshotId, groupId); if (!row) throw new Error("Memory segment group not found.");
    const rows = this.db.prepare("SELECT segment_id FROM group_members WHERE snapshot_id=? AND group_id=? ORDER BY segment_id LIMIT ? OFFSET ?").all(snapshotId, groupId, limit + 1, after);
    return { id: groupId, name: String(row.name), revision: Number(row.revision), segmentIds: rows.slice(0, limit).map(row => String(row.segment_id)), ...(rows.length > limit ? { nextAfter: after + limit } : {}) };
  }
  changeGroup(snapshotId: string, id: string, operation: "set" | "add" | "remove" | "delete", name: string | undefined, members: string[], expected: number): unknown {
    this.db.exec("BEGIN IMMEDIATE");
    try {
      const prior = this.db.prepare("SELECT * FROM groups WHERE snapshot_id=? AND id=?").get(snapshotId, id);
      if ((prior ? Number(prior.revision) : 0) !== expected || !prior && operation !== "set") throw new Error("Memory group changed; review its current revision.");
      if (operation === "delete") { this.db.prepare("DELETE FROM group_members WHERE snapshot_id=? AND group_id=?").run(snapshotId, id); this.db.prepare("DELETE FROM groups WHERE snapshot_id=? AND id=?").run(snapshotId, id); }
      else {
        for (const member of members) this.segment(snapshotId, member);
        this.db.prepare("INSERT INTO groups VALUES(?,?,?,?) ON CONFLICT(snapshot_id,id) DO UPDATE SET name=excluded.name,revision=excluded.revision").run(snapshotId, id, name ?? String(prior?.name ?? id), expected + 1);
        if (operation === "set") this.db.prepare("DELETE FROM group_members WHERE snapshot_id=? AND group_id=?").run(snapshotId, id);
        for (const member of members) this.db.prepare(operation === "remove" ? "DELETE FROM group_members WHERE snapshot_id=? AND group_id=? AND segment_id=?" : "INSERT OR IGNORE INTO group_members VALUES(?,?,?)").run(snapshotId, id, member);
      }
      this.db.exec("COMMIT");
    } catch (error) { this.db.exec("ROLLBACK"); throw error; }
    return operation === "delete" ? { id, deleted: true } : this.group(snapshotId, id);
  }
}
