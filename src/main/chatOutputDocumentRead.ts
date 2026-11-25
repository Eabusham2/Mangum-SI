/** A real admitted current outer-document read, not reply-byte accounting. */
import { constants, fstatSync, lstatSync, type BigIntStats } from "node:fs";
import { open, type FileHandle } from "node:fs/promises";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { ChatOutputReceiveSource } from "./chatOutputReceive";
import { HostReceiveRamLease, SharedResourceRegistry, type HostReceiveMemoryReading } from "./sharedResourceRegistry";
import { ToolPermissionStore } from "./toolPermissionStore";
import { sqliteFilename } from "./sqliteFilename";

const key = {}, issued = new WeakSet<ChatOutputDocumentRead>();
type Kind = "conversation" | "activity" | "permissions";
type Held = { path: string; handle: FileHandle; stat?: BigIntStats; closed?: boolean };
const count = (value: unknown): number => {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) throw new Error("Chat document census has no exact safe byte count.");
  return value;
};
const same = (a: BigIntStats, b: BigIntStats) => a.dev === b.dev && a.ino === b.ino && a.birthtimeNs === b.birthtimeNs &&
  a.size === b.size && a.mtimeNs === b.mtimeNs && a.ctimeNs === b.ctimeNs;

export class ChatOutputDocumentRead {
  #files: Held[] = [];
  #databases = new Map<Kind, DatabaseSync>();
  #metadata?: HostReceiveRamLease;
  #read?: HostReceiveRamLease;
  #document?: Held;
  #body?: Buffer;
  #sourcesClosed = false;
  #closed = false;
  #preparing = false;
  constructor(issuer: object, readonly source: ChatOutputReceiveSource, readonly permissions: ToolPermissionStore,
    private readonly registry: SharedResourceRegistry, private readonly workerPid: number,
    private readonly reading: () => Promise<HostReceiveMemoryReading>, private readonly requireOwner: () => void) {
    if (issuer !== key || !(source instanceof ChatOutputReceiveSource) || !(permissions instanceof ToolPermissionStore) ||
        !(registry instanceof SharedResourceRegistry)) throw new Error("Current chat document needs its actual receive/policy/resource owners.");
    issued.add(this);
    for (const field of ["source", "permissions"]) Object.defineProperty(this, field, { writable: false, configurable: false });
  }
  private require(): void {
    if (!issued.has(this) || this.#closed || this.#sourcesClosed) throw new Error("Chat document source has no active issued read boundary.");
    this.source.require(); this.requireOwner();
    for (const file of this.#files) {
      if (file.closed || !file.stat) throw new Error("Chat document retains an incomplete source descriptor.");
      const actual = fstatSync(file.handle.fd, { bigint: true }), named = lstatSync(file.path, { bigint: true });
      if (!actual.isFile() || named.isSymbolicLink() || !same(file.stat, actual) || !same(file.stat, named))
        throw new Error("Current chat document changed during its admitted source read.");
    }
  }
  private async file(path: string): Promise<Held> {
    this.require(); const handle = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
    const held: Held = { path, handle }; this.#files.push(held);
    held.stat = fstatSync(handle.fd, { bigint: true }); this.require(); return held;
  }
  private async databaseSource(kind: Kind, path: string): Promise<DatabaseSync> {
    await this.file(path); this.require();
    const database = new DatabaseSync(sqliteFilename(path), { readOnly: true }); this.#databases.set(kind, database);
    database.exec("PRAGMA query_only=ON; PRAGMA cache_size=-128; PRAGMA temp_store=FILE; BEGIN;");
    this.require(); return database;
  }
  async prepare(): Promise<void> {
    if (this.#preparing || this.#read || this.#sourcesClosed) throw new Error("Chat document already owns its read/admission attempt.");
    this.#preparing = true;
    try {
      this.require();
      // Source/FD/SQLite-header scratch is admitted before any database opens.
      this.#metadata = await this.registry.reserveHostReceive(this.source.target.brainId, this.workerPid, 0, 2097152, this.reading, () => this.require());
      this.require(); this.#document = await this.file(join(this.source.brainDirectory, "brain.json"));
      const conversation = await this.databaseSource("conversation", join(this.source.brainDirectory, "conversation", "ledger.sqlite3"));
      const activity = await this.databaseSource("activity", join(this.source.brainDirectory, "activity", "ledger.sqlite3"));
      const permissions = await this.databaseSource("permissions", this.permissions.chatOutputReadPath());
      const scalar = (database: DatabaseSync, sql: string, ...args: Array<string | number>) => count(database.prepare(sql).get(...args)?.bytes ?? 0);
      // octet_length reads encoded column length from SQLite metadata rather
      // than materializing payload_json before the real allowance exists.
      let bytes = count(Number(this.#document.stat!.size));
      bytes += scalar(conversation, "SELECT COALESCE(SUM(n),0) AS bytes FROM (SELECT octet_length(payload_json) AS n FROM entries ORDER BY sequence DESC LIMIT 200)");
      bytes += scalar(conversation, "SELECT COALESCE(SUM(octet_length(key)+octet_length(value)),0) AS bytes FROM meta");
      bytes += scalar(activity, "SELECT COALESCE(SUM(n),0) AS bytes FROM (SELECT octet_length(payload_json) AS n FROM journal_entries ORDER BY sequence DESC LIMIT 101)");
      bytes += scalar(activity, "SELECT COALESCE(SUM(n),0) AS bytes FROM (SELECT octet_length(payload_json) AS n FROM training_source_current ORDER BY sequence DESC LIMIT 101)");
      bytes += scalar(activity, "SELECT COALESCE(SUM(octet_length(key)+octet_length(value)),0) AS bytes FROM meta");
      bytes += scalar(activity, "SELECT COALESCE(SUM(n),0) AS bytes FROM (SELECT octet_length(source_name) AS n FROM training_source_current WHERE learned_records>0 ORDER BY learned_records DESC,imported_at DESC,sequence DESC LIMIT 1)");
      bytes += scalar(permissions, "SELECT COALESCE(SUM(octet_length(tool_id)+octet_length(label)+octet_length(level)+octet_length(updated_at)+256),0) AS bytes FROM tool_permissions WHERE brain_id=?", this.source.target.brainId);
      const forecast = count(count(bytes) * 64 + 2097152);
      this.require(); this.#read = await this.registry.reserveHostReceive(this.source.target.brainId, this.workerPid,
        count(Number(this.#document.stat!.size)), forecast, this.reading, () => this.require());
      this.require();
    } catch (error) {
      if (error instanceof Error) Object.assign(error, { chatDocumentReadPending: true, retirementOwner: this });
      throw error;
    } finally { this.#preparing = false; }
  }
  database(kind: Kind): DatabaseSync {
    this.require(); this.#read?.requireHeld();
    const database = this.#databases.get(kind);
    if (!this.#read || !database) throw new Error("Rich chat hydration requires its actual precomputed RAM lease.");
    return database;
  }
  async document(): Promise<string> {
    this.require(); if (!this.#read || !this.#document || this.#body) throw new Error("Chat document requires one actual admitted materialization.");
    const bytes = count(Number(this.#document.stat!.size));
    this.#body = Buffer.allocUnsafeSlow(bytes); this.#read.bindBacking(this.#body);
    for (let offset = 0; offset < bytes;) {
      this.require(); const read = await this.#document.handle.read(this.#body, offset, Math.min(32768, bytes - offset), offset);
      this.require(); if (!read.bytesRead) throw new Error("Current chat document ended before its exact source boundary.");
      offset += read.bytesRead;
    }
    this.require(); return new TextDecoder("utf-8", { fatal: true }).decode(this.#body);
  }
  requireAdmitted(): void { this.require(); if (!this.#read) throw new Error("Current chat document has no actual rich-data admission."); }
  async closeSources(): Promise<void> {
    if (!issued.has(this)) throw new Error("Chat document cleanup has another owner.");
    for (const database of this.#databases.values()) if (database.isOpen) database.close();
    for (const file of [...this.#files].reverse()) if (!file.closed) { await file.handle.close(); file.closed = true; }
    this.#sourcesClosed = true;
  }
  async close(): Promise<void> {
    if (!issued.has(this)) throw new Error("Chat document retirement has another owner.");
    if (this.#closed) return;
    await this.closeSources(); await this.#read?.endAllocationPhase(); await this.#metadata?.endAllocationPhase();
    this.#body = undefined; this.#closed = true;
  }
}

export function issueChatOutputDocumentRead(source: ChatOutputReceiveSource, permissions: ToolPermissionStore,
  registry: SharedResourceRegistry, workerPid: number, reading: () => Promise<HostReceiveMemoryReading>, requireOwner: () => void): ChatOutputDocumentRead {
  return new ChatOutputDocumentRead(key, source, permissions, registry, workerPid, reading, requireOwner);
}
