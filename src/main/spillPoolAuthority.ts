import { createHash, randomUUID } from "node:crypto";
import { constants } from "node:fs";
import { chmod, lstat, mkdtemp, open, realpath, rmdir, statfs, type FileHandle } from "node:fs/promises";
import { dirname, join, relative, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { AuthorizedSpillStorageSnapshot, DeviceResourceSettings, DeviceResourceTopology } from "../shared/deviceResources";
import { spillSelectionSignature } from "./spillSelectionSignature";
import { sqliteFilename } from "./sqliteFilename";
import { adaptiveDiskReserve } from "./diskSpace";
import { checkedImaginationAttemptPointer, checkedImaginationStorageData, type InheritedImaginationStorageData } from "./ultraInheritedImagination";
import { admitWholeBrainCatalogMemory, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";
import { storageServiceBytesPerSecond } from "../shared/memoryTiering";

export interface SpillPoolSelection { selectionId: string; directories: string[]; }
interface PoolRow { pool_id: string; path: string; backing_path: string; device: string; inode: string;
  backing_device: string; backing_inode: string; physical_group: string; rate: number; }
const identifier = (value: string) => typeof value === "string" && /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(value);
const spillAuthorities = new WeakSet<SpillPoolAuthority>(), pendingDataFiles = new WeakSet<PendingMediaDataFile>();
const pendingDataKey = {};
const retentionColumns = ["token", "owner", "operation_id", "intent_sha256", "namespace", "ordinal", "role", "pool_id", "path", "directory_dev", "directory_ino", "identity", "state"] as const;
type RetentionRow = { token: string; owner: string; operation_id: string; intent_sha256: string; namespace: string;
  ordinal: number; role: string; pool_id: string | null; path: string; directory_dev: string; directory_ino: string; identity: string | null; state: string };
type DataFileIdentity = readonly [bigint, bigint, bigint, bigint, bigint, bigint];
type PendingDataBinding = { row: Readonly<RetentionRow>; engine: string; engineIdentity: readonly [bigint, bigint];
  identity: DataFileIdentity; logicalPath: string; sha256: string };
type PendingDataInventory = { engine: string; engineIdentity: readonly [bigint, bigint]; owner: string; operation: string;
  selections: Array<{ ordinal: number; row: Readonly<RetentionRow> | null; file?: PendingMediaDataFile }> };
const dataIdentity = (value: { dev: bigint; ino: bigint; size: bigint; mtimeNs: bigint; ctimeNs: bigint; nlink: bigint }): DataFileIdentity =>
  [value.dev, value.ino, value.size, value.mtimeNs, value.ctimeNs, value.nlink];
const sameDataIdentity = (a: DataFileIdentity, b: DataFileIdentity): boolean => a.every((value, index) => value === b[index]);

/** Existing local authority only. No JSON, inherited old token or PID issues it. */
export function requireSpillPoolAuthority(value: unknown): SpillPoolAuthority {
  if (!(value instanceof SpillPoolAuthority) || !spillAuthorities.has(value)) throw new Error("Pending media needs the actual installation-local spill authority.");
  return value;
}

/** A sealed FILE-DATA binding, never Source/neural/dispatch permission. */
export class PendingMediaDataFile {
  readonly #authority: SpillPoolAuthority;
  readonly path: string;
  readonly relativePath: string;
  readonly bytes: number;
  readonly sha256: string;
  constructor(key: object, authority: SpillPoolAuthority, binding: PendingDataBinding) {
    if (key !== pendingDataKey) throw new Error("Pending media DATA files have no caller issuer.");
    this.#authority = requireSpillPoolAuthority(authority);
    this.path = binding.row.path; this.relativePath = binding.logicalPath;
    this.bytes = Number(binding.identity[2]); this.sha256 = binding.sha256;
    pendingDataFiles.add(this); Object.freeze(this);
  }
  async requireCurrent(options: WholeBrainCatalogReadOptions): Promise<void> {
    await this.#authority.requirePendingMediaDataFile(pendingDataKey, this, options);
  }
  async copyTo(destination: string, options: WholeBrainCatalogReadOptions & { checkDisk(bytes: number): Promise<void> }): Promise<void> {
    await this.#authority.copyPendingMediaDataFile(pendingDataKey, this, destination, options);
  }
}

/** Installation-local authority. Never serialized into a brain or .omni bundle. */
export class SpillPoolAuthority {
  private readonly database: DatabaseSync;
  readonly #pendingData = new WeakMap<PendingMediaDataFile, PendingDataBinding>();
  readonly #pendingInventories = new WeakMap<readonly PendingMediaDataFile[], PendingDataInventory>();
  readonly #dataReadClose = new Set<FileHandle>();
  #activeDataReads = 0;
  constructor(ledgerPath: string) {
    this.database = new DatabaseSync(sqliteFilename(ledgerPath));
    this.database.exec(`PRAGMA busy_timeout=5000;
      CREATE TABLE IF NOT EXISTS drive_pools(pool_id TEXT PRIMARY KEY,path TEXT UNIQUE NOT NULL,backing_path TEXT NOT NULL,device TEXT NOT NULL,inode TEXT NOT NULL,backing_device TEXT NOT NULL,backing_inode TEXT NOT NULL,physical_group TEXT NOT NULL,rate INTEGER NOT NULL);
      CREATE TABLE IF NOT EXISTS drive_access(owner TEXT NOT NULL,pool_id TEXT NOT NULL,PRIMARY KEY(owner,pool_id));
      CREATE TABLE IF NOT EXISTS drive_selections(token TEXT NOT NULL,pool_id TEXT NOT NULL,PRIMARY KEY(token,pool_id));
      CREATE TABLE IF NOT EXISTS drive_selection_claims(token TEXT PRIMARY KEY,owner TEXT NOT NULL,selection TEXT NOT NULL);`);
    this.database.exec("CREATE TABLE IF NOT EXISTS spill_volumes(device TEXT PRIMARY KEY,physical_group TEXT NOT NULL)");
    spillAuthorities.add(this);
  }
  close(): void {
    if (this.#activeDataReads || this.#dataReadClose.size) throw new Error("Spill authority still owns actual pending-media file close ACKs.");
    this.database.close();
  }

  /** Close-only retry of failed original read exits, never old permission. */
  async retirePendingMediaDataReads(): Promise<void> {
    requireSpillPoolAuthority(this);
    for (const input of this.#dataReadClose) { await input.close(); this.#dataReadClose.delete(input); }
  }

  private retentionRow(owner: string, operation: string, ordinal: number, optionsBytes: number): RetentionRow | undefined {
    if (!this.database.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='native_media_data_retention'").get()) return undefined;
    const sizes = this.database.prepare(`SELECT ${retentionColumns.map(name => `LENGTH(CAST(${name} AS BLOB)) AS ${name}`).join(",")} FROM native_media_data_retention WHERE owner=? AND operation_id=? AND ordinal=? LIMIT 2`)
      .all(owner, operation, ordinal) as unknown as Array<Record<string, number | null>>;
    if (sizes.length > 1) throw new Error("Pending media ordinal has conflicting retained allocation custody.");
    if (!sizes.length) return undefined;
    const required = Object.values(sizes[0]!).reduce<number>((sum, bytes) => sum + (bytes ?? 0), 0);
    if (!Number.isSafeInteger(required) || required * 24 + 65536 > optionsBytes) throw new Error("Pending media retained descriptor grew beyond its admitted extent.");
    return this.database.prepare(`SELECT ${retentionColumns.join(",")} FROM native_media_data_retention WHERE owner=? AND operation_id=? AND ordinal=?`)
      .get(owner, operation, ordinal) as unknown as RetentionRow | undefined;
  }

  private async pendingDataAccess(row: Readonly<RetentionRow>, engine: string, engineIdentity: readonly [bigint, bigint]): Promise<void> {
    requireSpillPoolAuthority(this);
    const root = await lstat(engine, { bigint: true });
    if (!root.isDirectory() || root.isSymbolicLink() || root.dev !== engineIdentity[0] || root.ino !== engineIdentity[1] || await realpath(engine) !== resolve(engine))
      throw new Error("Pending media lost its exact selected local engine.");
    const current = this.retentionRow(row.owner, row.operation_id, row.ordinal, 65536 + retentionColumns.reduce((sum, name) => sum + String(row[name] ?? "").length * 96, 0));
    if (!current || retentionColumns.some(name => current[name] !== row[name])) throw new Error("Pending media changed its original retained allocation row.");
    let grantIdentity: string | undefined;
    const grantFields = ["pool_id", "path", "backing_path", "device", "inode", "backing_device", "backing_inode", "physical_group"] as const;
    if (row.pool_id !== null) {
      const grant = this.database.prepare("SELECT p.* FROM drive_pools p JOIN drive_access a USING(pool_id) WHERE a.owner=? AND p.pool_id=?")
        .get(row.owner, row.pool_id) as unknown as PoolRow | undefined;
      if (!grant || dirname(row.path) === grant.backing_path || dirname(dirname(row.path)) !== grant.backing_path)
        throw new Error("Pending media awaits its current local picker/access grant.");
      grantIdentity = JSON.stringify(grantFields.map(name => grant[name]));
      const selected = await lstat(grant.path, { bigint: true }), backing = await lstat(grant.backing_path, { bigint: true });
      if (!selected.isDirectory() || selected.isSymbolicLink() || !backing.isDirectory() || backing.isSymbolicLink() ||
          await realpath(grant.path) !== resolve(grant.path) || await realpath(grant.backing_path) !== resolve(grant.backing_path) ||
          String(selected.dev) !== grant.device || String(selected.ino) !== grant.inode ||
          String(backing.dev) !== grant.backing_device || String(backing.ino) !== grant.backing_inode)
        throw new Error("Pending media local drive identity changed; choose the actual folder again.");
    } else if (!/^state\/live-substrate-cache\/[a-f0-9]{32}\/media-(?:codec|activity)\/[a-f0-9]{32}\.activity$/.test(relative(engine, row.path).split("\\").join("/"))) {
      throw new Error("Pending media local backing is outside its exact original brain-owned activity namespace.");
    }
    const parent = await lstat(dirname(row.path), { bigint: true });
    if (!parent.isDirectory() || parent.isSymbolicLink() || String(parent.dev) !== row.directory_dev || String(parent.ino) !== row.directory_ino ||
        await realpath(dirname(row.path)) !== resolve(dirname(row.path))) throw new Error("Pending media lost its exact original backing directory.");
    // Re-read after every filesystem await. An old grant or cached row cannot
    // survive a real access revocation while deciding this NEW read.
    const fresh = this.retentionRow(row.owner, row.operation_id, row.ordinal, 65536 + retentionColumns.reduce((sum, name) => sum + String(row[name] ?? "").length * 96, 0));
    const currentGrant = row.pool_id === null ? undefined : this.database.prepare("SELECT p.* FROM drive_pools p JOIN drive_access a USING(pool_id) WHERE a.owner=? AND p.pool_id=?")
      .get(row.owner, row.pool_id) as unknown as PoolRow | undefined;
    if (!fresh || retentionColumns.some(name => fresh[name] !== row[name]) || row.pool_id !== null &&
        (!currentGrant || JSON.stringify(grantFields.map(name => currentGrant[name])) !== grantIdentity))
      throw new Error("Pending media access changed during file admission.");
  }

  private async withPendingData<T>(binding: PendingDataBinding, options: WholeBrainCatalogReadOptions,
    consume: (input: FileHandle, current: () => Promise<void>) => Promise<T>): Promise<T> {
    await admitWholeBrainCatalogMemory(options, 196608, "pending media external bounded DATA read");
    await this.pendingDataAccess(binding.row, binding.engine, binding.engineIdentity);
    const input = await open(binding.row.path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
    this.#activeDataReads++;
    const current = async (): Promise<void> => {
      options.signal?.throwIfAborted();
      await this.pendingDataAccess(binding.row, binding.engine, binding.engineIdentity);
      const opened = await input.stat({ bigint: true }), named = await lstat(binding.row.path, { bigint: true });
      if (!opened.isFile() || !named.isFile() || named.isSymbolicLink() || opened.nlink !== 1n || named.nlink !== 1n ||
          !sameDataIdentity(dataIdentity(opened), binding.identity) || !sameDataIdentity(dataIdentity(named), binding.identity))
        throw new Error("Pending media DATA no longer has its original sealed no-follow FD/name.");
    };
    try { await current(); const value = await consume(input, current); await current(); return value; }
    finally {
      this.#dataReadClose.add(input); this.#activeDataReads--;
      await input.close(); this.#dataReadClose.delete(input); // Original handle stays held if close RETURN ACK fails.
    }
  }

  async pendingMediaDataFiles(engine: string, attempt: unknown, declarations: ReadonlyMap<number, Readonly<InheritedImaginationStorageData>>,
    localLogicalPaths: ReadonlySet<string>, options: WholeBrainCatalogReadOptions): Promise<readonly PendingMediaDataFile[]> {
    requireSpillPoolAuthority(this); await this.retirePendingMediaDataReads();
    const record = checkedImaginationAttemptPointer(attempt).record;
    const namespace = `inherited-imagination/${record.rootExecutionId}/${record.rootActionId}`;
    const root = await lstat(engine, { bigint: true }), result: PendingMediaDataFile[] = [];
    if (!root.isDirectory() || root.isSymbolicLink() || await realpath(engine) !== resolve(engine)) throw new Error("Pending media has no real local engine.");
    const engineIdentity = [root.dev, root.ino] as const;
    const inventory: PendingDataInventory = { engine, engineIdentity, owner: record.rootBrainId, operation: record.operationId, selections: [] };
    for (const original of declarations.values()) {
      const declared = checkedImaginationStorageData(original, attempt);
      if (declared.logicalPath === null || localLogicalPaths.has(declared.logicalPath)) continue;
      await admitWholeBrainCatalogMemory(options, 196608 + declarations.size * 4096, "pending media retained external DATA descriptors");
      const size = this.database.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='native_media_data_retention'").get()
        ? this.database.prepare(`SELECT ${retentionColumns.map(name => `LENGTH(CAST(${name} AS BLOB)) AS ${name}`).join(",")} FROM native_media_data_retention WHERE owner=? AND operation_id=? AND ordinal=?`)
          .get(record.rootBrainId, record.operationId, declared.ordinal) as Record<string, number | null> | undefined : undefined;
      if (!size) {
        if (["planned", "retired"].includes(declared.state)) {
          inventory.selections.push({ ordinal: declared.ordinal, row: null }); continue; // No bytes claimed from these DATA states.
        }
        throw new Error("Pending media has no current local backing custody; original bytes were not silently omitted.");
      }
      const descriptorBytes = Object.values(size).reduce<number>((sum, bytes) => sum + (bytes ?? 0), 0) * 24 + 65536;
      await admitWholeBrainCatalogMemory(options, descriptorBytes + 196608 + declarations.size * 4096, "pending media exact retained backing row");
      const selected = this.retentionRow(record.rootBrainId, record.operationId, declared.ordinal, descriptorBytes);
      if (!selected || selected.intent_sha256 !== record.intentSha256 || selected.namespace !== namespace || selected.role !== declared.role ||
          selected.ordinal !== declared.ordinal || !["prepared", "bound"].includes(selected.state)) throw new Error("Pending media retained row has another original attempt/role.");
      const row = Object.freeze({ ...selected });
      const selection: PendingDataInventory["selections"][number] = { ordinal: declared.ordinal, row };
      inventory.selections.push(selection);
      await this.pendingDataAccess(row, engine, engineIdentity);
      let before;
      try { before = await lstat(row.path, { bigint: true }); }
      catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT" && row.state === "prepared" && row.identity === null) continue; throw error; }
      if (row.state !== "bound" || row.identity !== `${before.dev}:${before.ino}` || !before.isFile() || before.isSymbolicLink() || before.nlink !== 1n ||
          before.size < 0n || before.size > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error("Pending media backing is uncertain/unbound; retain it without inventing a read owner.");
      const binding: PendingDataBinding = { row, engine, engineIdentity, identity: dataIdentity(before),
        logicalPath: `${namespace}/${declared.logicalPath}`, sha256: "" };
      binding.sha256 = await this.withPendingData(binding, options, async (input, current) => {
        const checksum = createHash("sha256"), scratch = Buffer.alloc(65536); let offset = 0;
        while (offset < Number(before.size)) {
          await current();
          const read = await input.read(scratch, 0, Math.min(scratch.length, Number(before.size) - offset), offset);
          if (!read.bytesRead) throw new Error("Pending media backing ended before its exact extent.");
          checksum.update(scratch.subarray(0, read.bytesRead)); offset += read.bytesRead;
        }
        return checksum.digest("hex");
      });
      const file = new PendingMediaDataFile(pendingDataKey, this, binding);
      this.#pendingData.set(file, binding); result.push(file); selection.file = file;
    }
    const issued = Object.freeze(result);
    this.#pendingInventories.set(issued, inventory);
    await this.requirePendingMediaDataFiles(issued, options);
    return issued;
  }

  async requirePendingMediaDataFiles(files: readonly PendingMediaDataFile[], options: WholeBrainCatalogReadOptions): Promise<void> {
    requireSpillPoolAuthority(this);
    const inventory = this.#pendingInventories.get(files);
    if (!inventory) throw new Error("Pending media DATA inventory has no actual local read custody.");
    for (const selection of inventory.selections) {
      if (selection.file) { await selection.file.requireCurrent(options); continue; }
      if (selection.row === null) {
        if (this.retentionRow(inventory.owner, inventory.operation, selection.ordinal, 65536))
          throw new Error("Pending media original no-backing census changed before publication.");
        continue;
      }
      await this.pendingDataAccess(selection.row, inventory.engine, inventory.engineIdentity);
      try { await lstat(selection.row.path); }
      catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") continue; throw error; }
      throw new Error("Pending media backing appeared after its original prepared/absent census.");
    }
  }

  async pendingMediaNoBacking(files: readonly PendingMediaDataFile[], options: WholeBrainCatalogReadOptions): Promise<ReadonlyArray<Readonly<{ ordinal: number; role: "canvas" | "encoded"; logicalPath: string }>>> {
    const inventory = this.#pendingInventories.get(files);
    if (!inventory) throw new Error("No-backing DATA has no actual original local census.");
    await admitWholeBrainCatalogMemory(options, 196608 + inventory.selections.length * 4096, "pending media no-backing snapshot DATA");
    await this.requirePendingMediaDataFiles(files, options);
    const result: Array<Readonly<{ ordinal: number; role: "canvas" | "encoded"; logicalPath: string }>> = [];
    for (const entry of inventory.selections) {
      if (entry.file || entry.row === null) continue;
      if (entry.row.state !== "prepared" || entry.row.identity !== null || !["canvas", "encoded"].includes(entry.row.role))
        throw new Error("No-backing DATA cannot manufacture an unknown allocation fate.");
      result.push(Object.freeze({ ordinal: entry.ordinal, role: entry.row.role as "canvas" | "encoded", logicalPath: `intermediates/${entry.ordinal}.activity` }));
    }
    return Object.freeze(result.sort((a, b) => a.ordinal - b.ordinal));
  }

  async requirePendingMediaDataFile(key: object, file: PendingMediaDataFile, options: WholeBrainCatalogReadOptions): Promise<void> {
    const binding = this.#pendingData.get(file);
    if (key !== pendingDataKey || !pendingDataFiles.has(file) || !binding) throw new Error("Pending media file has no actual local read binding.");
    await this.withPendingData(binding, options, async (input, current) => {
      const checksum = createHash("sha256"), scratch = Buffer.alloc(65536); let offset = 0;
      while (offset < file.bytes) {
        await current(); const read = await input.read(scratch, 0, Math.min(scratch.length, file.bytes - offset), offset);
        if (!read.bytesRead) throw new Error("Pending media sealed DATA ended before its original extent.");
        checksum.update(scratch.subarray(0, read.bytesRead)); offset += read.bytesRead;
      }
      if (checksum.digest("hex") !== binding.sha256) throw new Error("Pending media raw DATA differs from its original capture.");
    });
  }

  async copyPendingMediaDataFile(key: object, file: PendingMediaDataFile, destination: string,
    options: WholeBrainCatalogReadOptions & { checkDisk(bytes: number): Promise<void> }): Promise<void> {
    const binding = this.#pendingData.get(file);
    if (key !== pendingDataKey || !pendingDataFiles.has(file) || !binding) throw new Error("Pending media copy has no actual local read binding.");
    await options.checkDisk(file.bytes);
    await this.withPendingData(binding, options, async (input, current) => {
      const output = await open(destination, constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL | (constants.O_NOFOLLOW ?? 0), 0o600);
      this.#activeDataReads++;
      try {
        const checksum = createHash("sha256"), scratch = Buffer.alloc(65536); let offset = 0;
        while (offset < file.bytes) {
          await current(); const read = await input.read(scratch, 0, Math.min(scratch.length, file.bytes - offset), offset);
          if (!read.bytesRead) throw new Error("Pending media copy ended before its original extent.");
          checksum.update(scratch.subarray(0, read.bytesRead));
          let written = 0;
          while (written < read.bytesRead) {
            const count = await output.write(scratch, written, read.bytesRead - written, offset + written);
            if (!count.bytesWritten) throw new Error("Pending media DATA copy made no progress.");
            written += count.bytesWritten;
          }
          offset += read.bytesRead;
        }
        if (checksum.digest("hex") !== binding.sha256) throw new Error("Pending media copy changed its original raw DATA seal.");
        await output.sync(); await current();
      } finally {
        this.#dataReadClose.add(output); this.#activeDataReads--;
        await output.close(); this.#dataReadClose.delete(output);
      }
    }); // Failed partial destination is retained under the actual caller's installation custody.
  }

  async observeVolumes(topology: DeviceResourceTopology): Promise<void> {
    const rates: Array<{ row: PoolRow; rate: number }> = [];
    for (const device of topology.devices) {
      if (device.kind !== "storage" || !device.poolDirectory || device.readOnly || device.memoryGroupId === "darwin:storage-unverified") continue;
      const rate = storageServiceBytesPerSecond(device);
      if (rate === null) continue;
      const row = this.database.prepare("SELECT * FROM drive_pools WHERE path=?").get(device.poolDirectory) as unknown as PoolRow | undefined;
      if (!row || row.physical_group !== device.memoryGroupId || row.device !== device.filesystemDeviceId) continue;
      try {
        const root = await lstat(row.path, { bigint: true }), backing = await lstat(row.backing_path, { bigint: true });
        if (!root.isDirectory() || root.isSymbolicLink() || !backing.isDirectory() || backing.isSymbolicLink()
          || dirname(row.backing_path) !== row.path || String(root.dev) !== row.device || String(root.ino) !== row.inode
          || String(backing.dev) !== row.backing_device || String(backing.ino) !== row.backing_inode) continue;
        rates.push({ row, rate: Math.max(1, Math.floor(rate)) });
      } catch { /* A missing/replaced drive is not new authority or a zero-speed reading. */ }
    }
    this.transaction(() => {
      for (const device of topology.devices) {
        if (device.kind !== "storage" || !device.filesystemDeviceId || device.memoryGroupId === "darwin:storage-unverified") continue;
        this.database.prepare("INSERT OR REPLACE INTO spill_volumes VALUES(?,?)").run(device.filesystemDeviceId, device.memoryGroupId);
      }
      for (const { row, rate } of rates) this.database.prepare(`UPDATE drive_pools SET rate=?
        WHERE pool_id=? AND path=? AND device=? AND inode=? AND backing_device=? AND backing_inode=? AND physical_group=?`)
        .run(rate, row.pool_id, row.path, row.device, row.inode, row.backing_device, row.backing_inode, row.physical_group);
    });
  }

  async planningSnapshot(settings: DeviceResourceSettings, topology: DeviceResourceTopology,
    context: { brainId?: string; selectionId?: string; primaryDirectory: string }): Promise<AuthorizedSpillStorageSnapshot> {
    const rows = (context.brainId
      ? this.database.prepare("SELECT p.* FROM drive_pools p JOIN drive_access a USING(pool_id) WHERE a.owner=?").all(context.brainId)
      : this.database.prepare("SELECT p.* FROM drive_pools p JOIN drive_selections s USING(pool_id) WHERE s.token=?").all(context.selectionId ?? "")) as unknown as PoolRow[];
    const has = (name: string) => Boolean(this.database.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?").get(name));
    if (has("files") !== has("leases")) throw new Error("Shared storage accounting is incomplete.");
    const count = (value: unknown): number => { const result = Number(value ?? 0); if (!Number.isSafeInteger(result) || result < 0) throw new Error("Storage accounting exceeds exact integer range."); return result; };
    const scalar = (sql: string, ...args: Array<string | number>): number => count(Object.values(this.database.prepare(sql).get(...args) ?? {})[0]);
    const primary = topology.devices.find((device) => device.poolDirectory === context.primaryDirectory)?.memoryGroupId;
    if (!primary) throw new Error("Primary checkpoint volume identity is unavailable.");
    const groups = new Map<string, AuthorizedSpillStorageSnapshot["groups"][number]>();
    for (const path of settings.storageDirectories) {
      const grant = rows.find((row) => row.path === path);
      if (!grant) throw new Error("Choose the requested spill folders on this device before using their capacity.");
      const directory = await lstat(path, { bigint: true });
      const backing = await lstat(grant.backing_path, { bigint: true });
      if (!directory.isDirectory() || directory.isSymbolicLink() || !backing.isDirectory() || backing.isSymbolicLink()
        || String(directory.dev) !== grant.device || String(directory.ino) !== grant.inode
        || String(backing.dev) !== grant.backing_device || String(backing.ino) !== grant.backing_inode) throw new Error("A selected spill folder changed; select it again.");
      const device = topology.devices.find((entry) => entry.poolDirectory === path);
      if (!device || device.filesystemDeviceId !== grant.device || device.memoryGroupId !== grant.physical_group) throw new Error("Selected spill volume identity changed after discovery.");
      const id = "storage:" + createHash("sha256").update(path).digest("hex").slice(0, 24);
      const choice = settings.allocations.find((entry) => entry.deviceId === id) ?? { deviceId: id, enabled: true, mode: "auto" as const, percent: 90, autoIncrease: false };
      if (!choice.enabled || !settings.allowStorageSpill) continue;
      const stats = await statfs(path, { bigint: true });
      const freeBytes = count(stats.bavail * stats.bsize);
      const available = Math.max(0, freeBytes - adaptiveDiskReserve({ diskTotalBytes: count(stats.blocks * stats.bsize), diskFreeBytes: freeBytes }));
      let ceiling = Math.floor(available * choice.percent / 100);
      if (context.brainId && has("drive_limits")) {
        const previous = this.database.prepare("SELECT ceiling,signature FROM drive_limits WHERE owner=? AND pool_id=?").get(context.brainId, grant.pool_id) as { ceiling: number; signature: string } | undefined;
        if (previous?.signature === spillSelectionSignature(choice)) ceiling = choice.autoIncrease && settings.autoIncreaseStorage ? Math.max(previous.ceiling, ceiling) : previous.ceiling;
      }
      if (has("drive_limits") && has("owners")) ceiling = Math.max(ceiling, scalar("SELECT COALESCE(MAX(l.ceiling),0) FROM drive_limits l JOIN drive_pools p USING(pool_id) JOIN owners o ON o.owner=l.owner WHERE p.physical_group=? AND l.owner<>?", grant.physical_group, context.brainId ?? ""));
      const existing = groups.get(grant.physical_group);
      groups.set(grant.physical_group, { physicalGroup: grant.physical_group, ceilingBytes: Math.max(existing?.ceilingBytes ?? 0, ceiling),
        availableBytes: Math.max(existing?.availableBytes ?? 0, available), allocatedBytes: 0, pendingBytes: 0,
        unmaterializedPromiseBytes: 0, ownerBytes: 0, primaryVolume: grant.physical_group === primary,
        allocationUnitBytes: Math.max(existing?.allocationUnitBytes ?? 0, count(stats.bsize), process.platform === "win32" ? 65536 : 4096) });
    }
    const fileWhere = "(pool_group=? OR (pool_group IS NULL AND EXISTS(SELECT 1 FROM spill_volumes v WHERE v.physical_group=? AND v.device=substr(f.identity,1,instr(f.identity,':')-1))))";
    if (has("files")) {
      const columns = new Set((this.database.prepare("PRAGMA table_info(files)").all() as Array<{ name: string }>).map((row) => row.name));
      if (!columns.has("pool_group") || !columns.has("physical")) throw new Error("Start the current worker to update storage accounting before extending capacity.");
      for (const group of groups.values()) {
        group.allocatedBytes = scalar(`SELECT COALESCE(SUM(bytes),0) FROM files f WHERE ${fileWhere}`, group.physicalGroup, group.physicalGroup);
        group.unmaterializedPromiseBytes = scalar(`SELECT COALESCE(SUM(MAX(0,bytes-physical)),0) FROM files f WHERE ${fileWhere}`, group.physicalGroup, group.physicalGroup);
        group.pendingBytes = scalar("SELECT COALESCE(SUM(bytes),0) FROM leases WHERE kind='spill' AND state='pending' AND (pool_group=? OR pool_group IS NULL)", group.physicalGroup);
        group.ownerBytes = context.brainId ? scalar(`SELECT COALESCE(SUM(bytes),0) FROM files f WHERE ${fileWhere} AND identity IN (SELECT identity FROM leases WHERE owner=?)`, group.physicalGroup, group.physicalGroup, context.brainId) : 0;
      }
    }
    return { authorized: true, groups: [...groups.values()],
      largestSharedPoolBytes: has("owners") ? scalar("SELECT COALESCE(MAX(pool),0) FROM owners") : 0,
      sharedUsedBytes: has("files") ? scalar("SELECT COALESCE(SUM(bytes),0) FROM files") : 0,
      sharedPendingBytes: has("leases") ? scalar("SELECT COALESCE(SUM(bytes),0) FROM leases WHERE kind='spill' AND state='pending'") : 0,
      ownerBytes: has("files") && context.brainId ? scalar("SELECT COALESCE(SUM(bytes),0) FROM files WHERE identity IN (SELECT identity FROM leases WHERE owner=?)", context.brainId) : 0 };
  }

  private transaction<T>(operation: () => T): T {
    this.database.exec("BEGIN IMMEDIATE");
    try { const value = operation(); this.database.exec("COMMIT"); return value; }
    catch (error) { this.database.exec("ROLLBACK"); throw error; }
  }

  /** Call only with actual native-directory-dialog results and observed topology. */
  async selected(directories: string[], topology: DeviceResourceTopology, brainId?: string,
    assertCurrent?: () => Promise<void>): Promise<SpillPoolSelection> {
    if (brainId !== undefined && !identifier(brainId)) throw new Error("Invalid spill owner.");
    const token = randomUUID();
    const pools: PoolRow[] = [];
    for (const supplied of directories) {
      const path = await realpath(supplied);
      const root = await lstat(path, { bigint: true });
      if (!root.isDirectory() || root.isSymbolicLink()) throw new Error("Select a real drive directory.");
      const observed = topology.devices.find((value) => value.kind === "storage" && value.poolDirectory === path);
      if (!observed || observed.readOnly || !observed.memoryGroupId || observed.memoryGroupId === "darwin:storage-unverified") throw new Error("Selected drive identity must be verified before granting spill access.");
      if (observed.filesystemDeviceId !== String(root.dev)) throw new Error("Selected filesystem changed after discovery; select the drive again.");
      let row = this.database.prepare("SELECT * FROM drive_pools WHERE path=?").get(path) as unknown as PoolRow | undefined;
      if (row) {
        const backing = await lstat(row.backing_path, { bigint: true });
        if (!backing.isDirectory() || backing.isSymbolicLink() || dirname(row.backing_path) !== path
          || row.device !== String(root.dev) || row.inode !== String(root.ino)
          || row.backing_device !== String(backing.dev) || row.backing_inode !== String(backing.ino)
          || row.physical_group !== observed.memoryGroupId) throw new Error("The selected spill root changed. Choose a new empty folder on this drive; existing backing data remains untouched.");
        // Keep an existing verified rate when a fresh discovery did not probe.
        row = { ...row, physical_group: observed.memoryGroupId, rate: Math.floor(storageServiceBytesPerSecond(observed) ?? row.rate) };
      } else {
        if (assertCurrent) await assertCurrent();
        const backingPath = await mkdtemp(join(path, ".omni-spill-"));
        try {
          await chmod(backingPath, 0o700);
          const backing = await lstat(backingPath, { bigint: true });
          row = { pool_id: randomUUID(), path, backing_path: backingPath, device: String(root.dev), inode: String(root.ino),
            backing_device: String(backing.dev), backing_inode: String(backing.ino), physical_group: observed.memoryGroupId,
            rate: Math.floor(storageServiceBytesPerSecond(observed) ?? 0) };
          if (assertCurrent) await assertCurrent();
          this.database.prepare("INSERT INTO drive_pools VALUES(?,?,?,?,?,?,?,?,?)").run(...Object.values(row));
        } catch (error) { await rmdir(backingPath).catch(() => undefined); throw error; }
      }
      pools.push(row);
    }
    if (assertCurrent) await assertCurrent();
    this.transaction(() => {
      for (const row of pools) {
        this.database.prepare("UPDATE drive_pools SET physical_group=?,rate=? WHERE pool_id=?").run(row.physical_group, row.rate, row.pool_id);
        if (brainId) this.database.prepare("INSERT OR IGNORE INTO drive_access VALUES(?,?)").run(brainId, row.pool_id);
        else this.database.prepare("INSERT INTO drive_selections VALUES(?,?)").run(token, row.pool_id);
      }
    });
    return { selectionId: token, directories: pools.map((row) => row.path) };
  }

  claim(selectionId: string, brainId: string, requestedDirectories: readonly string[]): void {
    if (!identifier(selectionId) || !identifier(brainId)) throw new Error("Invalid local spill selection.");
    this.transaction(() => {
      const previous = this.database.prepare("SELECT owner,selection FROM drive_selection_claims WHERE token=?").get(selectionId) as { owner: string; selection: string } | undefined;
      if (previous) {
        const claimed = JSON.parse(previous.selection) as Array<{ pool_id: string; path: string }>;
        if (previous.owner !== brainId || claimed.length !== requestedDirectories.length || new Set(requestedDirectories).size !== claimed.length
          || claimed.some((row) => !requestedDirectories.includes(row.path)
            || !this.database.prepare("SELECT 1 FROM drive_access WHERE owner=? AND pool_id=?").get(brainId, row.pool_id))) {
          throw new Error("The spill selection was claimed elsewhere, changed, or revoked; choose it again.");
        }
        return; // Exact same local operation/owner; no new authority is granted.
      }
      const rows = this.database.prepare("SELECT p.pool_id,p.path FROM drive_pools p JOIN drive_selections s USING(pool_id) WHERE s.token=?").all(selectionId) as Array<{ pool_id: string; path: string }>;
      if (!rows.length || rows.length !== requestedDirectories.length
        || new Set(requestedDirectories).size !== rows.length || rows.some((row) => !requestedDirectories.includes(row.path))) throw new Error("The spill selection does not match the requested directories; choose them again.");
      for (const row of rows) this.database.prepare("INSERT OR IGNORE INTO drive_access VALUES(?,?)").run(brainId, row.pool_id);
      this.database.prepare("INSERT INTO drive_selection_claims VALUES(?,?,?)").run(selectionId, brainId, JSON.stringify(rows));
      this.database.prepare("DELETE FROM drive_selections WHERE token=?").run(selectionId);
    });
  }
}
