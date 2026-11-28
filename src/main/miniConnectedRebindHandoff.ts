/** Main-only publication to the dedicated connected Mini staging Worker. A
 * source review, request-shaped data, or fitted CPU capacity is not a grant. */
import { createHash } from "node:crypto";
import { lstatSync, realpathSync, type BigIntStats } from "node:fs";
import { lstat, opendir, realpath } from "node:fs/promises";
import { basename, dirname, isAbsolute, join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { pathToFileURL } from "node:url";
import type { StandardHardwareTier, SystemRamMode } from "../shared/types";
import { EngineSupervisor, type ConnectedMiniLoadWire } from "./engineSupervisor";
import { readSavedMiniConnectedCheckpoint, type MiniConnectedPausedSelection } from "./miniConnectedRuntimePlan";
import { SharedResourceRegistry } from "./sharedResourceRegistry";
import { sqliteFilename } from "./sqliteFilename";
import { admitWholeBrainCatalogMemory, readWholeBrainCatalogMetadata, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";

const FORMAT = "omni-main-mini-connected-rebind-handoff", TABLE = "mini_connected_rebind_handoffs";
const TABLE_FIELDS = ["owner", "main_pid", "main_session", "request_id", "ram_epoch", "worker_pid", "descriptor_json"];
const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/, REQUEST = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/;
const SHA = /^[a-f0-9]{64}$/, STAGING = /^\.connected-mini-import-[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const VOLUME = /^[0-9]{1,32}$/, SESSION = /^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/;
const TIERS = ["micro", "personal", "gpu", "workstation"] as const;
const NATIVE_ROOT = "engine/brain.json", MANIFEST = "engine/mini-connected-sources/mini-connected-sources.json";
const WINDOW = 65_536;
const number = (v: unknown): v is number => typeof v === "number" && Number.isSafeInteger(v) && v > 0;
const pid = (v: unknown): v is number => number(v) && v <= 0x7fffffff;
const text = (v: unknown, pattern: RegExp): v is string => typeof v === "string" && pattern.test(v);
const path = (v: unknown): v is string => typeof v === "string" && v.length <= 4096 && isAbsolute(v) && resolve(v) === v && !v.includes("\0");
const nodeStamp = (v: BigIntStats) => `${v.dev}:${v.ino}:${v.mode}:${v.uid}`;
const stamp = (v: BigIntStats) => `${nodeStamp(v)}:${v.nlink}:${v.size}:${v.mtimeNs}:${v.ctimeNs}`;
type Row = Record<string, unknown>;

function exact(value: unknown, keys: readonly string[], label: string): Row {
  if (!value || typeof value !== "object" || ![Object.prototype, null].includes(Object.getPrototypeOf(value)) ||
      Reflect.ownKeys(value).length !== keys.length || keys.some(key => {
        const field = Object.getOwnPropertyDescriptor(value, key); return !field?.enumerable || !Object.hasOwn(field, "value");
      })) throw new Error(`Connected Mini Rebind ${label} has unexpected fields.`);
  return value as Row;
}

export interface MiniConnectedRebindResources {
  readonly executionDevice: "cpu";
  readonly filesystemDeviceId: string;
  readonly systemRamMode: SystemRamMode;
  readonly systemRamBudgetBytes: number;
  readonly sharedStoragePoolBytes: number;
  readonly requiredRamBytes: number;
  readonly requiredStorageBytes: number;
}
export interface MiniConnectedRebindInput {
  readonly repositoryRoot: string;
  readonly currentDirectory: string;
  readonly originDirectory: string;
  readonly storageDirectory: string;
  readonly sourceBrainId: string;
  readonly brainId: string;
  readonly sourceCurrentRootSha256: string;
  readonly sourceOriginRootSha256: string;
  readonly sourcePause?: MiniConnectedPausedSelection;
  readonly resources: MiniConnectedRebindResources;
}
export interface PreparedMiniConnectedRebindHandoff extends MiniConnectedRebindInput {
  readonly hardwareTier: StandardHardwareTier;
  readonly filesystemDeviceId: string;
  readonly originalArchitectureSha256: string;
  readonly workerAdmissionIssued: false;
}
export interface MiniConnectedRebindDescriptor {
  readonly format: typeof FORMAT;
  readonly version: 1;
  readonly operation: "rebind";
  readonly executionDevice: "cpu";
  readonly brainId: string;
  readonly sourceBrainId: string;
  readonly storageDirectory: string;
  readonly sourceCurrentRootSha256: string;
  readonly sourceOriginRootSha256: string;
  readonly filesystemDeviceId: string;
  readonly hardwareTier: StandardHardwareTier;
  readonly mainPid: number;
  readonly mainSession: string;
  readonly requestId: string;
  readonly ramEpoch: number;
  readonly workerPid: number;
  readonly ramBudgetBytes: number;
  readonly requiredRamBytes: number;
  readonly storagePoolBytes: number;
  readonly requiredStorageBytes: number;
}

function checkedInput(input: MiniConnectedRebindInput): MiniConnectedRebindInput {
  const request = exact(input, ["repositoryRoot", "currentDirectory", "originDirectory", "storageDirectory", "sourceBrainId", "brainId",
    "sourceCurrentRootSha256", "sourceOriginRootSha256", "resources",
    ...(input && Object.hasOwn(input, "sourcePause") ? ["sourcePause"] : [])], "input");
  const r = exact(request.resources, ["executionDevice", "filesystemDeviceId", "systemRamMode", "systemRamBudgetBytes",
    "sharedStoragePoolBytes", "requiredRamBytes", "requiredStorageBytes"], "resource review");
  if (r.executionDevice !== "cpu" || !text(r.filesystemDeviceId, VOLUME) || r.systemRamMode !== "auto" && r.systemRamMode !== "manual" ||
      !number(r.systemRamBudgetBytes) || !number(r.sharedStoragePoolBytes) || !number(r.requiredRamBytes) || !number(r.requiredStorageBytes) ||
      r.requiredRamBytes > r.systemRamBudgetBytes || r.requiredStorageBytes > r.sharedStoragePoolBytes) {
    throw new Error("Connected Mini Rebind needs its original bounded CPU and primary-volume resource review.");
  }
  if (!text(request.brainId, ID) || !text(request.sourceBrainId, ID) || request.brainId.toUpperCase() === request.sourceBrainId.toUpperCase() ||
      !path(request.repositoryRoot) || !path(request.storageDirectory) || !path(request.currentDirectory) || !path(request.originDirectory) ||
      !text(request.sourceCurrentRootSha256, SHA) || !text(request.sourceOriginRootSha256, SHA)) {
    throw new Error("Connected Mini Rebind needs distinct old/new owners and its two exact source Roots and paths.");
  }
  const area = dirname(dirname(request.storageDirectory));
  if (dirname(area) !== request.repositoryRoot || !STAGING.test(basename(area)) ||
      request.storageDirectory !== join(area, "rebound", request.brainId) ||
      request.currentDirectory !== join(area, "current", request.sourceBrainId) || request.originDirectory !== join(area, "origin", request.sourceBrainId))
    throw new Error("Connected Mini Rebind must use the exact private repository current/origin and absent rebound target scopes.");
  const paused = Object.hasOwn(request, "sourcePause") ? exact(request.sourcePause, ["rootSha256", "checkpointId", "manifestSha256"], "paused source") : undefined;
  if (paused && (paused.rootSha256 !== request.sourceCurrentRootSha256 || !text(paused.checkpointId, /^[a-f0-9]{32}$/) ||
      !text(paused.manifestSha256, SHA))) throw new Error("Connected Mini Rebind pause lost its exact original Root or cursor.");
  return Object.freeze({ ...request, resources: Object.freeze({ ...r }),
    ...(paused ? { sourcePause: Object.freeze({ ...paused }) } : {}) }) as unknown as MiniConnectedRebindInput;
}

function own(info: BigIntStats): boolean { return process.platform === "win32" || info.uid === BigInt(process.getuid!()); }

function requireAbsent(path: string): void {
  try { lstatSync(path); } catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return; throw error; }
  throw new Error("Connected Mini Rebind requires its absent private target.");
}

class PrivateSources {
  readonly anchors = new Map<string, string>();
  readonly entries = new Map<string, BigIntStats>();
  private allowance = WINDOW;
  constructor(readonly input: MiniConnectedRebindInput, readonly options: WholeBrainCatalogReadOptions) {
    const { repositoryRoot, currentDirectory, originDirectory, storageDirectory, resources } = input;
    const area = dirname(dirname(storageDirectory));
    for (const path of [repositoryRoot, area, dirname(currentDirectory), dirname(originDirectory), dirname(storageDirectory)]) {
      const info = lstatSync(path, { bigint: true });
      if (!info.isDirectory() || realpathSync(path) !== path || !own(info) ||
          path === area && process.platform !== "win32" && (info.mode & 0o077n) !== 0n)
        throw new Error("Connected Mini Rebind needs canonical owned private staging directories.");
      if (info.dev.toString() !== resources.filesystemDeviceId) throw new Error("Connected Mini Rebind primary volume differs from its measurement.");
      this.anchors.set(path, nodeStamp(info));
    }
    requireAbsent(storageDirectory);
  }
  async walk(path: string, directory: boolean): Promise<void> {
    this.options.signal?.throwIfAborted();
    const info = await lstat(path, { bigint: true });
    if ((directory ? !info.isDirectory() : !info.isFile() || info.nlink !== 1n) || !own(info) ||
        info.dev.toString() !== this.input.resources.filesystemDeviceId || await realpath(path) !== path)
      throw new Error("Connected Mini Rebind source has a linked, foreign-volume, or unowned recursive path.");
    this.allowance += 512 + 8 * Buffer.byteLength(path);
    if (directory || this.entries.size % 128 === 0)
      await admitWholeBrainCatalogMemory(this.options, this.allowance, "Connected Mini private Rebind source witness");
    this.entries.set(path, info);
    if (!directory) return;
    for await (const entry of await opendir(path)) {
      if (/[\\\0:]/.test(entry.name) || entry.name === "." || entry.name === "..")
        throw new Error("Connected Mini Rebind source has an unsafe recursive name.");
      await this.walk(join(path, entry.name), entry.isDirectory());
    }
  }
  requireAnchors(): void {
    this.options.signal?.throwIfAborted();
    for (const [path, before] of this.anchors) if (nodeStamp(lstatSync(path, { bigint: true })) !== before || realpathSync(path) !== path)
      throw new Error("Connected Mini Rebind staging owner changed after preparation.");
    requireAbsent(this.input.storageDirectory);
  }
  requireMetadata(paths: readonly string[]): void {
    this.requireAnchors();
    for (const path of paths) {
      const original = this.entries.get(path);
      if (!original || stamp(lstatSync(path, { bigint: true })) !== stamp(original) || realpathSync(path) !== path)
        throw new Error("Connected Mini Rebind selected source metadata changed after preparation.");
    }
  }
  async current(): Promise<void> {
    this.requireAnchors();
    for (const [path, original] of this.entries) {
      this.options.signal?.throwIfAborted();
      const observed = await lstat(path, { bigint: true }).catch((error: NodeJS.ErrnoException) => { if (error.code !== "ENOENT") throw error; });
      if (!observed || stamp(observed) !== stamp(original)) throw new Error("Connected Mini Rebind owned source changed after preparation.");
    }
    this.requireAnchors();
  }
  async readMetadata(path: string, sha256?: string) {
    const info = this.entries.get(path);
    if (!info?.isFile() || info.size <= 0 || info.size * 12n + BigInt(WINDOW) > BigInt(this.input.resources.requiredRamBytes))
      throw new Error("Connected Mini Rebind selected source metadata exceeds its reviewed CPU RAM envelope.");
    try { return await readWholeBrainCatalogMetadata(path, this.options, sha256 === undefined ? undefined : { bytes: Number(info.size), sha256 }); }
    catch (error) {
      this.options.signal?.throwIfAborted();
      throw new Error("Connected Mini Rebind source Root or graph receipt changed during reviewed metadata read.", { cause: error });
    }
  }
}

type LedgerPin = Readonly<{ path: string; canonical: string; identity: string }>;
function ledgerPin(registry: SharedResourceRegistry): LedgerPin {
  const path = registry.ledgerPath, info = lstatSync(path, { bigint: true });
  if (!info.isFile() || info.nlink !== 1n || !own(info) || process.platform !== "win32" && (info.mode & 0o077n) !== 0n)
    throw new Error("Connected Mini Rebind needs its private owned installation ledger.");
  return { path, canonical: realpathSync(path), identity: nodeStamp(info) };
}
interface Review {
  registry: SharedResourceRegistry;
  ledger: LedgerPin;
  source: PrivateSources;
  pins: readonly Readonly<{ path: string; sha256: string }>[];
}
const reviews = new WeakMap<PreparedMiniConnectedRebindHandoff, Review>();
const published = new WeakMap<SharedResourceRegistry, Set<string>>();
const spentChildren = new WeakMap<EngineSupervisor, Set<number>>();
const hash = (raw: Uint8Array) => createHash("sha256").update(raw).digest("hex");
function requireLedger(review: Review): void {
  const current = ledgerPin(review.registry);
  if (current.path !== review.ledger.path || current.canonical !== review.ledger.canonical || current.identity !== review.ledger.identity)
    throw new Error("Connected Mini Rebind installation ledger changed after Main preparation.");
}

export async function prepareMiniConnectedRebindHandoff(registry: SharedResourceRegistry, input: MiniConnectedRebindInput,
  options: WholeBrainCatalogReadOptions = {}): Promise<PreparedMiniConnectedRebindHandoff> {
  if (!(registry instanceof SharedResourceRegistry)) throw new Error("Connected Mini Rebind needs its actual installation resource registry.");
  options.signal?.throwIfAborted();
  const selected = checkedInput(input), ledger = ledgerPin(registry), source = new PrivateSources(selected, options);
  const currentPath = join(selected.currentDirectory, NATIVE_ROOT), originPath = join(selected.originDirectory, NATIVE_ROOT);
  const currentManifest = join(selected.currentDirectory, MANIFEST), originManifest = join(selected.originDirectory, MANIFEST);
  await source.walk(selected.currentDirectory, true);
  await source.walk(selected.originDirectory, true);
  // Check the supplied receipts against the actual Root bytes before doing
  // full native reads. The same retained graph and first application state
  // are independently verified through the existing saved-owner reader.
  await source.readMetadata(currentPath, selected.sourceCurrentRootSha256);
  await source.readMetadata(originPath, selected.sourceOriginRootSha256);
  const current = await readSavedMiniConnectedCheckpoint(selected.currentDirectory, selected.sourceBrainId, options, selected.sourcePause);
  const origin = await readSavedMiniConnectedCheckpoint(selected.originDirectory, selected.sourceBrainId, options);
  const liveDescriptor = await source.readMetadata(currentManifest), bornDescriptor = await source.readMetadata(originManifest);
  const native = liveDescriptor.value as { hardwareTier?: StandardHardwareTier; sha256?: string; graphId?: string;
    regions?: { sourceId: string }[] } | undefined;
  if (current.metadataSha256 !== selected.sourceCurrentRootSha256 || origin.metadataSha256 !== selected.sourceOriginRootSha256 ||
      !liveDescriptor.raw.equals(bornDescriptor.raw) || native?.graphId !== selected.sourceBrainId || !native.hardwareTier || !TIERS.includes(native.hardwareTier) ||
      native.sha256 !== current.connectedMini.architectureSha256 || native.sha256 !== origin.connectedMini.architectureSha256 ||
      origin.connectedMini.selectedRegions?.length || !origin.connectedMini.applicationState ||
      native.regions?.some(region => region.sourceId.toUpperCase() === selected.brainId.toUpperCase())) {
    throw new Error("Connected Mini Rebind needs both exact source Roots from the same original graph and first application selection.");
  }
  const pins = [{ path: currentPath, sha256: current.metadataSha256 }, { path: originPath, sha256: origin.metadataSha256 },
    { path: currentManifest, sha256: hash(liveDescriptor.raw) }, { path: originManifest, sha256: hash(bornDescriptor.raw) }];
  const review = { registry, ledger, source, pins };
  await source.current(); requireLedger(review);
  const prepared = Object.freeze({ ...selected, hardwareTier: native.hardwareTier, originalArchitectureSha256: native.sha256,
    filesystemDeviceId: selected.resources.filesystemDeviceId, workerAdmissionIssued: false as const });
  reviews.set(prepared, review);
  return prepared;
}

function requireTable(db: DatabaseSync): void {
  const columns = db.prepare(`PRAGMA table_info(${TABLE})`).all();
  if (columns.length !== TABLE_FIELDS.length || columns.some((column, i) => column.name !== TABLE_FIELDS[i] ||
      column.type !== ([1, 4, 5].includes(i) ? "INTEGER" : "TEXT") || column.notnull !== 1 || column.dflt_value !== null || column.pk !== (i < 4 ? i + 1 : 0)) ||
      db.prepare("SELECT type FROM sqlite_schema WHERE name=?").get(TABLE)?.type !== "table" ||
      db.prepare("SELECT 1 FROM sqlite_schema WHERE type='trigger' AND tbl_name=? LIMIT 1").get(TABLE))
    throw new Error("Connected Mini Rebind installation table has the wrong one-shot schema.");
}

function transaction<T>(review: Review, work: (db: DatabaseSync) => T): T {
  requireLedger(review);
  const filename = sqliteFilename(review.ledger.canonical);
  const db = new DatabaseSync(filename.startsWith("file:") ? `${filename}&mode=rw` : `${pathToFileURL(filename).href}?mode=rw`);
  try {
    requireLedger(review);
    db.exec("PRAGMA busy_timeout=100; PRAGMA synchronous=FULL; BEGIN IMMEDIATE");
    try {
      const result = work(db); requireLedger(review); db.exec("COMMIT"); return result;
    } catch (error) { db.exec("ROLLBACK"); throw error; }
  } finally { db.close(); }
}

function requireGrant(db: DatabaseSync, registry: SharedResourceRegistry, prepared: PreparedMiniConnectedRebindHandoff, epoch: number) {
  const grant = db.prepare(`SELECT r.budget,r.maximum,r.mode,r.epoch,o.pool,EXISTS (
    SELECT 1 FROM active_runtime_devices d WHERE d.owner=r.owner AND d.epoch=r.epoch
  ) AS device FROM active_runtime_ram r JOIN owners o ON o.owner=r.owner AND o.ram=r.budget
    WHERE r.owner=? AND r.pid=? AND r.session=? AND r.epoch=?`).get(prepared.brainId, process.pid, registry.inventorySession, epoch);
  const status = registry.status(), active = status.activeRuntimeBudgets.find(row => row.brainId === prepared.brainId);
  if (!grant || registry.activeRuntimeEpoch(prepared.brainId) !== epoch || status.pendingDeclarations || status.lastError ||
      grant.budget !== active?.budgetBytes || grant.mode !== active?.mode)
    throw new Error("Connected Mini Rebind needs its exact current Main-issued grant and epoch.");
  if (grant.device !== 0) throw new Error("Connected Mini Rebind needs a CPU-only grant with no accelerator declarations.");
  const r = prepared.resources;
  if (!number(grant.budget) || !number(grant.maximum) || grant.budget > grant.maximum || grant.budget < r.requiredRamBytes ||
      grant.maximum > r.systemRamBudgetBytes || grant.mode !== r.systemRamMode)
    throw new Error("Connected Mini Rebind cannot fit its existing reviewed RAM grant.");
  if (!number(grant.pool) || grant.pool < r.requiredStorageBytes || grant.pool > r.sharedStoragePoolBytes)
    throw new Error("Connected Mini Rebind cannot fit its existing reviewed storage grant.");
  return { ramBudgetBytes: grant.budget, storagePoolBytes: grant.pool };
}

/** Hook for the original dedicated staging request, before writing to Worker
 * stdin. The return value retires only this exact row if it still exists. */
export async function publishMiniConnectedRebindHandoff(handoff: unknown, wire: ConnectedMiniLoadWire, expectedRamEpoch: number): Promise<() => void> {
  const prepared = handoff as PreparedMiniConnectedRebindHandoff, review = reviews.get(prepared);
  if (!review) throw new Error("Connected Mini Rebind needs the original Main preparation, not decoded plan data.");
  const original = exact(wire.request, ["requestId", "brainId", "storageDirectory"], "wire request");
  if (!text(original.requestId, REQUEST) || original.brainId !== prepared.brainId || original.storageDirectory !== prepared.storageDirectory || !number(expectedRamEpoch))
    throw new Error("Connected Mini Rebind lost its exact request, target owner, or reviewed epoch.");
  const request = Object.freeze({ requestId: original.requestId, brainId: prepared.brainId, storageDirectory: prepared.storageDirectory });
  const { supervisor, workerPid, requireCurrentBoundWire } = wire, { registry, source } = review;
  const requireWire = () => {
    if (!(supervisor instanceof EngineSupervisor) || !supervisor.miniConnectedRebindStage || !pid(workerPid) || workerPid === process.pid ||
        supervisor.pidForBrain(request.brainId) !== workerPid || typeof requireCurrentBoundWire !== "function" ||
        requireCurrentBoundWire(workerPid, request) !== undefined || supervisor.pidForBrain(request.brainId) !== workerPid)
      throw new Error("Connected Mini Rebind needs its original dedicated stage Worker and pending request.");
  };
  requireWire(); requireLedger(review);
  for (const pin of review.pins) await source.readMetadata(pin.path, pin.sha256);
  await source.current(); requireWire();
  const mainPid = process.pid, mainSession = registry.inventorySession;
  if (!pid(mainPid) || !text(mainSession, SESSION)) throw new Error("Connected Mini Rebind needs its exact managed Main launch.");
  const key = [request.brainId, mainPid, mainSession, request.requestId] as const;
  const once = `${request.brainId}\0${request.requestId}`;
  let issued = published.get(registry);
  if (!issued) { issued = new Set(); published.set(registry, issued); }
  if (issued.has(once)) throw new Error("This exact Connected Mini Rebind request already published its one-shot handoff.");
  let children = spentChildren.get(supervisor);
  if (!children) { children = new Set(); spentChildren.set(supervisor, children); }
  const metadataPaths = review.pins.map(pin => pin.path);
  const descriptorJson = transaction(review, db => {
    const grant = requireGrant(db, registry, prepared, expectedRamEpoch);
    const owner = db.prepare(`SELECT s.main_pid FROM managed_process_sessions s JOIN managed_process_owners o ON o.session=s.session
      WHERE s.session=? AND o.owner=?`).get(mainSession, request.brainId);
    const known = db.prepare("SELECT owner FROM managed_process_inventory WHERE session=? AND pid=?").get(mainSession, workerPid);
    if (owner?.main_pid !== mainPid || known && known.owner !== request.brainId)
      throw new Error("Connected Mini Rebind cannot borrow another managed process owner's Worker.");
    db.exec(`CREATE TABLE IF NOT EXISTS ${TABLE}(
      owner TEXT NOT NULL, main_pid INTEGER NOT NULL, main_session TEXT NOT NULL, request_id TEXT NOT NULL,
      ram_epoch INTEGER NOT NULL, worker_pid INTEGER NOT NULL, descriptor_json TEXT NOT NULL,
      PRIMARY KEY(owner,main_pid,main_session,request_id)
    )`);
    requireTable(db);
    if (db.prepare(`SELECT 1 FROM ${TABLE} WHERE owner=? AND main_pid=? AND main_session=? LIMIT 1`).get(...key.slice(0, 3)))
      throw new Error("A Connected Mini Rebind handoff is already in use for this managed Worker.");
    if (children.has(workerPid)) throw new Error("Connected Mini Rebind has already used this dedicated stage Worker; retry with a fresh child.");
    const descriptor: MiniConnectedRebindDescriptor = { format: FORMAT, version: 1, operation: "rebind", executionDevice: "cpu",
      ...request, sourceBrainId: prepared.sourceBrainId, sourceCurrentRootSha256: prepared.sourceCurrentRootSha256, sourceOriginRootSha256: prepared.sourceOriginRootSha256,
      filesystemDeviceId: prepared.filesystemDeviceId, hardwareTier: prepared.hardwareTier, mainPid, mainSession, workerPid, ramEpoch: expectedRamEpoch, ...grant,
      requiredRamBytes: prepared.resources.requiredRamBytes, requiredStorageBytes: prepared.resources.requiredStorageBytes };
    const body = JSON.stringify(descriptor);
    if (Buffer.byteLength(body, "utf8") > 16 * 1024) throw new Error("Connected Mini Rebind handoff exceeds its bounded envelope.");
    source.requireMetadata(metadataPaths); requireWire();
    db.prepare(`INSERT INTO ${TABLE} VALUES(?,?,?,?,?,?,?)`).run(...key, expectedRamEpoch, workerPid, body);
    return body;
  });
  issued.add(once);
  children.add(workerPid);
  let retired = false;
  return () => {
    if (retired) return;
    transaction(review, db => {
      requireTable(db);
      db.prepare(`DELETE FROM ${TABLE} WHERE owner=? AND main_pid=? AND main_session=? AND request_id=?
        AND ram_epoch=? AND worker_pid=? AND descriptor_json=?`).run(...key, expectedRamEpoch, workerPid, descriptorJson);
    });
    retired = true;
  };
}
