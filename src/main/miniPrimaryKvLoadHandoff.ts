/** Main's pre-stdin publication for the exact reviewed format-8 cold KV Load.
 * The Worker must independently authenticate and consume the row once. */
import { lstatSync, realpathSync } from "node:fs";
import { basename, isAbsolute, join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { pathToFileURL } from "node:url";
import type { WorkingMemoryResourcePlan } from "../shared/types";
import { BrainRepository } from "./brainRepository";
import { EngineSupervisor } from "./engineSupervisor";
import type { MiniConnectedLoadBoundWire, MiniConnectedLoadRequest } from "./miniConnectedLoadHandoff";
import { ResourcePlanner } from "./resourcePlanner";
import { runtimeRamAdmission } from "./runtimeRamAdmission";
import { SharedResourceRegistry } from "./sharedResourceRegistry";
import { sqliteFilename } from "./sqliteFilename";
import { miniTrainingSpillBudget, type MiniTrainingSpillBudget } from "./miniTrainingSpillPlan";

const FORMAT = "omni-main-mini-primary-kv-load-handoff";
const TABLE = "mini_primary_kv_load_handoffs";
const COLUMNS = ["owner", "main_pid", "main_session", "request_id", "ram_epoch", "worker_pid", "descriptor_json"];
const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const REQUEST = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/;
const SHA = /^[a-f0-9]{64}$/;
const SESSION = /^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/;
const FILE_NUMBER = /^(?:0|[1-9][0-9]{0,31})$/;
const positive = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value > 0;
const publishedRequests = new WeakMap<SharedResourceRegistry, Set<string>>();

export interface MiniPrimaryKvLoadDescriptor extends MiniConnectedLoadRequest {
  readonly format: typeof FORMAT;
  readonly version: 1;
  readonly filesystemDeviceId: string;
  readonly engineDirectoryInode: string;
  readonly selectedRootSha256: string;
  readonly nativeArchitectureSha256: string;
  readonly contextTokens: number;
  readonly coldPageBudgetBytes: number;
  readonly primaryStoragePoolBytes: number;
  readonly selectedStoragePolicySha256?: string;
  readonly trainingSpill?: MiniTrainingSpillBudget;
  readonly mainPid: number;
  readonly mainSession: string;
  readonly ramEpoch: number;
  readonly ramBudgetBytes: number;
}

function checkedRequest(value: MiniConnectedLoadRequest): Readonly<MiniConnectedLoadRequest> {
  if (!value || typeof value !== "object" || ![Object.prototype, null].includes(Object.getPrototypeOf(value)) ||
      Reflect.ownKeys(value).length !== 3 || ["brainId", "requestId", "storageDirectory"].some(key => {
        const field = Object.getOwnPropertyDescriptor(value, key);
        return !field?.enumerable || !Object.hasOwn(field, "value");
      })) throw new Error("Primary Mini KV needs its exact bound Load request.");
  const { brainId, requestId, storageDirectory } = value;
  if (typeof brainId !== "string" || !ID.test(brainId) || typeof requestId !== "string" || !REQUEST.test(requestId) ||
      typeof storageDirectory !== "string" || storageDirectory.includes("\0") || !isAbsolute(storageDirectory) ||
      resolve(storageDirectory) !== storageDirectory || basename(storageDirectory) !== brainId)
    throw new Error("Primary Mini KV needs its exact bound Load request and canonical owner path.");
  return Object.freeze({ requestId, brainId, storageDirectory });
}

function ledgerIdentity(registry: SharedResourceRegistry) {
  const path = registry.ledgerPath, info = lstatSync(path, { bigint: true });
  if (!info.isFile() || info.nlink !== 1n || (process.platform !== "win32" &&
      (info.uid !== BigInt(process.getuid!()) || (info.mode & 0o077n) !== 0n)))
    throw new Error("Primary Mini KV needs its own private installation ledger.");
  return { path, resolved: realpathSync(path), dev: info.dev, ino: info.ino };
}

type LedgerIdentity = ReturnType<typeof ledgerIdentity>;
function requireLedger(registry: SharedResourceRegistry, expected: LedgerIdentity): void {
  const live = ledgerIdentity(registry);
  if (live.path !== expected.path || live.resolved !== expected.resolved || live.dev !== expected.dev || live.ino !== expected.ino)
    throw new Error("Primary Mini KV installation ledger changed during the bound Load.");
}

function transaction<T>(registry: SharedResourceRegistry, ledger: LedgerIdentity, operation: (db: DatabaseSync) => T): T {
  requireLedger(registry, ledger);
  const file = sqliteFilename(ledger.resolved);
  // rw opens this existing database only, even if the path is withdrawn.
  const db = new DatabaseSync(file.startsWith("file:") ? `${file}&mode=rw` : `${pathToFileURL(file).href}?mode=rw`);
  try {
    requireLedger(registry, ledger);
    db.exec("PRAGMA busy_timeout=100; PRAGMA synchronous=FULL; BEGIN IMMEDIATE");
    try {
      const result = operation(db);
      requireLedger(registry, ledger);
      db.exec("COMMIT");
      return result;
    } catch (error) { db.exec("ROLLBACK"); throw error; }
  } finally { db.close(); }
}

function requireTable(db: DatabaseSync): void {
  const columns = db.prepare(`PRAGMA table_xinfo(${TABLE})`).all();
  if (columns.length !== COLUMNS.length || columns.some((column, i) => column.name !== COLUMNS[i] ||
      column.type !== ([1, 4, 5].includes(i) ? "INTEGER" : "TEXT") || column.notnull !== 1 ||
      column.dflt_value !== null || column.hidden !== 0 || column.pk !== (i < 4 ? i + 1 : 0)) ||
      db.prepare("SELECT 1 FROM sqlite_schema WHERE type='trigger' AND tbl_name=? LIMIT 1").get(TABLE))
    throw new Error("Primary Mini KV handoff table does not have its exact schema.");
}

function readGrant(db: DatabaseSync, registry: SharedResourceRegistry, brainId: string) {
  const row = db.prepare(`SELECT r.epoch, r.budget, r.maximum, r.mode, o.pool, EXISTS (
    SELECT 1 FROM active_runtime_devices d WHERE d.owner=r.owner
  ) AS accelerator FROM active_runtime_ram r JOIN owners o ON o.owner=r.owner AND o.ram=r.budget
    WHERE r.owner=? AND r.pid=? AND r.session=?`).get(brainId, process.pid, registry.inventorySession);
  const status = registry.status(), live = status.activeRuntimeBudgets.find(owner => owner.brainId === brainId);
  if (status.pendingDeclarations || status.lastError || !row || !positive(row.epoch) || !positive(row.budget) ||
      !positive(row.maximum) || row.budget > row.maximum || !positive(row.pool) || (row.mode !== "auto" && row.mode !== "manual") ||
      registry.activeRuntimeEpoch(brainId) !== row.epoch || row.budget !== live?.budgetBytes || row.mode !== live.mode)
    throw new Error("Primary Mini KV Load needs its actual current Main resource grant.");
  if (row.accelerator !== 0) throw new Error("Primary Mini KV Load requires a CPU-only grant without accelerator declarations.");
  return { epoch: row.epoch, budget: row.budget, maximum: row.maximum, mode: row.mode, pool: row.pool };
}

function rootWitness(path: string) {
  const info = lstatSync(path, { bigint: true });
  if (!info.isFile() || info.nlink !== 1n) throw new Error("Primary Mini KV Load requires its own selected Root file.");
  return [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs].join(":");
}

export async function publishMiniPrimaryKvLoadHandoff(repository: BrainRepository, registry: SharedResourceRegistry,
  planner: ResourcePlanner, plan: WorkingMemoryResourcePlan, wire: MiniConnectedLoadBoundWire): Promise<() => void> {
  if (!(repository instanceof BrainRepository) || !(registry instanceof SharedResourceRegistry) || !(planner instanceof ResourcePlanner))
    throw new Error("Primary Mini KV Load requires its actual Main repository, registry, and planner.");
  const request = checkedRequest(wire.request), { supervisor, workerPid, requireCurrentBoundWire } = wire;
  const { brainId, storageDirectory, requestId } = request;
  const requireWire = () => {
    if (!(supervisor instanceof EngineSupervisor) || !positive(workerPid) || workerPid > 0x7fffffff || workerPid === process.pid ||
        supervisor.pidForBrain(brainId) !== workerPid || typeof requireCurrentBoundWire !== "function" ||
        requireCurrentBoundWire(workerPid, request) !== undefined || supervisor.pidForBrain(brainId) !== workerPid)
      throw new Error("Primary Mini KV Load needs its original synchronous bound worker request.");
  };
  requireWire();
  if (storageDirectory !== repository.brainDirectory(brainId) || planner.root !== repository.root ||
      realpathSync(storageDirectory) !== join(realpathSync(repository.root), brainId))
    throw new Error("Primary Mini KV Load must use the exact repository-managed storage owner.");
  const mainPid = process.pid, mainSession = registry.inventorySession, ledger = ledgerIdentity(registry);
  if (!SESSION.test(mainSession)) throw new Error("Primary Mini KV Load requires its actual Main installation session.");
  const engine = join(storageDirectory, "engine"), rootPath = join(engine, "brain.json"), stamp = rootWitness(rootPath);
  // Pin the resource epoch before the async saved Root and MSS review.
  const connection = new DatabaseSync(sqliteFilename(ledger.resolved), { readOnly: true });
  let pinned: ReturnType<typeof readGrant>;
  try {
    requireLedger(registry, ledger);
    connection.exec("PRAGMA busy_timeout=100");
    pinned = readGrant(connection, registry, brainId);
  } finally { connection.close(); }

  const review = await planner.requireSavedMiniPrimaryKvReview(plan);
  const { filesystemDeviceId, engineDirectoryInode, selectedRootSha256, nativeArchitectureSha256,
    contextTokens, coldPageBudgetBytes, primaryStoragePoolBytes, selectedStoragePolicySha256, trainingSpill } = review;
  if (review.brainId !== brainId || review.brainDirectory !== storageDirectory ||
      !FILE_NUMBER.test(filesystemDeviceId) || !FILE_NUMBER.test(engineDirectoryInode) || !SHA.test(selectedRootSha256) ||
      !SHA.test(nativeArchitectureSha256) || selectedStoragePolicySha256 !== undefined && !SHA.test(selectedStoragePolicySha256) ||
      !positive(contextTokens) || contextTokens < 8 || !Number.isSafeInteger(coldPageBudgetBytes) || coldPageBudgetBytes < 0 ||
      coldPageBudgetBytes % 4096 !== 0 || !positive(primaryStoragePoolBytes) || coldPageBudgetBytes > primaryStoragePoolBytes)
    throw new Error("Primary Mini KV Load does not match the exact repository owner and reviewed geometry.");
  const requireSource = () => {
    const current = lstatSync(engine, { bigint: true });
    if (!current.isDirectory() || String(current.dev) !== filesystemDeviceId || String(current.ino) !== engineDirectoryInode ||
        realpathSync(engine) !== join(realpathSync(repository.root), brainId, "engine") || rootWitness(rootPath) !== stamp)
      throw new Error("Primary Mini KV Load's selected Root or engine directory changed during review.");
  };
  const admission = runtimeRamAdmission(plan);
  if (plan.context.evidence.acceleratorAvailable !== false ||
      !trainingSpill && plan.offload.modelSpillBytes !== 0 || plan.offload.pagedMemoryItems !== 0)
    throw new Error("Primary Mini KV Load needs its original CPU-only cold KV review.");
  if (pinned.mode !== admission.mode || pinned.maximum !== admission.maximumBytes || pinned.budget < admission.minimumBytes)
    throw new Error("Primary Mini KV Load does not match its reviewed RAM grant.");
  if (pinned.pool !== primaryStoragePoolBytes) throw new Error("Primary Mini KV Load needs the exact reviewed primary storage pool.");

  requireWire();
  const key = [brainId, mainPid, mainSession, requestId] as const, once = `${brainId}\0${requestId}`;
  let spent = publishedRequests.get(registry);
  if (!spent) { spent = new Set(); publishedRequests.set(registry, spent); }
  if (spent.has(once)) throw new Error("This Primary Mini KV Load already published its one-shot handoff.");
  const descriptor: MiniPrimaryKvLoadDescriptor = { format: FORMAT, version: 1, ...request, filesystemDeviceId, engineDirectoryInode,
    selectedRootSha256, nativeArchitectureSha256, contextTokens, coldPageBudgetBytes, primaryStoragePoolBytes, mainPid, mainSession,
    ...(selectedStoragePolicySha256 ? { selectedStoragePolicySha256 } : {}),
    ...(trainingSpill ? { trainingSpill: miniTrainingSpillBudget(trainingSpill) } : {}),
    ramEpoch: pinned.epoch, ramBudgetBytes: pinned.budget };
  const json = JSON.stringify(descriptor);
  if (Buffer.byteLength(json, "utf8") > 16 * 1024) throw new Error("Primary Mini KV Load handoff exceeds its bounded envelope.");

  transaction(registry, ledger, db => {
    const live = readGrant(db, registry, brainId);
    if (live.epoch !== pinned.epoch || live.budget !== pinned.budget || live.maximum !== pinned.maximum ||
        live.mode !== pinned.mode || live.pool !== pinned.pool)
      throw new Error("Primary Mini KV Load's current Main resource grant changed during review.");
    const owner = db.prepare(`SELECT s.main_pid FROM managed_process_sessions s JOIN managed_process_owners o ON s.session=o.session
      WHERE s.session=? AND o.owner=?`).get(mainSession, brainId);
    const known = db.prepare("SELECT owner FROM managed_process_inventory WHERE session=? AND pid=?").get(mainSession, workerPid);
    if (owner?.main_pid !== mainPid || known && known.owner !== brainId)
      throw new Error("Primary Mini KV Load needs its original Main managed process owner.");
    db.exec(`CREATE TABLE IF NOT EXISTS ${TABLE}(
      owner TEXT NOT NULL, main_pid INTEGER NOT NULL, main_session TEXT NOT NULL, request_id TEXT NOT NULL,
      ram_epoch INTEGER NOT NULL, worker_pid INTEGER NOT NULL, descriptor_json TEXT NOT NULL,
      PRIMARY KEY(owner,main_pid,main_session,request_id)
    )`);
    requireTable(db);
    if (db.prepare(`SELECT 1 FROM ${TABLE} WHERE owner=? AND main_pid=? AND main_session=? LIMIT 1`).get(brainId, mainPid, mainSession))
      throw new Error("A Primary Mini KV Load handoff is already in use for this Main worker owner.");
    requireWire();
    requireSource();
    db.prepare(`INSERT INTO ${TABLE} VALUES(?,?,?,?,?,?,?)`).run(...key, pinned.epoch, workerPid, json);
  });
  spent.add(once);

  let retired = false;
  return () => {
    if (retired) return;
    transaction(registry, ledger, db => {
      requireTable(db);
      db.prepare(`DELETE FROM ${TABLE} WHERE owner=? AND main_pid=? AND main_session=? AND request_id=?
        AND ram_epoch=? AND worker_pid=? AND descriptor_json=?`).run(...key, pinned.epoch, workerPid, json);
    });
    retired = true;
  };
}
