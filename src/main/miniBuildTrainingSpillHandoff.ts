/** One-shot Main authority for a Mini Build's model/training storage.
 * A native Root need not exist yet. The initializing document, durable Build
 * plan, born descriptor and exact private Worker wire own this admission.
 */
import { createHash } from "node:crypto";
import { lstatSync, readFileSync, realpathSync } from "node:fs";
import { basename, isAbsolute, join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { pathToFileURL } from "node:url";
import type { BrainConfig, WorkingMemoryResourcePlan } from "../shared/types";
import { BrainRepository } from "./brainRepository";
import { BuildInitializationPlanStore } from "./buildInitializationPlan";
import { EngineSupervisor } from "./engineSupervisor";
import type { MiniConnectedLoadBoundWire } from "./miniConnectedLoadHandoff";
import { validateMiniNativeArchitectureDescriptor } from "./miniNativeArchitecture";
import { ResourcePlanner } from "./resourcePlanner";
import { runtimeRamAdmission } from "./runtimeRamAdmission";
import { SharedResourceRegistry } from "./sharedResourceRegistry";
import { sqliteFilename } from "./sqliteFilename";

const TABLE = "mini_build_training_spill_handoffs";
const COLUMNS = ["owner", "main_pid", "main_session", "request_id", "ram_epoch", "worker_pid", "descriptor_json"];
const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const REQUEST = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/;
const SESSION = /^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/;
const published = new WeakMap<SharedResourceRegistry, Set<string>>();
const positive = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value > 0;
const object = (value: unknown): Record<string, unknown> | undefined => value !== null && typeof value === "object" && !Array.isArray(value)
  ? value as Record<string, unknown> : undefined;
// IEEE-754 tags keep this private seal identical in Main and Python even
// when their ordinary JSON printers choose different exponent spellings.
const sealed = (value: unknown): unknown => {
  if (value === null || value === undefined) return ["null"];
  if (typeof value === "number") {
    if (!Number.isFinite(value)) throw new Error("Mini Build source contains a nonfinite number.");
    const bits = Buffer.allocUnsafe(8); bits.writeDoubleBE(value); return ["number", bits.toString("hex")];
  }
  if (typeof value === "string" || typeof value === "boolean") return [typeof value, value];
  if (Array.isArray(value)) return ["array", value.map(sealed)];
  if (object(value)) return ["object", Object.entries(value as Record<string, unknown>).filter(([, part]) => part !== undefined)
    .sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, part]) => [key, sealed(part)])];
  throw new Error("Mini Build source contains a non-data value.");
};
const sha = (value: unknown): string => createHash("sha256").update(JSON.stringify(sealed(value))).digest("hex");

function ledgerIdentity(registry: SharedResourceRegistry) {
  const path = registry.ledgerPath, info = lstatSync(path, { bigint: true });
  if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1n || (process.platform !== "win32" &&
      (info.uid !== BigInt(process.getuid!()) || (info.mode & 0o077n) !== 0n)))
    throw new Error("Mini Build storage needs its own private installation ledger.");
  return { path, resolved: realpathSync(path), dev: info.dev, ino: info.ino };
}
type LedgerIdentity = ReturnType<typeof ledgerIdentity>;
function requireLedger(registry: SharedResourceRegistry, expected: LedgerIdentity): void {
  const live = ledgerIdentity(registry);
  if (live.path !== expected.path || live.resolved !== expected.resolved || live.dev !== expected.dev || live.ino !== expected.ino)
    throw new Error("Mini Build storage installation ledger changed.");
}
function transaction<T>(registry: SharedResourceRegistry, identity: LedgerIdentity, action: (db: DatabaseSync) => T): T {
  requireLedger(registry, identity);
  const file = sqliteFilename(identity.resolved);
  const db = new DatabaseSync(file.startsWith("file:") ? `${file}&mode=rw` : `${pathToFileURL(file).href}?mode=rw`);
  try {
    requireLedger(registry, identity);
    db.exec("PRAGMA busy_timeout=100; PRAGMA synchronous=FULL; BEGIN IMMEDIATE");
    try { const result = action(db); requireLedger(registry, identity); db.exec("COMMIT"); return result; }
    catch (error) { db.exec("ROLLBACK"); throw error; }
  } finally { db.close(); }
}
function requireTable(db: DatabaseSync): void {
  const columns = db.prepare(`PRAGMA table_xinfo(${TABLE})`).all();
  if (columns.length !== COLUMNS.length || columns.some((row, i) => row.name !== COLUMNS[i] ||
      row.type !== ([1, 4, 5].includes(i) ? "INTEGER" : "TEXT") || row.notnull !== 1 || row.dflt_value !== null ||
      row.hidden !== 0 || row.pk !== (i < 4 ? i + 1 : 0)) ||
      db.prepare("SELECT 1 FROM sqlite_schema WHERE type='trigger' AND tbl_name=? LIMIT 1").get(TABLE))
    throw new Error("Mini Build storage handoff has another installation schema.");
}
function grant(db: DatabaseSync, registry: SharedResourceRegistry, brainId: string) {
  const row = db.prepare(`SELECT r.epoch,r.budget,r.maximum,r.mode,o.pool,EXISTS(
    SELECT 1 FROM active_runtime_devices d WHERE d.owner=r.owner) AS accelerator
    FROM active_runtime_ram r JOIN owners o ON o.owner=r.owner AND o.ram=r.budget
    WHERE r.owner=? AND r.pid=? AND r.session=?`).get(brainId, process.pid, registry.inventorySession);
  const status = registry.status(), live = status.activeRuntimeBudgets.find(value => value.brainId === brainId);
  if (status.pendingDeclarations || status.lastError || !row || !positive(row.epoch) || !positive(row.budget) ||
      !positive(row.maximum) || row.budget > row.maximum || !positive(row.pool) || row.accelerator !== 0 ||
      (row.mode !== "auto" && row.mode !== "manual") || registry.activeRuntimeEpoch(brainId) !== row.epoch ||
      live?.budgetBytes !== row.budget || live?.mode !== row.mode)
    throw new Error("Mini Build storage needs its exact current Main CPU/RAM/storage grant.");
  return { epoch: row.epoch, budget: row.budget, maximum: row.maximum, mode: row.mode, pool: row.pool };
}
function directory(path: string) {
  const info = lstatSync(path, { bigint: true });
  if (!info.isDirectory() || info.isSymbolicLink() || realpathSync(path) !== path)
    throw new Error("Mini Build storage needs its exact unlinked repository directory.");
  return { dev: String(info.dev), ino: String(info.ino) };
}
function source(path: string, maximum: number) {
  const info = lstatSync(path, { bigint: true });
  if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1n || info.size < 1n || info.size > BigInt(maximum))
    throw new Error("Mini Build storage metadata exceeds its original admitted source envelope.");
  const stamp = [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs].join(":");
  const bytes = readFileSync(path), after = lstatSync(path, { bigint: true });
  if ([after.dev, after.ino, after.size, after.mtimeNs, after.ctimeNs].join(":") !== stamp || BigInt(bytes.length) !== info.size)
    throw new Error("Mini Build source changed during its exact Main review.");
  return { stamp, bytes: bytes.length, sha256: createHash("sha256").update(bytes).digest("hex"), value: object(JSON.parse(bytes.toString("utf8"))) };
}

export async function publishMiniBuildTrainingSpillHandoff(repository: BrainRepository, registry: SharedResourceRegistry,
  planner: ResourcePlanner, plan: WorkingMemoryResourcePlan, builderConfig: BrainConfig,
  wire: MiniConnectedLoadBoundWire): Promise<() => void> {
  if (!(repository instanceof BrainRepository) || !(registry instanceof SharedResourceRegistry) || !(planner instanceof ResourcePlanner))
    throw new Error("Mini Build storage requires its actual Main repository, registry and resource review.");
  const { request, supervisor, workerPid, requireCurrentBoundWire } = wire;
  const { brainId, requestId, storageDirectory } = request;
  if (!ID.test(brainId) || !REQUEST.test(requestId) || !isAbsolute(storageDirectory) || resolve(storageDirectory) !== storageDirectory ||
      basename(storageDirectory) !== brainId || storageDirectory !== repository.brainDirectory(brainId) || planner.root !== repository.root ||
      realpathSync(storageDirectory) !== join(realpathSync(repository.root), brainId))
    throw new Error("Mini Build storage requires its exact repository-managed Create request.");
  const requireWire = () => {
    if (!(supervisor instanceof EngineSupervisor) || !positive(workerPid) || workerPid > 0x7fffffff || workerPid === process.pid ||
        supervisor.pidForBrain(brainId) !== workerPid || typeof requireCurrentBoundWire !== "function" ||
        requireCurrentBoundWire(workerPid, request) !== undefined)
      throw new Error("Mini Build storage lost its exact original Worker wire.");
  };
  requireWire();
  const training = await planner.requireMiniTrainingSpillPlan(plan);
  if (!training) throw new Error("Mini Build storage has no Main-issued model/training overflow review.");
  const native = validateMiniNativeArchitectureDescriptor(builderConfig.nativeArchitecture);
  if (plan.nativeArchitecture?.sha256 !== native.sha256 || plan.context.selectedTokens !== builderConfig.contextWindowTokens ||
      plan.selectedItems !== builderConfig.workingMemorySlots || plan.resources.sharedStoragePoolBytes !== builderConfig.storagePoolBytes)
    throw new Error("Mini Build storage no longer matches its reviewed birth geometry and storage selection.");
  if (builderConfig.memoryOffloadBytes !== 0 || builderConfig.contextOffloadBudgetBytes !== 0 ||
      builderConfig.deviceResources?.allowStorageSpill !== true)
    throw new Error("Mini Build model/training storage cannot grant an inference KV mode.");
  const saved = await repository.get(brainId, false), durable = await new BuildInitializationPlanStore(repository).get(brainId);
  if (saved.readiness.state !== "initializing" || !durable || durable.phase === "failed" ||
      saved.config.nativeArchitecture?.sha256 !== native.sha256 || durable.foundation.hardwareTier !== native.hardwareTier ||
      durable.foundation.origin !== "ground-up" || saved.readiness.recovery?.foundation.origin !== "ground-up" ||
      saved.readiness.recovery.foundation.hardwareTier !== durable.foundation.hardwareTier ||
      JSON.stringify(saved.readiness.recovery.foundation.modalities) !== JSON.stringify(durable.foundation.modalities))
    throw new Error("Mini Build storage needs its unchanged initializing document and durable native birth plan.");
  const identity = ledgerIdentity(registry), mainSession = registry.inventorySession;
  if (!SESSION.test(mainSession)) throw new Error("Mini Build storage needs its original Main session.");
  const db = new DatabaseSync(sqliteFilename(identity.resolved), { readOnly: true });
  let pinned: ReturnType<typeof grant>;
  try { requireLedger(registry, identity); pinned = grant(db, registry, brainId); }
  finally { db.close(); }
  const admission = runtimeRamAdmission(plan);
  if (pinned.mode !== admission.mode || pinned.maximum !== admission.maximumBytes || pinned.budget < admission.minimumBytes ||
      training.workingRamBytes > pinned.budget || training.modelStorageBytes + training.privateStorageBytes + training.activationStorageBytes > pinned.pool)
    throw new Error("Mini Build storage exceeds its exact reviewed active allocation.");
  const maximum = Math.floor(pinned.budget / 32), ownerDirectory = directory(storageDirectory);
  const documentPath = join(storageDirectory, "brain.json"), initializationPath = join(storageDirectory, "initialization.json");
  const document = source(documentPath, maximum), initialization = source(initializationPath, maximum);
  const rawConfig = object(document.value?.config), rawReadiness = object(document.value?.readiness);
  if (document.value?.id !== brainId || rawReadiness?.state !== "initializing" || rawReadiness.attempt !== saved.readiness.attempt ||
      sha(rawConfig) !== sha(saved.config) || sha(initialization.value) !== sha(durable))
    throw new Error("Mini Build storage's sealed native birth sources changed before publication.");
  const descriptor = { format: "omni-main-mini-build-training-spill-handoff", version: 1, ...request,
    filesystemDeviceId: ownerDirectory.dev, storageDirectoryInode: ownerDirectory.ino,
    nativeArchitectureSha256: native.sha256, attempt: saved.readiness.attempt,
    documentSha256: document.sha256, documentBytes: document.bytes, documentConfigSha256: sha(rawConfig),
    initializationSha256: initialization.sha256, initializationBytes: initialization.bytes,
    foundationSha256: sha(durable.foundation), builderConfigSha256: sha(builderConfig),
    training: { ...training }, storagePoolBytes: pinned.pool, mainPid: process.pid, mainSession,
    ramEpoch: pinned.epoch, ramBudgetBytes: pinned.budget };
  const json = JSON.stringify(descriptor);
  if (Buffer.byteLength(json) > 16384) throw new Error("Mini Build storage handoff exceeds its bounded envelope.");
  const key = [brainId, process.pid, mainSession, requestId] as const, once = `${brainId}\0${requestId}`;
  let used = published.get(registry); if (!used) { used = new Set(); published.set(registry, used); }
  if (used.has(once)) throw new Error("Mini Build storage already published this exact one-shot request.");
  transaction(registry, identity, ledger => {
    const live = grant(ledger, registry, brainId);
    if (sha(live) !== sha(pinned) || sha(directory(storageDirectory)) !== sha(ownerDirectory) ||
        source(documentPath, maximum).stamp !== document.stamp || source(initializationPath, maximum).stamp !== initialization.stamp)
      throw new Error("Mini Build storage changed before its exact one-shot publication.");
    const session = ledger.prepare(`SELECT s.main_pid FROM managed_process_sessions s JOIN managed_process_owners o ON s.session=o.session
      WHERE s.session=? AND o.owner=?`).get(mainSession, brainId);
    const known = ledger.prepare("SELECT owner FROM managed_process_inventory WHERE session=? AND pid=?").get(mainSession, workerPid);
    if (session?.main_pid !== process.pid || known && known.owner !== brainId)
      throw new Error("Mini Build storage lost its original managed process owner.");
    ledger.exec(`CREATE TABLE IF NOT EXISTS ${TABLE}(owner TEXT NOT NULL,main_pid INTEGER NOT NULL,main_session TEXT NOT NULL,
      request_id TEXT NOT NULL,ram_epoch INTEGER NOT NULL,worker_pid INTEGER NOT NULL,descriptor_json TEXT NOT NULL,
      PRIMARY KEY(owner,main_pid,main_session,request_id))`);
    requireTable(ledger); requireWire();
    if (ledger.prepare(`SELECT 1 FROM ${TABLE} WHERE owner=? AND main_pid=? AND main_session=?`).get(...key.slice(0, 3)))
      throw new Error("Mini Build storage already has an unconsumed original handoff.");
    ledger.prepare(`INSERT INTO ${TABLE} VALUES(?,?,?,?,?,?,?)`).run(...key, pinned.epoch, workerPid, json);
  });
  used.add(once);
  let retired = false;
  return () => {
    if (retired) return;
    transaction(registry, identity, ledger => {
      requireTable(ledger);
      ledger.prepare(`DELETE FROM ${TABLE} WHERE owner=? AND main_pid=? AND main_session=? AND request_id=?
        AND ram_epoch=? AND worker_pid=? AND descriptor_json=?`).run(...key, pinned.epoch, workerPid, json);
    });
    retired = true;
  };
}
