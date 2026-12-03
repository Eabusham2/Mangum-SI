/** Private Main preparation for an eventual format-9 Load. JSON is only
 * data: no renderer, ordinary RPC or decoder issues a Worker grant. */
import { lstatSync, realpathSync } from "node:fs";
import { basename, isAbsolute, join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { pathToFileURL } from "node:url";
import type { StandardHardwareTier } from "../shared/types";
import type { MiniRegionalProjection } from "../shared/miniRegionalProjection";
import { BrainRepository } from "./brainRepository";
import { EngineSupervisor, type ConnectedMiniMergeWire } from "./engineSupervisor";
import { assertSavedMiniConnectedRuntimePlanCurrent, readSavedMiniConnectedSource,
  type MiniConnectedKvPlacement, type MiniConnectedRamPreference, type SavedMiniConnectedRuntimePlan } from "./miniConnectedRuntimePlan";
import { requirePreparedMiniFullMerge, requirePreparedMiniFullMergeSelection, type PreparedMiniFullMerge } from "./miniFullMergePreparation";
import type { FullMergeAssemblyInput } from "./fullBrainMerge";
import { readWholeBrainCatalogMetadata } from "./wholeBrainCatalogPortability";
import { createHash } from "node:crypto";
import { SharedResourceRegistry } from "./sharedResourceRegistry";
import { connectedMiniRuntimeRamAdmission } from "./runtimeRamAdmission";
import { validateDeviceResourceSettings } from "./deviceResourcePlan";
import { decodeMiniRegionalCudaProjectionCohort, decodeMiniRegionalProjection } from "./miniRegionalProjection";
import { sqliteFilename } from "./sqliteFilename";
import { miniTrainingSpillBudget, type MiniTrainingSpillBudget } from "./miniTrainingSpillPlan";
import type { DeviceResourceSettings } from "../shared/deviceResources";

const FORMAT = "omni-main-mini-connected-load-handoff";
const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const REQUEST = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/;
const SHA = /^[a-f0-9]{64}$/;
const CHECKPOINT = /^[a-f0-9]{32}$/;
const SESSION = /^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/;
const VOLUME = /^[0-9]{1,32}$/;
type Row = Record<string, unknown>;
const count = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value > 0;
const text = (value: unknown, pattern: RegExp): value is string => typeof value === "string" && pattern.test(value);

function exact(value: unknown, keys: readonly string[], label: string): Row {
  if (value === null || typeof value !== "object" || Array.isArray(value) ||
      ![Object.prototype, null].includes(Object.getPrototypeOf(value)) || Reflect.ownKeys(value).length !== keys.length ||
      keys.some(key => { const field = Object.getOwnPropertyDescriptor(value, key); return !field?.enumerable || !Object.hasOwn(field, "value"); })) {
    throw new Error(`Connected Mini ${label} has unexpected fields.`);
  }
  return value as Row;
}

export interface MiniConnectedLoadRequest {
  readonly requestId: string;
  readonly brainId: string;
  readonly storageDirectory: string;
}

export interface MiniConnectedLoadDescriptor extends MiniConnectedLoadRequest {
  readonly format: typeof FORMAT;
  readonly version: 1;
  readonly operation: "load";
  readonly executionDevice: "cpu";
  readonly hardwareTier: StandardHardwareTier;
  readonly filesystemDeviceId: string;
  readonly architectureSha256: string;
  readonly selectedRootSha256: string;
  readonly mainPid: number;
  readonly mainSession: string;
  readonly ramEpoch: number;
  readonly ramBudgetBytes: number;
  readonly requiredRamBytes: number;
  readonly storagePoolBytes: number;
  readonly requiredStorageBytes: number;
  readonly ramPreference?: MiniConnectedRamPreference;
  readonly kvPlacement?: MiniConnectedKvPlacement;
  readonly trainingSpill?: MiniTrainingSpillBudget;
  readonly trainingStorage?: DeviceResourceSettings;
  readonly regionalProjection?: MiniRegionalProjection;
  /** Intent for a separate cohort-capable dispatcher, not a device grant. */
  readonly cudaProjectionCohort?: readonly MiniRegionalProjection[];
  readonly resume?: Readonly<{ checkpointId: string; manifestSha256: string }>;
  readonly pager: Readonly<{ cpuHotBytes: number; residentBytes: number; tileBytes: number; pageTokens: number; scratchBytes: 0;
    regionCpuHotBytes?: readonly number[]; regionResidentBytes?: readonly number[] }>;
}

export interface MiniConnectedLoadHandoff {
  readonly descriptor: MiniConnectedLoadDescriptor;
  readonly workerAdmissionIssued: false;
}

function checkRequest(request: Row): void {
  const path = request.storageDirectory;
  if (!text(request.requestId, REQUEST) || !text(request.brainId, ID) || typeof path !== "string" || path.includes("\0") ||
      !isAbsolute(path) || path !== resolve(path) || basename(path) !== request.brainId) {
    throw new Error("Connected Mini requires its exact Load request and canonical storage owner.");
  }
}

function selectedRequest(value: MiniConnectedLoadRequest): MiniConnectedLoadRequest {
  const request = exact(value, ["requestId", "brainId", "storageDirectory"], "Load request");
  checkRequest(request);
  // Snapshot before any file read can yield to another Main callback.
  return Object.freeze({ ...request }) as unknown as MiniConnectedLoadRequest;
}

/** Strict shape decoder, not an authorization entry point. The eventual
 * Python consumer must authenticate the live epoch through private launch
 * custody independently of any serialized descriptor. */
export function decodeMiniConnectedLoadDescriptor(value: unknown): MiniConnectedLoadDescriptor {
  const includesResume = value !== null && typeof value === "object" && Object.hasOwn(value, "resume");
  const includesRam = value !== null && typeof value === "object" && Object.hasOwn(value, "ramPreference");
  const includesKv = value !== null && typeof value === "object" && Object.hasOwn(value, "kvPlacement");
  const includesProjection = value !== null && typeof value === "object" && Object.hasOwn(value, "regionalProjection");
  const includesCudaCohort = value !== null && typeof value === "object" && Object.hasOwn(value, "cudaProjectionCohort");
  const includesTraining = value !== null && typeof value === "object" && Object.hasOwn(value, "trainingSpill");
  const includesTrainingStorage = value !== null && typeof value === "object" && Object.hasOwn(value, "trainingStorage");
  const row = exact(value, ["format", "version", "operation", "executionDevice", "hardwareTier", "requestId", "brainId", "storageDirectory",
    "filesystemDeviceId", "architectureSha256", "selectedRootSha256", "mainPid", "mainSession", "ramEpoch", "ramBudgetBytes", "requiredRamBytes",
    "storagePoolBytes", "requiredStorageBytes", "pager", ...(includesResume ? ["resume"] : []),
    ...(includesRam ? ["ramPreference"] : []), ...(includesKv ? ["kvPlacement"] : []),
    ...(includesProjection ? ["regionalProjection"] : []), ...(includesCudaCohort ? ["cudaProjectionCohort"] : []),
    ...(includesTraining ? ["trainingSpill"] : []), ...(includesTrainingStorage ? ["trainingStorage"] : [])], "Load descriptor");
  checkRequest(row);
  const includesRegionalHot = row.pager !== null && typeof row.pager === "object" && Object.hasOwn(row.pager, "regionCpuHotBytes");
  const includesRegionalResident = row.pager !== null && typeof row.pager === "object" && Object.hasOwn(row.pager, "regionResidentBytes");
  const pager = exact(row.pager, ["cpuHotBytes", "residentBytes", "tileBytes", "pageTokens", "scratchBytes",
    ...(includesRegionalHot ? ["regionCpuHotBytes"] : []),
    ...(includesRegionalResident ? ["regionResidentBytes"] : [])], "Load pager data");
  const resume = includesResume ? exact(row.resume, ["checkpointId", "manifestSha256"], "Load resume selector") : undefined;
  const ramPreference = includesRam ? exact(row.ramPreference, ["mode", "startPercent", "automaticIncrease"], "Load RAM preference") : undefined;
  if (ramPreference && (ramPreference.automaticIncrease !== true ||
      (ramPreference.mode === "auto" ? ramPreference.startPercent !== 0 :
        ramPreference.mode !== "manual" || typeof ramPreference.startPercent !== "number" || !Number.isFinite(ramPreference.startPercent) ||
        ramPreference.startPercent < 30 || ramPreference.startPercent > 100)))
    throw new Error("Connected Mini Load RAM preference differs from its checked allocation.");
  if (row.format !== FORMAT || row.version !== 1 || row.operation !== "load" || row.executionDevice !== "cpu" ||
      !["micro", "personal", "gpu", "workstation"].includes(String(row.hardwareTier)) || typeof row.hardwareTier !== "string" ||
      !text(row.filesystemDeviceId, VOLUME) || !text(row.architectureSha256, SHA) || !text(row.selectedRootSha256, SHA) ||
      !count(row.mainPid) || row.mainPid > 0x7fffffff || !text(row.mainSession, SESSION) || !count(row.ramEpoch) ||
      !count(row.ramBudgetBytes) || !count(row.requiredRamBytes) || row.requiredRamBytes > row.ramBudgetBytes ||
      !count(row.storagePoolBytes) || !count(row.requiredStorageBytes) || row.requiredStorageBytes > row.storagePoolBytes ||
      !count(pager.cpuHotBytes) || !count(pager.residentBytes) || !count(pager.tileBytes) || !count(pager.pageTokens) ||
      pager.pageTokens > 256 || pager.scratchBytes !== 0 || resume && (!text(resume.checkpointId, CHECKPOINT) || !text(resume.manifestSha256, SHA)) ||
      2n * (BigInt(pager.cpuHotBytes) + BigInt(pager.residentBytes)) + BigInt(pager.tileBytes) > BigInt(row.requiredRamBytes)) {
    throw new Error("Connected Mini Load descriptor lacks exact bounded CPU and storage evidence.");
  }
  let kvPlacement: MiniConnectedKvPlacement | undefined;
  let trainingSpill: MiniTrainingSpillBudget | undefined;
  let trainingStorage: DeviceResourceSettings | undefined;
  if (includesTraining) {
    const budget = exact(row.trainingSpill, ["workingRamBytes", "privateStorageBytes", "activationStorageBytes", "allocationUnitBytes"], "training spill cap");
    if (!count(budget.workingRamBytes) || !count(budget.privateStorageBytes) ||
        !count(budget.activationStorageBytes) || !count(budget.allocationUnitBytes) ||
        budget.allocationUnitBytes < 65536 || budget.allocationUnitBytes % 4096 ||
        budget.privateStorageBytes % budget.allocationUnitBytes || budget.activationStorageBytes % budget.allocationUnitBytes ||
        BigInt(budget.privateStorageBytes) + BigInt(budget.activationStorageBytes) >= BigInt(row.requiredStorageBytes) ||
        budget.workingRamBytes > row.requiredRamBytes) throw new Error("Connected Mini training spill exceeds its reviewed working/storage envelope.");
    trainingSpill = Object.freeze({ ...budget }) as unknown as MiniTrainingSpillBudget;
  }
  if (includesTrainingStorage) {
    if (!trainingSpill) throw new Error("Connected Mini training storage needs its exact spill cap.");
    trainingStorage = validateDeviceResourceSettings(row.trainingStorage);
    if (trainingStorage.regionalExecution !== undefined || !trainingStorage.allowStorageSpill || !trainingStorage.storageDirectories.length ||
        trainingStorage.storageDirectories.some(path => !isAbsolute(path)) ||
        trainingStorage.allocations.some(allocation => !allocation.deviceId.startsWith("storage:")))
      throw new Error("Connected Mini training storage cannot authorize another device domain.");
    trainingStorage.allocations.forEach(Object.freeze);
    Object.freeze(trainingStorage.allocations); Object.freeze(trainingStorage.storageDirectories);
  }
  if (includesRegionalHot) {
    const hot = pager.regionCpuHotBytes;
    if (!Array.isArray(hot) || hot.length < 2 || hot.length > 256 || !hot.every(count) ||
        hot.reduce((sum: bigint, bytes: number) => sum + BigInt(bytes), 0n) > BigInt(pager.cpuHotBytes))
      throw new Error("Connected Mini Load regional weights exceed the original CPU pager allowance.");
  }
  if (includesRegionalResident) {
    const resident = pager.regionResidentBytes;
    if (!Array.isArray(resident) || resident.length < 2 || resident.length > 256 || !resident.every(count) ||
        resident.reduce((sum: bigint, bytes: number) => sum + BigInt(bytes), 0n) > BigInt(pager.residentBytes))
      throw new Error("Connected Mini Load regional context exceeds the original resident pager allowance.");
  }
  if (Array.isArray(pager.regionCpuHotBytes) && Array.isArray(pager.regionResidentBytes) &&
      pager.regionCpuHotBytes.length !== pager.regionResidentBytes.length)
    throw new Error("Connected Mini weight and context allowances need the same ordered regions.");
  if (includesKv) {
    const kv = exact(row.kvPlacement, ["storageSettings", "regions"], "retained KV placement");
    const storage = validateDeviceResourceSettings(kv.storageSettings);
    if (storage.regionalExecution !== undefined || !storage.allowStorageSpill || !storage.storageDirectories.length ||
        storage.storageDirectories.some(path => !isAbsolute(path)) ||
        storage.allocations.some(allocation => !allocation.deviceId.startsWith("storage:")) ||
        !Array.isArray(kv.regions) || kv.regions.length < 2 || kv.regions.length > 256)
      throw new Error("Connected Mini Load retained KV storage cannot authorize another domain.");
    let total = 0n;
    const regions = Array.from(kv.regions, (value, index) => {
      const item = exact(value, ["regionId", "scratchBytes"], "retained KV region");
      if (item.regionId !== `mini-region-${index}` || (item.scratchBytes !== 0 && !count(item.scratchBytes)) || item.scratchBytes % 4096)
        throw new Error("Connected Mini Load requires its original retained KV region map.");
      total += BigInt(item.scratchBytes);
      return Object.freeze({ regionId: item.regionId, scratchBytes: item.scratchBytes });
    });
    if ((Array.isArray(pager.regionResidentBytes) && pager.regionResidentBytes.length !== regions.length) ||
        (Array.isArray(pager.regionCpuHotBytes) && pager.regionCpuHotBytes.length !== regions.length))
      throw new Error("Connected Mini retained KV and resident context need the same ordered regions.");
    if (total === 0n || total >= BigInt(row.requiredStorageBytes))
      throw new Error("Connected Mini Load retained KV caps exceed their reviewed storage allocation.");
    storage.allocations.forEach(Object.freeze);
    Object.freeze(storage.allocations);
    Object.freeze(storage.storageDirectories);
    kvPlacement = Object.freeze({ storageSettings: Object.freeze(storage), regions: Object.freeze(regions) });
  }
  if (trainingStorage && kvPlacement && JSON.stringify(trainingStorage) !== JSON.stringify(kvPlacement.storageSettings))
    throw new Error("Connected Mini KV and training must use the same reviewed storage owner.");
  const regionalProjection = includesProjection ? decodeMiniRegionalProjection(row.regionalProjection, kvPlacement?.regions.length) : undefined;
  if (includesProjection && includesCudaCohort) throw new Error("Connected Mini cannot combine a single projection scope with a CUDA cohort.");
  const cudaProjectionCohort = includesCudaCohort ? decodeMiniRegionalCudaProjectionCohort(row.cudaProjectionCohort, kvPlacement?.regions.length) : undefined;
  const frozenPager = Object.freeze({ ...pager,
    ...(Array.isArray(pager.regionCpuHotBytes) ? { regionCpuHotBytes: Object.freeze([...pager.regionCpuHotBytes]) } : {}),
    ...(Array.isArray(pager.regionResidentBytes) ? { regionResidentBytes: Object.freeze([...pager.regionResidentBytes]) } : {}) });
  return Object.freeze({ ...row, pager: frozenPager, ...(resume ? { resume: Object.freeze({ ...resume }) } : {}),
    ...(ramPreference ? { ramPreference: Object.freeze({ ...ramPreference }) } : {}), ...(kvPlacement ? { kvPlacement } : {}),
    ...(trainingSpill ? { trainingSpill } : {}), ...(trainingStorage ? { trainingStorage: Object.freeze(trainingStorage) } : {}),
    ...(regionalProjection ? { regionalProjection } : {}), ...(cudaProjectionCohort ? { cudaProjectionCohort } : {}) }) as unknown as MiniConnectedLoadDescriptor;
}

type LedgerIdentity = Readonly<{ path: string; resolved: string; dev: bigint; ino: bigint }>;

function ledgerIdentity(registry: SharedResourceRegistry): LedgerIdentity {
  const path = registry.ledgerPath, stat = lstatSync(path, { bigint: true });
  if (!stat.isFile() || stat.isSymbolicLink() || stat.nlink !== 1n || (process.platform !== "win32" &&
      (stat.uid !== BigInt(process.getuid!()) || (stat.mode & 0o077n) !== 0n))) {
    throw new Error("Connected Mini needs its own private installation resource ledger.");
  }
  return { path, resolved: realpathSync(path), dev: stat.dev, ino: stat.ino };
}

function requireLedgerIdentity(registry: SharedResourceRegistry, expected: LedgerIdentity): void {
  const current = ledgerIdentity(registry);
  if (current.path !== expected.path || current.resolved !== expected.resolved || current.dev !== expected.dev || current.ino !== expected.ino) {
    throw new Error("Connected Mini installation ledger changed after the original Main review.");
  }
}

/** Read the Main-owned allocation, not the usage mirror's writer identity. */
function requireCpuGrant(ledger: DatabaseSync, registry: SharedResourceRegistry,
  plan: Pick<SavedMiniConnectedRuntimePlan, "brainId" | "rcc" | "requiredCurrentRamBytes" | "ramPreference">, requiredStorageBytes: number) {
  const grant = ledger.prepare(`SELECT r.budget, r.maximum, r.mode, r.epoch, o.pool, EXISTS (
    SELECT 1 FROM active_runtime_devices d WHERE d.owner=r.owner AND d.epoch=r.epoch
  ) AS device FROM active_runtime_ram r JOIN owners o ON o.owner=r.owner AND o.ram=r.budget
    WHERE r.owner=? AND r.pid=? AND r.session=?`).get(plan.brainId, process.pid, registry.inventorySession);
  const epoch = registry.activeRuntimeEpoch(plan.brainId), status = registry.status();
  const live = status.activeRuntimeBudgets.find(row => row.brainId === plan.brainId);
  if (status.pendingDeclarations || status.lastError ||
      !grant || !count(grant.epoch) || epoch !== grant.epoch || grant.budget !== live?.budgetBytes || grant.mode !== live?.mode) {
    throw new Error("Connected Mini Load needs its actual current Main-issued resource grant.");
  }
  if (grant.device !== 0) throw new Error("Connected Mini Load needs its existing CPU-only grant without accelerator declarations.");
  const admission = connectedMiniRuntimeRamAdmission(plan);
  if (!count(grant.budget) || !count(grant.maximum) || grant.budget > grant.maximum ||
      grant.budget < (plan.ramPreference ? admission.minimumBytes : plan.requiredCurrentRamBytes) ||
      grant.maximum > admission.maximumBytes || grant.mode !== admission.mode) {
    throw new Error("Connected Mini Load cannot fit its existing reviewed RAM grant.");
  }
  if (!count(grant.pool) || grant.pool < requiredStorageBytes || grant.pool > plan.rcc.resources.sharedStoragePoolBytes) {
    throw new Error("Connected Mini Load cannot fit its existing reviewed storage grant.");
  }
  return { ramEpoch: grant.epoch, ramBudgetBytes: grant.budget, storagePoolBytes: grant.pool };
}

interface IssuedHandoff {
  repository: BrainRepository; registry: SharedResourceRegistry; plan: SavedMiniConnectedRuntimePlan; ledger: LedgerIdentity;
}
const issued = new WeakMap<MiniConnectedLoadHandoff, IssuedHandoff>();

function actualHandoff(value: unknown): IssuedHandoff {
  const actual = value !== null && typeof value === "object" ? issued.get(value as MiniConnectedLoadHandoff) : undefined;
  if (!actual) throw new Error("Connected Mini Load requires the original Main handoff, not decoded data.");
  return actual;
}

async function descriptorFor(repository: BrainRepository, registry: SharedResourceRegistry, plan: SavedMiniConnectedRuntimePlan,
  request: MiniConnectedLoadRequest, identity: LedgerIdentity): Promise<MiniConnectedLoadDescriptor> {
  await assertSavedMiniConnectedRuntimePlanCurrent(plan);
  if (!plan.eligible || plan.executionDevice !== "cpu") throw new Error("Connected Mini Load needs the original eligible CPU RCC review.");
  if (request.brainId !== plan.brainId || request.storageDirectory !== plan.storageDirectory ||
      realpathSync(repository.brainDirectory(request.brainId)) !== plan.storageDirectory) {
    throw new Error("Connected Mini Load must use the exact repository-managed storage owner selected by RCC.");
  }
  const disk = plan.rcc.diskSpace;
  const cold = plan.kvPlacement || plan.trainingSpill ? (plan.kvPlacement?.regions.reduce((total, region) => total + region.scratchBytes, 0) ?? 0) +
    (plan.trainingSpill ? plan.trainingSpill.modelStorageBytes + plan.trainingSpill.privateStorageBytes + plan.trainingSpill.activationStorageBytes : 0)
    : disk.maximumWorkingMemorySpillBytes;
  const requiredStorageBytes = disk.modelBytes + disk.checkpointBytes + cold + disk.futureGrowthBytes + disk.operationWriteBytes;
  if (!count(requiredStorageBytes)) throw new Error("Connected Mini Load storage demand exceeds exact byte arithmetic.");
  requireLedgerIdentity(registry, identity);
  const ledger = new DatabaseSync(sqliteFilename(identity.path), { readOnly: true });
  let grant: ReturnType<typeof requireCpuGrant>;
  try {
    ledger.exec("PRAGMA busy_timeout=100");
    grant = requireCpuGrant(ledger, registry, plan, requiredStorageBytes);
  }
  finally { ledger.close(); }
  requireLedgerIdentity(registry, identity);
  return decodeMiniConnectedLoadDescriptor({ format: FORMAT, version: 1, operation: "load", executionDevice: "cpu",
    requestId: request.requestId, brainId: plan.brainId, storageDirectory: plan.storageDirectory, filesystemDeviceId: plan.filesystemDeviceId,
    hardwareTier: plan.rcc.hardwareTier, architectureSha256: plan.architectureSha256, selectedRootSha256: plan.selectedRootSha256,
    mainPid: process.pid, mainSession: registry.inventorySession, ...grant, requiredRamBytes: plan.requiredCurrentRamBytes, requiredStorageBytes,
    ...(plan.ramPreference ? { ramPreference: plan.ramPreference } : {}),
    ...(plan.kvPlacement ? { kvPlacement: plan.kvPlacement } : {}),
    ...(plan.trainingSpill ? { trainingSpill: miniTrainingSpillBudget(plan.trainingSpill) } : {}),
    ...(plan.trainingStorage ? { trainingStorage: plan.trainingStorage } : {}),
    ...(plan.regionalProjection ? { regionalProjection: plan.regionalProjection } : {}),
    ...(plan.cudaProjectionCohort ? { cudaProjectionCohort: plan.cudaProjectionCohort } : {}),
    pager: { ...plan.pagerFloor, scratchBytes: 0 }, ...(plan.resume ? { resume: {
      checkpointId: plan.resume.checkpointId, manifestSha256: plan.resume.manifestSha256
    } } : {}) });
}

/** This seam does not launch the Worker or clear installation source fences.
 * The future ordinary Load caller must retain its existing ownership guards. */
export async function prepareMiniConnectedLoadHandoff(repository: BrainRepository, registry: SharedResourceRegistry,
  plan: SavedMiniConnectedRuntimePlan, request: MiniConnectedLoadRequest): Promise<MiniConnectedLoadHandoff> {
  if (!(repository instanceof BrainRepository) || !(registry instanceof SharedResourceRegistry)) {
    throw new Error("Connected Mini Load requires its actual Main repository and resource registry.");
  }
  const selected = selectedRequest(request), ledger = ledgerIdentity(registry);
  const descriptor = await descriptorFor(repository, registry, plan, selected, ledger);
  const handoff = Object.freeze({ descriptor, workerAdmissionIssued: false as const });
  issued.set(handoff, { repository, registry, plan, ledger });
  return handoff;
}

export async function requireMiniConnectedLoadHandoffCurrent(handoff: unknown, request: MiniConnectedLoadRequest): Promise<MiniConnectedLoadDescriptor> {
  const shaped = handoff as MiniConnectedLoadHandoff;
  const actual = actualHandoff(handoff);
  const selected = selectedRequest(request);
  if (selected.requestId !== shaped.descriptor.requestId || selected.brainId !== shaped.descriptor.brainId ||
      selected.storageDirectory !== shaped.descriptor.storageDirectory) throw new Error("Connected Mini handoff belongs to another exact Load request.");
  const current = await descriptorFor(actual.repository, actual.registry, actual.plan, selected, actual.ledger);
  if (JSON.stringify(current) !== JSON.stringify(shaped.descriptor)) throw new Error("Connected Mini Load grant changed after the original Main handoff.");
  return shaped.descriptor;
}

export interface MiniConnectedLoadBoundWire {
  readonly supervisor: EngineSupervisor;
  readonly workerPid: number;
  readonly request: MiniConnectedLoadRequest;
  requireCurrentBoundWire(workerPid: number, request: MiniConnectedLoadRequest): void;
}

const HANDOFF_TABLE = "mini_connected_load_handoffs";
const MERGE_HANDOFF_TABLE = "mini_connected_merge_handoffs";
type HandoffTable = typeof HANDOFF_TABLE | typeof MERGE_HANDOFF_TABLE;
const HANDOFF_FIELDS = ["owner", "main_pid", "main_session", "request_id", "ram_epoch", "worker_pid", "descriptor_json"];
const PUBLISHED = new WeakMap<SharedResourceRegistry, Set<string>>();

function requirePublicationTable(database: DatabaseSync, table: HandoffTable = HANDOFF_TABLE): void {
  const columns = database.prepare(`PRAGMA table_info(${table})`).all();
  if (columns.length !== HANDOFF_FIELDS.length || columns.some((column, index) => column.name !== HANDOFF_FIELDS[index] ||
      column.type !== ([1, 4, 5].includes(index) ? "INTEGER" : "TEXT") || column.notnull !== 1 ||
      column.dflt_value !== null || column.pk !== (index < 4 ? index + 1 : 0)) ||
      database.prepare("SELECT 1 FROM sqlite_schema WHERE type='trigger' AND tbl_name=? LIMIT 1").get(table)) {
    throw new Error("Connected Mini installation handoff table has the wrong schema.");
  }
}

function publicationTransaction<T>(actual: Pick<IssuedHandoff, "registry" | "ledger">, operation: (database: DatabaseSync) => T): T {
  requireLedgerIdentity(actual.registry, actual.ledger);
  const filename = sqliteFilename(actual.ledger.resolved);
  // Only this internally encoded path may request read/write without CREATE.
  const database = new DatabaseSync(filename.startsWith("file:") ? `${filename}&mode=rw` : `${pathToFileURL(filename).href}?mode=rw`);
  try {
    requireLedgerIdentity(actual.registry, actual.ledger);
    database.exec("PRAGMA busy_timeout=100; PRAGMA synchronous=FULL; BEGIN IMMEDIATE");
    try {
      const value = operation(database);
      requireLedgerIdentity(actual.registry, actual.ledger);
      database.exec("COMMIT");
      return value;
    } catch (error) { database.exec("ROLLBACK"); throw error; }
  } finally { database.close(); }
}

/** Main-only publication for the stock coordinator's exact frozen merge phase. */
export async function publishMiniConnectedMergeHandoff(input: FullMergeAssemblyInput, prepared: PreparedMiniFullMerge,
  registry: SharedResourceRegistry, wire: ConnectedMiniMergeWire): Promise<() => void> {
  if (!(registry instanceof SharedResourceRegistry)) throw new Error("Connected Mini Merge requires its actual installation registry.");
  const actual = { registry, ledger: ledgerIdentity(registry) };
  const request = selectedRequest(wire.request), { supervisor, workerPid, requireCurrentBoundWire, operation } = wire;
  function requireWire(): void {
    if (!(supervisor instanceof EngineSupervisor) || !count(workerPid) || workerPid > 0x7fffffff || workerPid === process.pid ||
        request.brainId !== input.targetBrainId || request.storageDirectory !== prepared.storageDirectory ||
        (operation !== "assemble" && operation !== "verify") || realpathSync(input.targetDirectory) !== prepared.storageDirectory ||
        lstatSync(join(prepared.storageDirectory, "engine"), { bigint: true }).dev.toString() !== prepared.filesystemDeviceId ||
        supervisor.pidForBrain(request.brainId) !== workerPid || typeof requireCurrentBoundWire !== "function" ||
        requireCurrentBoundWire(workerPid, request) !== undefined) {
      throw new Error("Connected Mini Merge lost its exact pending managed Worker request.");
    }
  }
  requireWire();
  await requirePreparedMiniFullMerge(input, prepared);
  let selectedRootSha256 = prepared.selectedRootSha256;
  const rootFile = join(prepared.storageDirectory, "engine", "brain.json");
  if (operation === "verify") {
    const selected = await readSavedMiniConnectedSource(prepared.storageDirectory, request.brainId, { signal: input.signal, admit: input.admit });
    requirePreparedMiniFullMergeSelection(prepared, selected);
    selectedRootSha256 = selected.selectedRootSha256;
  } else {
    const saved = await readWholeBrainCatalogMetadata(rootFile, { signal: input.signal, admit: input.admit }).catch((error: NodeJS.ErrnoException) => {
      if (error.code === "ENOENT") return undefined;
      throw error;
    });
    if ((saved ? createHash("sha256").update(saved.raw).digest("hex") : null) !== selectedRootSha256) {
      throw new Error("Connected Mini Merge selected another destination Root while reviewing assembly.");
    }
  }
  requireWire();
  const mainPid = process.pid, mainSession = registry.inventorySession;
  const key = [request.brainId, mainPid, mainSession, request.requestId] as const;
  let published = PUBLISHED.get(registry);
  if (!published) { published = new Set(); PUBLISHED.set(registry, published); }
  const once = `merge\0${request.brainId}\0${request.requestId}`;
  if (published.has(once)) throw new Error("This exact Mini Merge wire request already published its handoff.");
  const evidence = { brainId: request.brainId, rcc: prepared.plan, requiredCurrentRamBytes: prepared.minimumRamGrantBytes,
    ramPreference: prepared.ramPreference };
  const descriptor = publicationTransaction(actual, database => {
    const grant = requireCpuGrant(database, registry, evidence, prepared.requiredStorageBytes);
    const inventory = database.prepare(`SELECT s.main_pid FROM managed_process_sessions s JOIN managed_process_owners o
      ON o.session=s.session WHERE s.session=? AND o.owner=?`).get(mainSession, request.brainId);
    const known = database.prepare("SELECT owner FROM managed_process_inventory WHERE session=? AND pid=?").get(mainSession, workerPid);
    if (inventory?.main_pid !== mainPid || known && known.owner !== request.brainId) {
      throw new Error("Connected Mini Merge has another managed process owner.");
    }
    database.exec(`CREATE TABLE IF NOT EXISTS ${MERGE_HANDOFF_TABLE}(
      owner TEXT NOT NULL, main_pid INTEGER NOT NULL, main_session TEXT NOT NULL, request_id TEXT NOT NULL,
      ram_epoch INTEGER NOT NULL, worker_pid INTEGER NOT NULL, descriptor_json TEXT NOT NULL,
      PRIMARY KEY(owner,main_pid,main_session,request_id)
    )`);
    requirePublicationTable(database, MERGE_HANDOFF_TABLE);
    if (database.prepare(`SELECT 1 FROM ${MERGE_HANDOFF_TABLE} WHERE owner=? AND main_pid=? AND main_session=? LIMIT 1`).get(...key.slice(0, 3))) {
      throw new Error("A Connected Mini Merge phase is already in use for this managed Worker.");
    }
    const body = JSON.stringify({ format: "omni-main-mini-connected-merge-handoff", version: 1, operation,
      executionDevice: "cpu", hardwareTier: prepared.hardwareTier, ...request, filesystemDeviceId: prepared.filesystemDeviceId,
      mainPid, mainSession, ...grant, requiredRamBytes: prepared.requiredRamBytes, requiredStorageBytes: prepared.requiredStorageBytes,
      pager: prepared.pager, parents: prepared.parents, selectedRootSha256 });
    if (Buffer.byteLength(body, "utf8") > 65536) throw new Error("Connected Mini Merge handoff metadata is too large.");
    requireWire();
    database.prepare(`INSERT INTO ${MERGE_HANDOFF_TABLE} VALUES(?,?,?,?,?,?,?)`).run(...key, grant.ramEpoch, workerPid, body);
    return { epoch: grant.ramEpoch, body };
  });
  published.add(once);
  let retired = false;
  return () => {
    if (retired) return;
    publicationTransaction(actual, database => {
      requirePublicationTable(database, MERGE_HANDOFF_TABLE);
      database.prepare(`DELETE FROM ${MERGE_HANDOFF_TABLE} WHERE owner=? AND main_pid=? AND main_session=? AND request_id=?
        AND ram_epoch=? AND worker_pid=? AND descriptor_json=?`).run(...key, descriptor.epoch, workerPid, descriptor.body);
    });
    retired = true;
  };
}

/** Trusted Main's before-stdin hook only. The Supervisor retains the actual
 * child/request predicate; no decoded descriptor or activity ID can mint it. */
export async function publishMiniConnectedLoadHandoff(handoff: unknown, wire: MiniConnectedLoadBoundWire): Promise<() => void> {
  const actual = actualHandoff(handoff);
  const request = selectedRequest(wire.request), { supervisor, workerPid, requireCurrentBoundWire } = wire;
  const requireWire = (): void => {
    if (!(supervisor instanceof EngineSupervisor) || !count(workerPid) || workerPid > 0x7fffffff || workerPid === process.pid ||
        supervisor.pidForBrain(request.brainId) !== workerPid || typeof requireCurrentBoundWire !== "function") {
      throw new Error("Connected Mini Load needs its original pending worker.");
    }
    if (requireCurrentBoundWire(workerPid, request) !== undefined || supervisor.pidForBrain(request.brainId) !== workerPid) {
      throw new Error("Connected Mini Load needs its original synchronous bound worker request.");
    }
  };
  requireWire();
  const descriptor = await requireMiniConnectedLoadHandoffCurrent(handoff, request);
  const descriptorJson = JSON.stringify(descriptor);
  if (Buffer.byteLength(descriptorJson, "utf8") > 16 * 1024) throw new Error("Connected Mini Load descriptor exceeds its bounded envelope.");
  requireWire();
  const { registry, plan } = actual;
  let published = PUBLISHED.get(registry);
  if (!published) { published = new Set(); PUBLISHED.set(registry, published); }
  const once = `${descriptor.brainId}\0${descriptor.requestId}`;
  if (published.has(once)) throw new Error("This Connected Mini wire request already published its one-shot handoff.");
  const key = [descriptor.brainId, descriptor.mainPid, descriptor.mainSession, descriptor.requestId] as const;
  publicationTransaction(actual, database => {
    const live = requireCpuGrant(database, registry, plan, descriptor.requiredStorageBytes);
    if (live.ramEpoch !== descriptor.ramEpoch || live.ramBudgetBytes !== descriptor.ramBudgetBytes || live.storagePoolBytes !== descriptor.storagePoolBytes) {
      throw new Error("Connected Mini Load grant changed after the original Main handoff.");
    }
    const inventory = database.prepare(`SELECT s.main_pid FROM managed_process_sessions s JOIN managed_process_owners o
      ON o.session=s.session WHERE s.session=? AND o.owner=?`).get(descriptor.mainSession, descriptor.brainId);
    const known = database.prepare("SELECT owner FROM managed_process_inventory WHERE session=? AND pid=?")
      .get(descriptor.mainSession, workerPid);
    if (inventory?.main_pid !== descriptor.mainPid || known && known.owner !== descriptor.brainId) {
      throw new Error("Connected Mini Load worker has another or unavailable Main process ownership.");
    }
    database.exec(`CREATE TABLE IF NOT EXISTS mini_connected_load_handoffs(
      owner TEXT NOT NULL, main_pid INTEGER NOT NULL, main_session TEXT NOT NULL, request_id TEXT NOT NULL,
      ram_epoch INTEGER NOT NULL, worker_pid INTEGER NOT NULL, descriptor_json TEXT NOT NULL,
      PRIMARY KEY(owner,main_pid,main_session,request_id)
    )`);
    requirePublicationTable(database);
    if (database.prepare(`SELECT 1 FROM ${HANDOFF_TABLE} WHERE owner=? AND main_pid=? AND main_session=? LIMIT 1`).get(...key.slice(0, 3))) {
      throw new Error("A Connected Mini handoff is already in use for this Main worker owner.");
    }
    requireWire();
    database.prepare(`INSERT INTO ${HANDOFF_TABLE} VALUES(?,?,?,?,?,?,?)`)
      .run(...key, descriptor.ramEpoch, workerPid, descriptorJson);
  });
  published.add(once);
  let retired = false;
  return () => {
    if (retired) return;
    publicationTransaction(actual, database => {
      requirePublicationTable(database);
      database.prepare(`DELETE FROM ${HANDOFF_TABLE} WHERE owner=? AND main_pid=? AND main_session=? AND request_id=?
        AND ram_epoch=? AND worker_pid=? AND descriptor_json=?`).run(...key, descriptor.ramEpoch, workerPid, descriptorJson);
    });
    retired = true;
  };
}
