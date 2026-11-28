import { randomUUID } from "node:crypto";
import { lstat, opendir, realpath } from "node:fs/promises";
import { platform } from "node:os";
import { basename, dirname, join } from "node:path";
import type { MiniConnectedIdentityStageInput } from "./brainRepository";
import { adaptiveDiskReserve } from "./diskSpace";
import { ENGINE_REQUEST_NO_DEADLINE, MINI_CONNECTED_REBIND_METHOD, type EngineSupervisor } from "./engineSupervisor";
import { prepareMiniConnectedRebindHandoff, publishMiniConnectedRebindHandoff } from "./miniConnectedRebindHandoff";
import { verifySavedMiniConnectedReboundPair } from "./miniConnectedRuntimePlan";
import { BASE_RUNTIME_MEMORY_BYTES, type ResourcePlanner } from "./resourcePlanner";
import type { SharedRamSelection, SharedResourceRegistry } from "./sharedResourceRegistry";

const MiB = 1024 ** 2, BUFFER = 65_536n;
const ROOT = "engine/brain.json", DESCRIPTOR = "engine/mini-connected-sources/mini-connected-sources.json";
const SHA256 = /^[0-9a-f]{64}$/;
const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const RECEIPT_KEYS = ["format", "version", "requestId", "sourceBrainId", "brainId", "sourceCurrentRootSha256",
  "sourceOriginRootSha256", "architectureSha256", "currentRootSha256", "originRootSha256"];

function exactBytes(bytes: bigint): number {
  if (bytes < 0n || bytes > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error("Connected Mini staging exceeds exact byte accounting.");
  return Number(bytes);
}

async function footprint(root: string, device: bigint, block: bigint, check: () => void) {
  let storage = 0n, largest = 0n, database = 0n, largestDatabase = 0n, metadata = 0n;
  const visit = async (path: string, relative: string): Promise<void> => {
    check();
    const info = await lstat(path, { bigint: true });
    if (info.dev !== device || !(info.isDirectory() || info.isFile() && info.nlink === 1n))
      throw new Error("Connected Mini re-key cannot price any linked or foreign source payload.");
    if (info.isDirectory()) {
      storage += block;
      for await (const entry of await opendir(path)) await visit(join(path, entry.name), relative ? relative + "/" + entry.name : entry.name);
      return;
    }
    const physical = ((info.size + block - 1n) / block) * block;
    storage += physical;
    if (physical > largest) largest = physical;
    if (/\.sqlite(?:3)?$/.test(path)) {
      database += physical;
      if (physical > largestDatabase) largestDatabase = physical;
    }
    if (relative === ROOT || relative === DESCRIPTOR) metadata += info.size;
  };
  if (await realpath(root) !== root) throw new Error("Connected Mini re-key source does not own its private path.");
  await visit(root, "");
  return { storage, largest, database, largestDatabase, metadata };
}

export class MiniConnectedRebindRetainedError extends Error {
  constructor(cause: unknown) {
    super("Connected Mini staging could not confirm retirement. The private staging and its allocation have been retained; no copy was published.", { cause });
    this.name = "MiniConnectedRebindRetainedError";
  }
}

/** Stages a private copy only. The caller owns the saved record, host state
 * installation, and visibility. No neural load or saved policy changes. */
export async function runManagedMiniConnectedIdentityStage(input: MiniConnectedIdentityStageInput, dependencies: {
  engine: EngineSupervisor;
  planner: ResourcePlanner;
  registry: SharedResourceRegistry;
  requireOpen(): void;
}) {
  const { engine, planner, registry } = dependencies;
  const check = () => { dependencies.requireOpen(); input.signal?.throwIfAborted(); };
  check();
  const { brainId, sourceBrainId, currentDirectory, originDirectory, storageDirectory,
    sourceCurrentRootSha256, sourceOriginRootSha256, originalDescriptor, config } = input;
  const parent = dirname(storageDirectory), stage = dirname(parent), root = await realpath(planner.root);
  if (!engine.independentBrainWorkers || !ID.test(brainId) || !ID.test(sourceBrainId) || brainId === sourceBrainId ||
      input.repositoryRoot !== root || dirname(stage) !== root || !basename(stage).startsWith(".connected-mini-import-") ||
      parent !== join(stage, "rebound") || storageDirectory !== join(parent, brainId) ||
      currentDirectory !== join(stage, "current", sourceBrainId) || originDirectory !== join(stage, "origin", sourceBrainId) ||
      originalDescriptor.graphId !== sourceBrainId || await realpath(parent) !== parent ||
      registry.activeRuntimeEpoch(brainId) !== undefined || engine.ownedBrainIds().includes(brainId))
    throw new Error("Connected Mini re-key needs a separate fresh CPU owner and exact private source paths.");
  const target = await lstat(parent, { bigint: true });
  const filesystemDeviceId = String(target.dev);
  const { resources } = await planner.measureMiniPrimaryVolume(parent, filesystemDeviceId);
  const block = BigInt(resources.diskBlockSizeBytes ?? exactBytes(target.blksize));
  if (block < 512n || block > 1024n * 1024n || !Number.isSafeInteger(resources.diskFreeBytes) ||
      !Number.isSafeInteger(resources.diskTotalBytes) || resources.diskFreeBytes < 0 || resources.diskFreeBytes > resources.diskTotalBytes)
    throw new Error("Connected Mini staging needs the measured primary volume's valid disk geometry.");
  const [current, origin] = await Promise.all([footprint(currentDirectory, target.dev, block, check),
    footprint(originDirectory, target.dev, block, check)]);
  // Both private selections coexist until assembly, plus birth link/app
  // members copied into current and SQLite re-keying scratch. Original files
  // already occupy the measured volume and aren't included as new writes.
  const largestDb = current.largestDatabase > origin.largestDatabase ? current.largestDatabase : origin.largestDatabase;
  const requiredStorageBytes = exactBytes(current.storage + origin.storage + origin.largest + origin.database + 3n * largestDb + 16n * BUFFER);
  const diskReserve = adaptiveDiskReserve({ platform: platform(), diskTotalBytes: resources.diskTotalBytes, diskFreeBytes: resources.diskFreeBytes });
  if (requiredStorageBytes > resources.diskFreeBytes - diskReserve)
    throw new Error("The measured primary volume cannot cover both connected Mini copies and staging scratch.");
  const configuredPool = config.storagePoolBytes;
  if (!Number.isSafeInteger(configuredPool) || configuredPool < 0 || !["auto", "manual"].includes(config.storagePoolMode) ||
      config.storagePoolMode === "manual" && requiredStorageBytes > configuredPool)
    throw new Error("The selected storage pool cannot cover this connected Mini copy.");
  const sharedStoragePoolBytes = Math.max(configuredPool, requiredStorageBytes);
  const reviewed = await planner.reviewedRamEnvelope(config, originalDescriptor.hardwareTier);
  // This stage doesn't allocate the decoder or context. It charges the stock
  // managed bootstrap, simultaneous JSON receipts, and fixed transfer/index
  // windows. Native copying still meters all additional work against RCC.
  const requiredRamBytes = exactBytes(BigInt(BASE_RUNTIME_MEMORY_BYTES + 8 * MiB) + 16n * (current.metadata + origin.metadata));
  if (requiredRamBytes > reviewed.systemRamBudgetBytes || requiredRamBytes > reviewed.availableSafeRamBytes)
    throw new Error("The selected CPU RAM allocation cannot cover connected Mini staging.");
  // Manual 100% is a ceiling for the brain, not a reason for this small cold
  // copy to occupy the controller's entire managed machine.
  const systemRamBudgetBytes = Math.min(reviewed.systemRamBudgetBytes, reviewed.availableSafeRamBytes, requiredRamBytes + 64 * MiB);
  const options = { signal: input.signal, admit: input.admit };
  const prepared = await prepareMiniConnectedRebindHandoff(registry, { repositoryRoot: root, brainId, sourceBrainId,
    currentDirectory, originDirectory, storageDirectory, sourceCurrentRootSha256, sourceOriginRootSha256,
    ...(input.sourcePause ? { sourcePause: input.sourcePause } : {}), resources: {
      executionDevice: "cpu", filesystemDeviceId, systemRamMode: reviewed.systemRamMode,
      systemRamBudgetBytes, sharedStoragePoolBytes, requiredRamBytes, requiredStorageBytes
    } }, options);
  if (prepared.originalArchitectureSha256 !== originalDescriptor.sha256) throw new Error("Connected Mini staging changed its original saved architecture.");
  check();
  let selection: SharedRamSelection | undefined;
  let receipt: unknown, wireId: string | undefined;
  engine.prepareMiniConnectedRebindOwner(brainId);
  try {
    selection = await registry.admitRuntime(brainId, sharedStoragePoolBytes, systemRamBudgetBytes, {
      mode: reviewed.systemRamMode, physicalCeilingBytes: reviewed.safeRamPoolBytes, availableRamBytes: reviewed.availableSafeRamBytes,
      minimumAdditionalBytes: requiredRamBytes, minimumBudgetBytes: requiredRamBytes, demandBytes: systemRamBudgetBytes
    }, check);
    const selectionEpoch = selection.epoch;
    if (selection.previousOwner) throw new Error("Connected Mini staging cannot replace a runtime allocation for an existing brain.");
    receipt = await engine.request(MINI_CONNECTED_REBIND_METHOD, { brainId, storagePath: storageDirectory },
      ENGINE_REQUEST_NO_DEADLINE, input.signal, "foreground", {
        requestId: randomUUID(), brainId, owner: "system", label: "Preparing the new Mini copy",
        beforeMiniConnectedRebind: wire => {
          check();
          wireId = wire.request.requestId;
          return publishMiniConnectedRebindHandoff(prepared, wire, selectionEpoch);
        }
      });
  } finally {
    try {
      await engine.stopBrain(brainId);
      if (engine.ownedManagedProcessIds(brainId).length)
        throw new Error("The dedicated Mini stage Worker is still active.");
      if (selection) {
        registry.rollbackSelection(selection);
        await registry.refreshPendingRuntimeSelections();
        if (!selection.previousOwner) {
          if (registry.activeRuntimeEpoch(brainId) !== undefined) throw new Error("The temporary Mini RAM allocation is still active.");
          registry.observeRemoved(brainId);
          registry.requireSynchronized();
        }
      }
    } catch (error) { throw new MiniConnectedRebindRetainedError(error); }
  }
  check();
  if (!receipt || typeof receipt !== "object" || Array.isArray(receipt)) throw new Error("Connected Mini Worker returned no exact staging receipt.");
  const value = receipt as Record<string, unknown>;
  const { architectureSha256, currentRootSha256, originRootSha256 } = value;
  if (Object.keys(value).length !== RECEIPT_KEYS.length || RECEIPT_KEYS.some(key => !Object.hasOwn(value, key)) ||
      value.format !== "omni-mini-connected-pair-rebind" || value.version !== 1 || value.brainId !== brainId ||
      !wireId || wireId !== value.requestId || value.sourceBrainId !== sourceBrainId ||
      value.sourceCurrentRootSha256 !== sourceCurrentRootSha256 || value.sourceOriginRootSha256 !== sourceOriginRootSha256 ||
      typeof architectureSha256 !== "string" || !SHA256.test(architectureSha256) ||
      typeof currentRootSha256 !== "string" || !SHA256.test(currentRootSha256) ||
      typeof originRootSha256 !== "string" || !SHA256.test(originRootSha256))
    throw new Error("Connected Mini Worker receipt does not identify both fresh checkpoints and the exact request.");
  const result = await verifySavedMiniConnectedReboundPair(storageDirectory, {
    brainId, currentRootSha256, originRootSha256, architectureSha256, originalDescriptor
  }, { ...options, ...(input.sourcePause ? { reboundPauseCheckpointId: input.sourcePause.checkpointId } : {}) });
  check();
  return result;
}
