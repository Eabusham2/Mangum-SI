import { execFile } from "node:child_process";
import { lstat, mkdir, mkdtemp, readFile, realpath, rm, symlink } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join, resolve } from "node:path";
import { promisify } from "node:util";
import { expect, it, vi } from "vitest";
import { DEFAULT_CONFIG } from "../src/shared/types";
import { BrainRepository } from "../src/main/brainRepository";
import { BrainService } from "../src/main/brainService";
import { EngineSupervisorPool } from "../src/main/engineSupervisorPool";
import { managedMemoryInventoryLaunch, readManagedMemoryInventory } from "../src/main/managedMemoryInventory";
import { readSavedMiniConnectedSource, stageSavedMiniConnectedBirthCheckpoint, stageSavedMiniConnectedCheckpoint } from "../src/main/miniConnectedRuntimePlan";
import { ResourcePlanner } from "../src/main/resourcePlanner";
import { createRuntimeResidencyCollector } from "../src/main/runtimeResidencyCollector";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";

const python = process.env.OMNI_MINI_RCC_PYTHON;
const sourceBrainId = "saved-connected-mini-birth", brainId = "fresh-connected-stage-fixture", MiB = 1024 ** 2;

it.skipIf(!python)("stages both connected Mini Roots through the actual dedicated Main/Worker wire and retires the owner", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "mini-rebind-supervisor-")));
  const registry = new SharedResourceRegistry(join(root, "private-main", "quotas.sqlite3"));
  let pool: EngineSupervisorPool | undefined, passed = false;
  try {
    for (const name of ["OMNI_SHARED_RESOURCE_LEDGER", "OMNI_MEMORY_OWNER_SCOPE", "OMNI_MEMORY_BRAIN_OWNER_ID",
      "OMNI_MEMORY_BRAIN_WORKER_PID", "OMNI_MEMORY_OWNER_SESSION", "OMNI_MEMORY_OWNER_PID", "OMNI_ACCELERATOR_SDK_BACKEND",
      "OMNI_TORCH_ACCELERATOR_BACKEND", "OMNI_PACKAGED_ENGINE_REQUIRED"]) vi.stubEnv(name, undefined);
    vi.stubEnv("OMNI_HOME", root);
    vi.stubEnv("OMNI_UNLEARNING_SOURCE_FENCE_ROOT", join(root, "private-source-fences"));
    const deps = (process.env.PYTHONPATH ?? "").split(delimiter).filter(Boolean).map(path => resolve(path));
    vi.stubEnv("PYTHONPATH", [process.cwd(), join(process.cwd(), "engine"), ...deps].join(delimiter));
    await promisify(execFile)(python!, ["-B", "tests/fixtures/miniConnectedBirthBridge.py", root], {
      env: { ...process.env, OMNI_SHARED_RESOURCE_LEDGER: join(root, "disposable-builder-quota.sqlite3") }, timeout: 40_000
    });
    const source = join(root, sourceBrainId), original = await readSavedMiniConnectedSource(source, sourceBrainId);
    const sourceSelectors = ["brain.json", "mini-connected-origin.json"].map(file => join(source, "engine", file));
    const originalSelectors = await Promise.all(sourceSelectors.map(path => readFile(path)));
    const stage = await mkdtemp(join(root, ".connected-mini-import-"));
    const [currentBase, originBase, rebound] = [join(stage, "current"), join(stage, "origin"), join(stage, "rebound")];
    await Promise.all([currentBase, originBase, rebound].map(path => mkdir(path, { mode: 0o700 })));
    const currentDirectory = join(currentBase, sourceBrainId), originDirectory = join(originBase, sourceBrainId);
    const storageDirectory = join(rebound, brainId);
    const current = await stageSavedMiniConnectedCheckpoint(source, sourceBrainId, currentDirectory);
    const birth = await stageSavedMiniConnectedBirthCheckpoint(source, sourceBrainId, originDirectory);
    expect(birth.metadataSha256).not.toBe(current.metadataSha256);

    const privateCache = join(root, "unused-private-cache");
    const readAccelerationEnabled = vi.fn(async () => true), prepareAcceleratorSdk = vi.fn(async () => {
      throw new Error("Stage must never provision accelerators");
    });
    const workers = pool = new EngineSupervisorPool({ appPath: process.cwd(), workerPath: join(process.cwd(), "engine", "worker.py"),
      pythonCommand: python, sharedResourceLedgerPath: registry.ledgerPath, memoryOwnerSession: registry.inventorySession,
      persistentCacheAuthRoot: privateCache, readAccelerationEnabled, prepareAcceleratorSdk });
    let revision = 0;
    workers.on("worker-started", () => revision++);
    workers.on("worker-closed", () => revision++);
    const launch = managedMemoryInventoryLaunch({ appPath: process.cwd(), pythonCommand: python });
    registry.setRuntimeResidencyCollector(createRuntimeResidencyCollector({
      owners: () => [{ brainId, processIds: workers.ownedManagedProcessIds(brainId) }],
      familyProcessIds: () => [process.pid, ...workers.managedProcessIds], revision: () => revision,
      read: ids => readManagedMemoryInventory(launch, ids),
      publishOwnerProcessInventory: inventory => registry.publishOwnerProcessInventory(inventory)
    }));
    // Only host measurements are controlled; resource review, grants, Worker,
    // exact byte verification, and retirement exercise the real service.
    const filesystemDeviceId = String((await lstat(rebound, { bigint: true })).dev);
    let diskFreeBytes = MiB;
    const repositoryPath = join(root, "repository-alias");
    await symlink(root, repositoryPath, "junction");
    const planner = new ResourcePlanner(repositoryPath, {
      readResources: async () => ({ totalMemoryBytes: 8192 * MiB, availableMemoryBytes: 6144 * MiB,
        diskTotalBytes: 128 * 1024 * MiB, diskFreeBytes }),
      benchmark: async () => ({ measuredAt: new Date(0).toISOString(), sampleBytes: 16 * MiB,
        memoryBytesPerSecond: 8192 * MiB, storageBytesPerSecond: 512 * MiB, cacheHit: true, volumeId: filesystemDeviceId })
    });
    const service = new BrainService(new BrainRepository(repositoryPath), workers, planner, undefined, registry);
    const input = { repositoryRoot: root, currentDirectory, originDirectory, storageDirectory, sourceBrainId, brainId,
      sourceCurrentRootSha256: current.metadataSha256, sourceOriginRootSha256: birth.metadataSha256,
      originalDescriptor: original.descriptor,
      config: { ...DEFAULT_CONFIG, systemRamMode: "manual", systemRamSharePercent: 100,
        storagePoolMode: "manual", storagePoolBytes: 256 * MiB } as const };
    await expect(service.stageMiniConnectedIdentity(input)).rejects.toThrow(/primary volume|storage/i);
    expect(workers.ownedBrainIds()).toEqual([]);
    await expect(lstat(storageDirectory)).rejects.toMatchObject({ code: "ENOENT" });
    diskFreeBytes = 80 * 1024 * MiB;
    const verified = await service.stageMiniConnectedIdentity(input);
    expect(workers.ownedBrainIds()).not.toContain(brainId);
    expect(workers.managedProcessIds).toEqual([]);
    expect(registry.activeRuntimeEpoch(brainId)).toBeUndefined();
    expect(registry.status().largestConfiguredPoolBytes).toBe(0);
    expect(verified.descriptor.graphId).toBe(brainId);
    expect(verified.descriptor.sha256).not.toBe(original.descriptor.sha256);
    expect(verified.currentRootSha256).not.toBe(current.metadataSha256);
    expect(verified.originRootSha256).not.toBe(birth.metadataSha256);
    expect(verified.neuralEngineVerified).toBe(false);
    expect(await Promise.all(sourceSelectors.map(path => readFile(path)))).toEqual(originalSelectors);
    await expect(lstat(privateCache)).rejects.toMatchObject({ code: "ENOENT" });
    expect(prepareAcceleratorSdk).not.toHaveBeenCalled();
    expect(readAccelerationEnabled).not.toHaveBeenCalled();
    passed = true;
  } finally {
    try { await pool?.stopBrain(brainId); }
    finally { registry.close(); vi.unstubAllEnvs(); if (passed) await rm(root, { recursive: true, force: true }); }
  }
}, 90_000);
