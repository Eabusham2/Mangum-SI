import { execFile } from "node:child_process";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { promisify } from "node:util";
import { expect, it, vi } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { EngineSupervisor } from "../src/main/engineSupervisor";
import { managedMemoryInventoryLaunch, readManagedMemoryInventory } from "../src/main/managedMemoryInventory";
import { prepareMiniConnectedLoadHandoff, publishMiniConnectedLoadHandoff } from "../src/main/miniConnectedLoadHandoff";
import { planSavedMiniConnectedRuntime } from "../src/main/miniConnectedRuntimePlan";
import { createRuntimeResidencyCollector } from "../src/main/runtimeResidencyCollector";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { sqliteFilename } from "../src/main/sqliteFilename";

const python = process.env.OMNI_MINI_RCC_PYTHON;
const brainId = "saved-connected-mini", GiB = 1024 ** 3;

it.skipIf(!python)("loads the native joined Root through the original Supervisor wire and production one-shot publisher", async () => {
  const root = await mkdtemp(join(tmpdir(), "mini-connected-supervisor-load-"));
  const registry = new SharedResourceRegistry(join(root, "private-main", "quotas.sqlite3"));
  let engine: EngineSupervisor | undefined;
  try {
    // Everything outside the disposable test owner stays outside launch custody.
    for (const name of ["OMNI_SHARED_RESOURCE_LEDGER", "OMNI_MEMORY_OWNER_SCOPE", "OMNI_MEMORY_BRAIN_OWNER_ID",
      "OMNI_MEMORY_BRAIN_WORKER_PID", "OMNI_MEMORY_OWNER_SESSION", "OMNI_MEMORY_OWNER_PID", "OMNI_ACCELERATOR_SDK_BACKEND",
      "OMNI_TORCH_ACCELERATOR_BACKEND", "OMNI_PACKAGED_ENGINE_REQUIRED"]) vi.stubEnv(name, undefined);
    vi.stubEnv("OMNI_HOME", root);
    vi.stubEnv("OMNI_UNLEARNING_SOURCE_FENCE_ROOT", join(root, "private-source-fences"));
    const deps = (process.env.PYTHONPATH ?? "").split(delimiter).filter(Boolean).map(path => resolve(path));
    vi.stubEnv("PYTHONPATH", [process.cwd(), join(process.cwd(), "engine"), ...deps].join(delimiter));
    vi.stubEnv("OPENBLAS_NUM_THREADS", "1"); vi.stubEnv("OMP_NUM_THREADS", "1");
    await promisify(execFile)(python!, ["-B", "tests/fixtures/miniConnectedRuntimePlanBridge.py", root], {
      env: { ...process.env, OMNI_SHARED_RESOURCE_LEDGER: join(root, "disposable-builder-quota.sqlite3") }, timeout: 40_000
    });
    const repository = new BrainRepository(root);
    const plan = await planSavedMiniConnectedRuntime(repository.brainDirectory(brainId), brainId, {}, async target => ({
      filesystemDeviceId: target.filesystemDeviceId,
      resources: { totalMemoryBytes: 16 * GiB, availableMemoryBytes: 14 * GiB, diskTotalBytes: 128 * GiB, diskFreeBytes: 80 * GiB },
      benchmark: { measuredAt: new Date(0).toISOString(), sampleBytes: 16 * 1024 ** 2, memoryBytesPerSecond: 16 * GiB,
        storageBytesPerSecond: 512 * 1024 ** 2, cacheHit: true, volumeId: target.filesystemDeviceId }
    }));
    expect(plan.eligible).toBe(true);
    registry.observeSaved(brainId, plan.rcc.resources.sharedStoragePoolBytes);

    const supervisor = engine = new EngineSupervisor({ appPath: process.cwd(), workerPath: join(process.cwd(), "engine", "worker.py"),
      pythonCommand: python, sharedResourceLedgerPath: registry.ledgerPath, memoryOwnerMode: "brain-worker-family",
      memoryOwnerBrainId: brainId, memoryOwnerSession: registry.inventorySession, readAccelerationEnabled: async () => false });
    let revision = 0;
    supervisor.on("worker-started", () => revision++);
    supervisor.on("worker-closed", () => revision++);
    const diagnostics: string[] = [];
    supervisor.on("diagnostic", value => diagnostics.push(String(value)));
    const launch = managedMemoryInventoryLaunch({ appPath: process.cwd(), pythonCommand: python });
    const collect = createRuntimeResidencyCollector({
      owners: () => [{ brainId, processIds: supervisor.ownedManagedProcessIds(brainId) }],
      familyProcessIds: () => [process.pid, ...supervisor.managedProcessIds], revision: () => revision,
      read: ids => readManagedMemoryInventory(launch, ids),
      publishOwnerProcessInventory: inventory => registry.publishOwnerProcessInventory(inventory)
    });
    registry.setRuntimeResidencyCollector(collect);
    // The original worker's stdio reader itself requires a selected RAM
    // grant before admitting the initial, owner-accounted health frame.
    const selected = await registry.admitRuntime(brainId, plan.rcc.resources.sharedStoragePoolBytes, plan.rcc.resources.systemRamBudgetBytes,
      { mode: plan.rcc.resources.systemRamMode, physicalCeilingBytes: plan.rcc.resources.safeRamPoolBytes,
        availableRamBytes: plan.rcc.resources.availableSafeRamBytes, minimumAdditionalBytes: 0,
        minimumBudgetBytes: plan.rcc.resources.systemRamBudgetBytes });
    expect(await supervisor.start(), diagnostics.join("\n")).toBe(true);
    const pid = supervisor.pid!;
    expect(pid).toBeGreaterThan(0);
    await collect();
    const params = { brainId, storagePath: plan.storageDirectory };
    const rootPath = join(plan.storageDirectory, "engine", "brain.json"), original = await readFile(rootPath);
    await expect(supervisor.request("load", params, 10_000)).rejects.toThrow(/one-shot.*Main handoff/i);

    const publications = () => {
      const db = new DatabaseSync(sqliteFilename(registry.ledgerPath), { readOnly: true });
      try { return db.prepare("SELECT owner, request_id, ram_epoch, worker_pid FROM mini_connected_load_handoffs").all(); }
      finally { db.close(); }
    };
    const beforeRetireCounts: number[] = [];
    let actualWireId = "";
    const loaded = await supervisor.request("load", params, 35_000, undefined, "foreground", {
      requestId: "fixture-load-activity", brainId, owner: "system", label: "Scoped connected Mini Load fixture",
      async beforeMiniConnectedLoad(wire) {
        actualWireId = wire.request.requestId;
        expect(wire.workerPid).toBe(pid);
        expect(actualWireId).toMatch(/^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/);
        const reviewed = await prepareMiniConnectedLoadHandoff(repository, registry, plan, wire.request);
        const retire = await publishMiniConnectedLoadHandoff(reviewed, wire);
        expect(publications()).toEqual([{ owner: brainId, request_id: actualWireId, ram_epoch: selected.epoch, worker_pid: pid }]);
        return () => { beforeRetireCounts.push(publications().length); retire(); };
      }
    });
    expect(loaded).toMatchObject({ brainId, connectedMini: { executionDevice: "cpu", regionCount: 2,
      selectedRootSha256: plan.selectedRootSha256, architectureSha256: plan.architectureSha256 } });
    expect(beforeRetireCounts).toEqual([0]); // Python consumed the row, independently of Main cleanup.
    expect(publications()).toEqual([]);
    expect(await supervisor.request("unload", params, 10_000)).toEqual({ brainId, unloaded: true });
    expect(supervisor.pid).toBe(pid);
    await expect(supervisor.request("load", params, 10_000)).rejects.toThrow(/one-shot.*Main handoff/i);
    expect(await readFile(rootPath)).toEqual(original);
    expect(registry.activeRuntimeEpoch(brainId)).toBe(selected.epoch);
  } finally {
    try { await engine?.stop(); }
    finally { registry.close(); vi.unstubAllEnvs(); await rm(root, { recursive: true, force: true }); }
  }
}, 90_000);
