import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtemp, readFile, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { prepareMiniConnectedLoadHandoff } from "../src/main/miniConnectedLoadHandoff";
import { GIB, MIB, ResourcePlanner } from "../src/main/resourcePlanner";
import { runtimeRamAdmission } from "../src/main/runtimeRamAdmission";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { DEFAULT_CONFIG, type BrainConfig } from "../src/shared/types";

const python = process.env.OMNI_MINI_RCC_PYTHON;
const brainId = "saved-connected-mini";

describe.skipIf(!python)("desktop saved Connected Mini RCC", () => {
  let root: string, storage: string, filesystemDeviceId: string, config: BrainConfig;
  beforeAll(async () => {
    root = await mkdtemp(join(tmpdir(), "mini-connected-desktop-rcc-"));
    await promisify(execFile)(python!, ["-B", "tests/fixtures/miniConnectedRuntimePlanBridge.py", root], {
      env: { ...process.env, PYTHONPATH: [process.cwd(), join(process.cwd(), "engine"), process.env.PYTHONPATH].filter(Boolean).join(delimiter),
        OMP_NUM_THREADS: "1", OPENBLAS_NUM_THREADS: "1" }, timeout: 50_000
    });
    storage = join(root, brainId);
    const engine = join(storage, "engine");
    filesystemDeviceId = String((await stat(engine, { bigint: true })).dev);
    config = { ...DEFAULT_CONFIG, architectureChoice: "mini", workingMemorySlots: 256, contextWindowTokens: 256,
      memoryOffloadBytes: 0, contextOffloadBudgetBytes: 0, workingMemoryMode: "auto", extendedWorkingMemory: false,
      storagePoolMode: "auto", storagePoolBytes: 128 * MIB,
      nativeArchitecture: JSON.parse(await readFile(join(engine, "mini-connected-sources", "mini-connected-sources.json"), "utf8")) };
  }, 60_000);
  afterAll(async () => { if (root) await rm(root, { recursive: true, force: true }); });

  const plannerFor = (volumeId = filesystemDeviceId) => new ResourcePlanner(root, {
    readResources: async () => ({ totalMemoryBytes: 16 * GIB, availableMemoryBytes: 14 * GIB,
      diskTotalBytes: 128 * GIB, diskFreeBytes: 80 * GIB, diskBlockSizeBytes: 4096 }),
    benchmark: async () => ({ volumeId, measuredAt: new Date(0).toISOString(), sampleBytes: 16 * MIB,
      memoryBytesPerSecond: 16 * GIB, storageBytesPerSecond: 512 * MIB, cacheHit: true })
  });

  it("admits the original native CPU floor and saved pool through the existing shared registry", async () => {
    const metadata = join(storage, "engine", "brain.json"), rootBytes = await readFile(metadata);
    const planner = plannerFor(), proof = await planner.planSavedMiniConnectedRuntime(storage, brainId, config);
    expect(proof).toMatchObject({ eligible: true, executionDevice: "cpu", filesystemDeviceId, workerAdmissionIssued: false,
      contextTokens: 256, workingMemoryItems: 256, selectedRootSha256: createHash("sha256").update(rootBytes).digest("hex"),
      regions: [{ width: 32, source: "overlay" }, { width: 48, source: "overlay" }],
      rcc: { diskSpace: { modelBytes: 0, futureGrowthBytes: 0, maximumWorkingMemorySpillBytes: 0 } } });
    const admission = planner.runtimeRamAdmissionForPlan(proof.rcc, config.storagePoolBytes);
    const generic = runtimeRamAdmission(proof.rcc);
    expect(admission.minimumBytes).toBe(proof.requiredCurrentRamBytes);
    expect(admission.minimumBytes).toBeGreaterThan(generic.minimumBytes);
    expect(admission.maximumBytes).toBe(generic.maximumBytes);
    expect(planner.runtimeRamAdmissionForPlan({ ...proof.rcc }, config.storagePoolBytes)).toEqual(generic);
    expect(planner.runtimeDeviceDeclarations(proof.rcc)).toEqual([]);
    expect(() => planner.runtimeRamAdmissionForPlan(proof.rcc, config.storagePoolBytes + 1)).toThrow(/saved.*storage pool/i);
    const registry = new SharedResourceRegistry(join(root, "test-private-main", "quotas.sqlite3"));
    try {
      registry.setRuntimeResidencyCollector(async () => ({ verified: true, sampledAtMs: Date.now(), familyResidentBytes: 0, ownerResidentBytes: {} }));
      const selection = await registry.admitRuntime(brainId, config.storagePoolBytes, admission.maximumBytes, {
        mode: admission.mode, physicalCeilingBytes: proof.rcc.resources.safeRamPoolBytes, availableRamBytes: proof.rcc.resources.availableSafeRamBytes,
        minimumAdditionalBytes: admission.minimumBytes, minimumBudgetBytes: admission.minimumBytes, demandBytes: admission.demandBytes
      });
      expect(selection.selectedBytes).toBeGreaterThanOrEqual(proof.requiredCurrentRamBytes);
      const { descriptor } = await prepareMiniConnectedLoadHandoff(new BrainRepository(root), registry, proof, {
        brainId, requestId: "real-saved-mini-rcc", storageDirectory: proof.storageDirectory
      });
      expect(descriptor).toMatchObject({ ramEpoch: selection.epoch, storagePoolBytes: config.storagePoolBytes,
        requiredRamBytes: proof.requiredCurrentRamBytes, executionDevice: "cpu" });
      expect(await readFile(metadata)).toEqual(rootBytes);
    } finally { registry.close(); }
  });

  it("refuses foreign primary measurements, silent pool expansion, and changed saved context", async () => {
    await expect(plannerFor("other-volume").planSavedMiniConnectedRuntime(storage, brainId, config)).rejects.toThrow(/selected primary engine volume/i);
    const planner = plannerFor();
    await expect(planner.planSavedMiniConnectedRuntime(storage, brainId, { ...config, storagePoolBytes: 1 })).rejects.toThrow(/saved.*storage pool/i);
    await expect(planner.planSavedMiniConnectedRuntime(storage, brainId, { ...config, contextWindowTokens: 255 })).rejects.toThrow(/saved.*context/i);
    await expect(planner.plan({ brainId, mode: "auto" }, { config, brainDirectory: storage, admissionScope: "existing-runtime" }))
      .rejects.toThrow(/private.*Connected Mini|Connected Mini.*private/i);
    await expect(planner.plan({ brainId, mode: "auto" }, { brainDirectory: storage, admissionScope: "existing-runtime" }))
      .rejects.toThrow(/private.*Connected Mini|Connected Mini.*private/i);
  });

  it("uses the desktop's existing primary-volume benchmark without changing the selected Root", async () => {
    const rootFile = join(storage, "engine", "brain.json"), original = await readFile(rootFile);
    const proof = await new ResourcePlanner(root).planSavedMiniConnectedRuntime(storage, brainId, config);
    const benchmark = JSON.parse(await readFile(join(root, ".resource-benchmark-v2.json"), "utf8"));
    expect(benchmark).toMatchObject({ volumeId: filesystemDeviceId, storageMetric: "durable-sequential-write-fsync-median" });
    expect(proof.filesystemDeviceId).toBe(filesystemDeviceId);
    expect(proof.rcc.diskSpace.diskFreeBytes).toBeGreaterThan(0);
    expect(await readFile(rootFile)).toEqual(original);
  });
});
