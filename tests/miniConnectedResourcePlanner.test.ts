import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtemp, readFile, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { prepareMiniConnectedLoadHandoff } from "../src/main/miniConnectedLoadHandoff";
import { GIB, MIB, ResourcePlanner, type ResourcePlannerDependencies } from "../src/main/resourcePlanner";
import { runtimeRamAdmission } from "../src/main/runtimeRamAdmission";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import type { DeviceResourceTopology } from "../src/shared/deviceResources";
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

  const plannerFor = (volumeId = filesystemDeviceId,
    connectedMiniProjectionTopology?: ResourcePlannerDependencies["connectedMiniProjectionTopology"]) => new ResourcePlanner(root, {
    connectedMiniProjectionTopology,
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

  it.runIf(process.platform === "darwin" && process.arch === "arm64" || process.platform === "linux" || process.platform === "win32")(
    "makes the reviewed regional allocation available to the first Chat review without making preview issue one", async () => {
      const metal = process.platform === "darwin", deviceId = metal ? "mps:0" : "vulkan:0123456789abcdef0123456789abcdef";
      const executionDevice = metal ? "mps" : deviceId, memoryGroupId = metal ? "ram:system" : deviceId;
      let discoveries = 0;
      const planner = plannerFor(filesystemDeviceId, async (): Promise<DeviceResourceTopology> => {
        discoveries++;
        return { format: "omni-device-resource-topology", version: 1, measuredAt: new Date().toISOString(),
          platform: metal ? "Darwin" : process.platform === "win32" ? "Windows" : "Linux", architecture: process.arch,
          measurementRequested: false, neuralModelConstructed: false, warnings: [], links: [], devices: [
            { id: "ram:system", label: "System RAM", kind: "ram", backend: "cpu", executionDevice: "cpu", memoryGroupId: "ram:system",
              totalBytes: 16 * GIB, availableBytes: 14 * GIB, allocatedBytes: 0, reservedBytes: null,
              nativeComputeSupported: true, unifiedMemory: false },
            { id: deviceId, label: metal ? "Metal" : "Vulkan", kind: "gpu", backend: metal ? "mps" : "vulkan", executionDevice, memoryGroupId,
              totalBytes: 8 * GIB, recommendedLimitBytes: 8 * GIB, availableBytes: GIB, allocatedBytes: metal ? 0 : null,
              reservedBytes: metal ? 0 : null, nativeComputeSupported: metal, tensorStorageSupported: metal,
              allocatorLimitSupported: metal, unifiedMemory: metal, ...(metal ? {} : { miniVulkanDirect: true }) }
          ] };
      });
      const selected: BrainConfig = { ...config, deviceResources: { version: 1, allowStorageSpill: false,
        autoIncreaseStorage: false, storageDirectories: [], allocations: [{ deviceId, enabled: true, mode: "manual", percent: 100, autoIncrease: false }],
        regionalExecution: { version: 1, mode: "manual", enabled: true,
          routes: [{ regionId: "mini-region-1", deviceId, executionMode: "native" }] } } };
      await planner.planSavedMiniConnectedRuntime(storage, brainId, selected, { coldResourcePreview: true });
      expect(discoveries).toBe(0);
      const proof = await planner.planSavedMiniConnectedRuntime(storage, brainId, selected);
      expect(proof.regionalProjection).toEqual({ deviceId, regionIds: ["mini-region-1"] });
      expect(planner.runtimeDeviceDeclarations(proof.rcc)).toEqual([]);
      const ram = planner.runtimeRamAdmissionForPlan(proof.rcc, selected.storagePoolBytes).maximumBytes;
      const review = (candidate: BrainConfig) => metal ? planner.reviewMiniMetalChat(proof.rcc, candidate, ram)
        : planner.reviewMiniOptionalProjection(proof.rcc, candidate, ram);
      expect(await review(selected)).toEqual({ deviceId, executionDevice, memoryGroupId, sharedWithRam: metal, ceilingBytes: GIB });
      expect(discoveries).toBe(1);
      const settings = selected.deviceResources!, regional = settings.regionalExecution!;
      expect(await review({ ...selected, deviceResources: { ...settings, regionalExecution: { ...regional,
        routes: [{ ...regional.routes[0]!, regionId: "mini-region-0" }] } } })).toBeUndefined();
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
