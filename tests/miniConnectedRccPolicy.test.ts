import { describe, expect, it } from "vitest";
import { createHash } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { decodeMiniConnectedLoadDescriptor } from "../src/main/miniConnectedLoadHandoff";
import { priceMiniConnectedRegionalKv, type SavedMiniConnectedRuntimePlan } from "../src/main/miniConnectedRuntimePlan";
import { planWorkingMemory, GIB, MIB, ResourcePlanner } from "../src/main/resourcePlanner";
import { reviewedResourceEnvelope } from "../src/shared/resourceEnvelope";
import { DEFAULT_CONFIG, type BrainConfig } from "../src/shared/types";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import * as regional from "../src/main/miniRegionalProjection";
import { prepareMiniRegionalProjectionPreferences, selectMiniRegionalProjection } from "../src/main/miniRegionalProjection";
import type { AuthorizedSpillStorageSnapshot, DeviceResourceSettings, DeviceResourceTopology, ResourceDevice } from "../src/shared/deviceResources";

const request = {
  format: "omni-main-mini-connected-load-handoff", version: 1, operation: "load", executionDevice: "cpu", hardwareTier: "micro",
  requestId: "main-load-choices", brainId: "format9-test", storageDirectory: process.platform === "win32" ? "C:\\fixture\\format9-test" : "/fixture/format9-test",
  filesystemDeviceId: "42", architectureSha256: "a".repeat(64), selectedRootSha256: "b".repeat(64), mainPid: 8,
  mainSession: "12345678-1234-1234-1234-123456789012", ramEpoch: 2, ramBudgetBytes: 5000, requiredRamBytes: 4000,
  storagePoolBytes: 65536, requiredStorageBytes: 4096,
  pager: { cpuHotBytes: 320, residentBytes: 512, tileBytes: 128, pageTokens: 8, scratchBytes: 0 }
};

describe("Connected Mini cold Load resource policy", () => {
  it("admits only the exact selected drive-backed Resume to projection review", () => {
    const planner = Object.create(ResourcePlanner.prototype) as ResourcePlanner;
    const resume = { checkpointId: "a".repeat(32), rootSha256: "b".repeat(64), manifestSha256: "c".repeat(64) };
    const saved = { eligible: true, selectedRootSha256: resume.rootSha256, resume,
      kvPlacement: { regions: [{ regionId: "mini-region-0", scratchBytes: 8192 }] } } as unknown as SavedMiniConnectedRuntimePlan;
    const matches = (selection?: typeof resume) => planner["matchesConnectedMiniProjectionSelection"](saved, selection);
    expect(matches(resume)).toBe(true);
    expect(matches()).toBe(false);
    expect(matches({ ...resume, rootSha256: "d".repeat(64) })).toBe(false);
    expect(matches({ ...resume, manifestSha256: "d".repeat(64) })).toBe(false);
  });
  it("retains a checked RAM-only opt-in independently of the measured grant", () => {
    const updated = decodeMiniConnectedLoadDescriptor({ ...request,
      ramPreference: { mode: "manual", startPercent: 37.5, automaticIncrease: true } });
    expect(updated.ramPreference).toEqual({ mode: "manual", startPercent: 37.5, automaticIncrease: true });
    expect(updated.ramBudgetBytes).toBe(5000);
    expect(Object.isFrozen(updated.ramPreference)).toBe(true);
    for (const ramPreference of [
      { mode: "manual", startPercent: 29, automaticIncrease: true },
      { mode: "auto", startPercent: 30, automaticIncrease: true },
      { mode: "manual", startPercent: 37.5, automaticIncrease: false },
      { mode: "manual", startPercent: 37.5, automaticIncrease: true, maxBytes: 99999 }
    ]) expect(() => decodeMiniConnectedLoadDescriptor({ ...request, ramPreference })).toThrow(/RAM/i);
  });

  it("allows only region-scoped retained KV within the one reviewed shared pool", () => {
    const drive = process.platform === "win32" ? "C:\\fixture\\external" : "/fixture/external";
    const kvPlacement = { storageSettings: { version: 1, allowStorageSpill: true, autoIncreaseStorage: true,
      storageDirectories: [drive], allocations: [{ deviceId: "storage:fixture", enabled: true, mode: "manual", percent: 37.5, autoIncrease: true }] },
      regions: [{ regionId: "mini-region-0", scratchBytes: 0 }, { regionId: "mini-region-1", scratchBytes: 8192 }] };
    const published = decodeMiniConnectedLoadDescriptor({ ...request, requiredStorageBytes: 12288, kvPlacement });
    expect(published.kvPlacement).toEqual(kvPlacement);
    expect(published.pager.scratchBytes).toBe(0);
    expect(Object.isFrozen(published.kvPlacement?.regions[1])).toBe(true);
    for (const invalid of [
      { ...kvPlacement, regions: [{ regionId: "mini-region-1", scratchBytes: 8192 }, kvPlacement.regions[1]] },
      { ...kvPlacement, regions: [{ regionId: "mini-region-0", scratchBytes: 65536 }, kvPlacement.regions[1]] },
      { ...kvPlacement, regions: [{ regionId: "mini-region-0", scratchBytes: 1 }, kvPlacement.regions[1]] },
      { ...kvPlacement, storageSettings: { ...kvPlacement.storageSettings, allowStorageSpill: false } }
    ]) expect(() => decodeMiniConnectedLoadDescriptor({ ...request, requiredStorageBytes: 12288, kvPlacement: invalid })).toThrow(/storage|retained KV/i);
  });

  it("accepts only a stable device and distinct ordered regions on the existing CPU Load", () => {
    const regionalProjection = { deviceId: "mps:0", regionIds: ["mini-region-0", "mini-region-2"] };
    const published = decodeMiniConnectedLoadDescriptor({ ...request, regionalProjection });
    expect(published.regionalProjection).toEqual(regionalProjection);
    expect(published.executionDevice).toBe("cpu");
    expect(Object.isFrozen(published.regionalProjection?.regionIds)).toBe(true);
    for (const mismatched of [
      { ...regionalProjection, deviceId: "cuda:0" },
      { ...regionalProjection, regionIds: ["mini-region-2", "mini-region-0"] },
      { ...regionalProjection, regionIds: ["mini-region-0", "mini-region-0"] },
      { ...regionalProjection, regionIds: ["link-bank.control"] }
    ]) expect(() => decodeMiniConnectedLoadDescriptor({ ...request, regionalProjection: mismatched })).toThrow(/regional.*projection/i);
  });

  it("binds separate CUDA cohort scope on the CPU Load wire without allowing a single-device alias", () => {
    const first = "cuda:GPU-00112233-0123-4567-89ab-fedcba098765", second = "cuda:GPU-01234567-0123-4567-89ab-fedcba098765";
    const cudaProjectionCohort = [
      { deviceId: first, regionIds: ["mini-region-0"] },
      { deviceId: second, regionIds: ["mini-region-1"] }
    ];
    const normalized = decodeMiniConnectedLoadDescriptor({ ...request, cudaProjectionCohort: [...cudaProjectionCohort].reverse() });
    expect(normalized.cudaProjectionCohort).toEqual(cudaProjectionCohort);
    expect(normalized.executionDevice).toBe("cpu");
    expect(Object.isFrozen(normalized.cudaProjectionCohort)).toBe(true);
    expect(() => decodeMiniConnectedLoadDescriptor({ ...request, cudaProjectionCohort, regionalProjection: cudaProjectionCohort[0] }))
      .toThrow(/cohort.*single|single.*cohort/i);
    expect(() => decodeMiniConnectedLoadDescriptor({ ...request, cudaProjectionCohort: [
      cudaProjectionCohort[0], { deviceId: "mps:0", regionIds: ["mini-region-1"] }] })).toThrow(/distinct.*CUDA/i);
  });

  it("publishes and retires a regional digest under the exact one-shot device selection", async () => {
    const root = await mkdtemp(join(tmpdir(), "mini-region-grant-fixture-"));
    const registry = new SharedResourceRegistry(join(root, "quotas.sqlite3"));
    const db = new DatabaseSync(registry.ledgerPath, { readOnly: true });
    try {
      registry.setRuntimeResidencyCollector(async () => ({ verified: true, sampledAtMs: Date.now(), familyResidentBytes: 0, ownerResidentBytes: {} }));
      const ram = await registry.admitRuntime("region-owner", GIB, GIB, { mode: "manual", physicalCeilingBytes: 4 * GIB,
        availableRamBytes: GIB, minimumAdditionalBytes: 0, minimumBudgetBytes: 4096 });
      const device = { deviceId: "mps:0", executionDevice: "mps", memoryGroupId: "ram:system", sharedWithRam: true, ceilingBytes: MIB };
      const scope = { deviceId: "mps:0", regionIds: ["mini-region-1"] };
      const grant = registry.issueMiniMetalChatGrant(ram, device, scope);
      const hash = createHash("sha256").update('{"deviceId":"mps:0","regionIds":["mini-region-1"]}').digest("hex");
      expect(db.prepare(`SELECT r.scope_sha256 FROM mini_regional_projection_grants r JOIN active_runtime_devices d
        ON r.owner=d.owner AND r.selection_sha256=d.selection_sha256 WHERE d.owner=? AND d.epoch=?`).get("region-owner", ram.epoch))
        .toEqual({ scope_sha256: hash });
      expect(grant.settle("not-written")).toBe(true);
      expect(db.prepare("SELECT * FROM mini_regional_projection_grants").all()).toEqual([]);
      expect(db.prepare("SELECT * FROM active_runtime_devices").all()).toEqual([]);
      expect(() => registry.issueMiniMetalChatGrant(ram, device, { ...scope, deviceId: "cuda:GPU-00112233-0123-4567-89ab-fedcba098765" }))
        .toThrow(/regional projection/i);
    } finally { db.close(); registry.close(); await rm(root, { recursive: true, force: true }); }
  });

  it("pins two dedicated CUDA region grants atomically and retires neither while an original arena is live", async () => {
    const root = await mkdtemp(join(tmpdir(), "mini-cuda-cohort-fixture-"));
    const registry = new SharedResourceRegistry(join(root, "quotas.sqlite3"));
    const db = new DatabaseSync(registry.ledgerPath);
    try {
      registry.setRuntimeResidencyCollector(async () => ({ verified: true, sampledAtMs: Date.now(), familyResidentBytes: 0, ownerResidentBytes: {} }));
      const ram = await registry.admitRuntime("cohort-owner", GIB, GIB, { mode: "manual", physicalCeilingBytes: 4 * GIB,
        availableRamBytes: GIB, minimumAdditionalBytes: 0, minimumBudgetBytes: 4096 });
      const first = "cuda:GPU-00112233-0123-4567-89ab-fedcba098765", second = "cuda:GPU-01234567-0123-4567-89ab-fedcba098765";
      const choice = (deviceId: string, ordinal: number, region: string) => ({
        declaration: { deviceId, executionDevice: `cuda:${ordinal}`, memoryGroupId: deviceId, sharedWithRam: false, ceilingBytes: GIB },
        scope: { deviceId, regionIds: [region] } });
      const left = choice(first, 0, "mini-region-0"), right = choice(second, 1, "mini-region-1");
      const publish = (items: Parameters<SharedResourceRegistry["issueMiniRegionalCudaChatCohort"]>[1]) =>
        registry.issueMiniRegionalCudaChatCohort(ram, items);
      expect(() => publish([left, choice(second, 1, "mini-region-0")])).toThrow(/disjoint/i);
      expect(() => publish([left, choice(first.toUpperCase().replace("CUDA:", "cuda:"), 1, "mini-region-1")])).toThrow(/distinct/i);
      expect(db.prepare("SELECT owner FROM active_runtime_devices").all()).toEqual([]);
      const grant = publish([right, left]);
      const records = db.prepare(`SELECT d.device_id,d.epoch,d.selection_sha256,c.cohort_sha256,c.scope_sha256 FROM active_runtime_devices d
        JOIN mini_regional_cuda_projection_cohorts c ON c.owner=d.owner AND c.selection_sha256=d.selection_sha256
        WHERE d.owner=? ORDER BY d.device_id`).all("cohort-owner");
      expect(records).toMatchObject([{ device_id: first, epoch: ram.epoch }, { device_id: second, epoch: ram.epoch }]);
      expect(records[0]?.cohort_sha256).toBe(records[1]?.cohort_sha256);
      expect(records[0]?.scope_sha256).not.toBe(records[1]?.scope_sha256);
      expect(() => registry.issueMiniCudaChatGrant(ram, left.declaration, left.scope)).toThrow();
      db.exec("CREATE TABLE ultra_device_leases(owner TEXT, device_id TEXT, epoch INTEGER, selection_sha256 TEXT)");
      db.prepare("INSERT INTO ultra_device_leases VALUES(?,?,?,?)").run("cohort-owner", second, ram.epoch, records[1]!.selection_sha256 as string);
      expect(grant.settle("terminal")).toBe(false);
      expect(db.prepare("SELECT owner FROM active_runtime_devices").all()).toHaveLength(2);
      db.prepare("DELETE FROM ultra_device_leases WHERE owner=? AND device_id=?").run("cohort-owner", second);
      expect(grant.settle("terminal")).toBe(true);
      expect(db.prepare("SELECT owner FROM active_runtime_devices").all()).toEqual([]);
      expect(db.prepare("SELECT owner FROM mini_regional_cuda_projection_cohorts").all()).toEqual([]);
      const other = await registry.admitRuntime("other-owner", GIB, GIB, { mode: "manual", physicalCeilingBytes: 4 * GIB,
        availableRamBytes: GIB, minimumAdditionalBytes: 0, minimumBudgetBytes: 4096 });
      const busy = registry.issueMiniCudaChatGrant(other, left.declaration, left.scope);
      expect(() => publish([left])).toThrow(/selected by another owner/);
      const remaining = publish([right, left]);
      const hash = (value: unknown) => createHash("sha256").update(JSON.stringify(value)).digest("hex");
      expect(db.prepare(`SELECT d.owner,d.device_id,c.cohort_sha256,c.scope_sha256 FROM active_runtime_devices d
        JOIN mini_regional_cuda_projection_cohorts c ON c.owner=d.owner AND c.selection_sha256=d.selection_sha256`).all())
        .toEqual([{ owner: "cohort-owner", device_id: second, cohort_sha256: hash([right.scope]), scope_sha256: hash(right.scope) }]);
      expect(remaining.settle("not-written")).toBe(true);
      expect(db.prepare("SELECT owner,device_id FROM active_runtime_devices").all()).toEqual([{ owner: "other-owner", device_id: first }]);
      expect(busy.settle("not-written")).toBe(true);
      const single = publish([left]);
      expect(db.prepare("SELECT cohort_sha256 FROM mini_regional_cuda_projection_cohorts").all())
        .toEqual([{ cohort_sha256: hash([left.scope]) }]);
      expect(single.settle("not-written")).toBe(true);
      expect(registry.activeRuntimeEpoch("cohort-owner")).toBe(ram.epoch);
    } finally { db.close(); registry.close(); await rm(root, { recursive: true, force: true }); }
  });

  it("reuses the checked allocator only for the same reviewed device and original region set", () => {
    const settings: DeviceResourceSettings = { version: 1, allowStorageSpill: true, autoIncreaseStorage: false, storageDirectories: [],
      allocations: [{ deviceId: "mps:0", enabled: true, mode: "manual", percent: 65, autoIncrease: false }],
      regionalExecution: { version: 1, mode: "manual", enabled: true, routes: [
        { regionId: "mini-region-1", deviceId: "mps:0", executionMode: "native" },
        { regionId: "mini-region-0", deviceId: "mps:0", executionMode: "native" }] } };
    const review = selectMiniRegionalProjection(settings, 2)!;
    expect(review).toEqual({ deviceId: "mps:0", regionIds: ["mini-region-0", "mini-region-1"] });
    expect(prepareMiniRegionalProjectionPreferences(settings, review, 2)).toMatchObject({ scope: review,
      settings: { allowStorageSpill: false, allocations: settings.allocations } });
    expect(prepareMiniRegionalProjectionPreferences(settings, { ...review, regionIds: ["mini-region-1"] }, 2)).toBeUndefined();
    const cpuRam = { deviceId: "ram:system", enabled: true, mode: "manual" as const, percent: 45, autoIncrease: true };
    const optedIn = { ...settings, storageDirectories: ["/owned-pool"], autoIncreaseStorage: true,
      allocations: [cpuRam, ...settings.allocations] };
    expect(prepareMiniRegionalProjectionPreferences(optedIn, review, 2)).toMatchObject({ scope: review, settings: {
      allowStorageSpill: false, autoIncreaseStorage: false, storageDirectories: [],
      allocations: [{ ...cpuRam, autoIncrease: false }, ...settings.allocations] } });
    expect(optedIn).toMatchObject({ storageDirectories: ["/owned-pool"], allocations: [cpuRam, ...settings.allocations] });
    expect(() => selectMiniRegionalProjection(settings, 9)).toThrow(/bounded/i);
  });

  it("only accepts confirmed companion Mini region assignments to existing fixed allocations", () => {
    const deviceId = "mps:0", storage = ["/approved-cold-root"];
    const deviceResources: DeviceResourceSettings = { version: 1, storageDirectories: storage,
      allowStorageSpill: true, autoIncreaseStorage: true, allocations: [
        { deviceId: "ram:system", enabled: true, mode: "manual", percent: 64, autoIncrease: true },
        { deviceId, enabled: true, mode: "manual", percent: 45, autoIncrease: false }
      ] };
    const config = { ...DEFAULT_CONFIG, architectureChoice: "mini", deviceResources,
      nativeArchitecture: { formatVersion: 9, regions: [{}, {}] } } as BrainConfig;
    expect(regional.companionMiniRegionalProjection(config)).toEqual({
      regionIds: ["mini-region-0", "mini-region-1"], deviceIds: [deviceId], enabled: false, routes: []
    });
    const route = { regionId: "mini-region-1", deviceId };
    const next = regional.checkedCompanionMiniRegionalProjection(config, { enabled: true, routes: [route] });
    expect(next).toEqual({ ...deviceResources, regionalExecution: { version: 1, mode: "manual", enabled: true,
      routes: [{ ...route, executionMode: "native" }] } });
    expect(regional.companionMiniRegionalProjection({ ...config, deviceResources: next })).toMatchObject({ enabled: true, routes: [route] });
    expect(regional.checkedCompanionMiniRegionalProjection({ ...config, deviceResources: next }, { enabled: false, routes: [] }))
      .toEqual({ ...deviceResources, regionalExecution: { version: 1, mode: "manual", enabled: false, routes: [] } });
    expect(regional.companionMiniRegionalProjection(DEFAULT_CONFIG)).toBeUndefined();
    for (const draft of [{ enabled: false, routes: [route] }, { enabled: true, routes: [route, route] },
      { enabled: true, routes: [{ ...route, regionId: "mini-region-2" }] },
      { enabled: true, routes: [{ ...route, deviceId: "cuda:0" }] },
      { enabled: true, routes: [route], allocations: [] }])
      expect(() => regional.checkedCompanionMiniRegionalProjection(config, draft)).toThrow();
    expect(deviceResources.regionalExecution).toBeUndefined();
    const cudaIds = ["cuda:GPU-00112233-0123-4567-89ab-fedcba098765", "cuda:GPU-01234567-0123-4567-89ab-fedcba098765"];
    const cuda = { ...config, deviceResources: { ...deviceResources, allocations: cudaIds.map(deviceId => ({
      deviceId, enabled: true, mode: "manual" as const, percent: 45, autoIncrease: false
    })) } };
    const cudaRoutes = cudaIds.map((deviceId, index) => ({ deviceId, regionId: `mini-region-${index}` }));
    expect(() => regional.checkedCompanionMiniRegionalProjection(cuda, { enabled: true, routes: cudaRoutes.slice(0, 1) })).toThrow(/each/i);
    expect(regional.checkedCompanionMiniRegionalProjection(cuda, { enabled: true, routes: cudaRoutes }).regionalExecution?.routes)
      .toEqual(cudaRoutes.map(route => ({ ...route, executionMode: "native" })));
    const observed = cudaIds.map((id, index): ResourceDevice => ({ id, backend: "cuda", kind: "gpu", label: id,
      executionDevice: `cuda:${index}`, memoryGroupId: id, unifiedMemory: false, nativeComputeSupported: false,
      tensorStorageSupported: true, allocatorLimitSupported: true, totalBytes: 2 * GIB, availableBytes: GIB,
      allocatedBytes: 0, reservedBytes: 0 }));
    expect(regional.companionMiniRegionalProjection(config, observed)?.candidateDeviceIds).toEqual([deviceId, ...cudaIds]);
    const joined = regional.checkedCompanionMiniRegionalProjection(config,
      { enabled: true, routes: cudaRoutes, deviceIds: cudaIds }, observed);
    expect(joined.allocations).toEqual([
      deviceResources.allocations[0], { ...deviceResources.allocations[1], enabled: false },
      ...cudaIds.map(deviceId => ({ deviceId, enabled: true, mode: "auto", percent: 90, autoIncrease: false }))
    ]);
    expect(joined.storageDirectories).toEqual(storage);
    expect(joined.regionalExecution?.routes).toEqual(cudaRoutes.map(route => ({ ...route, executionMode: "native" })));
    const saved = { ...config, deviceResources: joined };
    const cleared = regional.checkedCompanionMiniRegionalProjection(saved,
      { enabled: false, routes: [], deviceIds: [cudaIds[1]!] }, observed);
    expect(cleared.allocations.filter(row => row.enabled).map(row => row.deviceId)).toEqual(["ram:system", cudaIds[1]]);
    expect(() => regional.checkedCompanionMiniRegionalProjection(config,
      { enabled: true, routes: cudaRoutes, deviceIds: cudaIds }, observed.slice(0, 1))).toThrow();
    expect(() => regional.checkedCompanionMiniRegionalProjection(config,
      { enabled: true, routes: cudaRoutes, deviceIds: cudaIds }, [{ ...observed[0]!, miniRocmProjection: true }, observed[1]!])).toThrow();
  });

  it("reviews a complete explicitly routed CUDA cohort against dedicated physical GPU measurements", () => {
    const left = "cuda:GPU-00112233-0123-4567-89ab-fedcba098765", right = "cuda:GPU-01234567-0123-4567-89ab-fedcba098765";
    const settings: DeviceResourceSettings = { version: 1, allowStorageSpill: false, autoIncreaseStorage: false, storageDirectories: [],
      allocations: [right, left].map(deviceId => ({ deviceId, enabled: true, mode: "manual", percent: 50, autoIncrease: false })),
      regionalExecution: { version: 1, mode: "manual", enabled: true, routes: [
        { deviceId: right, regionId: "mini-region-2", executionMode: "native" }, { deviceId: left, regionId: "mini-region-0", executionMode: "native" }] } };
    const expected = [{ deviceId: left, regionIds: ["mini-region-0"] }, { deviceId: right, regionIds: ["mini-region-2"] }];
    const gpu = (id: string, n: number): ResourceDevice => ({ id, kind: "gpu", backend: "cuda", executionDevice: `cuda:${n}`,
      label: `NVIDIA ${n}`, memoryGroupId: id, unifiedMemory: false, nativeComputeSupported: false,
      tensorStorageSupported: true, allocatorLimitSupported: true, totalBytes: 10 * GIB, availableBytes: 4 * GIB,
      allocatedBytes: MIB, reservedBytes: 8 * MIB });
    const devices = [gpu(right, 0), gpu(left, 1)];
    const catalog: DeviceResourceTopology = { format: "omni-device-resource-topology", version: 1, measuredAt: new Date(0).toISOString(),
      platform: "Linux", architecture: "x64", devices, links: [], warnings: [], measurementRequested: false, neuralModelConstructed: false };
    expect(regional.selectMiniRegionalCudaProjectionCohort(settings, 3)).toEqual(expected);
    const review = (topology: DeviceResourceTopology, selected = expected) =>
      regional.reviewMiniRegionalCudaProjectionCohort(settings, selected, 3, topology, GIB);
    expect(review(catalog)).toEqual([
      { scope: expected[0], declaration: { deviceId: left, executionDevice: "cuda:1", memoryGroupId: left, sharedWithRam: false, ceilingBytes: 4 * GIB } },
      { scope: expected[1], declaration: { deviceId: right, executionDevice: "cuda:0", memoryGroupId: right, sharedWithRam: false, ceilingBytes: 4 * GIB } },
    ]);
    const autoRam = { deviceId: "ram:system", enabled: true, mode: "manual" as const, percent: 45, autoIncrease: true };
    expect(regional.reviewMiniRegionalCudaProjectionCohort({ ...settings, allocations: [autoRam, ...settings.allocations],
      allowStorageSpill: true, autoIncreaseStorage: true, storageDirectories: ["/owned-pool"] }, expected, 3, catalog, GIB))
      .toEqual(review(catalog));
    expect(review({ ...catalog, devices: [] })).toBeUndefined();
    expect(review({ ...catalog, devices: [devices[0]!] })).toEqual([review(catalog)![1]]);
    expect(review({ ...catalog, devices: [devices[0]!, gpu(left, 0)] })).toBeUndefined();
    expect(review({ ...catalog, devices: [devices[0]!, { ...devices[1]!, miniCudaDirect: true, tensorStorageSupported: false,
      allocatorLimitSupported: false, allocatedBytes: null, reservedBytes: null }] })).toEqual([review(catalog)![1]]);
    expect(review(catalog, [expected[0]!, { ...expected[1]!, regionIds: ["mini-region-1"] }])).toBeUndefined();
    expect(() => regional.selectMiniRegionalCudaProjectionCohort(settings, 2)).toThrow(/regions/i);
    expect(() => regional.selectMiniRegionalCudaProjectionCohort({ ...settings,
      regionalExecution: { ...settings.regionalExecution!, routes: [settings.regionalExecution!.routes[0]!] } }, 3)).toThrow(/each.*region/i);
  });

  it("sizes each original region's resident context and rounds separate K/V files", () => {
    expect(priceMiniConnectedRegionalKv([{ width: 32, layers: 1, workspaceSlots: 8 }, { width: 64, layers: 1, workspaceSlots: 8 }],
      16, 8, 4096, 32000)).toEqual({ residentBytes: 32000, regionResidentBytes: [13920, 18080], scratchBytes: 16384,
      largestColdPageBytes: 4096, regions: [{ regionId: "mini-region-0", scratchBytes: 8192 }, { regionId: "mini-region-1", scratchBytes: 8192 }] });
  });

  it("does not charge every cold page against the primary disk when the selected external drive can hold it", () => {
    const group = (physicalGroup: string, primaryVolume: boolean, availableBytes: number) => ({
      physicalGroup, primaryVolume, availableBytes, ceilingBytes: availableBytes, allocationUnitBytes: 4096,
      allocatedBytes: 0, pendingBytes: 0, unmaterializedPromiseBytes: 0, ownerBytes: 0
    });
    const external = group("external", false, 48 * GIB);
    const make = (diskFreeBytes: number, groups: AuthorizedSpillStorageSnapshot["groups"]) => planWorkingMemory({
      request: { mode: "auto" }, hardwareTier: "micro", acceleratorAvailable: false, modelBytes: 8 * MIB,
      resources: { totalMemoryBytes: 4 * GIB, availableMemoryBytes: 3 * GIB, diskTotalBytes: 64 * GIB, diskFreeBytes },
      benchmark: { measuredAt: new Date(0).toISOString(), sampleBytes: 4096,
        memoryBytesPerSecond: 10 * GIB, storageBytesPerSecond: 300 * MIB, cacheHit: true },
      savedMini: { selectedRoleBytes: 8 * MIB, trainingMasterBytes: MIB, contextTokens: 131_072, contextFloorTokens: 131_072 },
      modelHiddenSize: 256, modelLayers: 16, modelContextLimitTokens: 131_072, fixedWorkingMemoryItems: 32,
      miniPrimaryKvSpill: true, allowStorageSpill: false, admissionScope: "existing-runtime",
      spillStorage: { authorized: true, groups, largestSharedPoolBytes: 48 * GIB, sharedUsedBytes: 0, sharedPendingBytes: 0, ownerBytes: 0 }
    });
    const reference = make(32 * GIB, [external]);
    const cold = reference.context.evidence.contextOffloadBudgetBytes!;
    expect(cold).toBeGreaterThan(MIB);
    const base = reference.diskSpace.checkpointBytes + reference.diskSpace.operationWriteBytes + reference.diskSpace.mandatoryReserveBytes;
    const primaryHeadroom = Math.floor(cold / 4);
    const mixed = make(base + primaryHeadroom, [external, group("primary", true, base + primaryHeadroom)]);
    expect(mixed.context.evidence.contextOffloadBudgetBytes).toBe(cold);
    expect(mixed.diskSpace).toMatchObject({ maximumWorkingMemorySpillBytes: 0, paused: false });
    expect(mixed.diskSpace.projectedAboveReserveBytes).toBe(primaryHeadroom);
    const primary = group("primary", true, base + primaryHeadroom);
    const shortfall = Math.floor(primaryHeadroom / 2);
    const partial = make(base + primaryHeadroom, [{ ...external, availableBytes: cold - shortfall }, primary]);
    expect(partial.diskSpace).toMatchObject({ maximumWorkingMemorySpillBytes: shortfall, paused: false,
      projectedAboveReserveBytes: primaryHeadroom - shortfall });
    const unavailable = make(base + primaryHeadroom, [{ ...external, availableBytes: 0 }, primary]);
    expect(unavailable.allowed).toBe(false);
    expect(unavailable.diskSpace).toMatchObject({ maximumWorkingMemorySpillBytes: cold, paused: true });
  });

  it("saves policy controls without persisting a hypothetical spill or changing the selected graph", () => {
    const config: BrainConfig = { ...DEFAULT_CONFIG, nativeArchitecture: { formatVersion: 9 } as BrainConfig["nativeArchitecture"],
      workingMemoryMode: "manual", contextWindowTokens: 256, workingMemorySlots: 128, storagePoolBytes: 64 * MIB, contextOffloadBudgetBytes: 0 };
    const rcc = planWorkingMemory({ request: { mode: "auto" }, resources: { totalMemoryBytes: 16 * GIB, availableMemoryBytes: 12 * GIB,
      diskTotalBytes: 256 * GIB, diskFreeBytes: 24 * GIB }, benchmark: { measuredAt: new Date(0).toISOString(), sampleBytes: 4096,
      memoryBytesPerSecond: 10 * GIB, storageBytesPerSecond: 300 * MIB, cacheHit: true }, hardwareTier: "micro",
      acceleratorAvailable: false, modelBytes: MIB });
    rcc.context.evidence.contextOffloadBudgetBytes = 8192;
    rcc.resources.configuredMemorySpillBytes = 6144;
    expect(reviewedResourceEnvelope(config, rcc, "manual", 37)).toMatchObject({ systemRamMode: "manual", systemRamSharePercent: 37,
      nativeArchitecture: config.nativeArchitecture, workingMemoryMode: "manual", contextWindowTokens: 256, workingMemorySlots: 128,
      memoryOffloadBytes: 0, contextOffloadBudgetBytes: 0 });
  });
});
