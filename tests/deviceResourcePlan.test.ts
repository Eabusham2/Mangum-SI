import { describe, expect, it } from "vitest";
import {
  planDeviceResources,
  validateDeviceResourceSettings,
  validateDeviceResourceTopology,
  validateRegionalExecutionSettings
} from "../src/main/deviceResourcePlan";
import type {
  DeviceResourceDemand,
  DeviceResourceSettings,
  DeviceResourceTopology,
  ResourceDevice,
  DeviceResourceAllocation
} from "../src/shared/deviceResources";
import { demandAllocationIncrease, type DemandAllocationInput } from "../src/main/demandAllocation";

const GiB = 1024 ** 3;
const selected: DeviceResourceSettings = { version: 1, allocations: [], storageDirectories: [], allowStorageSpill: true, autoIncreaseStorage: false };
const demand: DeviceResourceDemand = { modelBytes: GiB, fixedRuntimeBytes: GiB, contextBytesPerToken: 4096,
  requestedContextTokens: 8192, systemRamBudgetBytes: 8 * GiB, diskReserveBytes: 20 * GiB };
const device = (patch: Partial<ResourceDevice>): ResourceDevice => ({ id: "ram:system", label: "RAM", kind: "ram", backend: "cpu",
  memoryGroupId: "ram:system", executionDevice: "cpu", totalBytes: 16 * GiB, availableBytes: 12 * GiB,
  allocatedBytes: GiB, reservedBytes: GiB, unifiedMemory: false, nativeComputeSupported: true, ...patch });
const topology = (devices: ResourceDevice[] = [device({})]): DeviceResourceTopology => ({ format: "omni-device-resource-topology", version: 1,
  measuredAt: "2026-10-06T00:00:00Z", platform: "fixture", architecture: "arm64", devices, links: [],
  measurementRequested: false, neuralModelConstructed: false, warnings: [] });

describe("measured device resource planning", () => {
  it("counts unified CPU/Metal memory and shared disk containers only once", () => {
    const source = topology([device({}), device({ id: "mps:0", label: "Metal", kind: "gpu", backend: "mps", executionDevice: "mps", unifiedMemory: true }),
      device({ id: "storage:a", label: "A", kind: "storage", backend: "filesystem", executionDevice: undefined, memoryGroupId: "apfs:disk3", totalBytes: 500 * GiB, availableBytes: 100 * GiB, nativeComputeSupported: false }),
      device({ id: "storage:b", label: "B", kind: "storage", backend: "filesystem", executionDevice: undefined, memoryGroupId: "apfs:disk3", totalBytes: 500 * GiB, availableBytes: 100 * GiB, nativeComputeSupported: false })]);
    const plan = planDeviceResources(source, selected, demand);
    expect(plan.physicalMemoryCapacityBytes).toBe(16 * GiB);
    expect(plan.selectedMemoryCapacityBytes).toBe(8 * GiB);
    expect(plan.selectedStorageCapacityBytes).toBe(72 * GiB);
    expect(plan.admittedContextMaximumTokens).toBeUndefined();
    expect(plan.maximumBasis).toBe("weighted-state-and-reserves-deduplicated-physical-pools");
  });

  it("keeps saved capacities independent of current free memory and does not inflate a host ceiling", () => {
    const first = planDeviceResources(topology(), selected, demand);
    const pressured = planDeviceResources(topology([device({ availableBytes: 0 })]), selected, demand);
    expect(pressured.projectedContextMaximumTokens).toBe(first.projectedContextMaximumTokens);
    expect(pressured.budgets[0]!.currentlyAvailableBytes).toBe(0);
    expect(planDeviceResources(topology(), selected, { ...demand, systemRamBudgetBytes: 100 * GiB }).budgets[0]!.ceilingBytes).toBe(16 * GiB);
  });

  it("rejects a model larger than selected capacity even with a zero-token request", () => {
    const result = planDeviceResources(topology(), selected, { ...demand, modelBytes: 100 * GiB, requestedContextTokens: 0 });
    expect(result.fits).toBe(false);
    expect(result.projectedContextMaximumTokens).toBe(0);
    expect(result.blockers.join(" ")).toMatch(/weighted model and fixed runtime/);
  });

  it("keeps slow storage opt-in and rejects unavailable selected devices", () => {
    const source = topology([device({}), device({ id: "storage:a", label: "A", kind: "storage", backend: "filesystem", executionDevice: undefined,
      memoryGroupId: "volume:1", totalBytes: 500 * GiB, availableBytes: 100 * GiB, nativeComputeSupported: false })]);
    const noSpill = planDeviceResources(source, { ...selected, allowStorageSpill: false }, demand);
    expect(noSpill.selectedStorageCapacityBytes).toBe(0);
    const missing = planDeviceResources(source, { ...selected, allocations: [
      { deviceId: "cuda:missing", enabled: true, mode: "manual", percent: 50, autoIncrease: false }
    ] }, demand);
    expect(missing.fits).toBe(false);
    expect(missing.blockers.join(" ")).toMatch(/unavailable/);
  });

  it("orders devices by measured transfer-plus-local rate rather than GPU branding", () => {
    const measurement = (bytesPerSecond: number) => ({ bytesPerSecond, sampleBytes: 4096, runs: 3,
      medianNanoseconds: 1000, measuredAt: "2026-10-06T00:00:00Z", scope: "memory-copy" as const });
    const source = topology([device({ measurement: measurement(1000) }),
      device({ id: "cuda:fast", label: "GPU", kind: "gpu", backend: "cuda", executionDevice: "cuda:0", memoryGroupId: "cuda:fast", measurement: measurement(5000) }),
      device({ id: "cuda:unknown", label: "Other GPU", kind: "gpu", backend: "cuda", executionDevice: "cuda:1", memoryGroupId: "cuda:unknown" })]);
    source.links = [{ from: "ram:system", to: "cuda:fast", peerAccess: null, measurement: { ...measurement(100), scope: "device-transfer" } },
      { from: "cuda:fast", to: "ram:system", peerAccess: null, measurement: { ...measurement(50), scope: "device-transfer" } }];
    const result = planDeviceResources(source, selected, demand);
    expect(result.placementOrder).toEqual(["ram:system", "cuda:fast", "cuda:unknown"]);
    expect(result.tiering).toMatchObject({ policy: "compute-relative-staged-round-trip", wholePathPerformanceMeasured: false,
      selectionsChanged: false });
    expect(result.tiering!.tiers[1]!.secondsPerByte).toBeCloseTo(1 / 5000 + 1 / 100 + 1 / 50);
  });

  it("keeps tiering diagnostic-only without tightening unmeasured device selection or fit", () => {
    const source = topology([device({}), device({ id: "cuda:unmeasured", kind: "gpu", backend: "cuda", executionDevice: "cuda:0",
      memoryGroupId: "gpu:0", measurement: undefined })]);
    const result = planDeviceResources(source, selected, demand);
    expect(result.fits).toBe(true);
    expect(result.blockers).toEqual([]);
    expect(result.budgets.find(budget => budget.deviceId === "cuda:unmeasured")!.enabled).toBe(true);
    expect(result.tiering!.tiers.every(tier => tier.basis === "unmeasured")).toBe(true);
  });

  it("validates unknown input fields, all required counts, exact arithmetic, and resource identities", () => {
    expect(() => validateDeviceResourceSettings({ ...selected, allocations: [{ deviceId: "ram:system", enabled: true, mode: "manual", percent: 29, autoIncrease: false }] })).toThrow();
    expect(() => validateDeviceResourceSettings({ ...selected, hostCapacityBytes: 999999 })).toThrow();
    expect(() => validateDeviceResourceTopology(topology([device({}), device({})]))).toThrow();
    const partial = { ...demand }; delete (partial as Partial<DeviceResourceDemand>).fixedRuntimeBytes;
    expect(() => planDeviceResources(topology(), selected, partial)).toThrow();
    expect(() => planDeviceResources(topology(), selected, { ...demand, modelBytes: Number.MAX_SAFE_INTEGER, fixedRuntimeBytes: 1 })).toThrow(/exact integer/);
  });
});

function autoIncreaseDevice(id: string, kind: ResourceDevice["kind"], total: number, group = id): ResourceDevice {
  return { id, label: id, kind, backend: kind === "storage" ? "filesystem" : "cpu",
    executionDevice: "cpu", memoryGroupId: group, totalBytes: total, availableBytes: total,
    allocatedBytes: 0, reservedBytes: 0, unifiedMemory: false, nativeComputeSupported: true };
}
const hardware: DeviceResourceTopology = { format: "omni-device-resource-topology", version: 1,
  measuredAt: "2026-11-07T00:00:00Z", platform: "metadata-only", architecture: "metadata-only",
  devices: [autoIncreaseDevice("ram:system", "ram", 2000), autoIncreaseDevice("gpu:one", "gpu", 1000), autoIncreaseDevice("storage:one", "storage", 1000)],
  links: [], measurementRequested: false, neuralModelConstructed: false, warnings: [] };
const increaseDemand: DeviceResourceDemand = { modelBytes: 0, fixedRuntimeBytes: 0, contextBytesPerToken: 1,
  requestedContextTokens: 0, systemRamBudgetBytes: 300, diskReserveBytes: 0 };
const choice = (id: string, percent = 50, autoIncrease = true): DeviceResourceAllocation => ({ deviceId: id,
  enabled: true, mode: "manual", percent, autoIncrease });
function settings(allocations: DeviceResourceAllocation[], changes: Partial<DeviceResourceSettings> = {}): DeviceResourceSettings {
  return { version: 1, allocations, storageDirectories: [], allowStorageSpill: true, autoIncreaseStorage: false, ...changes };
}

describe("Main-only per-device demand auto-increase", () => {
  it("raises an opted-in GPU operating ceiling, with a separate reviewed maximum", () => {
    const selected = settings([choice("gpu:one")]);
    const before = structuredClone(selected);
    const plan = planDeviceResources(hardware, selected, { ...increaseDemand, deviceDemandBytes: { "gpu:one": 405 } });
    const budget = plan.budgets.find(b => b.deviceId === "gpu:one")!;
    expect(budget).toMatchObject({ baselineCeilingBytes: 450, authorizedMaximumBytes: 900,
      ceilingBytes: 459, effectivePercent: 51, demandAutoIncrease: { fitsSelectedMargin: true, raised: true } });
    expect(selected).toEqual(before);
  });
  it("never raises a locked manual ceiling or activates a disabled device", () => {
    const disabled = { ...choice("gpu:one"), enabled: false };
    for (const selected of [choice("gpu:one", 50, false), disabled]) {
      const plan = planDeviceResources(hardware, settings([selected]), { ...increaseDemand, deviceDemandBytes: { "gpu:one": 600 } });
      expect(plan.budgets.find(b => b.deviceId === "gpu:one")!.ceilingBytes).toBe(selected.enabled ? 450 : 0);
      expect(plan.fits).toBe(false);
    }
  });
  it("requires both storage flags, and leaves actual drive permission to its normal authority", () => {
    const request = { ...increaseDemand, deviceDemandBytes: { "storage:one": 600 } };
    const off = planDeviceResources(hardware, settings([choice("storage:one")]), request);
    expect(off.budgets.find(b => b.deviceId === "storage:one")!.ceilingBytes).toBe(500);
    const on = planDeviceResources(hardware, settings([choice("storage:one")], { autoIncreaseStorage: true }), request);
    expect(on.budgets.find(b => b.deviceId === "storage:one")!).toMatchObject({ ceilingBytes: 670,
      authorizedMaximumBytes: 1000, demandAutoIncrease: { preferencesMutated: false } });
    const disabled = planDeviceResources(hardware, settings([choice("storage:one")], {
      autoIncreaseStorage: true, allowStorageSpill: false }), request);
    expect(disabled.budgets.find(b => b.deviceId === "storage:one")!.ceilingBytes).toBe(0);
  });
  it("cannot increase RAM without Main's separately measured safe maximum", () => {
    const selected = settings([choice("ram:system", 30)]);
    const request = { ...increaseDemand, deviceDemandBytes: { "ram:system": 270 } };
    const unchanged = planDeviceResources(hardware, selected, request);
    expect(unchanged.budgets.find(b => b.deviceId === "ram:system")!.ceilingBytes).toBe(300);
    const reviewed = planDeviceResources(hardware, selected, { ...request, systemRamMaximumBytes: 1000 });
    expect(reviewed.budgets.find(b => b.deviceId === "ram:system")!).toMatchObject({ ceilingBytes: 310,
      authorizedMaximumBytes: 1000, effectivePercent: 31, reserveBytes: 1000 });
  });
  it("preauthorizes only opted-in observed capacity and rejects unbound demand keys", () => {
    const plan = planDeviceResources(hardware, settings([choice("gpu:one")]), increaseDemand);
    expect(plan.budgets.find(b => b.deviceId === "gpu:one")!).toMatchObject({ ceilingBytes: 450, authorizedMaximumBytes: 900 });
    expect(() => planDeviceResources(hardware, settings([]), { ...increaseDemand, deviceDemandBytes: { "gpu:missing": 1 } })).toThrow(/identit/);
    expect(() => planDeviceResources(hardware, settings([]), { ...increaseDemand, deviceDemandBytes: { "gpu:one": NaN } })).toThrow();
  });
  it("shared/unified GPU demand stays inside the one reviewed RAM pool", () => {
    const unified = { ...hardware, devices: [hardware.devices[0]!, { ...hardware.devices[1]!, memoryGroupId: "ram:system", unifiedMemory: true }] };
    const plan = planDeviceResources(unified, settings([choice("gpu:one")]), {
      ...increaseDemand, systemRamMaximumBytes: 350, deviceDemandBytes: { "gpu:one": 340 } });
    const gpu = plan.budgets.find(b => b.deviceId === "gpu:one")!;
    expect(gpu.ceilingBytes).toBeLessThanOrEqual(350);
    expect(gpu.demandAutoIncrease?.fitsSelectedMargin).toBe(false);
    expect(plan.fits).toBe(false);
  });
  it("never expands a RAM ceiling beyond observed physical capacity", () => {
    const plan = planDeviceResources(hardware, settings([choice("ram:system", 30)]), {
      ...increaseDemand, systemRamMaximumBytes: 3000, deviceDemandBytes: { "ram:system": 2300 } });
    const ram = plan.budgets.find(b => b.deviceId === "ram:system")!;
    expect(ram.authorizedMaximumBytes).toBe(2000);
    expect(ram.ceilingBytes).toBeLessThanOrEqual(2000);
    expect(plan.fits).toBe(false);
  });
});

const input: DemandAllocationInput = { currentCeilingBytes: 1000, capacityBytes: 2000,
  authorizedMaximumBytes: 2000, requiredBytes: 900, enabled: true, autoIncrease: true };
const rule = (changes: Partial<DemandAllocationInput> = {}) => demandAllocationIncrease({ ...input, ...changes });

describe("pure opt-in demand allocation", () => {
  it("grows at exactly 90 percent with whole-percent operating headroom", () => {
    expect(rule()).toMatchObject({ ceilingBytes: 1020, effectivePercent: 51, recommendedCeilingBytes: 1001,
      raised: true, fitsSelectedMargin: true, preferencesMutated: false });
    expect(rule({ requiredBytes: 899 }).ceilingBytes).toBe(1000);
  });
  it("never changes an unauthorized manual ceiling or activates a disabled device", () => {
    expect(rule({ autoIncrease: false })).toMatchObject({ ceilingBytes: 1000, raised: false, fitsSelectedMargin: false });
    expect(rule({ enabled: false })).toMatchObject({ ceilingBytes: 0, raised: false });
    expect(rule({ currentCeilingBytes: 0, requiredBytes: 0 }).ceilingBytes).toBe(0);
  });
  it("keeps Main grant and physical capacity separate, with no invented allocation", () => {
    expect(rule({ authorizedMaximumBytes: 1000 })).toMatchObject({ ceilingBytes: 1000,
      requiresReviewedGrant: true, fitsSelectedMargin: false });
    expect(rule({ capacityBytes: 1000, authorizedMaximumBytes: 3000, requiredBytes: 950 }))
      .toMatchObject({ ceilingBytes: 1000, capacityInsufficient: true, fitsSelectedMargin: false });
  });
  it("does not shrink a remembered drive ceiling when current free space falls", () => {
    expect(rule({ capacityBytes: 500, authorizedMaximumBytes: 1000, requiredBytes: 800 }))
      .toMatchObject({ ceilingBytes: 1000, effectivePercent: null, raised: false });
  });
  it("clamps operational bytes if the reviewed grant is below the remembered selection", () => {
    expect(rule({ authorizedMaximumBytes: 500, requiredBytes: 600 })).toMatchObject({
      ceilingBytes: 500, grantBelowRememberedSelection: true, fitsSelectedMargin: false, preferencesMutated: false });
  });
  it("keeps strict margin when byte capacity is not divisible by 100", () => {
    const actual = rule({ currentCeilingBytes: 40, capacityBytes: 103, authorizedMaximumBytes: 103, requiredBytes: 44 });
    expect(actual.ceilingBytes * 9).toBeGreaterThan(440);
    expect(actual.ceilingBytes).toBeLessThanOrEqual(103);
  });
  it("uses exact safe integer arithmetic and rejects fabricated byte counts", () => {
    expect(rule({ currentCeilingBytes: Number.MAX_SAFE_INTEGER, capacityBytes: Number.MAX_SAFE_INTEGER,
      authorizedMaximumBytes: Number.MAX_SAFE_INTEGER, requiredBytes: Number.MAX_SAFE_INTEGER }))
      .toMatchObject({ ceilingBytes: Number.MAX_SAFE_INTEGER, recommendedCeilingBytes: null,
        recommendedCeilingExceedsSafeInteger: true });
    for (const requiredBytes of [-1, 1.5, Infinity, NaN, Number.MAX_SAFE_INTEGER + 1]) expect(() => rule({ requiredBytes })).toThrow();
  });
});

describe("explicit regional allocation settings", () => {
  const original: DeviceResourceSettings = { version: 1, allocations: [], allowStorageSpill: false, autoIncreaseStorage: false, storageDirectories: [] };

  it("preserves absent settings and requires exact manual routes, device enablement and per-route fallback review", () => {
    expect(validateDeviceResourceSettings(original)).toEqual(original);
    expect(validateDeviceResourceSettings(original)).not.toHaveProperty("regionalExecution");
    const route = { regionId: "decoder.regions.0.decoder.blocks.1", deviceId: "cuda:GPU-A", executionMode: "packed-cpu-tile-fallback" as const,
      acknowledgePackedCpuFallback: true as const };
    const regional = { version: 1 as const, enabled: true, mode: "manual" as const, routes: [route] };
    expect(() => validateDeviceResourceSettings({ ...original, regionalExecution: regional })).toThrow("enabled device");
    const saved = validateDeviceResourceSettings({ ...original, allocations: [{ deviceId: route.deviceId, enabled: true, mode: "manual", percent: 50, autoIncrease: false }], regionalExecution: regional });
    expect(saved.regionalExecution).toEqual(regional);
    expect(saved.regionalExecution).not.toHaveProperty("epoch");
    for (const changed of [{ ...regional, epoch: "imported-active-authority" }, { ...regional, mode: "auto" },
      { ...regional, routes: [{ ...route, acknowledgePackedCpuFallback: undefined }] }, { ...regional, routes: [route, route] }]) {
      expect(() => validateRegionalExecutionSettings(changed)).toThrow();
    }
  });

  it("admits verified CUDA storage without granting native computation, an implicit route, or a real context maximum", () => {
    const topology: DeviceResourceTopology = { format: "omni-device-resource-topology", version: 1, measuredAt: "2026-10-15T00:00:00Z",
      platform: "fixture", architecture: "fixture", measurementRequested: false, neuralModelConstructed: false, warnings: [], links: [],
      devices: [{ id: "ram:system", label: "RAM", kind: "ram", backend: "cpu", executionDevice: "cpu", memoryGroupId: "ram:system",
        totalBytes: 16 * 1024 ** 3, availableBytes: 12 * 1024 ** 3, allocatedBytes: 0, reservedBytes: 0, unifiedMemory: false, nativeComputeSupported: true },
        { id: "cuda:GPU-A", label: "CUDA fixture", kind: "gpu", backend: "cuda", executionDevice: "cuda:0", memoryGroupId: "physical:A",
          totalBytes: 8 * 1024 ** 3, availableBytes: 6 * 1024 ** 3, allocatedBytes: 0, reservedBytes: 0, unifiedMemory: false,
          nativeComputeSupported: false, unavailableReason: "native-packed-compute-kernel-unavailable" }] };
    const allocation = { deviceId: "cuda:GPU-A", enabled: true, mode: "manual" as const, percent: 50, autoIncrease: false };
    const demand = { modelBytes: 1024, fixedRuntimeBytes: 1024, contextBytesPerToken: 128, requestedContextTokens: 32,
      systemRamBudgetBytes: 8 * 1024 ** 3, diskReserveBytes: 20 * 1024 ** 3 };
    const without = planDeviceResources(topology, { ...original, allocations: [allocation] }, demand);
    // Verified tensor storage is useful without a native packed CUDA kernel.
    // Only ResourcePlanner's actual retained-page geometry can admit context;
    // this lower-level device projection must not grant a compute route.
    expect(without.executionBlockers).toEqual([]);
    expect(without.admittedContextMaximumTokens).toBeUndefined();
    expect(validateDeviceResourceSettings({ ...original, allocations: [allocation] })).not.toHaveProperty("regionalExecution");
    const acknowledged = planDeviceResources(topology, { ...original, allocations: [allocation], regionalExecution: {
      version: 1, enabled: true, mode: "manual", routes: [{ regionId: "decoder.blocks.0", deviceId: allocation.deviceId,
        executionMode: "packed-cpu-tile-fallback", acknowledgePackedCpuFallback: true }] } }, demand);
    expect(acknowledged.executionBlockers).toEqual([]);
    expect(acknowledged.admittedContextMaximumTokens).toBeUndefined();
    expect(topology.devices[1]!.nativeComputeSupported).toBe(false);
  });
});
