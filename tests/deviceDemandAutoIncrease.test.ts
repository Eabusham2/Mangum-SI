import { describe, expect, it } from "vitest";
import { planDeviceResources } from "../src/main/deviceResourcePlan";
import type { DeviceResourceAllocation, DeviceResourceDemand, DeviceResourceSettings, DeviceResourceTopology, ResourceDevice } from "../src/shared/deviceResources";

function device(id: string, kind: ResourceDevice["kind"], total: number, group = id): ResourceDevice {
  return { id, label: id, kind, backend: kind === "storage" ? "filesystem" : "cpu",
    executionDevice: "cpu", memoryGroupId: group, totalBytes: total, availableBytes: total,
    allocatedBytes: 0, reservedBytes: 0, unifiedMemory: false, nativeComputeSupported: true };
}
const hardware: DeviceResourceTopology = { format: "omni-device-resource-topology", version: 1,
  measuredAt: "2026-11-07T00:00:00Z", platform: "metadata-only", architecture: "metadata-only",
  devices: [device("ram:system", "ram", 2000), device("gpu:one", "gpu", 1000), device("storage:one", "storage", 1000)],
  links: [], measurementRequested: false, neuralModelConstructed: false, warnings: [] };
const demand: DeviceResourceDemand = { modelBytes: 0, fixedRuntimeBytes: 0, contextBytesPerToken: 1,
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
    const plan = planDeviceResources(hardware, selected, { ...demand, deviceDemandBytes: { "gpu:one": 405 } });
    const budget = plan.budgets.find(b => b.deviceId === "gpu:one")!;
    expect(budget).toMatchObject({ baselineCeilingBytes: 450, authorizedMaximumBytes: 900,
      ceilingBytes: 459, effectivePercent: 51, demandAutoIncrease: { fitsSelectedMargin: true, raised: true } });
    expect(selected).toEqual(before);
  });
  it("never raises a locked manual ceiling or activates a disabled device", () => {
    const disabled = { ...choice("gpu:one"), enabled: false };
    for (const selected of [choice("gpu:one", 50, false), disabled]) {
      const plan = planDeviceResources(hardware, settings([selected]), { ...demand, deviceDemandBytes: { "gpu:one": 600 } });
      expect(plan.budgets.find(b => b.deviceId === "gpu:one")!.ceilingBytes).toBe(selected.enabled ? 450 : 0);
      expect(plan.fits).toBe(false);
    }
  });
  it("requires both storage flags, and leaves actual drive permission to its normal authority", () => {
    const request = { ...demand, deviceDemandBytes: { "storage:one": 600 } };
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
    const request = { ...demand, deviceDemandBytes: { "ram:system": 270 } };
    const unchanged = planDeviceResources(hardware, selected, request);
    expect(unchanged.budgets.find(b => b.deviceId === "ram:system")!.ceilingBytes).toBe(300);
    const reviewed = planDeviceResources(hardware, selected, { ...request, systemRamMaximumBytes: 1000 });
    expect(reviewed.budgets.find(b => b.deviceId === "ram:system")!).toMatchObject({ ceilingBytes: 310,
      authorizedMaximumBytes: 1000, effectivePercent: 31, reserveBytes: 1000 });
  });
  it("preauthorizes only opted-in observed capacity and rejects unbound demand keys", () => {
    const plan = planDeviceResources(hardware, settings([choice("gpu:one")]), demand);
    expect(plan.budgets.find(b => b.deviceId === "gpu:one")!).toMatchObject({ ceilingBytes: 450, authorizedMaximumBytes: 900 });
    expect(() => planDeviceResources(hardware, settings([]), { ...demand, deviceDemandBytes: { "gpu:missing": 1 } })).toThrow(/identit/);
    expect(() => planDeviceResources(hardware, settings([]), { ...demand, deviceDemandBytes: { "gpu:one": NaN } })).toThrow();
  });
  it("shared/unified GPU demand stays inside the one reviewed RAM pool", () => {
    const unified = { ...hardware, devices: [hardware.devices[0]!, { ...hardware.devices[1]!, memoryGroupId: "ram:system", unifiedMemory: true }] };
    const plan = planDeviceResources(unified, settings([choice("gpu:one")]), {
      ...demand, systemRamMaximumBytes: 350, deviceDemandBytes: { "gpu:one": 340 } });
    const gpu = plan.budgets.find(b => b.deviceId === "gpu:one")!;
    expect(gpu.ceilingBytes).toBeLessThanOrEqual(350);
    expect(gpu.demandAutoIncrease?.fitsSelectedMargin).toBe(false);
    expect(plan.fits).toBe(false);
  });
  it("never expands a RAM ceiling beyond observed physical capacity", () => {
    const plan = planDeviceResources(hardware, settings([choice("ram:system", 30)]), {
      ...demand, systemRamMaximumBytes: 3000, deviceDemandBytes: { "ram:system": 2300 } });
    const ram = plan.budgets.find(b => b.deviceId === "ram:system")!;
    expect(ram.authorizedMaximumBytes).toBe(2000);
    expect(ram.ceilingBytes).toBeLessThanOrEqual(2000);
    expect(plan.fits).toBe(false);
  });
});
