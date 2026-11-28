import { expect, it } from "vitest";
import { validateDeviceResourceTopology, planDeviceResources } from "../src/main/deviceResourcePlan";
import { isMiniVulkanProjectionDeclaration, planMiniVulkanProjection } from "../src/main/miniVulkanProjection";
import { type DeviceResourceSettings, type DeviceResourceTopology,
  deviceTensorTransportSupported, nativeDeviceComputeSupported, retainedDeviceStorageSupported } from "../src/shared/deviceResources";

const ram = 8 * 1024 ** 3;
const id = "vulkan:0123456789abcdef0123456789abcdef";
const topology = (unifiedMemory: boolean): DeviceResourceTopology => ({ format: "omni-device-resource-topology",
  version: 1, platform: "Linux", architecture: "x86_64", measuredAt: new Date().toISOString(), links: [],
  neuralModelConstructed: false, measurementRequested: false, warnings: [], devices: [
    { kind: "ram", id: "ram:system", backend: "cpu", label: "RAM", executionDevice: "cpu", memoryGroupId: "ram:system",
      totalBytes: ram, availableBytes: ram, allocatedBytes: 0, reservedBytes: null, unifiedMemory: false, nativeComputeSupported: true },
    { kind: "gpu", id, backend: "vulkan", label: "Intel Graphics · Vulkan · Mini projection", executionDevice: id,
      memoryGroupId: unifiedMemory ? "ram:system" : id, miniVulkanDirect: true, unifiedMemory, nativeComputeSupported: false,
      tensorStorageSupported: false, allocatorLimitSupported: false, totalBytes: ram, recommendedLimitBytes: ram,
      availableBytes: 1024 ** 3, allocatedBytes: null, reservedBytes: null },
  ] });
const settings = (enabled = true): DeviceResourceSettings => ({ version: 1, storageDirectories: [],
  allowStorageSpill: false, autoIncreaseStorage: false, allocations: [
    { deviceId: id, enabled, mode: "manual", percent: 50, autoIncrease: false },
  ] });

it("limits Mini Vulkan to an exact transient physical declaration without generic storage capacity", () => {
  for (const unified of [false, true]) {
    const observed = topology(unified);
    const device = validateDeviceResourceTopology(observed).devices[1]!;
    expect(nativeDeviceComputeSupported(device) || deviceTensorTransportSupported(device)
      || retainedDeviceStorageSupported(device)).toBe(false);
    const declaration = planMiniVulkanProjection(observed, settings(), ram);
    expect(declaration).toEqual({ deviceId: id, executionDevice: id, memoryGroupId: unified ? "ram:system" : id,
      sharedWithRam: unified, ceilingBytes: 1024 ** 3 });
    expect(isMiniVulkanProjectionDeclaration({ ...declaration!, executionDevice: "vulkan:0" })).toBe(false);
    expect(planMiniVulkanProjection(observed, undefined, ram)).toEqual(declaration);
    expect(planMiniVulkanProjection(observed, settings(false), ram)).toBeUndefined();
    expect(planMiniVulkanProjection(observed, { ...settings(false), allocations: [{ deviceId: "cpu-only:preference",
      enabled: true, mode: "manual", percent: 70, autoIncrease: false }] }, ram)).toBeUndefined();
    const ordinary = planDeviceResources(observed, settings(), { modelBytes: 0, fixedRuntimeBytes: 0,
      contextBytesPerToken: 1, requestedContextTokens: 0, systemRamBudgetBytes: ram, diskReserveBytes: 0 });
    expect(ordinary.physicalMemoryCapacityBytes).toBe(ram);
    expect(ordinary.selectedMemoryCapacityBytes).toBe(ram);
  }
});

it("refuses a fabricated Vulkan ordinal and ambiguous shared-memory grant", () => {
  const observed = topology(true);
  for (const bad of [{ executionDevice: "vulkan:0" }, { memoryGroupId: id }, { nativeComputeSupported: true },
    { tensorStorageSupported: true }, { miniVulkanDirect: undefined }]) {
    expect(() => validateDeviceResourceTopology({ ...observed, devices: [observed.devices[0],
      { ...observed.devices[1], ...bad }] })).toThrow();
  }
});
