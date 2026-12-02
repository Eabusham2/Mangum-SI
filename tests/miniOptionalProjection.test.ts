import { it, expect } from "vitest";
import { hasInvalidMiniProjectionPreferences } from "../src/main/miniConnectedCudaChat";
import { planMiniOptionalProjection } from "../src/main/miniOptionalProjection";
import type { DeviceResourceSettings, DeviceResourceTopology } from "../src/shared/deviceResources";

const ram = 512 * 1024 * 1024;
const selections = (id: string): DeviceResourceSettings => ({ version: 1, allowStorageSpill: false,
  autoIncreaseStorage: false, storageDirectories: [], allocations: [{ deviceId: id, enabled: true,
    mode: "manual", percent: 50, autoIncrease: false }] });

for (const backend of ["npu", "tpu", "lpu", "xpu"] as const) it(`only admits the measured selected ${backend} transport`, () => {
  const id = `${backend}:serial-abc`;
  const topology: DeviceResourceTopology = { format: "omni-device-resource-topology", version: 1, measuredAt: new Date().toISOString(), platform: "Linux", architecture: "x86_64",
    measurementRequested: false, neuralModelConstructed: false, warnings: [], links: [], devices: [{
      id, label: "Test accelerator", backend, kind: backend === "xpu" ? "gpu" : backend,
      executionDevice: `${backend}:0`, memoryGroupId: id, unifiedMemory: false, tensorStorageSupported: true,
      nativeComputeSupported: false, totalBytes: ram, availableBytes: ram, allocatedBytes: 0, reservedBytes: 0,
    }] };
  expect(hasInvalidMiniProjectionPreferences(selections(id))).toBe(false);
  expect(planMiniOptionalProjection(topology, selections(id), ram)).toEqual({ deviceId: id, executionDevice: `${backend}:0`,
    memoryGroupId: id, sharedWithRam: false, ceilingBytes: 241591910 }); // Half of the device's 90%-usable allocation.
  expect(planMiniOptionalProjection(topology, undefined, ram)?.deviceId).toBe(id);
  expect(planMiniOptionalProjection(topology, { ...selections(id), allocations: [{ ...selections(id).allocations[0]!, enabled: false }] }, ram))
    .toBeUndefined();
  expect(planMiniOptionalProjection(topology, selections(`${backend}:foreign`), ram)).toBeUndefined();
  expect(planMiniOptionalProjection({ ...topology, devices: [{ ...topology.devices[0]!, tensorStorageSupported: false }] }, selections(id), ram))
    .toBeUndefined();
});

it("admits a selected graph NPU against shared RAM without claiming tensor storage", () => {
  const id = "graphnpu:intel:0";
  const topology: DeviceResourceTopology = { format: "omni-device-resource-topology", version: 1,
    measuredAt: new Date().toISOString(), platform: "Linux", architecture: "x86_64", measurementRequested: false,
    neuralModelConstructed: false, warnings: [], links: [], devices: [{ id, label: "Intel AI Boost", backend: "npu", kind: "npu",
      executionDevice: id, memoryGroupId: "ram:system", unifiedMemory: true, tensorStorageSupported: false,
      projectionOnly: true, projectionRuntime: "openvino", nativeComputeSupported: false, totalBytes: ram, availableBytes: ram,
      allocatedBytes: null, reservedBytes: null }] };
  expect(planMiniOptionalProjection(topology, selections(id), ram)).toEqual({ deviceId: id, executionDevice: id,
    memoryGroupId: "ram:system", sharedWithRam: true, ceilingBytes: 241591910 });
  expect(planMiniOptionalProjection(topology, undefined, ram)?.deviceId).toBe(id);
  expect(planMiniOptionalProjection(topology, selections(id), 16 * 1024 * 1024)).toBeUndefined();
});

it("routes a measured ROCm APU automatically without crediting a second RAM pool", () => {
  const id = "cuda:0000:39:00.0";
  const topology: DeviceResourceTopology = { format: "omni-device-resource-topology", version: 1,
    measuredAt: new Date().toISOString(), platform: "Windows", architecture: "AMD64", neuralModelConstructed: false,
    measurementRequested: false, warnings: [], links: [], devices: [{ id, label: "AMD Graphics", kind: "gpu", backend: "cuda",
      executionDevice: "cuda:1", memoryGroupId: "ram:system", unifiedMemory: true, miniRocmProjection: true,
      nativeComputeSupported: false, tensorStorageSupported: true, allocatorLimitSupported: true, totalBytes: ram, availableBytes: ram,
      allocatedBytes: 0, reservedBytes: 0 }] };
  expect(hasInvalidMiniProjectionPreferences(selections(id))).toBe(false);
  expect(planMiniOptionalProjection(topology, selections(id), ram)).toEqual({ deviceId: id, executionDevice: "cuda:1",
    memoryGroupId: "ram:system", sharedWithRam: true, ceilingBytes: 241591910 });
  expect(planMiniOptionalProjection(topology, undefined, ram)?.deviceId).toBe(id);
  expect(planMiniOptionalProjection(topology, { ...selections(id), allocations: [{ ...selections(id).allocations[0]!, enabled: false }] }, ram))
    .toBeUndefined();
  expect(planMiniOptionalProjection({ ...topology, devices: [{ ...topology.devices[0]!, miniRocmProjection: undefined }] }, selections(id), ram))
    .toBeUndefined();
});

it("does not let an unusable ROCm allocator hide another observed transport in Auto", () => {
  const amd = "cuda:0000:39:00.0", xpu = "xpu:verified-hardware";
  const topology: DeviceResourceTopology = { format: "omni-device-resource-topology", version: 1,
    measuredAt: new Date().toISOString(), platform: "Linux", architecture: "x86_64", neuralModelConstructed: false,
    measurementRequested: false, warnings: [], links: [], devices: [
      { id: amd, label: "AMD without allocator setter", kind: "gpu", backend: "cuda", executionDevice: "cuda:1",
        memoryGroupId: amd, unifiedMemory: false, miniRocmProjection: true, nativeComputeSupported: false,
        tensorStorageSupported: true, allocatorLimitSupported: false, totalBytes: ram, availableBytes: ram,
        allocatedBytes: 0, reservedBytes: 0 },
      { id: xpu, label: "Intel XPU", kind: "gpu", backend: "xpu", executionDevice: "xpu:0",
        memoryGroupId: xpu, unifiedMemory: false, nativeComputeSupported: false, tensorStorageSupported: true,
        allocatorLimitSupported: false, totalBytes: ram / 2, availableBytes: ram / 2, allocatedBytes: 0, reservedBytes: 0 }
    ] };
  expect(planMiniOptionalProjection(topology, selections(amd), ram)).toBeUndefined();
  expect(planMiniOptionalProjection(topology, undefined, ram)?.deviceId).toBe(xpu);
});
