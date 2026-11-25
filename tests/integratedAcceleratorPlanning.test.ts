import { describe, expect, it } from "vitest";
import { deviceProjectionSupported, nativeDeviceComputeSupported, retainedDeviceStorageSupported,
  deviceTensorTransportSupported,
  type ResourceDevice, type DeviceResourceTopology } from "../src/shared/deviceResources";
import { planDeviceResources, validateDeviceResourceTopology } from "../src/main/deviceResourcePlan";

const GiB = 1024 ** 3;
const ram: ResourceDevice = { id: "ram:system", label: "RAM", kind: "ram", backend: "cpu", executionDevice: "cpu",
  memoryGroupId: "ram:system", unifiedMemory: false, totalBytes: 16 * GiB, availableBytes: 12 * GiB,
  allocatedBytes: 0, reservedBytes: 0, nativeComputeSupported: true };
const graph: ResourceDevice = { ...ram, id: "graphnpu:intel:0", label: "Intel AI Boost", kind: "npu", backend: "npu",
  executionDevice: "graphnpu:intel:0", unifiedMemory: true, projectionOnly: true, projectionRuntime: "openvino",
  nativeComputeArchitectures: ["standard16"], tensorStorageSupported: false, allocatorLimitSupported: false };
const topology = (device: ResourceDevice): DeviceResourceTopology => ({ format: "omni-device-resource-topology", version: 1,
  measuredAt: "2026-11-14T00:00:00Z", platform: "fixture", architecture: "fixture", measurementRequested: true,
  neuralModelConstructed: false, devices: [ram, device], links: [], warnings: [] });
const settings = (cpu = true) => ({ version: 1 as const, allowStorageSpill: false, autoIncreaseStorage: false, storageDirectories: [],
  allocations: [ { deviceId: ram.id, enabled: cpu, mode: "manual" as const, percent: 80, autoIncrease: false },
    { deviceId: graph.id, enabled: true, mode: "manual" as const, percent: 80, autoIncrease: false } ] });
const demand = { modelBytes: GiB, fixedRuntimeBytes: GiB, contextBytesPerToken: 4096, requestedContextTokens: 2048,
  systemRamBudgetBytes: 8 * GiB, diskReserveBytes: 0 };

describe("additive integrated accelerator planning, existing controls unchanged", () => {
  it.each(["xpu", "npu", "tpu", "lpu"] as const)("admits selected shared %s transport without inventing compute or extra RAM", backend => {
    const accelerator: ResourceDevice = { ...ram, id: "physical:registered-device", backend,
      executionDevice: `${backend}:0`, kind: backend === "xpu" ? "gpu" : backend,
      nativeComputeSupported: false, tensorStorageSupported: true, unifiedMemory: true };
    const selected = { ...settings(), allocations: [settings().allocations[0]!,
      { deviceId: accelerator.id, enabled: true, mode: "manual" as const, percent: 83, autoIncrease: false }] };
    const before = structuredClone(selected);
    expect(deviceTensorTransportSupported(accelerator)).toBe(true);
    expect(retainedDeviceStorageSupported(accelerator)).toBe(false);
    expect(nativeDeviceComputeSupported(accelerator)).toBe(false);
    const plan = planDeviceResources(topology(accelerator), selected, demand);
    expect(plan.executionBlockers).toEqual([]);
    expect(plan.physicalMemoryCapacityBytes).toBe(16 * GiB);
    expect(plan.selectedMemoryCapacityBytes).toBe(8 * GiB);
    expect(selected).toEqual(before);
    for (const patch of [{ unifiedMemory: null }, { tensorStorageSupported: false },
      { executionDevice: "privateuseone:0" }, { reservedBytes: null }, { memoryGroupId: "physical:unverified" }]) {
      expect(deviceTensorTransportSupported({ ...accelerator, ...patch })).toBe(false);
    }
    selected.allocations[0]!.enabled = false;
    expect(planDeviceResources(topology(accelerator), selected, demand).executionBlockers)
      .toContain("CPU co-processors require the existing system RAM allocation for the canonical brain.");
  });
  it("accepts qualified graph projection without claiming a full device or new memory", () => {
    expect(validateDeviceResourceTopology(topology(graph))).toEqual(topology(graph));
    expect(deviceProjectionSupported(graph)).toBe(true);
    expect(nativeDeviceComputeSupported(graph)).toBe(false);
    expect(retainedDeviceStorageSupported(graph)).toBe(false);
    const plan = planDeviceResources(topology(graph), settings(), demand);
    expect(plan.executionBlockers).toEqual([]);
    expect(plan.physicalMemoryCapacityBytes).toBe(16 * GiB);
    expect(plan.selectedMemoryCapacityBytes).toBe(8 * GiB);
    expect(plan.tiering).toBeDefined();
    expect(plan.tiering!.placementOrder).not.toContain(graph.id);
  });
  it.each(["basic3", "standard16", "ultra26"] as const)("does not change %s canonical placement or require an add-on", architecture => {
    const plan = planDeviceResources(topology(graph), settings(), { ...demand, nativeComputeArchitecture: architecture });
    expect(plan.executionBlockers).toEqual([]);
  });
  it("requires CPU RAM even when projection is selected", () => {
    expect(planDeviceResources(topology(graph), settings(false), demand).executionBlockers)
      .toContain("CPU co-processors require the existing system RAM allocation for the canonical brain.");
  });
  it("rejects graph devices declared as whole-brain or discrete-memory accelerators", () => {
    for (const patch of [{ projectionOnly: false }, { unifiedMemory: false }, { tensorStorageSupported: true },
      { memoryGroupId: "npu:extra-vram" }, { projectionRuntime: "invented" }, { nativeComputeArchitectures: ["ultra26"] }]) {
      expect(() => validateDeviceResourceTopology(topology({ ...graph, ...patch } as ResourceDevice))).toThrow();
    }
  });
  it("counts a verified integrated APU GPU only once with system RAM", () => {
    const apu: ResourceDevice = { ...ram, id: "cuda:apu", label: "AMD APU / ROCm", kind: "gpu", backend: "cuda",
      executionDevice: "cuda:0", unifiedMemory: true, recommendedLimitBytes: 6 * GiB };
    const plan = planDeviceResources(topology(apu), { ...settings(), allocations: settings().allocations.slice(0, 1) }, demand);
    expect(plan.physicalMemoryCapacityBytes).toBe(16 * GiB);
    expect(plan.selectedMemoryCapacityBytes).toBe(8 * GiB);
    expect(plan.budgets.find(budget => budget.deviceId === apu.id)?.ceilingBytes).toBeLessThanOrEqual(6 * GiB);
  });
  it("never counts unknown ROCm sharing as extra RAM or changes the saved percentage", () => {
    const apu: ResourceDevice = { ...ram, id: "cuda:unknown", kind: "gpu", backend: "cuda", executionDevice: "cuda:0",
      nativeComputeSupported: false, unifiedMemory: null, memoryGroupId: "rocm:physical-unverified" };
    const selected = { ...settings(), allocations: [settings().allocations[0]!,
      { deviceId: apu.id, enabled: true, mode: "manual" as const, percent: 83, autoIncrease: false }] };
    const plan = planDeviceResources(topology(apu), selected, demand);
    expect(plan.physicalMemoryCapacityBytes).toBe(16 * GiB);
    expect(plan.selectedMemoryCapacityBytes).toBe(8 * GiB);
    expect(selected.allocations[1]!.percent).toBe(83);
  });
});
