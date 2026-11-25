/** Numeric backend/SQLite/UI fixtures only; no accelerator or brain is started. */
import React, { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { describe, expect, it, vi } from "vitest";
import { planDeviceResources, validateDeviceResourceTopology } from "../src/main/deviceResourcePlan";
import { retainedContextPools } from "../src/main/retainedContextCapacity";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { ResourcePlanner } from "../src/main/resourcePlanner";
import { deviceTensorTransportSupported, nativeDeviceComputeSupported, retainedDeviceStorageSupported, type DeviceResourceSettings, type DeviceResourceTopology, type ResourceDevice } from "../src/shared/deviceResources";
import { DeviceAllocationCards, deviceAvailability } from "../src/renderer/src/DeviceAllocationSelector";

const GiB = 1024 ** 3;
const accelerator = (kind: "tpu" | "lpu" | "npu", patch: Partial<ResourceDevice> = {}): ResourceDevice => ({
  id: `${kind}:fixture`, kind, backend: kind, executionDevice: `${kind}:0`, label: `${kind.toUpperCase()} fixture`,
  memoryGroupId: `${kind}:physical`, totalBytes: 4 * GiB, availableBytes: 3 * GiB,
  allocatedBytes: 0, reservedBytes: 0, unifiedMemory: false, nativeComputeSupported: false,
  tensorStorageSupported: true, allocatorLimitSupported: kind === "npu", ...patch
});
const topology = (devices: ResourceDevice[]): DeviceResourceTopology => ({
  format: "omni-device-resource-topology", version: 1, measuredAt: "2026-11-07T00:00:00Z",
  platform: "fixture", architecture: "fixture", measurementRequested: false, neuralModelConstructed: false, warnings: [], links: [],
  devices: [{ id: "ram:system", label: "RAM", kind: "ram", backend: "cpu", executionDevice: "cpu", memoryGroupId: "ram:system",
    totalBytes: 16 * GiB, availableBytes: 12 * GiB, allocatedBytes: 0, reservedBytes: 0, unifiedMemory: false, nativeComputeSupported: true }, ...devices]
});
const settings = (devices: ResourceDevice[]): DeviceResourceSettings => ({ version: 1, allowStorageSpill: false,
  autoIncreaseStorage: false, storageDirectories: [], allocations: devices.map(device => ({ deviceId: device.id, enabled: true,
    mode: "manual", percent: 80, autoIncrease: false })) });
const plan = (source: DeviceResourceTopology) => planDeviceResources(source, settings(source.devices), {
  modelBytes: GiB, fixedRuntimeBytes: GiB, contextBytesPerToken: 4096, requestedContextTokens: 8192,
  systemRamBudgetBytes: 8 * GiB, diskReserveBytes: 0
});
function elements(node: ReactNode): ReactElement<Record<string, unknown>>[] {
  if (Array.isArray(node)) return node.flatMap(elements);
  if (!isValidElement<Record<string, unknown>>(node)) return [];
  return [node, ...elements(node.props.children as ReactNode)];
}

describe("GPU-like optional accelerator allocation", () => {
  it("binds native support to the actual architecture receipt, independently of storage grants", () => {
    const device = accelerator("npu", { nativeComputeSupported: true, nativeComputeArchitectures: ["standard16"] });
    expect(nativeDeviceComputeSupported(device, "standard16")).toBe(true);
    expect(nativeDeviceComputeSupported(device, "ultra26")).toBe(false);
    expect(nativeDeviceComputeSupported(device, "basic3")).toBe(false);
    expect(nativeDeviceComputeSupported({ ...device, nativeComputeArchitectures: undefined })).toBe(false);
    expect(retainedDeviceStorageSupported(device)).toBe(true);
    for (const profiles of [["standard16", "standard16"], ["invented"]]) {
      expect(() => validateDeviceResourceTopology(topology([{ ...device,
        nativeComputeArchitectures: profiles as ResourceDevice["nativeComputeArchitectures"] }]))).toThrow();
    }
    expect(() => validateDeviceResourceTopology(topology([{ ...device, nativeComputeSupported: false }]))).toThrow();
    const source = topology([device]);
    const selected = settings(source.devices);
    selected.allocations.find(item => item.deviceId === "ram:system")!.enabled = false;
    const demand = { modelBytes: 0, fixedRuntimeBytes: 0, contextBytesPerToken: 1, requestedContextTokens: 0,
      systemRamBudgetBytes: 8 * GiB, diskReserveBytes: 0 };
    expect(planDeviceResources(source, selected, { ...demand, nativeComputeArchitecture: "standard16" }).executionBlockers).toEqual([]);
    expect(planDeviceResources(source, selected, { ...demand, nativeComputeArchitecture: "ultra26" }).executionBlockers)
      .toContain("Select a supported execution device.");
  });
  it.each(["tpu", "lpu", "npu"] as const)("admits actual %s tensor storage without claiming packed computation", kind => {
    const device = accelerator(kind), source = topology([device]);
    expect(validateDeviceResourceTopology(source)).toEqual(source);
    expect(retainedDeviceStorageSupported(device)).toBe(true);
    expect(deviceAvailability(device)).toBeUndefined();
    const selected = plan(source);
    expect(selected.executionBlockers).toEqual([]);
    expect(selected.budgets.find(budget => budget.deviceId === device.id)?.ceilingBytes).toBeGreaterThan(0);
    expect(retainedContextPools(source, selected.budgets)).toMatchObject([{ executionDevice: `${kind}:0`, memoryGroupId: `${kind}:physical` }]);
    expect(device.nativeComputeSupported).toBe(false);
  });

  it("never treats an SDK label or unknown/shared capacity as usable discrete memory", () => {
    for (const device of [accelerator("lpu", { tensorStorageSupported: false, storageUnavailableReason: "Vendor tensor adapter is unavailable." }),
      accelerator("tpu", { totalBytes: null }), accelerator("npu", { unifiedMemory: true, memoryGroupId: "ram:system" }),
      accelerator("tpu", { executionDevice: "npu:0" })]) expect(retainedDeviceStorageSupported(device)).toBe(false);
    expect(deviceAvailability(accelerator("lpu", { tensorStorageSupported: false, storageUnavailableReason: "Vendor tensor adapter is unavailable." })))
      .toBe("Vendor tensor adapter is unavailable.");
    expect(() => validateDeviceResourceTopology(topology([accelerator("tpu", { tensorStorageSupported: "yes" as unknown as boolean })]))).toThrow();
  });

  it("deduplicates process-assigned TPU views instead of inventing several physical pools", () => {
    const source = topology([accelerator("tpu"), accelerator("tpu", { id: "tpu:alias", executionDevice: "tpu:1" })]);
    const selected = plan(source);
    expect(selected.selectedMemoryCapacityBytes).toBe(8 * GiB + selected.budgets[1]!.ceilingBytes);
    expect(retainedContextPools(source, selected.budgets)).toHaveLength(1);
  });

  it("does not present unverified physical sharing as a proven shared device", () => {
    const devices = [accelerator("npu", { memoryGroupId: "npu:physical-unverified" }),
      accelerator("npu", { id: "npu:second", executionDevice: "npu:1", memoryGroupId: "npu:physical-unverified" })];
    const html = renderToStaticMarkup(<DeviceAllocationCards topology={topology(devices)} settings={settings(devices)}
      ramMode="auto" ramPercent={70} onChange={() => {}} />);
    expect(html).toContain("could not be verified");
    expect(html).not.toContain("Same physical pool as");
  });

  it.each(["standard", "ultra"] as const)("issues real planner storage grants for %s without enabling accelerator arithmetic", async architectureChoice => {
    const devices = [accelerator("npu"), accelerator("tpu"), accelerator("lpu")], source = topology(devices);
    const planner = new ResourcePlanner("/unused-accelerator-planner-fixture", {
      readResources: async () => ({ totalMemoryBytes: 16 * GiB, availableMemoryBytes: 14 * GiB,
        diskTotalBytes: 256 * GiB, diskFreeBytes: 100 * GiB }),
      benchmark: async () => ({ measuredAt: source.measuredAt, sampleBytes: 65536,
        memoryBytesPerSecond: 12 * GiB, storageBytesPerSecond: GiB, cacheHit: true }),
      deviceTopology: async () => source
    });
    const result = await planner.plan({ architectureChoice, hardwareTier: architectureChoice === "ultra" ? "ultra-workstation" : "workstation",
      mode: "auto", trainingSourceBytes: 0, systemRamMode: "manual", systemRamSharePercent: 80, deviceResources: settings(devices) });
    expect(result.allowed, result.blockers.join("\n")).toBe(true);
    const declarations = planner.runtimeDeviceDeclarations(result);
    expect(declarations.map(entry => entry.executionDevice).sort()).toEqual(["lpu:0", "npu:0", "tpu:0"]);
    expect(result.context.evidence.retainedDeviceContextBytes).toBeGreaterThan(0);
    expect(devices.every(device => device.nativeComputeSupported === false)).toBe(true);
  });

  it("uses the same explicit tensor capability for existing Intel XPU GPUs", () => {
    const device: ResourceDevice = { ...accelerator("npu"), kind: "gpu", backend: "xpu", executionDevice: "xpu:0" };
    expect(retainedDeviceStorageSupported(device)).toBe(true);
    expect(retainedDeviceStorageSupported({ ...device, tensorStorageSupported: false })).toBe(false);
  });

  it("admits verified shared CUDA/APU transport through existing cards and exact Main grants", async () => {
    const apu: ResourceDevice = { ...accelerator("npu"), id: "cuda:shared-apu", kind: "gpu", backend: "cuda",
      executionDevice: "cuda:0", label: "Shared APU", unifiedMemory: true, memoryGroupId: "ram:system",
      totalBytes: 16 * GiB, availableBytes: 12 * GiB, recommendedLimitBytes: 4 * GiB };
    expect(deviceTensorTransportSupported(apu)).toBe(true);
    expect(retainedDeviceStorageSupported(apu)).toBe(false);
    expect(nativeDeviceComputeSupported(apu)).toBe(false);
    expect(deviceAvailability(apu)).toBeUndefined();
    const source = topology([apu]), selected = settings(source.devices), before = structuredClone(selected);
    const placement = planDeviceResources(source, selected, { modelBytes: GiB, fixedRuntimeBytes: GiB,
      contextBytesPerToken: 4096, requestedContextTokens: 2048, systemRamBudgetBytes: 8 * GiB, diskReserveBytes: 0 });
    expect(placement.executionBlockers).toEqual([]);
    expect(placement.physicalMemoryCapacityBytes).toBe(16 * GiB);
    expect(placement.selectedMemoryCapacityBytes).toBe(8 * GiB);
    const onChange = vi.fn();
    const card = DeviceAllocationCards({ topology: source, settings: selected, ramMode: "manual", ramPercent: 80, onChange });
    const control = elements(card).find(element => element.props["aria-label"] === "Enable Shared APU")!;
    expect(control.props.disabled).toBe(false);
    const planner = new ResourcePlanner("/unused-shared-apu-planner-fixture", {
      readResources: async () => ({ totalMemoryBytes: 16 * GiB, availableMemoryBytes: 14 * GiB,
        diskTotalBytes: 256 * GiB, diskFreeBytes: 100 * GiB }),
      benchmark: async () => ({ measuredAt: source.measuredAt, sampleBytes: 65536,
        memoryBytesPerSecond: 12 * GiB, storageBytesPerSecond: GiB, cacheHit: true }),
      deviceTopology: async () => source
    });
    const result = await planner.plan({ architectureChoice: "standard", hardwareTier: "workstation", mode: "auto",
      trainingSourceBytes: 0, systemRamMode: "manual", systemRamSharePercent: 80, deviceResources: selected });
    expect(result.allowed, result.blockers.join("\n")).toBe(true);
    expect(planner.runtimeDeviceDeclarations(result)).toEqual([expect.objectContaining({ deviceId: apu.id,
      executionDevice: "cuda:0", memoryGroupId: "ram:system", sharedWithRam: true })]);
    const root = await mkdtemp(join(tmpdir(), "omni-shared-apu-grant-")), path = join(root, "shared.sqlite3");
    const registry = new SharedResourceRegistry(path), reader = new DatabaseSync(path);
    try {
      const selection = registry.selectActiveRuntime("shared-apu-owner", 16 * GiB, 8 * GiB);
      registry.declareActiveRuntimeDevices(selection, planner.runtimeDeviceDeclarations(result));
      const row = reader.prepare("SELECT * FROM active_runtime_devices").get();
      expect(row).toMatchObject({ owner: "shared-apu-owner", device_id: apu.id, execution_device: "cuda:0",
        memory_group_id: "ram:system", shared_with_ram: 1, epoch: selection.epoch });
      expect(Number(row!.ceiling)).toBeLessThanOrEqual(8 * GiB);
    } finally { reader.close(); registry.close(); await rm(root, { recursive: true, force: true }); }
    expect(selected).toEqual(before);
    expect(apu.nativeComputeSupported).toBe(false);
    for (const patch of [{ tensorStorageSupported: false }, { allocatedBytes: null }, { reservedBytes: null },
      { availableBytes: null }, { totalBytes: null }, { executionDevice: "xpu:0" }, { unifiedMemory: null }])
      expect(deviceTensorTransportSupported({ ...apu, ...patch })).toBe(false);
    const disabled = { ...selected, allocations: selected.allocations.map(choice => choice.deviceId === apu.id
      ? { ...choice, enabled: false } : choice) };
    expect(planDeviceResources(source, disabled, { modelBytes: 0, fixedRuntimeBytes: 0, contextBytesPerToken: 1,
      requestedContextTokens: 0, systemRamBudgetBytes: 8 * GiB, diskReserveBytes: 0 }).budgets.find(choice => choice.deviceId === apu.id)?.enabled).toBe(false);
  });

  it("reuses the same enable/percentage controls and renders each actual accelerator kind", () => {
    const devices = [accelerator("tpu"), accelerator("lpu"), accelerator("npu")], source = topology(devices);
    const value = settings(devices); value.allocations[0]!.enabled = false;
    const onChange = vi.fn();
    const node = DeviceAllocationCards({ topology: source, settings: value, ramMode: "auto", ramPercent: 70, onChange });
    const control = elements(node).find(element => element.props["aria-label"] === "Enable TPU fixture")!;
    expect(control.props.disabled).toBe(false);
    (control.props.onChange as (event: unknown) => void)({ target: { checked: true } });
    expect(onChange.mock.calls[0]![0].allocations.find((entry: { deviceId: string }) => entry.deviceId === "tpu:fixture"))
      .toMatchObject({ enabled: true, mode: "manual", percent: 80, autoIncrease: false });
    const html = renderToStaticMarkup(<DeviceAllocationCards topology={source} settings={value} ramMode="auto" ramPercent={70} onChange={onChange} />);
    for (const kind of ["TPU", "LPU", "NPU"]) expect(html).toContain(`>${kind}</span>`);
    expect(html).toContain("Cooperative allocation monitoring");
  });

  it("publishes exact Main-session grants for each supported accelerator family", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-accelerator-grant-"));
    const path = join(root, "shared.sqlite3"), registry = new SharedResourceRegistry(path);
    const reader = new DatabaseSync(path);
    try {
      const selection = registry.selectActiveRuntime("fixture-owner", 16 * GiB, 8 * GiB);
      registry.declareActiveRuntimeDevices(selection, ["tpu", "lpu", "npu"].map(kind => ({ deviceId: `${kind}:fixture`,
        executionDevice: `${kind}:0`, memoryGroupId: `${kind}:physical`, ceilingBytes: GiB, sharedWithRam: false })));
      const rows = reader.prepare("SELECT * FROM active_runtime_devices ORDER BY execution_device").all();
      expect(rows).toHaveLength(3);
      for (const row of rows) expect(row).toMatchObject({ owner: "fixture-owner", ceiling: GiB, epoch: selection.epoch, pid: process.pid });
      expect(() => registry.declareActiveRuntimeDevices(selection, [{ deviceId: "fake", executionDevice: "groq-cloud",
        memoryGroupId: "fake", ceilingBytes: GiB, sharedWithRam: false }])).toThrow();
    } finally { reader.close(); registry.close(); await rm(root, { recursive: true, force: true }); }
  });
});
