import { afterEach, describe, expect, it, vi } from "vitest";
import { ResourcePlanner, planWorkingMemory, GIB, MIB } from "../src/main/resourcePlanner";
import type { WorkingMemoryResourcePlan } from "../src/shared/types";
import type { DeviceResourceSettings, DeviceResourceTopology, ResourceDevice } from "../src/shared/deviceResources";

// Synthetic Main wiring only: no hardware probe, model or saved brain.
const device = (patch: Partial<ResourceDevice>): ResourceDevice => ({ id: "ram:system", label: "RAM", kind: "ram",
  backend: "cpu", memoryGroupId: "ram:system", executionDevice: "cpu", totalBytes: 16 * GIB,
  availableBytes: 12 * GIB, allocatedBytes: MIB, reservedBytes: MIB, unifiedMemory: true,
  nativeComputeSupported: true, ...patch });
const npu = device({ id: "npu:physical", label: "NPU", kind: "npu", backend: "npu", executionDevice: "npu:0",
  memoryGroupId: "npu:physical", totalBytes: 64 * GIB, availableBytes: 60 * GIB, unifiedMemory: false,
  nativeComputeSupported: false, tensorStorageSupported: true });
const topology = (accelerator = npu): DeviceResourceTopology => ({ format: "omni-device-resource-topology", version: 1,
  measuredAt: "2026-11-08T00:00:00Z", platform: "fixture", architecture: "arm64", devices: [device({}), accelerator],
  links: [], measurementRequested: false, neuralModelConstructed: false, warnings: [] });
const settings = (acceleratorId = npu.id): DeviceResourceSettings => ({ version: 1, allocations: [
  { deviceId: "ram:system", enabled: true, mode: "auto", percent: 50, autoIncrease: false },
  { deviceId: acceleratorId, enabled: true, mode: "manual", percent: 50, autoIncrease: false }
], storageDirectories: [], allowStorageSpill: false, autoIncreaseStorage: false });

function fixture(observed = topology()) {
  const planner = new ResourcePlanner("/tmp/omni-basic-projection-data-only", { deviceTopology: async () => observed });
  const base = planWorkingMemory({ request: { mode: "auto" }, hardwareTier: "personal", modelBytes: MIB,
    modelHiddenSize: 16, modelLayers: 1,
    resources: { totalMemoryBytes: 16 * GIB, availableMemoryBytes: 12 * GIB, diskTotalBytes: 500 * GIB, diskFreeBytes: 200 * GIB },
    benchmark: { measuredAt: "2026-11-08T00:00:00Z", sampleBytes: MIB, memoryBytesPerSecond: 20 * GIB,
      storageBytesPerSecond: GIB, cacheHit: true } });
  Object.assign(base.context.evidence, { workspaceResidentBytes: MIB, residentTokenBytesPerToken: 16,
    contextMetadataBytesPerToken: 32, maximumPackedOwnerBytes: 4096, nonpackedControlBytes: MIB,
    reservedTrainingTransferBytes: 4096, retainedContextPageBytes: 4096 });
  vi.spyOn(planner as unknown as { planCore: () => Promise<WorkingMemoryResourcePlan> }, "planCore")
    .mockImplementation(async () => structuredClone(base));
  return { planner, base };
}

afterEach(() => vi.restoreAllMocks());

describe("Basic canonical CPU with optional packed projection grants", () => {
  it.each(["xpu", "npu", "tpu", "lpu"] as const)("issues a Standard shared %s transport grant under the measured Main plan", async backend => {
    const accelerator = device({ id: "physical:stable-device", kind: backend === "xpu" ? "gpu" : backend,
      backend, executionDevice: `${backend}:0`, nativeComputeSupported: false, tensorStorageSupported: true,
      allocatorLimitSupported: false });
    const { planner } = fixture(topology(accelerator));
    const plan = await planner.plan({ mode: "auto", architectureChoice: "standard", deviceResources: settings(accelerator.id) });
    expect(plan.allowed).toBe(true);
    expect(planner.runtimeDeviceDeclarations(plan)).toEqual([{ deviceId: accelerator.id, executionDevice: `${backend}:0`,
      memoryGroupId: "ram:system", ceilingBytes: Math.floor((16 * GIB - Math.floor(16 * GIB / 10)) * 0.5), sharedWithRam: true }]);
    expect(() => planner.runtimeDeviceDeclarations({ ...plan })).toThrow(/unchanged main-measured/);
  });
  it("issues a prequalification byte-storage grant without promising retained Basic context on HBM", async () => {
    const { planner, base } = fixture();
    const plan = await planner.plan({ mode: "auto", architectureChoice: "basic", deviceResources: settings() });
    expect(plan.allowed).toBe(true);
    expect(plan.context.maximumTokens).toBe(base.context.maximumTokens);
    expect(plan.deviceResources?.admittedContextMaximumTokens).toBe(base.context.maximumTokens);
    expect(plan.deviceResources?.projectedContextMaximumTokens).toBe(base.context.maximumTokens);
    expect(plan.deviceResources?.budgets.find(row => row.deviceId === npu.id)?.enabled).toBe(true);
    expect(planner.runtimeDeviceDeclarations(plan)).toEqual([{ deviceId: npu.id, executionDevice: "npu:0",
      memoryGroupId: npu.memoryGroupId, ceilingBytes: Math.floor(64 * GIB * 0.9 * 0.5), sharedWithRam: false }]);
  });

  it("does not treat another architecture receipt as Basic whole-brain execution", async () => {
    const { planner, base } = fixture(topology({ ...npu, nativeComputeSupported: true, nativeComputeArchitectures: ["standard16"] }));
    const plan = await planner.plan({ mode: "auto", architectureChoice: "basic", deviceResources: settings() });
    expect(plan.allowed).toBe(true); // Byte grant only; Basic still qualifies its own exact kernel at use.
    expect(plan.context.maximumTokens).toBe(base.context.maximumTokens);
    expect(planner.runtimeDeviceDeclarations(plan)[0]?.executionDevice).toBe("npu:0");
  });

  it("rejects legacy whole-domain accelerator selection instead of silently masking it", async () => {
    const mps = device({ id: "mps:0", label: "Metal", kind: "gpu", backend: "mps", executionDevice: "mps" });
    const { planner } = fixture(topology(mps));
    const plan = await planner.plan({ mode: "auto", architectureChoice: "basic", deviceResources: settings(mps.id) });
    expect(plan.allowed).toBe(false);
    expect(plan.blockers.join(" ")).toMatch(/Basic projection offload/);
    expect(() => planner.runtimeDeviceDeclarations(plan)).toThrow(/blocked/);
  });

  it.each([
    ["mps", "mps", "gpu", true], ["cuda", "cuda:0", "gpu", false], ["cuda", "cuda:0", "gpu", true],
    ["xpu", "xpu:0", "gpu", true], ["npu", "npu:0", "npu", true], ["tpu", "tpu:0", "tpu", false], ["lpu", "lpu:0", "lpu", false]
  ] as const)("admits Basic %s operation transport on %s without moving its canonical CPU state", async (backend, executionDevice, kind, shared) => {
    const accelerator = device({ id: "physical:closed-operation", backend, executionDevice, kind,
      memoryGroupId: shared ? "ram:system" : "physical:device", unifiedMemory: shared,
      nativeComputeSupported: false, tensorStorageSupported: true });
    const { planner, base } = fixture(topology(accelerator));
    const choices = settings(accelerator.id);
    const before = structuredClone(choices);
    const plan = await planner.plan({ mode: "auto", architectureChoice: "basic", deviceResources: choices });
    expect(plan.allowed, plan.blockers.join("\n")).toBe(true);
    expect(plan.context.maximumTokens).toBe(base.context.maximumTokens);
    expect(plan.deviceResources?.projectedContextMaximumTokens).toBe(base.context.maximumTokens);
    expect(planner.runtimeDeviceDeclarations(plan)).toEqual([expect.objectContaining({ deviceId: accelerator.id,
      executionDevice, memoryGroupId: accelerator.memoryGroupId, sharedWithRam: shared })]);
    expect(choices).toEqual(before);
    expect(accelerator.nativeComputeSupported).toBe(false); // Stage bytes; exact F64/F32 law still qualifies at use.
  });

  it("still requires canonical CPU RAM when an optional projection profile is qualified", async () => {
    const { planner } = fixture(topology({ ...npu, nativeComputeSupported: true, nativeComputeArchitectures: ["basic3"] }));
    const selected = settings();
    selected.allocations[0]!.enabled = false;
    const plan = await planner.plan({ mode: "auto", architectureChoice: "basic", deviceResources: selected });
    expect(plan.allowed).toBe(false);
    expect(plan.blockers.join(" ")).toMatch(/canonical state and activity in CPU RAM/);
  });
});
