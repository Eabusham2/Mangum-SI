import { describe, expect, it } from "vitest";
import { runtimeRamAdmission } from "../src/main/runtimeRamAdmission";
import { GIB, MIB, ResourcePlanner, planWorkingMemory, type PlanWorkingMemoryInput } from "../src/main/resourcePlanner";
import type { DeviceResourceSettings, DeviceResourceTopology } from "../src/shared/deviceResources";
import { developmentalAllocationLock } from "../src/renderer/src/developmentalAllocationLock";

const input = (): PlanWorkingMemoryInput => ({
  request: { mode: "manual", requestedContextTokens: "2048", systemRamMode: "manual", systemRamSharePercent: 30,
    storagePoolMode: "auto" },
  resources: { totalMemoryBytes: 8 * GIB, availableMemoryBytes: 7 * GIB,
    diskTotalBytes: 500 * GIB, diskFreeBytes: 200 * GIB },
  benchmark: { measuredAt: "2026-11-07T00:00:00Z", sampleBytes: MIB,
    memoryBytesPerSecond: 20 * GIB, storageBytesPerSecond: GIB, cacheHit: true },
  hardwareTier: "personal", modelBytes: 512 * MIB,
  modelHiddenSize: 128, modelLayers: 2, modelWorkspaceSlots: 8, fixedWorkingMemoryItems: 8
});

describe("merged Main RCC authority", () => {
  it("keeps the prior cap and mode when demand growth is not enabled", () => {
    const plan = planWorkingMemory(input());
    expect(runtimeRamAdmission(plan)).toMatchObject({ maximumBytes: plan.resources.systemRamBudgetBytes,
      mode: "manual", autoIncrease: false });
  });
  it("opts into fair shared maxima, not a manual whole-machine reservation", () => {
    const plan = planWorkingMemory(input());
    plan.deviceResources = { budgets: [{ deviceId: "ram:system", kind: "ram", enabled: true,
      autoIncrease: true }] } as NonNullable<typeof plan.deviceResources>;
    expect(runtimeRamAdmission(plan)).toMatchObject({ maximumBytes: plan.resources.safeRamPoolBytes,
      mode: "auto", autoIncrease: true });
    plan.deviceResources.budgets[0]!.enabled = false;
    expect(runtimeRamAdmission(plan).maximumBytes).toBe(plan.resources.systemRamBudgetBytes);
  });
  it("never treats a projection or malformed count as actual allocation authority", () => {
    const plan = planWorkingMemory(input());
    plan.resources.fullFoundationRuntimeBytes = Number.MAX_SAFE_INTEGER;
    expect(() => runtimeRamAdmission(plan)).toThrow(/exact measured/);
  });
  it("rechecks one fixed model/context when a manual workload needs more opted-in RAM", () => {
    const request = input();
    request.allowStorageSpill = false;
    const small = planWorkingMemory(request);
    const large = planWorkingMemory({ ...request, effectiveSystemRamBudgetBytes: small.resources.safeRamPoolBytes });
    expect(large.context.maximumTokens).toBeGreaterThan(small.context.maximumTokens);
    const tokens = Math.floor((small.context.maximumTokens + large.context.maximumTokens) / 2);
    request.request.requestedContextTokens = String(tokens);
    const original = structuredClone(request);
    const baseline = planWorkingMemory(request);
    expect(baseline.allowed).toBe(false);
    const raised = planWorkingMemory({ ...request, autoIncreaseSystemRam: true });
    expect(raised.allowed).toBe(true);
    expect(raised.resources.systemRamBudgetBytes).toBeGreaterThan(baseline.resources.systemRamBudgetBytes);
    expect(raised.resources.systemRamBudgetBytes).toBeLessThanOrEqual(raised.resources.safeRamPoolBytes);
    expect(raised.resources.systemRamSharePercent).toBe(30);
    expect(raised.context.selectedTokens).toBe(tokens);
    expect(raised.selectedItems).toBe(8);
    expect(request).toEqual(original);
  });
  it("cannot increase physical capacity or repair a non-RAM blocker", () => {
    const request = input();
    request.request.requestedContextTokens = "999999999999999";
    expect(planWorkingMemory({ ...request, autoIncreaseSystemRam: true }).allowed).toBe(false);
    expect(() => planWorkingMemory({ ...request, effectiveSystemRamBudgetBytes: 9 * GIB })).toThrow(/measured safe/);
  });
  it("presents either approved recovery path without declaring the operation safe", () => {
    const shown = developmentalAllocationLock({ growth: { paused: true, pause: {
      rccAllocationLocked: true, allocationIncreaseRequired: false, allocationReviewRequired: true
    } } });
    expect(shown?.message).toMatch(/Reduce or disable agents, or increase/);
    expect(shown?.message).toMatch(/fresh check.*pending operation.*below 90%/);
  });
  it("keeps material-selected Standard and Ultra seed geometry identical when opting into more RCC", async () => {
    const data = input();
    const topology: DeviceResourceTopology = { format: "omni-device-resource-topology", version: 1,
      measuredAt: data.benchmark.measuredAt, platform: "metadata-only", architecture: "metadata-only", links: [],
      measurementRequested: false, neuralModelConstructed: false, warnings: [], devices: [{ id: "ram:system",
        label: "RAM", kind: "ram", backend: "cpu", executionDevice: "cpu", memoryGroupId: "ram:system",
        totalBytes: data.resources.totalMemoryBytes, availableBytes: data.resources.availableMemoryBytes,
        allocatedBytes: 0, reservedBytes: 0, nativeComputeSupported: true, unifiedMemory: false }] };
    const settings = (autoIncrease: boolean): DeviceResourceSettings => ({ version: 1, storageDirectories: [],
      allowStorageSpill: true, autoIncreaseStorage: false, allocations: [{ deviceId: "ram:system", enabled: true,
        mode: "manual", percent: 30, autoIncrease }] });
    const planner = new ResourcePlanner("/inert-rcc-preflight-no-model", { readResources: async () => data.resources,
      benchmark: async () => data.benchmark, deviceTopology: async () => topology });
    const standard = await planner.planNewStandard({ mode: "auto", deviceResources: settings(false) }, { hardwareTier: "personal" });
    const autoStandard = await planner.planNewStandard({ mode: "auto", deviceResources: settings(true) }, { hardwareTier: "personal" });
    expect(autoStandard.nativeArchitecture?.shape).toEqual(standard.nativeArchitecture?.shape);
    expect(autoStandard.resources.modelParameterCount).toBe(standard.resources.modelParameterCount);
    const ultra = await planner.planUltra({ hardwareTier: "ultra-workstation", mode: "auto", deviceResources: settings(false) });
    const autoUltra = await planner.planUltra({ hardwareTier: "ultra-workstation", mode: "auto", deviceResources: settings(true) });
    expect(autoUltra.nativeArchitecture.shape).toEqual(ultra.nativeArchitecture.shape);
    expect(autoUltra.resources.modelParameterCount).toBe(ultra.resources.modelParameterCount);
  });
});
