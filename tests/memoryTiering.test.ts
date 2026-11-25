import { describe, expect, it } from "vitest";
import { memoryTierCost, planMemoryTiering, storageServiceBytesPerSecond } from "../src/shared/memoryTiering";
import type {
  DeviceResourceBudget, DeviceResourceTopology, ResourceDevice, ResourceRateMeasurement
} from "../src/shared/deviceResources";

const measuredAt = "2026-11-07T00:00:00Z";
const measurement = (bytesPerSecond: number, scope: ResourceRateMeasurement["scope"] = "memory-copy"): ResourceRateMeasurement => ({
  bytesPerSecond, sampleBytes: 1024, runs: 3, medianNanoseconds: 1024, measuredAt, scope
});
const resource = (id: string, patch: Partial<ResourceDevice> = {}): ResourceDevice => ({
  id, label: id, kind: "gpu", backend: "cuda", executionDevice: "cuda:0", memoryGroupId: id,
  totalBytes: 1000, availableBytes: 900, allocatedBytes: 0, reservedBytes: 0, unifiedMemory: false,
  nativeComputeSupported: true, measurement: measurement(1000), ...patch
});
const host = () => resource("ram:system", { kind: "ram", backend: "cpu", executionDevice: "cpu", measurement: measurement(100) });
const drive = (id: string, write: number, read?: number) => resource(id, { kind: "storage", backend: "filesystem", executionDevice: undefined,
  nativeComputeSupported: false, measurement: measurement(write, "durable-file-write"),
  ...(read === undefined ? {} : { readMeasurement: measurement(read, "file-read") }) });
const topology = (devices: ResourceDevice[], links: Array<[string, string, number]> = []): DeviceResourceTopology => ({
  format: "omni-device-resource-topology", version: 1, measuredAt, platform: "fixture", architecture: "fixture",
  devices, links: links.map(([from, to, speed]) => ({ from, to, peerAccess: false, measurement: measurement(speed, "device-transfer") })),
  measurementRequested: true, neuralModelConstructed: false, warnings: []
});
const budgets = (source: DeviceResourceTopology): DeviceResourceBudget[] => source.devices.map(device => ({
  deviceId: device.id, memoryGroupId: device.memoryGroupId, kind: device.kind, enabled: true,
  capacityBytes: 1000, ceilingBytes: 800, currentlyAvailableBytes: 900, reserveBytes: 100, selection: "auto", autoIncrease: false
}));

describe("measured heterogeneous memory tiers", () => {
  it("uses both asymmetric directed transfer rates for CPU-hosted work", () => {
    const gpu = resource("gpu:a");
    const source = topology([host(), gpu], [["ram:system", gpu.id, 1000], [gpu.id, "ram:system", 10]]);
    const cost = memoryTierCost(source, gpu, 800);
    expect(cost.secondsPerByte).toBeCloseTo(1 / 1000 + 1 / 10 + 1 / 1000);
    expect(cost.transferLegs.map(leg => `${leg.from}>${leg.to}`)).toEqual(["gpu:a>ram:system", "ram:system>gpu:a"]);
    expect(planMemoryTiering(source, budgets(source)).placementOrder).toEqual(["ram:system", "gpu:a"]);
  });

  it("does not infer a missing return link from a fast upload", () => {
    const gpu = resource("gpu:a");
    const source = topology([host(), gpu], [["ram:system", gpu.id, 100000]]);
    expect(memoryTierCost(source, gpu, 800)).toMatchObject({ basis: "unmeasured", effectiveBytesPerSecond: null });
  });

  it("accounts for real CPU staging instead of a faster unused peer link", () => {
    const a = resource("gpu:a"), b = resource("gpu:b");
    const source = topology([host(), a, b], [[a.id, b.id, 1000000], [b.id, a.id, 1000000],
      [a.id, "ram:system", 10], ["ram:system", b.id, 20], [b.id, "ram:system", 40], ["ram:system", a.id, 80]]);
    const cost = memoryTierCost(source, a, 800, b.id);
    expect(cost.secondsPerByte).toBeCloseTo(1 / 1000 + 1 / 10 + 1 / 20 + 1 / 40 + 1 / 80);
    expect(cost.transferLegs).toHaveLength(4);
  });

  it("is compute relative and adds no transfer when memory is already on the computing device", () => {
    const gpu = resource("gpu:a");
    const source = topology([host(), gpu], [[gpu.id, "ram:system", 10], ["ram:system", gpu.id, 10]]);
    const plan = planMemoryTiering(source, budgets(source));
    expect(plan.placementOrder[0]).toBe("ram:system");
    expect(plan.profiles.find(profile => profile.computeDeviceId === gpu.id)?.placementOrder[0]).toBe(gpu.id);
    expect(memoryTierCost(source, gpu, 800, gpu.id).transferLegs).toEqual([]);
  });

  it("counts unified physical capacity only once without inventing zero-copy tensor transfers", () => {
    const gpu = resource("gpu:mps", { backend: "mps", executionDevice: "mps", memoryGroupId: "ram:system", unifiedMemory: true });
    const source = topology([host(), gpu]);
    const plan = planMemoryTiering(source, budgets(source));
    expect(plan.physicalGroups).toEqual([{ memoryGroupId: "ram:system", ceilingBytes: 800, deviceIds: ["gpu:mps", "ram:system"] }]);
    expect(plan.tiers.find(tier => tier.deviceId === gpu.id)?.basis).toBe("unmeasured");
  });

  it("ranks measured slow reads below a better balanced drive, not by write rate alone", () => {
    const source = topology([host(), drive("storage:fast-write", 100000, 5), drive("storage:balanced", 100, 100)]);
    expect(planMemoryTiering(source, budgets(source)).placementOrder).toEqual(["ram:system", "storage:balanced", "storage:fast-write"]);
    expect(storageServiceBytesPerSecond(source.devices[2]!)).toBe(50);
  });

  it("keeps an explicitly identified write-only proxy when old inventories lack read measurements", () => {
    const source = topology([host(), drive("storage:legacy", 1000000), drive("storage:measured", 10, 10),
      resource("gpu:unknown", { measurement: undefined })]);
    const plan = planMemoryTiering(source, budgets(source));
    expect(plan.placementOrder).toEqual(["ram:system", "storage:measured", "storage:legacy", "gpu:unknown"]);
    expect(plan.tiers.find(tier => tier.deviceId === "storage:legacy")).toMatchObject({
      basis: "durable-write-only-proxy", effectiveBytesPerSecond: 1000000
    });
  });

  it("requires scope-correct primitive rates rather than accepting arbitrary positive measurements", () => {
    const gpu = resource("gpu:a", { measurement: measurement(10000, "durable-file-write") });
    const source = topology([host(), gpu], [[gpu.id, "ram:system", 10], ["ram:system", gpu.id, 10]]);
    expect(memoryTierCost(source, gpu, 800).basis).toBe("unmeasured");
    expect(storageServiceBytesPerSecond(drive("storage:a", 10))).toBe(10);
    expect(storageServiceBytesPerSecond(host())).toBeNull();
    const badLink = topology([host(), resource("gpu:b")], [["gpu:b", "ram:system", 10], ["ram:system", "gpu:b", 10]]);
    badLink.links[0]!.measurement!.scope = "memory-copy";
    expect(memoryTierCost(badLink, badLink.devices[1]!, 800).basis).toBe("unmeasured");
  });

  it("retains manual disabled choices and never modifies allocations or projects neural throughput", () => {
    const source = topology([host(), resource("gpu:a"), drive("storage:a", 100, 100)]);
    const selection = budgets(source);
    selection[1]!.enabled = false;
    selection[0]!.selection = "manual";
    selection[0]!.ceilingBytes = 50;
    const before = structuredClone(selection);
    const plan = planMemoryTiering(source, selection);
    expect(plan.placementOrder).not.toContain("gpu:a");
    expect(plan.tiers.find(tier => tier.deviceId === "ram:system")!.ceilingBytes).toBe(50);
    expect(plan.wholePathPerformanceMeasured).toBe(false);
    expect(plan.selectionsChanged).toBe(false);
    expect(selection).toEqual(before);
  });

  it("leaves missing compute identities unmeasured and orders ties deterministically", () => {
    const source = topology([host(), resource("gpu:b"), resource("gpu:a")]);
    const plan = planMemoryTiering(source, budgets(source), "gpu:missing");
    expect(plan.tiers.every(tier => tier.basis === "unmeasured")).toBe(true);
    expect(plan.placementOrder).toEqual(["gpu:a", "gpu:b", "ram:system"]);
  });
});
