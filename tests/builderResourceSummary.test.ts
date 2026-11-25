import { describe, expect, it } from "vitest";
import { builderResourceSummary } from "../src/renderer/src/builderResourceSummary";
import type { WorkingMemoryResourcePlan } from "../src/shared/types";
import type { DeviceResourceBudget, DeviceResourcePlan, DeviceResourceTopology, ResourceDevice } from "../src/shared/deviceResources";

const GIB = 1024 ** 3;
/** Incomplete UI-only metadata. These are not model/Source or fit fixtures. */
function displayPlan(budgets: DeviceResourceBudget[] = [], appliedStorage?: DeviceResourcePlan["appliedStorage"]) {
  return { resources: { systemRamBudgetBytes: 6 * GIB, sharedStoragePoolBytes: 30 * GIB },
    deviceResources: { budgets, ...(appliedStorage ? { appliedStorage } : {}) } } as unknown as WorkingMemoryResourcePlan;
}
function budget(id: string, kind: DeviceResourceBudget["kind"], ceiling: number,
  group = id, enabled = true): DeviceResourceBudget {
  return { deviceId: id, memoryGroupId: group, kind, enabled, capacityBytes: 100 * GIB,
    ceilingBytes: ceiling, currentlyAvailableBytes: 90 * GIB, reserveBytes: 0, selection: "manual", autoIncrease: false };
}
function device(id: string, kind: ResourceDevice["kind"], name: string, group = id,
  unifiedMemory = false): ResourceDevice {
  return { id, kind, label: name, memoryGroupId: group, backend: kind === "storage" ? "filesystem" : "cpu",
    totalBytes: 100 * GIB, availableBytes: 90 * GIB, allocatedBytes: 0, reservedBytes: 0,
    unifiedMemory, nativeComputeSupported: true };
}
function topology(devices: ResourceDevice[]): DeviceResourceTopology {
  return { format: "omni-device-resource-topology", version: 1, measuredAt: "2026-11-07T00:00:00Z",
    platform: "display-data", architecture: "display-data", devices, links: [], measurementRequested: false,
    neuralModelConstructed: false, warnings: [] };
}
const storageGroup = (memoryGroupId: string, ceilingBytes: number) => ({ memoryGroupId, ceilingBytes,
  availableAfterReserveBytes: 80 * GIB, chargedBytes: 0, pendingBytes: 0, unmaterializedPromiseBytes: 0 });

describe("builder resource summary presentation", () => {
  it("shows unknown allocations as unknown, not detected capacity or zero", () => {
    const hardware = topology([device("gpu:0", "gpu", "Detected GPU"), device("disk:0", "storage", "Detected SSD")]);
    expect(builderResourceSummary(null, hardware)).toEqual({
      memory: [{ id: "ram:system", label: "RAM", bytes: null }],
      storage: [{ id: "storage:pool", label: "Storage pool", bytes: null }]
    });
    const plan = displayPlan([budget("gpu:0", "gpu", NaN)]);
    plan.resources.systemRamBudgetBytes = NaN;
    plan.resources.sharedStoragePoolBytes = Infinity;
    expect(builderResourceSummary(plan, hardware).memory.map(row => row.bytes)).toEqual([null, null]);
    expect(builderResourceSummary(plan, hardware).storage[0]?.bytes).toBeNull();
  });

  it("uses actual selected RAM and enabled accelerator ceilings, never hardware totals", () => {
    const hardware = topology([device("gpu:0", "gpu", "GPU A"), device("gpu:1", "gpu", "Unselected GPU"),
      device("npu:0", "npu", "Local NPU")]);
    const plan = displayPlan([budget("ram", "ram", 8 * GIB), budget("gpu:0", "gpu", 2 * GIB),
      budget("gpu:1", "gpu", 4 * GIB, "gpu:1", false), budget("npu:0", "npu", GIB)]);
    const rows = builderResourceSummary(plan, hardware).memory;
    expect(rows.map(row => [row.label, row.bytes])).toEqual([["RAM", 6 * GIB], ["GPU A", 2 * GIB], ["Local NPU", GIB]]);
    expect(rows.some(row => row.label === "Unselected GPU")).toBe(false);
  });

  it("marks unified/shared RAM-GPU allocations as non-additive without making totals", () => {
    const hardware = topology([device("ram", "ram", "System RAM", "unified"),
      device("mps:0", "gpu", "Apple GPU", "unified", true)]);
    const rows = builderResourceSummary(displayPlan([budget("ram", "ram", 6 * GIB, "unified"),
      budget("mps:0", "gpu", 4 * GIB, "unified")]), hardware).memory;
    expect(rows).toHaveLength(2);
    expect(rows[1]).toMatchObject({ label: "Apple GPU", bytes: 4 * GIB, note: "Shared with RAM; not additional memory" });
  });

  it("keeps all selected devices with stable keys/order and non-opaque fallback labels", () => {
    const budgets = Array.from({ length: 18 }, (_, index) => budget(`gpu:${String(index).padStart(2, "0")}`, "gpu", index * GIB));
    const first = builderResourceSummary(displayPlan(budgets));
    const reordered = builderResourceSummary(displayPlan([...budgets].reverse()));
    expect(first).toEqual(reordered);
    expect(first.memory).toHaveLength(19);
    expect(first.memory[1]).toMatchObject({ id: "memory:gpu:gpu:00", label: "GPU 1", bytes: 0 });
    expect(first.memory[18]?.label).toBe("GPU 18");
    expect(first.memory.every(row => !row.label.includes("gpu:"))).toBe(true);
  });

  it("prefers authorized applied storage ceilings and deduplicates physical drives/folders", () => {
    const hardware = topology([device("ssd:a", "storage", "SSD", "volume:a"),
      device("ssd:b", "storage", "SSD", "volume:a"), device("hdd", "storage", "HDD", "volume:b")]);
    const plan = displayPlan([budget("ssd:a", "storage", 70 * GIB, "volume:a"),
      budget("ssd:b", "storage", 70 * GIB, "volume:a"), budget("hdd", "storage", 90 * GIB, "volume:b")], {
      largestSharedPoolBytes: 90 * GIB, chargedBytes: 0, pendingBytes: 0,
      groups: [storageGroup("volume:b", 12 * GIB), storageGroup("volume:a", 8 * GIB), storageGroup("volume:a", 10 * GIB)]
    });
    expect(builderResourceSummary(plan, hardware).storage).toEqual([
      { id: "storage:volume:a", label: "SSD", bytes: 10 * GIB, note: "Shared physical drive; counted once" },
      { id: "storage:volume:b", label: "HDD", bytes: 12 * GIB }
    ]);
  });

  it("uses selected storage budget groups when no applied storage is present", () => {
    const plan = displayPlan([budget("disk:b", "storage", 8 * GIB, "volume:one"),
      budget("disk:a", "storage", 6 * GIB, "volume:one"), budget("disk:off", "storage", 90 * GIB, "volume:off", false)]);
    expect(builderResourceSummary(plan).storage).toEqual([
      { id: "storage:volume:one", label: "Drive 1", bytes: 8 * GIB, note: "Shared physical drive; counted once" }
    ]);
  });

  it("does not substitute unselected detected drive capacity or an unapplied projection for an empty authorized set", () => {
    const hardware = topology([device("disk", "storage", "Detected SSD", "volume:one")]);
    const plan = displayPlan([budget("disk", "storage", 90 * GIB, "volume:one")], {
      largestSharedPoolBytes: 0, chargedBytes: 0, pendingBytes: 0, groups: []
    });
    expect(builderResourceSummary(plan, hardware).storage).toEqual([
      { id: "storage:pool", label: "Storage pool", bytes: 30 * GIB }
    ]);
  });

  it("keeps one explicitly named storage fallback and never mutates source metadata", () => {
    const plan = displayPlan([budget("gpu:0", "gpu", GIB)]), before = structuredClone(plan);
    expect(builderResourceSummary(plan).storage).toEqual([{ id: "storage:pool", label: "Storage pool", bytes: 30 * GIB }]);
    expect(plan).toEqual(before);
  });
});
