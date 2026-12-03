import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { WorkingMemoryResourcePlan } from "../src/shared/types";
import type {
  DeviceResourceBudget,
  DeviceResourcePlan,
  DeviceResourceTopology,
  ResourceDevice
} from "../src/shared/deviceResources";
import { BuilderResourceSummary } from "../src/renderer/src/BuildResourceSummaryCards";
import { builderResourceSummary } from "../src/renderer/src/builderResourceSummary";

const GB = 1_000_000_000;
const base = { sourceCount: 2, localBytes: GB, webCount: 1, webReserveBytes: GB,
  pending: false, placeholder: "Waiting for device…", formatBytes: (value: number) => `${value / GB} GB` };
function metadata(budgets: DeviceResourceBudget[] = []): WorkingMemoryResourcePlan {
  // UI-only readings; not a model, Main plan receipt or execution fixture.
  return { resources: { systemRamBudgetBytes: 8 * GB, sharedStoragePoolBytes: 20 * GB },
    diskSpace: { projectedRemainingBytes: 50 * GB, mandatoryReserveBytes: 0 },
    deviceResources: { budgets } } as unknown as WorkingMemoryResourcePlan;
}
function budget(index: number, kind: "gpu" | "storage"): DeviceResourceBudget {
  return { deviceId: `${kind}:${index}`, memoryGroupId: `${kind}:${index}`, kind, enabled: true,
    capacityBytes: 100 * GB, ceilingBytes: (index + 1) * GB, currentlyAvailableBytes: 90 * GB,
    reserveBytes: 0, selection: "manual", autoIncrease: false };
}

describe("two-card builder resource summary", () => {
  it("keeps experiences and a combined RCC card, without planned parameter or separate free-disk cards", () => {
    const html = renderToStaticMarkup(<BuilderResourceSummary {...base} plan={metadata()} />);
    expect(html).toContain('class="builder-experiences-card"');
    expect(html).toContain('class="builder-rcc-card"');
    expect(html).toContain("2 sources");
    expect(html).toContain("RCC allocation");
    expect(html).toContain("RAM");
    expect(html).toContain("Storage pool");
    expect(html).toContain("storage left after plan");
    expect(html).not.toMatch(/Planned native core|parameters|RAM allocation|Space left after plan/);
  });

  it("renders every selected GPU and physical drive and uses compact density for many devices", () => {
    const budgets = Array.from({ length: 7 }, (_, i) => budget(i, "gpu"))
      .concat(Array.from({ length: 6 }, (_, i) => budget(i, "storage")));
    const html = renderToStaticMarkup(<BuilderResourceSummary {...base} plan={metadata(budgets)} />);
    expect(html).toContain('class="builder-rcc-card is-dense"');
    for (let i = 1; i <= 7; i++) expect(html).toContain(`GPU ${i}`);
    for (let i = 1; i <= 6; i++) expect(html).toContain(`Drive ${i}`);
    expect((html.match(/class="builder-resource-row"/g) ?? []).length).toBe(14);
  });

  it("retains explicitly previous estimates while new budget checks are pending", () => {
    const html = renderToStaticMarkup(<BuilderResourceSummary {...base} plan={metadata()}
      pending previousMessage="Updating estimates… Previous values remain visible." />);
    expect(html).toContain('aria-busy="true"');
    expect(html).toContain('data-estimates="previous"');
    expect(html).toContain("8 GB");
    expect(html).toContain('role="status"');
    expect(html).toContain("Previous values remain visible");
  });

  it("keeps the unknown-plan placeholder rather than claiming zero resources", () => {
    const html = renderToStaticMarkup(<BuilderResourceSummary {...base} plan={null} />);
    expect(html).toContain("Waiting for device");
    expect(html).not.toContain("0 GB");
  });

  it("shows Mini reference, encoded and training-master bytes separately", () => {
    const plan = { ...metadata(), nativeArchitecture: { formatVersion: 8, sizing: {
      referenceBudgetBytes: 3, artifactPayloadBytes: 5, logicalWeightCount: 80, trainingMasterBytes: 32
    } } } as unknown as WorkingMemoryResourcePlan;
    const html = renderToStaticMarkup(<BuilderResourceSummary {...base} plan={plan} formatBytes={value => `${value} bytes`} />);
    expect(html).toContain("0.30 BPW reference budget · 3 bytes");
    expect(html).toContain("Encoded weight payload · 5 bytes (0.50 BPW)");
    expect(html).toContain("FP32 training masters · 32 bytes");
    expect(html).toContain("exceeds the reference budget");
  });
});

const GIB = 1024 ** 3;
/** Incomplete UI-only metadata. These are not model/Source or fit fixtures. */
function displayPlan(budgets: DeviceResourceBudget[] = [], appliedStorage?: DeviceResourcePlan["appliedStorage"]) {
  return { resources: { systemRamBudgetBytes: 6 * GIB, sharedStoragePoolBytes: 30 * GIB },
    deviceResources: { budgets, ...(appliedStorage ? { appliedStorage } : {}) } } as unknown as WorkingMemoryResourcePlan;
}
function summaryBudget(id: string, kind: DeviceResourceBudget["kind"], ceiling: number,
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
    const plan = displayPlan([summaryBudget("gpu:0", "gpu", NaN)]);
    plan.resources.systemRamBudgetBytes = NaN;
    plan.resources.sharedStoragePoolBytes = Infinity;
    expect(builderResourceSummary(plan, hardware).memory.map(row => row.bytes)).toEqual([null, null]);
    expect(builderResourceSummary(plan, hardware).storage[0]?.bytes).toBeNull();
  });

  it("uses actual selected RAM and enabled accelerator ceilings, never hardware totals", () => {
    const hardware = topology([device("gpu:0", "gpu", "GPU A"), device("gpu:1", "gpu", "Unselected GPU"),
      device("npu:0", "npu", "Local NPU")]);
    const plan = displayPlan([summaryBudget("ram", "ram", 8 * GIB), summaryBudget("gpu:0", "gpu", 2 * GIB),
      summaryBudget("gpu:1", "gpu", 4 * GIB, "gpu:1", false), summaryBudget("npu:0", "npu", GIB)]);
    const rows = builderResourceSummary(plan, hardware).memory;
    expect(rows.map(row => [row.label, row.bytes])).toEqual([["RAM", 6 * GIB], ["GPU A", 2 * GIB], ["Local NPU", GIB]]);
    expect(rows.some(row => row.label === "Unselected GPU")).toBe(false);
  });

  it("marks unified/shared RAM-GPU allocations as non-additive without making totals", () => {
    const hardware = topology([device("ram", "ram", "System RAM", "unified"),
      device("mps:0", "gpu", "Apple GPU", "unified", true)]);
    const rows = builderResourceSummary(displayPlan([summaryBudget("ram", "ram", 6 * GIB, "unified"),
      summaryBudget("mps:0", "gpu", 4 * GIB, "unified")]), hardware).memory;
    expect(rows).toHaveLength(2);
    expect(rows[1]).toMatchObject({ label: "Apple GPU", bytes: 4 * GIB, note: "Shared with RAM; not additional memory" });
  });

  it("keeps all selected devices with stable keys/order and non-opaque fallback labels", () => {
    const budgets = Array.from({ length: 18 }, (_, index) => summaryBudget(`gpu:${String(index).padStart(2, "0")}`, "gpu", index * GIB));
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
    const plan = displayPlan([summaryBudget("ssd:a", "storage", 70 * GIB, "volume:a"),
      summaryBudget("ssd:b", "storage", 70 * GIB, "volume:a"), summaryBudget("hdd", "storage", 90 * GIB, "volume:b")], {
      largestSharedPoolBytes: 90 * GIB, chargedBytes: 0, pendingBytes: 0,
      groups: [storageGroup("volume:b", 12 * GIB), storageGroup("volume:a", 8 * GIB), storageGroup("volume:a", 10 * GIB)]
    });
    expect(builderResourceSummary(plan, hardware).storage).toEqual([
      { id: "storage:volume:a", label: "SSD", bytes: 10 * GIB, note: "Shared physical drive; counted once" },
      { id: "storage:volume:b", label: "HDD", bytes: 12 * GIB }
    ]);
  });

  it("uses selected storage budget groups when no applied storage is present", () => {
    const plan = displayPlan([summaryBudget("disk:b", "storage", 8 * GIB, "volume:one"),
      summaryBudget("disk:a", "storage", 6 * GIB, "volume:one"), summaryBudget("disk:off", "storage", 90 * GIB, "volume:off", false)]);
    expect(builderResourceSummary(plan).storage).toEqual([
      { id: "storage:volume:one", label: "Drive 1", bytes: 8 * GIB, note: "Shared physical drive; counted once" }
    ]);
  });

  it("does not substitute unselected detected drive capacity or an unapplied projection for an empty authorized set", () => {
    const hardware = topology([device("disk", "storage", "Detected SSD", "volume:one")]);
    const plan = displayPlan([summaryBudget("disk", "storage", 90 * GIB, "volume:one")], {
      largestSharedPoolBytes: 0, chargedBytes: 0, pendingBytes: 0, groups: []
    });
    expect(builderResourceSummary(plan, hardware).storage).toEqual([
      { id: "storage:pool", label: "Storage pool", bytes: 30 * GIB }
    ]);
  });

  it("keeps one explicitly named storage fallback and never mutates source metadata", () => {
    const plan = displayPlan([summaryBudget("gpu:0", "gpu", GIB)]), before = structuredClone(plan);
    expect(builderResourceSummary(plan).storage).toEqual([{ id: "storage:pool", label: "Storage pool", bytes: 30 * GIB }]);
    expect(plan).toEqual(before);
  });
});
