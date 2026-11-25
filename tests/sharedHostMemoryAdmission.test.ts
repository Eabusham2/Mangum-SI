/** Pure snapshots + fake plugin processes; no OS probe, renderer or neural owner. */
import { describe, expect, it } from "vitest";
import { sharedHostMemoryReading, sharedHostDetachedMemoryReading, sharedHostTransferMemoryReading, sharedHostAvailableHeadroom, requireSharedHostMemoryHeadroom } from "../src/main/sharedHostMemoryAdmission";
import { PluginRuntimeResources } from "../src/main/pluginRuntimeResources";
import type { RuntimeResidencySnapshot, SharedResourceRegistryStatus } from "../src/main/sharedResourceRegistry";

const mib = 1024 * 1024, gib = 1024 * mib;
function input() {
  return { brainId: "brain-a", ownerMaximumBytes: 2 * gib, freeBytes: 4 * gib, heapAvailableBytes: 4 * gib,
    residency: { sampledAtMs: 100, verified: true, familyResidentBytes: 6.5 * gib,
      ownerResidentBytes: { "brain-a": gib, "brain-b": 5 * gib } } as RuntimeResidencySnapshot,
    registry: { activeRuntimeBudgets: [{ brainId: "brain-a", budgetBytes: 2 * gib, mode: "manual" as const },
      { brainId: "brain-b", budgetBytes: 6 * gib, mode: "auto" as const }], globalRamCeilingBytes: 10 * gib,
      sharedHostOverheadBytes: 0.5 * gib } as Pick<SharedResourceRegistryStatus, "activeRuntimeBudgets" | "globalRamCeilingBytes" | "sharedHostOverheadBytes"> };
}

describe("one-inventory per-owner and global host admission", () => {
  it("does not compare all sibling workers to one brain's ceiling or add host overhead twice", () => {
    const source = input(), before = JSON.stringify(source), reading = sharedHostMemoryReading(source);
    expect(reading.residentBytes).toBe(6.5 * gib); expect(reading.ceilingBytes).toBe(7.5 * gib);
    expect(reading.sharedHostResidentBytes).toBe(0.5 * gib); expect(reading.measurementBasis).toBe("conservative-managed-process-RSS-sum");
    expect(reading.ownerScope).toMatchObject({ brainId: "brain-a", ownerResidentBytes: gib, ownerCeilingBytes: 2 * gib });
    expect(() => requireSharedHostMemoryHeadroom(gib, reading, undefined, "brain-a")).not.toThrow();
    expect(() => requireSharedHostMemoryHeadroom(gib + 1, reading)).toThrow("selected app RAM");
    expect(JSON.stringify(source)).toBe(before);
  });

  it("uses current admitted Auto budget and reviewed maximum without changing either", () => {
    const source = input(); source.registry.activeRuntimeBudgets[0] = { brainId: "brain-a", budgetBytes: 1.75 * gib, mode: "auto" };
    source.ownerMaximumBytes = 1.5 * gib;
    const reading = sharedHostMemoryReading(source);
    expect(reading.ownerScope!.ownerCeilingBytes).toBe(1.5 * gib);
    expect(sharedHostAvailableHeadroom(reading)).toBe(0.5 * gib);
    expect(source.registry.activeRuntimeBudgets[0]!.budgetBytes).toBe(1.75 * gib);
  });

  it("applies physical and heap reserve even when both selected RAM grants have room", () => {
    const source = input(); source.freeBytes = 32 * mib; source.heapAvailableBytes = 20 * mib;
    const reading = sharedHostMemoryReading(source);
    expect(sharedHostAvailableHeadroom(reading)).toBe(18 * mib);
    expect(reading.ceilingBytes).toBe(reading.residentBytes + 18 * mib);
    expect(() => requireSharedHostMemoryHeadroom(19 * mib, reading)).toThrow("physical transfer headroom");
  });

  it("counts only own pending allocations against own cap and all pending against global cap", () => {
    const reading = sharedHostMemoryReading(input());
    expect(() => requireSharedHostMemoryHeadroom(700 * mib, reading, { ownerBytes: 100 * mib, globalBytes: 600 * mib }, "brain-a")).not.toThrow();
    expect(() => requireSharedHostMemoryHeadroom(700 * mib, reading, { ownerBytes: 400 * mib, globalBytes: 600 * mib })).toThrow("selected app RAM");
    const source = input(); source.registry.globalRamCeilingBytes = source.residency.familyResidentBytes + 500 * mib;
    expect(() => requireSharedHostMemoryHeadroom(200 * mib, sharedHostMemoryReading(source), { ownerBytes: 0, globalBytes: 400 * mib })).toThrow("selected app RAM");
  });

  it("does not turn an already exceeded owner or global grant into a zero-byte success", () => {
    const source = input(); source.residency.ownerResidentBytes["brain-a"] = 2.5 * gib;
    source.residency.familyResidentBytes = 8 * gib;
    const reading = sharedHostMemoryReading(source); expect(reading.ceilingBytes).toBeLessThan(reading.residentBytes);
    expect(sharedHostAvailableHeadroom(reading)).toBe(0);
    expect(() => requireSharedHostMemoryHeadroom(0, reading)).toThrow("selected app RAM");
    const global = input(); global.registry.globalRamCeilingBytes = 6 * gib;
    expect(() => requireSharedHostMemoryHeadroom(0, sharedHostMemoryReading(global))).toThrow("selected app RAM");
  });

  it("fails closed on missing current grants, unverified observations and overlap", () => {
    const cases: Array<(value: ReturnType<typeof input>) => void> = [
      value => { value.residency.verified = false; },
      value => { value.registry.globalRamCeilingBytes = null; },
      value => { delete value.residency.ownerResidentBytes["brain-a"]; },
      value => { value.registry.activeRuntimeBudgets = value.registry.activeRuntimeBudgets.filter(row => row.brainId !== "brain-a"); },
      value => { value.registry.activeRuntimeBudgets.push(value.registry.activeRuntimeBudgets[0]!); },
      value => { value.residency.ownerResidentBytes["brain-b"] = 10 * gib; },
      value => { value.residency.familyResidentBytes = Number.NaN; },
    ];
    for (const change of cases) { const source = input(); change(source); expect(() => sharedHostMemoryReading(source)).toThrow(); }
  });

  it("rejects a different brain's measurement and contradictory or overflowing pending counts", () => {
    const reading = sharedHostMemoryReading(input());
    expect(() => requireSharedHostMemoryHeadroom(1, reading, undefined, "brain-b")).toThrow("different allocation owner");
    expect(() => sharedHostAvailableHeadroom(reading, undefined, "brain-b")).toThrow("different allocation owner");
    expect(() => requireSharedHostMemoryHeadroom(1, reading, { ownerBytes: 2, globalBytes: 1 })).toThrow("owner scope");
    expect(() => requireSharedHostMemoryHeadroom(1, reading, { ownerBytes: 0, globalBytes: Number.MAX_SAFE_INTEGER })).toThrow();
  });

  it("bounds ownerless saved-copy transfers by reviewed physical/heap room without implicitly loading", () => {
    const source = input(); source.registry.activeRuntimeBudgets = []; source.residency.ownerResidentBytes = {};
    source.residency.familyResidentBytes = 64 * mib;
    for (const cap of [null, 0, 64 * mib]) {
      source.registry.globalRamCeilingBytes = cap;
      const reading = sharedHostTransferMemoryReading(source);
      expect(reading.ownerScope).toBeUndefined(); expect(reading.readOnlyTransfer).toBe(true);
      expect(() => requireSharedHostMemoryHeadroom(mib, reading)).not.toThrow();
      expect(() => sharedHostMemoryReading(source)).toThrow();
    }
  });

  it("does not let an ownerless transfer bypass an active family's current global ceiling", () => {
    const source = input(); source.registry.globalRamCeilingBytes = source.residency.familyResidentBytes;
    expect(() => requireSharedHostMemoryHeadroom(1, sharedHostTransferMemoryReading(source))).toThrow("selected app RAM");
    source.registry.globalRamCeilingBytes = null;
    expect(() => sharedHostTransferMemoryReading(source)).toThrow("global RAM grant");
  });

  it("admits authorized detached host work without loading or manufacturing a native grant", () => {
    const source = input(); source.registry.activeRuntimeBudgets = []; source.registry.globalRamCeilingBytes = null;
    source.residency.familyResidentBytes = 64 * mib; source.residency.ownerResidentBytes = { "brain-a": 0 };
    source.ownerMaximumBytes = 128 * mib; const before = JSON.stringify(source);
    const reading = sharedHostDetachedMemoryReading(source);
    expect(reading.allocationMode).toBe("detached-host"); expect(reading.ownerScope!.ownerResidentBytes).toBe(0);
    expect(() => requireSharedHostMemoryHeadroom(64 * mib, reading, undefined, "brain-a")).not.toThrow();
    expect(() => requireSharedHostMemoryHeadroom(129 * mib, reading)).toThrow("selected app RAM");
    expect(() => requireSharedHostMemoryHeadroom(60 * mib, reading, { ownerBytes: 80 * mib, globalBytes: 100 * mib })).toThrow("selected app RAM");
    expect(JSON.stringify(source)).toBe(before); expect(source.registry.activeRuntimeBudgets).toEqual([]);
    expect(() => sharedHostMemoryReading(source)).toThrow();
  });

  it("does not give detached work another active owner's global or physical headroom", () => {
    const source = input(); source.registry.activeRuntimeBudgets = source.registry.activeRuntimeBudgets.filter(row => row.brainId === "brain-b");
    source.residency.ownerResidentBytes["brain-a"] = 0;
    source.registry.globalRamCeilingBytes = source.residency.familyResidentBytes + 100 * mib;
    const reading = sharedHostDetachedMemoryReading(source);
    expect(() => requireSharedHostMemoryHeadroom(90 * mib, reading)).not.toThrow();
    expect(() => requireSharedHostMemoryHeadroom(101 * mib, reading)).toThrow("selected app RAM");
    source.registry.globalRamCeilingBytes = null;
    expect(() => sharedHostDetachedMemoryReading(source)).toThrow("global RAM grant");
    source.registry.activeRuntimeBudgets = []; source.freeBytes = 16 * mib;
    expect(() => requireSharedHostMemoryHeadroom(16 * mib, sharedHostDetachedMemoryReading(source))).toThrow("physical transfer headroom");
  });

  it("requires explicit detached process measurement and never raises an existing active owner grant", () => {
    const source = input(); delete source.residency.ownerResidentBytes["brain-a"];
    expect(() => sharedHostDetachedMemoryReading(source)).toThrow("measured or prepared process owner");
    source.residency.ownerResidentBytes["brain-a"] = 10 * mib;
    source.registry.activeRuntimeBudgets[0]!.budgetBytes = 32 * mib;
    expect(sharedHostDetachedMemoryReading(source).ownerScope!.ownerCeilingBytes).toBe(32 * mib);
  });
});

function pluginFixture(ownerBudget = 80 * mib, globalBudget = 500 * mib) {
  let resources: PluginRuntimeResources;
  const measurements: string[] = [];
  resources = new PluginRuntimeResources(async brainId => {
    measurements.push(brainId);
    const ownerResidentBytes = Object.fromEntries(["brain-a", "brain-b"].map(id => [id,
      20 * mib + resources.ownedProcessIds(id).length * 100 * mib]));
    return sharedHostMemoryReading({ brainId, ownerMaximumBytes: ownerBudget, freeBytes: 2 * gib, heapAvailableBytes: 2 * gib,
      residency: { sampledAtMs: 100, verified: true, familyResidentBytes: 10 * mib + Object.values(ownerResidentBytes).reduce((sum, value) => sum + value, 0), ownerResidentBytes },
      registry: { activeRuntimeBudgets: ["brain-a", "brain-b"].map(id => ({ brainId: id, budgetBytes: ownerBudget, mode: "manual" })),
        globalRamCeilingBytes: globalBudget, sharedHostOverheadBytes: 10 * mib } });
  });
  return { resources, measurements };
}

describe("plugin pending allocations retain their saved brain owner", () => {
  it("requests read-only allowance only for transfers, never runtime startup or rechecks", async () => {
    const source = input(); source.registry.activeRuntimeBudgets = []; source.registry.globalRamCeilingBytes = null;
    source.residency.ownerResidentBytes = {}; const purposes: Array<string | undefined> = [];
    const resources = new PluginRuntimeResources(async (_brainId, purpose) => {
      purposes.push(purpose);
      return purpose === "transfer" ? sharedHostTransferMemoryReading(source) : sharedHostMemoryReading(source);
    });
    const read = await resources.admitTransfer("brain-a", mib); await read.release();
    await expect(resources.admit("brain-a", 32)).rejects.toThrow();
    expect(purposes).toEqual(["transfer", "runtime"]);
  });
  it("allows two brains to use their own room while release and retries remain scoped", async () => {
    const { resources } = pluginFixture();
    const [a, b] = await Promise.all([resources.admitTransfer("brain-a", 8 * mib), resources.admitTransfer("brain-b", 8 * mib)]);
    await expect(resources.admitTransfer("brain-b", 8 * mib)).rejects.toThrow("selected app RAM");
    await a.release(); const nextA = await resources.admitTransfer("brain-a", 8 * mib);
    await expect(resources.admitTransfer("brain-b", 8 * mib)).rejects.toThrow("selected app RAM");
    await nextA.release(); await b.release();
    const nextB = await resources.admitTransfer("brain-b", 8 * mib); await nextB.release();
  });

  it("rejects a global shortage even when the second brain has its own unused allowance", async () => {
    const { resources } = pluginFixture(80 * mib, 130 * mib);
    const a = await resources.admitTransfer("brain-a", 8 * mib);
    await expect(resources.admitTransfer("brain-b", 8 * mib)).rejects.toThrow("selected app RAM");
    await a.release();
  });

  it("attaches actual renderer PIDs once and rejects cross-brain or changed-incarnation claims", async () => {
    const { resources } = pluginFixture(256 * mib, gib);
    const a = await resources.admit("brain-a", 32); await a.check(101);
    expect(resources.ownedProcessInventory()).toEqual([{ brainId: "brain-a", processIds: [101] }]);
    const b = await resources.admit("brain-b", 32);
    await expect(b.check(101)).rejects.toThrow("another allocation owner");
    await b.check(202); await expect(a.check(303)).rejects.toThrow("incarnation");
    expect(resources.ownedProcessIds("brain-a")).toEqual([101]); expect(resources.ownedProcessIds("brain-b")).toEqual([202]);
    await a.release(); expect(resources.ownedProcessIds("brain-a")).toEqual([]);
    await expect(a.check(101)).rejects.toThrow("released"); await b.release();
  });

  it("deduplicates shared same-brain process identity until every owning lease releases", async () => {
    const { resources } = pluginFixture(256 * mib, gib);
    const one = await resources.admit("brain-a", 32), two = await resources.admit("brain-a", 32);
    await one.check(101); await two.check(101);
    expect(resources.ownedProcessIds("brain-a")).toEqual([101]);
    await one.release(); expect(resources.ownedProcessIds("brain-a")).toEqual([101]);
    await two.release(); expect(resources.ownedProcessInventory()).toEqual([]);
  });
});
