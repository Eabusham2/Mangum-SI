/** Pure injected inventories only; never query, enumerate or signal OS processes. */
import { describe, expect, it, vi } from "vitest";
import { createRuntimeResidencyCollector } from "../src/main/runtimeResidencyCollector";
import type { AutomationResidencyByPid } from "../src/main/automationResources";
import { parseManagedMemoryInventory, type VerifiedOwnerProcessInventory } from "../src/main/managedMemoryInventory";

function fixture() {
  const state = { revision: 1, now: 123456, owners: [{ brainId: "a", processIds: [111, 112] }, { brainId: "b", processIds: [222] }, { brainId: "prepared", processIds: [] as number[] }], family: [999, 888, 111, 222, 999] };
  const sample = (): AutomationResidencyByPid => ({ byPid: { "111": 10, "112": 20, "222": 40, "888": 5, "999": 25 }, requestedProcessCount: 5, sampledProcessCount: 5 });
  const read = vi.fn(async (_pids: readonly number[]) => sample());
  const collect = createRuntimeResidencyCollector({ owners: () => state.owners, familyProcessIds: () => state.family, revision: () => state.revision, now: () => state.now, read });
  return { state, read, sample, collect };
}

describe("independent runtime residency collector", () => {
  it("attributes real descendant closure and sibling helpers to their own brain with shared host counted once", async () => {
    const root = process.pid, a = root + 10000, nested = a + 1, plugin = a + 2, b = a + 3;
    const rows = [
      { pid: root, parentPid: 0, rssBytes: 100, birthToken: "darwin:1700000000:0" },
      { pid: a, parentPid: root, rssBytes: 200, birthToken: "darwin:1700000001:0" },
      { pid: nested, parentPid: a, rssBytes: 30, birthToken: "darwin:1700000002:0" },
      { pid: plugin, parentPid: root, rssBytes: 40, birthToken: "darwin:1700000003:0" },
      { pid: b, parentPid: root, rssBytes: 50, birthToken: "darwin:1700000004:0" },
    ];
    const publish = vi.fn(), collect = createRuntimeResidencyCollector({ owners: () => [{ brainId: "a", processIds: [a, plugin] }, { brainId: "b", processIds: [b] }],
      familyProcessIds: () => [root], revision: () => 1, now: () => 123456,
      read: async requested => parseManagedMemoryInventory({ format: "omni-managed-memory-inventory", version: 1, rootPid: root, rows }, root, requested),
      publishOwnerProcessInventory: publish });
    expect(await collect()).toEqual({ sampledAtMs: 123456, verified: true, familyResidentBytes: 420, ownerResidentBytes: { a: 270, b: 50 } });
    expect(publish).toHaveBeenCalledWith({ sampledAtMs: 123456, collectionSequence: expect.any(Number), rootPid: root, rootBirthToken: "darwin:1700000000:0",
      owners: [{ brainId: "a", processes: [{ pid: a, birthToken: "darwin:1700000001:0" }, { pid: nested, birthToken: "darwin:1700000002:0" }, { pid: plugin, birthToken: "darwin:1700000003:0" }] },
        { brainId: "b", processes: [{ pid: b, birthToken: "darwin:1700000004:0" }] }] });
  });
  it("rejects overlapping descendant scopes and never publishes birth/RSS from different frames", async () => {
    const root = process.pid, a = root + 10000, nested = a + 1;
    const inventory = { format: "omni-managed-memory-inventory", version: 1, rootPid: root, rows: [
      { pid: root, parentPid: 0, rssBytes: 100, birthToken: "darwin:1700000000:0" },
      { pid: a, parentPid: root, rssBytes: 200, birthToken: "darwin:1700000001:0" },
      { pid: nested, parentPid: a, rssBytes: 30, birthToken: "darwin:1700000002:0" }] };
    const publish = vi.fn(), options = { familyProcessIds: () => [root], revision: () => 1,
      read: async (ids: readonly number[]) => parseManagedMemoryInventory(inventory, root, ids), publishOwnerProcessInventory: publish };
    await expect(createRuntimeResidencyCollector({ ...options, owners: () => [{ brainId: "a", processIds: [a] }, { brainId: "b", processIds: [nested] }] })()).rejects.toThrow("descendant process scopes overlap");
    await expect(createRuntimeResidencyCollector({ ...options, owners: () => [{ brainId: "a", processIds: [a] }], read: async ids => {
      const sample = parseManagedMemoryInventory(inventory, root, ids); return { ...sample, byPid: { ...sample.byPid, [a]: 1 } };
    } })()).rejects.toThrow("same observation frame"); expect(publish).not.toHaveBeenCalled();
    const flat = fixture(); await expect(createRuntimeResidencyCollector({ owners: () => flat.state.owners,
      familyProcessIds: () => flat.state.family, revision: () => 1, read: flat.read, publishOwnerProcessInventory: publish })()).rejects.toThrow("birth identities");
  });
  it("assigns publication sequence before await across independent collector factories", async () => {
    const root = process.pid, published: VerifiedOwnerProcessInventory[] = [];
    const frame = () => parseManagedMemoryInventory({ format: "omni-managed-memory-inventory", version: 1, rootPid: root,
      rows: [{ pid: root, parentPid: 0, rssBytes: 100, birthToken: "darwin:1700000000:0" }] }, root, [root]);
    let finish!: (value: ReturnType<typeof frame>) => void;
    const options = { owners: () => [{ brainId: "prepared", processIds: [] }], familyProcessIds: () => [root], revision: () => 1,
      publishOwnerProcessInventory: (value: VerifiedOwnerProcessInventory) => { published.push(value); } };
    const older = createRuntimeResidencyCollector({ ...options, read: () => new Promise<ReturnType<typeof frame>>(resolve => { finish = resolve; }) })();
    await createRuntimeResidencyCollector({ ...options, read: async () => frame() })(); finish(frame()); await older;
    expect(published).toHaveLength(2); expect(published[0]!.collectionSequence).toBeGreaterThan(published[1]!.collectionSequence);
  });
  it("uses one deduplicated inventory, disjoint brain RSS, prepared-owner zero and shared host overhead exactly once", async () => {
    const f = fixture(), result = await f.collect();
    expect(f.read).toHaveBeenCalledExactlyOnceWith([111, 112, 222, 888, 999]);
    expect(result).toEqual({ sampledAtMs: 123456, verified: true, familyResidentBytes: 100, ownerResidentBytes: { a: 30, b: 40, prepared: 0 } });
    const owned = Object.values(result.ownerResidentBytes).reduce((sum, bytes) => sum + bytes, 0);
    expect(result.familyResidentBytes - owned).toBe(30); expect(owned + 30).toBe(result.familyResidentBytes);
  });
  it("rejects overlapping workers, duplicate/invalid owners and invalid PIDs before measurement", async () => {
    for (const change of [
      (f: ReturnType<typeof fixture>) => { f.state.owners[1]!.processIds = [111]; },
      (f: ReturnType<typeof fixture>) => { f.state.owners[1]!.brainId = "a"; },
      (f: ReturnType<typeof fixture>) => { f.state.owners[1]!.brainId = "__proto__"; },
      (f: ReturnType<typeof fixture>) => { f.state.owners[1]!.processIds = [0]; },
      (f: ReturnType<typeof fixture>) => { f.state.family.push(Number.NaN); }
    ]) { const f = fixture(); change(f); await expect(f.collect()).rejects.toThrow(/same mutable worker|repeats a brain|valid saved brain|actual owned process/); expect(f.read).not.toHaveBeenCalled(); }
    const duplicateWithinOneOwner = fixture(); duplicateWithinOneOwner.state.owners[0]!.processIds.push(111); expect((await duplicateWithinOneOwner.collect()).ownerResidentBytes.a).toBe(30);
  });
  it("never interprets a missing owned worker as zero, but accepts explicitly observed zero bytes", async () => {
    const missing = fixture(); missing.read.mockImplementation(async () => { const value = missing.sample(); delete (value.byPid as Record<string, number>)["111"]; value.sampledProcessCount--; return value; });
    await expect(missing.collect()).rejects.toThrow(/no current memory measurement/);
    const zero = fixture(); zero.read.mockImplementation(async () => ({ ...zero.sample(), byPid: { ...zero.sample().byPid, "111": 0 } })); expect((await zero.collect()).ownerResidentBytes.a).toBe(20);
  });
  it("does not promote inherited prototype PID values into measured brain residency", async () => {
    const f = fixture(); f.read.mockImplementation(async () => ({ byPid: Object.assign(Object.create({ "111": 10 }), { "112": 20, "222": 40, "888": 5, "999": 25 }), requestedProcessCount: 5, sampledProcessCount: 4 }));
    await expect(f.collect()).rejects.toThrow(/no current memory measurement/);
  });
  it("propagates measurement failures without publishing a verified zero/default sample", async () => {
    const f = fixture(), failure = new Error("Synthetic bounded OS query failed"); f.read.mockRejectedValue(failure); await expect(f.collect()).rejects.toBe(failure); expect(f.read).toHaveBeenCalledTimes(1);
  });
  it("rejects stale revisions or changed owner/family inventories after the awaited single query", async () => {
    for (const change of [
      (f: ReturnType<typeof fixture>) => { f.state.revision++; },
      (f: ReturnType<typeof fixture>) => { f.state.owners[0]!.processIds = [113]; },
      (f: ReturnType<typeof fixture>) => { f.state.owners[2]!.processIds = [333]; },
      (f: ReturnType<typeof fixture>) => { f.state.family.push(444); }
    ]) { const f = fixture(); f.read.mockImplementation(async () => { const sample = f.sample(); change(f); return sample; }); await expect(f.collect()).rejects.toThrow(/changed during memory admission/); }
    const reorderOnly = fixture(); reorderOnly.read.mockImplementation(async () => { reorderOnly.state.owners.reverse(); reorderOnly.state.family.reverse(); return reorderOnly.sample(); }); expect((await reorderOnly.collect()).familyResidentBytes).toBe(100);
  });
  it("fails closed on malformed counts, unexpected/aliased PIDs, byte values or nonexact totals", async () => {
    const invalid: AutomationResidencyByPid[] = [
      { byPid: { "111": 10 }, requestedProcessCount: 1, sampledProcessCount: 1 },
      { byPid: { "111": 10 }, requestedProcessCount: 5, sampledProcessCount: 5 },
      { byPid: { "111": 10, "112": 20, "222": 40, "888": 5, "999": 25, "777": 1 }, requestedProcessCount: 5, sampledProcessCount: 6 },
      { byPid: { "111": 10, "0111": 10, "112": 20, "222": 40, "888": 5, "999": 25 }, requestedProcessCount: 5, sampledProcessCount: 6 },
      ...[Number.NaN, Number.POSITIVE_INFINITY, -1, 1.5].map(bytes => ({ byPid: { "111": bytes, "112": 20, "222": 40, "888": 5, "999": 25 }, requestedProcessCount: 5, sampledProcessCount: 5 })),
      { byPid: { "111": Number.MAX_SAFE_INTEGER, "112": 20, "222": 40, "888": 5, "999": 25 }, requestedProcessCount: 5, sampledProcessCount: 5 }
    ];
    for (const value of invalid) { const f = fixture(); f.read.mockResolvedValue(value); await expect(f.collect()).rejects.toThrow(/exact process inventory|exact byte accounting/); }
    const malformed = fixture(); malformed.read.mockResolvedValue({ byPid: null, requestedProcessCount: 5, sampledProcessCount: 0 } as never); await expect(malformed.collect()).rejects.toThrow(/no exact PID inventory/);
  });
  it("refuses malformed revision or observation-time metadata before calling the reader", async () => {
    for (const [revision, now] of [[-1, 123], [Number.POSITIVE_INFINITY, 123], [1.5, 123], [1, Number.NaN], [1, -1]]) { const f = fixture(); f.state.revision = revision!; f.state.now = now!; await expect(f.collect()).rejects.toThrow(/exact process revision and observation time/); expect(f.read).not.toHaveBeenCalled(); }
  });
});
