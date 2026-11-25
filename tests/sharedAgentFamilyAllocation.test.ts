/** Real temporary quota DB, synthetic PID/RSS/leases; no process/model work. */
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, describe, expect, it } from "vitest";
import { SharedResourceRegistry, type RuntimeRamAdmission } from "../src/main/sharedResourceRegistry";

const cleanups: Array<() => void | Promise<void>> = [];
afterEach(async () => { for (const cleanup of cleanups.splice(0).reverse()) await cleanup(); });
const policy = (mode: "auto" | "manual" = "manual", minimum = 100): RuntimeRamAdmission => ({ mode,
  minimumBudgetBytes: minimum, demandBytes: 300, minimumAdditionalBytes: minimum, physicalCeilingBytes: 2000, availableRamBytes: 1800 });
async function fixture() {
  const directory = await mkdtemp(join(tmpdir(), "omni-native-agent-family-")); cleanups.push(() => rm(directory, { recursive: true, force: true }));
  const path = join(directory, "quota.sqlite3"), registry = new SharedResourceRegistry(path); cleanups.push(() => registry.close());
  const db = new DatabaseSync(path); cleanups.push(() => db.close());
  let measured: Record<string, number> = { root: 100 }, shared = 20, cachedMaximum = 400;
  const group = new Set(["root", "child", "nested"]);
  registry.setRuntimeFamilyResolver(id => group.has(id) ? { rootBrainId: "root", maximumBytes: cachedMaximum } : undefined);
  registry.setRuntimeResidencyCollector(async () => ({ sampledAtMs: Date.now(), verified: true,
    familyResidentBytes: Object.values(measured).reduce((sum, value) => sum + value, shared), ownerResidentBytes: { ...measured } }));
  return { registry, db, group, path, measure: (next: Record<string, number>, overhead = 20) => { measured = next; shared = overhead; },
    cache: (value: number) => { cachedMaximum = value; },
    admit: (id: string, maximum = 400, mode: "auto" | "manual" = "manual", minimum = 100) => registry.admitRuntime(id, 10000, maximum, policy(mode, minimum)) };
}
function budgets(registry: SharedResourceRegistry): Record<string, number> { return Object.fromEntries(registry.status().activeRuntimeBudgets.map(row => [row.brainId, row.budgetBytes])); }
function leases(db: DatabaseSync): void { db.exec("CREATE TABLE leases(token TEXT PRIMARY KEY,owner TEXT,kind TEXT,bytes INTEGER,state TEXT,pid INTEGER,session TEXT,committed INTEGER)"); }

describe("one native RAM allocation per recursive agent family", () => {
  it("subdivides manual root400 + child400 into aggregate400, not800", async () => {
    const f = await fixture(); await f.admit("root"); f.measure({ root: 100, child: 0 }); await f.admit("child");
    expect(budgets(f.registry)).toEqual({ child: 200, root: 200 });
    expect(f.registry.status().globalRamCeilingBytes).toBe(420);
    expect(f.db.prepare("SELECT owner,ram FROM owners ORDER BY owner").all()).toEqual([{ owner: "child", ram: 200 }, { owner: "root", ram: 200 }]);
  });

  it("adds recursive descendants without another family grant or changed storage pooling", async () => {
    const f = await fixture(); await f.admit("root"); f.measure({ root: 100, child: 0, nested: 0 });
    await f.admit("child"); await f.admit("nested");
    expect(Object.values(budgets(f.registry)).reduce((sum, value) => sum + value, 0)).toBe(400);
    expect(f.registry.status()).toMatchObject({ globalRamCeilingBytes: 420, largestConfiguredPoolBytes: 10000 });
  });

  it("preserves observed/native-minimum floors and rejects a failed admission without any partial grant", async () => {
    const f = await fixture(); await f.admit("root"); f.measure({ root: 350, child: 0 }); const before = f.registry.status();
    await expect(f.admit("child")).rejects.toThrow(/one shared root allocation/);
    expect(f.registry.status()).toEqual(before); expect(f.db.prepare("SELECT owner FROM owners WHERE owner='child'").get()).toBeUndefined();
    f.measure({ root: 100, child: 0 }); await expect(f.admit("child", 400, "manual", 350)).rejects.toThrow(/one shared root allocation/);
    expect(budgets(f.registry)).toEqual({ root: 400 });
  });

  it("does not lower native caps below outstanding pending allocation leases", async () => {
    const f = await fixture(); await f.admit("root"); leases(f.db);
    f.db.prepare("INSERT INTO leases VALUES(?,?,?,?,?,?,?,?)").run("pending-root", "root", "ram", 250, "pending", 1001, "native", null);
    f.measure({ root: 100, child: 0 });
    await expect(f.admit("child")).rejects.toThrow(/one shared root allocation/);
    expect(budgets(f.registry)).toEqual({ root: 400 });
    expect(f.db.prepare("SELECT bytes FROM leases WHERE token='pending-root'").get()).toEqual({ bytes: 250 });
  });

  it("does not count already observed allocated RAM twice, but reserves pending/newer/unobserved allocation debt", async () => {
    const f = await fixture(); await f.admit("root"); leases(f.db);
    const pid = process.pid + 20000, sampledAtMs = Date.now();
    f.registry.publishOwnerProcessInventory({ sampledAtMs, collectionSequence: 1, rootPid: process.pid, rootBirthToken: "darwin:100:0",
      owners: [{ brainId: "root", processes: [{ pid, birthToken: "darwin:101:0" }] }] });
    f.registry.setRuntimeResidencyCollector(async () => ({ sampledAtMs, verified: true, familyResidentBytes: 220, ownerResidentBytes: { root: 200, child: 0 } }));
    const put = f.db.prepare("INSERT INTO leases VALUES(?,?,?,?,?,?,?,?)");
    put.run("already-sampled", "root", "ram", 190, "allocated", pid, "native", BigInt(sampledAtMs) * 1_000_000n - 1n);
    await f.admit("child"); expect(budgets(f.registry).root).toBeGreaterThanOrEqual(200);
    // Existing lease records are preserved; only actual native reconciliation retires them.
    expect(f.db.prepare("SELECT bytes FROM leases WHERE token='already-sampled'").get()).toEqual({ bytes: 190 });
    put.run("newer", "root", "ram", 150, "allocated", pid, "native", BigInt(sampledAtMs) * 1_000_000n + 1n);
    await expect(f.admit("child")).rejects.toThrow(/one shared root allocation/);
    f.db.prepare("DELETE FROM leases WHERE token='newer'").run(); // Fixture manipulation only.
    put.run("unobserved-pid", "root", "ram", 150, "allocated", pid + 1, "native", BigInt(sampledAtMs) * 1_000_000n - 1n);
    await expect(f.admit("child")).rejects.toThrow(/one shared root allocation/);
  });

  it("releases a child without reducing a sibling's prior native grant from an old sample", async () => {
    const f = await fixture(); await f.admit("root"); f.measure({ root: 100, child: 0, nested: 0 });
    await f.admit("child"); await f.admit("nested"); const before = budgets(f.registry);
    f.registry.releaseActiveRuntime("child"); const after = budgets(f.registry);
    expect(after.root).toBeGreaterThanOrEqual(before.root!); expect(after.nested).toBeGreaterThanOrEqual(before.nested!);
    expect(Object.values(after).reduce((sum, value) => sum + value, 0)).toBe(400);
  });

  it("uses the active root's new explicit maximum instead of its older controller cache", async () => {
    const f = await fixture(); await f.admit("root"); f.measure({ root: 100, child: 0 }); await f.admit("child");
    await f.admit("root", 600);
    expect(Object.values(budgets(f.registry)).reduce((sum, value) => sum + value, 0)).toBe(600);
    expect(f.registry.status().globalRamCeilingBytes).toBe(620);
    await f.admit("child", 1000);
    expect(Object.values(budgets(f.registry)).reduce((sum, value) => sum + value, 0)).toBe(600);
  });

  it("retains the cached root family ceiling when the main runtime is unloaded", async () => {
    const f = await fixture(); await f.admit("root"); f.measure({ root: 100, child: 0 }); await f.admit("child");
    f.registry.releaseActiveRuntime("root"); f.measure({ child: 100, nested: 0 }); await f.admit("nested");
    expect(Object.values(budgets(f.registry)).reduce((sum, value) => sum + value, 0)).toBe(400);
  });

  it("does not multiply an Auto group or resize an unrelated exact manual budget", async () => {
    const f = await fixture(); await f.admit("root", 400, "auto"); f.measure({ root: 100, child: 0, separate: 100 });
    await f.admit("separate", 300, "manual"); await f.admit("child", 400, "auto");
    const actual = budgets(f.registry); expect(actual.separate).toBe(300); expect(actual.root! + actual.child!).toBe(400);
    expect(f.registry.status().globalRamCeilingBytes).toBe(720);
  });

  it("enforces group policy on rollback and rejects a stale foreign-session grouping", async () => {
    const f = await fixture(); await f.admit("root"); f.measure({ root: 100, child: 0, nested: 0 });
    const child = await f.admit("child"); await f.admit("nested"); f.registry.rollbackSelection(child);
    expect(Object.values(budgets(f.registry)).reduce((sum, value) => sum + value, 0)).toBe(400);
    f.db.prepare("UPDATE active_runtime_ram SET session='foreign-session' WHERE owner='root'").run();
    await expect(f.admit("child")).rejects.toThrow(/current main session/);
    expect(budgets(f.registry).child).toBeUndefined();
  });

  it("cannot omit the live root policy or reclassify it as an independent grant", async () => {
    const f = await fixture(); await f.admit("root"); f.measure({ root: 100, child: 0 });
    f.registry.setRuntimeFamilyResolver(id => id === "child" ? { rootBrainId: "root", maximumBytes: 400 } : undefined);
    await expect(f.admit("child")).rejects.toThrow(/missing its trusted root policy/);
    expect(budgets(f.registry)).toEqual({ root: 400 });
  });

  it("does not shrink a live root from an absent owner observation or guessed zero usage", async () => {
    const f = await fixture(); await f.admit("root"); f.measure({ child: 0 }, 120);
    await expect(f.admit("child")).rejects.toThrow(/missing a live owner's verified residency/);
    expect(budgets(f.registry)).toEqual({ root: 400 });
  });

  it("recovers a queued lower-cap rollback using one fresh observation, not guessed free memory", async () => {
    const f = await fixture(); await f.admit("root"); f.measure({ root: 100, child: 0 }); await f.admit("child");
    const increased = await f.admit("root", 600); f.registry.rollbackSelection(increased);
    expect(f.registry.status().pendingDeclarations).toBe(1);
    expect(Object.values(budgets(f.registry)).reduce((sum, value) => sum + value, 0)).toBe(600);
    let reads = 0;
    f.registry.setRuntimeResidencyCollector(async () => {
      reads++; const sampledAtMs = Date.now();
      // Real main composition publishes this metadata BEFORE returning RSS.
      // Pending RAM rollback must not recursively block its own observation.
      f.registry.publishOwnerProcessInventory({ sampledAtMs, collectionSequence: reads, rootPid: process.pid,
        rootBirthToken: "darwin:100:0", owners: [{ brainId: "root", processes: [] }, { brainId: "child", processes: [] }] });
      return { sampledAtMs, verified: true, familyResidentBytes: 120, ownerResidentBytes: { root: 100, child: 0 } };
    });
    await f.registry.refreshPendingRuntimeSelections();
    expect(reads).toBe(1); expect(f.registry.status().pendingDeclarations).toBe(0);
    expect(budgets(f.registry)).toEqual({ child: 200, root: 200 });
    expect(f.registry.status().globalRamCeilingBytes).toBe(420);
    await f.registry.refreshPendingRuntimeSelections(); expect(reads).toBe(1);
  });

  it("preserves the pending gate on an unverified rollback refresh and never clobbers a replacement epoch", async () => {
    const f = await fixture(); await f.admit("root"); f.measure({ root: 100, child: 0 }); await f.admit("child");
    const increased = await f.admit("root", 600); f.registry.rollbackSelection(increased);
    f.registry.setRuntimeResidencyCollector(async () => ({ sampledAtMs: Date.now(), verified: false, familyResidentBytes: 120, ownerResidentBytes: { root: 100, child: 0 } }));
    await expect(f.registry.refreshPendingRuntimeSelections()).rejects.toThrow(/current verified/);
    expect(f.registry.status().pendingDeclarations).toBe(1);
    let resolve!: (value: { sampledAtMs: number; verified: boolean; familyResidentBytes: number; ownerResidentBytes: Record<string, number> }) => void;
    const waiting = new Promise<Parameters<typeof resolve>[0]>(done => { resolve = done; });
    f.registry.setRuntimeResidencyCollector(() => waiting);
    const refresh = f.registry.refreshPendingRuntimeSelections();
    f.registry.releaseActiveRuntime("root", increased.epoch);
    f.registry.setRuntimeResidencyCollector(async () => ({ sampledAtMs: Date.now(), verified: true, familyResidentBytes: 120, ownerResidentBytes: { root: 0, child: 100 } }));
    await f.admit("root", 800); const before = f.registry.status();
    resolve({ sampledAtMs: Date.now(), verified: true, familyResidentBytes: 120, ownerResidentBytes: { root: 100, child: 0 } });
    await refresh; expect(f.registry.status()).toEqual(before);
    expect(Object.values(budgets(f.registry)).reduce((sum, value) => sum + value, 0)).toBe(800);
  });
});
