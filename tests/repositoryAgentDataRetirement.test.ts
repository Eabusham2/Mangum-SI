/** Exact durable accounting over real FS/SQLite/custody/private Repo caps.
 * Data-only constructor-free UI metadata. No model/Worker, imported quota,
 * fake liveness/capacity or old-PID runtime grant. Fixture disk floor1GiB. */
import { existsSync } from "node:fs";
import { readFile, readdir } from "node:fs/promises";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BrainCloneHandle } from "../src/main/brainCloneCustody";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { repositoryAgentAccountingFixture } from "./fixtures/repositoryAgentAccounting";

vi.mock("../src/main/diskSpace", async original => ({ ...await original<typeof import("../src/main/diskSpace")>(),
  adaptiveDiskReserve: () => 1024 ** 3 }));
const target = "11111111-1111-4111-8111-111111111111";
const fixtures: Awaited<ReturnType<typeof repositoryAgentAccountingFixture>>[] = [];
afterEach(async () => { vi.restoreAllMocks(); for (const f of fixtures.splice(0).reverse()) await f.close(); });
async function fixture() { const f = await repositoryAgentAccountingFixture(); fixtures.push(f); return f; }

describe("new exact durable repository-agent cancellation", () => {
  it("preserves every byte before removal when a real journal references a missing accounting manifest", async () => {
    const f = await fixture(), handle = await f.createImport(target), p = await f.packet(handle);
    await handle.referenceAccounting(handle.binding().operationId); await handle.writerUnwound();
    expect(await handle.abort()).toEqual({ state: "retained" });
    expect(await readFile(p.path)).toEqual(p.raw); expect(existsSync(join(f.root, target))).toBe(true);
    expect(f.intents).toHaveLength(1); expect(f.proofs).toHaveLength(0);
    expect(await readdir(join(f.root, ".clone-operations"))).toContain(`${handle.binding().operationId}.json`);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM sqlite_master WHERE name='repository_agent_installs'").get()!.n).toBe(0);
  });

  it("refuses a conflicting accepted manifest before quarantine without forgetting its exact charge or token", async () => {
    const f = await fixture(), handle = await f.createImport(target), p = await f.packet(handle); await f.account(handle);
    const rows = f.db.prepare("SELECT token,identity,path,owner,pid,session FROM leases WHERE kind='spill'").all();
    const used = f.db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes;
    f.db.prepare("UPDATE repository_agent_install_aliases SET sha256=? WHERE operation_id=?").run("0".repeat(64), handle.binding().operationId);
    await handle.writerUnwound(); await expect(handle.abort()).rejects.toThrow(/manifest.*missing or changed/);
    expect(await readFile(p.path)).toEqual(p.raw); expect(f.proofs).toHaveLength(0);
    expect(f.db.prepare("SELECT token,identity,path,owner,pid,session FROM leases WHERE kind='spill'").all()).toEqual(rows);
    expect(f.db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes).toBe(used);
  });

  it("retires only PREPARED metadata after actual reference ACK loss, without inventing an accounted alias", async () => {
    const f = await fixture(), handle = await f.createImport(target); await f.packet(handle);
    const reference = BrainCloneHandle.prototype.referenceAccounting; let fail = true;
    vi.spyOn(BrainCloneHandle.prototype, "referenceAccounting").mockImplementation(async function(this: BrainCloneHandle, id) {
      await reference.call(this, id); if (fail) { fail = false; throw new Error("actual accounting-reference ACK lost before charge"); }
    });
    await expect(f.account(handle)).rejects.toThrow(/reference ACK lost before charge/);
    expect(f.db.prepare("SELECT state FROM repository_agent_installs WHERE operation_id=?").get(handle.binding().operationId)!.state).toBe("prepared");
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='spill'").get()!.n).toBe(0);
    expect(f.db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes).toBe(0);
    await handle.writerUnwound(); expect(await handle.abort()).toEqual({ state: "removed" });
    expect(f.db.prepare("SELECT state FROM repository_agent_installs WHERE operation_id=?").get(handle.binding().operationId)!.state).toBe("retired");
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM files").get()!.n).toBe(0); expect(existsSync(join(f.root, target))).toBe(false);
  });

  it("acknowledges the exact durable retirement after commit-return loss without a second credit", async () => {
    const f = await fixture(), handle = await f.createImport(target); await f.packet(handle); await f.account(handle);
    const internal = f.registry as unknown as { transaction<T>(work: () => T): T }, transaction = internal.transaction.bind(f.registry); let fail = true;
    vi.spyOn(internal, "transaction").mockImplementation(work => {
      const value = transaction(work);
      if (fail && f.db.prepare("SELECT state FROM repository_agent_installs WHERE operation_id=?").get(handle.binding().operationId)!.state === "retired") {
        fail = false; throw new Error("actual retirement COMMIT return lost");
      }
      return value;
    });
    await handle.writerUnwound(); await expect(handle.abort()).rejects.toThrow(/retirement COMMIT return lost/);
    expect(existsSync(join(f.root, target))).toBe(false);
    expect(f.db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes).toBe(0);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='spill'").get()!.n).toBe(0);
    expect(await handle.abort()).toEqual({ state: "removed" });
    expect(f.db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes).toBe(0);
    expect(await readdir(join(f.root, ".clone-operations"))).toEqual([]);
  });

  it("uses durable old alias ownership after reopening the ledger while the same authentic live custody performs cleanup", async () => {
    const f = await fixture(), handle = await f.createImport(target); await f.packet(handle); await f.account(handle);
    const oldSession = f.registry.inventorySession;
    const aliases = f.db.prepare("SELECT token,owner,pid,session,identity,path FROM leases WHERE kind='spill'").all();
    f.registry.close(); const reopened = new SharedResourceRegistry(join(f.root, "quota.sqlite3"), () => undefined);
    reopened.setRepositoryAgentDataMetadataAdmission(f.admit);
    try {
      expect(reopened.inventorySession).not.toBe(oldSession);
      vi.spyOn(f.registry, "authorizeRepositoryAgentDataRemoval").mockImplementation(intent => reopened.authorizeRepositoryAgentDataRemoval(intent));
      vi.spyOn(f.registry, "retireRepositoryAgentData").mockImplementation(proof => reopened.retireRepositoryAgentData(proof));
      expect(f.db.prepare("SELECT token,owner,pid,session,identity,path FROM leases WHERE kind='spill'").all()).toEqual(aliases);
      await handle.writerUnwound(); expect(await handle.abort()).toEqual({ state: "removed" });
      expect(f.db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes).toBe(0);
      expect(f.installations).toHaveLength(1); // No cold cap/Source reconstructed.
    } finally { reopened.close(); }
    // This is a real connection/session reopen, NOT an owner-death restart or
    // permission issued from the serialized journal/old PID fields.
  });
});
