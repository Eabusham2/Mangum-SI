/** Gate-only qualification over the actual private Repository accountant and
 * real Registry/SQLite/FD/statfs custody. Not a full clone/import/neural test.
 * No runtime owner or issuer is forged; only this test's disk floor is1GiB. */
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, realpath, rm, stat, statfs, writeFile } from "node:fs/promises";
import { freemem, tmpdir, totalmem } from "node:os";
import { dirname, join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { getHeapStatistics } from "node:v8";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BrainRepository, type RepositoryAgentDataInstallation } from "../src/main/brainRepository";
import { BrainCloneCustody, type BrainCloneHandle } from "../src/main/brainCloneCustody";
import { ResourcePlanner } from "../src/main/resourcePlanner";
import { SharedResourceRegistry, repositoryAgentDataErrorInstallation,
  type RepositoryAgentDataPreparation } from "../src/main/sharedResourceRegistry";
import { DEFAULT_CONFIG, type BrainDocument } from "../src/shared/types";

vi.mock("../src/main/diskSpace", async original => ({ ...await original<typeof import("../src/main/diskSpace")>(),
  adaptiveDiskReserve: () => 1024 ** 3 }));

const fixtures: Array<{ root: string; registry: SharedResourceRegistry; db: DatabaseSync;
  preparations: RepositoryAgentDataPreparation[] }> = [];
afterEach(async () => {
  for (const f of fixtures.splice(0).reverse()) {
    for (const preparation of f.preparations) await preparation.close();
    f.db.close(); f.registry.close(); await rm(f.root, { recursive: true, force: true });
  }
});
const target = "11111111-1111-4111-8111-111111111111", unaccounted = "22222222-2222-4222-8222-222222222222";
const operationId = "33333333-3333-4333-8333-333333333333";

describe("Repository post-accounting publication retention gate", () => {
  it("retains the authentic accepted installation for a later ordinary AbortError but not flags or an unaccounted installation", async () => {
    const root = await realpath(await mkdtemp(join(tmpdir(), "omni-destination-publication-")));
    const registry = new SharedResourceRegistry(join(root, "quota.sqlite3"), () => undefined), db = new DatabaseSync(registry.ledgerPath);
    const preparations: RepositoryAgentDataPreparation[] = [], installations: RepositoryAgentDataInstallation[] = [];
    fixtures.push({ root, registry, db, preparations });
    const benchmark = vi.fn(async () => { throw new Error("Storage-only accounting must not construct or estimate a model."); });
    const planner = new ResourcePlanner(root, { readResources: async () => {
      const fs = await statfs(root);
      return { totalMemoryBytes: totalmem(), availableMemoryBytes: freemem(), diskTotalBytes: fs.blocks * fs.bsize,
        diskFreeBytes: fs.bavail * fs.bsize, diskBlockSizeBytes: fs.bsize };
    }, benchmark });
    let admissionEnabled = false;
    const repository = new BrainRepository(root, undefined, {
      catalogAdmission: async bytes => {
        const heap = getHeapStatistics();
        if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > Math.min(freemem(), heap.heap_size_limit - heap.used_heap_size))
          throw new Error("Actual metadata transfer memory is unavailable.");
      },
      accountAgentData: async installation => {
        installations.push(installation);
        if (!admissionEnabled) throw new Error("Actual host accountant is not enabled yet.");
        const preparation = registry.prepareRepositoryAgentData(installation); preparations.push(preparation);
        try {
          await preparation.prepare(); const envelope = await planner.reviewedStorageEnvelope(preparation);
          return await preparation.adopt(envelope);
        } catch (error) { await preparation.close(); throw error; }
      }
    });
    await repository.initialize();
    type Gate = { accountCopiedAgentData(document: BrainDocument, kind: "import", source: undefined, operation: undefined,
      custody: BrainCloneHandle): Promise<BrainDocument>;
      retainsAgentDataAccounting(error: unknown, targetBrainId: string): Promise<boolean> };
    const actual = repository as unknown as Gate;
    const document = (id: string): BrainDocument => ({ id, name: "Passive data only",
      config: { ...DEFAULT_CONFIG, storagePoolMode: "manual", storagePoolBytes: 1024 ** 4 } } as BrainDocument);
    const custody = new BrainCloneCustody(root);
    const packet = async (id: string) => {
      const handle = await custody.beginImport("original-source", id);
      const raw = Buffer.from(" \tunchanged opaque €𐐀\n\0original data "), sha = createHash("sha256").update(raw).digest("hex");
      const path = join(root, id, "engine", "agent-observations", operationId, `0-${sha}.jsonl`);
      await mkdir(dirname(path), { recursive: true }); await writeFile(path, raw, { flag: "wx" }); return { path, raw, handle };
    };
    const ignored = await packet(unaccounted);
    await expect(actual.accountCopiedAgentData(document(unaccounted), "import", undefined, undefined, ignored.handle)).rejects.toThrow(/not enabled/);
    expect(installations).toHaveLength(1);
    const fake = { repositoryAgentDataAccountingPending: true, retirementOwner: installations[0], committed: true };
    expect(await actual.retainsAgentDataAccounting(fake, unaccounted)).toBe(false);
    expect(await readFile(ignored.path)).toEqual(ignored.raw);

    admissionEnabled = true;
    const p = await packet(target), input = document(target), output = await actual.accountCopiedAgentData(input, "import", undefined, undefined, p.handle);
    expect(installations).toHaveLength(2);
    const info = await stat(p.path), charge = Math.max(info.size, info.blocks * 512);
    expect(output.config.storagePoolMode).toBe("auto"); expect(output.config.storagePoolBytes).toBe(charge);
    expect({ ...output.config, storagePoolMode: input.config.storagePoolMode, storagePoolBytes: input.config.storagePoolBytes }).toEqual(input.config);
    const rows = db.prepare("SELECT token,owner,kind,bytes,state,pid,session,identity,path,held FROM leases ORDER BY token").all();
    expect(rows).toHaveLength(1); expect(rows[0]).toMatchObject({ owner: target, kind: "spill", bytes: 0, state: "allocated", held: 0 });
    expect(Number(db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes)).toBe(charge);
    const aborted = new Error("Caller aborted after the real accounting receipt returned."); aborted.name = "AbortError";
    expect(repositoryAgentDataErrorInstallation(aborted)).toBeUndefined(); // No Registry error tag or JSON authority.
    expect(await actual.retainsAgentDataAccounting(aborted, target)).toBe(true);
    expect(await actual.retainsAgentDataAccounting(aborted, unaccounted)).toBe(false);

    // The conservative retained-receipt predicate grants no deletion. The
    // newer caller's actual cancellation additionally needs authenticated
    // custody intent/removal proofs, which this gate-only test does not claim.
    let cleanupRan = false;
    if (!await actual.retainsAgentDataAccounting(aborted, target)) {
      cleanupRan = true; await rm(join(root, target), { recursive: true });
    }
    expect(cleanupRan).toBe(false);
    expect(await readFile(p.path)).toEqual(p.raw);
    expect(db.prepare("SELECT token,owner,kind,bytes,state,pid,session,identity,path,held FROM leases ORDER BY token").all()).toEqual(rows);
    expect(Number(db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes)).toBe(charge);
    expect(db.prepare("SELECT COUNT(*) AS n FROM active_runtime_ram").get()!.n).toBe(0);
    expect(db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
    expect(benchmark).not.toHaveBeenCalled();
  });
});
