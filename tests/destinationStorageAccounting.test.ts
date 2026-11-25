/** Constructor-free Repository UI/data + actual SQLite/FD/hash/statfs controls.
 * No neural constructor, model Load, generation, runtime PID or engine issuer.
 * Only the fixture disk watermark is 1GiB; all physical readings are real. */
import { createHash } from "node:crypto";
import { link, mkdir, mkdtemp, readFile, realpath, rename, rm, stat, statfs, symlink, unlink, writeFile } from "node:fs/promises";
import { freemem, tmpdir, totalmem } from "node:os";
import { dirname, join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { getHeapStatistics } from "node:v8";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BrainRepository, type RepositoryAgentDataInstallation } from "../src/main/brainRepository";
import { BrainCloneCustody, type BrainCloneHandle } from "../src/main/brainCloneCustody";
import { ResourcePlanner, requireReviewedStorageEnvelope } from "../src/main/resourcePlanner";
import { RepositoryAgentDataPreparation, SharedResourceRegistry, repositoryAgentDataErrorInstallation,
  type RepositoryAgentDataAccountingReceipt } from "../src/main/sharedResourceRegistry";
import { DEFAULT_CONFIG, type BrainDocument } from "../src/shared/types";

vi.mock("../src/main/diskSpace", async original => ({ ...await original<typeof import("../src/main/diskSpace")>(),
  adaptiveDiskReserve: () => 1024 ** 3 }));

const gib = 1024 ** 3, hash = (raw: string | Uint8Array) => createHash("sha256").update(raw).digest("hex");
const target = "11111111-1111-4111-8111-111111111111", source = "22222222-2222-4222-8222-222222222222";
const operation = "33333333-3333-4333-8333-333333333333";
const fixtures: Array<{ root: string; registry: SharedResourceRegistry; db: DatabaseSync;
  preparations: RepositoryAgentDataPreparation[] }> = [];
const reservations = new Map<string, (id: string) => Promise<BrainCloneHandle>>();
afterEach(async () => {
  vi.restoreAllMocks();
  for (const f of fixtures.splice(0).reverse()) {
    for (const preparation of f.preparations) await preparation.close();
    f.db.close(); f.registry.close(); reservations.delete(f.root); await rm(f.root, { recursive: true, force: true });
  }
});
async function fixture() {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-destination-storage-")));
  const registry = new SharedResourceRegistry(join(root, "quota.sqlite3"), () => undefined), db = new DatabaseSync(registry.ledgerPath);
  const preparations: RepositoryAgentDataPreparation[] = [], installations: RepositoryAgentDataInstallation[] = [];
  let latestReceipt: RepositoryAgentDataAccountingReceipt | undefined;
  let afterAdoption: ((receipt: RepositoryAgentDataAccountingReceipt, installation: RepositoryAgentDataInstallation) => Promise<void>) | undefined;
  const benchmark = vi.fn(async () => { throw new Error("Storage-only review must never benchmark or estimate a model."); });
  let duringMeasurement: (() => void | Promise<void>) | undefined;
  const readResources = vi.fn(async () => {
    await duringMeasurement?.(); const fs = await statfs(root);
    return { totalMemoryBytes: totalmem(), availableMemoryBytes: freemem(), diskTotalBytes: fs.blocks * fs.bsize,
      diskFreeBytes: fs.bavail * fs.bsize, diskBlockSizeBytes: fs.bsize };
  });
  const planner = new ResourcePlanner(root, { readResources, benchmark });
  const repository = new BrainRepository(root, undefined, { catalogAdmission: async bytes => {
    const heap = getHeapStatistics();
    if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > Math.min(freemem(), heap.heap_size_limit - heap.used_heap_size))
      throw new Error("Actual fixture metadata memory is unavailable.");
  }, accountAgentData: async installation => {
    installations.push(installation); const preparation = registry.prepareRepositoryAgentData(installation);
    if (!preparations.includes(preparation)) preparations.push(preparation);
    try {
      const existing = await preparation.settleCommitted(); if (existing) return latestReceipt = existing;
      await preparation.prepare(); const envelope = await planner.reviewedStorageEnvelope(preparation);
      expect(() => requireReviewedStorageEnvelope(structuredClone(envelope), preparation)).toThrow(/exact private preparation/);
      latestReceipt = await preparation.adopt(envelope); await afterAdoption?.(latestReceipt, installation); return latestReceipt;
    } catch (error) { await preparation.close(); throw error; }
  } });
  await repository.initialize();
  const custody = new BrainCloneCustody(root), handles = new Map<string, BrainCloneHandle>();
  const reserveImport = async (id: string) => {
    let handle = handles.get(id); if (!handle) { handle = await custody.beginImport("archived-original", id); handles.set(id, handle); } return handle;
  };
  const reserveClone = async (localSource: BrainDocument, id: string) => {
    if (handles.has(id)) throw new Error("A fixture target already has actual custody.");
    const handle = await custody.begin(localSource.id, id, "duplicate"); handles.set(id, handle); return handle;
  };
  reservations.set(root, reserveImport);
  const copied = (repository as unknown as { accountCopiedAgentData(document: BrainDocument, kind: "import" | "clone", source: BrainDocument | undefined,
    operation: undefined, custody: BrainCloneHandle): Promise<BrainDocument> })
    .accountCopiedAgentData.bind(repository);
  const account = (value: BrainDocument, kind: "import" | "clone", localSource?: BrainDocument) => {
    const handle = handles.get(value.id); if (!handle) throw new Error("Reserve actual fixture custody BEFORE materializing its target.");
    return copied(value, kind, localSource, undefined, handle);
  };
  const f = { root, registry, db, preparations, installations, planner, repository, account, readResources, benchmark, reserveClone,
    get receipt() { return latestReceipt; }, measure(callback?: typeof duringMeasurement) { duringMeasurement = callback; },
    afterAdoption(callback?: typeof afterAdoption) { afterAdoption = callback; } };
  fixtures.push(f); return f;
}
function document(id: string, mode: "auto" | "manual" = "manual", bytes = 1024 * gib): BrainDocument {
  // Only the actual private Repository data-accounting body consumes this UI
  // metadata fixture. It is deliberately NOT a runnable/model archive.
  return { id, name: "Data-only destination", config: { ...DEFAULT_CONFIG, storagePoolMode: mode, storagePoolBytes: bytes } } as BrainDocument;
}
async function packet(root: string, id: string, raw = Buffer.from(" \topaque legacy €𐐀\n\0unchanged ")) {
  const reserve = reservations.get(root); if (!reserve) throw new Error("Packet fixture has no actual root custody issuer.");
  await reserve(id);
  const path = join(root, id, "engine", "agent-observations", operation, `0-${hash(raw)}.jsonl`);
  await mkdir(dirname(path), { recursive: true }); await writeFile(path, raw, { flag: "wx" }); return { path, raw };
}

describe("new private destination storage-only accounting", () => {
  it("rejects shaped/forged preparation before any physical reading or model planner", async () => {
    const f = await fixture(), plain = { registry: f.registry, storageDemand: vi.fn(), requireCurrent: vi.fn() };
    const forged = Object.assign(Object.create(RepositoryAgentDataPreparation.prototype), plain) as RepositoryAgentDataPreparation;
    for (const value of [plain, forged]) await expect(f.planner.reviewedStorageEnvelope(value as RepositoryAgentDataPreparation)).rejects.toThrow(/actual private registry preparation/);
    expect(f.readResources).not.toHaveBeenCalled(); expect(f.benchmark).not.toHaveBeenCalled();
    expect(() => new RepositoryAgentDataPreparation({}, f.registry, {} as never)).toThrow(/private registry preparation issuer/);
  });

  it("resolves first-import local Auto from actual destination bytes without inheriting the archived pool or creating runtime grants", async () => {
    const f = await fixture(), p = await packet(f.root, target), input = document(target);
    const output = await f.account(input, "import"), info = await stat(p.path), expected = Math.max(info.size, info.blocks * 512);
    expect(input.config.storagePoolMode).toBe("manual"); expect(input.config.storagePoolBytes).toBe(1024 * gib);
    expect(output.config.storagePoolMode).toBe("auto"); expect(output.config.storagePoolBytes).toBe(expected);
    expect({ ...output.config, storagePoolMode: input.config.storagePoolMode, storagePoolBytes: input.config.storagePoolBytes }).toEqual(input.config);
    expect(f.db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes).toBe(expected);
    expect(f.db.prepare("SELECT owner,state,pid,session,held FROM leases WHERE kind='spill'").get()).toMatchObject({ owner: target, state: "allocated", pid: process.pid, held: 0 });
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM active_runtime_ram").get()!.n).toBe(0);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM sqlite_master WHERE name IN ('host_agent_operations','host_agent_observations')").get()!.n).toBe(0);
    expect(await readFile(p.path)).toEqual(p.raw); expect(f.benchmark).not.toHaveBeenCalled();
    expect(f.receipt!.require(f.installations[0]!)).toEqual({ storagePoolMode: "auto", sharedStoragePoolBytes: expected });
  });

  it("adds a destination hardlink alias without double charging and preserves the actual local Manual clone pool", async () => {
    const f = await fixture(), p = await packet(f.root, source); await f.account(document(source), "import");
    const used = Number(f.db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes);
    f.registry.observeSaved(source, 1024 ** 2); f.registry.requireSynchronized();
    await f.reserveClone(document(source, "manual", 1024 ** 2), target);
    const destination = p.path.replace(join(f.root, source), join(f.root, target)); await mkdir(dirname(destination), { recursive: true }); await link(p.path, destination);
    const output = await f.account(document(target), "clone", document(source, "manual", 1024 ** 2));
    expect(output.config.storagePoolMode).toBe("manual"); expect(output.config.storagePoolBytes).toBe(1024 ** 2);
    expect(f.db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes).toBe(used);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM files").get()!.n).toBe(1);
    expect(f.db.prepare("SELECT owner,path,held FROM leases WHERE kind='spill' ORDER BY owner").all()).toEqual([
      expect.objectContaining({ owner: target, path: destination, held: 0 }), expect.objectContaining({ owner: source, path: p.path, held: 0 }) ]);
    await unlink(p.path); expect(await readFile(destination)).toEqual(p.raw);
    expect(f.db.prepare("SELECT path FROM files").get()!.path).toBe(destination);
    expect(f.preparations[1]!.storageDemand).toBeTypeOf("function");
  });

  it("pauses an undersized actual Manual clone pool instead of growing it from archived settings", async () => {
    const f = await fixture(); await f.reserveClone(document(source, "manual", 1), target);
    await packet(f.root, target); f.registry.observeSaved(source, 1); f.registry.requireSynchronized();
    await expect(f.account(document(target), "clone", document(source, "manual", 1))).rejects.toThrow(/exceed.*current reviewed shared storage pool/);
    expect(f.db.prepare("SELECT pool FROM owners WHERE owner=?").get(source)!.pool).toBe(1);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM files").get()!.n).toBe(0);
    expect(f.db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes).toBe(0);
  });

  it.each(["commit", "close"] as const)("settles only the genuine %s lost ACK without reopening data, recounting charges or making a new preparation", async fault => {
    const f = await fixture(); await packet(f.root, target); let fail = true;
    const internal = f.registry as unknown as { transaction<T>(work: () => T): T };
    const transaction = internal.transaction.bind(f.registry);
    vi.spyOn(internal, "transaction").mockImplementation(work => {
      const value = transaction(work);
      const table = f.db.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='leases'").get();
      const rows = table ? f.db.prepare("SELECT held FROM leases WHERE session LIKE 'repository-agent-data:%'").all() : [];
      if (fail && rows.length && rows.every(row => row.held === (fault === "commit" ? 1 : 0))) {
        fail = false; throw new Error(`actual ${fault} ACK lost`);
      }
      return value;
    });
    let refusal: unknown;
    try { await f.account(document(target), "import"); throw new Error("the actual committed mutation must lose its ACK once"); }
    catch (error) { refusal = error; expect(error).toMatchObject({ message: `actual ${fault} ACK lost` }); }
    expect(repositoryAgentDataErrorInstallation(refusal)).toBe(f.installations[0]);
    const rows = f.db.prepare("SELECT token,owner,bytes,state,identity,path,held FROM leases ORDER BY token").all();
    const used = f.db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes;
    const reads = f.readResources.mock.calls.length, output = await f.account(document(target), "import");
    expect(f.preparations).toHaveLength(1); expect(f.installations[1]).toBe(f.installations[0]);
    expect(f.readResources).toHaveBeenCalledTimes(reads);
    expect(f.db.prepare("SELECT token,owner,bytes,state,identity,path,held FROM leases ORDER BY token").all()).toEqual(rows);
    expect(f.db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes).toBe(used);
    expect(output.config.storagePoolBytes).toBe(Number(used));
  });

  it("refuses a post-close named-ancestor symlink while retaining the actual committed installation fate, not error-shaped JSON", async () => {
    const f = await fixture(), p = await packet(f.root, target); let actual!: RepositoryAgentDataInstallation, moved = "";
    f.afterAdoption(async (receipt, installation) => {
      actual = installation; receipt.require(installation); // Legitimate original closed proof first.
      const selected = dirname(p.path); moved = selected + ".original-kept";
      await rename(selected, moved); await symlink(moved, selected, "dir");
      // The exact same inode/bytes are reachable through the replaced name;
      // closed FD status cannot waive the original no-symlink ancestor proof.
      expect(await readFile(p.path)).toEqual(p.raw);
    });
    let refusal: unknown;
    try { await f.account(document(target), "import"); throw new Error("the replaced ancestor must refuse the actual closed receipt"); }
    catch (error) { refusal = error; expect(error).toMatchObject({ message: "Repository accounting directory identity changed." }); }
    expect(repositoryAgentDataErrorInstallation(refusal)).toBe(actual);
    expect(repositoryAgentDataErrorInstallation({ repositoryAgentDataAccountingPending: true, retirementOwner: f.preparations[0] })).toBeUndefined();
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='spill' AND state='allocated' AND held=0").get()!.n).toBe(1);
    expect(Number(f.db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes)).toBeGreaterThan(0);
    expect(await readFile(join(moved, p.path.split("/").at(-1)!))).toEqual(p.raw);
    expect(() => f.receipt!.require(actual)).toThrow(/directory identity changed/);
  });
});
