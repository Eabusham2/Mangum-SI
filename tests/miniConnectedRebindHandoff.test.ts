import { execFile, spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { once } from "node:events";
import { cp, lstat, mkdir, mkdtemp, readdir, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { EngineSupervisor, type ConnectedMiniLoadWire } from "../src/main/engineSupervisor";
import { prepareMiniConnectedRebindHandoff, publishMiniConnectedRebindHandoff, type MiniConnectedRebindInput } from "../src/main/miniConnectedRebindHandoff";
import { stageSavedMiniConnectedBirthCheckpoint, stageSavedMiniConnectedCheckpoint } from "../src/main/miniConnectedRuntimePlan";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { sqliteFilename } from "../src/main/sqliteFilename";

const python = process.env.OMNI_MINI_RCC_PYTHON, sourceBrainId = "saved-connected-mini-birth", brainId = "fresh-stage-target";
const MIB = 1024 ** 2, TABLE = "mini_connected_rebind_handoffs";

describe.skipIf(!python)("private Main format-9 one-shot rebind handoff", () => {
  let root: string, currentFixture: string, originFixture: string, currentSha: string, originSha: string;
  const registries: SharedResourceRegistry[] = [];
  const inventorySequences = new WeakMap<SharedResourceRegistry, number>();
  beforeAll(async () => {
    root = await realpath(await mkdtemp(join(tmpdir(), "mini-rebind-handoff-")));
    const native = join(root, "native"), current = join(root, "genuine-current"), origin = join(root, "genuine-origin");
    await Promise.all([native, current, origin].map(path => mkdir(path)));
    await promisify(execFile)(python!, ["-B", "tests/fixtures/miniConnectedBirthBridge.py", native], {
      cwd: process.cwd(), env: { ...process.env, PYTHONPATH: [process.cwd(), join(process.cwd(), "engine"), process.env.PYTHONPATH].filter(Boolean).join(delimiter),
        OMP_NUM_THREADS: "1", OPENBLAS_NUM_THREADS: "1" }, timeout: 50_000
    });
    const storage = join(native, sourceBrainId);
    currentFixture = join(current, sourceBrainId); originFixture = join(origin, sourceBrainId);
    currentSha = (await stageSavedMiniConnectedCheckpoint(storage, sourceBrainId, currentFixture)).metadataSha256;
    originSha = (await stageSavedMiniConnectedBirthCheckpoint(storage, sourceBrainId, originFixture)).metadataSha256;
  }, 65_000);
  afterAll(async () => {
    for (const registry of registries.reverse()) registry.close();
    if (root) await rm(root, { recursive: true, force: true });
  });

  async function fixture(label: string, originOnly = false) {
    const staging = await mkdtemp(join(root, ".connected-mini-import-"));
    const currentDirectory = join(staging, "current", sourceBrainId), originDirectory = join(staging, "origin", sourceBrainId);
    const storageDirectory = join(staging, "rebound", brainId);
    await Promise.all(["current", "origin", "rebound"].map(role => mkdir(join(staging, role), { mode: 0o700 })));
    await cp(originOnly ? originFixture : currentFixture, currentDirectory, { recursive: true });
    await cp(originFixture, originDirectory, { recursive: true });
    const registry = new SharedResourceRegistry(join(root, "resource", `${label}.sqlite3`)); registries.push(registry);
    registry.setRuntimeResidencyCollector(async () => ({ verified: true, sampledAtMs: Date.now(), familyResidentBytes: 0, ownerResidentBytes: {} }));
    const filesystemDeviceId = String((await lstat(staging, { bigint: true })).dev);
    const input: MiniConnectedRebindInput = { repositoryRoot: root, currentDirectory, originDirectory, storageDirectory, sourceBrainId, brainId,
      sourceCurrentRootSha256: originOnly ? originSha : currentSha, sourceOriginRootSha256: originSha,
      resources: { executionDevice: "cpu", filesystemDeviceId, systemRamMode: "manual", systemRamBudgetBytes: 256 * MIB,
        sharedStoragePoolBytes: 512 * MIB, requiredRamBytes: 16 * MIB, requiredStorageBytes: 64 * MIB } };
    return { input, registry, staging };
  }

  async function grant(f: Awaited<ReturnType<typeof fixture>>, pool = f.input.resources.sharedStoragePoolBytes) {
    const { registry, input: { resources } } = f;
    return registry.admitRuntime(brainId, pool, resources.systemRamBudgetBytes, { mode: resources.systemRamMode,
      physicalCeilingBytes: 1024 * MIB, availableRamBytes: 768 * MIB, minimumAdditionalBytes: resources.requiredRamBytes,
      minimumBudgetBytes: resources.requiredRamBytes });
  }

  function ledger<T>(registry: SharedResourceRegistry, read: (database: DatabaseSync) => T): T {
    const db = new DatabaseSync(sqliteFilename(registry.ledgerPath));
    try { return read(db); } finally { db.close(); }
  }

  async function localWire(f: Awaited<ReturnType<typeof fixture>>, role: "mini-rebind-stage" | "neural" = "mini-rebind-stage") {
    const child = spawn(process.execPath, ["-e", "process.stdin.resume()"], { stdio: "pipe" });
    await once(child, "spawn");
    const registry = f.registry, workerPid = child.pid!;
    const supervisor = new EngineSupervisor({ appPath: root, sharedResourceLedgerPath: registry.ledgerPath,
      memoryOwnerMode: "brain-worker-family", memoryOwnerBrainId: brainId, memoryOwnerSession: registry.inventorySession },
    role as ConstructorParameters<typeof EngineSupervisor>[1]);
    // This tests the producer boundary with an actual local child and stock
    // Main registry. Worker method dispatch/consumption is tested separately.
    const instance = supervisor as unknown as { child: ChildProcessWithoutNullStreams };
    instance.child = child;
    const collectionSequence = (inventorySequences.get(registry) ?? 0) + 1;
    inventorySequences.set(registry, collectionSequence);
    registry.publishOwnerProcessInventory({ rootPid: process.pid, rootBirthToken: "darwin:1:0", sampledAtMs: Date.now(), collectionSequence,
      owners: [{ brainId, processes: [{ pid: workerPid, birthToken: "darwin:2:0" }] }] });
    let active = true;
    const wire = (requestId = "private-wire-1"): ConnectedMiniLoadWire => {
      const request = Object.freeze({ requestId, brainId, storageDirectory: f.input.storageDirectory });
      return { supervisor, workerPid, request, requireCurrentBoundWire(pid, other) {
        if (!active || instance.child !== child || child.exitCode !== null || pid !== workerPid || other.requestId !== requestId ||
            other.brainId !== request.brainId || other.storageDirectory !== request.storageDirectory) throw new Error("The exact pending stage request ended.");
      } };
    };
    async function close() {
      active = false;
      if (child.exitCode === null && child.signalCode === null) { const closed = once(child, "close"); child.stdin.end(); await closed; }
    }
    return { close, wire, workerPid, abandon() { active = false; } };
  }

  it("prepares only exact CPU/private data with no allocation or handoff, including physically separate equal birth Roots", async () => {
    const f = await fixture("inert", true), prepared = await prepareMiniConnectedRebindHandoff(f.registry, f.input);
    expect(prepared).toMatchObject({ workerAdmissionIssued: false, brainId, sourceBrainId, storageDirectory: f.input.storageDirectory,
      sourceCurrentRootSha256: originSha, sourceOriginRootSha256: originSha, filesystemDeviceId: f.input.resources.filesystemDeviceId,
      hardwareTier: "micro" });
    expect(f.registry.activeRuntimeEpoch(brainId)).toBeUndefined();
    expect(ledger(f.registry, db => db.prepare("SELECT 1 FROM sqlite_schema WHERE name=?").get(TABLE))).toBeUndefined();
    expect(await readdir(join(f.staging, "rebound"))).toEqual([]);
  });

  it("retains a single exact 7-column SQLite grant, rejects replay, and retires only the original row", async () => {
    const f = await fixture("publish"), prepared = await prepareMiniConnectedRebindHandoff(f.registry, f.input);
    const approved = await grant(f), child = await localWire(f);
    let fresh: Awaited<ReturnType<typeof localWire>> | undefined;
    try {
      const wire = child.wire(), next = child.wire("private-wire-2");
      const readRows = () => ledger(f.registry, db => db.prepare(`SELECT * FROM ${TABLE}`).all());
      await expect(publishMiniConnectedRebindHandoff({ ...prepared }, wire, approved.epoch)).rejects.toThrow(/original Main/i);
      await expect(publishMiniConnectedRebindHandoff(prepared, { ...wire, workerPid: process.pid }, approved.epoch)).rejects.toThrow(/worker/i);
      const retire = await publishMiniConnectedRebindHandoff(prepared, wire, approved.epoch), stored = readRows();
      expect(stored).toHaveLength(1);
      expect(stored[0]).toMatchObject({ owner: brainId, main_pid: process.pid, main_session: f.registry.inventorySession,
        request_id: wire.request.requestId, ram_epoch: approved.epoch, worker_pid: child.workerPid });
      expect(JSON.parse(String(stored[0]!.descriptor_json))).toEqual({ format: "omni-main-mini-connected-rebind-handoff", version: 1, operation: "rebind",
        executionDevice: "cpu", brainId, sourceBrainId, storageDirectory: f.input.storageDirectory, sourceCurrentRootSha256: currentSha,
        sourceOriginRootSha256: originSha, filesystemDeviceId: f.input.resources.filesystemDeviceId, hardwareTier: "micro", mainPid: process.pid,
        mainSession: f.registry.inventorySession, requestId: wire.request.requestId, ramEpoch: approved.epoch, workerPid: child.workerPid,
        ramBudgetBytes: approved.selectedBytes, requiredRamBytes: f.input.resources.requiredRamBytes, storagePoolBytes: f.input.resources.sharedStoragePoolBytes,
        requiredStorageBytes: f.input.resources.requiredStorageBytes });
      await expect(publishMiniConnectedRebindHandoff(prepared, next, approved.epoch)).rejects.toThrow(/in use/i);
      ledger(f.registry, db => db.prepare(`DELETE FROM ${TABLE} WHERE request_id=?`).run(wire.request.requestId));
      await expect(publishMiniConnectedRebindHandoff(prepared, wire, approved.epoch)).rejects.toThrow(/already published/i);
      await expect(publishMiniConnectedRebindHandoff(prepared, next, approved.epoch)).rejects.toThrow(/fresh child/i);
      fresh = await localWire(f);
      const retireNext = await publishMiniConnectedRebindHandoff(prepared, fresh.wire(next.request.requestId), approved.epoch);
      retire(); retire();
      expect(readRows()).toMatchObject([{ request_id: next.request.requestId }]);
      retireNext(); expect(readRows()).toEqual([]);
    } finally { await fresh?.close(); await child.close(); }
  });

  it("refuses an ordinary worker, stale epoch, and unavailable storage, without publishing a row", async () => {
    const f = await fixture("allocations"), prepared = await prepareMiniConnectedRebindHandoff(f.registry, f.input);
    const original = await grant(f), ordinary = await localWire(f, "neural");
    try { await expect(publishMiniConnectedRebindHandoff(prepared, ordinary.wire(), original.epoch)).rejects.toThrow(/stage.*worker/i); }
    finally { await ordinary.close(); }
    const smaller = await grant(f, f.input.resources.requiredStorageBytes - 1), child = await localWire(f);
    try {
      await expect(publishMiniConnectedRebindHandoff(prepared, child.wire(), original.epoch)).rejects.toThrow(/grant|epoch/i);
      await expect(publishMiniConnectedRebindHandoff(prepared, child.wire(), smaller.epoch)).rejects.toThrow(/storage.*grant/i);
      expect(ledger(f.registry, db => db.prepare("SELECT 1 FROM sqlite_schema WHERE name=?").get(TABLE))).toBeUndefined();
    } finally { await child.close(); }
  });

  it("refuses substituted source hashes, foreign primary volume, or a preexisting target during preparation", async () => {
    const f = await fixture("prepare-boundaries");
    await expect(prepareMiniConnectedRebindHandoff(f.registry, { ...f.input, sourceOriginRootSha256: currentSha })).rejects.toThrow(/Root/i);
    await expect(prepareMiniConnectedRebindHandoff(f.registry, { ...f.input, resources: { ...f.input.resources, filesystemDeviceId: "999999999999" } }))
      .rejects.toThrow(/volume/i);
    await mkdir(f.input.storageDirectory);
    await expect(prepareMiniConnectedRebindHandoff(f.registry, f.input)).rejects.toThrow(/absent|already exists/i);
    expect(await readdir(f.input.storageDirectory)).toEqual([]);
  });

  it("rejects a changed retained source file after genuine preparation", async () => {
    const f = await fixture("source-drift"), prepared = await prepareMiniConnectedRebindHandoff(f.registry, f.input);
    const approved = await grant(f), child = await localWire(f);
    try {
      const dir = join(f.input.originDirectory, "engine", "mini-connected-sources", "regions", "0", "engine");
      await writeFile(join(dir, "changed.txt"), "not an original retained member", { flag: "wx" });
      await expect(publishMiniConnectedRebindHandoff(prepared, child.wire(), approved.epoch)).rejects.toThrow(/source.*changed/i);
      expect(ledger(f.registry, db => db.prepare("SELECT 1 FROM sqlite_schema WHERE name=?").get(TABLE))).toBeUndefined();
    } finally { await child.close(); }
  });
});
