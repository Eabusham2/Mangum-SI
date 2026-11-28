import { execFile, spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { once } from "node:events";
import { chmod, copyFile, cp, mkdir, mkdtemp, readFile, rename, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { EngineSupervisor } from "../src/main/engineSupervisor";
import { decodeMiniConnectedLoadDescriptor, prepareMiniConnectedLoadHandoff, publishMiniConnectedLoadHandoff,
  requireMiniConnectedLoadHandoffCurrent, type MiniConnectedLoadRequest } from "../src/main/miniConnectedLoadHandoff";
import { planSavedMiniConnectedRuntime, type MiniConnectedRccMeasurementTarget } from "../src/main/miniConnectedRuntimePlan";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { sqliteFilename } from "../src/main/sqliteFilename";

const python = process.env.OMNI_MINI_RCC_PYTHON;
const brainId = "saved-connected-mini", GiB = 1024 ** 3;
const measure = async ({ filesystemDeviceId }: MiniConnectedRccMeasurementTarget) => ({ filesystemDeviceId,
  resources: { totalMemoryBytes: 16 * GiB, availableMemoryBytes: 14 * GiB, diskTotalBytes: 128 * GiB, diskFreeBytes: 80 * GiB },
  benchmark: { measuredAt: new Date(0).toISOString(), sampleBytes: 16 * 1024 ** 2,
    storageBytesPerSecond: 512 * 1024 ** 2, memoryBytesPerSecond: 16 * GiB, cacheHit: true, volumeId: filesystemDeviceId }
});

describe.skipIf(!python)("Main private format-9 Load handoff", () => {
  let root: string, repository: BrainRepository;
  let plan: Awaited<ReturnType<typeof planSavedMiniConnectedRuntime>>;
  let request: { requestId: string; brainId: string; storageDirectory: string };
  const registries: SharedResourceRegistry[] = [];
  beforeAll(async () => {
    root = await mkdtemp(join(tmpdir(), "mini-connected-load-handoff-"));
    await promisify(execFile)(python!, ["-B", "tests/fixtures/miniConnectedRuntimePlanBridge.py", root], {
      cwd: process.cwd(), env: { ...process.env, PYTHONPATH: [process.cwd(), join(process.cwd(), "engine"), process.env.PYTHONPATH].filter(Boolean).join(delimiter),
        OMP_NUM_THREADS: "1", OPENBLAS_NUM_THREADS: "1" }, timeout: 50_000
    });
    repository = new BrainRepository(root);
    plan = await planSavedMiniConnectedRuntime(repository.brainDirectory(brainId), brainId, {}, measure);
    request = { requestId: "main-mini-load-1", brainId, storageDirectory: plan.storageDirectory };
  }, 60_000);

  afterAll(async () => {
    for (const registry of registries.reverse()) registry.close();
    if (root) await rm(root, { recursive: true, force: true });
  });

  function registry(name: string) {
    const value = new SharedResourceRegistry(join(root, "trusted-grant-test", `${name}.sqlite3`));
    registries.push(value);
    value.setRuntimeResidencyCollector(async () => ({ verified: true, sampledAtMs: Date.now(), familyResidentBytes: 0, ownerResidentBytes: {} }));
    return value;
  }
  function grant(value: SharedResourceRegistry, pool = plan.rcc.resources.sharedStoragePoolBytes, budget = plan.rcc.resources.systemRamBudgetBytes) {
    return value.admitRuntime(brainId, pool, budget, { mode: plan.rcc.resources.systemRamMode,
      physicalCeilingBytes: plan.rcc.resources.safeRamPoolBytes, availableRamBytes: plan.rcc.resources.availableSafeRamBytes,
      minimumAdditionalBytes: 0, minimumBudgetBytes: budget });
  }

  function withLedger<T>(authority: SharedResourceRegistry, read: (database: DatabaseSync) => T): T {
    const database = new DatabaseSync(sqliteFilename(authority.ledgerPath));
    try { return read(database); } finally { database.close(); }
  }

  async function boundWorker(authority: SharedResourceRegistry) {
    // Real local child and Supervisor pending-request registration. The child
    // does no neural work; the test inspects producer custody before consumption.
    const child = spawn(process.execPath, ["-e", "process.stdin.resume()"], { stdio: "pipe" });
    await once(child, "spawn");
    const workerPid = child.pid!;
    const supervisor = new EngineSupervisor({ appPath: root, sharedResourceLedgerPath: authority.ledgerPath,
      memoryOwnerMode: "brain-worker-family", memoryOwnerBrainId: brainId, memoryOwnerSession: authority.inventorySession });
    type Pending = { child: ChildProcessWithoutNullStreams; method: string; brainId: string; cleanup(): void; resolve(value: unknown): void };
    const transport = supervisor as unknown as { child: ChildProcessWithoutNullStreams; pending: Map<string, Pending>;
      rawRequest(method: string, params: Record<string, unknown>, timeout: number): Promise<unknown> };
    transport.child = child;
    authority.publishOwnerProcessInventory({ rootPid: process.pid, rootBirthToken: "darwin:1:0", sampledAtMs: Date.now(),
      collectionSequence: 1, owners: [{ brainId, processes: [{ pid: workerPid, birthToken: "darwin:2:0" }] }] });
    const replies: Promise<unknown>[] = [];
    const wire = () => {
      const prior = new Set(transport.pending.keys());
      replies.push(transport.rawRequest("load", { brainId, storagePath: plan.storageDirectory }, 0));
      const [requestId, pending] = [...transport.pending].find(([id]) => !prior.has(id))!;
      const request = Object.freeze({ requestId, brainId, storageDirectory: plan.storageDirectory });
      return { request, workerPid, supervisor, requireCurrentBoundWire(pid: number, current: MiniConnectedLoadRequest) {
        if (pid !== child.pid || child.exitCode !== null || transport.child !== child || transport.pending.get(requestId) !== pending ||
            pending.child !== child || pending.method !== "load" || pending.brainId !== current.brainId ||
            current.requestId !== requestId || current.storageDirectory !== plan.storageDirectory) throw new Error("Original bound wire was lost.");
      } };
    };
    const close = async () => {
      for (const [id, pending] of transport.pending) { transport.pending.delete(id); pending.cleanup(); pending.resolve(null); }
      await Promise.all(replies);
      if (child.exitCode === null && child.signalCode === null) {
        const exited = once(child, "close"); child.stdin.end(); await exited;
      }
    };
    return { workerPid, wire, close };
  }

  it("prepares inert Load data only from actual reviewed native files and the currently published Main grant", async () => {
    const authority = registry("normal"), approved = await grant(authority);
    const rootFile = join(plan.storageDirectory, "engine", "brain.json"), wire = await readFile(rootFile);
    const handoff = await prepareMiniConnectedLoadHandoff(repository, authority, plan, request);
    const data = await requireMiniConnectedLoadHandoffCurrent(handoff, request);
    expect(handoff.workerAdmissionIssued).toBe(false);
    expect(data).toMatchObject({ ...request, operation: "load", executionDevice: "cpu", selectedRootSha256: plan.selectedRootSha256,
      architectureSha256: plan.architectureSha256, filesystemDeviceId: plan.filesystemDeviceId,
      mainPid: process.pid, mainSession: authority.inventorySession, ramEpoch: approved.epoch,
      ramBudgetBytes: approved.selectedBytes, storagePoolBytes: plan.rcc.resources.sharedStoragePoolBytes,
      pager: { ...plan.pagerFloor, scratchBytes: 0 } });
    expect(decodeMiniConnectedLoadDescriptor(JSON.parse(JSON.stringify(data)))).toEqual(data);
    expect(authority.activeRuntimeEpoch(brainId)).toBe(approved.epoch);
    expect(await readFile(rootFile)).toEqual(wire);
    await expect(requireMiniConnectedLoadHandoffCurrent({ ...handoff }, request)).rejects.toThrow(/original Main handoff/i);
  });

  it("does not turn fit, a copied plan, or another request into an admitted owner", async () => {
    const authority = registry("missing-grant");
    await expect(prepareMiniConnectedLoadHandoff(repository, authority, plan, request)).rejects.toThrow(/current Main.*grant/i);
    await grant(authority);
    await expect(prepareMiniConnectedLoadHandoff(repository, authority, { ...plan }, request)).rejects.toThrow(/original Main review/i);
    const handoff = await prepareMiniConnectedLoadHandoff(repository, authority, plan, request);
    await expect(requireMiniConnectedLoadHandoffCurrent(handoff, { ...request, requestId: "different-load" })).rejects.toThrow(/exact Load request/i);
    const outside = join(root, "unmanaged", brainId);
    await mkdir(join(root, "unmanaged"));
    await cp(plan.storageDirectory, outside, { recursive: true });
    const unrelated = await planSavedMiniConnectedRuntime(outside, brainId, {}, measure);
    await expect(prepareMiniConnectedLoadHandoff(repository, authority, unrelated, { ...request, storageDirectory: unrelated.storageDirectory }))
      .rejects.toThrow(/repository.*storage/i);
  });

  it("rejects a stale epoch and a grant issued from a different Main installation session", async () => {
    const authority = registry("changing-grant");
    await grant(authority);
    const handoff = await prepareMiniConnectedLoadHandoff(repository, authority, plan, request);
    await grant(authority);
    await expect(requireMiniConnectedLoadHandoffCurrent(handoff, request)).rejects.toThrow(/grant changed/i);
    const otherSession = registry("changing-grant");
    await expect(prepareMiniConnectedLoadHandoff(repository, otherSession, plan, request)).rejects.toThrow(/current Main.*grant/i);
  });

  it("refuses foreign active devices and insufficient existing storage or fair-share RAM", async () => {
    const storage = registry("short-storage");
    await grant(storage, 1);
    await expect(prepareMiniConnectedLoadHandoff(repository, storage, plan, request)).rejects.toThrow(/existing.*storage.*grant/i);
    const ram = registry("short-ram");
    await grant(ram, undefined, plan.requiredCurrentRamBytes - 1);
    await expect(prepareMiniConnectedLoadHandoff(repository, ram, plan, request)).rejects.toThrow(/existing.*RAM.*grant/i);
    const device = registry("foreign-device"), selected = await grant(device);
    device.declareActiveRuntimeDevices(selected, [{ deviceId: "gpu:0", executionDevice: "cuda:0", memoryGroupId: "gpu:0", ceilingBytes: 1, sharedWithRam: false }]);
    await expect(prepareMiniConnectedLoadHandoff(repository, device, plan, request)).rejects.toThrow(/CPU-only.*grant/i);
  });

  it("keeps decoding declarative and refuses injected settings or incoherent worker limits", async () => {
    const authority = registry("decode-only");
    await grant(authority);
    const handoff = await prepareMiniConnectedLoadHandoff(repository, authority, plan, request);
    const valid = await requireMiniConnectedLoadHandoffCurrent(handoff, request);
    for (const data of [{ ...valid, config: { nativeConnected: true } }, { ...valid, executionDevice: "cuda:0" },
      { ...valid, pager: { ...valid.pager, scratchBytes: 1 } }, { ...valid, ramBudgetBytes: 1 }]) {
      expect(() => decodeMiniConnectedLoadDescriptor(data)).toThrow();
    }
    await expect(requireMiniConnectedLoadHandoffCurrent(decodeMiniConnectedLoadDescriptor(valid), request)).rejects.toThrow(/original Main handoff/i);
  });

  it("does not switch request ids while the original file witness is being checked", async () => {
    const authority = registry("request-drift");
    await grant(authority);
    const requested = { ...request };
    const preparing = prepareMiniConnectedLoadHandoff(repository, authority, plan, requested);
    requested.requestId = "replaced-during-await";
    const handoff = await preparing;
    expect(handoff.descriptor.requestId).toBe(request.requestId);
    await expect(requireMiniConnectedLoadHandoffCurrent(handoff, requested)).rejects.toThrow(/exact Load request/i);
  });

  it("publishes exactly one original bound wire and retires only its own row after consumption", async () => {
    const authority = registry("private-publication"), admitted = await grant(authority), native = await boundWorker(authority);
    try {
      const firstWire = native.wire(), first = await prepareMiniConnectedLoadHandoff(repository, authority, plan, firstWire.request);
      const secondWire = native.wire(), second = await prepareMiniConnectedLoadHandoff(repository, authority, plan, secondWire.request);
      const rows = () => withLedger(authority, db => db.prepare("SELECT * FROM mini_connected_load_handoffs").all());
      // A genuine worker may take over the owner's usage mirror without
      // changing the Main-owned allocation identity or resource ceilings.
      withLedger(authority, db => db.prepare("UPDATE owners SET pid=?,session=? WHERE owner=?")
        .run(native.workerPid, "worker-usage-mirror", brainId));
      await expect(publishMiniConnectedLoadHandoff({ ...first }, firstWire)).rejects.toThrow(/original Main handoff/i);
      await expect(publishMiniConnectedLoadHandoff(first, { ...firstWire, workerPid: 1 })).rejects.toThrow(/original.*worker/i);
      const retireFirst = await publishMiniConnectedLoadHandoff(first, firstWire);
      expect(rows()).toEqual([{ owner: brainId, main_pid: process.pid, main_session: authority.inventorySession,
        request_id: firstWire.request.requestId, ram_epoch: admitted.epoch, worker_pid: native.workerPid,
        descriptor_json: JSON.stringify(first.descriptor) }]);
      await expect(publishMiniConnectedLoadHandoff(second, secondWire)).rejects.toThrow(/in use/i);
      withLedger(authority, db => db.prepare("DELETE FROM mini_connected_load_handoffs WHERE request_id=?").run(firstWire.request.requestId));
      await expect(publishMiniConnectedLoadHandoff(first, firstWire)).rejects.toThrow(/already published/i);
      const retireSecond = await publishMiniConnectedLoadHandoff(second, secondWire);
      retireFirst();
      expect(rows()).toMatchObject([{ request_id: secondWire.request.requestId }]);
      retireSecond();
      expect(rows()).toEqual([]);
    } finally { await native.close(); }
  });

  it("does not mint a row for a stale allocation or a replaced but byte-equivalent ledger", async () => {
    const authority = registry("stale-publication");
    await grant(authority);
    const native = await boundWorker(authority);
    try {
      const wire = native.wire(), old = await prepareMiniConnectedLoadHandoff(repository, authority, plan, wire.request);
      await grant(authority);
      await expect(publishMiniConnectedLoadHandoff(old, wire)).rejects.toThrow(/grant changed/i);
      const reviewed = await prepareMiniConnectedLoadHandoff(repository, authority, plan, wire.request);
      let abandoned = false;
      const pending = publishMiniConnectedLoadHandoff(reviewed, { ...wire, requireCurrentBoundWire(pid, request) {
        wire.requireCurrentBoundWire(pid, request);
        if (abandoned) throw new Error("Original wire was abandoned during review.");
      } });
      abandoned = true;  // The original raw request fails after the first publisher guard.
      await expect(pending).rejects.toThrow(/abandoned during review/i);
      const original = `${authority.ledgerPath}.original`;
      await rename(authority.ledgerPath, original);
      try {
        await copyFile(original, authority.ledgerPath);
        await chmod(authority.ledgerPath, 0o600);
        await expect(publishMiniConnectedLoadHandoff(reviewed, wire)).rejects.toThrow(/ledger changed/i);
      } finally {
        await rm(authority.ledgerPath, { force: true });
        await rename(original, authority.ledgerPath);
      }
      expect(withLedger(authority, db => db.prepare("SELECT name FROM sqlite_schema WHERE name='mini_connected_load_handoffs'").get()))
        .toBeUndefined();
    } finally { await native.close(); }
  });
});
