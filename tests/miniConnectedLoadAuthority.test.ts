import { execFile, spawn } from "node:child_process";
import { once } from "node:events";
import { appendFile, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { createInterface } from "node:readline";
import { DatabaseSync } from "node:sqlite";
import { promisify } from "node:util";
import { expect, it } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { managedWorkerMemoryEnvironment } from "../src/main/engineSupervisor";
import { managedMemoryInventoryLaunch, readManagedMemoryInventory } from "../src/main/managedMemoryInventory";
import { prepareMiniConnectedLoadHandoff } from "../src/main/miniConnectedLoadHandoff";
import { planSavedMiniConnectedRuntime } from "../src/main/miniConnectedRuntimePlan";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { sqliteFilename } from "../src/main/sqliteFilename";

const python = process.env.OMNI_MINI_RCC_PYTHON;
const brainId = "saved-connected-mini", GiB = 1024 ** 3;

it.skipIf(!python)("consumes only the original one-shot Main descriptor under the actual Worker lease", async () => {
  const root = await mkdtemp(join(tmpdir(), "mini-connected-load-authority-"));
  const registry = new SharedResourceRegistry(join(root, "private-main", "quotas.sqlite3"));
  const db = new DatabaseSync(sqliteFilename(registry.ledgerPath));
  let child: ReturnType<typeof spawn> | undefined;
  let closed: Promise<unknown> | undefined;
  const env = { ...process.env, PYTHONPATH: [process.cwd(), join(process.cwd(), "engine"), process.env.PYTHONPATH].filter(Boolean).join(delimiter),
    OMP_NUM_THREADS: "1", OPENBLAS_NUM_THREADS: "1" };
  try {
    await promisify(execFile)(python!, ["-B", "tests/fixtures/miniConnectedRuntimePlanBridge.py", root], { env, timeout: 40_000 });
    const repository = new BrainRepository(root);
    const plan = await planSavedMiniConnectedRuntime(repository.brainDirectory(brainId), brainId, {}, async target => ({ filesystemDeviceId: target.filesystemDeviceId,
      resources: { totalMemoryBytes: 16 * GiB, availableMemoryBytes: 14 * GiB, diskTotalBytes: 128 * GiB, diskFreeBytes: 80 * GiB },
      benchmark: { measuredAt: new Date(0).toISOString(), sampleBytes: 16 * 1024 ** 2, memoryBytesPerSecond: 16 * GiB,
        storageBytesPerSecond: 512 * 1024 ** 2, cacheHit: true, volumeId: target.filesystemDeviceId } }));
    registry.setRuntimeResidencyCollector(async () => ({ verified: true, sampledAtMs: Date.now(), familyResidentBytes: 0, ownerResidentBytes: {} }));
    await registry.admitRuntime(brainId, plan.rcc.resources.sharedStoragePoolBytes, plan.rcc.resources.systemRamBudgetBytes,
      { mode: plan.rcc.resources.systemRamMode, physicalCeilingBytes: plan.rcc.resources.safeRamPoolBytes,
        availableRamBytes: plan.rcc.resources.availableSafeRamBytes, minimumAdditionalBytes: 0,
        minimumBudgetBytes: plan.rcc.resources.systemRamBudgetBytes });
    const requestId = "main-connected-load-1", storage = plan.storageDirectory;
    const { descriptor } = await prepareMiniConnectedLoadHandoff(repository, registry, plan, { brainId, requestId, storageDirectory: storage });
    const rootFile = join(storage, "engine", "brain.json"), original = await readFile(rootFile);
    const running = spawn(python!, ["-B", "tests/fixtures/miniConnectedLoadAuthorityBridge.py", storage], {
      env: { ...managedWorkerMemoryEnvironment(env, registry.ledgerPath, "brain-worker-family", brainId, registry.inventorySession), OMNI_WORKER_ROLE: "neural" },
      stdio: ["pipe", "pipe", "pipe"]
    });
    child = running; closed = once(running, "close");
    let diagnostics = "";
    running.stderr.on("data", chunk => { diagnostics = (diagnostics + String(chunk)).slice(-16000); });
    const lines = createInterface({ input: running.stdout })[Symbol.asyncIterator]();
    const receive = async () => {
      const result = await lines.next();
      if (result.done) throw new Error(`Native authority fixture closed: ${diagnostics}`);
      return JSON.parse(result.value);
    };
    const pid = running.pid!;
    expect(await receive()).toEqual({ ready: true, workerPid: pid });
    const rc = await readManagedMemoryInventory(managedMemoryInventoryLaunch({ appPath: process.cwd(), pythonCommand: python }), [process.pid, pid]);
    const births = new Map(rc.inventory.rows.map(row => [row.pid, row.birthToken]));
    // Main has prepared its actor; the new Worker can precede the next inventory
    // frame. The live CPU payer still samples its actual operating-system process.
    registry.publishOwnerProcessInventory({ sampledAtMs: Date.now(), collectionSequence: 1, rootPid: process.pid,
      rootBirthToken: births.get(process.pid)!, owners: [{ brainId, processes: [] }] });
    // Explicit test-only stand-in for the Main writer, on the test's fresh ledger.
    db.exec(`CREATE TABLE mini_connected_load_handoffs(owner TEXT NOT NULL, main_pid INTEGER NOT NULL, main_session TEXT NOT NULL,
      request_id TEXT NOT NULL, ram_epoch INTEGER NOT NULL, worker_pid INTEGER NOT NULL, descriptor_json TEXT NOT NULL,
      PRIMARY KEY(owner,main_pid,main_session,request_id))`);
    const stage = (body = descriptor, workerPid = pid, mainSession = descriptor.mainSession, ramEpoch = descriptor.ramEpoch) => {
      db.prepare("DELETE FROM mini_connected_load_handoffs").run();
      db.prepare("INSERT INTO mini_connected_load_handoffs VALUES(?,?,?,?,?,?,?)")
        .run(brainId, process.pid, mainSession, requestId, ramEpoch, workerPid, JSON.stringify(body));
    };
    const tryLoad = async (id = requestId, params = {}) => {
      running.stdin.write(JSON.stringify({ requestId: id, params }) + "\n");
      return receive();
    };
    const stored = () => db.prepare("SELECT COUNT(*) AS count FROM mini_connected_load_handoffs").get()!.count;

    expect(await tryLoad(requestId, { privateMiniConnectedLoad: descriptor })).toMatchObject({ ok: false }); // RPC-shaped JSON is no grant.
    expect(await tryLoad()).toMatchObject({ ok: false, message: expect.stringMatching(/one-shot.*handoff/i) });
    stage(descriptor, pid + 1);
    expect(await tryLoad()).toMatchObject({ ok: false, message: expect.stringMatching(/one-shot.*handoff/i) });
    expect(stored()).toBe(1);
    stage(descriptor, pid, "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa");
    expect(await tryLoad()).toMatchObject({ ok: false, message: expect.stringMatching(/one-shot.*handoff/i) });
    stage();
    expect(await tryLoad("another-load")).toMatchObject({ ok: false, message: expect.stringMatching(/one-shot.*handoff/i) });
    expect(await tryLoad(requestId, { config: { device: "mps" } })).toMatchObject({ ok: false, message: expect.stringMatching(/RPC-supplied.*config/i) });
    expect(stored()).toBe(1);
    await appendFile(rootFile, "\n");
    expect(await tryLoad()).toMatchObject({ ok: false, message: expect.stringMatching(/selected.*Root/i) });
    expect(stored()).toBe(1);
    await writeFile(rootFile, original);
    stage({ ...descriptor, pager: { ...descriptor.pager, scratchBytes: 1 } as never });
    expect(await tryLoad()).toMatchObject({ ok: false, message: expect.stringMatching(/CPU.*pager/i) });
    stage({ ...descriptor, storagePoolBytes: descriptor.storagePoolBytes - 1 });
    expect(await tryLoad()).toMatchObject({ ok: false, message: expect.stringMatching(/current.*resource grant/i) });
    stage({ ...descriptor, ramEpoch: descriptor.ramEpoch + 1 }, pid, descriptor.mainSession, descriptor.ramEpoch + 1);
    expect(await tryLoad()).toMatchObject({ ok: false, message: expect.stringMatching(/current.*resource grant/i) });
    expect(stored()).toBe(1);
    stage();
    expect(await tryLoad()).toMatchObject({ ok: true, poolBytes: descriptor.storagePoolBytes,
      connected: { selectedRootSha256: descriptor.selectedRootSha256, architectureSha256: descriptor.architectureSha256, executionDevice: "cpu" } });
    expect(stored()).toBe(0);
    expect(await tryLoad()).toMatchObject({ ok: false, message: expect.stringMatching(/one-shot.*handoff/i) });
    expect(await readFile(rootFile)).toEqual(original);
  } finally {
    child?.stdin?.end();
    if (child && closed) await closed;
    db.close(); registry.close();
    await rm(root, { recursive: true, force: true });
  }
}, 90_000);
