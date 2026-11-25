/** Real SQLite escrow + actual collector/receiver methods over injected process
 * inventories. No worker/brain constructor or claimed OS/runtime qualification.
 */
import { constants as bufferConstants } from "node:buffer";
import { createHash } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, describe, expect, it } from "vitest";
import { AdmittedIdleOutputReceive, checkedIdleOutputReceiveBegin, idleOutputReceiveForecast } from "../src/main/idleOutputReceive";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { createRuntimeResidencyCollector } from "../src/main/runtimeResidencyCollector";
import { parseManagedMemoryInventory } from "../src/main/managedMemoryInventory";

const roots: string[] = [], close: Array<() => void> = [];
const mib = 1024 ** 2, gib = 1024 ** 3, workerPid = process.pid + 10000;
const sha = (value: Buffer | string): string => createHash("sha256").update(value).digest("hex");
afterEach(async () => { for (const fn of close.splice(0)) fn(); await Promise.all(roots.splice(0).map(root => rm(root, { recursive: true, force: true }))); });

async function fixture(ceiling = 8 * gib) {
  const root = await mkdtemp(join(tmpdir(), "omni-idle-receive-")); roots.push(root);
  const registry = new SharedResourceRegistry(join(root, "quota.sqlite3"), () => undefined), db = new DatabaseSync(registry.ledgerPath);
  close.push(() => db.close(), () => registry.close());
  registry.selectActiveRuntime("brain", gib, ceiling);
  db.exec(`CREATE TABLE leases(token TEXT PRIMARY KEY,owner TEXT NOT NULL,kind TEXT NOT NULL,bytes INTEGER NOT NULL,
    state TEXT NOT NULL,pid INTEGER NOT NULL,session TEXT NOT NULL,committed INTEGER,identity TEXT,path TEXT)`);
  const state = { mainBytes: 64 * mib, workerBytes: 32 * mib, duringRead: () => undefined };
  const collect = createRuntimeResidencyCollector({ owners: () => [{ brainId: "brain", processIds: [workerPid] }],
    familyProcessIds: () => [process.pid, workerPid], revision: () => 1,
    read: async ids => {
      state.duringRead();
      return parseManagedMemoryInventory({ format: "omni-managed-memory-inventory", version: 1, rootPid: process.pid, rows: [
        { pid: process.pid, parentPid: 0, rssBytes: state.mainBytes, birthToken: "darwin:1700000000:0" },
        { pid: workerPid, parentPid: process.pid, rssBytes: state.workerBytes, birthToken: "darwin:1700000001:0" },
      ] }, process.pid, ids);
    }, publishOwnerProcessInventory: frame => { registry.publishOwnerProcessInventory(frame); } });
  registry.setRuntimeResidencyCollector(collect);
  const measure = async () => ({ residency: await collect(), ownerMaximumBytes: ceiling, freeBytes: 32 * gib, heapAvailableBytes: 8 * gib });
  const reserve = (bytes: number, forecast = idleOutputReceiveForecast(bytes), current = () => undefined) =>
    registry.reserveHostReceive("brain", workerPid, bytes, forecast, measure, current);
  return { registry, db, state, collect, measure, reserve };
}

function body(text = " \n𐐀€ exact\t") {
  // Deliberate Python float lexeme: Node reserialization would change 1.0.
  const original = Buffer.from(`{"brainId":"brain","number":1.0,"text":${JSON.stringify(text)}}`, "utf8");
  const delivery = { format: "omni-idle-speech-result-delivery" as const, version: 1 as const, brainId: "brain",
    originalRequestId: "original-idle-rpc", jobId: "a".repeat(32), resultSha256: sha(original) };
  const canonicalTarget = JSON.stringify({ brainId: delivery.brainId, format: delivery.format, jobId: delivery.jobId,
    originalRequestId: delivery.originalRequestId, resultSha256: delivery.resultSha256, version: 1 });
  const bytes = Buffer.concat([original.subarray(0, -1), Buffer.from(`,"idleDelivery":${canonicalTarget}}`)]);
  return { delivery, bytes, begin: checkedIdleOutputReceiveBegin({ format: "omni-idle-output-receive", version: 1, phase: "begin",
    requestId: delivery.originalRequestId, delivery, bodyBytes: bytes.length, bodyRawSha256: sha(bytes) }) };
}
function frames(source: ReturnType<typeof body>, receiveId: string, consume: (value: unknown) => unknown): unknown {
  for (let offset = 0; offset < source.bytes.length; offset += 32768) consume({ format: "omni-idle-output-receive", version: 1,
    phase: "chunk", requestId: source.begin.requestId, receiveId, offset, dataBase64: source.bytes.subarray(offset, offset + 32768).toString("base64") });
  return consume({ format: "omni-idle-output-receive", version: 1, phase: "end", requestId: source.begin.requestId,
    receiveId, bodyBytes: source.bytes.length, bodyRawSha256: source.begin.bodyRawSha256 });
}

describe("actual idle-response receive escrow", () => {
  it("receives beyond the unrelated 32MiB line guard through bounded frames under a real pending lease", async () => {
    const f = await fixture(), text = "x".repeat(32 * mib + 17) + "𐐀€", source = body(text), receiveId = "b".repeat(32);
    const lease = await f.reserve(source.bytes.length), receiver = new AdmittedIdleOutputReceive(source.begin, receiveId, lease, () => undefined);
    const result = frames(source, receiveId, value => receiver.consume(value)) as { complete: boolean; result: { text: string; number: number } };
    expect(result.complete).toBe(true); expect(result.result.text).toBe(text); expect(result.result.number).toBe(1);
    expect(f.db.prepare("SELECT state,bytes,pid FROM leases").all()).toEqual([{ state: "pending", bytes: idleOutputReceiveForecast(source.bytes.length), pid: process.pid }]);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM managed_process_inventory WHERE pid=?").get(process.pid)!.n).toBe(0);
    let observed = false;
    f.state.duringRead = () => {
      const rows = f.db.prepare("SELECT state,bytes FROM leases ORDER BY state").all();
      expect(rows).toEqual([{ state: "allocated", bytes: source.bytes.length },
        { state: "pending", bytes: idleOutputReceiveForecast(source.bytes.length) - source.bytes.length }]);
      observed = true;
    };
    await receiver.endAllocationPhase(); expect(observed).toBe(true);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("refuses platform overflow before allocation and rejects source/offset/hash changes without a completed result", async () => {
    expect(() => idleOutputReceiveForecast(bufferConstants.MAX_STRING_LENGTH + 1)).toThrow(/retained.*platform/);
    const f = await fixture(), source = body(), receiveId = "b".repeat(32), lease = await f.reserve(source.bytes.length);
    const receiver = new AdmittedIdleOutputReceive(source.begin, receiveId, lease, () => undefined);
    expect(() => receiver.consume({ format: "omni-idle-output-receive", version: 1, phase: "chunk", requestId: source.begin.requestId,
      receiveId, offset: 1, dataBase64: source.bytes.toString("base64") })).toThrow(/contiguous/);
    const changed = { ...source, bytes: Buffer.from(source.bytes) }; changed.bytes[10] = changed.bytes[10]! ^ 1;
    expect(() => frames(changed, receiveId, value => receiver.consume(value))).toThrow(/body\/hash/);
    receiver.fail(); await receiver.endAllocationPhase();
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("uses current owner/global native escrow atomically instead of another independent allowance", async () => {
    const f = await fixture(240 * mib);
    const first = await f.reserve(1024, 80 * mib);
    await expect(f.reserve(1024, 80 * mib)).rejects.toThrow(/selected app RAM/);
    expect(f.db.prepare("SELECT SUM(bytes) AS n FROM leases").get()!.n).toBe(80 * mib);
    await first.endAllocationPhase(); await f.registry.retryHostReceiveRetirements();
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("refuses serialized or changed collector proof and stale actual owner epochs", async () => {
    const f = await fixture(), observation = await f.measure();
    await expect(f.registry.reserveHostReceive("brain", workerPid, 1024, 4096, async () => ({ ...observation,
      residency: { ...observation.residency } }), () => undefined)).rejects.toThrow(/actual unchanged Main-inclusive/);
    const lease = await f.reserve(1024, 4096);
    f.registry.selectActiveRuntime("brain", gib, 8 * gib);
    expect(() => lease.bindBacking(Buffer.allocUnsafeSlow(1024))).toThrow(/epoch/);
    await lease.endAllocationPhase();
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("retains an uncertain split ACK and retires the same actual/forecast tokens on finite retry", async () => {
    const f = await fixture(), lease = await f.reserve(1024, 4096);
    lease.bindBacking(Buffer.allocUnsafeSlow(1024));
    const owner = f.registry as unknown as { transaction<T>(work: () => T): T };
    const transaction = owner.transaction.bind(owner); let failed = false;
    owner.transaction = work => {
      const result = transaction(work);
      if (!failed && f.db.prepare("SELECT 1 FROM leases WHERE state='allocated'").get()) { failed = true; throw new Error("lost actual split ACK"); }
      return result;
    };
    await expect(lease.endAllocationPhase()).rejects.toThrow(/lost actual split ACK/);
    expect(f.db.prepare("SELECT state,bytes FROM leases ORDER BY state").all()).toEqual([{ state: "allocated", bytes: 1024 }, { state: "pending", bytes: 3072 }]);
    owner.transaction = transaction;
    await f.registry.retryHostReceiveRetirements();
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("retains an uncertain initial reservation ACK without authorizing any payload allocation", async () => {
    const f = await fixture(), owner = f.registry as unknown as { transaction<T>(work: () => T): T };
    const transaction = owner.transaction.bind(owner); let failed = false;
    owner.transaction = work => {
      const result = transaction(work);
      if (!failed && f.db.prepare("SELECT 1 FROM leases WHERE session LIKE 'main-receive:%'").get()) {
        failed = true; throw new Error("lost initial receive reservation ACK");
      }
      return result;
    };
    const error = await f.reserve(1024, 4096).catch(cause => cause);
    expect(error).toMatchObject({ message: "lost initial receive reservation ACK", recoverable: true, retirementOwner: expect.any(Object) });
    expect(f.db.prepare("SELECT state,bytes FROM leases").all()).toEqual([{ state: "pending", bytes: 4096 }]);
    owner.transaction = transaction;
    await f.registry.retryHostReceiveRetirements();
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("does not retire actual Main storage or the expired forecast from a worker-only/unissued sample", async () => {
    const f = await fixture(), lease = await f.reserve(1024, 4096); lease.bindBacking(Buffer.allocUnsafeSlow(1024));
    f.registry.setRuntimeResidencyCollector(async () => ({ sampledAtMs: Date.now(), verified: true,
      familyResidentBytes: f.state.workerBytes, ownerResidentBytes: { brain: f.state.workerBytes } }));
    await expect(lease.endAllocationPhase()).rejects.toThrow(/actual unchanged Main-inclusive/);
    expect(f.db.prepare("SELECT state,bytes FROM leases ORDER BY state").all()).toEqual([{ state: "allocated", bytes: 1024 }, { state: "pending", bytes: 3072 }]);
    f.registry.setRuntimeResidencyCollector(f.collect);
    await f.registry.retryHostReceiveRetirements();
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("pins prelude/target before admission callbacks and rejects a different issued backing before allocation", async () => {
    const f = await fixture(), value = body(), lease = await f.reserve(value.bytes.length);
    expect(Object.isFrozen(value.begin)).toBe(true); expect(Object.isFrozen(value.begin.delivery)).toBe(true);
    expect(Reflect.set(value.begin, "bodyBytes", 128 * mib)).toBe(false);
    expect(Reflect.set(value.begin.delivery, "jobId", "b".repeat(32))).toBe(false);
    const other = checkedIdleOutputReceiveBegin({ ...value.begin, bodyBytes: value.bytes.length + 1 });
    expect(() => new AdmittedIdleOutputReceive(other, "b".repeat(32), lease, () => undefined)).toThrow(/actual admitted backing size/);
    await lease.endAllocationPhase();
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });
});
