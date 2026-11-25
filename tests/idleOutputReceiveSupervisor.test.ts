/** Constructor-free transport: fake child pipes, real Supervisor/collector/
 * SQLite leases. No real worker/model/brain or OS-residency claim.
 */
import { EventEmitter } from "node:events";
import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ENGINE_REQUEST_NO_DEADLINE, EngineSupervisor } from "../src/main/engineSupervisor";
import { idleOutputReceiveForecast } from "../src/main/idleOutputReceive";
import { pendingIdleOutputDelivery } from "../src/main/idleOutputDelivery";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { createRuntimeResidencyCollector } from "../src/main/runtimeResidencyCollector";
import { parseManagedMemoryInventory } from "../src/main/managedMemoryInventory";

const mib = 1024 ** 2, gib = 1024 ** 3, roots: string[] = [], cleanup: Array<() => void> = [];
class PipeWorker extends EventEmitter {
  readonly pid = process.pid + 10000; killed = false; exitCode: number | null = null;
  readonly stdout = Object.assign(new EventEmitter(), { setEncoding: vi.fn() });
  readonly stderr = Object.assign(new EventEmitter(), { setEncoding: vi.fn() });
  readonly stdin = { writable: true, write: vi.fn((_line: string, callback?: (error?: Error) => void) => { callback?.(); return true; }) };
  readonly kill = vi.fn(() => { this.killed = true; return true; });
  line(value: unknown) { this.stdout.emit("data", JSON.stringify(value) + "\n"); }
  response(id: string, result: unknown) { this.line({ jsonrpc: "2.0", id, result }); }
}
afterEach(async () => { for (const fn of cleanup.splice(0)) fn(); await Promise.all(roots.splice(0).map(root => rm(root, { recursive: true, force: true }))); });
const hash = (value: string | Buffer) => createHash("sha256").update(value).digest("hex");
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-idle-receive-pipe-")); roots.push(root);
  const registry = new SharedResourceRegistry(join(root, "quota.sqlite3"), () => undefined), db = new DatabaseSync(registry.ledgerPath);
  cleanup.push(() => db.close(), () => registry.close()); registry.selectActiveRuntime("brain", gib, 8 * gib);
  db.exec(`CREATE TABLE leases(token TEXT PRIMARY KEY,owner TEXT NOT NULL,kind TEXT NOT NULL,bytes INTEGER NOT NULL,
    state TEXT NOT NULL,pid INTEGER NOT NULL,session TEXT NOT NULL,committed INTEGER,identity TEXT,path TEXT)`);
  const worker = new PipeWorker(), supervisor = new EngineSupervisor({ appPath: root });
  (supervisor as unknown as { superviseChild(child: ChildProcessWithoutNullStreams): void }).superviseChild(worker as unknown as ChildProcessWithoutNullStreams);
  cleanup.push(() => { worker.exitCode = 0; worker.emit("close", 0, null); });
  const collect = createRuntimeResidencyCollector({ owners: () => [{ brainId: "brain", processIds: [worker.pid] }],
    familyProcessIds: () => [process.pid, worker.pid], revision: () => 1,
    read: async ids => parseManagedMemoryInventory({ format: "omni-managed-memory-inventory", version: 1, rootPid: process.pid,
      rows: [{ pid: process.pid, parentPid: 0, rssBytes: 64 * mib, birthToken: "darwin:1700000000:0" },
        { pid: worker.pid, parentPid: process.pid, rssBytes: 32 * mib, birthToken: "darwin:1700000001:0" }] }, process.pid, ids),
    publishOwnerProcessInventory: value => { registry.publishOwnerProcessInventory(value); } });
  registry.setRuntimeResidencyCollector(collect);
  const admit = vi.fn(async (source, pid, current) => registry.reserveHostReceive("brain", pid, source.bodyBytes,
    idleOutputReceiveForecast(source.bodyBytes), async () => ({ residency: await collect(), ownerMaximumBytes: 8 * gib,
      freeBytes: 32 * gib, heapAvailableBytes: 8 * gib }), current));
  supervisor.setIdleOutputReceiveAdmission(admit);
  return { root, registry, db, worker, supervisor, admit };
}
function source(text = " exact𐐀€\n") {
  const original = Buffer.from(`{"brainId":"brain","text":${JSON.stringify(text)}}`), delivery = {
    format: "omni-idle-speech-result-delivery" as const, version: 1 as const, brainId: "brain", originalRequestId: "idle-flight",
    jobId: "a".repeat(32), resultSha256: hash(original) };
  const tail = JSON.stringify({ brainId: delivery.brainId, format: delivery.format, jobId: delivery.jobId,
    originalRequestId: delivery.originalRequestId, resultSha256: delivery.resultSha256, version: 1 });
  const body = Buffer.concat([original.subarray(0, -1), Buffer.from(`,"idleDelivery":${tail}}`)]);
  return { body, delivery, begin: { format: "omni-idle-output-receive", version: 1, phase: "begin", requestId: "idle-flight",
    delivery, bodyBytes: body.length, bodyRawSha256: hash(body) } };
}
function frame(worker: PipeWorker, params: unknown) { worker.line({ jsonrpc: "2.0", method: "idle_output_receive", params }); }
function started(worker: PipeWorker) { worker.line({ jsonrpc: "2.0", method: "event", params: { type: "idle-speech-start", brainId: "brain",
  streamId: "a".repeat(32), data: { requestId: "idle-flight", jobId: "a".repeat(32), promptFree: true } } }); }
async function ready(f: Awaited<ReturnType<typeof fixture>>, begin: ReturnType<typeof source>["begin"]) {
  const previous = f.worker.stdin.write.mock.calls.length;
  frame(f.worker, begin);
  await vi.waitFor(() => expect(f.worker.stdin.write).toHaveBeenCalledTimes(previous + 1));
  const control = JSON.parse(f.worker.stdin.write.mock.calls[previous]![0]) as { id: string; method: string; params: { receiveId: string; status: string } };
  expect(control.method).toBe("idle_output_receive_control");
  f.worker.response(control.id, { format: "omni-idle-output-receive-control-ack", version: 1, requestId: begin.requestId,
    receiveId: control.params.receiveId, status: "requested" });
  return control;
}
function transfer(worker: PipeWorker, value: ReturnType<typeof source>, requestId: string, receiveId: string) {
  for (let offset = 0; offset < value.body.length; offset += 32768) frame(worker, { format: "omni-idle-output-receive", version: 1,
    phase: "chunk", requestId, receiveId, offset, dataBase64: value.body.subarray(offset, offset + 32768).toString("base64") });
  frame(worker, { format: "omni-idle-output-receive", version: 1, phase: "end", requestId, receiveId,
    bodyBytes: value.body.length, bodyRawSha256: value.begin.bodyRawSha256 });
}

describe("exact admitted Supervisor idle output", () => {
  it("keeps an admitted receive alive when the ready ACK waits behind a long body write", async () => {
    const f = await fixture(), value = source();
    let settled = false;
    const pending = f.supervisor.request("idle_cycle", { brainId: "brain" }, ENGINE_REQUEST_NO_DEADLINE, undefined, "background",
      { requestId: "idle-flight", brainId: "brain", owner: "idle", label: "inert delayed wire acknowledgement" })
      .then(result => { settled = true; return result; }, error => { settled = true; throw error; });
    await vi.waitFor(() => expect(f.worker.stdin.write).toHaveBeenCalledOnce()); started(f.worker);
    frame(f.worker, value.begin);
    await vi.waitFor(() => expect(f.worker.stdin.write).toHaveBeenCalledTimes(2));
    const control = JSON.parse(f.worker.stdin.write.mock.calls[1]![0]) as { id: string; params: { receiveId: string } };
    vi.useFakeTimers();
    try {
      await vi.advanceTimersByTimeAsync(60_001);
      expect(settled).toBe(false); expect(f.worker.kill).not.toHaveBeenCalled();
    } finally { vi.useRealTimers(); }
    transfer(f.worker, value, "idle-flight", control.params.receiveId);
    expect(await pending).toMatchObject({ text: " exact𐐀€\n" });
    // The control thread can acquire stdout only after the atomic body frames.
    f.worker.response(control.id, { format: "omni-idle-output-receive-control-ack", version: 1,
      requestId: "idle-flight", receiveId: control.params.receiveId, status: "requested" });
    await f.supervisor.endIdleOutputReceive(value.delivery);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("receives >32MiB through ordinary bounded lines only after actual admission, preserving the exact RPC/body", async () => {
    const f = await fixture(), text = "x".repeat(32 * mib + 1) + "𐐀€", value = source(text);
    const pending = f.supervisor.request<{ text: string }>("idle_cycle", { brainId: "brain" }, ENGINE_REQUEST_NO_DEADLINE,
      undefined, "background", { requestId: "idle-flight", brainId: "brain", owner: "idle", label: "inert output pipe" });
    await vi.waitFor(() => expect(f.worker.stdin.write).toHaveBeenCalledOnce()); started(f.worker);
    const control = await ready(f, value.begin); expect(control.params.status).toBe("ready");
    transfer(f.worker, value, "idle-flight", control.params.receiveId);
    expect((await pending).text).toBe(text); expect(f.worker.kill).not.toHaveBeenCalled();
    expect(f.db.prepare("SELECT SUM(bytes) AS n FROM leases").get()!.n).toBe(idleOutputReceiveForecast(value.body.length));
    await f.supervisor.endIdleOutputReceive(value.delivery);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("ignores a foreign job prelude without granting memory and accepts only the exact retained retry RPC target", async () => {
    const f = await fixture(), value = source();
    const pending = f.supervisor.requestIdleOutputDelivery(value.delivery, f.root, new AbortController().signal);
    await vi.waitFor(() => expect(f.worker.stdin.write).toHaveBeenCalledOnce());
    const request = JSON.parse(f.worker.stdin.write.mock.calls[0]![0]) as { id: string };
    frame(f.worker, { ...value.begin, requestId: request.id, delivery: { ...value.delivery, jobId: "b".repeat(32) } });
    expect(f.admit).not.toHaveBeenCalled(); expect(f.worker.stdin.write).toHaveBeenCalledOnce();
    const begin = { ...value.begin, requestId: request.id }, control = await ready(f, begin);
    transfer(f.worker, value, request.id, control.params.receiveId);
    expect(await pending).toMatchObject({ text: " exact𐐀€\n", idleDelivery: value.delivery });
    await f.supervisor.endIdleOutputReceive(value.delivery); expect(f.worker.kill).not.toHaveBeenCalled();
  });

  it("denies an unadmitted body with a recoverable exact result target and never kills/reloads the warm worker", async () => {
    const f = await fixture(), value = source(); f.admit.mockRejectedValueOnce(new Error("actual RAM not available"));
    const pending = f.supervisor.request("idle_cycle", { brainId: "brain" }, ENGINE_REQUEST_NO_DEADLINE, undefined, "background",
      { requestId: "idle-flight", brainId: "brain", owner: "idle", label: "inert denied output" }).catch(error => error);
    await vi.waitFor(() => expect(f.worker.stdin.write).toHaveBeenCalledOnce()); started(f.worker);
    const control = await ready(f, value.begin); expect(control.params.status).toBe("denied");
    expect(pendingIdleOutputDelivery(await pending, "brain")).toEqual(value.delivery);
    expect(f.worker.kill).not.toHaveBeenCalled(); expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("never overwrites an earlier receive holder and admits retry only after its failed copy phase retires", async () => {
    const f = await fixture(), value = source();
    const initial = f.supervisor.request("idle_cycle", { brainId: "brain" }, ENGINE_REQUEST_NO_DEADLINE, undefined, "background",
      { requestId: "idle-flight", brainId: "brain", owner: "idle", label: "inert failed projection" });
    await vi.waitFor(() => expect(f.worker.stdin.write).toHaveBeenCalledOnce()); started(f.worker);
    const first = await ready(f, value.begin); transfer(f.worker, value, "idle-flight", first.params.receiveId); await initial;
    const denied = f.supervisor.requestIdleOutputDelivery(value.delivery, f.root, new AbortController().signal).catch(error => error);
    await vi.waitFor(() => expect(f.worker.stdin.write).toHaveBeenCalledTimes(3));
    const secondRequest = JSON.parse(f.worker.stdin.write.mock.calls[2]![0]) as { id: string };
    const second = await ready(f, { ...value.begin, requestId: secondRequest.id });
    expect(second.params.status).toBe("denied"); expect(pendingIdleOutputDelivery(await denied, "brain")).toEqual(value.delivery);
    expect(f.admit).toHaveBeenCalledTimes(1);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(1);
    expect(await f.supervisor.retireFailedIdleOutputReceive(value.delivery)).toBe(true);
    expect(await f.supervisor.retireFailedIdleOutputReceive(value.delivery)).toBe(false);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
    const retry = f.supervisor.requestIdleOutputDelivery(value.delivery, f.root, new AbortController().signal);
    await vi.waitFor(() => expect(f.worker.stdin.write).toHaveBeenCalledTimes(5));
    const request = JSON.parse(f.worker.stdin.write.mock.calls[4]![0]) as { id: string }, third = await ready(f, { ...value.begin, requestId: request.id });
    transfer(f.worker, value, request.id, third.params.receiveId);
    expect(await retry).toMatchObject({ idleDelivery: value.delivery }); expect(f.admit).toHaveBeenCalledTimes(2);
    await f.supervisor.endIdleOutputReceive(value.delivery); expect(f.worker.kill).not.toHaveBeenCalled();
  });
});
