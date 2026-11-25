/** Actual Main expectation/Supervisor/SQLite proof; fake process pipes and
 * synthetic turn/pressure data. No Worker/brain creation or inference claim.
 */
import { EventEmitter } from "node:events";
import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { afterEach, describe, expect, it, vi, type Mock } from "vitest";
import { EngineSupervisor, ENGINE_REQUEST_NO_DEADLINE, EngineRequestError, type ChatOutputReceiveAdmission } from "../src/main/engineSupervisor";
import { EngineSupervisorPool } from "../src/main/engineSupervisorPool";
import { checkedChatOutputResume } from "../src/shared/chatOutputResume";
import { chatReceiveFixture, transferChatFrames } from "./fixtures/chatOutputReceive";

class PipeWorker extends EventEmitter {
  readonly pid = process.pid + 10000; killed = false; exitCode: number | null = null;
  readonly stdout = Object.assign(new EventEmitter(), { setEncoding: vi.fn() });
  readonly stderr = Object.assign(new EventEmitter(), { setEncoding: vi.fn() });
  readonly stdin = { writable: true, write: vi.fn((_line: string, callback?: (error?: Error) => void) => { callback?.(); return true; }) };
  readonly kill = vi.fn(() => { this.killed = true; return true; });
  line(value: unknown) { this.stdout.emit("data", JSON.stringify(value) + "\n"); }
  error(id: string, data: unknown) { this.line({ jsonrpc: "2.0", id, error: { code: -32021, message: "original output pressure", data } }); }
  response(id: string, result: unknown) { this.line({ jsonrpc: "2.0", id, result }); }
}
type Fixture = { worker: PipeWorker; source: Awaited<ReturnType<typeof chatReceiveFixture>>;
  supervisor: EngineSupervisor; admit: Mock<ChatOutputReceiveAdmission> };
const fixtures: Fixture[] = [];
afterEach(async () => {
  vi.useRealTimers();
  for (const f of fixtures.splice(0)) { await f.source.close(); f.worker.exitCode = 0; f.worker.emit("close", 0, null); }
});
async function fixture(): Promise<Fixture> {
  const worker = new PipeWorker(), source = await chatReceiveFixture({ child: worker as unknown as ChildProcessWithoutNullStreams, bind: false });
  const supervisor = new EngineSupervisor({ appPath: source.root });
  (supervisor as unknown as { superviseChild(child: ChildProcessWithoutNullStreams): void }).superviseChild(worker as unknown as ChildProcessWithoutNullStreams);
  const admit = vi.fn(async (begin, _pid, current) => source.reserve(begin.bodyBytes, current)); supervisor.setChatOutputReceiveAdmission(admit);
  const f = { worker, source, supervisor, admit }; fixtures.push(f); return f;
}
function pressure(f: Fixture, rawId: string, stage: 1 | 2 = 1) {
  return { ...(stage === 1 ? { chatFinalizationPending: true, committed: false } :
    { chatOutputSourcePending: true, stage: "result-materialization" }), recoverable: true, sourcePreserved: true,
    neuralWorkRepeated: false, brainId: "brain", originalRequestId: rawId, originalMethod: "chat", turnId: "logical-turn",
    inputSha256: f.source.owner.inputSha256, executionId: null, resumeId: "d".repeat(32) };
}
async function original(f: Fixture, expected = true) {
  const result = f.supervisor.request("chat", { brainId: "brain", streamId: "logical-turn" }, ENGINE_REQUEST_NO_DEADLINE, undefined,
    "foreground", { requestId: "actual-main-activity", owner: "chat", label: "inert retained output", brainId: "brain", turnId: "logical-turn",
      ...(expected ? { chatOutputReceive: f.source.expectation } : {}) }).catch(error => error);
  await vi.waitFor(() => expect(f.worker.stdin.write).toHaveBeenCalledOnce());
  const raw = JSON.parse(f.worker.stdin.write.mock.calls[0]![0]) as { id: string };
  return { raw, result };
}
async function dispatchedResume(f: Fixture, signal = new AbortController().signal) {
  const previous = f.worker.stdin.write.mock.calls.length;
  const result = f.supervisor.requestChatOutputResume(f.source.expectation, signal).catch(error => error);
  await vi.waitFor(() => expect(f.worker.stdin.write).toHaveBeenCalledTimes(previous + 1));
  const raw = JSON.parse(f.worker.stdin.write.mock.calls[previous]![0]) as { id: string; method: string; params: Record<string, unknown> };
  return { raw, result };
}

describe("actual retained chat-output resume routing", () => {
  it("records only exact correlated Stage1/2 identities and never turns pause fields into a delivery grant", async () => {
    const f = await fixture(); f.source.expectation.bindRequest("actual-raw-rpc", "chat", f.worker as unknown as ChildProcessWithoutNullStreams);
    const params = checkedChatOutputResume({ format: "omni-chat-output-resume", version: 1, storagePath: f.source.brainDirectory,
      brainId: "brain", originalRequestId: "actual-raw-rpc", originalMethod: "chat", turnId: "logical-turn",
      inputSha256: f.source.owner.inputSha256, executionId: null, resumeId: "d".repeat(32) });
    expect(() => f.source.expectation.bindResumeRequest("unissued", f.worker as unknown as ChildProcessWithoutNullStreams, params)).toThrow(/retained invocation/);
    expect(() => f.source.expectation.noteOutputPending(pressure(f, "actual-raw-rpc"), "different-raw", "chat", f.worker as unknown as ChildProcessWithoutNullStreams)).toThrow(/pending Main/);
    expect(() => f.source.expectation.noteOutputPending({ ...pressure(f, "actual-raw-rpc", 2), stage: "source-cleanup" }, "actual-raw-rpc", "chat", f.worker as unknown as ChildProcessWithoutNullStreams)).toThrow(/pending Main/);
    f.source.expectation.noteOutputPending(pressure(f, "actual-raw-rpc"), "actual-raw-rpc", "chat", f.worker as unknown as ChildProcessWithoutNullStreams);
    expect(f.source.expectation.retainedResume()).toEqual(params);
    expect(f.source.expectation.retainedDeliveryTarget()).toBeUndefined();
    expect(() => f.source.expectation.bindResumeRequest("new-raw", f.worker as unknown as ChildProcessWithoutNullStreams,
      { ...params, resumeId: "e".repeat(32) })).toThrow(/retained invocation/);
    expect(() => checkedChatOutputResume({ ...params, input: "replay not allowed" })).toThrow(/exact original/);
    f.source.expectation.bindResumeRequest("new-raw", f.worker as unknown as ChildProcessWithoutNullStreams, params);
    f.source.expectation.noteOutputPending(pressure(f, "actual-raw-rpc", 2), "new-raw", "chat_output_resume", f.worker as unknown as ChildProcessWithoutNullStreams);
    expect(f.source.expectation.retainedResume()).toEqual(params);
    expect(f.source.expectation.retainedDeliveryTarget()).toBeUndefined();
    expect(f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("binds a new raw RPC to the original finisher and accepts only its actual final parent/ledger-framed body", async () => {
    const f = await fixture(), first = await original(f), pending = pressure(f, first.raw.id);
    f.worker.error(first.raw.id, pending); expect((await first.result as EngineRequestError).data).toEqual(pending);
    const start = vi.spyOn(f.supervisor, "start"), provider = vi.fn(async () => { throw new Error("no current config/provider reinjection"); });
    f.supervisor.setTrustedBackendRequestProvider(provider);
    const resumed = await dispatchedResume(f);
    expect(resumed.raw.method).toBe("chat_output_resume"); expect(resumed.raw.id).not.toBe(first.raw.id);
    expect(resumed.raw.params).toEqual(f.source.expectation.retainedResume());
    const value = f.source.build(first.raw.id), beforeControl = f.worker.stdin.write.mock.calls.length;
    f.worker.line({ jsonrpc: "2.0", method: "chat_output_receive", params: { ...value.begin, requestId: resumed.raw.id } });
    await vi.waitFor(() => expect(f.worker.stdin.write).toHaveBeenCalledTimes(beforeControl + 1));
    const control = JSON.parse(f.worker.stdin.write.mock.calls[beforeControl]![0]) as { id: string; params: { receiveId: string; status: string } };
    expect(control.params.status).toBe("ready");
    f.worker.response(control.id, { format: "omni-chat-output-receive-control-ack", version: 1,
      requestId: resumed.raw.id, receiveId: control.params.receiveId, status: "requested" });
    transferChatFrames(value, control.params.receiveId, params => f.worker.line({ jsonrpc: "2.0", method: "chat_output_receive", params }), resumed.raw.id);
    const result = await resumed.result; f.supervisor.chatOutputReceiveSource("brain", result).requireResult(result);
    expect(f.source.expectation.retainedResume()).toBeUndefined();
    expect(start).not.toHaveBeenCalled(); expect(provider).not.toHaveBeenCalled(); expect(f.worker.kill).not.toHaveBeenCalled();
    expect(f.worker.stdin.write.mock.calls.map(([line]) => JSON.parse(line).method)).toEqual(["chat", "chat_output_resume", "chat_output_receive_control"]);
    await f.supervisor.endChatOutputReceive(value.delivery);
    expect(f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("drains an aborted Stage2 retry without Stop/kill and preserves only the same original resume nonce", async () => {
    const f = await fixture(), first = await original(f), held = pressure(f, first.raw.id, 2);
    f.worker.error(first.raw.id, held); await first.result;
    const abort = new AbortController(), resumed = await dispatchedResume(f, abort.signal);
    vi.useFakeTimers();
    try {
      abort.abort(new Error("close caller only")); await vi.advanceTimersByTimeAsync(200_001);
      expect(f.worker.stdin.write).toHaveBeenCalledTimes(2); expect(f.worker.kill).not.toHaveBeenCalled();
    } finally { vi.useRealTimers(); }
    f.worker.error(resumed.raw.id, held);
    expect((await resumed.result as EngineRequestError).data).toEqual(held);
    expect(f.source.expectation.retainedResume()?.resumeId).toBe(held.resumeId);
    const next = await dispatchedResume(f);
    f.worker.error(next.raw.id, { ...held, resumeId: "e".repeat(32) });
    expect((await next.result as EngineRequestError).data).toBeUndefined();
    expect(f.source.expectation.retainedResume()?.resumeId).toBe(held.resumeId);
    expect(f.admit).not.toHaveBeenCalled(); expect(f.worker.kill).not.toHaveBeenCalled();
  });

  it("cannot reconstruct resume authority from a scalar error or generic request", async () => {
    const f = await fixture(), first = await original(f, false);
    f.worker.error(first.raw.id, pressure(f, first.raw.id));
    const rejected = await first.result as EngineRequestError;
    expect(rejected.data).toBeUndefined(); expect(rejected.message).toMatch(/continuation identity refused/);
    await expect(f.supervisor.request("chat_output_resume", {}, ENGINE_REQUEST_NO_DEADLINE)).rejects.toThrow(/generic request cannot start/);
    await expect(f.supervisor.requestChatOutputResume(f.source.expectation, new AbortController().signal)).rejects.toThrow(/original loaded child/);
    expect(f.worker.stdin.write).toHaveBeenCalledOnce(); expect(f.admit).not.toHaveBeenCalled();
  });

  it("does not create a Pool owner or a replacement worker for a retained expectation", async () => {
    const f = await fixture(); f.source.expectation.bindRequest("original", "chat", f.worker as unknown as ChildProcessWithoutNullStreams);
    f.source.expectation.noteOutputPending(pressure(f, "original"), "original", "chat", f.worker as unknown as ChildProcessWithoutNullStreams);
    const createSupervisor = vi.fn(() => { throw new Error("must not create a Pool owner"); });
    const pool = new EngineSupervisorPool({ appPath: f.source.root }, { createSupervisor });
    expect(() => pool.requestChatOutputResume(f.source.expectation, new AbortController().signal)).toThrow(/Load this brain/);
    expect(createSupervisor).not.toHaveBeenCalled(); expect(pool.ownedBrainIds()).toEqual([]);
    f.worker.exitCode = 1;
    await expect(f.supervisor.requestChatOutputResume(f.source.expectation, new AbortController().signal)).rejects.toThrow(/original loaded child/);
    expect(f.worker.kill).not.toHaveBeenCalled();
  });
});
