/** Actual Supervisor + issued FS/SQLite proof/escrow over fake process pipes.
 * Persisted turns/inventory are synthetic; no learned Worker or OS-RSS claim.
 */
import { EventEmitter } from "node:events";
import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { writeFile, type FileHandle } from "node:fs/promises";
import { afterEach, describe, expect, it, vi, type Mock } from "vitest";
import { EngineSupervisor, ENGINE_REQUEST_NO_DEADLINE, EngineRequestError, type ChatOutputReceiveAdmission } from "../src/main/engineSupervisor";
import { chatReceiveFixture, transferChatFrames } from "./fixtures/chatOutputReceive";

const fileFault = vi.hoisted(() => ({ onOpen: undefined as ((handle: FileHandle) => void) | undefined }));
vi.mock("node:fs/promises", async importOriginal => {
  const actual = await importOriginal<typeof import("node:fs/promises")>();
  return { ...actual, open: async (...args: Parameters<typeof actual.open>) => {
    const handle = await actual.open(...args); fileFault.onOpen?.(handle); return handle;
  } };
});

class PipeWorker extends EventEmitter {
  readonly pid = process.pid + 10000; killed = false; exitCode: number | null = null;
  readonly stdout = Object.assign(new EventEmitter(), { setEncoding: vi.fn() });
  readonly stderr = Object.assign(new EventEmitter(), { setEncoding: vi.fn() });
  readonly stdin = { writable: true, write: vi.fn((_line: string, callback?: (error?: Error) => void) => { callback?.(); return true; }) };
  readonly kill = vi.fn(() => { this.killed = true; return true; });
  line(value: unknown) { this.stdout.emit("data", JSON.stringify(value) + "\n"); }
  response(id: string, result: unknown) { this.line({ jsonrpc: "2.0", id, result }); }
}
type Fixture = { worker: PipeWorker; source: Awaited<ReturnType<typeof chatReceiveFixture>>;
  supervisor: EngineSupervisor; admit: Mock<ChatOutputReceiveAdmission> };
const fixtures: Fixture[] = [];
afterEach(async () => { fileFault.onOpen = undefined; for (const f of fixtures.splice(0)) { await f.source.close(); f.worker.exitCode = 0; f.worker.emit("close", 0, null); } });
async function fixture(text?: string): Promise<Fixture> {
  const worker = new PipeWorker(), source = await chatReceiveFixture({ text, child: worker as unknown as ChildProcessWithoutNullStreams, bind: false });
  const supervisor = new EngineSupervisor({ appPath: source.root });
  (supervisor as unknown as { superviseChild(child: ChildProcessWithoutNullStreams): void }).superviseChild(worker as unknown as ChildProcessWithoutNullStreams);
  const admit = vi.fn(async (begin, _pid, current) => source.reserve(begin.bodyBytes, current)); supervisor.setChatOutputReceiveAdmission(admit);
  const f = { worker, source, supervisor, admit }; fixtures.push(f); return f;
}
async function request(f: Fixture, expected = true) {
  const pending = f.supervisor.request("chat", { brainId: "brain", streamId: "logical-turn" }, ENGINE_REQUEST_NO_DEADLINE, undefined,
    "foreground", { requestId: "different-main-activity", owner: "chat", label: "inert exact chat output", brainId: "brain", turnId: "logical-turn",
      ...(expected ? { chatOutputReceive: f.source.expectation } : {}) });
  await vi.waitFor(() => expect(f.worker.stdin.write).toHaveBeenCalledOnce());
  const raw = JSON.parse(f.worker.stdin.write.mock.calls[0]![0]) as { id: string };
  return { pending, raw, value: f.source.build(raw.id) };
}
const frame = (f: Fixture, params: unknown) => f.worker.line({ jsonrpc: "2.0", method: "chat_output_receive", params });
async function control(f: Fixture, begin: ReturnType<Fixture["source"]["build"]>["begin"]) {
  const previous = f.worker.stdin.write.mock.calls.length;
  frame(f, begin);
  await vi.waitFor(() => expect(f.worker.stdin.write).toHaveBeenCalledTimes(previous + 1));
  const message = JSON.parse(f.worker.stdin.write.mock.calls[previous]![0]) as { id: string; method: string; params: { receiveId: string; status: string } };
  expect(message.method).toBe("chat_output_receive_control");
  f.worker.response(message.id, { format: "omni-chat-output-receive-control-ack", version: 1, requestId: begin.requestId,
    receiveId: message.params.receiveId, status: "requested" });
  return message;
}

describe("exact ordinary Supervisor receive", () => {
  it("binds actual raw RPC rather than Main turn ID and admits a >32MiB source before accepting bytes", async () => {
    const f = await fixture("x".repeat(8 * 1024 ** 2 + 17) + "𐐀€"), turn = await request(f);
    expect(turn.raw.id).not.toBe("different-main-activity"); expect(turn.value.body.length).toBeGreaterThan(32 * 1024 ** 2);
    const ready = await control(f, turn.value.begin); expect(ready.params.status).toBe("ready");
    transferChatFrames(turn.value, ready.params.receiveId, params => frame(f, params));
    const result = await turn.pending, source = f.supervisor.chatOutputReceiveSource("brain", result);
    source.requireResult(result); expect(f.admit).toHaveBeenCalledOnce(); expect(f.worker.kill).not.toHaveBeenCalled();
    await f.supervisor.endChatOutputReceive(turn.value.delivery);
    expect(f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("refuses BEGIN ownership without an actual expectation and leaves unrelated ordinary replies unchanged", async () => {
    const f = await fixture(), turn = await request(f, false);
    frame(f, turn.value.begin); await Promise.resolve();
    expect(f.admit).not.toHaveBeenCalled(); expect(f.worker.stdin.write).toHaveBeenCalledOnce();
    f.worker.response(turn.raw.id, { legacy: "ordinary small result" });
    expect(await turn.pending).toEqual({ legacy: "ordinary small result" });
    expect(f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("retains exact denied output for a no-Load same-child serial retry and retires only its actual receive holder", async () => {
    const f = await fixture(), turn = await request(f), deniedResult = turn.pending.catch(error => error);
    f.admit.mockRejectedValueOnce(new Error("actual Main RAM unavailable"));
    const denied = await control(f, turn.value.begin); expect(denied.params.status).toBe("denied");
    const failure = await deniedResult as EngineRequestError;
    expect(failure.data).toEqual({ chatOutputDeliveryPending: true, recoverable: true, sourcePreserved: true, committed: true,
      neuralWorkRepeated: false, delivery: turn.value.delivery });
    f.worker.line({ jsonrpc: "2.0", id: turn.raw.id, error: { code: -32021, message: "original result retained" } });
    await f.supervisor.retireFailedChatOutputReceive(turn.value.delivery);
    const retry = f.supervisor.requestChatOutputDelivery(turn.value.delivery, f.source.brainDirectory,
      new AbortController().signal, f.source.expectation);
    await vi.waitFor(() => expect(f.worker.stdin.write).toHaveBeenCalledTimes(3));
    const raw = JSON.parse(f.worker.stdin.write.mock.calls[2]![0]) as { id: string; method: string };
    expect(raw.method).toBe("chat_result_delivery"); expect(raw.id).not.toBe(turn.raw.id);
    const ready = await control(f, { ...turn.value.begin, requestId: raw.id });
    transferChatFrames(turn.value, ready.params.receiveId, params => frame(f, params), raw.id);
    const result = await retry; f.supervisor.chatOutputReceiveSource("brain", result).requireResult(result);
    await f.supervisor.endChatOutputReceive(turn.value.delivery);
    expect(f.worker.kill).not.toHaveBeenCalled();
    expect(f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("retains metadata cleanup on the actual expectation even when no proof could be returned", async () => {
    const f = await fixture(); let failures = 2, actualCloseAttempts = 0;
    fileFault.onOpen = handle => {
      const close = handle.close.bind(handle);
      handle.close = async () => {
        actualCloseAttempts++;
        if (failures-- > 0) throw new Error("retained actual descriptor close fault");
        await close();
      };
    };
    f.source.onReading(async () => {
      f.source.onReading(undefined); await writeFile(f.source.parentPath, '{"raw":"late mutation during actual metadata admission"}');
    });
    try {
      const turn = await request(f), rejected = turn.pending.catch(error => error);
      const denied = await control(f, turn.value.begin); expect(denied.params.status).toBe("denied");
      expect((await rejected as Error).message).toMatch(/source\/admission refused/);
      expect(await f.supervisor.retireFailedChatOutputReceive(turn.value.delivery)).toBe(true);
      expect(await f.supervisor.retireFailedChatOutputReceive(turn.value.delivery)).toBe(false);
      expect(actualCloseAttempts).toBeGreaterThanOrEqual(6);
      expect(f.admit).not.toHaveBeenCalled(); expect(f.worker.kill).not.toHaveBeenCalled();
      expect(f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
      f.worker.line({ jsonrpc: "2.0", id: turn.raw.id, error: { code: -32021, message: "retained source" } });
    } finally { fileFault.onOpen = undefined; }
  });
});
