/** Real Supervisor/proof/source/storage/Core/SQLite/leases over fake pipes,
 * mocked official Electron actor registry and synthetic turn/process readings.
 * No Python Worker, native Electron, OS-RSS, React commit or model claim. */
import { EventEmitter } from "node:events";
import type { ChildProcessWithoutNullStreams } from "node:child_process";
import type { IpcMainInvokeEvent } from "electron";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EngineSupervisor, ENGINE_REQUEST_NO_DEADLINE } from "../src/main/engineSupervisor";
import { issueMainChatResultCustody, chatOutputCustodyFor } from "../src/main/chatOutputCustody";
import { acknowledgeDesktopChatCopy, publishDesktopChatResult, registerDesktopChatStreamTargets, DesktopChatReplyCopies, ChatOutputDesktopPublication,
  desktopChatStreamPayload, publishDesktopChatResultWithRecovery, chatOutputStreamSource, ChatOutputStreamSource,
  type ChatOutputDesktopEnvelope } from "../src/main/chatOutputDesktopSink";
import { chatReceiveFixture, transferChatFrames } from "./fixtures/chatOutputReceive";
import type { ActionEvent, ChatResult, ChatReplyCommittedStreamEvent } from "../src/shared/types";
import { ChatActionController } from "../src/main/chatActionController";
import type { ChatOutputPendingContinuation } from "../src/main/brainService";
import * as diskSpace from "../src/main/diskSpace";

const actors = vi.hoisted(() => ({ rows: new Map<number, unknown>() }));
vi.mock("electron", () => ({ webContents: { fromId: (id: number) => actors.rows.get(id) } }));
class PipeWorker extends EventEmitter {
  readonly pid = process.pid + 10000; killed = false; exitCode: number | null = null;
  readonly stdout = Object.assign(new EventEmitter(), { setEncoding: vi.fn() });
  readonly stderr = Object.assign(new EventEmitter(), { setEncoding: vi.fn() });
  onRequest?: (message: { id: string; method: string; params: Record<string, unknown> }) => void;
  readonly stdin = { writable: true, write: vi.fn((line: string, callback?: (error?: Error) => void) => {
    callback?.(); const request = JSON.parse(line); queueMicrotask(() => this.onRequest?.(request)); return true;
  }) };
  readonly kill = vi.fn(() => { this.killed = true; return true; });
  line(value: unknown) { this.stdout.emit("data", JSON.stringify(value) + "\n"); }
  response(id: string, result: unknown) { this.line({ jsonrpc: "2.0", id, result }); }
}
const fixtures: Array<{ close(): Promise<void> }> = [];
afterEach(async () => { for (const f of fixtures.splice(0)) await f.close(); actors.rows.clear(); });
/** Actual statfs readings, with the approved micro-fixture floor only. */
function microDiskFixture(test: () => Promise<void>): () => Promise<void> {
  return async () => {
    const reserve = vi.spyOn(diskSpace, "adaptiveDiskReserve").mockReturnValue(1024 ** 3);
    try { await test(); } finally { reserve.mockRestore(); }
  };
}
async function fixture(options: { failCompletionOnce?: boolean; renderers?: number } = {}) {
  const worker = new PipeWorker(), rendererPid = process.pid + 20000;
  const processes = Array.from({ length: options.renderers ?? 1 }, (_, index) => ({ pid: rendererPid + index,
    rssBytes: 16 * 1024 ** 2, birthToken: `darwin:1700000002:${index}` }));
  const source = await chatReceiveFixture({ child: worker as unknown as ChildProcessWithoutNullStreams, bind: false,
    extraProcesses: processes });
  const engine = new EngineSupervisor({ appPath: source.root });
  (engine as unknown as { superviseChild(child: ChildProcessWithoutNullStreams): void }).superviseChild(worker as unknown as ChildProcessWithoutNullStreams);
  engine.setChatOutputReceiveAdmission((begin, _pid, current) => source.reserve(begin.bodyBytes, current));
  let value: ReturnType<typeof source.build> | undefined, rawResult: unknown;
  worker.onRequest = request => {
    if (request.method === "chat") {
      value = source.build(request.id); worker.line({ jsonrpc: "2.0", method: "chat_output_receive", params: value.begin });
    } else if (request.method === "chat_output_receive_control") {
      worker.response(request.id, { format: "omni-chat-output-receive-control-ack", version: 1,
        requestId: value!.begin.requestId, receiveId: request.params.receiveId, status: "requested" });
      queueMicrotask(() => transferChatFrames(value!, String(request.params.receiveId), params =>
        worker.line({ jsonrpc: "2.0", method: "chat_output_receive", params })));
    } else if (request.method === "chat_result_delivery_receipt") {
      const { storagePath: _storagePath, ...target } = request.params;
      worker.response(request.id, { ...target, format: "omni-chat-result-delivery-receipt-ack", retired: true });
    }
  };
  rawResult = await engine.request("chat", { brainId: "brain", streamId: "logical-turn" }, ENGINE_REQUEST_NO_DEADLINE, undefined,
    "foreground", { requestId: "actual-main-request", brainId: "brain", turnId: "logical-turn", owner: "chat", label: "synthetic source",
      chatOutputReceive: source.expectation });
  const received = engine.chatOutputReceiveSource("brain", rawResult), storage = await source.registry.reserveHostResultStorage(received);
  const raw = rawResult as { humanMessage: unknown; message: unknown; trace: unknown };
  const result = { brain: { id: "brain", messages: [], traces: [] }, humanMessage: raw.humanMessage,
    brainMessage: raw.message, trace: raw.trace } as unknown as ChatResult;
  let failures = options.failCompletionOnce ? 1 : 0;
  const finished = vi.fn(async (_core, permit) => {
    source.expectation.requireConfigurationApplication(value!.delivery, permit);
    if (failures-- > 0) throw new Error("injected post-copy completion failure");
  });
  const custody = issueMainChatResultCustody({ source: received, rawWorkerResult: rawResult, result, storage,
    expectation: source.expectation, engine, registry: source.registry, memoryReading: source.measure, finished });
  const events = processes.map((process, index) => {
    const frame: Record<string, unknown> = { frameToken: `actual-fixture-frame-${index}`, processId: 7 + index, osProcessId: process.pid }; frame.top = frame;
    const sender = { id: 7 + index, mainFrame: frame, isDestroyed: () => false, getOSProcessId: () => process.pid };
    actors.rows.set(sender.id, sender);
    return { sender, senderFrame: frame } as unknown as IpcMainInvokeEvent;
  });
  const event = events[0]!, frame = event.senderFrame!;
  const f = { source, worker, engine, custody, result, finished, event, events, value: value!, frame,
    async close() { await source.close(); worker.exitCode = 0; worker.emit("close", 0, null); } };
  fixtures.push(f); return f;
}

describe("desktop/Core output protocol composition", () => {
  it("admits nonempty host action metadata under the same Core without changing an earlier reply copy", async () => {
    const f = await fixture(), controller = {};
    const unregister = registerDesktopChatStreamTargets(controller, () => [f.event.sender]);
    try {
      const copies = (await DesktopChatReplyCopies.issue(controller, f.result))!;
      const event: ChatReplyCommittedStreamEvent = { type: "chat-reply-committed", id: "early", brainId: "brain", turnId: "logical-turn",
        sequence: 1, createdAt: "now", humanMessage: f.result.humanMessage, brainMessage: f.result.brainMessage, pendingActions: 1 };
      copies.bind(event); const early = desktopChatStreamPayload(event, f.event.sender) as ChatReplyCommittedStreamEvent;
      await copies.emitted();
      const action = { id: "inspect-action", brainId: "brain", state: "complete", action: { kind: "tool", toolId: "task.attachments", action: "inspect", arguments: {} },
        execution: { id: "inspect-effect", toolId: "task.attachments", action: "inspect", state: "complete", output: {
          format: "omni-task-media-selection", version: 1, attachment: { attachmentId: "file", relativePath: "attachments/blobs/source.data" } } } } as ActionEvent;
      const next = await f.custody.replaceResultPresentation(f.result, { actionEvents: [action] });
      expect(chatOutputCustodyFor(next)).toBe(f.custody); expect(f.result).not.toHaveProperty("actionEvents");
      expect(next.brainMessage).toBe(f.result.brainMessage);
      action.state = "failed"; // A later live-action update does not rewrite the admitted metadata snapshot.
      expect(next.actionEvents![0]!.state).toBe("complete");
      const output = await publishDesktopChatResult(f.event, next) as ChatOutputDesktopEnvelope;
      expect((output.result.actionEvents![0]!.execution!.output as { attachment: object }).attachment).not.toHaveProperty("relativePath");
      expect((next.actionEvents![0]!.execution!.output as { attachment: object }).attachment).toHaveProperty("relativePath");
      await f.custody.acknowledgeWorker(); await acknowledgeDesktopChatCopy(f.event, early.desktopOutputCopy);
      await acknowledgeDesktopChatCopy(f.event, output.receipt);
      expect(f.finished).toHaveBeenCalledOnce();
    } finally { unregister(); }
  });

  it("refuses host metadata mutation during its actual alias admission instead of blessing a new copy", async () => {
    const f = await fixture();
    const action = { id: "host-action", action: { kind: "tool", arguments: {} }, state: "complete" } as ActionEvent;
    f.source.onReading(async () => { action.state = "failed"; });
    await expect(f.custody.replaceResultPresentation(f.result, { actionEvents: [action] })).rejects.toThrow(/changed/);
    expect(f.result).not.toHaveProperty("actionEvents");
    f.source.onReading();
    const output = await publishDesktopChatResult(f.event, f.result) as ChatOutputDesktopEnvelope;
    await f.custody.acknowledgeWorker(); await acknowledgeDesktopChatCopy(f.event, output.receipt);
    expect(f.finished).toHaveBeenCalledOnce();
  });

  it("refuses admitted host metadata changing during the later desktop-copy admission", async () => {
    const f = await fixture();
    const action = { id: "host-action", action: { kind: "tool", arguments: {} }, state: "complete" } as ActionEvent;
    const next = await f.custody.replaceResultPresentation(f.result, { actionEvents: [action] });
    f.source.onReading(async () => { next.actionEvents![0]!.state = "failed"; });
    await expect(publishDesktopChatResult(f.event, next)).rejects.toThrow(/changed/);
    expect(f.result).not.toHaveProperty("actionEvents"); expect(action.state).toBe("complete");
    f.source.onReading(); next.actionEvents![0]!.state = "complete"; // Restore exact fixture-only original metadata for cleanup.
    const output = await publishDesktopChatResult(f.event, next) as ChatOutputDesktopEnvelope;
    await f.custody.acknowledgeWorker(); await acknowledgeDesktopChatCopy(f.event, output.receipt);
    expect(f.finished).toHaveBeenCalledOnce();
  });

  it("refuses a same-size non-reply trace edit during actual desktop RAM admission", async () => {
    // Only this few-KiB synthetic fixture uses the approved test floor. This
    // is not a check of the app's production physical capacity/disk policy.
    const reserve = vi.spyOn(diskSpace, "adaptiveDiskReserve").mockReturnValue(1024 ** 3);
    try {
      const f = await fixture(); let envelope: ChatOutputDesktopEnvelope | undefined, settled = false;
      f.source.onReading(async () => { (f.result.trace as unknown as { score: number }).score = 2; });
      try {
        await expect(publishDesktopChatResult(f.event, f.result).then(value => {
          envelope = value as ChatOutputDesktopEnvelope; return value;
        })).rejects.toThrow(/changed|projection|integrity/i);
        expect(f.finished).not.toHaveBeenCalled();
        f.source.onReading();
        // A second attempt must retain the first actual baseline; taking a
        // fresh snapshot of the now-mutated result would silently bless it.
        await expect(publishDesktopChatResult(f.event, f.result)).rejects.toThrow(/changed|projection|integrity/i);
        expect((f.result.trace as unknown as { score: number }).score).toBe(2);
        expect(f.finished).not.toHaveBeenCalled();
        // Test-only restoration of the exact original scalar lets the real
        // owner finish. Production never repairs a mutated result this way.
        (f.result.trace as unknown as { score: number }).score = 1;
        envelope = await publishDesktopChatResult(f.event, f.result) as ChatOutputDesktopEnvelope;
        expect(envelope.result).toBe(f.result);
        await f.custody.acknowledgeWorker();
        await acknowledgeDesktopChatCopy(f.event, envelope.receipt);
        settled = true;
        expect(f.finished).toHaveBeenCalledOnce();
        expect(f.source.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
      } finally {
        f.source.onReading();
        (f.result.trace as unknown as { score: number }).score = 1;
        if (!envelope) envelope = await publishDesktopChatResult(f.event, f.result).catch(() => undefined) as ChatOutputDesktopEnvelope | undefined;
        if (envelope && !settled) { await f.custody.acknowledgeWorker(); await acknowledgeDesktopChatCopy(f.event, envelope.receipt); }
      }
    } finally { reserve.mockRestore(); }
  });

  it("holds actual copies until durable storage, exact Worker receipt and same-frame adoption then issues the private completion permit", async () => {
    const f = await fixture();
    const next = await f.custody.replaceResultBrain(f.result, { ...f.result.brain, messages: [] });
    expect(chatOutputCustodyFor(next)).toBe(f.custody);
    const output = await publishDesktopChatResult(f.event, next) as ChatOutputDesktopEnvelope;
    expect(output.result).toBe(next); expect(f.finished).not.toHaveBeenCalled();
    await f.custody.acknowledgeWorker(); expect(f.finished).not.toHaveBeenCalled();
    await expect(acknowledgeDesktopChatCopy({ ...f.event, sender: {} } as IpcMainInvokeEvent, output.receipt)).rejects.toThrow(/different renderer/);
    await expect(acknowledgeDesktopChatCopy(f.event, { ...output.receipt, nonce: "foreign" })).rejects.toThrow(/another actual copy/);
    expect(f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBeGreaterThan(0);
    await acknowledgeDesktopChatCopy(f.event, output.receipt);
    expect(f.finished).toHaveBeenCalledOnce(); expect(f.source.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
    expect(f.source.db.prepare("SELECT COUNT(*) AS n FROM files").get()!.n).toBe(1); // Durable body stays charged, not deleted on adoption.
    await acknowledgeDesktopChatCopy(f.event, output.receipt); expect(f.finished).toHaveBeenCalledOnce();
    expect(f.worker.kill).not.toHaveBeenCalled();
    expect(f.worker.stdin.write.mock.calls.map(call => JSON.parse(call[0]).method)).toEqual(["chat", "chat_output_receive_control", "chat_result_delivery_receipt"]);
  });

  it("retries an actual post-retirement completion failure without repeating source projection, Worker ACK or inference", async () => {
    const f = await fixture({ failCompletionOnce: true });
    const output = await publishDesktopChatResult(f.event, f.result) as ChatOutputDesktopEnvelope;
    await f.custody.acknowledgeWorker();
    await expect(acknowledgeDesktopChatCopy(f.event, output.receipt)).rejects.toThrow(/post-copy completion failure/);
    expect(f.finished).toHaveBeenCalledOnce();
    await acknowledgeDesktopChatCopy(f.event, output.receipt); expect(f.finished).toHaveBeenCalledTimes(2);
    expect(f.worker.stdin.write.mock.calls.map(call => JSON.parse(call[0]).method)).toEqual(["chat", "chat_output_receive_control", "chat_result_delivery_receipt"]);
    expect(f.source.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
  });

  it("admits each early stream receiver and keeps the terminal producer open after both event adoptions", async () => {
    const f = await fixture({ renderers: 2 }), controller = {};
    const unregister = registerDesktopChatStreamTargets(controller, () => f.events.map(event => event.sender));
    try {
      const copies = (await DesktopChatReplyCopies.issue(controller, f.result))!;
      const event: ChatReplyCommittedStreamEvent = { type: "chat-reply-committed", id: "early", brainId: "brain", turnId: "logical-turn",
        sequence: 1, createdAt: "2026-10-29T00:00:00Z", humanMessage: f.result.humanMessage, brainMessage: f.result.brainMessage, pendingActions: 1 };
      copies.bind(event);
      const delivered = f.events.map(actor => desktopChatStreamPayload(event, actor.sender) as ChatReplyCommittedStreamEvent);
      expect(delivered.every(row => row.brainMessage === f.result.brainMessage && row.desktopOutputCopy)).toBe(true);
      expect(delivered[0]!.desktopOutputCopy!.sinkId).not.toBe(delivered[1]!.desktopOutputCopy!.sinkId);
      expect(desktopChatStreamPayload(event, { id: 99 } as IpcMainInvokeEvent["sender"])).toBeUndefined();
      await f.custody.acknowledgeWorker();
      // An actual event ACK can arrive before the enclosing producer finishes.
      for (let index = 0; index < f.events.length; index++) await acknowledgeDesktopChatCopy(f.events[index]!, delivered[index]!.desktopOutputCopy);
      await copies.emitted(); expect(f.finished).not.toHaveBeenCalled();
      const next = await f.custody.replaceResultBrain(f.result, { ...f.result.brain, messages: [] });
      const output = await publishDesktopChatResult(f.event, next) as ChatOutputDesktopEnvelope;
      expect(f.finished).not.toHaveBeenCalled();
      await acknowledgeDesktopChatCopy(f.event, output.receipt);
      expect(f.finished).toHaveBeenCalledOnce();
      expect(f.source.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
      expect(f.worker.stdin.write.mock.calls.map(call => JSON.parse(call[0]).method)).toEqual(["chat", "chat_output_receive_control", "chat_result_delivery_receipt"]);
    } finally { unregister(); }
  });

  it("rejects a changed actual frame before the full early event can be emitted", async () => {
    const f = await fixture(), controller = {};
    const unregister = registerDesktopChatStreamTargets(controller, () => [f.event.sender]);
    try {
      const copies = (await DesktopChatReplyCopies.issue(controller, f.result))!;
      Object.assign(f.frame, { frameToken: "replaced-frame" });
      const event = { type: "chat-reply-committed", id: "early", brainId: "brain", turnId: "logical-turn", sequence: 1,
        createdAt: "2026-10-29T00:00:00Z", humanMessage: f.result.humanMessage, brainMessage: f.result.brainMessage, pendingActions: 0 } as const;
      expect(() => copies.bind(event)).toThrow(/different renderer/);
      expect(f.finished).not.toHaveBeenCalled(); expect(f.worker.kill).not.toHaveBeenCalled();
    } finally { unregister(); }
  });

  it("joins the actual Controller full-event emitter before a separately admitted terminal return", async () => {
    const f = await fixture();
    const service = { chat: vi.fn(async () => f.result) };
    const controller = new ChatActionController(service,
      { execute: vi.fn(async () => { throw new Error("unexpected effect"); }), cancel: vi.fn(() => 0) },
      { start: vi.fn() });
    const unregister = registerDesktopChatStreamTargets(controller, () => [f.event.sender]);
    let early: ChatReplyCommittedStreamEvent | undefined;
    controller.on("stream", event => {
      if (event.type !== "chat-reply-committed") return;
      early = desktopChatStreamPayload(event, f.event.sender) as ChatReplyCommittedStreamEvent;
      // No JSON clone precedes the real per-window publication admission.
      expect(early.brainMessage).toBe(f.result.brainMessage);
      expect(early.desktopOutputCopy).toBeDefined();
    });
    try {
      const result = await controller.send("brain", "hello", undefined, "logical-turn");
      expect(service.chat).toHaveBeenCalledOnce(); expect(early).toBeDefined();
      const output = await publishDesktopChatResult(f.event, result) as ChatOutputDesktopEnvelope;
      await f.custody.acknowledgeWorker();
      await acknowledgeDesktopChatCopy(f.event, early!.desktopOutputCopy);
      expect(f.finished).not.toHaveBeenCalled();
      await acknowledgeDesktopChatCopy(f.event, output.receipt);
      expect(f.finished).toHaveBeenCalledOnce(); expect(service.chat).toHaveBeenCalledOnce();
      // A lost early ACK can retry after a newer terminal receipt retires;
      // no full completed result has to remain in a per-window ACK cache.
      await acknowledgeDesktopChatCopy(f.event, early!.desktopOutputCopy);
      await expect(acknowledgeDesktopChatCopy(f.event, { ...early!.desktopOutputCopy, resultSha256: "f".repeat(64) })).rejects.toThrow(/retired desktop/);
      expect(f.finished).toHaveBeenCalledOnce();
    } finally { unregister(); controller.removeAllListeners(); }
  });

  it("retains the original first-window publication when the second copy admission fails and resumes the same cohort once", microDiskFixture(async () => {
    const f = await fixture({ renderers: 2 }), controller = {};
    const unregister = registerDesktopChatStreamTargets(controller, () => f.events.map(event => event.sender));
    const tokens = () => f.source.db.prepare("SELECT token FROM leases WHERE kind='ram' ORDER BY token").all().map(row => String(row.token));
    const baseline = tokens(); let reads = 0;
    f.source.onReading(async () => { if (++reads === 2) throw new Error("injected second copy collection denial"); });
    try {
      const attempts = await Promise.allSettled([DesktopChatReplyCopies.issue(controller, f.result), DesktopChatReplyCopies.issue(controller, f.result)]);
      expect(attempts.every(row => row.status === "rejected")).toBe(true); expect(reads).toBe(2);
      const held = tokens(); expect(held).toHaveLength(baseline.length + 1);
      f.source.onReading(undefined);
      const [copies, same] = await Promise.all([DesktopChatReplyCopies.issue(controller, f.result), DesktopChatReplyCopies.issue(controller, f.result)]);
      expect(copies).toBe(same); expect(tokens()).toHaveLength(baseline.length + 2);
      expect(tokens()).toEqual(expect.arrayContaining(held));
      const event: ChatReplyCommittedStreamEvent = { type: "chat-reply-committed", id: "early", brainId: "brain", turnId: "logical-turn",
        sequence: 1, createdAt: "now", humanMessage: f.result.humanMessage, brainMessage: f.result.brainMessage, pendingActions: 0 };
      copies!.bind(event);
      const delivered = f.events.map(actor => desktopChatStreamPayload(event, actor.sender) as ChatReplyCommittedStreamEvent);
      await copies!.emitted();
      const output = await publishDesktopChatResult(f.event, f.result) as ChatOutputDesktopEnvelope;
      await f.custody.acknowledgeWorker();
      for (let index = 0; index < f.events.length; index++) await acknowledgeDesktopChatCopy(f.events[index]!, delivered[index]!.desktopOutputCopy);
      await acknowledgeDesktopChatCopy(f.event, output.receipt);
      expect(f.finished).toHaveBeenCalledOnce(); expect(tokens()).toHaveLength(0); expect(f.worker.kill).not.toHaveBeenCalled();
    } finally { f.source.onReading(undefined); unregister(); }
  }));

  it("retries the same closed publication across an injected pre-close API failure without issuing another copy", async () => {
    const f = await fixture(), controller = {};
    // The real private Core/source/SQLite path remains underneath; this fault
    // seam is NOT an assertion that committed body reads consult live turn maps.
    const close = f.custody.closeDesktopPublication.bind(f.custody); let failClose = false;
    vi.spyOn(f.custody, "closeDesktopPublication").mockImplementation(async publication => {
      if (failClose) { failClose = false; throw new Error("injected pre-close API failure"); }
      await close(publication);
    });
    const unregister = registerDesktopChatStreamTargets(controller, () => [f.event.sender]);
    const tokens = () => f.source.db.prepare("SELECT token FROM leases WHERE kind='ram' ORDER BY token").all().map(row => String(row.token));
    try {
      const copies = (await DesktopChatReplyCopies.issue(controller, f.result))!;
      const event: ChatReplyCommittedStreamEvent = { type: "chat-reply-committed", id: "early", brainId: "brain", turnId: "logical-turn",
        sequence: 1, createdAt: "now", humanMessage: f.result.humanMessage, brainMessage: f.result.brainMessage, pendingActions: 0 };
      copies.bind(event); const early = desktopChatStreamPayload(event, f.event.sender) as ChatReplyCommittedStreamEvent;
      failClose = true;
      await expect(copies.emitted()).rejects.toThrow(/pre-close API/);
      const held = tokens();
      await copies.emitted(); expect(tokens()).toEqual(held);
      const publication = await ChatOutputDesktopPublication.issue(f.event, f.result, f.custody), terminalHeld = tokens();
      failClose = true; await expect(publication.payload()).rejects.toThrow(/pre-close API/);
      expect(await ChatOutputDesktopPublication.issue(f.event, f.result, f.custody)).toBe(publication);
      const output = await publishDesktopChatResult(f.event, f.result) as ChatOutputDesktopEnvelope;
      expect(tokens()).toEqual(terminalHeld);
      await expect(publication.payload()).rejects.toThrow(/already returned/);
      await f.custody.acknowledgeWorker();
      await acknowledgeDesktopChatCopy(f.event, early.desktopOutputCopy); await acknowledgeDesktopChatCopy(f.event, output.receipt);
      expect(f.finished).toHaveBeenCalledOnce(); expect(tokens()).toHaveLength(0); expect(f.worker.kill).not.toHaveBeenCalled();
    } finally { unregister(); }
  });

  it("retires only an actual unused reservation if the native frame changes after admission but before sink publication", microDiskFixture(async () => {
    const f = await fixture(), originalFrame = f.frame.frameToken;
    const tokens = () => f.source.db.prepare("SELECT token FROM leases WHERE kind='ram' ORDER BY token").all().map(row => String(row.token));
    const held = tokens(), admit = f.custody.admitDesktopCopy.bind(f.custody);
    vi.spyOn(f.custody, "admitDesktopCopy").mockImplementationOnce(async (...args) => {
      const lease = await admit(...args); Object.assign(f.frame, { frameToken: "changed-after-admission" }); return lease;
    });
    await expect(publishDesktopChatResult(f.event, f.result)).rejects.toThrow(/different renderer/);
    expect(tokens()).toEqual(held); expect(f.finished).not.toHaveBeenCalled();
    Object.assign(f.frame, { frameToken: originalFrame });
    const output = await publishDesktopChatResult(f.event, f.result) as ChatOutputDesktopEnvelope;
    await f.custody.acknowledgeWorker(); await acknowledgeDesktopChatCopy(f.event, output.receipt);
    expect(f.finished).toHaveBeenCalledOnce(); expect(tokens()).toHaveLength(0); expect(f.worker.kill).not.toHaveBeenCalled();
  }));

  it("keeps the original terminal caller/result through real copy admission failure with an explicitly inert recovery endpoint", async () => {
    const f = await fixture(); let fail = true, recover!: () => void;
    const review = new Promise<void>(resolve => { recover = resolve; });
    f.source.onReading(async () => { if (fail) { fail = false; throw new Error("injected collector unavailable before copy admission"); } });
    const cap = { brainId: "brain", turnId: "logical-turn", require: vi.fn(), waitForRecovery: vi.fn(() => review),
      continue: vi.fn(async () => f.result) } as unknown as ChatOutputPendingContinuation;
    const service = { holdChatOutputForPresentation: vi.fn((result: ChatResult) => {
      if (result !== f.result) throw new Error("foreign inert recovery endpoint"); return cap;
    }) }, notify = vi.fn();
    const waiting = publishDesktopChatResultWithRecovery(f.event, f.result, service, notify);
    await vi.waitFor(() => expect(cap.waitForRecovery).toHaveBeenCalledOnce());
    expect(service.holdChatOutputForPresentation).toHaveBeenCalledOnce(); expect(cap.continue).not.toHaveBeenCalled();
    expect(notify.mock.calls[0]![0]).toMatchObject({ state: "held", brainId: "brain", turnId: "logical-turn" });
    recover(); const output = await waiting as ChatOutputDesktopEnvelope;
    expect(output.result).toBe(f.result); expect(cap.continue).toHaveBeenCalledOnce();
    expect(notify.mock.calls[1]![0]).toMatchObject({ state: "resuming" });
    await f.custody.acknowledgeWorker(); await acknowledgeDesktopChatCopy(f.event, output.receipt);
    expect(f.finished).toHaveBeenCalledOnce(); expect(f.worker.kill).not.toHaveBeenCalled();
    expect(f.worker.stdin.write.mock.calls.map(call => JSON.parse(call[0]).method)).toEqual(["chat", "chat_output_receive_control", "chat_result_delivery_receipt"]);
  });

  it("binds an original headless Main event without minting source authority for JSON or per-window clones", async () => {
    const f = await fixture(), copies = (await DesktopChatReplyCopies.issue({}, f.result))!;
    const event: ChatReplyCommittedStreamEvent = { type: "chat-reply-committed", id: "headless", brainId: "brain", turnId: "logical-turn",
      sequence: 1, createdAt: "now", humanMessage: f.result.humanMessage, brainMessage: f.result.brainMessage, pendingActions: 0 };
    copies.bind(event); const view = chatOutputStreamSource(event)!;
    expect(view).toBeInstanceOf(ChatOutputStreamSource); expect(view.result).toBe(f.result); expect(view.custody).toBe(f.custody);
    expect(Object.isFrozen(view)).toBe(true); expect(JSON.stringify(view)).toBe("{}"); expect(chatOutputStreamSource({ ...event })).toBeUndefined();
    expect(() => view.require({ ...event })).toThrow(/another issued source/);
    expect(() => Object.create(ChatOutputStreamSource.prototype).require(event)).toThrow(/another issued source/);
    const original = event.brainMessage; event.brainMessage = { ...original };
    expect(() => view.require(event)).toThrow(/another issued source/); event.brainMessage = original;
    event.turnId = "foreign"; expect(() => view.require(event)).toThrow(/another issued source/); event.turnId = "logical-turn";
    view.require(event); await copies.emitted();
    const output = await publishDesktopChatResult(f.event, f.result) as ChatOutputDesktopEnvelope;
    await f.custody.acknowledgeWorker(); await acknowledgeDesktopChatCopy(f.event, output.receipt);
    expect(() => view.require(event)).toThrow(); expect(f.finished).toHaveBeenCalledOnce();
  });
});
