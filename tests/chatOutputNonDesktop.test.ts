/** Real source/SQLite/Core/shared leases + real loopback HTTP sockets.
 * Turn/process/disk-capacity observations and Worker ACK are controlled, not
 * neural/OS or real free-disk reserve acceptance. Payload files stay <64KiB. */
import { createServer, IncomingMessage, ServerResponse } from "node:http";
import { Socket } from "node:net";
import { EventEmitter } from "node:events";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EngineSupervisor } from "../src/main/engineSupervisor";
import { AdmittedChatOutputReceive } from "../src/main/chatOutputReceive";
import { issueMainChatResultCustody } from "../src/main/chatOutputCustody";
import { DesktopChatReplyCopies, chatOutputStreamSource } from "../src/main/chatOutputDesktopSink";
import { consumeInternalChatOutput, NetworkChatOutputScope, retryNonDesktopChatOutputCleanup } from "../src/main/chatOutputNonDesktop";
import type { ChatReplyCommittedStreamEvent, ChatResult } from "../src/shared/types";
import type { BrainDocument } from "../src/shared/types";
import { MobileGateway } from "../src/main/mobileGateway";
import { createClockRuntime } from "../src/main/clockRuntime";
import { chatReceiveFixture, transferChatFrames } from "./fixtures/chatOutputReceive";

const closes: Array<() => Promise<void>> = [];
const disk = vi.hoisted(() => ({ simulated: false }));
vi.mock("node:fs/promises", async original => {
  const actual = await original<typeof import("node:fs/promises")>();
  return { ...actual, statfs: async (...args: Parameters<typeof actual.statfs>) => {
    const stat = await actual.statfs(...args);
    if (!disk.simulated) return stat;
    const size = stat.bsize;
    return typeof size === "bigint" ? { ...stat, blocks: 500n * 1024n ** 3n / size, bavail: 128n * 1024n ** 3n / size, bfree: 128n * 1024n ** 3n / size }
      : { ...stat, blocks: 500 * 1024 ** 3 / size, bavail: 128 * 1024 ** 3 / size, bfree: 128 * 1024 ** 3 / size };
  } };
});
afterEach(async () => { try { for (const close of closes.splice(0).reverse()) await close(); } finally { disk.simulated = false; } });
async function fixture() {
  disk.simulated = true;
  const f = await chatReceiveFixture({ text: "€𐐀\\\n".repeat(768) });
  f.registry.observeSaved("brain", 1024 ** 3); f.registry.requireSynchronized();
  const wire = f.build(), proof = await f.expectation.require(wire.delivery, wire.begin.requestId, "chat", f.child);
  const lease = await f.reserve(wire.body.length), receiver = new AdmittedChatOutputReceive(wire.begin, "9".repeat(32), lease, proof, () => undefined);
  const received = transferChatFrames(wire, receiver.receiveId, frame => receiver.consume(frame)) as { complete: true;
    result: { humanMessage: unknown; message: unknown; trace: unknown }; source: Parameters<typeof f.registry.reserveHostResultStorage>[0] };
  const storage = await f.registry.reserveHostResultStorage(received.source); await storage.publish();
  const result = { brain: { id: "brain", messages: [], traces: [] }, humanMessage: received.result.humanMessage,
    brainMessage: received.result.message, trace: received.result.trace,
    actionEvents: [{ id: "action-event", brainId: "brain", action: { kind: "tool", source: "brain", arguments: {} }, state: "complete",
      execution: { id: "effect", state: "complete", output: { privateLargeToolOutput: "not in mobile stream" } } }] } as unknown as ChatResult;
  const engine = new EngineSupervisor({ appPath: f.root }); vi.spyOn(engine, "pidForBrain").mockReturnValue(f.child.pid);
  const ack = vi.spyOn(engine, "acknowledgeChatOutputDelivery").mockResolvedValue();
  vi.spyOn(engine, "endChatOutputReceive").mockImplementation(async target => { expect(target).toEqual(wire.delivery); await receiver.endAllocationPhase(); });
  const finished = vi.fn(async (_core, permit) => f.expectation.requireConfigurationApplication(wire.delivery, permit));
  const core = issueMainChatResultCustody({ source: received.source, rawWorkerResult: received.result, result, storage,
    expectation: f.expectation, engine, registry: f.registry, memoryReading: f.measure, finished });
  await core.acknowledgeWorker();
  closes.push(async () => { await retryNonDesktopChatOutputCleanup("brain"); await storage.retireFailedCopy(); await receiver.endAllocationPhase(); await f.close(); });
  const recovery = { holdChatOutputForPresentation: vi.fn(() => { throw new Error("Unexpected output recovery in this fixture."); }) };
  return { f, result, core, receiver, finished, ack, recovery };
}
async function http(operation: (request: IncomingMessage, response: ServerResponse) => Promise<void>) {
  let resolve!: () => void, reject!: (error: unknown) => void;
  const settled = new Promise<void>((yes, no) => { resolve = yes; reject = no; }); void settled.catch(() => undefined);
  const server = createServer((request, response) => {
    void operation(request, response).then(resolve, error => { response.destroy(); reject(error); });
  });
  await new Promise<void>(yes => server.listen(0, "127.0.0.1", yes));
  const address = server.address(); if (!address || typeof address === "string") throw new Error("No actual loopback address.");
  closes.push(async () => { server.closeAllConnections(); await new Promise<void>(yes => server.close(() => yes())); });
  return { url: `http://127.0.0.1:${address.port}`, settled };
}

describe("private non-desktop output phases", () => {
  it("holds the actual Core through the scalar consumer and refuses an escaping rich result", async () => {
    const x = await fixture(); let release!: () => void;
    const gate = new Promise<void>(resolve => { release = resolve; });
    const result = consumeInternalChatOutput("learning-instructions", x.result, x.recovery, async actual => {
      expect(actual).toBe(x.result); await gate; return { turnId: "logical-turn", committedAt: "2026-10-29T00:00:00Z" };
    });
    await vi.waitFor(() => expect(Number(x.f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n)).toBeGreaterThan(1));
    expect(x.finished).not.toHaveBeenCalled(); release(); expect(await result).toEqual({ turnId: "logical-turn", committedAt: "2026-10-29T00:00:00Z" });
    expect(x.finished).toHaveBeenCalledOnce(); expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
    const y = await fixture();
    await expect(consumeInternalChatOutput("clock", y.result, y.recovery, async () => y.result)).rejects.toThrow(/unbounded or non-scalar/);
    expect(y.finished).toHaveBeenCalledOnce(); expect(y.ack).toHaveBeenCalledOnce();
    expect(() => y.core.attachNonDesktopParticipant({ terminal: true } as never)).toThrow(/custody|closed|foreign/);
  });

  it("serializes exact early+terminal bytes through real socket callbacks without a full JSON string or desktop actor", async () => {
    const x = await fixture(), cohort = (await DesktopChatReplyCopies.issue({}, x.result))!;
    const event: ChatReplyCommittedStreamEvent = { type: "chat-reply-committed", id: "event", brainId: "brain", turnId: "logical-turn",
      sequence: 1, createdAt: "2026-10-29T00:00:00Z", humanMessage: x.result.humanMessage, brainMessage: x.result.brainMessage, pendingActions: 1 };
    cohort.bind(event); expect(chatOutputStreamSource(event)).toBeTruthy(); expect(chatOutputStreamSource({ ...event })).toBeUndefined();
    let maximum = 0, outstanding = 0; const sizes: number[] = [];
    const server = await http(async (request, response) => {
      const scope = NetworkChatOutputScope.mobile(request, response, "brain", "logical-turn");
      const write = response.write.bind(response);
      response.write = ((bytes: Buffer, callback: (error?: Error | null) => void) => {
        sizes.push(bytes.length); maximum = Math.max(maximum, ++outstanding);
        return write(bytes, error => { outstanding--; callback(error); });
      }) as typeof response.write;
      response.writeHead(200, { "content-type": "application/x-ndjson" });
      const early = scope.early(event)!; expect(x.finished).not.toHaveBeenCalled();
      await early.write(); await cohort.emitted(); expect(x.finished).not.toHaveBeenCalled();
      await scope.terminal(x.result, x.recovery); expect(x.finished).not.toHaveBeenCalled(); await scope.finish();
    });
    const stringify = JSON.stringify;
    const serializing = vi.spyOn(JSON, "stringify").mockImplementation(((value: unknown, ...rest: unknown[]) => {
      if (value === x.result || value === event || typeof value === "string" && value.length > 1024) throw new Error("Full output JSON/string materialization forbidden");
      return (stringify as (...args: unknown[]) => string)(value, ...rest);
    }) as typeof JSON.stringify);
    try {
      const response = await fetch(server.url), lines = (await response.text()).trimEnd().split("\n").map(line => JSON.parse(line)); await server.settled;
      expect(lines).toHaveLength(2); expect(lines[0].event.brainMessage.content).toBe(x.result.brainMessage.content);
      expect(lines[1].brainMessage.content).toBe(x.result.brainMessage.content); expect(lines[1].actionEvents[0].execution.output).toBeUndefined();
      expect(maximum).toBe(1); expect(sizes.length).toBeGreaterThanOrEqual(2); expect(sizes.every(size => size <= 16385)).toBe(true);
      expect(x.finished).toHaveBeenCalledOnce(); expect(x.ack).toHaveBeenCalledOnce();
      expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
    } finally { serializing.mockRestore(); }
  });

  it("uses actual close/discard for a disconnected socket and keeps uncertain cleanup as an exact retry owner", async () => {
    const x = await fixture(); let failure = 1;
    const finish = x.finished.getMockImplementation()!;
    x.finished.mockImplementation(async (...args) => { if (failure-- > 0) throw new Error("actual final cleanup lost ACK"); await finish(...args); });
    const server = await http(async (request, response) => {
      const scope = NetworkChatOutputScope.mobile(request, response, "brain", "logical-turn");
      await scope.terminal(x.result, x.recovery); response.destroy();
      await expect(scope.finish()).rejects.toThrow(/cleanup lost ACK/);
      expect(x.finished).toHaveBeenCalledOnce(); await retryNonDesktopChatOutputCleanup("brain");
    });
    await fetch(server.url).then(response => response.arrayBuffer()).catch(() => undefined); await server.settled;
    expect(x.finished).toHaveBeenCalledTimes(2); expect(x.ack).toHaveBeenCalledOnce();
    expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
  });

  it("cannot turn a shaped request/result/participant into socket or Core authority", async () => {
    const x = await fixture(), request = new IncomingMessage(new Socket()), response = new ServerResponse(request);
    expect(() => NetworkChatOutputScope.mobile(request, response, "brain", "logical-turn")).toThrow(/actual paired/);
    expect(() => x.core.attachNonDesktopParticipant({ result: x.result, terminal: true } as never)).toThrow(/private|closed|foreign/);
    const server = await http(async (req, res) => {
      const scope = NetworkChatOutputScope.mobile(req, res, "wrong-brain", "logical-turn");
      expect(() => scope.requireResult(x.result)).toThrow(/brain\/turn/); res.end("refused"); await scope.finish();
    });
    expect(await (await fetch(server.url)).text()).toBe("refused"); await server.settled; expect(x.finished).not.toHaveBeenCalled();
  });

  it("joins the actual paired Mobile route to early and terminal socket phases without leaving a Core producer open", async () => {
    const x = await fixture();
    class Actions extends EventEmitter {
      sendMobileTurn = vi.fn(async (_brainId: string, _input: string, _signal: AbortSignal, _turnId: string, admit: () => Promise<void>) => {
        await admit();
        const cohort = (await DesktopChatReplyCopies.issue(this, x.result))!;
        const event: ChatReplyCommittedStreamEvent = { type: "chat-reply-committed", id: "mobile-event", brainId: "brain", turnId: "logical-turn",
          sequence: 1, createdAt: "2026-10-29T00:00:00Z", humanMessage: x.result.humanMessage, brainMessage: x.result.brainMessage, pendingActions: 1 };
        cohort.bind(event); this.emit("stream", event); await cohort.emitted(); return x.result;
      });
      cancel = vi.fn(() => 0);
    }
    const actions = new Actions(), gateway = new MobileGateway({ root: x.f.root, list: async () => [],
      get: async () => ({ readiness: { state: "ready" } } as BrainDocument) },
      { ingestPaths: vi.fn(async () => []), ...x.recovery }, actions, () => false,
      async () => ({ diskTotalBytes: 500 * 1024 ** 3, diskFreeBytes: 128 * 1024 ** 3 }));
    closes.push(async () => { await gateway.stop(); });
    const pairing = await gateway.startPairing({ allowLan: false }), base = `http://127.0.0.1:${pairing.port}`;
    const paired = await fetch(`${base}/v1/pair`, { method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ code: pairing.code, deviceName: "component fixture" }) });
    const { token } = await paired.json() as { token: string };
    const response = await fetch(`${base}/v1/brains/brain/chat`, { method: "POST",
      headers: { "content-type": "application/json", authorization: `Bearer ${token}` },
      body: JSON.stringify({ input: "synthetic owned source", turnId: "logical-turn" }) });
    expect(response.status).toBe(200);
    const lines = (await response.text()).trimEnd().split("\n").map(line => JSON.parse(line));
    expect(lines.map(line => line.type)).toEqual(["stream", "result"]);
    expect(lines[0].event.brainMessage.content).toBe(x.result.brainMessage.content);
    expect(lines[1].brainMessage.content).toBe(x.result.brainMessage.content);
    expect(lines[1].actionEvents[0].execution.output).toBeUndefined();
    await vi.waitFor(() => expect(x.finished).toHaveBeenCalledOnce());
    expect(actions.sendMobileTurn).toHaveBeenCalledOnce(); expect(x.ack).toHaveBeenCalledOnce();
    expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
  });

  it("rejects getters/cycles before metadata copying and keeps Core callback ownership until a finite scalar cleanup", async () => {
    const x = await fixture();
    const cycle: Record<string, unknown> = {}; cycle.self = cycle;
    Object.assign(x.result.brain, { cycle });
    let invoked = false;
    await expect(consumeInternalChatOutput("clock", x.result, x.recovery, async () => { invoked = true; return { committed: true, detail: "no" }; }))
      .rejects.toThrow(/cyclic/);
    expect(invoked).toBe(false); expect(x.finished).toHaveBeenCalledOnce();
    const y = await fixture(); Object.defineProperty(y.result.brain, "hiddenEffect", { enumerable: true,
      get() { throw new Error("getter invoked"); } });
    await expect(consumeInternalChatOutput("clock", y.result, y.recovery, async () => ({ committed: true, detail: "no" })))
      .rejects.toThrow(/getter/);
    expect(y.finished).toHaveBeenCalledOnce();
  });

  it("joins the existing Clock wake composition through its actual scalar-status callback before Core closes", async () => {
    const x = await fixture(); let release!: () => void;
    // The actual collector uses millisecond wall time. Retirement requires a
    // genuinely later sample, not another same-tick fixture invocation.
    x.f.registry.setRuntimeResidencyCollector(async () => {
      await new Promise<void>(resolve => setTimeout(resolve, 2));
      return (await x.f.measure()).residency;
    });
    const gate = new Promise<void>(resolve => { release = resolve; });
    const query = vi.fn(async () => { await gate; return { status: "committed", receipt: { committedAt: "2026-10-29T00:00:00Z" } }; });
    const actions = Object.assign(new EventEmitter(), { send: vi.fn(async () => x.result), isBusy: () => false });
    const clock = createClockRuntime({ repository: { brainDirectory: () => x.f.brainDirectory, get: vi.fn() },
      service: { ...x.recovery, queryNativeTurnStatus: query, addInstanceRecoveryBoundary: vi.fn(), onInstanceLifecycle: vi.fn(),
        instanceLifecycle: { isLoaded: () => true, canRun: () => true }, listToolPermissions: vi.fn(), loadInstance: vi.fn(), requireRuntimeAdmissionOpen: vi.fn() },
      actions, tools: { setClockService: vi.fn() }, isLearning: () => false, notify: vi.fn(), onError: vi.fn()
    } as unknown as Parameters<typeof createClockRuntime>[0]);
    const runtime = clock as unknown as { options: { wake(occurrence: unknown): Promise<{ committed: boolean; detail: string }> } };
    const pending = runtime.options.wake({ brainId: "brain", input: "existing authorized wake", turnId: "logical-turn" });
    await vi.waitFor(() => expect(query).toHaveBeenCalledOnce()); expect(x.finished).not.toHaveBeenCalled();
    release(); expect(await pending).toEqual({ committed: true, detail: "Native turn committed 2026-10-29T00:00:00Z." });
    expect(actions.send).toHaveBeenCalledOnce(); expect(x.finished).toHaveBeenCalledOnce();
    expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
  });

  it("detects reentrant source mutation at the FIRST new scratch reservation before the scalar callback", async () => {
    const x = await fixture(), before = x.result.brainMessage.content;
    let readings = 0;
    x.f.onReading(async () => {
      if (++readings === 1) x.result.actionEvents![0]!.action.arguments = { changedDuringFirstReserve: true };
    });
    const consume = vi.fn(async () => ({ committed: true, detail: "must not consume changed metadata" }));
    await expect(consumeInternalChatOutput("clock", x.result, x.recovery, consume)).rejects.toThrow(/source changed/);
    expect(readings).toBeGreaterThanOrEqual(1); expect(consume).not.toHaveBeenCalled();
    expect(x.recovery.holdChatOutputForPresentation).not.toHaveBeenCalled();
    expect(x.result.brainMessage.content).toBe(before); expect(x.ack).toHaveBeenCalledOnce();
    expect(x.finished).toHaveBeenCalledOnce();
    expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
  });

  it("pins the actual borrowed read workspace against retirement through a quota callback", async () => {
    const x = await fixture(); let checked = false;
    // Real later wall-clock sample, not an invented timestamp. The first
    // attempt reached the pin assertion but correctly refused same-ms cleanup.
    x.f.registry.setRuntimeResidencyCollector(async () => {
      await new Promise<void>(resolve => setTimeout(resolve, 2));
      return (await x.f.measure()).residency;
    });
    x.f.onReading(async () => {
      if (checked) return; checked = true;
      await expect(x.receiver.endAllocationPhase()).rejects.toThrow(/in-flight copy\/read scope/);
      x.core.requireResult(x.result);
    });
    const consume = vi.fn(async () => ({ committed: true, detail: "exact held source" }));
    await expect(consumeInternalChatOutput("clock", x.result, x.recovery, consume)).resolves.toEqual({ committed: true, detail: "exact held source" });
    expect(checked).toBe(true); expect(consume).toHaveBeenCalledOnce(); expect(x.finished).toHaveBeenCalledOnce();
    expect(x.ack).toHaveBeenCalledOnce();
    expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
  });
});
