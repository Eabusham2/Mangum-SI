import { EventEmitter } from "node:events";
import { describe, expect, it, vi } from "vitest";
import { BrainService } from "../src/main/brainService";
import { ChatActionController } from "../src/main/chatActionController";
import { EngineRequestError } from "../src/main/engineSupervisor";
import { checkedIdleOutputDelivery, checkedIdleOutputReceipt, checkedIdleOutputRetry, pendingIdleOutputDelivery,
  type IdleOutputDelivery } from "../src/main/idleOutputDelivery";
import type { IdleSpeechStreamEvent } from "../src/shared/idleSpeechStream";
import { withBrainWrite } from "../src/main/brainWriteCoordinator";

const brainId = "idle-result-fixture", jobId = "a".repeat(32), traceId = "b".repeat(32), requestId = "original-idle-flight";
const target: IdleOutputDelivery = { format: "omni-idle-speech-result-delivery", version: 1, brainId,
  originalRequestId: requestId, jobId, resultSha256: "d".repeat(64) };
const content = " \nExact retained result €\t";
const result = () => ({ brainId, ran: true, idleDelivery: { ...target },
  trace: { id: traceId, createdAt: "2026-10-29T00:00:00.000Z", idleSpeech: {
    jobId, promptFree: true, cognitionRepeated: false, generatedTokens: 30, stopReason: "learned-boundary" } },
  actions: [{ kind: "talk", arguments: { message: content, idleJobId: jobId } }], metrics: { plasticityEvents: 5 } });
const pendingError = () => new EngineRequestError("original output retained", -32021, { outputDeliveryPending: true,
  recoverable: true, sourcePreserved: true, committed: true, cognitionRepeated: false, delivery: { ...target } });
const flight = (id = requestId) => ({ requestId: id, controller: new AbortController() });
const method = (BrainService.prototype as unknown as { idleCycleUnlocked(this: unknown, id: string, seconds: number, flight: unknown,
  publish?: (event: IdleSpeechStreamEvent) => void): Promise<unknown> }).idleCycleUnlocked;
function fixture() {
  const doc = { id: brainId, readiness: { state: "ready" }, config: {}, messages: [] as Array<{ id: string; content: string }>,
    journal: [] as Array<{ id: string }>, counters: { plasticityEvents: 0 } };
  const save = vi.fn(async () => doc);
  const engine = Object.assign(new EventEmitter(), { request: vi.fn(async () => result()),
    requestIdleOutputDelivery: vi.fn(async () => result()),
    acknowledgeIdleOutputDelivery: vi.fn(async (_target: IdleOutputDelivery, _storagePath: string, _signal: AbortSignal) => {}),
    endIdleOutputReceive: vi.fn(async (_target: IdleOutputDelivery) => {}),
    retireFailedIdleOutputReceive: vi.fn(async (_target: IdleOutputDelivery) => false) });
  const owner = { repository: { get: vi.fn(async () => doc), brainDirectory: () => "/inert-already-loaded-source", save },
    instanceLifecycle: { canRun: () => true }, preflightStart: vi.fn(), neuralToolSchemas: () => [],
    pendingIdleDeliveries: new Map(), engine };
  return { owner, doc, save, engine };
}

describe("original idle result delivery, distinct from generation or tool retry", () => {
  it("keeps retry and host receipts closed and bound to the exact original request/job/digest", () => {
    expect(checkedIdleOutputDelivery(target, brainId)).toEqual(target);
    expect(pendingIdleOutputDelivery(pendingError(), brainId)).toEqual(target);
    expect(pendingIdleOutputDelivery(new Error("same words are not authority"), brainId)).toBeUndefined();
    const ack = { ...target, format: "omni-idle-speech-result-delivery-ack", result: result() };
    expect(checkedIdleOutputRetry(ack, target)).toEqual(result());
    expect(() => checkedIdleOutputRetry({ ...ack, resultSha256: "e".repeat(64) }, target)).toThrow(/another original/);
    expect(() => checkedIdleOutputDelivery({ ...target, version: true })).toThrow(/original/);
    expect(() => checkedIdleOutputDelivery({ ...target, result: result() })).toThrow(/original/);
    checkedIdleOutputReceipt({ ...target, format: "omni-idle-speech-result-receipt-ack", retired: true }, target);
    expect(() => checkedIdleOutputReceipt({ ...target, format: "omni-idle-speech-result-receipt-ack", retired: false }, target)).toThrow(/host receipt/);
  });

  it("acknowledges only after actual main save and never dispatches the already-projected talk again", async () => {
    const { owner, doc, save, engine } = fixture();
    engine.acknowledgeIdleOutputDelivery.mockImplementation(async received => {
      expect(received).toEqual(target);
      expect(save).toHaveBeenCalledOnce();
      expect(doc.messages).toHaveLength(1);
      expect(doc.messages[0]?.content).toBe(content);
    });
    await expect(method.call(owner, brainId, 0, flight())).resolves.toMatchObject({ ran: true, actions: [] });
    expect(engine.request).toHaveBeenCalledOnce();
    expect(engine.requestIdleOutputDelivery).not.toHaveBeenCalled();
    expect(engine.acknowledgeIdleOutputDelivery).toHaveBeenCalledOnce();
    expect(owner.pendingIdleDeliveries.get(brainId)).toMatchObject({ target, projected: true, workerReceipted: true });
    expect(doc.messages).toHaveLength(1);
    expect(doc.journal).toHaveLength(1);
  });

  it("recovers only the retained original result after an actual structured transport failure", async () => {
    const { owner, doc, save, engine } = fixture();
    engine.request.mockRejectedValueOnce(pendingError());
    await expect(method.call(owner, brainId, 0, flight())).rejects.toThrow(/retained/);
    expect(save).not.toHaveBeenCalled();
    expect(owner.pendingIdleDeliveries.get(brainId)).toMatchObject({ target, projected: false });
    await expect(method.call(owner, brainId, 0, flight("later-metadata-recovery"))).resolves.toMatchObject({ ran: true, actions: [] });
    expect(engine.request).toHaveBeenCalledOnce();
    expect(engine.requestIdleOutputDelivery).toHaveBeenCalledExactlyOnceWith(target, "/inert-already-loaded-source", expect.any(AbortSignal));
    expect(doc.messages).toHaveLength(1);
    expect(doc.messages[0]?.id).toBe(jobId);
    expect(owner.pendingIdleDeliveries.get(brainId)).toMatchObject({ target, projected: true, workerReceipted: true });
  });

  it("retries a lost host acknowledgement without another result fetch, save, or idle cycle", async () => {
    const { owner, doc, save, engine } = fixture();
    engine.acknowledgeIdleOutputDelivery.mockRejectedValueOnce(new Error("lost host acknowledgement"));
    await expect(method.call(owner, brainId, 0, flight())).rejects.toThrow(/lost host/);
    expect(owner.pendingIdleDeliveries.get(brainId)).toMatchObject({ target, projected: true });
    await expect(method.call(owner, brainId, 0, flight("receipt-only-recovery"))).resolves.toEqual({ brainId, ran: false, actions: [] });
    expect(engine.request).toHaveBeenCalledOnce();
    expect(engine.requestIdleOutputDelivery).not.toHaveBeenCalled();
    expect(save).toHaveBeenCalledOnce();
    expect(engine.acknowledgeIdleOutputDelivery).toHaveBeenCalledTimes(2);
    expect(doc.messages).toHaveLength(1);
  });

  it("finishes the original visible idle job after recovery without inventing a new sampled stream", async () => {
    const { owner, engine } = fixture();
    const values: IdleSpeechStreamEvent[] = [];
    engine.request.mockImplementationOnce(async () => {
      engine.emit("event", { type: "idle-speech-start", brainId, streamId: jobId, data: {
        requestId, jobId, traceId, promptFree: true, presentation: { sequence: 0, utf8Bytes: 0, outputTokens: 0,
          sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" } } });
      engine.emit("event", { type: "idle-speech-token", brainId, streamId: jobId, data: {
        requestId, jobId, traceId, sequence: 1, utf8Offset: 0, delta: content, outputTokens: 29 } });
      throw pendingError();
    });
    await expect(method.call(owner, brainId, 0, flight(), event => values.push(event))).rejects.toThrow(/retained/);
    expect(values.at(-1)).toMatchObject({ type: "idle-speech-state", state: "failed", requestId, jobId });
    const sampled = values.filter(value => value.type === "idle-speech-token").length;
    await method.call(owner, brainId, 0, flight("receive-old-result"), event => values.push(event));
    expect(values.at(-1)).toMatchObject({ type: "idle-speech-state", state: "complete", requestId, jobId, sequence: 1, durable: true });
    expect(values.filter(value => value.type === "idle-speech-token")).toHaveLength(sampled);
  });

  it("does not duplicate the original indexed message or journal when a main save must retry", async () => {
    const { owner, doc, save, engine } = fixture();
    save.mockRejectedValueOnce(new Error("main save interrupted"));
    await expect(method.call(owner, brainId, 0, flight())).rejects.toThrow(/main save/);
    expect(engine.acknowledgeIdleOutputDelivery).not.toHaveBeenCalled();
    expect(doc.messages).toHaveLength(1); // The cached document can outlive its failed save.
    await method.call(owner, brainId, 0, flight("exact-result-after-save-failure"));
    expect(engine.request).toHaveBeenCalledOnce();
    expect(engine.requestIdleOutputDelivery).toHaveBeenCalledOnce();
    expect(doc.messages).toHaveLength(1);
    expect(doc.journal).toHaveLength(1);
    expect(doc.messages[0]?.content).toBe(content);
    expect(engine.acknowledgeIdleOutputDelivery).toHaveBeenCalledOnce();
  });

  it("ends receive custody only after the actual private frame returns a small result and both projections acknowledge", async () => {
    const { owner, save, engine } = fixture();
    let privateReturned = false;
    const service = Object.assign(owner, { idleFlights: new Map(), idleCycleUnlocked: async (id: string, seconds: number,
      currentFlight: unknown, publish?: (event: IdleSpeechStreamEvent) => void) => {
      const value = await method.call(owner, id, seconds, currentFlight, publish) as { actions: unknown[]; idleDelivery?: unknown };
      expect(value.actions).toEqual([]); expect(value.idleDelivery).toBeUndefined();
      privateReturned = true;
      return value;
    } });
    engine.request.mockImplementation(async (...args: unknown[]) => ({ ...result(), idleDelivery: { ...target,
      originalRequestId: (args[5] as { requestId: string }).requestId } }));
    engine.endIdleOutputReceive.mockImplementation(async received => {
      expect(privateReturned).toBe(true);
      expect(save).toHaveBeenCalledOnce();
      expect(engine.acknowledgeIdleOutputDelivery).toHaveBeenCalledExactlyOnceWith(received,
        "/inert-already-loaded-source", expect.any(AbortSignal));
      expect(owner.pendingIdleDeliveries.get(brainId)).toMatchObject({ projected: true, workerReceipted: true });
    });
    await expect(BrainService.prototype.idleCycle.call(service as never, brainId, 0)).resolves.toMatchObject({ ran: true, actions: [] });
    expect(engine.endIdleOutputReceive).toHaveBeenCalledOnce();
    expect(owner.pendingIdleDeliveries.size).toBe(0);
    expect(service.idleFlights.size).toBe(0);
  });

  it("retries only receive retirement after its cleanup fails, without another projection, worker receipt or cognition", async () => {
    const { owner, save, engine } = fixture();
    const service = Object.assign(owner, { idleFlights: new Map(), idleCycleUnlocked: method });
    engine.request.mockImplementation(async (...args: unknown[]) => ({ ...result(), idleDelivery: { ...target,
      originalRequestId: (args[5] as { requestId: string }).requestId } }));
    engine.endIdleOutputReceive.mockRejectedValueOnce(new Error("receive forecast cleanup retained"));
    await expect(BrainService.prototype.idleCycle.call(service as never, brainId, 0)).rejects.toThrow(/cleanup retained/);
    expect(owner.pendingIdleDeliveries.get(brainId)).toMatchObject({ projected: true, workerReceipted: true });
    await expect(BrainService.prototype.idleCycle.call(service as never, brainId, 0)).resolves.toEqual({ brainId, ran: false, actions: [] });
    expect(engine.request).toHaveBeenCalledOnce();
    expect(engine.requestIdleOutputDelivery).not.toHaveBeenCalled();
    expect(save).toHaveBeenCalledOnce();
    expect(engine.acknowledgeIdleOutputDelivery).toHaveBeenCalledOnce();
    expect(engine.endIdleOutputReceive).toHaveBeenCalledTimes(2);
    expect(owner.pendingIdleDeliveries.size).toBe(0);
  });

  it("keeps the same brain writer until receive retirement settles before a later lifecycle writer", async () => {
    const { owner, engine } = fixture();
    const service = Object.assign(owner, { idleFlights: new Map(), idleCycleUnlocked: method });
    engine.request.mockImplementation(async (...args: unknown[]) => ({ ...result(), idleDelivery: { ...target,
      originalRequestId: (args[5] as { requestId: string }).requestId } }));
    let release!: () => void;
    engine.endIdleOutputReceive.mockImplementation(() => new Promise<void>(resolve => { release = resolve; }));
    const idle = BrainService.prototype.idleCycle.call(service as never, brainId, 0);
    await vi.waitFor(() => expect(engine.endIdleOutputReceive).toHaveBeenCalledOnce());
    let laterWriter = false;
    const later = withBrainWrite(owner.repository as never, brainId, async () => { laterWriter = true; });
    await new Promise(resolve => setTimeout(resolve, 1));
    expect(laterWriter).toBe(false);
    release();
    await idle; await later;
    expect(laterWriter).toBe(true);
  });

  it("retires an actual failed-projection receive only after its private frame unwinds and before reacquiring the same result", async () => {
    const { owner, doc, save, engine } = fixture();
    let privateUnwound = false, release!: () => void;
    const service = Object.assign(owner, { idleFlights: new Map(), idleCycleUnlocked: async (id: string, seconds: number,
      currentFlight: unknown, publish?: (event: IdleSpeechStreamEvent) => void) => {
      try { return await method.call(owner, id, seconds, currentFlight, publish); }
      finally { privateUnwound = true; }
    } });
    let originalTarget = target;
    engine.request.mockImplementation(async (...args: unknown[]) => {
      originalTarget = { ...target, originalRequestId: (args[5] as { requestId: string }).requestId };
      return { ...result(), idleDelivery: originalTarget };
    });
    engine.requestIdleOutputDelivery.mockImplementation(async () => ({ ...result(), idleDelivery: originalTarget }));
    save.mockRejectedValueOnce(new Error("main save interrupted before receipt"));
    engine.retireFailedIdleOutputReceive.mockImplementationOnce(async received => {
      expect(privateUnwound).toBe(true); expect(received).toEqual(originalTarget);
      expect(engine.acknowledgeIdleOutputDelivery).not.toHaveBeenCalled();
      await new Promise<void>(resolve => { release = resolve; }); return true;
    });
    const idle = BrainService.prototype.idleCycle.call(service as never, brainId, 0);
    const failed = expect(idle).rejects.toThrow(/main save interrupted/);
    await vi.waitFor(() => expect(engine.retireFailedIdleOutputReceive).toHaveBeenCalledOnce());
    let laterWriter = false;
    const later = withBrainWrite(owner.repository as never, brainId, async () => { laterWriter = true; });
    await new Promise(resolve => setTimeout(resolve, 1));
    expect(laterWriter).toBe(false); expect(engine.requestIdleOutputDelivery).not.toHaveBeenCalled();
    release(); await failed; await later;
    expect(owner.pendingIdleDeliveries.get(brainId)).toMatchObject({ projected: false, receiveCleanupPending: false });
    await expect(BrainService.prototype.idleCycle.call(service as never, brainId, 0)).resolves.toMatchObject({ ran: true, actions: [] });
    expect(engine.request).toHaveBeenCalledOnce(); expect(engine.requestIdleOutputDelivery).toHaveBeenCalledOnce();
    expect(engine.acknowledgeIdleOutputDelivery).toHaveBeenCalledOnce(); expect(engine.endIdleOutputReceive).toHaveBeenCalledOnce();
    expect(doc.messages).toHaveLength(1); expect(doc.journal).toHaveLength(1);
  });

  it("retries failed receive cleanup before any new result fetch or worker receipt", async () => {
    const { owner, save, engine } = fixture();
    const service = Object.assign(owner, { idleFlights: new Map(), idleCycleUnlocked: method });
    let originalTarget = target;
    engine.request.mockImplementation(async (...args: unknown[]) => {
      originalTarget = { ...target, originalRequestId: (args[5] as { requestId: string }).requestId };
      return { ...result(), idleDelivery: originalTarget };
    });
    engine.requestIdleOutputDelivery.mockImplementation(async () => ({ ...result(), idleDelivery: originalTarget }));
    save.mockRejectedValueOnce(new Error("original save failure"));
    engine.retireFailedIdleOutputReceive.mockRejectedValueOnce(new Error("cleanup retained once"))
      .mockRejectedValueOnce(new Error("cleanup retained twice")).mockResolvedValueOnce(true);
    await expect(BrainService.prototype.idleCycle.call(service as never, brainId, 0)).rejects.toThrow(/allocation awaits cleanup/);
    expect(owner.pendingIdleDeliveries.get(brainId)).toMatchObject({ projected: false, receiveCleanupPending: true });
    await expect(BrainService.prototype.idleCycle.call(service as never, brainId, 0)).rejects.toThrow(/cleanup retained twice/);
    expect(engine.requestIdleOutputDelivery).not.toHaveBeenCalled(); expect(engine.acknowledgeIdleOutputDelivery).not.toHaveBeenCalled();
    expect(save).toHaveBeenCalledOnce();
    await expect(BrainService.prototype.idleCycle.call(service as never, brainId, 0)).resolves.toMatchObject({ ran: true, actions: [] });
    expect(engine.retireFailedIdleOutputReceive).toHaveBeenCalledTimes(3);
    expect(engine.request).toHaveBeenCalledOnce(); expect(engine.requestIdleOutputDelivery).toHaveBeenCalledOnce();
    expect(save).toHaveBeenCalledTimes(2); expect(owner.pendingIdleDeliveries.size).toBe(0);
  });

  it("returns only a closed status through the actual Ponder caller even when original idle metadata is large", async () => {
    const { owner, doc, engine } = fixture();
    const service = Object.assign(owner, { idleFlights: new Map(), idleCycleUnlocked: method });
    const metadata = { ground_up_training_manifest: { retainedSource: "x".repeat(1024 * 1024) } };
    engine.request.mockImplementation(async (...args: unknown[]) => ({ ...result(), runtimeCard: metadata,
      trace: { ...result().trace, originalRichMetadata: metadata },
      idleDelivery: { ...target, originalRequestId: (args[5] as { requestId: string }).requestId } }));
    const execute = (ChatActionController.prototype as unknown as { executeAction(this: unknown,
      event: unknown, update: () => void): Promise<unknown> }).executeAction;
    const actionEvent = { brainId, action: { kind: "ponder", arguments: {} }, state: "pending" };
    const output = await execute.call({ service: { idleCycle: (id: string, seconds: number) =>
      BrainService.prototype.idleCycle.call(service as never, id, seconds) } }, actionEvent, () => {});
    expect(output).toEqual({ internal: true, kind: "ponder", cognition: { brainId, ran: true, actions: [] } });
    expect(actionEvent.state).toBe("complete"); expect(doc.messages[0]?.content).toBe(content);
    expect(metadata.ground_up_training_manifest.retainedSource).toHaveLength(1024 * 1024);
    expect(engine.endIdleOutputReceive).toHaveBeenCalledOnce();
  });

  it("refuses non-speech effects in the result-delivery lane before main projection or acknowledgement", async () => {
    const { owner, save, engine } = fixture();
    engine.request.mockResolvedValueOnce({ ...result(), actions: [{ kind: "tool", arguments: { message: "not speech", idleJobId: jobId } }] });
    await expect(method.call(owner, brainId, 0, flight())).rejects.toThrow(/external effects/);
    expect(save).not.toHaveBeenCalled();
    expect(engine.acknowledgeIdleOutputDelivery).not.toHaveBeenCalled();
    expect(owner.pendingIdleDeliveries.get(brainId)).toMatchObject({ target, projected: false });
  });
});
