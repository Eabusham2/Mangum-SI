import { createHash } from "node:crypto";
import { EventEmitter } from "node:events";
import { describe, expect, it, vi } from "vitest";
import { BrainService } from "../src/main/brainService";
import { ChatActionController } from "../src/main/chatActionController";
import { IdleSpeechStreamRelay, createIdleSpeechSubscription, IdleSpeechSubscriptionOwner } from "../src/main/idleSpeechStream";
import { applyIdleSpeechEvent, retireCommittedIdleSpeech, type IdleSpeechView } from "../src/renderer/src/idleSpeechPresentation";
import type { EngineEvent } from "../src/main/engineSupervisor";
import type { IdleSpeechStreamEvent } from "../src/shared/idleSpeechStream";

const jobId = "a".repeat(32), traceId = "b".repeat(32), requestId = "actual-idle-request", brainId = "actual-brain";
const sha = (value: string): string => createHash("sha256").update(value, "utf8").digest("hex");
const event = (type: string, fields: Record<string, unknown>): EngineEvent => ({ type, brainId, streamId: jobId,
  data: { requestId, jobId, traceId, ...fields } });
const start = (text: string, sequence = 3, outputTokens = Buffer.byteLength(text, "utf8")): EngineEvent => event("idle-speech-start", {
  promptFree: true, presentation: { sequence, utf8Bytes: Buffer.byteLength(text, "utf8"), outputTokens, sha256: sha(text) }
});
const prefix = (text: string, delta: string, offset: number, complete = false): EngineEvent => event("idle-speech-prefix", {
  sequence: 3, utf8Offset: offset, delta, publishedUtf8Bytes: Buffer.byteLength(text, "utf8"), prefixSha256: sha(text), complete
});

describe("exact prompt-free live/reconstructed speech presentation", () => {
  it("reconstructs exact UTF8 under the original job without emitting sampled-token events or duplicating the view", () => {
    const emitted: IdleSpeechStreamEvent[] = [];
    let view: Record<string, IdleSpeechView> = {};
    const relay = new IdleSpeechStreamRelay(brainId, requestId, value => { emitted.push(value); view = applyIdleSpeechEvent(view, value); });
    const text = " \n€ exact prefix\t";
    relay.consume(start(text));
    relay.consume(prefix(text, " \n€", 0));
    expect(view[jobId]?.content).toBe(""); // Unverified reconstruction is not presented as accepted bytes.
    relay.consume(prefix(text, " exact prefix\t", Buffer.byteLength(" \n€", "utf8")));
    relay.consume(prefix(text, "", Buffer.byteLength(text, "utf8"), true));
    expect(view[jobId]?.content).toBe(text);
    expect(Object.keys(view)).toEqual([jobId]);
    expect(emitted.some(value => value.type === "idle-speech-token")).toBe(false);
    relay.consume(event("idle-speech-token", { sequence: 4, utf8Offset: Buffer.byteLength(text, "utf8"), delta: "!", outputTokens: 21 }));
    expect(view[jobId]?.content).toBe(text + "!");
    relay.finish("paused", true);
    expect(view[jobId]?.state).toBe("paused");
    const before = view;
    view = retireCommittedIdleSpeech(view, new Set(["unrelated-human-turn"]));
    expect(view).toBe(before);
    expect(retireCommittedIdleSpeech(view, new Set([jobId]))).toEqual({});
  });

  it("rejects changed-source/oversized/out-of-order/checksum prefixes before hydration becomes visible", () => {
    const text = "exact";
    const relay = new IdleSpeechStreamRelay(brainId, requestId);
    relay.consume(start(text));
    expect(() => relay.consume(prefix(text, "x", 1))).toThrow(/ordered source/);
    expect(() => relay.consume(prefix(text, "x".repeat(4097), 0))).toThrow(/bounded/);
    expect(() => relay.consume(event("idle-speech-prefix", { sequence: 3, utf8Offset: 0, delta: "wrong",
      publishedUtf8Bytes: 5, prefixSha256: sha(text), complete: false, traceId: "c".repeat(32) }))).toThrow(/another invocation/);
    relay.consume(prefix(text, "wrong", 0));
    expect(() => relay.consume(prefix(text, "", 5, true))).toThrow(/checksum/);
  });

  it("ignores another request and rejects sampled output before prefix verification", () => {
    const values: IdleSpeechStreamEvent[] = [];
    const relay = new IdleSpeechStreamRelay(brainId, requestId, value => values.push(value));
    relay.consume({ ...start("x"), data: { ...(start("x").data as object), requestId: "another-request" } });
    expect(values).toEqual([]);
    relay.consume(start("x"));
    expect(() => relay.consume(event("idle-speech-token", { sequence: 4, utf8Offset: 1, delta: "y", outputTokens: 2 }))).toThrow(/frontier/);
  });

  it("same-job reconstruction replaces only verified prefix while a stale request cannot erase the current stream", () => {
    let view: Record<string, IdleSpeechView> = {};
    const old = new IdleSpeechStreamRelay(brainId, requestId, value => { view = applyIdleSpeechEvent(view, value); });
    old.consume(start("", 0, 0));
    old.consume(event("idle-speech-token", { sequence: 1, utf8Offset: 0, delta: "A", outputTokens: 1 }));
    old.finish("paused", true);
    const later = new IdleSpeechStreamRelay(brainId, "reopened", value => { view = applyIdleSpeechEvent(view, value); });
    const retarget = (value: EngineEvent): EngineEvent => ({ ...value, data: { ...(value.data as object), requestId: "reopened" } });
    later.consume(retarget(start("A")));
    expect(view[jobId]?.content).toBe("A");
    later.consume(retarget(prefix("A", "A", 0)));
    later.consume(retarget(prefix("A", "", 1, true)));
    expect(view[jobId]?.content).toBe("A");
    old.finish("failed");
    expect(view[jobId]?.state).toBe("speaking");
  });

  it("actual service request relays live events and preserves whitespace through ordinary idle completion", async () => {
    // Constructor-free metadata/transport fixture, not learned-parent proof.
    const doc = { readiness: { state: "ready" }, config: {}, messages: [] as Array<{ content: string }>, journal: [] };
    const engine = Object.assign(new EventEmitter(), { request: vi.fn(async (...args: unknown[]) => {
      const context = args[5] as { requestId: string };
      expect(context.requestId).toBe(requestId);
      engine.emit("event", start("", 0, 0));
      engine.emit("event", event("idle-speech-token", { sequence: 1, utf8Offset: 0, delta: " \nexact\t", outputTokens: 8 }));
      return { brainId, ran: true, trace: { id: traceId, createdAt: "2026-10-28T00:00:00.000Z",
        idleSpeech: { jobId, promptFree: true, cognitionRepeated: false, generatedTokens: 9, stopReason: "learned-boundary" } },
        actions: [{ kind: "talk", arguments: { message: " \nexact\t", idleJobId: jobId } }] };
    }) });
    const owner = { repository: { get: vi.fn(async () => doc), brainDirectory: () => "/no-engine", save: vi.fn() },
      instanceLifecycle: { canRun: () => true }, preflightStart: vi.fn(), neuralToolSchemas: () => [], engine };
    const method = (BrainService.prototype as unknown as { idleCycleUnlocked(this: unknown, id: string, seconds: number,
      flight: unknown, publish?: (event: IdleSpeechStreamEvent) => void): Promise<unknown> }).idleCycleUnlocked;
    const values: IdleSpeechStreamEvent[] = [];
    await method.call(owner, brainId, 0, { requestId, controller: new AbortController() }, value => values.push(value));
    expect(values.map(value => value.type)).toEqual(["idle-speech-start", "idle-speech-token", "idle-speech-state"]);
    expect(values.at(-1)).toMatchObject({ state: "complete", jobId });
    expect(doc.messages[0]?.content).toBe(" \nexact\t");
    expect(engine.listenerCount("event")).toBe(0);
  });

  it("existing action controller forwards the distinct idle stream without inventing a human turn or tool execution", async () => {
    const relayValues: IdleSpeechStreamEvent[] = [];
    const relay = new IdleSpeechStreamRelay(brainId, requestId, value => relayValues.push(value));
    relay.consume(start("", 0, 0));
    relay.consume(event("idle-speech-token", { sequence: 1, utf8Offset: 0, delta: "A", outputTokens: 1 }));
    relay.finish("paused", true);
    const idleCycle = vi.fn(async (_id: string, _seconds?: number, publish?: (event: IdleSpeechStreamEvent) => void) => {
      for (const value of relayValues) publish?.(value);
      return { brainId, ran: false, reason: "idle-speech-paused" as const, actions: [] };
    });
    const tools = { execute: vi.fn(), cancel: vi.fn(() => 0) };
    const controller = new ChatActionController({ chat: vi.fn(), idleCycle }, tools, { start: vi.fn() });
    const forwarded: IdleSpeechStreamEvent[] = [];
    controller.on("stream", value => forwarded.push(value));
    await controller.idle(brainId, 0);
    expect(forwarded).toEqual(relayValues);
    expect(tools.execute).not.toHaveBeenCalled();
    expect(forwarded.every(value => value.turnId === jobId && value.promptFree)).toBe(true);
  });

  it("reattaches mid-flight to the same observed prefix digest instead of caching unbounded response text in main", () => {
    let current: Record<string, IdleSpeechView> = {};
    const relay = new IdleSpeechStreamRelay(brainId, requestId, value => { current = applyIdleSpeechEvent(current, value); });
    relay.consume(start("", 0, 0));
    for (const [index, delta] of [..."ABC"].entries()) relay.consume(event("idle-speech-token", {
      sequence: index + 1, utf8Offset: index, delta, outputTokens: index + 1 }));
    current = {}; // A newly attached renderer missed the earlier live events.
    expect(() => relay.consume(start("ABD", 3, 3))).toThrow(/already-published source/);
    relay.consume(start("ABC", 3, 3));
    relay.consume(prefix("ABC", "ABC", 0));
    expect(current[jobId]?.content).toBe("");
    relay.consume(prefix("ABC", "", 3, true));
    relay.consume(event("idle-speech-token", { sequence: 4, utf8Offset: 3, delta: "D", outputTokens: 4 }));
    expect(current[jobId]?.content).toBe("ABCD");
    expect(Object.keys(current)).toEqual([jobId]);
  });

  it("main targets only its actual idle flight from a live issued renderer subscription", async () => {
    const request = vi.fn(async () => ({ requested: true }));
    const owner = { idleFlights: new Map([[brainId, { requestId, controller: new AbortController() }]]),
      engine: { requestIdleSpeechPresentation: request } };
    const method = BrainService.prototype.attachIdleSpeechPresentation;
    const sender = { id: 7, isDestroyed: () => false };
    const subscription = createIdleSpeechSubscription(sender, brainId);
    await expect(method.call(owner as never, brainId, subscription)).resolves.toEqual({ requested: true });
    expect(request).toHaveBeenCalledExactlyOnceWith(brainId, requestId);
    await expect(method.call(owner as never, brainId, Object.create(IdleSpeechSubscriptionOwner.prototype))).rejects.toThrow(/subscription/);
    subscription.close();
    await expect(method.call(owner as never, brainId, subscription)).rejects.toThrow(/current/);
    const cold = createIdleSpeechSubscription(sender, "unloaded");
    await expect(method.call(owner as never, "unloaded", cold)).resolves.toEqual({ requested: false });
    expect(request).toHaveBeenCalledTimes(1);
  });

  it("saved projection binds a main-minted read to the original job/hash and suppresses a superseded subscriber", async () => {
    let finish!: (value: { found: boolean }) => void;
    const read = vi.fn((_brainId: string, _path: string, _readId: string, _signal: AbortSignal) =>
      new Promise<{ found: boolean }>(resolve => { finish = resolve; }));
    const engine = Object.assign(new EventEmitter(), { requestSavedIdleSpeechPresentation: read });
    const owner = { idleFlights: new Map(), instanceLifecycle: { canRun: () => true },
      repository: { brainDirectory: () => "/exact-main-source" }, engine };
    const subscriber = createIdleSpeechSubscription({ id: 7, isDestroyed: () => false }, brainId);
    const values: IdleSpeechStreamEvent[] = [];
    const method = BrainService.prototype.attachIdleSpeechPresentation;
    const attached = method.call(owner as never, brainId, subscriber, value => values.push(value));
    expect(read).toHaveBeenCalledOnce();
    const readId = read.mock.calls[0]![2];
    expect(readId).toMatch(/^idle-display-/);
    const retarget = (value: EngineEvent): EngineEvent => ({ ...value, data: { ...(value.data as object), requestId: readId } });
    engine.emit("event", retarget(start("exact")));
    engine.emit("event", retarget(prefix("exact", "exact", 0)));
    engine.emit("event", retarget(prefix("exact", "", 5, true)));
    finish({ found: true });
    await expect(attached).resolves.toEqual({ requested: true });
    expect(values.at(-1)).toMatchObject({ type: "idle-speech-state", state: "paused", durable: true, jobId, traceId });
    expect(engine.listenerCount("event")).toBe(0);
    values.length = 0;
    const later = method.call(owner as never, brainId, subscriber, value => values.push(value));
    const staleReadId = read.mock.calls[1]![2];
    subscriber.close();
    engine.emit("event", { ...start("exact"), data: { ...(start("exact").data as object), requestId: staleReadId } });
    finish({ found: true });
    await expect(later).rejects.toThrow(/subscription/);
    expect(values).toEqual([]);
    expect(engine.listenerCount("event")).toBe(0);
  });
});
