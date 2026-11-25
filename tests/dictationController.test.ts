import { afterEach, describe, expect, it, vi } from "vitest";
import type { LiveVoiceRecognitionAdapter, LiveVoiceRecognitionHandlers, LiveVoiceRecognitionSession } from "../src/shared/liveVoice";
import { DictationController, type DictationState } from "../src/renderer/src/dictationController";

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((accept, fail) => { resolve = accept; reject = fail; });
  return { promise, resolve, reject };
}

function requiredEntry<T>(entries: readonly T[], index: number, label: string): T {
  const entry = entries[index];
  if (entry === undefined) throw new Error(`Missing ${label} fixture at index ${index}.`);
  return entry;
}

function fixture(options: { pending?: boolean; available?: boolean } = {}) {
  const sessions: LiveVoiceRecognitionSession[] = [];
  const handlers: LiveVoiceRecognitionHandlers[] = [];
  const pending = deferred<LiveVoiceRecognitionSession>();
  const start = vi.fn((value: LiveVoiceRecognitionHandlers) => {
    handlers.push(value);
    const session = { stop: vi.fn(), abort: vi.fn() };
    sessions.push(session);
    return options.pending ? pending.promise : session;
  });
  const recognition: LiveVoiceRecognitionAdapter = { available: options.available ?? true, start };
  const states: Readonly<DictationState>[] = [];
  const complete = vi.fn();
  const controller = new DictationController({ recognition, onUpdate: state => states.push(state), onComplete: complete, finalizationTimeoutMs: 100 });
  return {
    controller, start, complete, states, pending,
    session: (index = 0) => requiredEntry(sessions, index, "recognition session"),
    handler: (index = 0) => requiredEntry(handlers, index, "recognition handlers")
  };
}

afterEach(() => vi.useRealTimers());

describe("explicit dictation controller", () => {
  it("starts recognition inside the gesture and waits for late final text before completing", () => {
    const f = fixture();
    f.controller.start("draft");
    expect(f.start).toHaveBeenCalledOnce();
    expect(f.controller.snapshot()).toMatchObject({ phase: "listening", starting: false, mode: "draft" });
    f.handler().onInterim("hello wor");
    f.controller.stop();
    expect(f.session().stop).toHaveBeenCalledOnce();
    expect(f.complete).not.toHaveBeenCalled();
    f.handler().onFinal({ transcript: "hello world" });
    expect(f.complete).not.toHaveBeenCalled();
    f.handler().onEnd();
    expect(f.complete).toHaveBeenCalledExactlyOnceWith("hello world", "draft");
    expect(f.controller.snapshot()).toMatchObject({ phase: "idle", transcript: "hello world" });
  });

  it("stops the eventual session when a short hold releases before async start resolves", async () => {
    const f = fixture({ pending: true });
    f.controller.start("send");
    f.controller.stop();
    expect(f.controller.snapshot()).toMatchObject({ phase: "stopping", starting: true });
    f.pending.resolve(f.session());
    await Promise.resolve();
    expect(f.session().stop).toHaveBeenCalledOnce();
    expect(f.controller.snapshot()).toMatchObject({ phase: "stopping", starting: false });
    f.handler().onFinal({ transcript: "short press" });
    f.handler().onEnd();
    expect(f.complete).toHaveBeenCalledExactlyOnceWith("short press", "send");
  });

  it("replaces interim hypotheses and appends new final chunks without duplicate interim text", () => {
    const f = fixture();
    f.controller.start();
    f.handler().onInterim("one");
    f.handler().onInterim("one two");
    expect(f.controller.snapshot().transcript).toBe("one two");
    f.handler().onFinal({ transcript: "one two" });
    expect(f.controller.snapshot().interimText).toBe("");
    f.handler().onFinal({ transcript: "  three\n four " });
    f.handler().onInterim("three four");
    f.handler().onEnd();
    expect(f.complete).toHaveBeenCalledExactlyOnceWith("one two three four", "draft");
  });

  it("keeps intentional repeated final chunks and uses interim only if no final was produced", () => {
    const f = fixture();
    f.controller.start();
    f.handler().onFinal({ transcript: "yes" });
    f.handler().onFinal({ transcript: "yes" });
    f.handler().onEnd();
    expect(f.complete).toHaveBeenLastCalledWith("yes yes", "draft");
    f.controller.start("send");
    f.handler(1).onInterim("interim only");
    f.handler(1).onEnd();
    expect(f.complete).toHaveBeenLastCalledWith("interim only", "send");
  });

  it("allows an empty normal end but never fabricates text", () => {
    const f = fixture();
    f.controller.start("send");
    f.handler().onEnd();
    expect(f.complete).toHaveBeenCalledExactlyOnceWith("", "send");
  });

  it("bounds stopping and preserves text without sending on timeout or stale onEnd", () => {
    vi.useFakeTimers();
    const f = fixture();
    f.controller.start("send");
    f.handler().onInterim("keep this draft");
    f.controller.stop();
    vi.advanceTimersByTime(100);
    expect(f.session().abort).toHaveBeenCalledOnce();
    expect(f.controller.snapshot()).toMatchObject({ phase: "idle", transcript: "keep this draft", error: expect.stringContaining("did not finish") });
    f.handler().onFinal({ transcript: "stale" });
    f.handler().onEnd();
    expect(f.complete).not.toHaveBeenCalled();
    expect(f.controller.snapshot().transcript).toBe("keep this draft");
  });

  it("aborts a session that resolves after its stop timeout", async () => {
    vi.useFakeTimers();
    const f = fixture({ pending: true });
    f.controller.start("send");
    f.controller.stop();
    vi.advanceTimersByTime(100);
    f.pending.resolve(f.session());
    await Promise.resolve();
    expect(f.session().abort).toHaveBeenCalledOnce();
    expect(f.session().stop).not.toHaveBeenCalled();
    expect(f.complete).not.toHaveBeenCalled();
  });

  it("reports recognition errors concisely and ignores abort's synchronous end", () => {
    const f = fixture();
    f.controller.start("send");
    vi.mocked(f.session().abort).mockImplementation(() => f.handler().onEnd());
    f.handler().onInterim("retained");
    f.handler().onError({ code: "not-allowed", message: "long vendor details" });
    expect(f.controller.snapshot()).toMatchObject({ phase: "idle", transcript: "retained", error: "Microphone permission was not granted." });
    expect(f.complete).not.toHaveBeenCalled();
  });

  it("handles rejected and thrown start without leaving a listening session", async () => {
    const f = fixture({ pending: true });
    f.controller.start();
    f.pending.reject(new DOMException("permission", "NotAllowedError"));
    await Promise.resolve();
    expect(f.controller.snapshot()).toMatchObject({ phase: "idle", error: "Microphone permission was not granted." });
    const g = fixture();
    g.start.mockImplementation(() => { throw new Error("vendor failure"); });
    g.controller.start();
    expect(g.controller.snapshot()).toMatchObject({ phase: "idle", error: "Speech recognition failed. Try again." });
    expect(g.complete).not.toHaveBeenCalled();
  });

  it("honestly reports unavailability without invoking recognition", () => {
    const f = fixture({ available: false });
    f.controller.start("send");
    expect(f.start).not.toHaveBeenCalled();
    expect(f.controller.snapshot()).toMatchObject({ phase: "idle", error: expect.stringContaining("unavailable") });
  });

  it("cancels without completion and isolates a new session from old callbacks", () => {
    const f = fixture();
    f.controller.start("send");
    f.handler().onInterim("old words");
    f.controller.cancel();
    expect(f.session().abort).toHaveBeenCalledOnce();
    f.controller.start("draft");
    f.handler().onFinal({ transcript: "old late words" });
    f.handler().onEnd();
    f.handler().onError({ code: "network" });
    expect(f.controller.snapshot()).toMatchObject({ phase: "listening", transcript: "" });
    f.handler(1).onFinal({ transcript: "new words" });
    f.handler(1).onEnd();
    expect(f.complete).toHaveBeenCalledExactlyOnceWith("new words", "draft");
  });

  it("aborts pending startup after cancellation and ignores its rejection", async () => {
    const f = fixture({ pending: true });
    f.controller.start();
    f.controller.cancel();
    f.pending.resolve(f.session());
    await Promise.resolve();
    expect(f.session().abort).toHaveBeenCalledOnce();
    const g = fixture({ pending: true });
    g.controller.start();
    g.controller.cancel();
    g.pending.reject(new Error("cancelled pending start"));
    await Promise.resolve();
    expect(g.controller.snapshot().error).toBeUndefined();
    expect(g.complete).not.toHaveBeenCalled();
  });

  it("disposes without publishing or completing after unmount", () => {
    vi.useFakeTimers();
    const f = fixture();
    f.controller.start("send");
    f.controller.stop();
    const published = f.states.length;
    f.controller.dispose();
    f.handler().onFinal({ transcript: "late" });
    f.handler().onEnd();
    f.handler().onError({ code: "network" });
    vi.advanceTimersByTime(200);
    f.controller.start();
    expect(f.states).toHaveLength(published);
    expect(f.complete).not.toHaveBeenCalled();
    expect(f.start).toHaveBeenCalledOnce();
    expect(f.session().abort).toHaveBeenCalledOnce();
  });

  it("stops once and completes once even with synchronous and repeated end callbacks", () => {
    vi.useFakeTimers();
    const f = fixture();
    f.controller.start();
    f.controller.start("send");
    vi.mocked(f.session().stop).mockImplementation(() => f.handler().onEnd());
    f.controller.stop();
    f.controller.stop();
    f.handler().onEnd();
    vi.advanceTimersByTime(200);
    expect(f.start).toHaveBeenCalledOnce();
    expect(f.session().stop).toHaveBeenCalledOnce();
    expect(f.complete).toHaveBeenCalledExactlyOnceWith("", "draft");
    expect(f.controller.snapshot().error).toBeUndefined();
  });

  it("handles a failing stop and does not leak a mutable state snapshot", () => {
    const f = fixture();
    f.controller.start();
    vi.mocked(f.session().stop).mockImplementation(() => { throw new Error("already closed"); });
    f.controller.stop();
    expect(f.controller.snapshot()).toMatchObject({ phase: "idle", error: expect.stringContaining("could not finish") });
    expect(f.session().abort).toHaveBeenCalledOnce();
    const snapshot = f.controller.snapshot() as DictationState;
    snapshot.transcript = "changed outside";
    expect(f.controller.snapshot().transcript).toBe("");
    expect(f.complete).not.toHaveBeenCalled();
  });

  it("retires a run that ends synchronously before its startup handle is returned", () => {
    const session = { stop: vi.fn(), abort: vi.fn() };
    const complete = vi.fn();
    const controller = new DictationController({
      recognition: { available: true, start: handlers => {
        handlers.onFinal({ transcript: "immediate result" });
        handlers.onEnd();
        return session;
      } },
      onUpdate: () => {}, onComplete: complete
    });
    controller.start("draft");
    expect(complete).toHaveBeenCalledExactlyOnceWith("immediate result", "draft");
    expect(session.abort).toHaveBeenCalledOnce();
    expect(controller.snapshot()).toMatchObject({ phase: "idle", transcript: "immediate result", starting: false });
  });

  it("does not start a microphone after the consumer cancels its starting update", () => {
    const start = vi.fn(() => ({ stop: vi.fn(), abort: vi.fn() }));
    let controller!: DictationController;
    controller = new DictationController({
      recognition: { available: true, start },
      onUpdate: state => { if (state.starting) controller.cancel(); },
      onComplete: vi.fn()
    });
    controller.start();
    expect(start).not.toHaveBeenCalled();
    expect(controller.snapshot().phase).toBe("idle");
  });
});
