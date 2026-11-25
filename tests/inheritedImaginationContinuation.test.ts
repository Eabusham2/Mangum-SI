/** NEW synthetic Main transport/routing controls. No worker/model/effect or file receive is executed. */
import { EventEmitter } from "node:events";
import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { afterEach, describe, expect, it, vi } from "vitest";
import { RuntimeJobManager } from "../src/main/brainService";
import { EngineSupervisor, InheritedImaginationContinuationClaim, InheritedImaginationFileClaim } from "../src/main/engineSupervisor";

type Frame = { id: string; method: string; params: Record<string, unknown> };
class Pipe extends EventEmitter {
  pid = 7331; killed = false; exitCode: number | null = null;
  kill = vi.fn(); frames: Frame[] = [];
  stdin = { writable: true, write: (line: string, callback?: (error?: Error | null) => void) => {
    this.frames.push(JSON.parse(line) as Frame); callback?.(null); return true;
  } };
}
const request = { brainId: "brain", storagePath: "/inert/brain", streamId: "original-turn",
  neuralActionId: "a".repeat(32), authorizationExecutionId: "11111111-1111-4111-8111-111111111111",
  ownerNonce: "b".repeat(32), intentSha256: "c".repeat(64) };
const deferred = { exists: true, brainId: request.brainId, streamId: request.streamId,
  neuralActionId: request.neuralActionId, kind: "native-inherited-file", ready: false, cancelled: false,
  continuation: "deferred-current-parent", ownerNonce: request.ownerNonce, intentSha256: request.intentSha256,
  authorizationExecutionId: request.authorizationExecutionId, operationId: null };
const ready = { exists: true, brainId: request.brainId, streamId: request.streamId, neuralActionId: request.neuralActionId,
  kind: "native-inherited-file", ready: true, cancelled: false, ownerNonce: "d".repeat(32),
  sourceResultBytes: 71, sourceResultSha256: "e".repeat(64), artifactBytes: 16, artifactSha256: "f".repeat(64) };
const continued = { format: "omni-ultra-inherited-imagination-continuation", version: 1, state: "artifact-committed",
  ...Object.fromEntries(Object.entries(request).filter(([key]) => key !== "storagePath")) };

function fixture() {
  const pipe = new Pipe(), sendSignal = vi.fn(), engine = new EngineSupervisor({ appPath: "/inert/no-worker", sendSignal });
  const state = engine as unknown as { child?: ChildProcessWithoutNullStreams; consumeLine(line: string): void;
    pending: Map<string, unknown>; reserveRequestTurn(signal: AbortSignal): { ready: Promise<void>; release(): void } };
  state.child = pipe as unknown as ChildProcessWithoutNullStreams;
  const start = vi.spyOn(engine, "start").mockImplementation(async () => { throw new Error("No implicit worker start"); });
  const legacy = vi.spyOn(engine, "request").mockRejectedValue(new Error("No legacy generation fallback"));
  const ack = (frame: Frame, result: unknown) => state.consumeLine(JSON.stringify({ jsonrpc: "2.0", id: frame.id, result }));
  const frame = async (index: number) => {
    await vi.waitFor(() => expect(pipe.frames.length).toBeGreaterThan(index));
    return pipe.frames[index]!;
  };
  return { engine, pipe, state, start, legacy, sendSignal, ack, frame };
}
async function claim(f: ReturnType<typeof fixture>) {
  const pending = f.engine.awaitInlineArtifact(request);
  f.ack(await f.frame(0), deferred);
  const value = await pending;
  expect(value).toBeInstanceOf(InheritedImaginationContinuationClaim);
  return value as InheritedImaginationContinuationClaim;
}
afterEach(() => vi.restoreAllMocks());

describe("original deferred media Main continuation", () => {
  it("waits for the existing serial turn, then reacquires a separate FILE expectation without legacy generation", async () => {
    const f = fixture(), original = await claim(f), release = vi.fn();
    let enter!: () => void;
    const gate = new Promise<void>(resolve => { enter = resolve; });
    vi.spyOn(f.state, "reserveRequestTurn").mockReturnValue({ ready: gate, release });
    const pending = f.engine.continueInheritedImaginationClaim(original, new AbortController().signal);
    await Promise.resolve(); expect(f.pipe.frames).toHaveLength(1);
    enter(); const continuation = await f.frame(1);
    expect(continuation.method).toBe("continue_inherited_imagination"); expect(continuation.params).toEqual(request);
    f.ack(continuation, continued);
    const status = await f.frame(2); expect(status.method).toBe("inline_generation_status"); f.ack(status, ready);
    await expect(pending).resolves.toBeInstanceOf(InheritedImaginationFileClaim);
    expect(release).toHaveBeenCalledOnce(); expect(f.start).not.toHaveBeenCalled(); expect(f.legacy).not.toHaveBeenCalled();
    expect(f.sendSignal).not.toHaveBeenCalled(); expect(f.pipe.kill).not.toHaveBeenCalled(); expect(f.state.pending.size).toBe(0);
  });

  it.each([
    { ...deferred, continuation: "started-uncertain", operationId: "e".repeat(64) },
    { ...deferred, authorizationExecutionId: null },
    { ...deferred, ownerNonce: "not-an-original-nonce" }
  ])("refuses uncertain, unapproved or malformed continuation status without another RPC", async status => {
    const f = fixture(), pending = f.engine.awaitInlineArtifact(request), rejected = expect(pending).rejects.toThrow();
    f.ack(await f.frame(0), status); await rejected;
    expect(f.pipe.frames.map(value => value.method)).toEqual(["inline_generation_status"]);
    expect(f.start).not.toHaveBeenCalled(); expect(f.legacy).not.toHaveBeenCalled(); expect(f.pipe.kill).not.toHaveBeenCalled();
  });

  it("rejects unissued/copy expectations and a replacement child before serial dispatch", async () => {
    const f = fixture(), original = await claim(f), signal = new AbortController().signal;
    await expect(f.engine.continueInheritedImaginationClaim({ ...original } as InheritedImaginationContinuationClaim, signal)).rejects.toThrow(/original loaded-status/);
    f.state.child = new Pipe() as unknown as ChildProcessWithoutNullStreams;
    await expect(f.engine.continueInheritedImaginationClaim(original, signal)).rejects.toThrow(/original already-loaded/);
    expect(f.pipe.frames).toHaveLength(1); expect(f.start).not.toHaveBeenCalled(); expect(f.legacy).not.toHaveBeenCalled();
  });

  it("Stop sends only the exact original flags target and drains the original operation without replacing its worker", async () => {
    const f = fixture(), original = await claim(f), controller = new AbortController(), reason = new Error("Stop the original retained operation");
    const pending = f.engine.continueInheritedImaginationClaim(original, controller.signal);
    const outcome = expect(pending).rejects.toBe(reason);
    const operation = await f.frame(1); controller.abort(reason);
    const stop = await f.frame(2); expect(stop.method).toBe("cancel_inline_generation");
    expect(stop.params).toEqual({ brainId: request.brainId, streamId: request.streamId, neuralActionId: request.neuralActionId });
    f.ack(stop, { requested: true }); f.ack(operation, continued); await outcome;
    expect(f.sendSignal).not.toHaveBeenCalled(); expect(f.pipe.kill).not.toHaveBeenCalled(); expect(f.start).not.toHaveBeenCalled();
    expect(f.state.child).toBe(f.pipe); expect(f.state.pending.size).toBe(0);
  });

  it("the actual RuntimeJob method preserves the native RCC epoch and never calls the ordinary generator", async () => {
    const f = fixture(), controller = new AbortController();
    let operation!: () => Promise<unknown>;
    const preflight = vi.fn(async () => undefined), receive = vi.spyOn(f.engine, "claimInheritedImaginationArtifact")
      .mockResolvedValue({ syntheticFileReceive: true });
    const owner = { createJob: vi.fn(() => ({ id: "job", brainId: "brain", kind: "image", state: "queued" })),
      launch: vi.fn((_job, run) => { operation = run; }), service: { preflightStart: preflight,
        repository: { brainDirectory: () => request.storagePath } }, cancellationControllers: new Map([["job", controller]]), engine: f.engine };
    RuntimeJobManager.prototype.generate.call(owner as unknown as RuntimeJobManager,
      { brainId: request.brainId, modality: "image", neuralActionId: request.neuralActionId });
    const pending = operation(); f.ack(await f.frame(0), deferred);
    f.ack(await f.frame(1), continued); f.ack(await f.frame(2), ready);
    await expect(pending).resolves.toEqual({ syntheticFileReceive: true });
    expect(preflight).toHaveBeenCalledExactlyOnceWith("brain", { selectActiveRuntime: false });
    expect(receive).toHaveBeenCalledExactlyOnceWith(expect.any(InheritedImaginationFileClaim),
      expect.objectContaining({ brainId: "brain", neuralActionId: request.neuralActionId, jobId: "job", storagePath: request.storagePath }), controller.signal);
    expect(f.legacy).not.toHaveBeenCalled(); expect(f.start).not.toHaveBeenCalled();
  });

  it("ordinary user generation keeps its original preflight and native generation method", async () => {
    const f = fixture(); f.legacy.mockResolvedValue({ ordinary: true });
    let operation!: () => Promise<unknown>;
    const preflight = vi.fn(async () => undefined);
    const owner = { createJob: vi.fn(() => ({ id: "ordinary-job", brainId: "brain", kind: "image", state: "queued" })),
      launch: vi.fn((_job, run) => { operation = run; }), service: { preflightStart: preflight,
        repository: { brainDirectory: () => request.storagePath } }, cancellationControllers: new Map(), engine: f.engine };
    RuntimeJobManager.prototype.generate.call(owner as unknown as RuntimeJobManager, { brainId: "brain", modality: "image", prompt: "ordinary" });
    await expect(operation()).resolves.toEqual({ ordinary: true });
    expect(preflight).toHaveBeenCalledExactlyOnceWith("brain"); expect(f.pipe.frames).toEqual([]);
    expect(f.legacy).toHaveBeenCalledExactlyOnceWith("generate_modality",
      expect.objectContaining({ brainId: "brain", prompt: "ordinary", storagePath: request.storagePath }), 3_600_000, undefined);
  });
});
