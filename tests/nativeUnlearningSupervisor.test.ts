import { describe, expect, it, vi } from "vitest";
import { EngineSupervisor } from "../src/main/engineSupervisor";
import { EngineSupervisorPool } from "../src/main/engineSupervisorPool";
import { BrainService } from "../src/main/brainService";

/** Constructor-free fake supervisors and pipe only, never a brain/process. */
function fixture() {
  const host = Object.create(EngineSupervisor.prototype) as EngineSupervisor, state = host as unknown as Record<string, unknown>;
  const child = { killed: false, exitCode: null, stdin: { writable: true } }, controller = new AbortController();
  const reservation = { controller, cancelled: false, dispatched: false, beforeDispatch: undefined as (() => Promise<void>) | undefined };
  let release!: () => void; const ready = new Promise<void>(resolve => { release = resolve; }), free = vi.fn();
  Object.assign(state, { workerRole: "neural", child,
    createRequestReservation: vi.fn((_method, _params, _priority, _signal, context) => { reservation.beforeDispatch = context.beforeDispatch; return reservation; }),
    reserveRequestTurn: vi.fn(() => ({ ready, release: free })), transitionActivity: vi.fn(), finishRequestReservation: vi.fn(),
    instanceDispatchHeld: vi.fn(() => false), rawRequest: vi.fn(async () => ({ receipt: "synthetic-only" })),
    prepareTrustedBackendParameters: vi.fn(() => { throw new Error("No helper or hidden context in private native work"); }),
    start: vi.fn(() => { throw new Error("No cold Start"); }), request: vi.fn(() => { throw new Error("No generic request"); }) });
  const guard = vi.fn(async () => undefined), context = { requestId: "private-step", brainId: "owner", owner: "evolution" as const,
    label: "Synthetic private task", beforeDispatch: guard };
  return { host, state, child, controller, release, free, guard, context };
}

describe("loaded private native programming scheduling", () => {
  it.each(["weight_program", "weight_clear_context"] as const)("serializes %s without Start, provider prep or hidden context", async method => {
    const f = fixture(), params = { brainId: "owner", requestId: "private-step", ...(method === "weight_program" ? { stage: "verify", topic: "synthetic cue" } : { phase: "before_check" }) };
    const work = f.host.requestLoadedWeightProgramming(method, params, f.controller.signal, f.context);
    expect(f.state.rawRequest).not.toHaveBeenCalled(); f.release();
    await expect(work).resolves.toEqual({ receipt: "synthetic-only" });
    expect(f.state.rawRequest).toHaveBeenCalledWith(method, params, 0, f.controller.signal, false,
      undefined, undefined, undefined, undefined, undefined, undefined, undefined);
    expect(f.state.prepareTrustedBackendParameters).not.toHaveBeenCalled(); expect(f.state.start).not.toHaveBeenCalled();
    expect(f.state.request).not.toHaveBeenCalled(); expect(f.guard).toHaveBeenCalledTimes(2);
  });

  it("refuses another brain/request, replaced child or revoked permission without dispatch", async () => {
    const f = fixture();
    await expect(f.host.requestLoadedWeightProgramming("weight_program", { brainId: "other", requestId: "private-step" }, f.controller.signal, f.context)).rejects.toThrow("exact main-owned");
    await expect(f.host.requestLoadedWeightProgramming("weight_program", { brainId: "owner", requestId: "other" }, f.controller.signal, f.context)).rejects.toThrow("exact main-owned");
    const work = f.host.requestLoadedWeightProgramming("weight_clear_context", { brainId: "owner", requestId: "private-step" }, f.controller.signal, f.context);
    f.state.child = { ...f.child }; f.release(); await expect(work).rejects.toThrow("same explicitly loaded"); expect(f.state.rawRequest).not.toHaveBeenCalled();
    const second = fixture(); second.guard.mockRejectedValueOnce(new Error("permission revoked"));
    const revoked = second.host.requestLoadedWeightProgramming("weight_program", { brainId: "owner", requestId: "private-step" }, second.controller.signal, second.context);
    second.release(); await expect(revoked).rejects.toThrow("permission revoked"); expect(second.state.rawRequest).not.toHaveBeenCalled();
  });

  it("does not deliver a late private result after Stop or a changed loaded owner", async () => {
    const f = fixture();
    vi.mocked(f.state.rawRequest as ReturnType<typeof vi.fn>).mockImplementationOnce(async () => { f.controller.abort(new Error("private Stop")); return { private: "not delivered" }; });
    const work = f.host.requestLoadedWeightProgramming("weight_program", { brainId: "owner", requestId: "private-step" }, f.controller.signal, f.context);
    f.release(); await expect(work).rejects.toThrow("private Stop"); expect(f.free).toHaveBeenCalledOnce();
    expect(f.state.transitionActivity).toHaveBeenLastCalledWith(expect.anything(), "cancelled");
    const second = fixture(); vi.mocked(second.state.rawRequest as ReturnType<typeof vi.fn>).mockImplementationOnce(async () => { second.state.child = { ...second.child }; return {}; });
    const changed = second.host.requestLoadedWeightProgramming("weight_program", { brainId: "owner", requestId: "private-step" }, second.controller.signal, second.context);
    second.release(); await expect(changed).rejects.toThrow("same explicitly loaded");
  });

  it.each(["weight_program", "weight_clear_context"] as const)("never terminates a warm worker to cancel %s", async method => {
    const host = Object.create(EngineSupervisor.prototype) as EngineSupervisor, state = host as unknown as Record<string, unknown>;
    const sent: Array<{ id: string; method: string }> = [], pending = new Map<string, { cleanup(): void; reject(error: Error): void }>();
    const terminate = vi.fn(async () => undefined), cooperative = vi.fn(() => true);
    Object.assign(state, { options: {}, pending, emit: vi.fn(), terminateChild: terminate, signalCooperativeCancellation: cooperative,
      child: { killed: false, exitCode: null, stdin: { writable: true,
        write: (line: string, done: () => void) => { sent.push(JSON.parse(line)); done(); return true; } } } });
    const control = new AbortController();
    const work = (host as unknown as { rawRequest(method: string, params: unknown, timeout: number, signal: AbortSignal): Promise<unknown> })
      .rawRequest(method, { brainId: "owner", requestId: "private-step", stage: "verify", topic: "synthetic cue" }, 0, control.signal);
    const rejected = expect(work).rejects.toThrow("synthetic drain"); control.abort();
    expect(cooperative).toHaveBeenCalledOnce(); expect(terminate).not.toHaveBeenCalled(); expect(sent).toHaveLength(1);
    const entry = pending.get(sent[0]!.id)!; pending.delete(sent[0]!.id); entry.cleanup(); entry.reject(new Error("synthetic drain")); await rejected;
    expect(terminate).not.toHaveBeenCalled();
  });

  it("pool forwarding uses an existing brain owner and tracks its exact private request", async () => {
    const host = Object.create(EngineSupervisorPool.prototype) as EngineSupervisorPool, owned = { requestLoadedWeightProgramming: vi.fn(async () => ({ sameOwner: true })) };
    const state = host as unknown as Record<string, unknown>;
    Object.assign(state, { brainSupervisors: new Map([["owner", owned]]), requestOwners: new Map() });
    const signal = new AbortController().signal, context = { brainId: "owner", requestId: "private-step", owner: "evolution" as const, label: "private" };
    expect(await host.requestLoadedWeightProgramming("weight_program", { brainId: "owner", requestId: "private-step" }, signal, context)).toEqual({ sameOwner: true });
    expect(owned.requestLoadedWeightProgramming).toHaveBeenCalledOnce();
    await expect(host.requestLoadedWeightProgramming("weight_program", { brainId: "missing", requestId: "other" }, signal,
      { ...context, brainId: "missing", requestId: "other" })).rejects.toThrow("Load this brain");
  });
});

it("normal chat waits for unlearning before any repository read, runtime dispatch or brain writer", async () => {
  const service = Object.create(BrainService.prototype) as BrainService, get = vi.fn(async () => { throw new Error("Past synthetic gate"); });
  let release!: () => void; const blocked = new Promise<void>(resolve => { release = resolve; });
  Object.assign(service, { repository: { get }, pendingChatOutputs: new Map() });
  service.setNativeUnlearningChatBoundary({ isActive: () => true, waitUntilIdle: () => blocked });
  const work = service.chat("owner", "next unrelated message"); const outcome = expect(work).rejects.toThrow("Past synthetic gate");
  await Promise.resolve(); expect(get).not.toHaveBeenCalled(); release(); await outcome; expect(get).toHaveBeenCalledOnce();
});

it("waits for actual dispatched output custody but never a queued successor held by the cleanup gate", async () => {
  const service = Object.create(BrainService.prototype) as BrainService;
  let acknowledge!: () => void, settled = false;
  const owner = { brainId: "owner", turnId: "actual-request", chatDispatched: true, settled: new Promise<void>(resolve => { acknowledge = resolve; }) },
    queued = { brainId: "owner", turnId: "future-queued", chatDispatched: false, settled: new Promise<void>(() => undefined) };
  Object.assign(service, { liveChatTurns: new Map([["origin", owner], ["queued", queued]]), pendingChatOutputs: new Map([["owner", { owner, core: {} }]]) });
  const wait = service.waitNativeUnlearningOriginOutput("owner", "actual-request").then(() => { settled = true; });
  await Promise.resolve(); expect(settled).toBe(false); acknowledge(); await wait; expect(settled).toBe(true);
});
