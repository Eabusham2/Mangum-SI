import { describe, expect, it, vi } from "vitest";
import { EngineSupervisor } from "../src/main/engineSupervisor";

function fixture(chat = true) {
  const host = Object.create(EngineSupervisor.prototype) as EngineSupervisor;
  const state = host as unknown as Record<string, unknown>;
  const child = { killed: false, exitCode: null, stdin: { writable: true } };
  const control = new AbortController();
  Object.assign(state, { workerRole: "neural", child,
    activeRequest: chat ? { method: "chat", brainId: "owner", turnId: "turn", controller: control } : undefined,
    rawRequest: vi.fn(async () => ({ brainId: "owner", read: true })),
    loadedOwnerSerialRequest: vi.fn(async () => ({ brainId: "owner", serial: true })),
    request: vi.fn(() => { throw new Error("No cold-start fallback"); }) });
  const guard = vi.fn(async () => undefined);
  const context = { requestId: "inspection", brainId: "owner", owner: "evolution" as const, label: "Inspect", beforeDispatch: guard };
  return { host, state, child, control, guard, context };
}

describe("safe same-owner weight inspection scheduling", () => {
  it("does not queue a native tool read behind the chat waiting for its result", async () => {
    const f = fixture(); const signal = new AbortController().signal;
    const params = { brainId: "owner", target: "model.projection", offset: 0, count: 2 };
    await expect(f.host.requestLoadedWeightInspection(params, signal, f.context)).resolves.toEqual({ brainId: "owner", read: true });
    expect(f.state.rawRequest).toHaveBeenCalledWith("enqueue_live_observation", { brainId: "owner", streamId: "turn", operation: "weight_inspect", payload: params }, 120_000, signal, true);
    expect(f.state.loadedOwnerSerialRequest).not.toHaveBeenCalled(); expect(f.state.request).not.toHaveBeenCalled();
    expect(f.guard).toHaveBeenCalledTimes(2);
  });

  it("uses the existing serial owner when idle and never calls generic start", async () => {
    const f = fixture(false); const signal = new AbortController().signal;
    await expect(f.host.requestLoadedWeightInspection({ brainId: "owner" }, signal, f.context)).resolves.toEqual({ brainId: "owner", serial: true });
    expect(f.state.loadedOwnerSerialRequest).toHaveBeenCalledWith("weight_inspect", { brainId: "owner" }, 120_000, signal, f.context, "Weight inspection");
    expect(f.state.rawRequest).not.toHaveBeenCalled(); expect(f.state.request).not.toHaveBeenCalled();
  });

  it("refuses wrong owner, stopped reply and replaced child without disclosure", async () => {
    const f = fixture(); const signal = new AbortController().signal;
    await expect(f.host.requestLoadedWeightInspection({ brainId: "wrong" }, signal, f.context)).rejects.toThrow("exact main-owned");
    f.control.abort();
    await expect(f.host.requestLoadedWeightInspection({ brainId: "owner" }, signal, f.context)).rejects.toThrow("exact loaded reply");
    expect(f.state.rawRequest).not.toHaveBeenCalled();
    const second = fixture();
    vi.mocked(second.state.rawRequest as ReturnType<typeof vi.fn>).mockImplementation(async () => { second.state.child = { ...second.child }; return { secret: "not delivered" }; });
    await expect(second.host.requestLoadedWeightInspection({ brainId: "owner" }, signal, second.context)).rejects.toThrow("same explicitly loaded");
  });

  it("rechecks permission after the cooperative result before handing it to a helper", async () => {
    const f = fixture();
    f.guard.mockImplementationOnce(async () => undefined).mockImplementationOnce(async () => { throw new Error("Permission revoked"); });
    await expect(f.host.requestLoadedWeightInspection({ brainId: "owner" }, new AbortController().signal, f.context)).rejects.toThrow("Permission revoked");
  });

  it("cancels only the exact queued read without terminating the containing neural worker", async () => {
    const host = Object.create(EngineSupervisor.prototype) as EngineSupervisor;
    const state = host as unknown as Record<string, unknown>;
    const sent: Array<{ id: string; method: string; params: Record<string, unknown> }> = [];
    const pending = new Map<string, { cleanup(): void; reject(error: Error): void; resolve(result: unknown): void }>();
    const terminate = vi.fn(async () => { throw new Error("Never kill a brain to stop an inspection"); });
    Object.assign(state, { pending, emit: vi.fn(), terminateChild: terminate,
      child: { killed: false, exitCode: null, stdin: { writable: true,
        write: (line: string, callback: (error?: unknown) => void) => { sent.push(JSON.parse(line)); callback(); return true; } } } });
    const abort = new AbortController();
    const work = (host as unknown as { rawRequest(method: string, params: Record<string, unknown>, timeout: number, signal: AbortSignal, control: boolean): Promise<unknown> })
      .rawRequest("enqueue_live_observation", { brainId: "owner", streamId: "turn", operation: "weight_inspect", payload: { brainId: "owner" } }, 120_000, abort.signal, true);
    const failed = expect(work).rejects.toThrow("read cancelled");
    abort.abort();
    expect(sent).toHaveLength(2);
    expect(sent[1]).toMatchObject({ method: "cancel_weight_inspection", params: { brainId: "owner", streamId: "turn", requestId: sent[0]!.id } });
    const control = pending.get(sent[1]!.id)!; pending.delete(sent[1]!.id); control.cleanup(); control.resolve({ cancelled: true });
    const original = pending.get(sent[0]!.id)!; pending.delete(sent[0]!.id); original.cleanup(); original.reject(new Error("read cancelled"));
    await failed; expect(terminate).not.toHaveBeenCalled(); expect(pending.size).toBe(0);
  });
});
