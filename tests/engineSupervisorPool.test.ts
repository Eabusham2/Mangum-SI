/** Inert supervisor promises/events only. No worker, model, filesystem brain or OS PID is started. */
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { IpcMainInvokeEvent } from "electron";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EngineSupervisor, type EngineCancellationAcknowledgement, type EngineRequestContext, type EngineRequestPriority } from "../src/main/engineSupervisor";
import { EngineSupervisorPool } from "../src/main/engineSupervisorPool";
import { RemoteHostGateway } from "../src/main/remoteHostGateway";
import { RemoteHostRegistry } from "../src/main/remoteHostRegistry";
import { IPC } from "../src/shared/ipc";

class InertSupervisor extends EngineSupervisor {
  calls: Array<{ method: string; params: Record<string, unknown>; context?: EngineRequestContext;
    resolve(value: unknown): void; reject(error: Error): void }> = [];
  cancelled: string[] = []; foregroundClaims = 0; stopped = 0;
  constructor(readonly syntheticPid: number) { super({ appPath: "/inert-ui-test" }); }
  override get pid() { return this.stopped ? undefined : this.syntheticPid; }
  override get managedProcessIds() { return this.stopped ? [] : [this.syntheticPid, this.syntheticPid + 100]; }
  override request<T>(method: string, params: Record<string, unknown> = {}, _timeout?: number, _signal?: AbortSignal,
    _priority?: EngineRequestPriority, context?: EngineRequestContext): Promise<T> {
    return new Promise<T>((resolve, reject) => { this.calls.push({ method, params, context, resolve: value => resolve(value as T), reject }); });
  }
  override async cancelRequest(requestId: string): Promise<EngineCancellationAcknowledgement> {
    this.cancelled.push(requestId); this.calls.find(call => call.context?.requestId === requestId)?.reject(new Error("Inert owned cancellation"));
    return { requestId, acknowledged: true, phase: "running", workerTerminationAcknowledged: true };
  }
  override async claimForeground() { this.foregroundClaims++; }
  override async stop() { this.stopped++; }
}
function fixture() {
  const children = new Map<string, InertSupervisor>(), modes: unknown[] = [], roles: unknown[] = [];
  const pool = new EngineSupervisorPool({ appPath: "/inert-ui-test" }, { createSupervisor: (id, options, role) => {
    roles.push(role); modes.push(options.memoryOwnerMode); const child = new InertSupervisor(10000 + children.size); children.set(id, child); return child;
  } });
  return { pool, children, modes, roles };
}
const context = (brainId: string, requestId: string): EngineRequestContext => ({ brainId, requestId, owner: "chat", label: "Inert test request" });
afterEach(() => vi.restoreAllMocks());

describe("independent brain supervisor ownership", () => {
  it("keeps connected Mini rebind owners stage-only until positively retired", async () => {
    const { pool, children, roles, modes } = fixture(), brainId = "fresh-mini";
    const params = { brainId, storagePath: "/fixture/rebound/fresh-mini" }, method = "stage_mini_connected_pair_rebind";
    await expect(pool.request(method, params)).rejects.toThrow(/stage-only/i);
    expect(children.size).toBe(0);
    pool.prepareMiniConnectedRebindOwner(brainId);
    expect(roles).toEqual(["mini-rebind-stage"]);
    expect(modes).toEqual(["brain-worker-family"]);
    expect(() => pool.prepareBrainOwner(brainId)).toThrow(/stage-only/i);
    await expect(pool.request("load", params)).rejects.toThrow(/stage-only/i);
    const scope = { ...context(brainId, "stage-owned"), beforeMiniConnectedRebind: async () => () => undefined };
    const work = pool.request(method, params, 1_000, undefined, "foreground", scope);
    const stage = children.get(brainId)!;
    expect(stage.calls[0]?.method).toBe(method);
    stage.calls[0]!.resolve("staged");
    await expect(work).resolves.toBe("staged");
    await pool.stopBrain(brainId);
    expect(stage.stopped).toBe(1);
    pool.prepareBrainOwner(brainId);
    expect(roles).toEqual(["mini-rebind-stage", "neural"]);
    await pool.stop();
  });
  it("shares one owner-isolated pool across desktop and concurrent server clients", async () => {
    const { pool, children } = fixture();
    const root = await mkdtemp(join(tmpdir(), "omni-lane-fixture-"));
    const token = "fixture-only-lane-auth-token-0123456789";
    const registry = new RemoteHostRegistry(), ipc = { handle: vi.fn(), removeHandler: vi.fn() };
    const frame = {} as IpcMainInvokeEvent;
    registry.install(ipc);
    ipc.handle(IPC.chat.send, (_event: IpcMainInvokeEvent, brainId: string, input: string, id: string) =>
      pool.request("chat", { brainId, input }, 1000, undefined, "foreground", context(brainId, id)));
    const gateway = new RemoteHostGateway({ token, temporaryRoot: root,
      metadata: { format: "omni-full-host", version: 1, protocolVersion: 1, appVersion: "2.0.0",
        hostName: "inert lane fixture", capabilities: ["full-studio-backend"] },
      invoke: (channel, args) => registry.invoke(frame, channel, args),
      protocol: async () => new Response(null), checkDisk: async () => undefined });
    const pending: Promise<unknown>[] = [];
    try {
      const address = await gateway.start();
      const call = (clientId: string, brainId: string, requestId: string) => fetch(
        `http://${address.host}:${address.port}/v1/call`, { method: "POST",
          headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
          body: JSON.stringify({ clientId, requestId, channel: IPC.chat.send, args: [brainId, clientId, requestId] })
        }).then(response => response.json());
      const a = call("client-a", "brain-a", "lane-a"), b = call("client-b", "brain-b", "lane-b");
      pending.push(a, b);
      await vi.waitFor(() => {
        expect(children.get("brain-a")?.calls.map(row => row.context?.requestId)).toEqual(["lane-a"]);
        expect(children.get("brain-b")?.calls.map(row => row.context?.requestId)).toEqual(["lane-b"]);
      });
      children.get("brain-b")!.calls[0]!.resolve("b finishes independently");
      await expect(b).resolves.toEqual({ ok: true, value: "b finishes independently" });
      children.get("brain-a")!.calls[0]!.resolve("a retains its own reply");
      await expect(a).resolves.toEqual({ ok: true, value: "a retains its own reply" });
      const desktop = registry.invoke(frame, IPC.chat.send, ["brain-a", "local", "desktop-a"]);
      pending.push(desktop);
      expect(children.size).toBe(2);
      children.get("brain-a")!.calls[1]!.resolve("desktop uses existing owner");
      await expect(desktop).resolves.toBe("desktop uses existing owner");
    } finally {
      for (const child of children.values()) for (const row of child.calls) row.resolve(null);
      await Promise.allSettled(pending);
      await gateway.close();
      registry.close();
      await pool.stop();
      await rm(root, { recursive: true, force: true });
    }
  });

  it("dispatches different brains concurrently to distinct workers and reuses one owner", async () => {
    const { pool, children, modes } = fixture();
    const a = pool.request("chat", { brainId: "brain-a" }, 1000, undefined, "foreground", context("brain-a", "a"));
    const b = pool.request("chat", { brainId: "brain-b" }, 1000, undefined, "foreground", context("brain-b", "b"));
    expect(children.size).toBe(2); expect(children.get("brain-a")!.calls).toHaveLength(1); expect(children.get("brain-b")!.calls).toHaveLength(1);
    expect(modes).toEqual(["brain-worker-family", "brain-worker-family"]);
    expect(pool.pidForBrain("brain-a")).not.toBe(pool.pidForBrain("brain-b"));
    expect(pool.managedProcessIds).toHaveLength(4);
    expect(pool.ownedManagedProcessIds("brain-a")).toEqual([10000, 10100]);
    children.get("brain-a")!.calls[0]!.resolve({ owner: "a" }); children.get("brain-b")!.calls[0]!.resolve({ owner: "b" });
    await expect(a).resolves.toEqual({ owner: "a" }); await expect(b).resolves.toEqual({ owner: "b" });
    const again = pool.request("chat", { brainId: "brain-a" }); expect(children.size).toBe(2);
    children.get("brain-a")!.calls[1]!.resolve("same owner"); await expect(again).resolves.toBe("same owner");
    await pool.stop();
  });
  it("cancels/preempts only the exact brain and does not stop its sibling", async () => {
    const { pool, children } = fixture();
    const a = pool.request("chat", { brainId: "brain-a" }, 1000, undefined, "foreground", context("brain-a", "request-a"));
    const failure = expect(a).rejects.toThrow(/owned cancellation/);
    const b = pool.request("chat", { brainId: "brain-b" }, 1000, undefined, "foreground", context("brain-b", "request-b"));
    await pool.claimForeground("brain-a"); expect(children.get("brain-a")!.foregroundClaims).toBe(1); expect(children.get("brain-b")!.foregroundClaims).toBe(0);
    await pool.cancelRequest("request-a"); await failure;
    expect(children.get("brain-a")!.cancelled).toEqual(["request-a"]); expect(children.get("brain-b")!.cancelled).toEqual([]);
    expect(children.get("brain-b")!.stopped).toBe(0);
    children.get("brain-b")!.calls[0]!.resolve("sibling survives"); await expect(b).resolves.toBe("sibling survives");
    await pool.stopBrain("brain-a"); expect(children.get("brain-b")!.stopped).toBe(0); await pool.stop();
  });
  it("rejects foreign owners/colliding IDs and never creates a worker for status/health", async () => {
    const { pool, children } = fixture();
    await expect(pool.healthForBrain("brain-a")).resolves.toMatchObject({ ready: false }); expect(children.size).toBe(0);
    await expect(pool.request("chat", {})).rejects.toThrow(/exact brain owner/);
    expect(() => pool.request("chat", { brainId: "brain-a" }, 1000, undefined, "foreground", context("brain-b", "wrong"))).toThrow(/different brains/);
    const a = pool.request("chat", { brainId: "brain-a" }, 1000, undefined, "foreground", context("brain-a", "same-id"));
    await expect(pool.request("chat", { brainId: "brain-b" }, 1000, undefined, "foreground", context("brain-b", "same-id"))).rejects.toThrow(/already active/);
    expect(children.get("brain-b")!.calls).toHaveLength(0); children.get("brain-a")!.calls[0]!.resolve(null); await a; await pool.stop();
  });
  it("forwards only owned events and retains separate stream callbacks", async () => {
    const { pool, children } = fixture(), received: unknown[] = [], aEvents: unknown[] = [], bEvents: unknown[] = [];
    pool.on("event", event => received.push(event));
    const a = pool.requestStream("chat", { brainId: "brain-a" }, event => aEvents.push(event), 1000, undefined, "stream-a");
    const b = pool.requestStream("chat", { brainId: "brain-b" }, event => bEvents.push(event), 1000, undefined, "stream-b");
    children.get("brain-a")!.emit("event", { brainId: "brain-b", streamId: "stream-b", sequence: 0, type: "chat-token" });
    expect(received).toEqual([]);
    children.get("brain-a")!.emit("event", { brainId: "brain-a", streamId: "stream-a", sequence: 0, type: "chat-token" });
    children.get("brain-b")!.emit("event", { brainId: "brain-b", streamId: "stream-b", sequence: 0, type: "chat-token" });
    expect(aEvents).toHaveLength(1); expect(bEvents).toHaveLength(1);
    children.get("brain-a")!.calls[0]!.resolve(null); children.get("brain-b")!.calls[0]!.resolve(null); await Promise.all([a, b]);
    expect(pool.listenerCount("event")).toBe(1); await pool.stop();
  });
  it("retains request custody through a terminal event until the actual receipt settles", async () => {
    const { pool, children } = fixture();
    const a = pool.request("chat", { brainId: "brain-a" }, 1000, undefined, "foreground", context("brain-a", "receipt-id"));
    children.get("brain-a")!.emit("activity", { brainId: "brain-a", requestId: "receipt-id", state: "complete" });
    await expect(pool.request("chat", { brainId: "brain-b" }, 1000, undefined, "foreground", context("brain-b", "receipt-id"))).rejects.toThrow(/already active/);
    children.get("brain-a")!.calls[0]!.resolve("durable receipt"); await a;
    const b = pool.request("chat", { brainId: "brain-b" }, 1000, undefined, "foreground", context("brain-b", "receipt-id"));
    children.get("brain-b")!.calls[0]!.resolve("new owner after settlement"); await b; await pool.stop();
  });
  it("preserves the actual ownerless health/hardware metadata methods without admitting a brain", async () => {
    const { pool, children } = fixture();
    const metadata = vi.spyOn(EngineSupervisor.prototype, "request").mockResolvedValue({ inert: true });
    for (const method of ["health", "hardware_topology", "hardware_projection_profile"])
      await expect(pool.request(method, { metadataOnly: true })).resolves.toEqual({ inert: true });
    expect(metadata).toHaveBeenCalledTimes(3); expect(children.size).toBe(0);
    await expect(pool.request("merge_overlay", { targetBrainId: "target", sourceBrainId: "source" })).rejects.toThrow(/exact brain owner/);
  });
  it("quotes cold committed chat receipts without allocating a neural owner, and keeps warm reads with their owner", async () => {
    const { pool, children } = fixture();
    const metadata = vi.spyOn(EngineSupervisor.prototype, "request").mockResolvedValue({ path: "cold" });
    const receipt = { brainId: "saved-brain", storagePath: "/inert/saved-brain", turnId: "turn",
      inputSha256: "a".repeat(64), minimumInferenceCount: 1 };
    try {
      const operation = pool.request("chat_receipt", receipt);
      children.get(receipt.brainId)?.calls[0]?.resolve({ path: "unexpected-owner" });
      await expect(operation).resolves.toEqual({ path: "cold" });
      expect(children.size).toBe(0);
      expect(metadata).toHaveBeenCalledExactlyOnceWith("chat_receipt", receipt, 120_000, undefined, "foreground", undefined);
      pool.prepareBrainOwner(receipt.brainId);
      const child = children.get(receipt.brainId)!;
      const warm = pool.request("chat_receipt", receipt);
      child.calls[0]!.resolve({ path: "warm" });
      await expect(warm).resolves.toEqual({ path: "warm" });
      expect(metadata).toHaveBeenCalledTimes(1);
      await expect(pool.request("chat_receipt", { ...receipt, brainId: undefined })).rejects.toThrow(/exact brain owner/);
    } finally { await pool.stop(); metadata.mockRestore(); }
  });
  it("routes an exact already-cold Mini suspension witness through the app reader", async () => {
    const { pool, children } = fixture();
    const reader = vi.spyOn(EngineSupervisor.prototype, "request").mockResolvedValue({ path: "metadata" });
    const params = { brainId: "cold-mini", storagePath: "/inert/cold-mini", expectedMiniSelectedRootSha256: "4".repeat(64) };
    try {
      const receipt = pool.request("suspend_instance", params);
      children.get(params.brainId)?.calls[0]?.resolve({ path: "unexpected owner" });
      await expect(receipt).resolves.toEqual({ path: "metadata" });
      expect(children).toHaveProperty("size", 0);
      expect(reader).toHaveBeenCalledTimes(1);
    } finally { await pool.stop(); reader.mockRestore(); }
  });
  it("does not forward a retired owner's late events into a replacement session", async () => {
    const { pool, children } = fixture(), received: unknown[] = [];
    pool.prepareBrainOwner("a"); const retired = children.get("a")!;
    await pool.stopBrain("a"); pool.prepareBrainOwner("a");
    pool.on("event", event => received.push(event));
    retired.emit("event", { type: "chat-token", brainId: "a", streamId: "old" });
    children.get("a")!.emit("event", { type: "chat-token", brainId: "a", streamId: "current" });
    expect(received).toEqual([{ type: "chat-token", brainId: "a", streamId: "current" }]);
    await pool.stop();
  });
  it("sends exact-memory context only to an already existing owner without creating or loading one", async () => {
    const { pool, children } = fixture(), signal = new AbortController().signal;
    const input = { brainId: "a" } as Parameters<EngineSupervisor["admitExactMemoryContext"]>[0];
    expect(() => pool.admitExactMemoryContext(input, signal)).toThrow(/Load this brain/);
    expect(children.size).toBe(0); pool.prepareBrainOwner("a");
    const receive = vi.spyOn(children.get("a")!, "admitExactMemoryContext").mockResolvedValue({ inertProof: true } as never);
    await expect(pool.admitExactMemoryContext(input, signal)).resolves.toEqual({ inertProof: true });
    expect(receive).toHaveBeenCalledExactlyOnceWith(input, signal); expect(children.size).toBe(1);
    await pool.stop();
  });
});
