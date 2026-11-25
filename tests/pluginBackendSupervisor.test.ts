/** Inert JSON-RPC transport/queue only. No native module or brain executes. */
import { EventEmitter } from "node:events";
import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { describe, expect, it, vi } from "vitest";
import { EngineSupervisor, type TrustedBackendRequestProvider } from "../src/main/engineSupervisor";
import { EngineSupervisorPool } from "../src/main/engineSupervisorPool";

class Worker extends EventEmitter {
  readonly pid = 4242; killed = false; exitCode: number | null = null;
  readonly stdout = Object.assign(new EventEmitter(), { setEncoding: vi.fn() });
  readonly stderr = Object.assign(new EventEmitter(), { setEncoding: vi.fn() });
  readonly stdin = { writable: true, write: vi.fn((_content: string, callback?: (error?: Error | null) => void) => { callback?.(null); return true; }) };
}
function fixture(role: "neural" | "inspection" = "neural") {
  const worker = new Worker(), supervisor = new EngineSupervisor({ appPath: process.cwd() }, role);
  (supervisor as unknown as { child: ChildProcessWithoutNullStreams }).child = worker as unknown as ChildProcessWithoutNullStreams;
  const call = (index: number) => JSON.parse(worker.stdin.write.mock.calls[index]![0]) as { id: string; method: string; params: Record<string, unknown> };
  const reply = (index: number) => { (supervisor as unknown as { consumeLine(line: string): void }).consumeLine(JSON.stringify({ jsonrpc: "2.0", id: call(index).id, result: { inert: true } })); };
  return { worker, supervisor, call, reply };
}
describe("last-boundary native backend provider injection", () => {
  it("rechecks a queued request only after its actual owner turn rather than capturing earlier approval", async () => {
    const f = fixture(); let approved = true;
    const provider = vi.fn(async (_method: string, params: Record<string, unknown>) => approved ? { ...params, trustedBackendExtensions: { synthetic: "main-only fixture" } } : params);
    f.supervisor.setTrustedBackendRequestProvider(provider);
    const first = f.supervisor.request("chat", { brainId: "owner" }, 10_000);
    await vi.waitFor(() => expect(f.worker.stdin.write).toHaveBeenCalledTimes(1));
    const second = f.supervisor.request("train", { brainId: "owner" }, 10_000);
    await Promise.resolve(); await Promise.resolve();
    expect(provider).toHaveBeenCalledOnce(); expect(f.call(0).params).toHaveProperty("trustedBackendExtensions");
    approved = false; f.reply(0); await first;
    await vi.waitFor(() => expect(f.worker.stdin.write).toHaveBeenCalledTimes(2));
    expect(provider).toHaveBeenCalledTimes(2); expect(f.call(1).params).not.toHaveProperty("trustedBackendExtensions"); f.reply(1); await second;
  });
  it("keeps empty ordinary request params unchanged and never gives inspection the executable provider", async () => {
    const f = fixture("inspection"), provider = vi.fn(async (_method: string, params: Record<string, unknown>) => ({ ...params, trustedBackendExtensions: { forbidden: true } }));
    f.supervisor.setTrustedBackendRequestProvider(provider);
    const request = f.supervisor.request("query_whole_brain", { brainId: "owner", snapshot: "inert" }, 10_000);
    await vi.waitFor(() => expect(f.worker.stdin.write).toHaveBeenCalledOnce());
    expect(f.call(0).params).toEqual({ brainId: "owner", snapshot: "inert" }); expect(provider).not.toHaveBeenCalled(); f.reply(0); await request;
    const normal = fixture(), params = { brainId: "owner", text: "unchanged" }, ordinary = normal.supervisor.request("chat", params, 10_000);
    await vi.waitFor(() => expect(normal.worker.stdin.write).toHaveBeenCalledOnce()); expect(normal.call(0).params).toEqual(params); normal.reply(0); await ordinary;
  });
  it("rejects caller-authored native payloads before starting or dispatching anything", async () => {
    const f = fixture(), provider = vi.fn(async (_method: string, params: Record<string, unknown>) => params);
    f.supervisor.setTrustedBackendRequestProvider(provider);
    await expect(f.supervisor.request("chat", { brainId: "owner", trustedBackendExtensions: { forged: true } })).rejects.toThrow(/reserved/);
    expect(provider).not.toHaveBeenCalled(); expect(f.worker.stdin.write).not.toHaveBeenCalled();
  });
  it("runs native source admission after main-owned beforeDispatch and refuses the transport when it fails", async () => {
    const f = fixture(), order: string[] = [];
    f.supervisor.setTrustedBackendRequestProvider(async () => { order.push("provider"); throw new Error("native approval revoked"); });
    await expect(f.supervisor.request("chat", { brainId: "owner" }, 10_000, undefined, "foreground", { requestId: "native-backend-fixture", brainId: "owner", owner: "chat", label: "fixture", beforeDispatch: () => { order.push("owner"); } })).rejects.toThrow(/approval revoked/);
    expect(order).toEqual(["owner", "provider"]); expect(f.worker.stdin.write).not.toHaveBeenCalled();
  });
  it("propagates replacement/removed providers to already-created and future independent brain owners", () => {
    const children: EngineSupervisor[] = [];
    const pool = new EngineSupervisorPool({ appPath: process.cwd() }, { createSupervisor: () => { const child = new EngineSupervisor({ appPath: process.cwd() }); vi.spyOn(child, "setTrustedBackendRequestProvider"); children.push(child); return child; } });
    pool.prepareBrainOwner("before"); const first: TrustedBackendRequestProvider = async (_method, params) => params;
    pool.setTrustedBackendRequestProvider(first); expect(children[0]!.setTrustedBackendRequestProvider).toHaveBeenLastCalledWith(first);
    pool.prepareBrainOwner("after"); expect(children[1]!.setTrustedBackendRequestProvider).toHaveBeenLastCalledWith(first);
    pool.setTrustedBackendRequestProvider(undefined);
    expect(children[0]!.setTrustedBackendRequestProvider).toHaveBeenLastCalledWith(undefined); expect(children[1]!.setTrustedBackendRequestProvider).toHaveBeenLastCalledWith(undefined);
  });
});
