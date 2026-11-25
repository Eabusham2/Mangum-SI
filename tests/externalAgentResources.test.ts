import { describe, expect, it, vi } from "vitest";
import { ExternalAgentResourcePool, ExternalAgentResourcePressure, type ExternalAgentResourceSample } from "../src/main/externalAgentResources";
import type { ExternalAgentResourceRequest } from "../src/main/externalAgentService";

function fixture(overrides: Partial<ExternalAgentResourceSample> = {}) {
  const reading: ExternalAgentResourceSample = { verified: true, allocationBytes: 10_000, residentBytes: 100, headroomBytes: 10_000, nativeAgents: 0, maximumAgents: 3, ...overrides };
  const sample = vi.fn(async (_id: string) => ({ ...reading }));
  const admit = vi.fn(async (_bytes: number) => {});
  const pool = new ExternalAgentResourcePool({ sample, admit });
  return { reading, sample, admit, pool };
}
function request(overrides: Partial<ExternalAgentResourceRequest> = {}): ExternalAgentResourceRequest {
  return { brainId: "root-a", agentId: "helper-1", hostBytes: 100, localModelBytes: 0, kind: "api", purpose: "run", ...overrides };
}
const signal = () => new AbortController().signal;
function deferred() { let resolve!: () => void; const promise = new Promise<void>(yes => { resolve = yes; }); return { promise, resolve }; }

describe("external agent shared RCC pool", () => {
  it("admits below 90 percent and blocks at the exact allocation lock boundary", async () => {
    const f = fixture({ allocationBytes: 1000, residentBytes: 100 });
    const lease = await f.pool.acquire(request({ hostBytes: 799 }), signal());
    expect(f.pool.reserved("root-a")).toBe(799);
    await expect(lease.check?.(800)).rejects.toBeInstanceOf(ExternalAgentResourcePressure);
    expect(f.pool.reserved("root-a")).toBe(799);
    await lease.release();
    await expect(f.pool.acquire(request({ hostBytes: 800 }), signal())).rejects.toBeInstanceOf(ExternalAgentResourcePressure);
    expect(f.pool.reserved("root-a")).toBe(0);
  });

  it("blocks unknown local model memory and accepts API context with zero model residency", async () => {
    const f = fixture();
    await expect(f.pool.acquire(request({ kind: "local", localModelBytes: null }), signal())).rejects.toThrow("model memory reservation");
    await expect(f.pool.acquire(request({ kind: "local", localModelBytes: 0 }), signal())).rejects.toThrow("model memory reservation");
    expect(f.sample).not.toHaveBeenCalled();
    const api = await f.pool.acquire(request({ localModelBytes: 0 }), signal());
    expect(f.pool.reserved("root-a")).toBe(100); await api.release();
  });

  it("keeps CLI process/context overhead even when its remote model has zero local weights", async () => {
    const f = fixture({ allocationBytes: 1024 * 1024 * 1024, headroomBytes: 1024 * 1024 * 1024 });
    const processAndContextBytes = 64 * 1024 * 1024 + 4096;
    const cli = await f.pool.acquire(request({ kind: "cli", localModelBytes: 0, hostBytes: processAndContextBytes }), signal());
    expect(f.pool.reserved("root-a")).toBe(processAndContextBytes);
    expect(f.admit).toHaveBeenCalledWith(processAndContextBytes);
    expect(f.pool.count("root-a")).toBe(1); await cli.release();
  });

  it("charges one shared local model and each agent's separate host buffers", async () => {
    const f = fixture();
    const first = await f.pool.acquire(request({ kind: "local", localModelBytes: 500, modelKey: "same-server-model" }), signal());
    const second = await f.pool.acquire(request({ agentId: "helper-2", kind: "local", localModelBytes: 500, modelKey: "same-server-model", hostBytes: 150 }), signal());
    expect(f.pool.reserved("root-a")).toBe(750); expect(f.pool.count("root-a")).toBe(2);
    expect(f.admit.mock.calls.map(([bytes]) => bytes)).toEqual([600, 150]);
    await first.release(); expect(f.pool.reserved("root-a")).toBe(650);
    await second.release(); expect(f.pool.reserved("root-a")).toBe(0);
  });

  it("retains the larger estimate for the same model and does not dedupe missing identities", async () => {
    const f = fixture();
    const a = await f.pool.acquire(request({ kind: "local", localModelBytes: 200, modelKey: "same" }), signal());
    const b = await f.pool.acquire(request({ agentId: "helper-2", kind: "local", localModelBytes: 400, modelKey: "same" }), signal());
    expect(f.pool.reserved("root-a")).toBe(600);
    await b.release(); expect(f.pool.reserved("root-a")).toBe(300); await a.release();
    const c = await f.pool.acquire(request({ kind: "local", localModelBytes: 200 }), signal());
    const d = await f.pool.acquire(request({ agentId: "helper-2", kind: "local", localModelBytes: 200 }), signal());
    expect(f.pool.reserved("root-a")).toBe(600); await c.release(); await d.release();
  });

  it("serializes concurrent acquisitions against one combined native/external slot cap", async () => {
    const f = fixture({ nativeAgents: 1, maximumAgents: 2 }); const gate = deferred(); let samples = 0;
    f.sample.mockImplementation(async () => { if (++samples === 1) await gate.promise; return { ...f.reading }; });
    const first = f.pool.acquire(request(), signal());
    const second = f.pool.acquire(request({ agentId: "helper-2" }), signal());
    const settledSecond = second.catch(error => error);
    gate.resolve(); const lease = await first;
    expect(await settledSecond).toBeInstanceOf(ExternalAgentResourcePressure);
    expect(f.pool.count("root-a")).toBe(1); expect(f.pool.reserved("root-a")).toBe(100); await lease.release();
  });

  it("does not free or shrink prior reservation when growth is rejected", async () => {
    const f = fixture({ headroomBytes: 150 }); const lease = await f.pool.acquire(request(), signal());
    await expect(lease.check?.(300)).rejects.toBeInstanceOf(ExternalAgentResourcePressure);
    expect(f.pool.reserved("root-a")).toBe(100); expect(f.pool.count("root-a")).toBe(1);
    await lease.check?.(125); expect(f.pool.reserved("root-a")).toBe(125); await lease.release();
  });

  it("restores the previous reservation if global admission rejects a growth", async () => {
    const f = fixture(); const lease = await f.pool.acquire(request(), signal());
    f.admit.mockRejectedValueOnce(new Error("global limit changed"));
    await expect(lease.check?.(200)).rejects.toThrow("global limit changed");
    expect(f.pool.reserved("root-a")).toBe(100);
    await lease.release();
  });

  it("releases idempotently and rejects checks after release", async () => {
    const f = fixture(); const lease = await f.pool.acquire(request(), signal());
    await Promise.all([lease.release(), lease.release()]);
    expect(f.pool.reserved("root-a")).toBe(0); expect(f.pool.count("root-a")).toBe(0);
    await expect(lease.check?.(100)).rejects.toThrow("released");
  });

  it("fails closed for unverifiable/nonfinite census values and rolls back admission", async () => {
    for (const invalid of [{ verified: false }, { allocationBytes: 0 }, { residentBytes: -1 }, { headroomBytes: -1 }, { headroomBytes: Number.NaN }]) {
      const f = fixture(invalid);
      await expect(f.pool.acquire(request(), signal())).rejects.toBeInstanceOf(ExternalAgentResourcePressure);
      expect(f.pool.reserved("root-a")).toBe(0); expect(f.pool.count("root-a")).toBe(0); expect(f.admit).not.toHaveBeenCalled();
    }
  });

  it("admits history/context buffers without occupying a running-agent slot or charging model weights", async () => {
    const f = fixture({ nativeAgents: 3, maximumAgents: 3 });
    const history = await f.pool.acquire(request({ purpose: "history", kind: "local", localModelBytes: null, hostBytes: 250 }), signal());
    expect(f.pool.reserved("root-a")).toBe(250); expect(f.pool.count("root-a")).toBe(0);
    await history.check?.(300); expect(f.pool.reserved("root-a")).toBe(300); await history.release();
  });

  it("rejects negative/unsafe host and model reservations before sampling", async () => {
    const f = fixture();
    for (const overrides of [{ hostBytes: -1 }, { hostBytes: Number.MAX_SAFE_INTEGER + 1 }, { kind: "local" as const, localModelBytes: -1 }]) {
      await expect(f.pool.acquire(request(overrides), signal())).rejects.toThrow();
    }
    expect(f.sample).not.toHaveBeenCalled(); expect(f.pool.reserved("root-a")).toBe(0);
  });

  it("rolls back an acquisition aborted while its census was pending", async () => {
    const f = fixture(); const gate = deferred();
    f.sample.mockImplementation(async () => { await gate.promise; return { ...f.reading }; });
    const controller = new AbortController(); const acquiring = f.pool.acquire(request(), controller.signal);
    const outcome = acquiring.catch(error => error);
    await vi.waitFor(() => expect(f.sample).toHaveBeenCalledOnce());
    controller.abort(new Error("cancel before grant")); gate.resolve();
    expect(await outcome).toMatchObject({ message: "cancel before grant" });
    expect(f.pool.reserved("root-a")).toBe(0); expect(f.pool.count("root-a")).toBe(0);
  });

  it("rejects negative native/concurrent census counts instead of inventing available slots", async () => {
    const f = fixture({ nativeAgents: -1, maximumAgents: 0 });
    await expect(f.pool.acquire(request(), signal())).rejects.toBeInstanceOf(ExternalAgentResourcePressure);
    expect(f.pool.reserved("root-a")).toBe(0);
    const g = fixture({ nativeAgents: -3, maximumAgents: -1 });
    await expect(g.pool.acquire(request(), signal())).rejects.toBeInstanceOf(ExternalAgentResourcePressure);
  });

  it("accounts pending reservations from other root brains against shared physical headroom", async () => {
    const f = fixture({ allocationBytes: 10_000, residentBytes: 0, headroomBytes: 1000, maximumAgents: 3 });
    const first = await f.pool.acquire(request({ hostBytes: 800 }), signal());
    await expect(f.pool.acquire(request({ brainId: "root-b", agentId: "helper-other-root", hostBytes: 800 }), signal())).rejects.toBeInstanceOf(ExternalAgentResourcePressure);
    expect(f.pool.reserved("root-a")).toBe(800); expect(f.pool.reserved("root-b")).toBe(0);
    await first.release();
  });
});
