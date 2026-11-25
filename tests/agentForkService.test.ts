/** Inert controller/deferred-observation fixtures. No brain, process or Load. */
import { describe, expect, it, vi } from "vitest";
import { AgentForkCapacityError, AgentForkService, type AgentForkConfig, type AgentForkResources } from "../src/main/agentForkService";

function deferred<T>() { let resolve!: (value: T) => void, reject!: (error?: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; }); return { promise, resolve, reject }; }
function fixture(overrides: Partial<AgentForkResources> = {}, initial: AgentForkConfig = { agentForkEnabled: true, agentMaxConcurrent: 2 }) {
  let config = initial;
  let resources: AgentForkResources = { rootBrainId: "root", verified: true, sampledAtMs: 1000,
    allocationBytes: 1000, familyResidentBytes: 100, globalHeadroomBytes: 900, physicalHeadroomBytes: 900,
    runtimeDemandBytes: 80, contextBytes: 20, spillDemandBytes: 0, spillHeadroomBytes: 1000, childResidentBytes: {}, ...overrides };
  const readConfig = vi.fn(async (_id: string) => config);
  const readResources = vi.fn(async (root: string, ids: readonly string[]) => ({ ...resources, rootBrainId: root,
    childResidentBytes: Object.fromEntries(ids.map(id => [id, resources.childResidentBytes[id] ?? 0])) }));
  const pause = vi.fn(async (_id: string): Promise<void> => undefined), resume = vi.fn(async (_id: string): Promise<void> => undefined), close = vi.fn(async (_id: string): Promise<void> => undefined);
  const service = new AgentForkService({ readConfig, readResources, pauseBrain: pause, resumeBrain: resume, closeChild: close, now: () => 1000 });
  return { service, readConfig, readResources, pause, resume, close,
    config: (next: AgentForkConfig) => { config = next; }, resource: (next: Partial<AgentForkResources>) => { resources = { ...resources, ...next }; } };
}
async function bound(f: ReturnType<typeof fixture>, child: string, parent = "root") {
  const lease = await f.service.acquire(parent); await lease.bindChild(child); return lease;
}
async function settled() { for (let index = 0; index < 5; index++) await Promise.resolve(); }

describe("root-scoped agent capacity", () => {
  it("admits one private side fork against RCC without enabling agents", async () => {
    const f = fixture({}, {});
    const side = await f.service.acquire("root", { temporarySideChat: true });
    await side.bindChild("side-child");
    expect((await f.service.check("root")).paused).toBe(false);
    expect(f.pause).not.toHaveBeenCalled();
    await expect(f.service.acquire("root")).rejects.toBeInstanceOf(AgentForkCapacityError);
    await expect(f.service.acquire("root", { temporarySideChat: true })).rejects.toBeInstanceOf(AgentForkCapacityError);
    await side.release({ closeChild: true });
    expect(f.close).toHaveBeenCalledWith("side-child");
  });
  it("defaults Off/one and does not load or pause a dormant status preview", async () => {
    const f = fixture({ familyResidentBytes: 0, allocationBytes: 100 }, {});
    const status = await f.service.status("root");
    expect(status).toMatchObject({ enabled: false, maxConcurrent: 1, activeAgents: 0, availableSlots: 0, capacity: 0 });
    expect(f.pause).not.toHaveBeenCalled(); expect(f.resume).not.toHaveBeenCalled();
    await expect(f.service.acquire("root")).rejects.toBeInstanceOf(AgentForkCapacityError);
  });

  it("reserves the main selected runtime/context even before it is resident", async () => {
    const f = fixture({ familyResidentBytes: 0, globalHeadroomBytes: 1000, physicalHeadroomBytes: 1000 });
    expect(await f.service.status("root")).toMatchObject({ estimatedAgentBytes: 100, capacity: 8 });
    const small = fixture({ familyResidentBytes: 0, allocationBytes: 150 });
    expect(await small.service.status("root")).toMatchObject({ capacity: 0, availableSlots: 0 });
  });

  it("atomically admits only the configured slots across a burst and config/resource awaits", async () => {
    const f = fixture(), waiting = deferred<AgentForkResources>();
    f.readResources.mockImplementationOnce(() => waiting.promise as ReturnType<typeof f.readResources>);
    const requests = Array.from({ length: 12 }, () => f.service.acquire("root"));
    await settled(); expect(f.readResources).toHaveBeenCalledTimes(1);
    waiting.resolve({ rootBrainId: "root", verified: true, sampledAtMs: 1000, allocationBytes: 1000, familyResidentBytes: 100,
      globalHeadroomBytes: 900, physicalHeadroomBytes: 900, runtimeDemandBytes: 80, contextBytes: 20, spillDemandBytes: 0, spillHeadroomBytes: 1000, childResidentBytes: {} });
    const results = await Promise.allSettled(requests);
    expect(results.filter(item => item.status === "fulfilled")).toHaveLength(2);
    expect(results.filter(item => item.status === "rejected")).toHaveLength(10);
    expect(await f.service.status("root")).toMatchObject({ activeAgents: 2, availableSlots: 0 });
  });

  it("uses the same root and cap for recursive descendants with no wait-at-last-slot deadlock", async () => {
    const f = fixture(); await bound(f, "child"); const grandchild = await bound(f, "grandchild", "child");
    expect(grandchild.rootBrainId).toBe("root"); expect(f.service.rootFor("grandchild")).toBe("root");
    await expect(f.service.acquire("grandchild")).rejects.toMatchObject({ name: "AgentForkCapacityError", status: { rootBrainId: "root", activeAgents: 2 } });
    expect(f.readConfig.mock.calls.every(([id]) => id === "root")).toBe(true);
  });

  it("rejects branch overrides until the root explicitly enables them", async () => {
    const f = fixture();
    await expect(f.service.acquire("root", { branchOverrideRequested: true })).rejects.toThrow(/inherit/);
    expect((await f.service.status("root")).activeAgents).toBe(0);
    f.config({ agentForkEnabled: true, agentMaxConcurrent: 2, agentBranchOverrideEnabled: true });
    expect((await f.service.acquire("root", { branchOverrideRequested: true })).rootBrainId).toBe("root");
  });

  it("rereads persistent settings changed while observation is pending", async () => {
    const f = fixture(), waiting = deferred<AgentForkResources>();
    f.readResources.mockImplementationOnce(() => waiting.promise as ReturnType<typeof f.readResources>);
    const pending = f.service.acquire("root"); await settled();
    f.config({ agentForkEnabled: false, agentMaxConcurrent: 1 });
    waiting.resolve({ rootBrainId: "root", verified: true, sampledAtMs: 1000, allocationBytes: 1000, familyResidentBytes: 100,
      globalHeadroomBytes: 900, physicalHeadroomBytes: 900, runtimeDemandBytes: 80, contextBytes: 20, spillDemandBytes: 0, spillHeadroomBytes: 1000, childResidentBytes: {} });
    await expect(pending).rejects.toMatchObject({ status: { enabled: false, activeAgents: 0 } });
  });

  it("fails closed on stale/unknown/foreign/overlapping resources without unloading on a transient read failure", async () => {
    for (const change of [{ verified: false }, { sampledAtMs: -10000 }, { allocationBytes: null }, { runtimeDemandBytes: null },
      { contextBytes: null }, { globalHeadroomBytes: null }, { physicalHeadroomBytes: null }, { spillHeadroomBytes: null }]) {
      const f = fixture(change); f.service.trackRoot("root");
      await expect(f.service.acquire("root")).rejects.toBeInstanceOf(AgentForkCapacityError);
      expect(f.pause).not.toHaveBeenCalled();
    }
    const f = fixture(); f.service.trackRoot("root"); f.readResources.mockRejectedValueOnce(new Error("observation unavailable"));
    expect(await f.service.check("root")).toMatchObject({ capacity: null, availableSlots: 0, paused: true });
    expect(f.pause).not.toHaveBeenCalled(); expect(() => f.service.requireRunnable("root")).toThrow();
    expect(await f.service.check("root")).toMatchObject({ paused: false });
  });

  it("enforces RAM, global, physical and spill limits independently without storage becoming RAM", async () => {
    for (const change of [{ allocationBytes: 220 }, { globalHeadroomBytes: 130 }, { physicalHeadroomBytes: 130 },
      { spillDemandBytes: 100, spillHeadroomBytes: 100 }]) {
      const f = fixture(change, { agentForkEnabled: true, agentMaxConcurrent: 100 });
      const first = await f.service.acquire("root");
      await expect(f.service.acquire("root")).rejects.toBeInstanceOf(AgentForkCapacityError);
      expect(first.rootBrainId).toBe("root");
    }
    const noRam = fixture({ allocationBytes: 150, spillHeadroomBytes: 999999 });
    expect((await noRam.service.status("root")).availableSlots).toBe(0);
  });

  it("does not double-charge a child once its estimated RAM appears in family RSS", async () => {
    const f = fixture(); await bound(f, "child");
    const before = await f.service.status("root");
    f.resource({ familyResidentBytes: 200, globalHeadroomBytes: 800, physicalHeadroomBytes: 800, childResidentBytes: { child: 100 } });
    const after = await f.service.status("root");
    expect(after.capacity).toBe(before.capacity); expect(after.availableSlots).toBe(before.availableSlots);
  });

  it("keeps completed resident children accounted until exact close acknowledgement", async () => {
    const f = fixture(), lease = await bound(f, "child"); await lease.release();
    expect((await f.service.status("root")).activeAgents).toBe(1); expect(f.service.isChild("child")).toBe(true);
    const closed = deferred<void>(); f.close.mockImplementationOnce(() => closed.promise);
    const pending = lease.release({ closeChild: true }); await settled();
    expect((await f.service.status("root")).activeAgents).toBe(1);
    closed.resolve(); await pending;
    expect((await f.service.status("root")).activeAgents).toBe(0); expect(f.service.isChild("child")).toBe(false);
  });

  it("retains a child after failed cleanup and makes exact confirmed cleanup idempotent", async () => {
    const f = fixture(), lease = await bound(f, "child"); f.close.mockRejectedValueOnce(new Error("not unloaded"));
    await expect(lease.release({ closeChild: true })).rejects.toThrow("not unloaded");
    expect((await f.service.status("root")).activeAgents).toBe(1);
    await f.service.confirmedChildUnloaded("child"); await f.service.confirmedChildUnloaded("child");
    expect((await f.service.status("root")).activeAgents).toBe(0);
  });

  it("prevents bind/release races from freeing a child without verified cleanup", async () => {
    const f = fixture(), lease = await f.service.acquire("root");
    const binding = lease.bindChild("child"), releasing = lease.release({ closeChild: true });
    await Promise.all([binding, releasing]);
    expect(f.close).toHaveBeenCalledWith("child"); expect(f.service.isChild("child")).toBe(false);
    const second = await f.service.acquire("root"); await second.release();
    await expect(second.bindChild("late")).rejects.toThrow(/released/);
  });

  it("does not lose a stronger close request behind an in-flight retain-only release", async () => {
    const f = fixture(), lease = await bound(f, "child");
    const retained = lease.release(), closed = lease.release({ closeChild: true });
    await Promise.all([retained, closed]);
    expect(f.close).toHaveBeenCalledOnce(); expect(f.service.isChild("child")).toBe(false);
  });

  it("does not admit recursive work from a parent whose exact cleanup is in flight", async () => {
    const f = fixture(), lease = await bound(f, "child"), closed = deferred<void>();
    f.close.mockImplementationOnce(() => closed.promise);
    const closing = lease.release({ closeChild: true }); await settled();
    await expect(f.service.acquire("child")).rejects.toBeInstanceOf(AgentForkCapacityError);
    expect((await f.service.status("root")).activeAgents).toBe(1);
    closed.resolve(); await closing;
  });

  it("does not forget a recursive parent before its descendants are released", async () => {
    const f = fixture(), parent = await bound(f, "child"), descendant = await bound(f, "nested", "child");
    await expect(parent.release({ closeChild: true })).rejects.toThrow(/recursive children/);
    expect(f.service.rootFor("nested")).toBe("root");
    await f.service.confirmedChildUnloaded("child"); expect(f.service.isChild("child")).toBe(true);
    await descendant.release({ closeChild: true }); await parent.release({ closeChild: true });
    expect((await f.service.status("root")).activeAgents).toBe(0);
  });

  it("allows a harmless dormant child status lookup but rejects replacing a live independent family", async () => {
    const f = fixture(); await f.service.status("new-child");
    const lease = await f.service.acquire("root"); await lease.bindChild("new-child");
    const second = await f.service.acquire("root"); f.service.trackRoot("independent");
    await expect(second.bindChild("independent")).rejects.toThrow(/existing brain family/);
    await expect(second.bindChild("new-child")).rejects.toThrow(/existing brain family/);
  });

  it("parks surplus children after a lower cap without cancel/delete or awaiting parent suspension", async () => {
    const f = fixture(); await bound(f, "first"); await bound(f, "second");
    const pauseAck = deferred<void>(); f.pause.mockImplementation(() => pauseAck.promise);
    f.config({ agentForkEnabled: true, agentMaxConcurrent: 1 });
    const status = await f.service.check("root");
    expect(status).toMatchObject({ maxConcurrent: 1, activeAgents: 2, paused: true, availableSlots: 0, canReduceAgents: true });
    expect(f.pause.mock.calls.map(([id]) => id)).toEqual(["second"]);
    expect(() => f.service.requireRunnable("root")).not.toThrow(); expect(() => f.service.requireRunnable("second")).toThrow();
    expect((await f.service.resume("root")).paused).toBe(true); expect(f.resume).not.toHaveBeenCalled(); pauseAck.resolve();
  });

  it("honors disable even when a concurrently awaited resource observation fails", async () => {
    const f = fixture(); await bound(f, "child"); const waiting = deferred<AgentForkResources>();
    f.readResources.mockImplementationOnce(() => waiting.promise as ReturnType<typeof f.readResources>);
    const pending = f.service.check("root"); await settled(); f.config({ agentForkEnabled: false }); waiting.reject(new Error("census unavailable"));
    expect(await pending).toMatchObject({ enabled: false, availableSlots: 0 });
    expect(f.pause).toHaveBeenCalledWith("child"); expect(f.pause).not.toHaveBeenCalledWith("root");
  });

  it("guards lone-main growth, pauses children before parent and never automatically resumes", async () => {
    const f = fixture(); f.service.trackRoot("root");
    f.resource({ familyResidentBytes: 990, globalHeadroomBytes: 10 });
    expect(await f.service.check("root")).toMatchObject({ paused: true, activeAgents: 0 });
    expect(f.pause.mock.calls.map(([id]) => id)).toEqual(["root"]);
    f.resource({ familyResidentBytes: 100, globalHeadroomBytes: 900 });
    expect((await f.service.check("root")).paused).toBe(true); expect(f.resume).not.toHaveBeenCalled();
    expect(() => f.service.requireRunnable("root")).toThrow(AgentForkCapacityError);
    await settled(); expect((await f.service.resume("root")).paused).toBe(false); expect(f.resume).toHaveBeenCalledWith("root");
  });

  it("does not repeatedly suspend an acknowledged safety pause during periodic checks", async () => {
    const f = fixture(); f.service.trackRoot("root"); f.resource({ globalHeadroomBytes: 0 });
    await f.service.check("root"); await settled(); await f.service.check("root"); await settled();
    expect(f.pause).toHaveBeenCalledTimes(1);
  });

  it("still checks occupied recursive families after the main view/runtime is untracked", async () => {
    const f = fixture(); await bound(f, "child"); f.service.untrackRoot("root");
    f.config({ agentForkEnabled: false }); f.readResources.mockClear();
    const statuses = await f.service.checkAll();
    expect(statuses).toHaveLength(1); expect(f.pause).toHaveBeenCalledWith("child");
  });

  it("explicit Resume has exact-ID authority through normal load fences, not a global bypass", async () => {
    const f = fixture(); await bound(f, "child");
    f.resource({ familyResidentBytes: 990, globalHeadroomBytes: 10, childResidentBytes: { child: 100 } });
    await f.service.check("root"); await settled();
    expect(f.pause.mock.calls.map(([id]) => id)).toEqual(["child", "root"]);
    f.resource({ familyResidentBytes: 100, globalHeadroomBytes: 900, childResidentBytes: { child: 0 } });
    f.resume.mockImplementation(async id => { expect(() => f.service.requireRunnable(id)).not.toThrow();
      expect(() => f.service.requireRunnable(id === "root" ? "child" : "root")).toThrow(); });
    expect((await f.service.resume("root")).paused).toBe(false);
    expect(f.resume.mock.calls.map(([id]) => id)).toEqual(["child", "root"]);
  });

  it("retains a safety pause when explicit resume fails and requests preservation again", async () => {
    const f = fixture(); f.service.trackRoot("root"); f.resource({ globalHeadroomBytes: 0 }); await f.service.check("root"); await settled();
    f.resource({ globalHeadroomBytes: 900 }); f.resume.mockRejectedValueOnce(new Error("load not acknowledged"));
    expect((await f.service.resume("root")).paused).toBe(true); expect(() => f.service.requireRunnable("root")).toThrow();
  });

  it("periodically checks only tracked roots, including a lone main, and isolates other roots", async () => {
    const f = fixture(); await f.service.status("dormant"); f.service.trackRoot("root"); f.service.trackRoot("other");
    f.readResources.mockClear(); await f.service.checkAll();
    expect(f.readResources.mock.calls.map(([id]) => id).sort()).toEqual(["other", "root"]);
    f.service.untrackRoot("other"); f.readResources.mockClear(); await f.service.checkAll();
    expect(f.readResources.mock.calls.map(([id]) => id)).toEqual(["root"]);
  });

  it("cancels pending admission before reservation without releasing somebody else's lease", async () => {
    const f = fixture(), controller = new AbortController(); controller.abort();
    await expect(f.service.acquire("root", { signal: controller.signal })).rejects.toThrow();
    expect((await f.service.status("root")).activeAgents).toBe(0);
  });

  it("accepts large safe configured limits but validates malformed settings and identifiers", async () => {
    const f = fixture({}, { agentForkEnabled: true, agentMaxConcurrent: Number.MAX_SAFE_INTEGER });
    expect((await f.service.status("root")).maxConcurrent).toBe(Number.MAX_SAFE_INTEGER);
    for (const maximum of [0, -1, 1.5, Number.MAX_SAFE_INTEGER + 1]) {
      f.config({ agentForkEnabled: true, agentMaxConcurrent: maximum });
      await expect(f.service.acquire("root")).rejects.toBeInstanceOf(AgentForkCapacityError);
    }
    await expect(f.service.status("../foreign")).rejects.toThrow(/identity/);
  });

  it("emits owner-specific immutable views without exposing mutable leases to listeners", async () => {
    const f = fixture(), observed: string[] = [];
    const unsubscribe = f.service.onChange(status => { observed.push(status.brainId); status.activeAgents = 999; });
    await bound(f, "child"); await f.service.status("root");
    expect((await f.service.status("child")).activeAgents).toBe(1); expect(observed).toContain("root"); expect(observed).toContain("child");
    unsubscribe();
  });

  it("keeps its reviewed allocation identity through transient unavailable samples until every child is released", async () => {
    const f = fixture(); expect(f.service.allocationFor("root")).toBeUndefined();
    const lease = await bound(f, "child");
    expect(f.service.allocationFor("child")).toEqual({ rootBrainId: "root", maximumBytes: 1000 });
    f.readResources.mockRejectedValueOnce(new Error("transient")); await f.service.status("root");
    expect(f.service.allocationFor("root")).toEqual({ rootBrainId: "root", maximumBytes: 1000 });
    await lease.release({ closeChild: true }); expect(f.service.allocationFor("root")).toBeUndefined();
  });

  it("reports a late bind after disabling as a preserved pause, not a failure that cancels peers", async () => {
    const f = fixture(), lease = await f.service.acquire("root"); f.config({ agentForkEnabled: false });
    await expect(lease.bindChild("child")).rejects.toMatchObject({ name: "AgentForkCapacityError", status: { paused: true, availableSlots: 0, brainId: "child" } });
    expect(f.service.isChild("child")).toBe(true); await lease.release({ closeChild: true });
  });
});
