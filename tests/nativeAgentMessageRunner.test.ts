/** Custody/lease protocol doubles only. Never loads, runs or creates a brain. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { NativeAgentMessageRunner, NativeAgentMessageCleanupPending, NativeAgentMessageParked,
  NativeAgentAdmissionPending, type NativeAgentMessageRunnerOptions } from "../src/main/nativeAgentMessageRunner";
import { AgentForkCapacityError, type AgentForkLease } from "../src/main/agentForkService";
import type { AgentChildRunResult } from "../src/main/toolExecutor";
import type { ChatMessage, ChatResult } from "../src/shared/types";

const runners: NativeAgentMessageRunner[] = [];
afterEach(async () => { for (const runner of runners.splice(0)) await runner.close().catch(() => undefined); });
function deferred<T>() {
  let resolve!: (value: T) => void, reject!: (error: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; }); return { promise, resolve, reject };
}
async function until(predicate: () => boolean) {
  for (let step = 0; step < 100 && !predicate(); step++) await Promise.resolve();
  expect(predicate()).toBe(true);
}
function fixture(childId = "child", requestId = "request-one") {
  const order: string[] = [];
  const actual = { brain: { id: childId }, brainMessage: { id: "reply-id", turnId: requestId, role: "brain",
    get content(): never { throw new Error("Borrowed actual output content must never escape Core custody."); } } } as unknown as ChatResult;
  const message: ChatMessage = { id: "reply-id", turnId: requestId, role: "brain", content: "Fresh admitted saved reply", createdAt: "2026-11-15T00:00:00Z" };
  const release = vi.fn<AgentForkLease["release"]>(async () => { order.push("lease-close-ack"); });
  const bindChild = vi.fn<AgentForkLease["bindChild"]>(async child => { expect(child).toBe(childId); order.push("bind-child"); });
  const lease: AgentForkLease = { id: "lease-id", rootBrainId: "root", bindChild, release };
  const acquire = vi.fn<NativeAgentMessageRunnerOptions["acquire"]>(async () => { order.push("acquire"); return lease; });
  const run = vi.fn<NativeAgentMessageRunnerOptions["run"]>(async () => { order.push("native-run"); return actual; });
  const readConfig = vi.fn<NativeAgentMessageRunnerOptions["readConfig"]>(async () => ({ bestWorkEnabled: true, bestWorkExplorationBranches: 8 }));
  const rootFor = vi.fn<NativeAgentMessageRunnerOptions["rootFor"]>(async () => "root");
  const consume = vi.fn<NativeAgentMessageRunnerOptions["consume"]>(async (value, references) => {
    expect(value).toBe(actual); order.push("consume-start"); const result = await references(value); order.push("core-close-ack"); return result;
  });
  const readMessage = vi.fn<NativeAgentMessageRunnerOptions["readMessage"]>(async (child, id) => {
    expect(order).toContain("core-close-ack"); expect(child).toBe(childId); expect(id).toBe("reply-id"); order.push("fresh-read"); return message;
  });
  const runner = new NativeAgentMessageRunner({ acquire, run, readConfig, rootFor, consume, readMessage }); runners.push(runner);
  const controller = new AbortController(), current = vi.fn(async () => undefined);
  const send = (text = "Exact child task", selectedRequest = requestId) => runner.send("parent", childId, text, controller.signal, selectedRequest, current);
  return { runner, actual, message, lease, acquire, run, readConfig, rootFor, consume, readMessage, bindChild, release, order, controller, current, send };
}

describe("saved native-agent message custody and resource lifecycle", () => {
  it("binds the exact child, runs once, consumes refs, fresh-reads text and only then closes the lease", async () => {
    const f = fixture(), result = await f.send();
    expect(result).toEqual({ childId: "child", turnId: "request-one", messageId: "reply-id", text: "Fresh admitted saved reply" });
    expect(f.order).toEqual(["acquire", "bind-child", "native-run", "consume-start", "core-close-ack", "fresh-read", "lease-close-ack"]);
    expect(f.run).toHaveBeenCalledExactlyOnceWith("child", "Exact child task", expect.any(AbortSignal), "request-one", {
      parentBrainId: "parent", rootBrainId: "root", bestWorkEnabled: true, bestWorkExplorationBranches: 8
    });
    expect(f.run.mock.calls[0]![4]).not.toHaveProperty("output"); expect(f.release).toHaveBeenCalledExactlyOnceWith({ closeChild: true });
  });
  it("deduplicates concurrent requests and completed acknowledgements without another native run", async () => {
    const f = fixture(), pending = deferred<AgentChildRunResult>(); f.run.mockImplementationOnce(() => pending.promise);
    const one = f.send(), two = f.send(); expect(one).toBe(two);
    await until(() => f.run.mock.calls.length === 1); pending.resolve(f.actual);
    expect(await one).toEqual(await two); expect(await f.send()).toEqual(await one);
    expect(f.acquire).toHaveBeenCalledOnce(); expect(f.run).toHaveBeenCalledOnce(); expect(f.consume).toHaveBeenCalledOnce();
  });
  it("rejects reused request identities for different text or child before new effects", async () => {
    const f = fixture(); await f.send();
    await expect(f.send("Changed task")).rejects.toThrow(/reused/);
    await expect(f.runner.send("parent", "another-child", "Exact child task", f.controller.signal, "request-one", f.current)).rejects.toThrow(/reused/);
    expect(f.run).toHaveBeenCalledOnce();
  });
  it("binds and safely releases a returned reservation even when cancellation arrives during acquire", async () => {
    const f = fixture(); f.acquire.mockImplementationOnce(async () => { f.controller.abort(new Error("User stopped")); return f.lease; });
    await expect(f.send()).rejects.toThrow(/User stopped/);
    expect(f.bindChild).toHaveBeenCalledOnce(); expect(f.release).toHaveBeenCalledOnce(); expect(f.run).not.toHaveBeenCalled();
  });
  it("inherits ordinary Best Work defaults and rejects invalid configuration before native dispatch", async () => {
    const defaults = fixture(); defaults.readConfig.mockResolvedValueOnce({}); await defaults.send();
    expect(defaults.run.mock.calls[0]![4]).toMatchObject({ bestWorkEnabled: false, bestWorkExplorationBranches: 16 });
    const invalid = fixture(); invalid.readConfig.mockResolvedValueOnce({ bestWorkExplorationBranches: 17 });
    await expect(invalid.send()).rejects.toThrow(/Best Work/); expect(invalid.run).not.toHaveBeenCalled(); expect(invalid.release).toHaveBeenCalledOnce();
  });
  it("revalidates current lineage/authority immediately before run and refuses another persisted root", async () => {
    const f = fixture(); f.rootFor.mockResolvedValueOnce("different-root");
    await expect(f.send()).rejects.toThrow(/persisted parent\/root/); expect(f.run).not.toHaveBeenCalled(); expect(f.release).toHaveBeenCalledOnce();
    const revoked = fixture(); revoked.current.mockImplementationOnce(async () => undefined).mockImplementationOnce(async () => { throw new Error("Authority changed"); });
    await expect(revoked.send()).rejects.toThrow(/Authority changed/); expect(revoked.run).not.toHaveBeenCalled();
  });
  it("keeps a real completed result in cleanup custody despite cancellation during the run", async () => {
    const f = fixture(); f.run.mockImplementationOnce(async () => { f.controller.abort(new Error("Late Stop")); return f.actual; });
    expect(await f.send()).toMatchObject({ text: "Fresh admitted saved reply" });
    expect(f.consume).toHaveBeenCalledOnce(); expect(f.release).toHaveBeenCalledOnce();
  });
  it("retains the same actual result and lease on consumption failure, with no implicit run or cleanup retry", async () => {
    const f = fixture(); f.consume.mockRejectedValueOnce(new Error("Core copy pressure"));
    await expect(f.send()).rejects.toBeInstanceOf(NativeAgentMessageCleanupPending);
    expect(f.release).not.toHaveBeenCalled(); expect(f.readMessage).not.toHaveBeenCalled();
    await expect(f.send()).rejects.toBeInstanceOf(NativeAgentMessageCleanupPending);
    expect(f.run).toHaveBeenCalledOnce(); expect(f.consume).toHaveBeenCalledOnce();
    expect(await f.runner.retryCleanup("parent", "request-one")).toEqual([{ childId: "child", turnId: "request-one", messageId: "reply-id", text: f.message.content }]);
    expect(f.consume).toHaveBeenNthCalledWith(2, f.actual, expect.any(Function)); expect(f.run).toHaveBeenCalledOnce(); expect(f.release).toHaveBeenCalledOnce();
    expect(await f.send()).toMatchObject({ text: f.message.content });
  });
  it("does not close the lease when consumption's final Core cleanup acknowledgement fails", async () => {
    const f = fixture(); f.consume.mockImplementationOnce(async (actual, references) => { await references(actual); throw new Error("Core close did not acknowledge"); });
    await expect(f.send()).rejects.toBeInstanceOf(NativeAgentMessageCleanupPending);
    expect(f.readMessage).not.toHaveBeenCalled(); expect(f.release).not.toHaveBeenCalled();
    await f.runner.retryCleanup(); expect(f.consume).toHaveBeenCalledTimes(2); expect(f.run).toHaveBeenCalledOnce();
  });
  it("retries a failed fresh ledger read without re-consuming an already closed Core result", async () => {
    const f = fixture(); f.readMessage.mockRejectedValueOnce(new Error("Ledger admission denied"));
    await expect(f.send()).rejects.toBeInstanceOf(NativeAgentMessageCleanupPending); expect(f.release).not.toHaveBeenCalled();
    await f.runner.retryCleanup();
    expect(f.consume).toHaveBeenCalledOnce(); expect(f.readMessage).toHaveBeenCalledTimes(2); expect(f.release).toHaveBeenCalledOnce(); expect(f.run).toHaveBeenCalledOnce();
  });
  it("retries only the original lease release ACK after its failure", async () => {
    const f = fixture(); f.release.mockRejectedValueOnce(new Error("Unload ACK lost"));
    await expect(f.send()).rejects.toBeInstanceOf(NativeAgentMessageCleanupPending);
    await f.runner.retryCleanup();
    expect(f.consume).toHaveBeenCalledOnce(); expect(f.readMessage).toHaveBeenCalledOnce(); expect(f.run).toHaveBeenCalledOnce(); expect(f.release).toHaveBeenCalledTimes(2);
  });
  it("serializes concurrent cleanup retries around the same unresolved child release", async () => {
    const f = fixture(), ack = deferred<void>(); f.release.mockRejectedValueOnce(new Error("First ACK absent")).mockImplementationOnce(() => ack.promise);
    await expect(f.send()).rejects.toBeInstanceOf(NativeAgentMessageCleanupPending);
    const first = f.runner.retryCleanup(), second = f.runner.retryCleanup(); await until(() => f.release.mock.calls.length === 2);
    expect(f.release).toHaveBeenCalledTimes(2); ack.resolve(); await Promise.all([first, second]); expect(f.release).toHaveBeenCalledTimes(2);
  });
  it("recovers each successful peer receipt before reporting another peer's aggregate cleanup failure", async () => {
    const stuck = fixture("child-stuck", "request-stuck"), ready = fixture("child-ready", "request-ready");
    stuck.consume.mockRejectedValue(new Error("Peer Core cleanup is still unavailable")); ready.release.mockRejectedValueOnce(new Error("Initial close ACK missing"));
    const leases = [stuck.lease, ready.lease], source = (child: string) => child === "child-stuck" ? stuck : ready;
    const runner = new NativeAgentMessageRunner({
      acquire: async () => leases.shift()!, readConfig: ready.readConfig, rootFor: ready.rootFor,
      run: (child, text, signal, turnId, context) => source(child).run(child, text, signal, turnId, context),
      consume: (actual, refs) => (actual === stuck.actual ? stuck : ready).consume(actual, refs),
      readMessage: (child, messageId) => source(child).readMessage(child, messageId)
    }); runners.push(runner);
    await expect(runner.send("parent", "child-stuck", "task", stuck.controller.signal, "request-stuck", stuck.current)).rejects.toBeInstanceOf(NativeAgentMessageCleanupPending);
    await expect(runner.send("parent", "child-ready", "task", ready.controller.signal, "request-ready", ready.current)).rejects.toBeInstanceOf(NativeAgentMessageCleanupPending);
    const recover = vi.fn(async (_receipt: unknown) => undefined);
    await expect(runner.retryCleanup(undefined, undefined, recover)).rejects.toThrow(/cleanup remains unconfirmed/);
    expect(recover).toHaveBeenCalledExactlyOnceWith({ childId: "child-ready", turnId: "request-ready", messageId: "reply-id", text: ready.message.content });
    expect(ready.run).toHaveBeenCalledOnce(); expect(stuck.run).toHaveBeenCalledOnce(); expect(ready.consume).toHaveBeenCalledOnce();
    expect(ready.release).toHaveBeenCalledTimes(2); expect(stuck.release).not.toHaveBeenCalled();
  });
  it("retries a failed durable-receipt callback using the cached receipt without inference or re-consumption", async () => {
    const f = fixture(); f.release.mockRejectedValueOnce(new Error("Initial close ACK missing"));
    await expect(f.send()).rejects.toBeInstanceOf(NativeAgentMessageCleanupPending);
    const recover = vi.fn(async (_receipt: unknown) => undefined).mockRejectedValueOnce(new Error("Coordinator durable ACK failed"));
    await expect(f.runner.retryCleanup("parent", "request-one", recover)).rejects.toThrow(/cleanup remains unconfirmed/);
    const receipts = await f.runner.retryCleanup("parent", "request-one", recover);
    expect(receipts).toEqual([{ childId: "child", turnId: "request-one", messageId: "reply-id", text: f.message.content }]);
    expect(recover).toHaveBeenCalledTimes(2); expect(recover.mock.calls[0]).toEqual(recover.mock.calls[1]);
    expect(f.run).toHaveBeenCalledOnce(); expect(f.consume).toHaveBeenCalledOnce(); expect(f.readMessage).toHaveBeenCalledOnce(); expect(f.release).toHaveBeenCalledTimes(2);
  });
  it("holds parked work and its lease without false output consumption, close or rerun", async () => {
    const f = fixture(); f.run.mockResolvedValueOnce({ state: "parked", forkId: "child", turnId: "request-one", checkpointId: "saved-boundary", reason: "Saved pause" });
    await expect(f.send()).rejects.toBeInstanceOf(NativeAgentMessageParked);
    await expect(f.runner.retryCleanup()).rejects.toThrow(/cleanup remains unconfirmed/);
    await expect(f.runner.close()).rejects.toThrow(/cleanup remains unconfirmed/);
    expect(f.consume).not.toHaveBeenCalled(); expect(f.release).not.toHaveBeenCalled(); expect(f.run).toHaveBeenCalledOnce();
  });
  it("retains an exact typed resource pause after binding but has nothing to close when admission itself pauses", async () => {
    const pause = new AgentForkCapacityError({ paused: true, reason: "Resources required" } as any);
    const f = fixture(); f.run.mockRejectedValueOnce(pause); await expect(f.send()).rejects.toBe(pause); expect(f.release).not.toHaveBeenCalled();
    const before = fixture(); before.acquire.mockRejectedValueOnce(pause); await expect(before.send()).rejects.toBeInstanceOf(NativeAgentAdmissionPending);
    await expect(before.runner.close()).resolves.toBeUndefined(); expect(before.bindChild).not.toHaveBeenCalled(); expect(before.run).not.toHaveBeenCalled();
  });
  it("allows the same durable request to admit after a proven no-lease capacity refusal, then runs exactly once", async () => {
    const f = fixture(), refusal = new AgentForkCapacityError({ paused: true, reason: "No free slot yet" } as any);
    f.acquire.mockRejectedValueOnce(refusal);
    const first = f.send(), duplicate = f.send(); expect(first).toBe(duplicate);
    await expect(first).rejects.toMatchObject({ name: "NativeAgentAdmissionPending", parentId: "parent", childId: "child", requestId: "request-one", cause: refusal });
    expect(f.bindChild).not.toHaveBeenCalled(); expect(f.run).not.toHaveBeenCalled(); expect(f.release).not.toHaveBeenCalled();
    expect(await f.send()).toMatchObject({ turnId: "request-one", text: f.message.content });
    expect(await f.send()).toMatchObject({ turnId: "request-one" });
    expect(f.acquire).toHaveBeenCalledTimes(2); expect(f.run).toHaveBeenCalledOnce(); expect(f.release).toHaveBeenCalledOnce();
  });
  it("does not requeue or rerun capacity failures after a lease was returned or invocation started", async () => {
    const refusal = new AgentForkCapacityError({ paused: true, reason: "Family pause" } as any);
    const bound = fixture(); bound.readConfig.mockRejectedValueOnce(refusal);
    await expect(bound.send()).rejects.toBe(refusal); await expect(bound.send()).rejects.toBe(refusal);
    expect(bound.acquire).toHaveBeenCalledOnce(); expect(bound.bindChild).toHaveBeenCalledOnce(); expect(bound.run).not.toHaveBeenCalled(); expect(bound.release).not.toHaveBeenCalled();
    const invoked = fixture(); invoked.run.mockRejectedValueOnce(refusal);
    await expect(invoked.send()).rejects.toBe(refusal); await expect(invoked.send()).rejects.toBe(refusal);
    expect(invoked.acquire).toHaveBeenCalledOnce(); expect(invoked.run).toHaveBeenCalledOnce(); expect(invoked.release).not.toHaveBeenCalled();
  });
  it("never issues an admission retry marker for a cancelled capacity refusal or a cached cancelled attempt", async () => {
    const f = fixture(), refusal = new AgentForkCapacityError({ paused: true, reason: "Capacity changed during Stop" } as any);
    f.acquire.mockImplementationOnce(async () => { f.controller.abort(new Error("User cancelled")); throw refusal; });
    await expect(f.send()).rejects.toBe(refusal);
    await expect(f.runner.send("parent", "child", "Exact child task", new AbortController().signal, "request-one", f.current)).rejects.toBe(refusal);
    expect(f.acquire).toHaveBeenCalledOnce(); expect(f.run).not.toHaveBeenCalled();
    const stopped = fixture(); stopped.controller.abort(new Error("Stopped before admission"));
    await expect(stopped.send()).rejects.toThrow(/Stopped before admission/); expect(stopped.acquire).not.toHaveBeenCalled();
  });
  it("requires private pre-effect issuance rather than manufacturing pending markers from arbitrary errors", () => {
    const refusal = new AgentForkCapacityError({ paused: true } as any);
    expect(() => new NativeAgentAdmissionPending({}, "parent", "child", "request-one", refusal)).toThrow(/actual pre-effect capacity refusal/);
  });
  it("refuses a foreign actual reply, altered scalar refs or a foreign ledger row without closing the child", async () => {
    const foreign = fixture(); foreign.actual.brain.id = "another-child";
    await expect(foreign.send()).rejects.toBeInstanceOf(NativeAgentMessageCleanupPending); expect(foreign.release).not.toHaveBeenCalled();
    const altered = fixture(); altered.consume.mockImplementationOnce(async (actual, refs) => ({ ...await refs(actual), messageId: "replacement-id" }));
    await expect(altered.send()).rejects.toBeInstanceOf(NativeAgentMessageCleanupPending); expect(altered.readMessage).not.toHaveBeenCalled(); expect(altered.release).not.toHaveBeenCalled();
    const ledger = fixture(); ledger.readMessage.mockResolvedValueOnce({ ...ledger.message, turnId: "another-turn" });
    await expect(ledger.send()).rejects.toBeInstanceOf(NativeAgentMessageCleanupPending); expect(ledger.release).not.toHaveBeenCalled();
    await ledger.runner.retryCleanup(); expect(ledger.run).toHaveBeenCalledOnce(); expect(ledger.consume).toHaveBeenCalledOnce();
  });
  it("releases a failed native execution only through actual close ACK and never reruns that request", async () => {
    const f = fixture(); f.run.mockRejectedValueOnce(new Error("Native outcome unknown"));
    await expect(f.send()).rejects.toThrow(/outcome unknown/); await expect(f.send()).rejects.toThrow(/outcome unknown/);
    expect(f.run).toHaveBeenCalledOnce(); expect(f.consume).not.toHaveBeenCalled(); expect(f.release).toHaveBeenCalledOnce();
    expect(await f.runner.retryCleanup()).toEqual([]);
  });
  it("reports a saved error without a success receipt while still releasing confirmed custody", async () => {
    const f = fixture(); f.message.status = "error";
    await expect(f.send()).rejects.toThrow(/saved native-agent reply reports an error/);
    expect(f.release).toHaveBeenCalledOnce(); expect(await f.runner.retryCleanup()).toEqual([]); expect(f.run).toHaveBeenCalledOnce();
  });
  it("close cancels and joins only existing execution/cleanup and prevents any new dispatch", async () => {
    const f = fixture(); f.run.mockImplementationOnce((_child, _text, signal) => new Promise((_yes, no) => {
      signal.addEventListener("abort", () => no(signal.reason), { once: true });
    }));
    const pending = f.send(); await until(() => f.run.mock.calls.length === 1);
    await f.runner.close(); await expect(pending).rejects.toThrow(/runner closed/);
    expect(f.release).toHaveBeenCalledOnce(); expect(f.run).toHaveBeenCalledOnce();
    await expect(f.send("new task", "request-two")).rejects.toThrow(/closing/); expect(f.run).toHaveBeenCalledOnce();
  });
});
