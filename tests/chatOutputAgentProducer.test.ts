/** NEW pre-adoption and final-ACK controls using the genuine Service-issued
 * parent reply plus actual private tool/scope/Core/Registry/SQLite/FS owners.
 * Child inference, fork-copy and process readings remain controlled; the tiny
 * fixture alone uses a one-GiB disk floor. No public feature is enabled. */
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { agentOutputFixture } from "./fixtures/agentOutput";
import { AgentParentOutputScope } from "../src/main/agentOutputTransfer";
import { chatOutputCustodyFor } from "../src/main/chatOutputCustody";

vi.mock("../src/main/diskSpace", async original => {
  const actual = await original<typeof import("../src/main/diskSpace")>();
  return { ...actual, adaptiveDiskReserve: () => 1024 ** 3,
    requireDiskWrite: async (path: string, components: Parameters<typeof actual.requireDiskWrite>[1]) => {
      const measurement = await actual.readDiskSpace(path);
      const baseline = actual.calculateDiskSpaceReport({ ...measurement, components }), remaining = baseline.projectedRemainingBytes;
      const report = { ...baseline, mandatoryReserveBytes: 1024 ** 3,
        projectedAboveReserveBytes: Math.max(0, remaining - 1024 ** 3), paused: remaining <= 1024 ** 3 };
      if (report.paused) throw new actual.DiskReservePauseError(report);
      return report;
    } };
});
const fixtures: Awaited<ReturnType<typeof agentOutputFixture>>[] = [];
beforeAll(() => {
  expect([22, 24]).toContain(Number(process.versions.node.split(".")[0]));
  if (process.env.OMNI_AGENT_PRODUCER_NODE_EXEC) {
    expect(process.execPath).toBe(process.env.OMNI_AGENT_PRODUCER_NODE_EXEC);
    console.info("Agent producer worker runtime", { version: process.version, execPath: process.execPath });
  }
});
afterEach(async () => {
  try { for (const f of fixtures.splice(0).reverse()) await f.close(); }
  finally { vi.restoreAllMocks(); }
});
async function fixture() { const f = await agentOutputFixture(); fixtures.push(f); return f; }
function deferred() {
  let resolve!: () => void, reject!: (error: unknown) => void;
  const promise = new Promise<void>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

describe("actual pre-adoption agent producer custody", () => {
  it("holds the parent before first quota and after an unknown mark ACK, then adopts that same producer after terminal close", async () => {
    const f = await fixture(), entered = deferred(), gate = deferred(); let paused = false, markFailed = false;
    f.p.onReading(async () => {
      if (f.scopes.length && !paused) { paused = true; entered.resolve(); await gate.promise; }
    });
    const realMark = AgentParentOutputScope.prototype.markAdopted;
    const mark = vi.spyOn(AgentParentOutputScope.prototype, "markAdopted").mockImplementation(function(this: AgentParentOutputScope, core, result) {
      realMark.call(this, core, result);
      if (!markFailed) { markFailed = true; throw new Error("pre-attached mark ACK lost"); }
    });
    const running = f.run();
    void running.then(result => {
      if (!paused) entered.reject(new Error(`Controller ended before producer attachment: ${result.actionEvents?.[0]?.execution?.error ?? "no agent execution"}`));
    }, entered.reject);
    await entered.promise;
    const scope = f.scopes[0]!, result = f.parentResult, core = chatOutputCustodyFor(result)!;
    const parentEnds = () => vi.mocked(f.service.engine.endChatOutputReceive).mock.calls.filter(([target]) => target.brainId === "brain").length;
    try {
      expect(scope.parentResult).toBe(result); expect(scope.parentCore).toBe(core);
      scope.requireAttachment(core, result);
      expect(f.childSend).not.toHaveBeenCalled(); expect(f.fork).not.toHaveBeenCalled();
      await f.finish(); // Actual terminal participant ends while the first real scope reservation is awaiting its measurement.
      expect(parentEnds()).toBe(0);
      expect(() => core.requireResult(result)).not.toThrow();
      await expect(core.retryCompletion()).rejects.toThrow(/ended copy\/receipt boundary/);
      expect(() => core.requireSavedOriginRetirement(f.parentExpectation)).toThrow(/no-future-copy/);
      expect(() => core.attachAgentParentOutput(Object.create(AgentParentOutputScope.prototype))).toThrow(/privately issued/);
    } finally { gate.resolve(); }
    await expect(running).rejects.toThrow(/pre-attached mark ACK lost/);
    expect(markFailed).toBe(true); expect(mark).toHaveBeenCalledTimes(1);
    expect(parentEnds()).toBe(0); expect(() => core.requireResult(result)).not.toThrow();
    await expect(core.completeAgentParentOutputAdoption(scope, result)).rejects.toThrow(/fully acknowledged/);
    await expect(core.retryCompletion()).rejects.toThrow(/ended copy\/receipt boundary/);
    // This is the same actual Service/source/scope: no new Controller send,
    // fork, requestStream or fresh input is used to acknowledge the transfer.
    await f.service.adoptAgentParentOutput(result, scope);
    expect(mark).toHaveBeenCalledTimes(2); expect(parentEnds()).toBe(1);
    expect(() => core.requireResult(result)).toThrow(/no open issued/);
    expect(() => core.requireSavedOriginRetirement(f.parentExpectation)).not.toThrow();
    expect(f.childSend).toHaveBeenCalledTimes(1); expect(f.fork).toHaveBeenCalledTimes(1);
  });

  it("retries actual Service completion after token retirement and a final ACK loss using only the weak exact retired identity", async () => {
    const f = await fixture(); await f.run();
    const result = f.parentResult, scope = f.scopes[0]!, core = chatOutputCustodyFor(result)!, binding = scope.adoption(core, result);
    const receive = vi.mocked(f.service.engine.endChatOutputReceive), realReceive = receive.getMockImplementation()!;
    let receiveFailed = false, completeFailed = false;
    receive.mockImplementation(async target => {
      await realReceive(target);
      if (target.brainId === "brain" && !receiveFailed) { receiveFailed = true; throw new Error("producer parent receive-end ACK lost"); }
    });
    await expect(f.finish()).rejects.toThrow(/receive-end ACK lost/);
    for (const lease of binding.leases) expect(() => lease.requireHeld()).toThrow(/no longer open/);
    const realComplete = core.completeAgentParentOutputAdoption;
    const complete = vi.spyOn(core, "completeAgentParentOutputAdoption").mockImplementation(async (actualScope, actualResult) => {
      await realComplete.call(core, actualScope, actualResult);
      if (!completeFailed) { completeFailed = true; throw new Error("actual Service COMPLETE ACK lost"); }
    });
    const freshProof = vi.spyOn(scope, "requireAdoption").mockImplementation(() => { throw new Error("No old source/epoch proof during completion ACK cleanup."); });
    const freshTuple = vi.spyOn(scope, "adoption").mockImplementation(() => { throw new Error("No fresh adoption tuple during completion ACK cleanup."); });
    const reserve = vi.spyOn(f.p.registry, "reserveHostReceive").mockRejectedValue(new Error("No new copy allocation during completion ACK cleanup."));
    try {
      await expect(f.service.adoptAgentParentOutput(result, scope)).rejects.toThrow(/Service COMPLETE ACK lost/);
      expect(completeFailed).toBe(true);
      expect(() => scope.parentResult).toThrow(/retired/);
      expect(() => core.requireResult(result)).toThrow(/no open issued/);
      expect(() => core.adoptAgentParentOutput(scope, { ...result })).toThrow(/another exact result\/Core/);
      await expect(core.completeAgentParentOutputAdoption(scope, { ...result })).rejects.toThrow(/fully acknowledged/);
      await f.service.adoptAgentParentOutput(result, scope);
      expect(() => core.requireSavedOriginRetirement(f.parentExpectation)).not.toThrow();
      expect(freshProof).not.toHaveBeenCalled(); expect(freshTuple).not.toHaveBeenCalled(); expect(reserve).not.toHaveBeenCalled();
      expect(f.childSend).toHaveBeenCalledTimes(1); expect(f.fork).toHaveBeenCalledTimes(1);
    } finally { freshProof.mockRestore(); freshTuple.mockRestore(); reserve.mockRestore(); complete.mockRestore(); }
  });
});
