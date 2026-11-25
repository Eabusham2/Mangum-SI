/** Real Main private-source/Controller/tool/Core/SQLite/file seams, with inert
 * child inference/load/fork-copy and controlled process readings. Checkpoint
 * fixtures also control raw free RAM for terminal observation; their injected
 * copy pressure is a separate, real admission decision over fixture readings.
 * The 1GiB fixture disk floor uses real statfs; production remains 20GiB. */
import { readFile } from "node:fs/promises";
import { afterEach, describe, expect, it, vi } from "vitest";
import { agentOutputFixture } from "./fixtures/agentOutput";
import { AgentParentOutputPending, AgentParentOutputScope, AgentParentObservationSource } from "../src/main/agentOutputTransfer";
import { BrainService } from "../src/main/brainService";
import { chatOutputCustodyFor } from "../src/main/chatOutputCustody";
import { requireAgentParentExecution } from "../src/main/toolExecutor";
import { chatHash } from "./fixtures/chatOutputReceive";

const fixtureHost = vi.hoisted(() => ({ checkpoint: false }));
vi.mock("node:os", async original => {
  const actual = await original<typeof import("node:os")>();
  return { ...actual, freemem: () => fixtureHost.checkpoint ? 2 * 1024 ** 3 : actual.freemem() };
});
vi.mock("../src/main/diskSpace", async original => {
  const actual = await original<typeof import("../src/main/diskSpace")>();
  return { ...actual, adaptiveDiskReserve: () => 1024 ** 3,
    requireDiskWrite: async (path: string, components: Parameters<typeof actual.requireDiskWrite>[1]) => {
      const measurement = await actual.readDiskSpace(path);
      const originalReport = actual.calculateDiskSpaceReport({ ...measurement, components });
      const remaining = originalReport.projectedRemainingBytes;
      const report = { ...originalReport, mandatoryReserveBytes: 1024 ** 3,
        projectedAboveReserveBytes: Math.max(0, remaining - 1024 ** 3), paused: remaining <= 1024 ** 3 };
      if (report.paused) throw new actual.DiskReservePauseError(report);
      return report;
    } };
});
const fixtures: Awaited<ReturnType<typeof agentOutputFixture>>[] = [];
afterEach(async () => {
  try { for (const f of fixtures.splice(0).reverse()) await f.close(); }
  finally { fixtureHost.checkpoint = false; vi.restoreAllMocks(); }
});
async function fixture(options?: Parameters<typeof agentOutputFixture>[0]) {
  fixtureHost.checkpoint = options?.checkpointStart === true;
  const f = await agentOutputFixture(options); fixtures.push(f); return f;
}

describe("actual parent-agent output transfer", () => {
  it("stages each complete unchanged graph before closing its child slot, then adopts existing parent rows through the actual Core", async () => {
    const f = await fixture({ workers: 2, text: " \n€𐐀 child body\t" });
    const result = await f.run();
    expect(chatOutputCustodyFor(result)).toBe(chatOutputCustodyFor(f.parentResult)); expect(result.brainMessage).toBe(f.parentResult.brainMessage);
    expect(f.fork).toHaveBeenCalledTimes(2); expect(f.childSend).toHaveBeenCalledTimes(2);
    expect(f.closed).toHaveLength(2); expect((await f.family.status("brain")).activeAgents).toBe(0);
    expect(f.sources).toHaveLength(2); expect(f.scopes).toHaveLength(1);
    const event = result.actionEvents?.[0]; expect(event?.execution?.state, event?.execution?.error).toBe("complete");
    const output = event!.execution!.output as { results: Array<{ response: string; actionEvents: unknown[] }> };
    expect(output.results).toHaveLength(2);
    for (let index = 0; index < f.sources.length; index++) {
      const source = f.sources[index]!, binding = source.binding(f.p.registry);
      const file = await readFile(`${f.p.brainDirectory}/engine/${binding.relativePath}`);
      expect(file.length).toBe(binding.bytes); expect(chatHash(file)).toBe(binding.sha256);
      const saved = JSON.parse(file.toString("utf8")) as { projection: { response: string; actionEvents: unknown[] } };
      expect(saved.projection.response).toBe(" \n€𐐀 child body\t");
      expect(saved.projection.actionEvents).toEqual(f.children[index]!.result.actionEvents);
      expect(output.results[index]!.response).toBe(saved.projection.response);
    }
    const rows = () => f.p.db.prepare("SELECT token,bytes,state FROM leases WHERE owner='brain' AND kind='ram' ORDER BY token").all();
    const before = rows(); expect(before.some(row => Number(row.bytes) > 262144)).toBe(true);
    const scope = f.scopes[0]!;
    await expect(scope.retireAdopted({} as never)).rejects.toThrow(/transferred to this Core/);
    await f.finish();
    const after = rows(); expect(after.length).toBeLessThan(before.length);
    expect(f.childSend).toHaveBeenCalledTimes(2);
  });

  it("keeps public dispatch disabled and rejects fabricated scope/source/parent context without a fork", async () => {
    const f = await fixture({ enabled: false });
    const result = await f.run();
    expect(f.fork).not.toHaveBeenCalled(); expect(f.childSend).not.toHaveBeenCalled();
    expect(result.actionEvents?.[0]?.execution?.error).toMatch(/not yet enabled/);
    f.tools.setAgentParentTransferEnabled(true);
    const forged = await f.tools.execute({ brainId: "brain", toolId: "agent.fork", action: "start", arguments: { objective: "unchanged" } },
      undefined, "unissued-parent", undefined, { actionEventId: "forged-action", chatTurnId: "logical-turn" });
    expect(forged.error).toMatch(/privately issued original parent action/); expect(f.fork).not.toHaveBeenCalled();
    expect(() => Object.create(AgentParentOutputScope.prototype).require()).toThrow(/privately issued parent scope/);
    await expect(f.p.registry.reserveAgentParentObservationStorage(Object.create(AgentParentObservationSource.prototype))).rejects.toThrow(/privately issued registry\/source/);
    await f.finish();
  });

  it("retries only exact post-publication scratch and child-release cleanup after the original child producer already closed", async () => {
    const f = await fixture(); let scratchFault = true;
    const realEnd = AgentParentOutputScope.prototype.endScratch;
    vi.spyOn(AgentParentOutputScope.prototype, "endScratch").mockImplementation(async function(this: AgentParentOutputScope, lease) {
      await realEnd.call(this, lease);
      if (scratchFault) { scratchFault = false; throw new Error("actual scratch-close ACK lost"); }
    });
    await f.run();
    const scope = f.scopes[0]!; expect(f.childSend).toHaveBeenCalledTimes(1); expect(f.sources).toHaveLength(1);
    expect(f.closed).toHaveLength(0); expect((await f.family.status("brain")).activeAgents).toBe(1);
    let leaseFault = true;
    f.closeFault(async () => { if (leaseFault) { leaseFault = false; throw new Error("actual child close refused once"); } });
    await expect(scope.retryPendingChildren()).rejects.toBeInstanceOf(AgentParentOutputPending);
    expect(f.childSend).toHaveBeenCalledTimes(1); expect(f.sources).toHaveLength(1);
    await scope.retryPendingChildren();
    expect(f.closed).toHaveLength(1); expect((await f.family.status("brain")).activeAgents).toBe(0);
    expect(f.childSend).toHaveBeenCalledTimes(1); expect(f.fork).toHaveBeenCalledTimes(1);
  });

  it("retains the parent charge and original references until the same post-release source-tail ACK settles", async () => {
    const f = await fixture(); let fail = true;
    const retire = AgentParentObservationSource.prototype.retireReadBacking;
    vi.spyOn(AgentParentObservationSource.prototype, "retireReadBacking").mockImplementation(function(this: AgentParentObservationSource) {
      retire.call(this);
      if (fail) { fail = false; throw new Error("source read-backing retirement ACK lost"); }
    });
    await f.run();
    const scope = f.scopes[0]!, source = f.sources[0]!;
    expect(f.closed).toHaveLength(1); expect(source.child.hasResult).toBe(true); expect(source.child.transferred).toBe(false);
    expect(f.p.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE owner='brain' AND kind='ram' AND bytes>262144").get()!.n).toBeGreaterThan(0);
    const reserve = vi.spyOn(f.p.registry, "reserveHostReceive").mockRejectedValue(new Error("No new allocation is allowed during fixed tail cleanup."));
    await scope.retryPendingChildren();
    expect(source.child.hasResult).toBe(false); expect(source.child.transferred).toBe(true);
    expect(reserve).not.toHaveBeenCalled(); expect(f.childSend).toHaveBeenCalledTimes(1); expect(f.fork).toHaveBeenCalledTimes(1);
  });

  it("finishes only previously published child cleanup after an unrelated parent epoch while fresh source reads remain refused", async () => {
    const f = await fixture(); let fail = true;
    const end = AgentParentOutputScope.prototype.endScratch;
    vi.spyOn(AgentParentOutputScope.prototype, "endScratch").mockImplementation(async function(this: AgentParentOutputScope, lease) {
      await end.call(this, lease);
      if (fail) { fail = false; throw new Error("scratch-close ACK lost before new epoch"); }
    });
    await f.run();
    const scope = f.scopes[0]!, source = f.sources[0]!;
    expect(source.child.hasResult).toBe(true); expect(f.closed).toHaveLength(0);
    f.p.registry.selectActiveRuntime("brain", 1024 ** 3, 8 * 1024 ** 3);
    expect(() => scope.require()).toThrow(/selected runtime, path, process or RAM epoch/);
    const reserve = vi.spyOn(f.p.registry, "reserveHostReceive").mockRejectedValue(new Error("No allocation on fixed cleanup."));
    await scope.retryPendingChildren();
    expect(source.child.transferred).toBe(true); expect(source.child.hasResult).toBe(false); expect(f.closed).toHaveLength(1);
    expect(reserve).not.toHaveBeenCalled(); expect(f.childSend).toHaveBeenCalledTimes(1);
    expect(() => source.openRead(f.p.registry)).toThrow(/selected runtime, path, process or RAM epoch/);
  });

  it("retires executor graph references at the actual Core boundary and settles the same lost retirement ACK without a new grant", async () => {
    const f = await fixture(); await f.run();
    const scope = f.scopes[0]!, core = chatOutputCustodyFor(f.parentResult)!;
    const retire = f.tools.retireAgentParentOutput; let fail = true;
    vi.spyOn(f.tools, "retireAgentParentOutput").mockImplementation(function(this: typeof f.tools, execution, actualScope) {
      retire.call(this, execution, actualScope);
      if (fail) { fail = false; throw new Error("retained executor retirement ACK lost"); }
    });
    await expect(f.finish()).rejects.toThrow(/retirement ACK lost/);
    expect(() => requireAgentParentExecution(scope.execution, scope)).toThrow(/private authorized ToolExecutor issuer/);
    const reserve = vi.spyOn(f.p.registry, "reserveHostReceive").mockRejectedValue(new Error("No new grant during retirement ACK retry."));
    await core.retryCompletion();
    expect(reserve).not.toHaveBeenCalled(); expect(f.childSend).toHaveBeenCalledTimes(1);
    await scope.retireAdopted(core); // Exact post-terminal ACK is idempotent.
  });

  it("preserves the actual queued parent action after the ordinary reply-complete-learning generation phase", async () => {
    const f = await fixture({ replyPhaseBeforeReturn: true });
    const result = await f.run();
    expect(chatOutputCustodyFor(result)).toBe(chatOutputCustodyFor(f.parentResult)); expect(result.brainMessage).toBe(f.parentResult.brainMessage);
    expect(f.fork).toHaveBeenCalledTimes(1); expect(f.childSend).toHaveBeenCalledTimes(1);
    expect(result.actionEvents?.[0]?.execution?.state).toBe("complete");
    expect(f.sources).toHaveLength(1); expect(f.closed).toHaveLength(1);
    await f.finish();
  });
});

describe("pre-Core checkpoint agent RAM carry", () => {
  it.each(["increase", "restoration", "unselected"] as const)("keeps the actual scope, leases and journal through %s", async disposition => {
    const f = await fixture({ checkpointStart: true });
    let pressured = false;
    f.service.setChatOutputSourceMemoryReading(async () => {
      const reading = await f.p.measure();
      return pressured ? { ...reading, freeBytes: 4096 } : reading;
    });
    f.beforeChildReturn(() => { pressured = true; });
    let held!: () => void;
    const heldNotice = new Promise<void>(resolve => { held = resolve; });
    f.actions.on("stream", event => { if (event.type === "chat-output-recovery" && event.state === "held") held(); });
    const run = f.run(AbortSignal.timeout(4500));
    await Promise.race([heldNotice, run.then(() => { throw new Error("Checkpoint did not retain the child copy."); })]);

    let settleAfterAssertionFailure: (() => void) | undefined;
    try {
      const { registry, db } = f.p, scope = f.scopes[0]!, original = scope.environment.runtimeEpoch;
      const journalSources = [...f.operationSources], child = f.children[0]!.result;
      expect(() => scope.parentCore).toThrow(/Core data has retired/);
      expect(f.workerRequests.map(request => request.method)).toEqual(["chat"]);
      expect(journalSources.map(source => source.binding(registry).kind)).toEqual(["objective", "request", "dispatch-intent"]);
      const rows = () => db.prepare("SELECT token,bytes,state,committed FROM leases WHERE owner='brain' AND kind='ram' ORDER BY token").all();
      const before = rows();
      expect(before.length).toBeGreaterThan(2);
      const scopes = Object.freeze([scope]);
      const requireReview = (cohort: readonly AgentParentOutputScope[]) => {
        if (cohort.length !== 1 || cohort[0] !== scope) throw new Error("Wrong checkpoint review cohort.");
      };
      expect(() => registry.prepareCheckpointAgentRamCarry(scopes, requireReview)).toThrow(/RAM review.*cohort|review guard/i);
      // The trusted Main panel is tested separately. At this seam authorize
      // only the real fixture Service/guard/cohort; Registry and Scope stay real.
      vi.spyOn(BrainService.prototype, "requireCheckpointAgentRamReviewGuard").mockImplementation(function (this: BrainService, guard, cohort) {
        if (this !== f.service || guard !== requireReview) throw new Error("Wrong checkpoint review guard.");
        requireReview(cohort);
      });
      if (disposition === "unselected") {
        const foreign = await registry.reserveHostReceive("brain", f.p.child.pid!, 0, 4096, f.p.measure, () => undefined);
        try {
          expect(() => registry.prepareCheckpointAgentRamCarry(scopes, requireReview)).toThrow(/foreign actual receive allocation/);
          expect(() => scope.require()).not.toThrow();
        } finally { await foreign.endAllocationPhase(); }
      }
      const carry = registry.prepareCheckpointAgentRamCarry(scopes, requireReview);
      settleAfterAssertionFailure = () => registry.cancelCheckpointAgentRamCarry(carry);
      expect(() => scope.require()).toThrow(AgentParentOutputPending);
      expect(() => registry.selectActiveRuntime("brain", 1024 ** 3, 9 * 1024 ** 3)).toThrow(/checkpoint.*review/i);
      await expect(registry.reserveHostReceive("brain", f.p.child.pid!, 0, 4096, f.p.measure, () => undefined)).rejects.toThrow(/epoch transition/);
      expect(rows()).toEqual(before);

      if (disposition === "unselected") {
        registry.cancelCheckpointAgentRamCarry(carry);
        registry.cancelCheckpointAgentRamCarry(carry);
        expect(registry.activeRuntimeEpoch("brain")).toBe(original);
      } else {
        const prior = registry.status().activeRuntimeBudgets.find(row => row.brainId === "brain")!.budgetBytes;
        const selected = disposition === "restoration"
          ? await registry.admitRuntime("brain", 1024 ** 3, 9 * 1024 ** 3, { mode: "manual", physicalCeilingBytes: 12 * 1024 ** 3,
            availableRamBytes: 4 * 1024 ** 3, minimumAdditionalBytes: 0 }, undefined, carry)
          : registry.selectActiveRuntime("brain", 1024 ** 3, 9 * 1024 ** 3, undefined, carry);
        settleAfterAssertionFailure = () => {
          registry.rollbackSelection(selected);
          registry.acceptCheckpointAgentRamCarry(carry, selected, registry.requireRestoredRuntimeSelection(selected));
        };
        expect(() => registry.cancelCheckpointAgentRamCarry(carry)).toThrow(/original.*selection/i);
        expect(() => registry.requireCheckpointAgentRamReviewSelection(carry, { ...selected }, original, prior, "increase")).toThrow(/exact.*selection/i);
        expect(() => registry.rollbackSelection({ ...selected })).toThrow(/exact issued selection/i);
        if (disposition === "restoration") registry.rollbackSelection(selected);
        const epoch = disposition === "increase" ? selected.epoch : registry.requireRestoredRuntimeSelection(selected);
        expect(epoch).toBeGreaterThan(original);
        expect(registry.requireCheckpointAgentRamReviewSelection(carry, selected, original, prior, disposition)).toMatchObject({
          epoch, budget: disposition === "increase" ? 9 * 1024 ** 3 : prior
        });
        if (disposition === "increase") {
          const adopt = scope.acceptCheckpointEpochCarry.bind(scope);
          vi.spyOn(scope, "acceptCheckpointEpochCarry").mockImplementationOnce(actual => {
            adopt(actual);
            throw new Error("Scope pointer adoption ACK lost.");
          });
          expect(() => registry.acceptCheckpointAgentRamCarry(carry, selected, epoch)).toThrow(/adoption ACK lost/);
          expect(() => scope.require()).toThrow(AgentParentOutputPending);
          await expect(registry.reserveHostReceive("brain", f.p.child.pid!, 0, 4096, f.p.measure, () => undefined)).rejects.toThrow(/epoch transition/);
        }
        registry.acceptCheckpointAgentRamCarry(carry, selected, epoch);
        settleAfterAssertionFailure = undefined;
        expect(scope.environment.runtimeEpoch).toBe(epoch);
        expect(scope.originEpoch).toBe(original);
        registry.acceptCheckpointAgentRamCarry(carry, selected, epoch); // Exact ACK replay only.
      }
      settleAfterAssertionFailure = undefined;
      expect(() => scope.require()).not.toThrow();
      expect(rows()).toEqual(before);
      expect(f.operationSources).toEqual(journalSources);
      expect(f.children[0]!.result).toBe(child);
    } finally {
      pressured = false;
      try { settleAfterAssertionFailure?.(); } finally { await run.catch(() => undefined); }
    }

    const result = await run;
    expect(f.childSend).toHaveBeenCalledOnce();
    expect(f.checkpointCopy).toHaveBeenCalledOnce();
    expect(result.actionEvents?.[0]?.execution).toMatchObject({ state: "complete", output: { workersStarted: 1 } });
    chatOutputCustodyFor(result)!.requireAgentParentOutputRegistration(f.scopes[0]!, f.parentResult);
    await f.finish();
  }, 7000);

  it("refuses to seal a live fork or child run before those original callbacks settle", async () => {
    const f = await fixture({ checkpointStart: true });
    const realFork = f.checkpointCopy.getMockImplementation()!;
    const refusals: unknown[] = [];
    const tryReview = () => {
      try { f.scopes[0]!.checkpointReviewInventory(f.p.registry); refusals.push(undefined); }
      catch (error) { refusals.push(error); }
    };
    f.checkpointCopy.mockImplementation(async (...args) => { tryReview(); return realFork(...args); });
    f.beforeChildReturn(tryReview);
    const result = await f.run(AbortSignal.timeout(6500));
    expect(f.checkpointCopy).toHaveBeenCalledOnce(); expect(f.childSend).toHaveBeenCalledOnce();
    expect(refusals).toEqual(Array.from({ length: 2 }, () =>
      expect.objectContaining({ message: expect.stringMatching(/quiescent fork\/runner\/binding/) })));
    expect(result.actionEvents?.[0]?.execution?.state, result.actionEvents?.[0]?.execution?.error).toBe("complete");
    await f.finish();
  }, 9000);
});
