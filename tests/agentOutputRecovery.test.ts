/** Real Service/Controller/tool/Registry review with synthetic saved turns,
 * controlled process readings and inert child inference/Load/fork-copy. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { agentOutputFixture } from "./fixtures/agentOutput";
import { installAgentOutputReview, occupyAgentParentHeadroom } from "./fixtures/agentOutputReview";
import { AgentChildOutput, AgentParentOutputPending, AgentParentOutputScope } from "../src/main/agentOutputTransfer";
import { chatOutputCustodyFor } from "../src/main/chatOutputCustody";

vi.mock("../src/main/diskSpace", async original => {
  const actual = await original<typeof import("../src/main/diskSpace")>();
  return { ...actual, adaptiveDiskReserve: () => 1024 ** 3 };
});
const fixtures: Awaited<ReturnType<typeof agentOutputFixture>>[] = [];
// Negative-only uncertain owners deliberately remain strongly held until this
// fixture worker exits. They are NOT treated as successful cleanup receipts.
const expectedRetained: Awaited<ReturnType<typeof agentOutputFixture>>[] = [];
let progress = "done";
afterEach(async () => {
  if (progress !== "done") process.stderr.write(`Recovery diagnostic await: ${progress}\n`);
  try { for (const f of fixtures.splice(0).reverse()) await f.close(); } finally { vi.restoreAllMocks(); }
});
function deferred() { let resolve!: () => void; const promise = new Promise<void>(yes => { resolve = yes; }); return { promise, resolve }; }
async function fixture(options: Parameters<typeof agentOutputFixture>[0] = {}) {
  // Keep the real pending promise below the machine's separately measured
  // physical verifier. Pressure is against this smaller actual owner ceiling,
  // not a fabricated free-memory observation or a lowered production guard.
  const f = await agentOutputFixture({ parentRamBudgetBytes: 112 * 1024 ** 2, ...options }); fixtures.push(f); return f;
}
function held(f: Awaited<ReturnType<typeof agentOutputFixture>>) {
  const event = deferred(); f.actions.on("stream", value => { if (value.type === "chat-output-recovery" && value.state === "held") event.resolve(); });
  return event.promise;
}

describe("same deferred-agent frame resource recovery", () => {
  it("carries the original pending parent leases after real RAM review and finishes without repeating a child or Worker request", async () => {
    progress = "fixture";
    const f = await fixture(); let occupied = false;
    const wait = AgentParentOutputScope.prototype.waitForRecovery;
    const reserve = AgentParentOutputScope.prototype.reserve;
    vi.spyOn(AgentParentOutputScope.prototype, "reserve").mockImplementation(function(this: AgentParentOutputScope, body, forecast, guard) {
      process.stderr.write(`Recovery allocation bytes: body=${body} forecast=${forecast}\n`);
      return reserve.call(this, body, forecast, guard);
    });
    vi.spyOn(AgentParentOutputScope.prototype, "waitForRecovery").mockImplementation(function(this: AgentParentOutputScope, cause) {
      let error = cause; for (let count = 0; count < 8 && error instanceof AgentParentOutputPending; count++) error = error.operationError;
      process.stderr.write(`Recovery diagnostic refusal: ${error instanceof Error ? error.message : "non-error"}\n`);
      process.stderr.write(`Recovery counters: ${JSON.stringify({ budgets: f.p.registry.status().activeRuntimeBudgets,
        global: f.p.registry.status().globalRamCeilingBytes,
        pending: f.p.db.prepare("SELECT owner,SUM(bytes) AS n FROM leases WHERE kind='ram' AND state='pending' GROUP BY owner").all() })}\n`);
      return wait.call(this, cause);
    });
    f.beforeChildReturn(async () => { if (!occupied) { occupied = true; await occupyAgentParentHeadroom(f); } });
    const waiting = held(f), run = f.run(); progress = "held-notification"; await waiting;
    progress = "held-assertions";
    const original = f.parentResult, scope = f.scopes[0]!, execution = scope.execution;
    expect(f.childSend).toHaveBeenCalledTimes(1); expect(f.fork).toHaveBeenCalledTimes(1); expect(f.closed).toHaveLength(0);
    const oldEpoch = f.p.registry.activeRuntimeEpoch("brain"), tokens = f.p.db.prepare("SELECT token FROM leases WHERE owner='brain' AND kind='ram' ORDER BY token").all();
    progress = "install-review"; const review = await installAgentOutputReview(f);
    progress = "actual-review"; await review.increase();
    progress = "original-agent-frame"; const result = await run;
    expect(chatOutputCustodyFor(result)).toBe(chatOutputCustodyFor(original)); expect(result.brainMessage).toBe(original.brainMessage);
    expect(f.scopes).toEqual([scope]); expect(scope.execution).toBe(execution);
    expect(f.p.registry.activeRuntimeEpoch("brain")).toBeGreaterThan(oldEpoch!);
    const surviving = new Set(f.p.db.prepare("SELECT token FROM leases WHERE owner='brain' AND kind='ram'").all().map(row => row.token));
    expect(tokens.some(row => surviving.has(row.token))).toBe(true);
    expect(f.childSend).toHaveBeenCalledTimes(1); expect(f.fork).toHaveBeenCalledTimes(1); expect(f.closed).toHaveLength(1);
    expect(review.query).not.toHaveBeenCalled(); expect(review.update).not.toHaveBeenCalled();
    expect(result.actionEvents?.[0]?.execution?.output).toMatchObject({ workersRequested: 1, pendingWorkers: 0,
      results: [{ response: " \n€𐐀 unchanged child\t", state: "complete" }] });
    progress = "parent-final-retirement"; await f.finish(); progress = "done";
  });

  it("keeps a completed child through Stop before its first parent copy and dispatches none of the original remaining workers", async () => {
    const f = await fixture({ workers: 3 }); let occupied = false;
    f.beforeChildReturn(async () => { if (!occupied) { occupied = true; await occupyAgentParentHeadroom(f); } });
    const waiting = held(f), run = f.run(); await waiting;
    f.actions.cancel("brain", f.p.owner.turnId);
    expect(f.childSend).toHaveBeenCalledTimes(1); expect(f.closed).toHaveLength(0);
    const review = await installAgentOutputReview(f); await review.increase();
    const result = await run;
    expect(f.childSend).toHaveBeenCalledTimes(1); expect(f.fork).toHaveBeenCalledTimes(1); expect(f.closed).toHaveLength(1);
    const output = result.actionEvents?.[0]?.execution?.output as { workersRequested: number; pendingWorkers: number; results: Array<{ response: string }> };
    expect(output.workersRequested).toBe(3); expect(output.pendingWorkers).toBe(2); expect(output.results[0]!.response).toBe(" \n€𐐀 unchanged child\t");
    expect(review.query).not.toHaveBeenCalled();
    await f.finish();
  });

  it("resumes the same held multiworker cohort then completes every still-authorized ordinal without duplicate child work", async () => {
    progress = "multi-fixture";
    const f = await fixture({ workers: 4, maxConcurrent: 2 }); let occupied = false;
    const wait = AgentParentOutputScope.prototype.waitForRecovery;
    vi.spyOn(AgentParentOutputScope.prototype, "waitForRecovery").mockImplementation(function(this: AgentParentOutputScope, cause) {
      let error = cause; for (let count = 0; count < 8 && error instanceof AgentParentOutputPending; count++) error = error.operationError;
      process.stderr.write(`Multiworker diagnostic refusal: ${error instanceof Error ? error.message : "non-error"}\n`);
      return wait.call(this, cause);
    });
    f.beforeChildReturn(async () => { if (!occupied) { occupied = true; await occupyAgentParentHeadroom(f); } });
    const waiting = held(f), run = f.run();
    progress = "multi-held-notification";
    await Promise.race([waiting, run.then(result => { throw new Error(`Actual batch ended before expected hold: ${result.actionEvents?.[0]?.execution?.error ?? "no execution error"}`); })]);
    const started = f.childSend.mock.calls.map(([id]) => id);
    progress = "multi-install-review"; const review = await installAgentOutputReview(f);
    progress = "multi-actual-review"; await review.increase();
    progress = "multi-original-frame"; const result = await run;
    expect(f.childSend).toHaveBeenCalledTimes(4); expect(f.fork).toHaveBeenCalledTimes(4); expect(new Set(f.childSend.mock.calls.map(([id]) => id)).size).toBe(4);
    expect(f.childSend.mock.calls.slice(0, started.length).map(([id]) => id)).toEqual(started);
    expect(f.closed).toHaveLength(4);
    const output = result.actionEvents?.[0]?.execution?.output as { pendingWorkers: number; results: Array<{ ordinal: number }> };
    expect(output.pendingWorkers).toBe(0); expect(output.results.map(row => row.ordinal)).toEqual([0, 1, 2, 3]);
    progress = "multi-final-retirement"; await f.finish(); progress = "done";
  });

  it("keeps the same frame after a real save rollback/restored epoch, then accepts a later genuine review without replay", async () => {
    const f = await fixture(); let occupied = false, heldCount = 0;
    f.beforeChildReturn(async () => { if (!occupied) { occupied = true; await occupyAgentParentHeadroom(f); } });
    const first = deferred(), second = deferred();
    f.actions.on("stream", event => { if (event.type === "chat-output-recovery" && event.state === "held") {
      heldCount++; if (heldCount === 1) first.resolve(); if (heldCount === 2) second.resolve();
    } });
    const run = f.run(); await first.promise;
    const scope = f.scopes[0]!, oldEpoch = f.p.registry.activeRuntimeEpoch("brain"), review = await installAgentOutputReview(f);
    const save = f.service.repository.save.bind(f.service.repository); let fail = true;
    const failure = vi.spyOn(f.service.repository, "save").mockImplementation(async brain => {
      if (brain.id === "brain" && brain.config.systemRamMode === "manual" && fail) { fail = false; throw new Error("review save refused before commit"); }
      return save(brain);
    });
    await expect(review.increase()).rejects.toThrow(/save refused/); await second.promise;
    expect(f.p.registry.activeRuntimeEpoch("brain")).toBeGreaterThan(oldEpoch!);
    expect(f.scopes).toEqual([scope]); expect(f.childSend).toHaveBeenCalledTimes(1); expect(f.closed).toHaveLength(0);
    failure.mockRestore(); await review.increase(); await run;
    expect(f.scopes).toEqual([scope]); expect(f.childSend).toHaveBeenCalledTimes(1); expect(f.fork).toHaveBeenCalledTimes(1);
    await f.finish();
  });

  it("resolves a durable review save lost ACK from actual saved fate while the original child copy alone resumes", async () => {
    const f = await fixture(); let occupied = false;
    f.beforeChildReturn(async () => { if (!occupied) { occupied = true; await occupyAgentParentHeadroom(f); } });
    const waiting = held(f), run = f.run(); await waiting;
    const scope = f.scopes[0]!, review = await installAgentOutputReview(f), save = f.service.repository.save.bind(f.service.repository); let fail = true;
    vi.spyOn(f.service.repository, "save").mockImplementation(async brain => {
      const saved = await save(brain);
      if (brain.id === "brain" && brain.config.systemRamMode === "manual" && fail) { fail = false; throw new Error("durable RAM save ACK lost"); }
      return saved;
    });
    await expect(review.increase()).rejects.toThrow(/save ACK lost/);
    const result = await run;
    expect(chatOutputCustodyFor(result)).toBe(scope.parentCore); expect(result.brainMessage).toBe(f.parentResult.brainMessage);
    expect(f.scopes).toEqual([scope]);
    expect((await f.service.repository.get("brain")).config.systemRamSharePercent).toBe(90);
    expect(f.childSend).toHaveBeenCalledTimes(1); expect(f.fork).toHaveBeenCalledTimes(1); expect(review.query).not.toHaveBeenCalled();
    await f.finish();
  });

  it("retains a child completing during the actual staged review and copies it only under the accepted admission", async () => {
    const f = await fixture(), childReady = deferred(), childReturn = deferred(), retained = deferred(), saving = deferred(), finishSave = deferred();
    f.beforeChildReturn(async () => { childReady.resolve(); await childReturn.promise; });
    const originalRetain = AgentChildOutput.prototype.retainResult;
    vi.spyOn(AgentChildOutput.prototype, "retainResult").mockImplementation(function(this: AgentChildOutput, result) {
      const value = originalRetain.call(this, result); retained.resolve(); return value;
    });
    const run = f.run(); await childReady.promise;
    const review = await installAgentOutputReview(f), save = f.service.repository.save.bind(f.service.repository); let gate = true;
    vi.spyOn(f.service.repository, "save").mockImplementation(async brain => {
      if (brain.id === "brain" && brain.config.systemRamMode === "manual" && gate) { gate = false; saving.resolve(); await finishSave.promise; }
      return save(brain);
    });
    const increase = review.increase(); await saving.promise; childReturn.resolve(); await retained.promise;
    expect(f.sources).toHaveLength(0); expect(f.closed).toHaveLength(0);
    finishSave.resolve(); await increase; const result = await run;
    expect(chatOutputCustodyFor(result)).toBe(chatOutputCustodyFor(f.parentResult)); expect(result.brainMessage).toBe(f.parentResult.brainMessage);
    expect(f.sources).toHaveLength(1); expect(f.closed).toHaveLength(1);
    expect(f.childSend).toHaveBeenCalledTimes(1); expect(f.fork).toHaveBeenCalledTimes(1); expect(review.query).not.toHaveBeenCalled();
    await f.finish();
  });

  it("rejects a raw late-child mutation across review callbacks without rebasing or repeating the original child", async () => {
    const f = await fixture(), childReady = deferred(), childReturn = deferred(), retained = deferred(), saving = deferred(), finishSave = deferred();
    f.beforeChildReturn(async () => { childReady.resolve(); await childReturn.promise; });
    const originalRetain = AgentChildOutput.prototype.retainResult; let child!: AgentChildOutput;
    vi.spyOn(AgentChildOutput.prototype, "retainResult").mockImplementation(function(this: AgentChildOutput, result) {
      child = originalRetain.call(this, result); retained.resolve(); return child;
    });
    const run = f.run(); void run.catch(() => undefined); await childReady.promise;
    const scope = f.scopes[0]!, oldEpoch = scope.environment.runtimeEpoch, review = await installAgentOutputReview(f),
      save = f.service.repository.save.bind(f.service.repository); let gate = true;
    vi.spyOn(f.service.repository, "save").mockImplementation(async brain => {
      if (brain.id === "brain" && brain.config.systemRamMode === "manual" && gate) { gate = false; saving.resolve(); await finishSave.promise; }
      return save(brain);
    });
    const increase = review.increase(); await saving.promise; childReturn.resolve(); await retained.promise;
    const output = f.children[0]!.result.actionEvents![0]!.execution!.output as { original: string };
    output.original = "tampered across the actual review callback";
    finishSave.resolve(); await expect(increase).rejects.toThrow();
    expect(scope.environment.runtimeEpoch).toBe(oldEpoch); expect(child.hasResult).toBe(true);
    expect(f.closed).toHaveLength(0); expect(f.childSend).toHaveBeenCalledTimes(1); expect(f.fork).toHaveBeenCalledTimes(1);
    expect(() => f.tools.requireAgentParentOutputCustody(scope.execution, scope)).not.toThrow();
    const index = fixtures.indexOf(f);
    expect(index).toBeGreaterThanOrEqual(0);
    expectedRetained.push(f); fixtures.splice(index, 1);
    process.stderr.write(`Expected uncertain-owner retention (NOT cleanup): ${JSON.stringify({
      parentRoot: f.p.root, parentLedger: f.p.registry.ledgerPath, childRoots: f.children.map(value => value.f.root),
      ownedRows: f.p.db.prepare("SELECT owner,kind,bytes,state,path FROM leases ORDER BY owner,kind,state").all()
    })}\n`);
  });
});
