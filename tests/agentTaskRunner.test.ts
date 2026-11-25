import { mkdir, mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { randomUUID } from "node:crypto";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ToolExecutor, type AgentChatRunnerContext } from "../src/main/toolExecutor";
import { ChatActionController } from "../src/main/chatActionController";
import type { BrainService, NeuralChatStreamEvent } from "../src/main/brainService";
import type { BrainStorageOperationHooks } from "../src/main/brainStorageOperations";
import type { ChatResult, StructuredAction } from "../src/shared/types";
import { AgentForkCapacityError, AgentForkService, type AgentForkConfig } from "../src/main/agentForkService";

const roots: string[] = [], time = "2026-09-30T12:00:00.000Z";
function deferred<T = void>() { let resolve!: (value: T) => void; const promise = new Promise<T>(yes => { resolve = yes; }); return { promise, resolve }; }
function waitForAbort(signal: AbortSignal): Promise<never> {
  return new Promise((_resolve, reject) => {
    if (signal.aborted) { reject(signal.reason); return; }
    signal.addEventListener("abort", () => reject(signal.reason), { once: true });
  });
}
afterEach(async () => { await Promise.all(roots.splice(0).map(path => rm(path, { recursive: true, force: true }))); });
const reply = (brain: string, objective: string, turnId: string): ChatResult => ({
  brain: { id: brain, messages: [], concepts: {}, synapses: {} } as unknown as ChatResult["brain"],
  humanMessage: { id: `human-${brain}`, turnId, role: "human", content: objective, createdAt: time },
  brainMessage: { id: `reply-${brain}`, turnId, role: "brain", content: "host fixture reply", createdAt: time },
  trace: { id: `trace-${brain}` } as ChatResult["trace"] });
async function fixture(options: { enabled?: boolean; cap?: number; override?: boolean; bestWorkEnabled?: boolean; branches?: number } = {}) {
  const root = await mkdtemp(join(tmpdir(), "omni-agent-runner-")); roots.push(root); const owner = join(root, "brain"); await mkdir(owner);
  const config: AgentForkConfig & { bestWorkEnabled: boolean; bestWorkExplorationBranches: number } = {
    agentForkEnabled: options.enabled ?? true, agentMaxConcurrent: options.cap ?? 4,
    agentBranchOverrideEnabled: options.override ?? false, bestWorkEnabled: options.bestWorkEnabled ?? false,
    bestWorkExplorationBranches: options.branches ?? 16,
  };
  const closeChild = vi.fn(async (_id: string) => undefined), pauseBrain = vi.fn(async (_id: string) => undefined);
  const coordinator = new AgentForkService({ readConfig: () => config,
    readResources: async (rootBrainId, ids) => ({ rootBrainId, verified: true, sampledAtMs: Date.now(),
      allocationBytes: 1024 ** 3, familyResidentBytes: 32 * 1024 ** 2, globalHeadroomBytes: 1024 ** 3,
      physicalHeadroomBytes: 1024 ** 3, runtimeDemandBytes: 10 * 1024 ** 2, contextBytes: 1024 ** 2,
      spillDemandBytes: 0, spillHeadroomBytes: 1024 ** 3, childResidentBytes: Object.fromEntries(ids.map(id => [id, 0])) }),
    pauseBrain, resumeBrain: async () => undefined, closeChild });
  let count = 0;
  const service = { repository: { brainDirectory: () => owner,
    get: vi.fn(async (_id: string, _state?: boolean) => ({ config })),
    fork: vi.fn(async (_parent: string, _name: string, operation?: BrainStorageOperationHooks) => {
      operation?.signal.throwIfAborted(); return { id: `fork-${++count}` };
    }) }, preflightStart: vi.fn(async () => undefined), chat: vi.fn(),
    authorizeInlineImagination: vi.fn(async () => undefined), queueCompletedToolExecution: vi.fn(async () => undefined) };
  const executor = Object.assign(Object.create(ToolExecutor.prototype), { service: service as unknown as BrainService,
    activeExecutions: new Map(), approvals: new Map(), permission: vi.fn(async () => ({ level: "ask", revision: "fixture-permission" })),
    audit: vi.fn(async () => undefined) }) as ToolExecutor;
  const direct = executor as unknown as { agent(brain: string, action: string, args: Record<string, unknown>, signal: AbortSignal): Promise<Record<string, unknown>> };
  executor.setAgentForkService(coordinator);
  executor.setRuntimeAdmissionGuard(id => { if (id) coordinator.requireRunnable(id); });
  return { root, service, executor, direct, config, coordinator, closeChild, pauseBrain };
}

describe("same-brain trusted fork task runner", () => {
  it("defaults disabled and fails closed without shared admission before creating any copy", async () => {
    const value = await fixture(); delete value.config.agentForkEnabled;
    const runner = vi.fn(async (brain: string, objective: string, _signal: AbortSignal, turnId: string) => reply(brain, objective, turnId));
    value.executor.setAgentChatRunner(runner);
    const error = await value.direct.agent("brain", "start", { objective: "actual" }, new AbortController().signal).catch(error => error);
    expect(error.message).toContain("off"); expect(error.output).toMatchObject({ state: "paused", forkIds: [] });
    expect(value.service.repository.fork).not.toHaveBeenCalled(); expect(runner).not.toHaveBeenCalled();
    Object.assign(value.executor, { agentForkService: undefined });
    await expect(value.direct.agent("brain", "start", { objective: "actual" }, new AbortController().signal)).rejects.toThrow("Shared agent admission is unavailable");
    expect(value.service.repository.fork).not.toHaveBeenCalled();
  });
  it("runs admitted children simultaneously in bounded waves without making all copies upfront", async () => {
    const value = await fixture({ cap: 2 }), firstWave = deferred(), release = deferred();
    let active = 0, peak = 0, calls = 0;
    value.executor.setAgentChatRunner(async (brain, objective, _signal, turnId) => {
      calls++; active++; peak = Math.max(peak, active);
      if (active === 2) firstWave.resolve();
      if (calls <= 2) await release.promise;
      await Promise.resolve(); active--;
      return reply(brain, objective, turnId);
    });
    const running = value.direct.agent("brain", "start", { objective: "actual", workers: 5 }, new AbortController().signal);
    await firstWave.promise;
    expect(value.service.repository.fork).toHaveBeenCalledTimes(2);
    expect((await value.coordinator.status("brain")).activeAgents).toBe(2);
    release.resolve();
    const result = await running;
    expect(result).toMatchObject({ state: "complete", concurrencyPeak: 2, workersRequested: 5, workersStarted: 5, pendingWorkers: 0 });
    expect(peak).toBe(2); expect(calls).toBe(5); expect(value.service.repository.fork).toHaveBeenCalledTimes(5);
    expect(value.closeChild).toHaveBeenCalledTimes(5); expect((await value.coordinator.status("brain")).activeAgents).toBe(0);
  });
  it("rechecks the remaining task after two delayed last-wave acquisitions and releases the unused lease", async () => {
    const value = await fixture({ cap: 2 }), firstStarted = deferred(), finishFirst = deferred(), bothReserved = deferred(), returnLeases = deferred();
    const acquire = value.coordinator.acquire.bind(value.coordinator);
    let attempts = 0, delayed = 0, runners = 0;
    vi.spyOn(value.coordinator, "acquire").mockImplementation(async (...args) => {
      const attempt = ++attempts, lease = await acquire(...args);
      // Initial reservations are attempts1/2; attempt3 probes the full cap.
      // Hold BOTH subsequent reservations until each caller saw one task left.
      if (attempt === 4 || attempt === 5) {
        delayed++; if (delayed === 2) bothReserved.resolve();
        await returnLeases.promise;
      }
      return lease;
    });
    value.executor.setAgentChatRunner(async (brain, objective, _signal, turnId) => {
      const ordinal = ++runners;
      if (ordinal === 2) firstStarted.resolve();
      if (ordinal <= 2) await finishFirst.promise;
      return reply(brain, objective, turnId);
    });
    const running = value.direct.agent("brain", "start", { objective: "exactly three", workers: 3 }, new AbortController().signal);
    await firstStarted.promise; finishFirst.resolve();
    await bothReserved.promise;
    expect(value.service.repository.fork).toHaveBeenCalledTimes(2);
    returnLeases.resolve();
    const result = await running;
    expect(attempts).toBe(5); expect(delayed).toBe(2);
    expect(runners).toBe(3); expect(value.service.repository.fork).toHaveBeenCalledTimes(3);
    expect(result).toMatchObject({ state: "complete", workersAttempted: 3, workersStarted: 3, pendingWorkers: 0 });
    expect(value.closeChild).toHaveBeenCalledTimes(3);
    expect((await value.coordinator.status("brain")).activeAgents).toBe(0);
  });
  it("binds children before their own nested tasks and shares one root cap rather than resetting it", async () => {
    const value = await fixture({ cap: 2 }); let nested: Record<string, unknown> | undefined, nestedPeak = 0;
    value.executor.setAgentChatRunner(async (brain, objective, signal, turnId, context) => {
      expect(context?.rootBrainId).toBe("brain"); expect(value.coordinator.rootFor(brain)).toBe("brain");
      if (brain === "fork-1") nested = await value.direct.agent(brain, "start", { objective: "nested", workers: 2 }, signal);
      else nestedPeak = Math.max(nestedPeak, (await value.coordinator.status(brain)).activeAgents);
      return reply(brain, objective, turnId);
    });
    const result = await value.direct.agent("brain", "start", { objective: "parent" }, new AbortController().signal);
    expect(result.state).toBe("complete"); expect(nested).toMatchObject({ state: "complete", rootBrainId: "brain", workersStarted: 2 });
    expect(nestedPeak).toBe(2); expect(value.service.repository.fork).toHaveBeenCalledTimes(3);
    expect(value.closeChild).toHaveBeenCalledTimes(3); expect((await value.coordinator.status("brain")).activeAgents).toBe(0);
  });
  it("rejects a nested request at a full root cap without waiting for its own parent slot", async () => {
    const value = await fixture({ cap: 1 }); let nestedError: { output?: unknown } | undefined;
    value.executor.setAgentChatRunner(async (brain, objective, signal, turnId) => {
      try { await value.direct.agent(brain, "start", { objective: "nested" }, signal); }
      catch (error) { nestedError = error as { output?: unknown }; }
      return reply(brain, objective, turnId);
    });
    const result = await value.direct.agent("brain", "start", { objective: "parent" }, new AbortController().signal);
    expect(result.state).toBe("complete"); expect(nestedError?.output).toMatchObject({ rootBrainId: "brain", state: "paused", forkIds: [] });
    expect(value.service.repository.fork).toHaveBeenCalledOnce(); expect(value.closeChild).toHaveBeenCalledOnce();
  });
  it("inherits exact parent Best Work settings and permits a differing override only with its root tick", async () => {
    const value = await fixture({ bestWorkEnabled: true, branches: 8 });
    const runner = vi.fn(async (brain: string, objective: string, _signal: AbortSignal, turnId: string, _context?: AgentChatRunnerContext) => reply(brain, objective, turnId));
    value.executor.setAgentChatRunner(runner);
    await expect(value.direct.agent("brain", "start", { objective: "no override", bestWorkEnabled: false }, new AbortController().signal)).rejects.toThrow(/overrides are off/);
    expect(value.service.repository.fork).not.toHaveBeenCalled();
    await value.direct.agent("brain", "start", { objective: "inherit" }, new AbortController().signal);
    expect(runner.mock.calls[0]?.[4]).toMatchObject({ parentBrainId: "brain", rootBrainId: "brain", bestWorkEnabled: true, bestWorkExplorationBranches: 8 });
    await value.direct.agent("brain", "start", { objective: "explicit same", bestWorkEnabled: true }, new AbortController().signal);
    value.config.agentBranchOverrideEnabled = true;
    await value.direct.agent("brain", "start", { objective: "allowed different", bestWorkEnabled: false }, new AbortController().signal);
    expect(runner.mock.calls[2]?.[4]).toMatchObject({ bestWorkEnabled: false, bestWorkExplorationBranches: 8 });
    expect(value.config.bestWorkEnabled).toBe(true);
  });
  it("waits for every admitted worker and lease on peer failure and keeps both exact outcomes", async () => {
    const value = await fixture({ cap: 2 }), bothStarted = deferred(); let entered = 0, settled = 0;
    value.executor.setAgentChatRunner(async (brain, objective, signal, turnId) => {
      entered++; if (entered === 2) bothStarted.resolve();
      try {
        if (brain === "fork-1") { await bothStarted.promise; throw new Error("inert first worker failure"); }
        await waitForAbort(signal); return reply(brain, objective, turnId);
      } finally { settled++; }
    });
    const error = await value.direct.agent("brain", "start", { objective: "actual", workers: 4 }, new AbortController().signal).catch(error => error);
    expect(error.output).toMatchObject({ state: "failed", pendingWorkers: 2, forkIds: ["fork-1", "fork-2"] });
    expect(error.output.results).toEqual(expect.arrayContaining([expect.objectContaining({ forkId: "fork-1", state: "failed", cleanup: "settled" }),
      expect.objectContaining({ forkId: "fork-2", state: "cancelled", cleanup: "settled" })]));
    expect(settled).toBe(2); expect(value.closeChild).toHaveBeenCalledTimes(2);
    expect((await value.coordinator.status("brain")).activeAgents).toBe(0);
  });
  it("cancels all concurrent work, releases slots, and never starts the next requested wave", async () => {
    const value = await fixture({ cap: 2 }), started = deferred(), abort = new AbortController(); let entered = 0, settled = 0;
    value.executor.setAgentChatRunner(async (_brain, _objective, signal) => {
      entered++; if (entered === 2) started.resolve();
      try { return await waitForAbort(signal); } finally { settled++; }
    });
    const running = value.direct.agent("brain", "start", { objective: "actual", workers: 4 }, abort.signal);
    await started.promise; abort.abort();
    const error = await running.catch(error => error);
    expect(error.output).toMatchObject({ state: "cancelled", workersStarted: 2, pendingWorkers: 2 });
    expect(settled).toBe(2); expect(value.service.repository.fork).toHaveBeenCalledTimes(2);
    expect(value.closeChild).toHaveBeenCalledTimes(2); expect((await value.coordinator.status("brain")).activeAgents).toBe(0);
  });
  it("reports a real parked receipt without fabricating replies or destructively cancelling other work", async () => {
    const value = await fixture({ cap: 1 }); let observedSignal: AbortSignal | undefined;
    value.executor.setAgentChatRunner(async (forkId, _objective, signal, turnId) => {
      observedSignal = signal; return { state: "parked", forkId, turnId, reason: "inert preserved checkpoint", checkpointId: "fixture-checkpoint" };
    });
    const result = await value.direct.agent("brain", "start", { objective: "actual", workers: 3 }, new AbortController().signal);
    expect(result).toMatchObject({ state: "paused", pendingWorkers: 2, workersStarted: 1,
      results: [expect.objectContaining({ forkId: "fork-1", state: "parked", checkpointId: "fixture-checkpoint", cleanup: "settled" })] });
    expect((result.results as unknown[])[0]).not.toHaveProperty("response"); expect(observedSignal?.aborted).toBe(false);
    expect(value.service.repository.fork).toHaveBeenCalledOnce(); expect(value.closeChild).toHaveBeenCalledOnce();
  });
  it("preserves a completed child's reply when exact release fails and keeps the occupied slot", async () => {
    const value = await fixture({ cap: 1 }); value.closeChild.mockRejectedValue(new Error("inert unload acknowledgement failure"));
    value.executor.setAgentChatRunner(async (brain, objective, _signal, turnId) => reply(brain, objective, turnId));
    const error = await value.direct.agent("brain", "start", { objective: "actual" }, new AbortController().signal).catch(error => error);
    expect(error.output).toMatchObject({ state: "failed", forkIds: ["fork-1"], results: [expect.objectContaining({
      forkId: "fork-1", response: "host fixture reply", traceId: "trace-fork-1", cleanup: "unconfirmed-held", cleanupError: "inert unload acknowledgement failure" })] });
    expect((await value.coordinator.status("brain")).activeAgents).toBe(1);
  });
  it("executes ordinary permissioned child actions and keeps their exact receipts rather than dropping proposed actions", async () => {
    const value = await fixture();
    const toolAction: StructuredAction = { kind: "tool", source: "brain", toolId: "web.fetch", action: "fetch", actionId: "a".repeat(32), arguments: { url: "https://example.org" } };
    const childTools = { execute: vi.fn(async () => ({ id: randomUUID(), toolId: "web.fetch", action: "fetch", state: "complete" as const,
      startedAt: time, finishedAt: time, dispatchStarted: true as const, output: { actual: "stub owned tool output" } })), cancel: vi.fn(() => 0) };
    const childService = { chat: vi.fn(async (brain: string, objective: string, _signal?: AbortSignal,
      stream?: (event: NeuralChatStreamEvent) => void, turnId?: string) => {
      stream?.({ type: "chat-action", sequence: 0, actionId: toolAction.actionId, action: toolAction });
      return { ...reply(brain, objective, turnId!), proposedActions: [toolAction] };
    }) };
    const controller = new ChatActionController(childService, childTools, { start: vi.fn() });
    value.executor.setAgentChatRunner((brain, objective, signal, turnId) => controller.send(brain, objective, signal, turnId));
    const result = await value.direct.agent("brain", "start", { objective: "actual unwrapped task" }, new AbortController().signal);
    expect(childTools.execute).toHaveBeenCalledOnce(); expect(value.service.chat).not.toHaveBeenCalled();
    expect(childService.chat.mock.calls[0]?.[1]).toBe("actual unwrapped task");
    const actual = (result.results as Array<Record<string, unknown>>)[0]!;
    expect(actual).toMatchObject({ forkId: "fork-1", humanMessageId: "human-fork-1", brainMessageId: "reply-fork-1",
      actionEvents: [expect.objectContaining({ state: "complete", execution: expect.objectContaining({ dispatchStarted: true, output: { actual: "stub owned tool output" } }) })] });
    expect(actual).not.toHaveProperty("concepts"); expect(actual).not.toHaveProperty("synapses"); // no fabricated zero from obsolete mirrors
    expect(result).toMatchObject({ executionMode: "concurrent-waves", mergePolicy: "ideas-evidence-replay-only" });
  });
  it("honors explicit5workers without silent4clipping and passes complete>20k objective with no96-token caller ceiling", async () => {
    const value = await fixture(), objective = `START:${"actual task ".repeat(2500)}:EXACT-END`;
    const runner = vi.fn(async (brain: string, text: string, _signal: AbortSignal, turnId: string, _context?: AgentChatRunnerContext) => reply(brain, text, turnId));
    value.executor.setAgentChatRunner(runner);
    const result = await value.direct.agent("brain", "start", { objective, workers: 5 }, new AbortController().signal);
    expect(value.service.repository.fork).toHaveBeenCalledTimes(5); expect(runner).toHaveBeenCalledTimes(5);
    expect(runner.mock.calls.every(call => call[1] === objective && call.length === 5)).toBe(true);
    expect(value.service.preflightStart.mock.calls).toHaveLength(5); expect(result.executionMode).toBe("concurrent-waves");
    expect(value.closeChild).toHaveBeenCalledTimes(5);
    expect((await value.coordinator.status("brain")).activeAgents).toBe(0);
    const source = await readFile(new URL("../src/main/toolExecutor.ts", import.meta.url), "utf8");
    expect(source).not.toContain("SUBAGENT_RESPONSE_TOKENS"); expect(source).not.toContain("Math.min(4, requestedWorkers)");
  });
  it("rejects invalid explicit worker counts and a missing trusted runner before any fork or fallback chat", async () => {
    const value = await fixture();
    await expect(value.direct.agent("brain", "start", { objective: "actual" }, new AbortController().signal)).rejects.toThrow("Trusted agent action runner");
    value.executor.setAgentChatRunner(vi.fn());
    for (const workers of [0, -1, 1.5, Infinity, "5", Number.MAX_SAFE_INTEGER + 1]) {
      await expect(value.direct.agent("brain", "start", { objective: "actual", workers }, new AbortController().signal)).rejects.toThrow("positive safe integer");
    }
    expect(value.service.repository.fork).not.toHaveBeenCalled(); expect(value.service.chat).not.toHaveBeenCalled();
  });
  it("parent Ask permission/consumed exact token still gates forks and does not automatically merge any child", async () => {
    const value = await fixture(); value.executor.setAgentChatRunner(async (brain, objective, _signal, turnId) => reply(brain, objective, turnId));
    const invocation = { brainId: "brain", toolId: "agent.fork", action: "start", arguments: { objective: "actual requested task" } };
    const asked = await value.executor.execute(invocation, undefined, "parent-turn");
    expect(asked.state).toBe("approval-required"); expect(value.service.repository.fork).not.toHaveBeenCalled();
    const approved = await value.executor.execute({ ...invocation, approvalToken: asked.approvalToken }, undefined, "parent-turn");
    expect(approved.state).toBe("complete"); expect(value.service.repository.fork).toHaveBeenCalledOnce();
    const replay = await value.executor.execute({ ...invocation, approvalToken: asked.approvalToken }, undefined, "parent-turn");
    expect(replay.state).toBe("approval-required"); expect(value.service.repository.fork).toHaveBeenCalledOnce();
  });
  it("preserves cancellation in child runner and COW storage hooks without starting subsequent tasks", async () => {
    const value = await fixture({ cap: 1 }), abort = new AbortController();
    const runner = vi.fn(async (brain: string, objective: string, signal: AbortSignal, turnId: string) => {
      expect(signal.aborted).toBe(false); abort.abort(); expect(signal.aborted).toBe(true); return reply(brain, objective, turnId);
    }); value.executor.setAgentChatRunner(runner);
    await expect(value.direct.agent("brain", "start", { objective: "actual task", workers: 2 }, abort.signal)).rejects.toThrow();
    expect(runner).toHaveBeenCalledOnce();
    expect(value.service.repository.fork.mock.calls.every(call => call[2]?.signal.aborted === true)).toBe(true);
    expect(value.closeChild).toHaveBeenCalledOnce();
    const index = await readFile(new URL("../src/main/index.ts", import.meta.url), "utf8");
    expect(index.includes("tools.setAgentChatRunner")).toBe(true);
    expect(index.includes("managedAgentRunner")).toBe(true);
    const managed = await readFile(new URL("../src/main/managedAgentRunner.ts", import.meta.url), "utf8");
    expect(managed.includes("actions.cancel(brainId, turnId); tools.cancel(brainId, turnId)")).toBe(true);
    const repository = await readFile(new URL("../src/main/brainRepository.ts", import.meta.url), "utf8");
    expect(repository).toContain('this.copyOnWriteClone(id, name, "fork", operation), operation?.signal');
  });
});
