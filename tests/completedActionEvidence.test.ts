import { randomUUID } from "node:crypto";
import { mkdtemp, mkdir, readFile, rm, unlink, link, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { CompletedActionEvidenceStore, actionEvidenceFileHash, actionEvidenceJsonChunks,
  savedActionEvidenceFiles, rekeyActionEvidenceJobs, validateActionEvidenceReceipt } from "../src/main/completedActionEvidence";
import { BrainService } from "../src/main/brainService";
import { EngineRequestError } from "../src/main/engineSupervisor";
import { issueBestWorkDeferredEffect, requireBestWorkDeferredEffect, retireBestWorkDeferredEffect } from "../src/main/bestWorkDeferredEffect";
import { persistAuthorizedToolIntent, nativeToolInvocationSha256 } from "../src/main/toolIntentJournal";
import type { ActionEvent } from "../src/shared/types";

vi.mock("node:os", async importActual => ({ ...await importActual<typeof import("node:os")>(), freemem: () => 8 * 1024 ** 3 }));

const time = "2026-09-30T12:00:00.000Z";
const roots: string[] = [];
afterEach(async () => { vi.useRealTimers(); await Promise.all(roots.splice(0).map(path => rm(path, { recursive: true, force: true }))); });
async function setup() {
  const root = await mkdtemp(join(tmpdir(), "omni-completed-evidence-")); roots.push(root);
  const engine = join(root, "brain", "engine"); await mkdir(engine, { recursive: true });
  const admit = vi.fn(async (_bytes: number, _directory: string, _writing?: boolean) => undefined);
  const store = new CompletedActionEvidenceStore(engine, "brain", admit);
  return { root, engine, store, admit };
}
function actual(output: unknown): ActionEvent {
  return { id: randomUUID(), brainId: "brain", neuralActionId: "a".repeat(32), state: "complete", createdAt: time, updatedAt: time,
    action: { kind: "tool", source: "brain", toolId: "web.fetch", action: "fetch", arguments: { url: "https://example.org" } },
    execution: { id: randomUUID(), toolId: "web.fetch", action: "fetch", state: "complete", dispatchStarted: true, startedAt: time, finishedAt: time, output } };
}
const route = (event: ActionEvent) => ({ eventId: event.id, utterance: "actual current human request", toolId: "web.fetch", action: "fetch", arguments: { url: "https://example.org" } });

describe("exact independent completed-outcome spool", () => {
  it("refuses a claimed native effect without an outcome but returns its exact terminal receipt once retained", async () => {
    const { root, store, engine, admit } = await setup(), event = actual({ observed: "inert original outcome" });
    const invocation = { brainId: "brain", toolId: "web.fetch", action: "fetch", arguments: event.action.arguments };
    const owner = { turnId: "claimed-turn", neuralActionId: event.neuralActionId! };
    await persistAuthorizedToolIntent(join(root, "brain"), invocation, { id: event.execution!.id, requestId: "request",
      startedAt: time, permission: "auto", permissionRevision: "revision", nativeEffect: {
        format: "omni-main-native-tool-intent", version: 1, brainId: "brain", chatTurnId: owner.turnId,
        nativeActionId: owner.neuralActionId, actionEventId: event.id, invocationSha256: nativeToolInvocationSha256(invocation)
      } });
    await expect(new CompletedActionEvidenceStore(engine, "brain", admit).recoverNativeEffect(invocation, owner))
      .rejects.toThrow("execution is uncertain");
    const job = await store.stage(event, event.execution!.output, undefined, owner.turnId);
    await expect(new CompletedActionEvidenceStore(engine, "brain", admit).recoverNativeEffect(invocation, owner))
      .resolves.toMatchObject({ id: event.execution!.id, state: "complete", output: event.execution!.output,
        recoveredEffectReceipt: { evidenceId: job.evidenceId } });
  });

  it("retains Ultra monotonic source timing through durable effect recovery without deriving wall duration", async () => {
    const { store, engine, admit } = await setup(), event = actual({ actual: "timed source" });
    event.execution!.startedAt = "2099-01-01T00:00:00Z"; // a wall-clock regression is not negative physical time
    event.execution!.ultraTiming = { format: "omni-ultra-monotonic-tool-interval", version: 1, brainId: "brain",
      executionId: event.execution!.id, clockId: randomUUID(), dispatchMicros: 5000, completedMicros: 7000, elapsedMicros: 2000 };
    const job = await store.stage(event, event.execution!.output, undefined, "timed-turn");
    expect(job.provenance.ultraTiming).toEqual(event.execution!.ultraTiming);
    expect(JSON.parse(await readFile(store.evidencePath(job.evidenceId), "utf8")).ultraTiming).toEqual(event.execution!.ultraTiming);
    const recovered = await new CompletedActionEvidenceStore(engine, "brain", admit).recoverNativeEffect(
      { brainId: "brain", toolId: "web.fetch", action: "fetch", arguments: event.action.arguments },
      { turnId: "timed-turn", neuralActionId: event.neuralActionId! });
    expect(recovered!.ultraTiming).toEqual(event.execution!.ultraTiming);
    expect(recovered!.startedAt).toBe("2099-01-01T00:00:00Z");
  });
  it("recovers a stored terminal native effect across process restart without repeating it or reading another turn", async () => {
    const { store, engine, admit } = await setup(), output = { observed: "actual past result", nested: [1, "文"] }, event = actual(output);
    const job = await store.stage(event, output, undefined, "original-turn"), before = await readFile(store.evidencePath(job.evidenceId));
    const invocation = { brainId: "brain", toolId: "web.fetch", action: "fetch", arguments: { url: "https://example.org" } };
    expect(await store.recoverNativeEffect(invocation, { turnId: "different-turn", neuralActionId: event.neuralActionId! })).toBeUndefined();
    const restarted = new CompletedActionEvidenceStore(engine, "brain", admit);
    const recovered = await restarted.recoverNativeEffect(invocation, { turnId: "original-turn", neuralActionId: event.neuralActionId! });
    expect(recovered).toMatchObject({ id: event.execution!.id, state: "complete", output,
      recoveredEffectReceipt: { evidenceId: job.evidenceId, originalActionEventId: event.id, originalBrainId: "brain" } });
    expect(await readFile(store.evidencePath(job.evidenceId))).toEqual(before);
    expect((await savedActionEvidenceFiles(engine)).size).toBe(2); // Derived lookup cache is not authoritative/exported state.
  });
  it("refuses changed operands, conflicting receipts and corrupted cached evidence instead of retrying a native effect", async () => {
    const { store } = await setup(), event = actual("original actual result");
    const job = await store.stage(event, event.execution!.output, undefined, "original-turn");
    const invocation = { brainId: "brain", toolId: "web.fetch", action: "fetch", arguments: { url: "https://example.org" } };
    const owner = { turnId: "original-turn", neuralActionId: event.neuralActionId! };
    await expect(store.recoverNativeEffect({ ...invocation, arguments: { url: "https://changed.example" } }, owner)).rejects.toThrow(/operands/);
    expect((await store.recoverNativeEffect(invocation, owner))?.output).toBe("original actual result");
    const bytes = await readFile(store.evidencePath(job.evidenceId));
    await writeFile(store.evidencePath(job.evidenceId), bytes.toString().replace("original actual result", "altered actual result"));
    await expect(store.recoverNativeEffect(invocation, owner)).rejects.toThrow(/seal/);
    await writeFile(store.evidencePath(job.evidenceId), bytes);
    const second = actual("another external execution");
    await store.stage(second, second.execution!.output, undefined, "original-turn");
    await expect(store.recoverNativeEffect(invocation, owner)).rejects.toThrow(/Conflicting/);
  });
  it("streams complete Unicode result bytes beyond the old display slice without one full-result stringify", async () => {
    const { store, admit } = await setup();
    const output = { body: `${"actual 文🧠\n".repeat(16_000)}EXACT-END`, controls: "\0\t\"\\", lone: "\uD800", scalar: 7 };
    const event = actual(output), job = await store.stage(event, output, route(event), "turn");
    const record = JSON.parse(await readFile(store.evidencePath(job.evidenceId), "utf8"));
    expect(record.output).toEqual(output);
    expect(record).toMatchObject({ executionId: event.execution!.id, actionEventId: event.id, chatTurnId: "turn", executionState: "complete" });
    expect(await actionEvidenceFileHash(store.evidencePath(job.evidenceId))).toBe(job.evidenceSha256);
    expect(Math.max(...admit.mock.calls.map(call => Number(call[0])))).toBeLessThan(300_000);
    const chunks = [...actionEvidenceJsonChunks(output)];
    expect(Math.max(...chunks.map(part => part.length))).toBeLessThan(66_000);
    expect(JSON.parse(chunks.join(""))).toEqual(output);
  });
  it("refuses implicit conversion, cyclic objects and accessors without executing them", () => {
    const getter = vi.fn(() => "not observed");
    const value = Object.defineProperty({}, "output", { enumerable: true, get: getter });
    expect(() => [...actionEvidenceJsonChunks(value)]).toThrow("accessors");
    expect(getter).not.toHaveBeenCalled();
    expect(() => [...actionEvidenceJsonChunks(new Date())]).toThrow("implicit");
    const cycle: Record<string, unknown> = {}; cycle.self = cycle;
    expect(() => [...actionEvidenceJsonChunks(cycle)]).toThrow("noncyclic");
  });
  it("retains actual failed dispatch outcome and error without a positive route label; denial is not an execution", async () => {
    const { store } = await setup(), event = actual({ exitCode: 7, stderr: "actual fixture failure" });
    event.state = "failed"; event.execution = { ...event.execution!, state: "failed", error: "nonzero actual exit" };
    const job = await store.stage(event, event.execution.output, route(event));
    expect(job.route).toBeUndefined(); expect(job.routeComplete).toBe(true);
    expect(JSON.parse(await readFile(store.evidencePath(job.evidenceId), "utf8"))).toMatchObject({ executionState: "failed", executionError: "nonzero actual exit", output: { exitCode: 7 } });
    event.execution = { ...event.execution, id: randomUUID(), dispatchStarted: undefined };
    await expect(store.stage(event, event.execution.output)).rejects.toThrow("Only an actual");
  });
  it("captures one immutable execution identity and reconstructs its pending queue after a manifest publication gap", async () => {
    const { store } = await setup(), event = actual({ observed: "exact" });
    event.action.arguments = { nested: { outputPresent: "not the outcome boundary" }, exact: 'string ,"outputPresent": false' };
    const first = await store.stage(event, event.execution!.output, route(event), "turn");
    expect(await store.stage(event, event.execution!.output, route(event), "turn")).toEqual(first);
    await unlink(store.jobPath(first.evidenceId));
    const recovered = await store.pending();
    expect(recovered).toHaveLength(1);
    expect(recovered[0]).toMatchObject({ evidenceId: first.evidenceId, evidenceSha256: first.evidenceSha256, route: route(event), state: "pending" });
    expect(await store.pendingCount()).toBe(1);
  });
  it("rekeys only queue ownership, leaves actual evidence unchanged and breaks any shared manifest link", async () => {
    const { root, engine, store } = await setup(), event = actual({ observed: "ancestral actual result" });
    const job = await store.stage(event, event.execution!.output);
    const originalBytes = await readFile(store.evidencePath(job.evidenceId));
    const fork = join(root, "fork", "engine"); await mkdir(join(fork, "action-result-learning", "jobs"), { recursive: true });
    await mkdir(join(fork, "action-result-learning", "evidence"));
    await link(store.jobPath(job.evidenceId), join(fork, "action-result-learning", "jobs", `${job.evidenceId}.json`));
    await link(store.evidencePath(job.evidenceId), join(fork, "action-result-learning", "evidence", `${job.evidenceId}.jsonl`));
    await rekeyActionEvidenceJobs(fork, "fork");
    expect((await store.read(job.evidenceId))!.brainId).toBe("brain");
    expect(JSON.parse(await readFile(join(fork, "action-result-learning", "jobs", `${job.evidenceId}.json`), "utf8")).brainId).toBe("fork");
    expect(await readFile(join(fork, "action-result-learning", "evidence", `${job.evidenceId}.jsonl`))).toEqual(originalBytes);
    expect((await savedActionEvidenceFiles(engine)).size).toBe(2);
  });
  it("detects changed saved outcome bytes and does not resurrect a deleted owner", async () => {
    const { root, engine, store } = await setup(), event = actual("actual");
    const job = await store.stage(event, "actual");
    await writeFile(store.evidencePath(job.evidenceId), "changed\n");
    await expect(savedActionEvidenceFiles(engine)).rejects.toThrow("binding");
    const absent = new CompletedActionEvidenceStore(join(root, "missing", "engine"), "brain", async () => undefined);
    await expect(absent.stage(event, "actual")).rejects.toThrow();
  });
  it("does not acknowledge a queued/noncommitted/sibling neural receipt as learned", async () => {
    const { store } = await setup(), event = actual({ actual: true }), job = await store.stage(event, event.execution!.output);
    const receipt = { brainId: "brain", evidenceId: job.evidenceId, executionId: job.executionId, evidenceSha256: job.evidenceSha256,
      committed: true as const, processed: true, duplicate: false };
    expect(validateActionEvidenceReceipt(receipt, job)).toEqual(receipt);
    expect(() => validateActionEvidenceReceipt({ ...receipt, brainId: "sibling" }, job)).toThrow("owner");
    expect(() => validateActionEvidenceReceipt({ ...receipt, committed: false }, job)).toThrow("committed");
  });
  it("pauses a refused physical write without acknowledging or publishing partial evidence", async () => {
    const { engine } = await setup(), event = actual({ actual: "keep visible, not truncated" });
    const store = new CompletedActionEvidenceStore(engine, "brain", async () => { throw new Error("typed physical allocation pause"); });
    await expect(store.stage(event, event.execution!.output)).rejects.toThrow("physical allocation");
    expect(await savedActionEvidenceFiles(engine)).toEqual(new Map());
  });
});

function methodService(store: CompletedActionEvidenceStore, request: ReturnType<typeof vi.fn>) {
  const value = Object.assign(Object.create(BrainService.prototype), {
    repository: { get: async () => ({ config: { onlineLearning: true } }), brainDirectory: () => store.enginePath.slice(0, -7),
      automaticLearningSourceAllowed: async () => true },
    engine: { request, cancelBackgroundRequest: vi.fn(() => false) },
    actionEvidenceStores: new Map([["brain", store]]), actionEvidenceDrains: new Map(), actionEvidenceRetries: new Map(),
    instanceLifecycle: { canRun: () => true },
    nativeImaginationPending: new Set(),
    nativeUnlearningSourcePauses: new Map(),
    pausedChatLearning: new Set(), backgroundLearningSuspendedForLaunch: false,
    preflightStart: vi.fn(async () => undefined), learnToolRouteOutcome: vi.fn(async () => undefined),
    chatSlowLearningTimers: new Map(), resumePendingChatLearning: vi.fn()
  }) as BrainService;
  const privateState = value as unknown as { actionEvidenceDrains: Map<string, Promise<void>> };
  return { value, done: () => privateState.actionEvidenceDrains.get("brain") ?? Promise.resolve() };
}
describe("constructor-free durable host learning drain", () => {
  it.each(["excluded-span", "scan-unverified"])("leaves a %s result saved but continues later eligible learning jobs", async reason => {
    vi.useFakeTimers();
    const { store } = await setup();
    const request = vi.fn();
    const service = methodService(store, request);
    for (const value of ["first fixture", "second fixture"]) {
      const event = actual({ value });
      await service.value.queueCompletedActionEvidence("brain", event, event.execution!.output);
    }
    const [first, second] = await store.pending();
    expect(first).toBeDefined(); expect(second).toBeDefined();
    request.mockImplementation(async (_method: string, params: Record<string, unknown>) => {
      if (params.evidenceId === first!.evidenceId) throw new EngineRequestError("Automatic tool evidence was withheld.", -32062, {
        automaticActionResultRefused: true, reason, evidenceId: params.evidenceId
      });
      return { brainId: "brain", evidenceId: params.evidenceId, executionId: params.executionId, evidenceSha256: params.evidenceSha256,
        committed: true, processed: true, duplicate: false };
    });
    service.value.selectCompletedActionLearningOwner("brain"); await service.done();
    expect(await store.read(first!.evidenceId)).toMatchObject({ state: "pending", error: "Automatic tool evidence was withheld." });
    expect(await store.read(second!.evidenceId)).toMatchObject({ state: "complete" });
    await vi.advanceTimersByTimeAsync(15_001); await service.done();
    expect(request).toHaveBeenCalledTimes(2);
  });

  it("retains the selected Spawn under identical dispatch operands without starting learning", async () => {
    const { engine, store, admit } = await setup();
    const output = { state: "queued", forkId: "child", jobId: "job" }, event = actual(output);
    event.chatTurnId = "inherited-reply";
    event.action = { kind: "agent", source: "brain", toolId: "agent.fork", action: "spawn", bestWorkDeferredResult: true,
      arguments: { objective: "Inspect the fixture", organic: true, assemblyIds: ["private-cue"] } };
    event.execution = { ...event.execution!, toolId: "agent.fork", action: "spawn" };
    const permit = issueBestWorkDeferredEffect({ brainId: "brain", turnId: event.chatTurnId, actionId: event.neuralActionId!,
      checkpointId: "b".repeat(32), inheritedExecutionId: "a".repeat(64) }, () => undefined);
    const request = vi.fn(), service = methodService(store, request);
    try {
      await expect(service.value.retainBestWorkDeferredOutcome(permit, event, output)).rejects.toThrow(/has not dispatched/);
      requireBestWorkDeferredEffect(permit, true);
      retireBestWorkDeferredEffect(permit); // The real result arrived after the caller detached.
      expect(() => requireBestWorkDeferredEffect(permit)).toThrow(/stale/);
      await service.value.retainBestWorkDeferredOutcome(permit, event, output);
    }
    finally { retireBestWorkDeferredEffect(permit); }
    expect(request).not.toHaveBeenCalled();
    const restarted = new CompletedActionEvidenceStore(engine, "brain", admit);
    await expect(restarted.recoverNativeEffect({ brainId: "brain", toolId: "agent.fork", action: "spawn",
      arguments: { objective: "Inspect the fixture" } }, { turnId: event.chatTurnId, neuralActionId: event.neuralActionId! }))
      .resolves.toMatchObject({ output, recoveredEffectReceipt: { originalActionEventId: event.id, originalBrainId: "brain" } });
    await service.value.queueCompletedActionEvidence("brain", event, output, undefined, event.chatTurnId);
    expect(await restarted.pendingCount()).toBe(1); // Same original result, not another job.
  });
  it("dormant replay enumeration cannot select or load a brain indirectly", () => {
    const get = vi.fn(), request = vi.fn();
    const service = Object.assign(Object.create(BrainService.prototype), {
      completedActionLearningOwner: "active", repository: { get }, engine: { request }, instanceLifecycle: { canRun: () => true }
    }) as BrainService;
    service.resumePendingChatLearning("dormant-copy");
    expect(get).not.toHaveBeenCalled(); expect(request).not.toHaveBeenCalled();
  });
  it("retries a lost native ACK by the exact evidence identity without an interrupted signal or any effects replay", async () => {
    vi.useFakeTimers();
    const { store } = await setup(), event = actual({ actual: "completed once" });
    let committed = false;
    const request = vi.fn(async (_method: string, params: Record<string, unknown>, _deadline: number, signal?: AbortSignal, priority?: string) => {
      expect(signal).toBeUndefined(); expect(priority).toBe("background");
      if (!committed) { committed = true; throw new Error("native committed; transport ACK lost"); }
      return { brainId: "brain", evidenceId: params.evidenceId, executionId: params.executionId,
        evidenceSha256: params.evidenceSha256, committed: true, processed: false, duplicate: true };
    });
    const service = methodService(store, request);
    const job = await service.value.queueCompletedActionEvidence("brain", event, event.execution!.output);
    service.value.selectCompletedActionLearningOwner("brain"); await service.done();
    expect((await store.read(job.evidenceId))!.state).toBe("pending");
    await vi.advanceTimersByTimeAsync(15_001); await service.done();
    expect(request).toHaveBeenCalledTimes(2);
    expect(request.mock.calls.map(call => call[1].evidenceId)).toEqual([job.evidenceId, job.evidenceId]);
    expect((await store.read(job.evidenceId))!.state).toBe("complete");
  });
  it("keeps dormant identity queues read-only until explicit selection and never invokes the tool executor", async () => {
    const { store } = await setup(), event = actual({ actual: true });
    const request = vi.fn(async (_method: string, params: Record<string, unknown>) => ({ brainId: "brain", evidenceId: params.evidenceId,
      executionId: params.executionId, evidenceSha256: params.evidenceSha256, committed: true, processed: true, duplicate: false }));
    const service = methodService(store, request);
    await service.value.queueCompletedActionEvidence("brain", event, event.execution!.output);
    service.value.resumeCompletedActionLearning("brain"); await service.done();
    expect(request).not.toHaveBeenCalled(); expect(await store.pendingCount()).toBe(1);
    service.value.selectCompletedActionLearningOwner("brain"); await service.done();
    expect(request).toHaveBeenCalledOnce(); expect(await store.pendingCount()).toBe(0);
  });
});
