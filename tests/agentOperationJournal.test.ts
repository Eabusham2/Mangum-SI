/** Genuine Main Service/Controller/tool/family/Core/Registry/journal path.
 * Worker turns, inference/load/fork-copy and process readings are controlled;
 * checkpoint cases also control raw OS free RAM for result observation.
 * SQLite quotas, filesystem publication and free-disk checks are real, with
 * an explicit test-only 1GiB disk floor. No native completion claim. */
import { readFile, readdir, writeFile } from "node:fs/promises";
import { randomUUID } from "node:crypto";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { agentOutputFixture } from "./fixtures/agentOutput";
import { installAgentOutputReview } from "./fixtures/agentOutputReview";
import { AgentParentOperationStorageLease } from "../src/main/sharedResourceRegistry";
import { checkedAgentOperationRecord, type AgentOperationRequest, type AgentParentOperationBinding } from "../src/main/agentOperationJournal";
import { chatHash } from "./fixtures/chatOutputReceive";
import { AgentParentOutputPending, AgentParentOutputScope } from "../src/main/agentOutputTransfer";
import { chatOutputCustodyFor } from "../src/main/chatOutputCustody";
import type { AgentForkLease } from "../src/main/agentForkService";
import type { ChatStreamEvent } from "../src/shared/types";
import type { ChatOutputDelivery } from "../src/shared/chatOutputDelivery";

const fixtureHost = vi.hoisted(() => ({ freeBytes: undefined as number | undefined }));
vi.mock("node:os", async original => {
  const actual = await original<typeof import("node:os")>();
  return { ...actual, freemem: () => fixtureHost.freeBytes ?? actual.freemem() };
});
vi.mock("../src/main/diskSpace", async original => {
  const actual = await original<typeof import("../src/main/diskSpace")>();
  return { ...actual, adaptiveDiskReserve: () => 1024 ** 3,
    requireDiskWrite: async (path: string, components: Parameters<typeof actual.requireDiskWrite>[1]) => {
      const measurement = await actual.readDiskSpace(path), prior = actual.calculateDiskSpaceReport({ ...measurement, components });
      const remaining = prior.projectedRemainingBytes, report = { ...prior, mandatoryReserveBytes: 1024 ** 3,
        projectedAboveReserveBytes: Math.max(0, remaining - 1024 ** 3), paused: remaining <= 1024 ** 3 };
      if (report.paused) throw new actual.DiskReservePauseError(report); return report;
    } };
});
type Fixture = Awaited<ReturnType<typeof agentOutputFixture>>;
const fixtures: Fixture[] = [];
// A mutation-negative retains its exact actual owners/evidence until normal
// worker exit. It is explicitly not a successful cleanup/publication receipt.
const expectedRetained: Fixture[] = [];
const expectedRetainedLeases: AgentForkLease[] = [];
afterEach(async () => {
  try { for (const f of fixtures.splice(0).reverse()) await f.close(); }
  finally { fixtureHost.freeBytes = undefined; vi.restoreAllMocks(); }
});
async function fixture(options?: Parameters<typeof agentOutputFixture>[0]) {
  if (options?.checkpointStart) fixtureHost.freeBytes = 2 * 1024 ** 3;
  const f = await agentOutputFixture({ parentRamBudgetBytes: 192 * 1024 ** 2, ...options }); fixtures.push(f); return f;
}
function held(f: Fixture): Promise<void> {
  return new Promise(resolve => f.actions.on("stream", event => {
    if (event.type === "chat-output-recovery" && event.state === "held") resolve();
  }));
}
async function record(f: Fixture, binding: AgentParentOperationBinding) {
  const raw = await readFile(join(f.p.brainDirectory, "engine", binding.relativePath));
  expect(raw.length).toBe(binding.bytes); expect(chatHash(raw)).toBe(binding.sha256);
  return checkedAgentOperationRecord(JSON.parse(raw.toString("utf8")));
}

function checkpointRequest() {
  const operationId = randomUUID(), objectiveSha256 = "a".repeat(64), nativeActionId = "b".repeat(32);
  return { format: "omni-agent-operation-request", version: 2, operationId, jobId: randomUUID(),
    originBrainId: "parent-brain", rootBrainId: "root-brain", actionEventId: "visible-action", nativeActionId,
    parentCheckpoint: { brainId: "parent-brain", turnId: "original-turn", actionId: nativeActionId, checkpointId: "c".repeat(32) },
    intent: { path: `operational-tool-intents/${operationId}.json`, sha256: "d".repeat(64) }, invocationSha256: "e".repeat(64),
    requestedWorkers: 2, bestWork: { enabled: true, explorationBranches: 3 },
    objective: { path: `agent-operations/${operationId}/objective-${objectiveSha256}.utf8`, bytes: 10, sha256: objectiveSha256 } };
}

describe("checkpoint-bound original agent operation", () => {
  it("waits for the original selected Start receipt before resuming and adopts it into the same committed reply", async () => {
    const f = await fixture({ checkpointStart: true });
    const selected = { brainId: "brain", turnId: f.p.owner.turnId, actionId: "a".repeat(32), checkpointId: "c".repeat(32) };
    const checkpointCopy = f.checkpointCopy.getMockImplementation()!;
    f.beforeCheckpoint(() => {
      expect(f.fork).not.toHaveBeenCalled(); expect(f.checkpointCopy).not.toHaveBeenCalled(); expect(f.childSend).not.toHaveBeenCalled();
    });
    f.checkpointCopy.mockImplementation(async (...args) => {
      expect(args[0]).toBe("brain"); expect(args[2]).toEqual(selected);
      const binding = f.operationSources.map(source => source.binding(f.p.registry)).find(value => value.kind === "request");
      expect(binding).toBeDefined();
      const request = await record(f, binding!) as AgentOperationRequest;
      expect(request).toMatchObject({ version: 2, parentCheckpoint: selected, nativeActionId: selected.actionId });
      expect(request).not.toHaveProperty("parentDelivery");
      expect(JSON.parse(await readFile(f.p.parentPath, "utf8")).completed_chat_turns).toEqual([]);
      return checkpointCopy(...args);
    });
    let childReturning!: () => void, allowChildReturn!: () => void;
    const childStarted = new Promise<void>(resolve => { childReturning = resolve; });
    const childHeld = new Promise<void>(resolve => { allowChildReturn = resolve; });
    f.beforeChildReturn(async () => { childReturning(); await childHeld; });
    const adoption = vi.spyOn(f.service, "adoptAgentParentOutput");
    const run = f.run(AbortSignal.timeout(6000));
    try {
      const early = await Promise.race([childStarted.then(() => undefined), run]);
      expect(early, early?.actionEvents?.[0]?.execution?.error).toBeUndefined();
      expect(f.workerRequests.map(row => row.method)).toEqual(["chat"]);
      expect(adoption).not.toHaveBeenCalled();
    } finally { allowChildReturn(); }
    const result = await run;
    expect(f.preflight.mock.calls.filter(([brainId]) => brainId === "brain")).toEqual([
      ["brain", { onMiniProjectionRamSelected: undefined }],
      ["brain", { selectActiveRuntime: false }], ["brain", { selectActiveRuntime: false }]
    ]);
    const event = result.actionEvents?.[0];
    expect(event?.execution?.state, event?.execution?.error).toBe("complete");
    expect(result.actionEvents).toHaveLength(1);
    expect(event?.neuralActionId).toBe(selected.actionId);
    expect(event?.execution?.output).toMatchObject({ state: "complete", workersStarted: 1, results: [{ response: " \n€𐐀 unchanged child\t" }] });
    expect(f.workerRequests.map(row => row.method)).toEqual(["chat", "resume_chat"]);
    const resume = f.workerRequests[1]!;
    expect(resume.params).toMatchObject({ brainId: "brain", checkpointId: selected.checkpointId, pendingNoResultActions: [] });
    expect(resume.observations, event?.execution?.error ?? event?.error).toHaveLength(1);
    expect(resume.observations[0]).toMatchObject({ brainId: "brain", turnId: selected.turnId, neuralActionId: selected.actionId,
      actionEventId: event?.id, executionId: event?.execution?.id, toolId: "agent.fork", action: "start" });
    expect(JSON.parse(resume.observations[0]!.payloadJson)).toEqual({ outputPresent: true, output: event?.execution?.output });
    expect(f.fork).not.toHaveBeenCalled(); expect(f.checkpointCopy).toHaveBeenCalledOnce(); expect(f.childSend).toHaveBeenCalledOnce();
    expect(f.closed).toEqual([f.children[0]!.result.brain.id]);
    expect(adoption).toHaveBeenCalledOnce();
    expect(f.scopes).toHaveLength(1);
    const core = chatOutputCustodyFor(result);
    expect(core).toBe(chatOutputCustodyFor(f.parentResult));
    expect(core?.delivery()).toMatchObject({ originalMethod: "resume_chat", turnId: selected.turnId });
    core!.requireAgentParentOutputRegistration(f.scopes[0]!, f.parentResult);
    await f.finish();
    expect(() => core!.requireAgentParentOutputRegistration(f.scopes[0]!, f.parentResult)).toThrow(/no exact retained/);
  }, 8000);

  it("resumes a checkpoint Start with its actual first-admission failure and no retained agent scope", async () => {
    const f = await fixture({ checkpointStart: true });
    const capacityError = "Fixture refused the first checkpoint Scope reservation before allocating it.";
    f.beforeFirstCheckpointReservation(() => { throw new Error(capacityError); });
    const execute = vi.spyOn(f.tools, "execute"), adopt = vi.spyOn(f.service, "adoptAgentParentOutput");
    const result = await f.run(AbortSignal.timeout(3000));
    const event = result.actionEvents?.[0];
    expect(event?.execution).toMatchObject({ state: "failed", dispatchStarted: true, error: expect.stringContaining(capacityError) });
    expect(f.workerRequests.map(row => row.method)).toEqual(["chat", "resume_chat"]);
    expect(f.workerRequests[1]!.params.pendingNoResultActions).toEqual([]);
    const [observation] = f.workerRequests[1]!.observations;
    expect(f.workerRequests[1]!.observations).toHaveLength(1);
    expect(observation).toMatchObject({ neuralActionId: event?.neuralActionId, executionId: event?.execution?.id });
    expect(JSON.parse(observation!.payloadJson)).toMatchObject({ executionState: "failed", dispatchStarted: true, executionError: expect.stringContaining(capacityError) });
    expect(execute).toHaveBeenCalledOnce(); expect(f.fork).not.toHaveBeenCalled(); expect(f.checkpointCopy).not.toHaveBeenCalled();
    expect(f.childSend).not.toHaveBeenCalled(); expect(adopt).not.toHaveBeenCalled();
    expect(f.tools.agentParentOutputFor(await execute.mock.results[0]!.value)).toBeUndefined();
    expect(f.scopes).toHaveLength(1); expect(() => f.scopes[0]!.require()).toThrow(/retired/);
    expect(f.operationSources).toEqual([]); expect(f.sources).toEqual([]);
    await f.finish();
  });

  it.each([
    { name: "retries one retained child copy after transient pre-Core RAM pressure without re-dispatching or changing epoch", stop: false },
    { name: "stops a held checkpoint before RAM recovers and preserves only the existing child result", stop: true }
  ])("$name", async ({ stop }) => {
    const f = await fixture({ checkpointStart: true, workers: stop ? 2 : 1 });
    const turnId = f.p.owner.turnId, execute = vi.spyOn(f.tools, "execute");
    let pressured = false, deniedSamples = 0, recoveredSamples = 0, epoch: number | undefined, refusal: unknown;
    let originalDelivery: Readonly<ChatOutputDelivery> | undefined;
    let closedBindings: AgentParentOperationBinding[] | undefined;
    if (stop) f.closeFault(async () => {
      closedBindings = f.operationSources.map(source => source.binding(f.p.registry));
    });
    f.service.setChatOutputSourceMemoryReading(async id => {
      if (id !== "brain") throw new Error("Foreign parent RAM request.");
      const reading = await f.p.measure();
      if (!pressured) { if (deniedSamples) recoveredSamples++; return reading; }
      deniedSamples++;
      return { ...reading, freeBytes: 4096 };
    });
    f.beforeChildReturn(result => {
      const core = chatOutputCustodyFor(result);
      if (!core) throw new Error("The completed child has no actual output custody.");
      originalDelivery = Object.freeze({ ...core.delivery() });
      epoch = f.p.registry.activeRuntimeEpoch("brain"); pressured = true;
    });
    const recover = AgentParentOutputScope.prototype.waitForRecovery;
    vi.spyOn(AgentParentOutputScope.prototype, "waitForRecovery").mockImplementation(function(this: AgentParentOutputScope, cause) {
      let reason = cause;
      while (reason instanceof AgentParentOutputPending) reason = reason.operationError;
      refusal ??= reason;
      return recover.call(this, cause);
    });
    let noticeHeld!: () => void;
    const heldNotice = new Promise<void>(resolve => { noticeHeld = resolve; });
    const recoveryStates: Array<"held" | "resuming"> = [];
    const stream: ChatStreamEvent[] = [];
    let methodsAtHold: string[] = [], noResultsAtHold: unknown;
    let stopped: Promise<number> | undefined, stopCallsBeforeRecovery: number | undefined;
    f.actions.on("stream", (event: ChatStreamEvent) => {
      stream.push(event);
      if (event.type !== "chat-output-recovery" || event.turnId !== turnId) return;
      recoveryStates.push(event.state);
      if (event.state === "held" && !methodsAtHold.length) {
        methodsAtHold = f.workerRequests.map(row => row.method);
        noResultsAtHold = f.workerRequests[1]?.params.pendingNoResultActions;
        if (stop) {
          stopped = f.actions.cancelAndWait("brain", turnId);
          stopCallsBeforeRecovery = f.nativeStop.mock.calls.length;
        }
        pressured = false; noticeHeld();
      }
    });
    const signal = AbortSignal.timeout(6000);
    const deadline = new Promise<never>((_, reject) => signal.addEventListener("abort", () => reject(signal.reason), { once: true }));
    const run = f.run(signal);
    const outcome = run.then(result => ({ kind: "reply" as const, result }), error => ({ kind: "failed" as const, error }));
    const early = await Promise.race([heldNotice.then(() => ({ kind: "held" as const })), outcome, deadline]);
    expect(deniedSamples).toBeGreaterThan(0);
    expect(refusal).toEqual(expect.objectContaining({ message: expect.stringMatching(/before exceeding selected app RAM or physical transfer headroom/) }));
    expect(refusal).not.toHaveProperty("retirementOwner");
    expect(early.kind, early.kind === "failed" ? String(early.error) : undefined).toBe("held");
    expect(methodsAtHold, `No-result actions already submitted at hold: ${JSON.stringify(noResultsAtHold)}`).toEqual(["chat"]);
    expect(f.closed).toEqual([]); expect(f.operationSources.map(source => source.binding(f.p.registry).kind)).not.toContain("packet-reference");
    const originalChild = f.children[0]!.result, originalScope = f.scopes[0]!;
    expect(f.p.registry.activeRuntimeEpoch("brain")).toBe(epoch);

    const finished = await Promise.race([outcome, deadline]);
    if (stop) {
      expect(stopCallsBeforeRecovery).toBe(0);
      expect(finished).toMatchObject({ kind: "failed", error: expect.any(Error) });
      expect(await Promise.race([stopped!, deadline])).toBeGreaterThan(0);
    }
    expect(recoveredSamples).toBeGreaterThan(0);
    expect(f.scopes).toEqual([originalScope]); expect(f.p.registry.activeRuntimeEpoch("brain")).toBe(epoch);
    expect(f.fork).not.toHaveBeenCalled(); expect(f.checkpointCopy).toHaveBeenCalledOnce();
    expect(f.childSend).toHaveBeenCalledOnce(); expect(execute).toHaveBeenCalledOnce();
    expect(f.children).toHaveLength(1); expect(f.children[0]!.result).toBe(originalChild);
    expect(f.closed).toEqual([originalChild.brain.id]); expect(f.sources).toHaveLength(1);
    const bindings = stop ? closedBindings! : f.operationSources.map(source => source.binding(f.p.registry));
    expect(bindings.map(binding => binding.kind)).toEqual(["objective", "request", "dispatch-intent", "packet-reference"]);
    const packet = await record(f, bindings[3]!);
    expect(originalDelivery).toBeDefined();
    expect(packet).toMatchObject({ ordinal: 0, childBrainId: originalChild.brain.id, childTurnId: originalDelivery?.turnId, childDelivery: originalDelivery });
    if (stop) {
      expect(f.workerRequests.map(row => row.method)).toEqual(["chat"]);
      expect(f.nativeStop).toHaveBeenCalledExactlyOnceWith({ brainId: "brain", storagePath: f.p.brainDirectory, turnId, checkpointId: "c".repeat(32) });
      expect(stream).toContainEqual(expect.objectContaining({ type: "chat-state", state: "cancelled", turnId }));
      expect(stream.some(event => event.type === "chat-reply-committed")).toBe(false);
      const terminal = await execute.mock.results[0]!.value;
      const aggregate = await f.service.recoverCompletedNativeEffect({ brainId: "brain", toolId: "agent.fork", action: "start",
        arguments: { objective: "exact objective", workers: 2 } }, { turnId, neuralActionId: "a".repeat(32) });
      expect(aggregate).toMatchObject({ id: terminal.id, state: "failed", dispatchStarted: true, output: { state: "cancelled", workersRequested: 2,
        workersStarted: 1, pendingWorkers: 1, results: [{ forkId: originalChild.brain.id, response: " \n€𐐀 unchanged child\t" }] } });
      expect(aggregate?.output).toEqual(terminal.output);
      expect(() => originalScope.require()).toThrow(/retired/);
      expect(f.tools.agentParentOutputFor(terminal)).toBeUndefined();
      return;
    }
    if (finished.kind === "failed") throw finished.error;
    const { result } = finished;
    expect(recoveryStates).toEqual(["held", "resuming"]);
    expect(f.workerRequests.map(row => row.method)).toEqual(["chat", "resume_chat"]);
    expect(f.workerRequests[1]!.params).toMatchObject({ checkpointId: "c".repeat(32), pendingNoResultActions: [] });
    const [observation] = f.workerRequests[1]!.observations;
    expect(f.workerRequests[1]!.observations).toHaveLength(1);
    const event = result.actionEvents?.[0];
    expect(event?.execution?.state, event?.execution?.error).toBe("complete");
    expect(event?.execution?.output).toMatchObject({ state: "complete", workersStarted: 1, results: [{ response: " \n€𐐀 unchanged child\t" }] });
    expect(observation).toMatchObject({ turnId, actionEventId: event?.id, executionId: event?.execution?.id });
    expect(JSON.parse(observation!.payloadJson)).toEqual({ outputPresent: true, output: event?.execution?.output });
    expect(result.brainMessage.turnId).toBe(turnId);
    await f.finish();
  }, 8000);

  it("stops the exact selected checkpoint after a child finishes, preserving its one durable result without retaining a scope", async () => {
    const f = await fixture({ checkpointStart: true, workers: 2, maxConcurrent: 1 });
    const turnId = f.p.owner.turnId, neuralActionId = "a".repeat(32), checkpointId = "c".repeat(32);
    const execute = vi.spyOn(f.tools, "execute"), adopt = vi.spyOn(f.service, "adoptAgentParentOutput");
    const sealOutcome = vi.spyOn(f.service, "retainBestWorkDeferredOutcome");
    const stream: ChatStreamEvent[] = []; f.actions.on("stream", event => stream.push(event));
    let childClosing!: (id: string) => void, allowChildClose!: () => void;
    const childCloseStarted = new Promise<string>(resolve => { childClosing = resolve; });
    const childCloseHeld = new Promise<void>(resolve => { allowChildClose = resolve; });
    f.closeFault(async id => { childClosing(id); await childCloseHeld; });
    const signal = AbortSignal.timeout(6000);
    const deadline = new Promise<never>((_, reject) => signal.addEventListener("abort", () => reject(signal.reason), { once: true }));
    const original = f.run(signal).then(result => ({ result }), error => ({ error }));
    let childId!: string, packetBinding!: AgentParentOperationBinding, settled!: Promise<number>;
    try {
      const beforeStop = await Promise.race([childCloseStarted, original, deadline]);
      if (typeof beforeStop !== "string") throw new Error(`Parent ended before its original child's packet was closed: ${"error" in beforeStop ? String(beforeStop.error) : "reply returned"}`);
      childId = beforeStop;
      const bindings = f.operationSources.map(source => source.binding(f.p.registry));
      expect(bindings.map(value => value.kind)).toEqual(["objective", "request", "dispatch-intent", "packet-reference"]);
      packetBinding = bindings[3]!;
      expect(f.workerRequests.map(row => row.method)).toEqual(["chat"]);
      settled = f.actions.cancelAndWait("brain", turnId);
      expect(f.nativeStop).not.toHaveBeenCalled();
    } finally { allowChildClose(); }

    expect(await Promise.race([original, deadline])).toMatchObject({ error: expect.any(Error) });
    expect(await Promise.race([settled, deadline])).toBeGreaterThan(0);
    expect(f.nativeStop).toHaveBeenCalledExactlyOnceWith({ brainId: "brain", storagePath: f.p.brainDirectory, turnId, checkpointId });
    expect(stream).toContainEqual(expect.objectContaining({ type: "chat-state", state: "cancelled", turnId }));
    expect(stream.some(event => event.type === "chat-reply-committed")).toBe(false);
    expect(f.workerRequests.map(row => row.method)).toEqual(["chat"]);
    expect(adopt).not.toHaveBeenCalled(); expect(f.fork).not.toHaveBeenCalled();
    expect(execute).toHaveBeenCalledOnce(); expect(f.checkpointCopy).toHaveBeenCalledOnce(); expect(f.childSend).toHaveBeenCalledOnce();
    expect(f.closed).toEqual([childId]);

    const packet = await record(f, packetBinding);
    if (packet.format !== "omni-agent-operation-packet-reference") throw new Error("The exact child packet was not retained on Stop.");
    expect(packet).toMatchObject({ childBrainId: childId, ordinal: 0, childTurnId: f.childSend.mock.calls[0]![3] });
    const rawPacket = await readFile(join(f.p.brainDirectory, "engine", packet.packet.path));
    expect(chatHash(rawPacket)).toBe(packet.packet.sha256); expect(rawPacket.length).toBe(packet.packet.bytes);
    const aggregate = await f.service.recoverCompletedNativeEffect({ brainId: "brain", toolId: "agent.fork", action: "start",
      arguments: { objective: "exact objective", workers: 2 } }, { turnId, neuralActionId });
    expect(aggregate).toMatchObject({ state: "failed", dispatchStarted: true, output: { state: "cancelled", workersRequested: 2,
      workersStarted: 1, pendingWorkers: 1, results: [{ forkId: childId, response: " \n€𐐀 unchanged child\t" }] } });
    const terminal = await execute.mock.results[0]!.value;
    const sealed = (await Promise.allSettled(sealOutcome.mock.results.map(attempt => attempt.value)))
      .map(attempt => attempt.status === "rejected" ? String(attempt.reason) : attempt.status);
    expect(f.scopes).toHaveLength(1);
    expect(() => f.scopes[0]!.require(), `Terminal error: ${terminal.error ?? "none"}; outcome seal attempts: ${JSON.stringify(sealed)}`).toThrow(/retired/);
    expect(f.tools.agentParentOutputFor(terminal)).toBeUndefined();
  }, 8000);

  it.each([false, true])("retains v2 checkpoint metadata without fabricating parent delivery (inherited=%s)", inherited => {
    const original = checkpointRequest();
    const request = { ...original, parentCheckpoint: { ...original.parentCheckpoint,
      ...(inherited ? { inheritedExecutionId: "f".repeat(64) } : {}) } };
    const parsed = checkedAgentOperationRecord(JSON.parse(JSON.stringify(request)));
    expect(parsed).toEqual(request);
    expect(parsed).not.toHaveProperty("parentDelivery");
    if (parsed.format !== "omni-agent-operation-request" || parsed.version !== 2) throw new Error("Expected a checkpoint-bound request.");
    expect(Object.isFrozen(parsed.parentCheckpoint)).toBe(true);
    expect(parsed.parentCheckpoint.actionId).toBe(parsed.nativeActionId);
  });

  it("rejects mixed formats, missing native identity and forged checkpoint owners", () => {
    const request = checkpointRequest();
    for (const invalid of [
      { ...request, version: 1 },
      { ...request, parentDelivery: {} },
      { ...request, nativeActionId: null },
      { ...request, parentCheckpoint: { ...request.parentCheckpoint, brainId: "other-brain" } },
      { ...request, parentCheckpoint: { ...request.parentCheckpoint, actionId: "0".repeat(32) } },
      { ...request, parentCheckpoint: { ...request.parentCheckpoint, turnId: "" } },
      { ...request, parentCheckpoint: { ...request.parentCheckpoint, checkpointId: "C".repeat(32) } },
      { ...request, parentCheckpoint: { ...request.parentCheckpoint, inheritedExecutionId: "F".repeat(64) } },
      { ...request, parentCheckpoint: { ...request.parentCheckpoint, inheritedExecutionId: undefined } }
    ]) expect(() => checkedAgentOperationRecord(invalid)).toThrow(/metadata|parent checkpoint/);
    const accessor = vi.fn(() => "c".repeat(32));
    const parentCheckpoint = Object.defineProperty({ ...request.parentCheckpoint }, "checkpointId", { enumerable: true, get: accessor });
    expect(() => checkedAgentOperationRecord({ ...request, parentCheckpoint })).toThrow(/non-data/);
    expect(accessor).not.toHaveBeenCalled();
    expect(() => checkedAgentOperationRecord({ ...request, format: "omni-agent-operation-dispatch-intent" })).toThrow(/version/);
  });
});

describe("phase-one durable original agent operation", () => {
  it("publishes the exact Unicode REQUEST before first fork, each dispatch before send, and each packet reference before child release", async () => {
    const objective = ` \n${" \t€𐐀\n".repeat(7000)}\t `;
    expect(Buffer.byteLength(objective)).toBeGreaterThan(65536);
    const f = await fixture({ workers: 2, objective }), order: string[] = [];
    const fork = f.fork.getMockImplementation()!, send = f.childSend.getMockImplementation()!;
    f.fork.mockImplementation(async (...args) => {
      const bindings = f.operationSources.map(source => source.binding(f.p.registry));
      const requests = bindings.filter(binding => binding.kind === "request"); expect(requests).toHaveLength(1);
      const request = await record(f, requests[0]!) as AgentOperationRequest;
      expect(request.version).toBe(1);
      expect(request.requestedWorkers).toBe(2); expect(request.parentDelivery).toEqual(f.scopes[0]!.parentCore.delivery());
      const raw = await readFile(join(f.p.brainDirectory, "engine", request.objective.path));
      expect(raw.equals(Buffer.from(objective, "utf8"))).toBe(true); expect(chatHash(raw)).toBe(request.objective.sha256);
      const intent = await readFile(join(f.p.brainDirectory, "engine", request.intent.path)); expect(chatHash(intent)).toBe(request.intent.sha256);
      expect(f.p.db.prepare("SELECT COUNT(*) n FROM leases WHERE session LIKE 'main-agent-operation:%' AND held=1").get()!.n).toBe(0);
      order.push("fork"); return fork(...args);
    });
    f.childSend.mockImplementation(async (...args) => {
      const dispatches = f.operationSources.map(source => source.binding(f.p.registry)).filter(binding => binding.kind === "dispatch-intent");
      const selected = [];
      for (const binding of dispatches) { const value = await record(f, binding); if (value.format === "omni-agent-operation-dispatch-intent" && value.childBrainId === args[0]) selected.push(value); }
      expect(selected).toHaveLength(1); expect(selected[0]!.childTurnId).toBe(args[3]);
      order.push("send"); return send(...args);
    });
    f.closeFault(async childId => {
      const refs = f.operationSources.map(source => source.binding(f.p.registry)).filter(binding => binding.kind === "packet-reference");
      const selected = [];
      for (const binding of refs) {
        const value = await record(f, binding);
        if (value.format === "omni-agent-operation-packet-reference" && value.childBrainId === childId) selected.push(value);
      }
      expect(selected).toHaveLength(1);
      const value = selected[0]!, raw = await readFile(join(f.p.brainDirectory, "engine", value.packet.path));
      expect(raw.length).toBe(value.packet.bytes); expect(chatHash(raw)).toBe(value.packet.sha256);
      expect(value.childDelivery.brainId).toBe(childId); expect(value.childDelivery.turnId).toBe(value.childTurnId);
      order.push("release");
    });
    let checkedOriginal = false;
    const adopt = f.service.adoptAgentParentOutput.bind(f.service);
    vi.spyOn(f.service, "adoptAgentParentOutput").mockImplementation(async (parent, scope, event) => {
      expect(parent).toBe(f.parentResult);
      expect(parent).not.toHaveProperty("actionEvents");
      if (!event) throw new Error("Controller did not supply its terminal event.");
      await expect(adopt(parent, scope, { ...event })).rejects.toThrow(/exact original Controller event/);
      checkedOriginal = true;
      await adopt(parent, scope, event);
    });
    const result = await f.run();
    expect(checkedOriginal).toBe(true);
    expect(result).not.toBe(f.parentResult);
    expect(chatOutputCustodyFor(result)).toBe(chatOutputCustodyFor(f.parentResult));
    expect(f.parentResult).not.toHaveProperty("actionEvents");
    expect(result.actionEvents?.[0]?.execution?.state, result.actionEvents?.[0]?.execution?.error).toBe("complete");
    expect(order).toEqual(["fork", "send", "release", "fork", "send", "release"]);
    const bindings = f.operationSources.map(source => source.binding(f.p.registry)); expect(bindings).toHaveLength(6);
    expect(bindings.filter(value => value.kind === "packet-reference").map(value => value.ordinal)).toEqual([0, 1]);
    expect(new Set(bindings.map(value => value.operationId)).size).toBe(1);
    for (const binding of bindings.filter(value => value.kind !== "objective")) {
      const value = await record(f, binding);
      expect(value).not.toHaveProperty("nativeConsumed"); expect(value).not.toHaveProperty("aggregateComplete");
    }
    await f.finish();
  });

  it("settles a real REQUEST close lost ACK in the same reviewed frame without any pre-request fork or new source", async () => {
    const f = await fixture(); let fault = true;
    const close = AgentParentOperationStorageLease.prototype.releaseOpenBacking;
    vi.spyOn(AgentParentOperationStorageLease.prototype, "releaseOpenBacking").mockImplementation(async function(this: AgentParentOperationStorageLease) {
      await close.call(this);
      if (fault && this.source.binding(f.p.registry).kind === "request") { fault = false; throw new Error("request closed publication ACK lost"); }
    });
    const waiting = held(f), run = f.run(); await waiting;
    expect(f.fork).not.toHaveBeenCalled(); expect(f.childSend).not.toHaveBeenCalled();
    const original = [...f.operationSources], scope = f.scopes[0]!;
    expect(original.map(source => source.binding(f.p.registry).kind)).toEqual(["objective", "request"]);
    const review = await installAgentOutputReview(f); await review.increase();
    const result = await run;
    expect(chatOutputCustodyFor(result)).toBe(scope.parentCore); expect(result.brainMessage).toBe(f.parentResult.brainMessage);
    expect(f.scopes).toEqual([scope]);
    expect(f.operationSources.slice(0, 2)).toEqual(original); expect(f.operationSources).toHaveLength(4);
    expect(f.fork).toHaveBeenCalledTimes(1); expect(f.childSend).toHaveBeenCalledTimes(1); await f.finish();
  });

  it("keeps an acknowledged dispatch intent unresolved after Stop without ever sending or inventing packet/consumption completion", async () => {
    const f = await fixture({ workers: 3 }); let fault = true;
    const close = AgentParentOperationStorageLease.prototype.releaseOpenBacking;
    vi.spyOn(AgentParentOperationStorageLease.prototype, "releaseOpenBacking").mockImplementation(async function(this: AgentParentOperationStorageLease) {
      await close.call(this);
      if (fault && this.source.binding(f.p.registry).kind === "dispatch-intent") { fault = false; throw new Error("dispatch closed ACK lost before send"); }
    });
    const waiting = held(f), run = f.run(); await waiting;
    expect(f.fork).toHaveBeenCalledTimes(1); expect(f.childSend).not.toHaveBeenCalled();
    f.actions.cancel("brain", f.p.owner.turnId);
    const review = await installAgentOutputReview(f); await review.increase(); await run;
    expect(f.fork).toHaveBeenCalledTimes(1); expect(f.childSend).not.toHaveBeenCalled(); expect(f.closed).toHaveLength(1);
    const bindings = f.operationSources.map(source => source.binding(f.p.registry));
    expect(bindings.map(value => value.kind)).toEqual(["objective", "request", "dispatch-intent"]);
    const request = await record(f, bindings[1]!) as AgentOperationRequest; expect(request.requestedWorkers).toBe(3);
    expect(await readdir(join(f.p.brainDirectory, "engine", "agent-operations", request.operationId))).not.toContain("packets");
    await f.finish();
  });

  it("refuses ill-formed original UTF16 before creating a Scope or any child effect", async () => {
    const f = await fixture({ objective: "unpaired \ud800 original" });
    const result = await f.run();
    expect(result.actionEvents?.[0]?.execution?.error).toMatch(/invalid Unicode/);
    expect(f.scopes).toHaveLength(0); expect(f.operationSources).toHaveLength(0);
    expect(f.fork).not.toHaveBeenCalled(); expect(f.childSend).not.toHaveBeenCalled(); await f.finish();
  });

  it("rejects wrong job, out-of-plan ordinal and a genuinely changed family before any additional child admission or effect", async () => {
    const f = await fixture({ workers: 1, maxConcurrent: 2 }); let outer: AgentForkLease | undefined;
    f.beforeOperationStorage(async source => {
      if (outer) return;
      // The immutable plan was frozen before this first quota callback. Use
      // the REAL coordinator's bind path while brain is not yet a tracked
      // family, never a shaped lease or a private executor-map insertion.
      expect(source.binding(f.p.registry).kind).toBe("objective");
      outer = await f.family.acquire("other-original-family"); await outer.bindChild("brain");
    });
    const reserve = vi.spyOn(AgentParentOutputScope.prototype, "reserve");
    const child = AgentParentOutputScope.prototype.child;
    let probes = 0, actualLease: AgentForkLease | undefined, originalJob: string | undefined;
    vi.spyOn(AgentParentOutputScope.prototype, "child").mockImplementation(async function(this: AgentParentOutputScope, lease, jobId, ordinal, turnId) {
      // This method is reached only AFTER actual ToolExecutor.acquire has
      // registered the returned genuine lease to this original execution.
      this.execution.executor.requireAgentParentForkLease(this.execution, lease);
      actualLease = lease; originalJob = jobId;
      expect(Object.isFrozen(lease)).toBe(true); expect(lease.rootBrainId).toBe("other-original-family");
      const plan = this.execution.executor.agentOperationPlan(this.execution, this);
      expect(plan.rootBrainId).toBe("brain"); expect(plan.jobId).toBe(jobId); expect(plan.workers).toBe(1);
      const calls = reserve.mock.calls.length;
      const rows = f.p.db.prepare("SELECT token,bytes,state FROM leases WHERE kind='ram' ORDER BY token").all();
      await expect(child.call(this, lease, randomUUID(), ordinal, turnId)).rejects.toThrow(/frozen original job/); probes++;
      await expect(child.call(this, lease, jobId, plan.workers, turnId)).rejects.toThrow(/frozen requested worker ordinal/); probes++;
      let failure: unknown;
      try { await child.call(this, lease, jobId, ordinal, turnId); } catch (error) { failure = error; }
      expect(failure).toBeInstanceOf(Error); expect((failure as Error).message).toMatch(/frozen original family/); probes++;
      expect(reserve.mock.calls.length).toBe(calls);
      expect(f.p.db.prepare("SELECT token,bytes,state FROM leases WHERE kind='ram' ORDER BY token").all()).toEqual(rows);
      throw failure; // Preserve the actual guard refusal in the original frame.
    });
    const waiting = held(f), run = f.run(); void run.catch(() => undefined); await waiting;
    expect(probes).toBe(3); expect(outer).toBeDefined(); expect(actualLease).toBeDefined();
    expect(f.fork).not.toHaveBeenCalled(); expect(f.childSend).not.toHaveBeenCalled(); expect(f.closed).toHaveLength(0);
    expect(f.operationSources.map(source => source.binding(f.p.registry).kind)).toEqual(["objective", "request"]);
    const owned = f.p.db.prepare("SELECT token,kind,bytes,state,path,held FROM leases WHERE owner='brain' ORDER BY token").all();
    // An invalid original family is not fixed by a budget review or an import.
    // Keep the genuine operation/leases and its exact failure evidence rather
    // than fabricate a continuation, source rebase or cleanup acknowledgement.
    fixtures.splice(fixtures.indexOf(f), 1); expectedRetained.push(f); expectedRetainedLeases.push(outer!, actualLease!);
    process.stderr.write(`Expected frozen-plan retention: ${JSON.stringify({ root: f.p.root, originalJob,
      outerLease: outer!.id, actualLease: actualLease!.id, actualRoot: actualLease!.rootBrainId, owned })}\n`);
  });

  it("rejects an admission-callback edit of the original intent instead of freshly baselining a different REQUEST", async () => {
    const f = await fixture(); let changedPath: string | undefined, originalSha: string | undefined, changedSha: string | undefined;
    let failure: unknown;
    const wait = AgentParentOutputScope.prototype.waitForRecovery;
    vi.spyOn(AgentParentOutputScope.prototype, "waitForRecovery").mockImplementation(function(this: AgentParentOutputScope, cause) {
      failure = cause; return wait.call(this, cause);
    });
    f.beforeOperationStorage(async source => {
      if (changedPath) return;
      const binding = source.binding(f.p.registry); expect(binding.kind).toBe("objective");
      changedPath = join(f.p.brainDirectory, "engine", "operational-tool-intents", `${binding.operationId}.json`);
      const original = await readFile(changedPath); originalSha = chatHash(original);
      const record = JSON.parse(original.toString("utf8")); record.permissionRevision = "changed-unused-metadata";
      const changed = `${JSON.stringify(record)}\n`; changedSha = chatHash(changed); await writeFile(changedPath, changed);
    });
    const waiting = held(f), run = f.run(); void run.catch(() => undefined); await waiting;
    while (failure instanceof AgentParentOutputPending) failure = failure.operationError;
    expect(failure).toBeInstanceOf(Error); expect((failure as Error).message).toMatch(/original.*intent.*(digest|bytes)|intent.*original/i);
    expect(f.fork).not.toHaveBeenCalled(); expect(f.childSend).not.toHaveBeenCalled();
    expect(f.operationSources.map(source => source.binding(f.p.registry).kind)).toEqual(["objective"]);
    expect(originalSha).not.toBe(changedSha); expect(chatHash(await readFile(changedPath!))).toBe(changedSha);
    const owned = f.p.db.prepare("SELECT token,kind,bytes,state,path,held FROM leases WHERE owner='brain' ORDER BY token").all();
    expect(owned.length).toBeGreaterThan(0);
    // Keep the exact failure boundary, not a restored intent/rebased source or
    // forced release. This normal worker exit ends the actual open handles.
    fixtures.splice(fixtures.indexOf(f), 1); expectedRetained.push(f);
    process.stderr.write(`Expected intent-mutation retention: ${JSON.stringify({ root: f.p.root, ledger: join(f.p.root, "quota.sqlite3"),
      changedPath, originalSha, changedSha, owned })}\n`);
  });
});
