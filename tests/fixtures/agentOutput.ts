/** Actual Main tool/Controller/AgentForkService/private Core/SQLite/FS fixture.
 * Child inference/load/fork-copy and OS readings are controlled: no Brain,
 * decoder, neural operator, model Load or external effect is constructed. */
import { randomUUID } from "node:crypto";
import { readFile, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { vi } from "vitest";
import { BrainRepository } from "../../src/main/brainRepository";
import { BrainService, RuntimeJobManager } from "../../src/main/brainService";
import { ToolExecutor } from "../../src/main/toolExecutor";
import { ChatActionController } from "../../src/main/chatActionController";
import { AgentForkService } from "../../src/main/agentForkService";
import type { InstanceLifecycleController } from "../../src/main/instanceLifecycleController";
import { managedAgentRunner } from "../../src/main/managedAgentRunner";
import { EngineSupervisor, type EngineRequestContext } from "../../src/main/engineSupervisor";
import { AgentParentOutputScope, type AgentParentObservationSource } from "../../src/main/agentOutputTransfer";
import type { AgentParentOperationSource } from "../../src/main/agentOperationJournal";
import { AdmittedChatOutputReceive, checkedChatOutputReceiveBegin } from "../../src/main/chatOutputReceive";
import { ChatOutputReceiveExpectation, issueMainChatResultCustody } from "../../src/main/chatOutputCustody";
import { BrainActivityLedger } from "../../src/main/brainActivityLedger";
import { ConversationLedger } from "../../src/main/conversationLedger";
import { NonDesktopChatOutputParticipant, retryNonDesktopChatOutputCleanup } from "../../src/main/chatOutputNonDesktop";
import { DEFAULT_CONFIG, type BrainDocument, type ChatResult, type StructuredAction } from "../../src/shared/types";
import type { InstanceResumeFrontier } from "../../src/shared/instanceLifecycle";
import type { ChatOutputDelivery } from "../../src/shared/chatOutputDelivery";
import type { ChatToolObservation } from "../../src/main/chatToolObservation";
import { chatCanonical, chatHash, chatReceiveFixture, transferChatFrames } from "./chatOutputReceive";
import { writeNativeAgentCheckpoint } from "./nativeAgentCheckpoint";

const gib = 1024 ** 3;
type Received = Awaited<ReturnType<typeof chatReceiveFixture>>;
export async function agentOutputFixture(options: { workers?: number; maxConcurrent?: number; enabled?: boolean; text?: string;
  replyPhaseBeforeReturn?: boolean; parentRamBudgetBytes?: number; objective?: string; checkpointStart?: boolean } = {}) {
  const p = await chatReceiveFixture({ inputSha256: chatHash("hello") });
  const checkpoint: InstanceResumeFrontier = { checkpointId: "c".repeat(32), turnId: p.owner.turnId, inputSha256: p.owner.inputSha256,
    lastStreamSequence: 1, sampledTokens: 0, publishedTokens: 0, phase: "native-text-token-boundary", exactSupportedResume: true };
  if (options.parentRamBudgetBytes !== undefined) p.registry.selectActiveRuntime("brain", gib, options.parentRamBudgetBytes);
  const engine = new EngineSupervisor({ appPath: p.root });
  const pids = new Map([["brain", p.child.pid!]]);
  vi.spyOn(engine, "pidForBrain").mockImplementation(id => pids.get(id));
  vi.spyOn(engine, "acknowledgeChatOutputDelivery").mockResolvedValue();
  const engineRequest = vi.spyOn(engine, "request").mockRejectedValue(new Error("No actual engine process is admitted in this fixture."));
  const nativeStop = vi.fn(async (args: Record<string, unknown>) => {
    if (args.brainId !== "brain" || args.storagePath !== p.brainDirectory ||
        args.turnId !== checkpoint.turnId || args.checkpointId !== checkpoint.checkpointId)
      throw new Error("Synthetic Worker rejected Stop for a different parent frontier.");
    await rm(join(p.brainDirectory, "engine", ".execution", "active.json"));
    return { stopped: true, brainId: "brain", turnId: checkpoint.turnId, checkpointId: checkpoint.checkpointId, inputReceiptRetained: true };
  });
  const receivers = new Map<string, AdmittedChatOutputReceive>();
  vi.spyOn(engine, "endChatOutputReceive").mockImplementation(async target => {
    const receiver = receivers.get(target.brainId); if (!receiver) throw new Error("Missing exact fixture receive owner.");
    await receiver.endAllocationPhase();
  });
  const cores: Array<{ f: Received; result: ChatResult; close(): Promise<void> }> = [];
  async function core(f: Received, brain: BrainDocument): Promise<ChatResult> {
    const wire = f.build(), proof = await f.expectation.require(wire.delivery, wire.begin.requestId, "chat", f.child);
    const lease = await f.reserve(wire.body.length), receiver = new AdmittedChatOutputReceive(wire.begin, "9".repeat(32), lease, proof, () => undefined);
    receivers.set(brain.id, receiver);
    const received = transferChatFrames(wire, receiver.receiveId, frame => receiver.consume(frame)) as { complete: true;
      result: { humanMessage: ChatResult["humanMessage"]; message: ChatResult["brainMessage"]; trace: ChatResult["trace"] };
      source: Parameters<typeof f.registry.reserveHostResultStorage>[0] };
    const storage = await f.registry.reserveHostResultStorage(received.source); await storage.publish();
    const result: ChatResult = { brain, humanMessage: received.result.humanMessage, brainMessage: received.result.message, trace: received.result.trace };
    const custody = issueMainChatResultCustody({ source: received.source, rawWorkerResult: received.result, result, storage,
      expectation: f.expectation, engine, registry: f.registry, memoryReading: f.measure,
      finished: async (_core, permit) => f.expectation.requireConfigurationApplication(wire.delivery, permit) });
    await custody.acknowledgeWorker();
    cores.push({ f, result, async close() {
      // The same actual producer may already have closed in child transfer.
      // Tests deliberately retain failures rather than force-close owners.
      await storage.releaseOpenBacking(); await receiver.endAllocationPhase();
    } });
    return result;
  }
  const repository = new BrainRepository(p.root); await repository.initialize();
  const prototype = await repository.create({ ...DEFAULT_CONFIG, name: "Parent transfer fixture", onlineLearning: false });
  const parent = { ...prototype, id: "brain", lineage: { rootId: "brain", generation: 0 } } as BrainDocument;
  parent.config.agentForkEnabled = true; parent.config.agentMaxConcurrent = options.maxConcurrent ?? 1;
  // Saved policy and actual existing Registry pool must agree before review;
  // a RAM-only handoff must neither add storage nor silently select zero.
  parent.config.storagePoolMode = "manual"; parent.config.storagePoolBytes = gib;
  await repository.save(parent);
  await repository.updateToolPermission("brain", "agent.fork", "Agent", "full", { requestId: randomUUID() });
  const service = new BrainService(repository, engine, undefined, undefined, p.registry);
  service.setChatOutputSourceMemoryReading(async id => { if (id !== "brain") throw new Error("Foreign parent RAM request."); return p.measure(); });
  if (!options.checkpointStart) {
    vi.spyOn(service, "requireInstanceLoaded").mockImplementation(() => undefined);
    vi.spyOn(service, "waitUntilInstanceLoaded").mockResolvedValue();
  }
  vi.spyOn(service, "currentChatAttentionEpoch").mockResolvedValue(0);
  const preflight = vi.spyOn(service, "preflightStart").mockImplementation(async (brainId, selecting) => {
    // In this fixture, selecting the synthetic plan has the real Registry
    // side effect; a resume that reselects would invalidate its held scope.
    if (options.checkpointStart && brainId === "brain" && selecting?.selectActiveRuntime !== false)
      p.registry.selectActiveRuntime(brainId, gib, options.parentRamBudgetBytes ?? 8 * gib);
    return undefined;
  });
  const updateConfig = service.updateConfig.bind(service);
  vi.spyOn(service, "updateConfig").mockImplementation(async (id, ...args) => id === "brain"
    ? updateConfig(id, ...args) : repository.get(id));
  vi.spyOn(service, "resumeCompletedActionLearning").mockImplementation(() => undefined);
  vi.spyOn(service as unknown as { settleIdleForHuman(brainId: string, turnId: string, inputSha256: string,
    signal?: AbortSignal, beforeSavedCursor?: () => void | Promise<void>): Promise<void> }, "settleIdleForHuman")
    .mockImplementation(async (_brainId, _turnId, _hash, _signal, beforeSavedCursor) => { await beforeSavedCursor?.(); });
  if (options.checkpointStart) {
    // A real lifecycle admits unrelated background replay; it is outside
    // this synthetic foreground Worker and must not race temp-file teardown.
    vi.spyOn(service, "resumePendingChatLearning").mockImplementation(() => undefined);
    vi.spyOn(engine, "instanceStatus").mockResolvedValue({ brainId: "brain", learnedRuntimeResident: true, minimumContextTokens: 0, reconnect: [] });
    engineRequest.mockImplementation(async (method, args) => {
      if (method === "load" && args?.brainId === "brain") return {} as never;
      if (method === "stop_suspended_chat" && args) return await nativeStop(args) as never;
      throw new Error(`No actual engine request admitted for ${method}.`);
    });
    const loaded = await service.loadInstance("brain");
    if (loaded.phase !== "loaded") throw new Error(loaded.error?.message ?? "Synthetic parent Load failed.");
    preflight.mockClear();
  } else {
    const { instanceLifecycle } = service as unknown as { instanceLifecycle: InstanceLifecycleController };
    vi.spyOn(instanceLifecycle, "isLoaded").mockReturnValue(true);
    vi.spyOn(instanceLifecycle, "canRun").mockReturnValue(false);
    vi.spyOn(instanceLifecycle, "completed").mockImplementation(() => undefined);
  }
  vi.spyOn(service, "loadInstance").mockImplementation(async id => ({ brainId: id, phase: "loaded", learnedRuntimeResident: true }) as never);
  vi.spyOn(engine, "claimForeground").mockResolvedValue();
  vi.spyOn(engine, "start").mockRejectedValue(new Error("No actual Worker/model start in fixture."));
  const fork = vi.spyOn(repository, "fork").mockImplementation(async (_id, name) => repository.create({ ...parent.config, name: name ?? "Child", idleCognition: false }));
  type CheckpointCopy = BrainRepository["forkCommittedForAgent"];
  if (options.checkpointStart) {
    // Keep learned-copy I/O inert, below the actual repository writer and
    // hash-checked selection validation, and call its still-current fence.
    type CopyBoundary = Parameters<CheckpointCopy>[2] & { digest: string };
    vi.spyOn(repository as unknown as { copyOnWriteClone(id: string, name: string | undefined, kind: string,
      operation: Parameters<CheckpointCopy>[3], boundary?: CopyBoundary): ReturnType<CheckpointCopy> }, "copyOnWriteClone")
      .mockImplementation(async (id, name, kind, operation, boundary) => {
        if (id !== "brain" || kind !== "fork" || !boundary?.digest) throw new Error("No ordinary copy is admitted at the checkpoint fixture boundary.");
        await operation.checkpoint();
        return repository.create({ ...parent.config, name: name ?? "Checkpoint child", idleCognition: false });
      });
  }
  const forkCommittedForAgent = repository.forkCommittedForAgent.bind(repository);
  const checkpointCopy = vi.spyOn(repository, "forkCommittedForAgent").mockImplementation(forkCommittedForAgent);
  const tools = new ToolExecutor(service, {} as RuntimeJobManager);
  vi.spyOn(tools as unknown as { audit(...args: unknown[]): Promise<void> }, "audit").mockResolvedValue();
  tools.setAgentParentTransferEnabled(options.enabled ?? true);
  let closeFault: ((id: string) => Promise<void>) | undefined;
  const closed: string[] = [];
  const family = new AgentForkService({ readConfig: async () => ({ agentForkEnabled: true, agentMaxConcurrent: options.maxConcurrent ?? 1 }),
    readResources: async (rootBrainId, ids) => ({ rootBrainId, verified: true, sampledAtMs: Date.now(), allocationBytes: 8 * gib,
      familyResidentBytes: 32 * 1024 ** 2, globalHeadroomBytes: 8 * gib, physicalHeadroomBytes: 8 * gib,
      runtimeDemandBytes: 32 * 1024 ** 2, contextBytes: 0, spillDemandBytes: 0, spillHeadroomBytes: gib,
      childResidentBytes: Object.fromEntries(ids.map(id => [id, 0])) }),
    pauseBrain: async () => undefined, resumeBrain: async () => undefined,
    closeChild: async id => { await closeFault?.(id); closed.push(id); } });
  tools.setAgentForkService(family);
  let parentResult: ChatResult | undefined;
  const children: Array<{ f: Received; result: ChatResult }> = [];
  let beforeChildReturn: ((result: ChatResult) => void | Promise<void>) | undefined;
  let sends = 0;
  const childSend = vi.fn(async (id: string, objective: string, _signal?: AbortSignal, turnId?: string) => {
    sends++;
    const child = { pid: process.pid + 10000 + sends, killed: false, exitCode: null, stdin: { writable: true } } as ChildProcessWithoutNullStreams;
    pids.set(id, child.pid!);
    const f = await chatReceiveFixture({ brainId: id, turnId, inputSha256: chatHash(objective.trim()), child, text: options.text ?? " \n€𐐀 unchanged child\t" });
    f.registry.observeSaved(id, gib); f.registry.requireSynchronized();
    const result = await core(f, await repository.get(id));
    result.actionEvents = [{ id: `child-action-${sends}`, brainId: id, state: "complete", createdAt: "2026-10-29T00:00:00Z", updatedAt: "2026-10-29T00:00:00Z",
      action: { kind: "tool", source: "brain", toolId: "fixture.typed", action: "observed", arguments: {} },
      execution: { id: randomUUID(), toolId: "fixture.typed", action: "observed", state: "complete", startedAt: "2026-10-29T00:00:00Z",
        finishedAt: "2026-10-29T00:00:01Z", output: { original: "\noriginal nested action €\t" } } }];
    children.push({ f, result }); await beforeChildReturn?.(result); return result;
  });
  const actions = new ChatActionController(service, tools, { start: async () => { throw new Error("No evolution in fixture."); } });
  tools.setAgentChatRunner(managedAgentRunner({ service, actions: { send: childSend, cancel: () => 0 }, tools,
    requireRunnable: id => family.requireRunnable(id) }));
  const invocation: StructuredAction = { kind: "agent", source: "brain", toolId: "agent.fork", action: "start",
    arguments: { objective: options.objective ?? "exact objective", workers: options.workers ?? 1 }, actionId: "a".repeat(32),
    ...(options.checkpointStart ? { bestWorkDeferredResult: true, selectionPhase: "selected-replay" } : {}) };
  // Genuine Service.chat/pending/projection/Core issuance, using the same
  // synthetic transport pattern as chatOutputServiceIntegration. No private
  // Service map or Core binding is manufactured by the fixture.
  const outer = await ConversationLedger.open(p.brainDirectory, "brain"); outer.close();
  const activity = await BrainActivityLedger.open(p.brainDirectory, "brain"); activity.close();
  const at = "2026-10-29T00:00:00Z", inputSha256 = chatHash("hello");
  const human = { id: "human", role: "human", turn_id: p.owner.turnId, content: "hello", created_at: at, attention_epoch: 0 };
  const message = { id: "reply", role: "brain", turn_id: p.owner.turnId, content: "unchanged parent reply", created_at: at, attention_epoch: 0 };
  const trace = { id: "trace", turn_id: p.owner.turnId, input_sha256: inputSha256, parameter_checksum_after: "b".repeat(64),
    created_at: at, attention_epoch: 0, steps: [], note: "synthetic actual Service source" };
  const turnReceipt = { format: "omni-completed-chat-turn", formatVersion: 1, turnId: p.owner.turnId, inputSha256,
    humanMessageId: human.id, brainMessageId: message.id, traceId: trace.id, inferenceCount: 1,
    parameterChecksumAfter: trace.parameter_checksum_after, committedAt: at };
  const writeNativeTurn = async (committed: boolean) => {
    const native = new DatabaseSync(join(p.brainDirectory, "engine", "conversation.sqlite3"));
    let head = "0".repeat(64);
    try {
      native.exec("DELETE FROM entries");
      if (committed) for (const [sequence, kind, value] of [[1, "message", human], [2, "message", message], [3, "trace", trace]] as const) {
        const payload = chatCanonical(value), payloadSha256 = chatHash(payload), entryKey = `${kind}:${value.id}`;
        const nextHead = chatHash(chatCanonical({ attentionEpoch: 0, createdAt: at, entryKey, kind, payloadSha256, previousSha256: head, sequence }));
        native.prepare("INSERT INTO entries VALUES(?,?,?,?,?,?,?,?,?)").run(sequence, entryKey, kind, at, 0, payload, payloadSha256, head, nextHead); head = nextHead;
      }
    } finally { native.close(); }
    await writeFile(p.parentPath, chatCanonical({ brain_id: "brain", conversation: { headSequence: committed ? 3 : 0, headSha256: head },
      completed_chat_turns: committed ? [turnReceipt] : [] }));
  };
  await writeNativeTurn(!options.checkpointStart);
  const rawParent = { brainId: "brain", text: message.content, response: message.content, content: message.content,
    humanMessage: human, message, trace, turnReceipt, turnCommitted: true, idempotentCompletion: false, actions: [invocation] };
  let beforeCheckpoint: (() => void | Promise<void>) | undefined;
  const workerRequests: Array<{ method: string; params: Record<string, unknown>; observations: readonly ChatToolObservation[] }> = [];
  const parentSources = new WeakMap<object, Parameters<typeof p.registry.reserveHostResultStorage>[0]>();
  let parentExpectation: ChatOutputReceiveExpectation | undefined;
  vi.spyOn(engine, "chatOutputReceiveSource").mockImplementation((_id, raw) => {
    const source = raw && typeof raw === "object" ? parentSources.get(raw) : undefined;
    if (!source) throw new Error("No actual received parent source."); source.requireResult(raw); return source;
  });
  vi.spyOn(engine, "requestStream").mockImplementation(async (method, params, events, _timeout, _signal, _streamId, _priority, context) => {
    if (method !== "chat" && method !== "resume_chat") throw new Error("Unexpected synthetic parent Worker method.");
    const expectation = (context as EngineRequestContext).chatOutputReceive;
    if (!(expectation instanceof ChatOutputReceiveExpectation)) throw new Error("No genuine Service-issued parent expectation.");
    parentExpectation = expectation;
    const requestId = method === "chat" ? "agent-parent-original" : "agent-parent-resume";
    expectation.bindRequest(requestId, method, p.child);
    const workerParams = params as Record<string, unknown>;
    workerRequests.push({ method, params: workerParams, observations: (workerParams.pendingObservations ?? []) as ChatToolObservation[] });
    if (options.checkpointStart) {
      await context?.beforeDispatch?.();
      context?.onTransition?.({ requestId: p.owner.turnId, owner: "chat", label: "Synthetic fixture parent",
        brainId: "brain", turnId: p.owner.turnId, method, state: "running" });
    }
    if (options.checkpointStart && method === "chat") {
      events({ type: "chat-action", brainId: "brain", streamId: p.owner.turnId, sequence: 1,
        actionId: invocation.actionId, data: { action: invocation } });
      await beforeCheckpoint?.();
      await writeNativeAgentCheckpoint(join(p.brainDirectory, "engine"), "brain", "hello", checkpoint, invocation);
      return { brainId: "brain", turnId: p.owner.turnId, inputSha256, turnCommitted: false, suspended: true,
        resume: checkpoint, bestWorkEffectActionId: invocation.actionId } as never;
    }
    if (options.checkpointStart) {
      await writeNativeTurn(true);
      await rm(join(p.brainDirectory, "engine", ".execution", "active.json"));
    }
    const raw = chatCanonical(rawParent), delivery: ChatOutputDelivery = { format: "omni-chat-result-delivery", version: 1,
      brainId: "brain", originalRequestId: requestId, originalMethod: method, turnId: p.owner.turnId, inputSha256,
      executionId: null, turnReceiptSha256: chatHash(chatCanonical(turnReceipt)), parentSha256: chatHash(await readFile(p.parentPath)), resultSha256: chatHash(raw) };
    const body = Buffer.from(`${raw.slice(0, -1)},"chatDelivery":${chatCanonical(delivery)}}`);
    const begin = checkedChatOutputReceiveBegin({ format: "omni-chat-output-receive", version: 1, phase: "begin", requestId,
      delivery, bodyBytes: body.length, bodyRawSha256: chatHash(body) });
    const proof = await expectation.require(delivery, requestId, method, p.child), lease = await p.reserve(body.length);
    const receiver = new AdmittedChatOutputReceive(begin, "8".repeat(32), lease, proof, () => undefined); receivers.set("brain", receiver);
    p.track(async () => { receiver.fail(); await receiver.endAllocationPhase(); });
    const received = transferChatFrames({ body, begin, delivery }, receiver.receiveId, row => receiver.consume(row)) as { result: object;
      source: Parameters<typeof p.registry.reserveHostResultStorage>[0] };
    parentSources.set(received.result, received.source);
    if (options.replyPhaseBeforeReturn) events({ type: "chat-phase", brainId: "brain", streamId: p.owner.turnId, sequence: 1,
      data: { phase: "reply-complete-learning", replyComplete: true, turnCommitted: false, learning: true, saving: true } });
    return received.result as never;
  });
  const chat = service.chat.bind(service);
  vi.spyOn(service, "chat").mockImplementation(async (...args) => { parentResult = await chat(...args); return parentResult; });
  const scopes: AgentParentOutputScope[] = [], sources: AgentParentObservationSource[] = [];
  const bindParent = service.bindAgentParentOutput.bind(service);
  vi.spyOn(service, "bindAgentParentOutput").mockImplementation((scope, result, custody) => {
    const bound = bindParent(scope, result, custody);
    if (!scopes.includes(scope)) scopes.push(scope); return bound;
  });
  const bindCheckpoint = service.bindAgentCheckpointOutput.bind(service);
  vi.spyOn(service, "bindAgentCheckpointOutput").mockImplementation((scope, effect) => {
    bindCheckpoint(scope, effect);
    if (!scopes.includes(scope)) scopes.push(scope);
  });
  let beforeFirstCheckpointReservation: (() => void | Promise<void>) | undefined;
  if (options.checkpointStart) {
    const reserveHost = p.registry.reserveHostReceive.bind(p.registry);
    vi.spyOn(p.registry, "reserveHostReceive").mockImplementation(async (...args) => {
      if (args[6]?.parentCheckpoint && beforeFirstCheckpointReservation) {
        const before = beforeFirstCheckpointReservation; beforeFirstCheckpointReservation = undefined;
        await before();
      }
      return reserveHost(...args);
    });
  }
  const reserve = p.registry.reserveAgentParentObservationStorage.bind(p.registry);
  let beforeStorage: ((source: AgentParentObservationSource) => void | Promise<void>) | undefined;
  vi.spyOn(p.registry, "reserveAgentParentObservationStorage").mockImplementation(async source => {
    if (!sources.includes(source)) sources.push(source);
    await beforeStorage?.(source); return reserve(source);
  });
  const operationSources: AgentParentOperationSource[] = [];
  const reserveOperation = p.registry.reserveAgentParentOperationStorage.bind(p.registry);
  let beforeOperationStorage: ((source: AgentParentOperationSource) => void | Promise<void>) | undefined;
  vi.spyOn(p.registry, "reserveAgentParentOperationStorage").mockImplementation(async source => {
    if (!operationSources.includes(source)) operationSources.push(source);
    await beforeOperationStorage?.(source); return reserveOperation(source);
  });
  return { p, parent, get parentResult() { if (!parentResult) throw new Error("Actual parent Service reply has not arrived."); return parentResult; },
    get parentExpectation() { if (!parentExpectation) throw new Error("Actual Service parent expectation has not been issued."); return parentExpectation; },
    service, tools, actions, family, fork, checkpointCopy, preflight, workerRequests, nativeStop, childSend, children, closed, scopes, sources, operationSources,
    beforeCheckpoint(callback?: typeof beforeCheckpoint) { beforeCheckpoint = callback; },
    beforeFirstCheckpointReservation(callback?: typeof beforeFirstCheckpointReservation) { beforeFirstCheckpointReservation = callback; },
    beforeStorage(callback?: typeof beforeStorage) { beforeStorage = callback; },
    beforeOperationStorage(callback?: typeof beforeOperationStorage) { beforeOperationStorage = callback; },
    beforeChildReturn(callback?: typeof beforeChildReturn) { beforeChildReturn = callback; },
    closeFault(callback?: typeof closeFault) { closeFault = callback; },
    run(signal?: AbortSignal) { return actions.send("brain", "hello", signal, p.owner.turnId); },
    async finish() { if (!parentResult) throw new Error("No actual parent result.");
      const participant = NonDesktopChatOutputParticipant.internal(parentResult); if (!participant) throw new Error("No actual parent terminal participant.");
      await participant.prepare(parentResult); await participant.close(); },
    async close() {
      for (const entry of cores.reverse()) {
        await retryNonDesktopChatOutputCleanup(entry.result.brain.id);
        await entry.close(); if (entry.f !== p) await entry.f.close();
      }
      // Test-only exact-owner teardown, not a claimed production terminal
      // receipt. Positive cases finish through the actual Core above.
      const pending = (service as unknown as { pendingChatOutputs: Map<string, { documentRead?: { close(): Promise<void> };
        projectionLease?: { endAllocationPhase(): Promise<void> }; source?: Parameters<typeof p.registry.retireFailedHostResultStorage>[0] }> }).pendingChatOutputs.get("brain");
      await pending?.documentRead?.close(); await pending?.projectionLease?.endAllocationPhase();
      if (pending?.source) await p.registry.retireFailedHostResultStorage(pending.source);
      await p.close();
    } };
}
