import { createHash } from "node:crypto";
import type { ActionEvent, ChatResult, ToolExecutionResult } from "../shared/types";
import type { AgentForkLease } from "./agentForkService";
import { requireAgentParentExecution, type AgentParentExecution } from "./toolExecutor";
import { ChatActionController } from "./chatActionController";
import type { ToolExecutionContext } from "./learningExecutionContext";
import { NonDesktopChatOutputParticipant } from "./chatOutputNonDesktop";
import { chatOutputCustodyFor, type ChatOutputReceiveExpectation, type MainChatResultCustody } from "./chatOutputCustody";
import { AgentParentObservationStorageLease, HostReceiveRamLease, type SharedResourceRegistry,
  AgentParentOutputEpochCarry, requireAgentParentOutputEpochCarry, type CheckpointAgentRamCarry,
  requireAgentParentObservationStorageLease, type HostReceiveMemoryReading } from "./sharedResourceRegistry";
import { AgentOperationJournal, type AgentParentOperationSource, type AgentOperationFileReference } from "./agentOperationJournal";
import type { ChatOutputDelivery } from "../shared/chatOutputDelivery";
import { requireBestWorkDeferredDispatch, requireBestWorkDeferredEffect, type BestWorkDeferredEffect } from "./bestWorkDeferredEffect";
import { HostMemoryHeadroomRefused } from "./automationResources";

const issue = {}, scopes = new WeakSet<AgentParentOutputScope>(), children = new WeakSet<AgentChildOutput>(),
  sources = new WeakSet<AgentParentObservationSource>(), reads = new WeakSet<AgentParentObservationReadScope>();
const retiredStoppedActions = new WeakSet<ActionEvent>();
export function isRetiredStoppedAgentAction(event: ActionEvent): boolean { return retiredStoppedActions.has(event); }
const CHUNK_BYTES = 65536, SCOPE_METADATA_BYTES = 262144, CHILD_METADATA_BYTES = 16384;
type AgentParentActionBinding = { controller: ChatActionController; event: ActionEvent;
  brainId: string; turnId: string; actionId: string; nativeId: string | null } & (
  { mode: "committed"; result: ChatResult; core: MainChatResultCustody } | { mode: "checkpoint"; checkpoint: BestWorkDeferredEffect });
const parentActions = new WeakMap<ToolExecutionContext, AgentParentActionBinding>();
/** Actual Controller registration; the context object itself is the borrowed
 * host identity. A matching JSON turn/action id cannot reconstruct this. */
export function registerAgentParentActionContext(controller: ChatActionController, event: ActionEvent, context: ToolExecutionContext): void {
  if (!(controller instanceof ChatActionController)) throw new Error("Agent output needs its actual parent Controller.");
  ChatActionController.prototype.requireAgentParentActionContext.call(controller, event, context);
  if (parentActions.has(context)) throw new Error("Agent action context already has an actual issuer.");
  const common = { controller, event, brainId: event.brainId, turnId: context.chatTurnId!,
    actionId: event.id, nativeId: context.nativeActionId ?? null };
  const checkpoint = context.bestWorkDeferredEffect;
  if (checkpoint) {
    requireBestWorkDeferredEffect(checkpoint);
    if (checkpoint.brainId !== common.brainId || checkpoint.turnId !== common.turnId || checkpoint.actionId !== common.nativeId ||
        event.neuralActionId !== checkpoint.actionId || event.action.source !== "brain" || event.action.kind !== "agent" ||
        event.action.bestWorkDeferredResult !== true || event.action.bestWorkInlineResult === true ||
        event.action.toolId !== "agent.fork" || event.action.action !== "start" || Object.hasOwn(event.action.arguments, "backend"))
      throw new Error("Agent output does not own the original checkpoint-bound selected Start.");
    parentActions.set(context, { ...common, mode: "checkpoint", checkpoint });
  } else {
    const parent = ChatActionController.prototype.agentParentResultForAction.call(controller, event, context);
    parentActions.set(context, { ...common, mode: "committed", result: parent.result, core: parent.core });
  }
}
export function requireAgentParentActionContext(context: ToolExecutionContext, current = false): void {
  const original = parentActions.get(context);
  if (!original || context.chatTurnId !== original.turnId || context.actionEventId !== original.actionId ||
      (context.nativeActionId ?? null) !== original.nativeId || original.event.brainId !== original.brainId ||
      original.event.id !== original.actionId || original.event.action.toolId !== "agent.fork" || original.event.action.action !== "start")
    throw new Error("Agent output requires its privately issued original parent action/context.");
  if (original.mode === "checkpoint" && context.bestWorkDeferredEffect !== original.checkpoint ||
      original.mode === "committed" && context.bestWorkDeferredEffect !== undefined)
    throw new Error("Agent output changed its original parent frontier mode.");
  if (current) {
    ChatActionController.prototype.requireAgentParentActionContext.call(original.controller, original.event, context);
    if (original.mode === "checkpoint") requireBestWorkDeferredEffect(original.checkpoint);
  }
}
type Data = Record<string, unknown> | unknown[];
export type AgentParentOutputEnvironment = Readonly<{ registry: SharedResourceRegistry; parentDirectory: string; workerPid: number;
  runtimeEpoch: number; mainSession: string; measure(): Promise<HostReceiveMemoryReading> }>;
export interface AgentParentObservationBinding {
  readonly format: "omni-agent-parent-observation-source"; readonly version: 1;
  readonly parentBrainId: string; readonly parentDirectory: string; readonly parentWorkerPid: number;
  readonly parentRuntimeEpoch: number; readonly mainPid: number; readonly mainSession: string;
  readonly parentExecutionId: string; readonly parentRequestId: string; readonly parentTurnId: string;
  readonly parentActionEventId: string; readonly parentNativeActionId: string | null;
  readonly rootBrainId: string; readonly jobId: string; readonly ordinal: number;
  readonly childBrainId: string; readonly childTurnId: string; readonly childLeaseId: string;
  readonly bytes: number; readonly sha256: string; readonly relativePath: string;
}
export interface AgentParentOutputAdoption {
  readonly brainId: string; readonly parentTurnId: string; readonly parentWorkerPid: number;
  readonly parentRuntimeEpoch: number; readonly registry: SharedResourceRegistry;
  readonly leases: readonly HostReceiveRamLease[];
}
export interface AgentOutputCarryInventory {
  readonly scope: AgentParentOutputScope; readonly brainId: string; readonly workerPid: number;
  readonly mainPid: number; readonly mainSession: string; readonly originEpoch: number; readonly currentEpoch: number;
  readonly leases: readonly HostReceiveRamLease[]; readonly cleanupOnlyLeases: readonly HostReceiveRamLease[];
  readonly sources: readonly AgentParentObservationSource[];
  readonly operationSources: readonly AgentParentOperationSource[];
}
export interface AgentParentOutputReviewInventory extends AgentOutputCarryInventory {
  readonly parentResult: ChatResult; readonly parentCore: MainChatResultCustody;
  readonly expectation: ChatOutputReceiveExpectation;
}
export interface CheckpointAgentOutputReviewInventory extends AgentOutputCarryInventory {
  readonly checkpoint: BestWorkDeferredEffect;
  readonly journal: AgentOperationJournal | undefined;
  readonly children: readonly ReturnType<AgentChildOutput["checkpointCarryState"]>[];
  readonly metadata: HostReceiveRamLease | undefined;
  readonly terminal: ToolExecutionResult | undefined;
  readonly output: unknown;
}

/** The error retains the actual operation, not a portable retry/permission flag.
 * A caller may retry copying these SAME completed children, never their runner. */
export class AgentParentOutputPending extends Error {
  constructor(key: object, readonly scope: AgentParentOutputScope, readonly operationError: unknown) {
    super("The original agent outcome is retained while its parent copy or cleanup awaits admission.");
    if (key !== issue || !scopes.has(scope)) throw new Error("Agent output pending has no actual source owner.");
    this.name = "AgentParentOutputPending";
  }
}
function bytes(value: number): number {
  if (!Number.isSafeInteger(value) || value < 0) throw new Error("Agent output exceeds exact allocation accounting.");
  return value;
}
function plain(value: object): boolean {
  return Array.isArray(value) ? Object.getPrototypeOf(value) === Array.prototype
    : [Object.prototype, null].includes(Object.getPrototypeOf(value));
}
function* fields(value: Data): Generator<[string, unknown]> {
  if (Object.getOwnPropertySymbols(value).length) throw new Error("Agent output cannot contain symbol data.");
  if (Array.isArray(value)) {
    for (let index = 0; index < value.length; index++) {
      const field = Object.getOwnPropertyDescriptor(value, String(index));
      if (!field || !("value" in field)) throw new Error("Agent output arrays must have actual dense data fields.");
      yield [String(index), field.value];
    }
  } else for (const key in value) {
    if (!Object.prototype.hasOwnProperty.call(value, key)) continue;
    const field = Object.getOwnPropertyDescriptor(value, key)!;
    if (!field.enumerable) continue;
    if (!("value" in field)) throw new Error("Agent output cannot invoke a data getter.");
    yield [key, field.value];
  }
}
/** Traversal scratch is admitted first. Count full strings, graph snapshots,
 * terminal evidence/RPC encodings and bookkeeping, not just borrowed pointers. */
function graphForecast(root: unknown): number {
  let total = CHUNK_BYTES;
  const ancestors = new Set<object>(), stack: Array<{ iterator: Iterator<unknown>; owner?: object }> = [
    { iterator: [root][Symbol.iterator]() }
  ];
  function* values(owner: Data): Generator<unknown> {
    for (const [key, value] of fields(owner)) { total = bytes(total + 1024 + key.length * 16); yield value; }
  }
  while (stack.length) {
    if (stack.length > 4096) throw new Error("Agent output retains an unsupported structural depth; it was not truncated.");
    const frame = stack[stack.length - 1]!, next = frame.iterator.next();
    if (next.done) { if (frame.owner) ancestors.delete(frame.owner); stack.pop(); continue; }
    const value = next.value;
    if (typeof value === "string") total = bytes(total + 256 + value.length * 24);
    else if (value === null || value === undefined || typeof value === "boolean" || typeof value === "number" && Number.isFinite(value))
      total = bytes(total + 256);
    else {
      if (typeof value !== "object" || !plain(value) || ancestors.has(value))
        throw new Error("Agent output requires a finite, acyclic, plain data graph.");
      total = bytes(total + 4096 + (Array.isArray(value) ? value.length * 64 : 0));
      ancestors.add(value); stack.push({ iterator: values(value as Data), owner: value });
    }
  }
  return total;
}
function immutable(root: unknown): unknown {
  const visit = (value: unknown): unknown => {
    if (!value || typeof value !== "object") return value;
    const target: Data = Array.isArray(value) ? [] : Object.create(null);
    for (const [key, child] of fields(value as Data))
      Object.defineProperty(target, key, { value: visit(child), enumerable: true, configurable: false, writable: false });
    return Object.freeze(target);
  };
  return visit(root);
}
function* quoted(value: string): Generator<string> {
  yield '"';
  for (let offset = 0; offset < value.length;) {
    let end = Math.min(value.length, offset + 1024);
    if (end < value.length && /[\uD800-\uDBFF]/.test(value[end - 1]!) && /[\uDC00-\uDFFF]/.test(value[end]!)) end--;
    yield JSON.stringify(value.slice(offset, end)).slice(1, -1); offset = end;
  }
  yield '"';
}
/** Deterministic actual own-field order, exact whitespace/UTF-8; no whole JSON. */
function* tokens(root: unknown): Generator<string> {
  type Frame = { iterator: Iterator<[string, unknown]>; array: boolean; first: boolean };
  const stack: Frame[] = []; let value = root, pending = true;
  for (;;) {
    if (pending) {
      pending = false;
      if (typeof value === "string") yield* quoted(value);
      else if (value === null || value === undefined) yield "null";
      else if (typeof value === "number" && Number.isFinite(value) || typeof value === "boolean") yield JSON.stringify(value);
      else {
        if (!value || typeof value !== "object" || !plain(value)) throw new Error("Agent wire has a non-data source.");
        const array = Array.isArray(value); yield array ? "[" : "{";
        stack.push({ iterator: fields(value as Data), array, first: true });
      }
    }
    const frame = stack[stack.length - 1]; if (!frame) return;
    let next = frame.iterator.next();
    while (!frame.array && !next.done && next.value[1] === undefined) next = frame.iterator.next();
    if (next.done) { yield frame.array ? "]" : "}"; stack.pop(); continue; }
    if (!frame.first) yield ","; frame.first = false;
    if (!frame.array) { yield* quoted(next.value[0]); yield ":"; }
    value = next.value[1]; pending = true;
  }
}

export function requireAgentParentOutputScope(value: unknown): asserts value is AgentParentOutputScope {
  if (!(value instanceof AgentParentOutputScope) || !scopes.has(value)) throw new Error("Agent output needs its actual privately issued parent scope.");
}
export function requireAgentParentObservationSource(value: unknown, registry: SharedResourceRegistry): asserts value is AgentParentObservationSource {
  if (!(value instanceof AgentParentObservationSource) || !sources.has(value) || value.registry !== registry)
    throw new Error("Agent observation needs its actual privately issued registry/source pair.");
}

/** One exact authorized ToolExecutor row, retained independently of its live
 * dispatch map until terminal parent custody actually ends. */
export class AgentParentOutputScope {
  readonly execution: AgentParentExecution;
  #environment: AgentParentOutputEnvironment;
  #originEpoch: number;
  #parentResult?: ChatResult;
  #parentCore?: MainChatResultCustody;
  #parentCheckpoint?: BestWorkDeferredEffect;
  #parentSeal?: { human: ChatResult["humanMessage"]; humanId: string; message: ChatResult["brainMessage"]; messageId: string;
    content: string; trace: ChatResult["trace"]; traceId: string };
  #expectation?: ChatOutputReceiveExpectation;
  #waiting = false;
  #recoveryWait?: Promise<void>;
  #stopRetirement?: Promise<void>;
  #stopRetired = false;
  #checkpointPressureDelay = 100;
  #journal?: AgentOperationJournal;
  #carry?: AgentParentOutputEpochCarry;
  #carryInventory?: AgentParentOutputReviewInventory;
  #acceptedCarry?: AgentParentOutputEpochCarry;
  #checkpointCarry?: Readonly<{ carry: CheckpointAgentRamCarry; inventory: CheckpointAgentOutputReviewInventory }>;
  #checkpointCarryAck?: Readonly<{ carry: WeakRef<CheckpointAgentRamCarry>; disposition: "accepted" | "cancelled" }>;
  #leases = new Set<HostReceiveRamLease>();
  #cleanupOnly = new Set<HostReceiveRamLease>();
  #endedScratch = new WeakSet<HostReceiveRamLease>();
  #children = new Map<number, AgentChildOutput>();
  #metadata?: HostReceiveRamLease;
  #preparing = false; #operation = false; #retired = false;
  #terminal?: ToolExecutionResult; #output?: unknown;
  #terminalAdoption?: Readonly<{ result: ChatResult; event: ActionEvent }>;
  #adoption?: AgentParentOutputAdoption; #adoptedCore?: MainChatResultCustody; #adoptedResult?: ChatResult;
  #retiredCore?: WeakRef<MainChatResultCustody>; #retiredResult?: WeakRef<ChatResult>;
  #rootBrainId?: string;
  private constructor(key: object, execution: AgentParentExecution, environment: AgentParentOutputEnvironment) {
    if (key !== issue) throw new Error("Agent output scope has no actual ToolExecutor issuer.");
    const parent = parentActions.get(execution.executor.agentParentContext(execution));
    if (!parent || parent.brainId !== execution.parentBrainId || parent.turnId !== execution.parentTurnId)
      throw new Error("Agent output needs the actual deferred parent result binding.");
    this.execution = execution; this.#environment = environment; this.#originEpoch = environment.runtimeEpoch;
    if (parent.mode === "checkpoint") {
      requireBestWorkDeferredEffect(parent.checkpoint);
      requireBestWorkDeferredDispatch(parent.checkpoint);
      this.#parentCheckpoint = parent.checkpoint;
    } else this.bindParentResult(parent.result, parent.core);
    scopes.add(this);
    for (const field of ["execution"])
      Object.defineProperty(this, field, { writable: false, configurable: false });
    Object.defineProperty(this, "environment", { get: () => this.#environment, configurable: false });
  }
  private bindParentResult(result: ChatResult, core: MainChatResultCustody): void {
    this.#parentResult = result; this.#parentCore = core;
    this.#parentSeal = { human: result.humanMessage, humanId: result.humanMessage.id,
      message: result.brainMessage, messageId: result.brainMessage.id, content: result.brainMessage.content,
      trace: result.trace, traceId: result.trace.id };
  }
  get environment(): AgentParentOutputEnvironment { return this.#environment; }
  get originEpoch(): number { return this.#originEpoch; }
  get parentCheckpoint(): BestWorkDeferredEffect | undefined { return this.#parentCheckpoint; }
  get parentResult(): ChatResult { if (!this.#parentResult) throw new Error("Agent parent result data has retired."); return this.#parentResult; }
  get parentCore(): MainChatResultCustody { if (!this.#parentCore) throw new Error("Agent parent Core data has retired."); return this.#parentCore; }
  static async prepare(execution: AgentParentExecution, signal?: AbortSignal): Promise<AgentParentOutputScope> {
    requireAgentParentExecution(execution);
    for (;;) {
      signal?.throwIfAborted();
      const barrier = execution.service.agentParentOutputPreparationBarrier(execution, signal);
      if (!barrier) break;
      await barrier; requireAgentParentExecution(execution);
    }
    const environment = execution.service.agentParentOutputEnvironment(execution);
    const scope = new AgentParentOutputScope(issue, execution, environment);
    // The actual executor owns this partial object BEFORE the first callback.
    execution.executor.retainAgentParentOutput(execution, scope);
    scope.#preparing = true;
    try {
      if (scope.#parentCheckpoint) execution.service.bindAgentCheckpointOutput(scope, scope.#parentCheckpoint);
      else scope.#expectation = execution.service.bindAgentParentOutput(scope, scope.parentResult, scope.parentCore);
      scope.#metadata = await scope.reserve(0, SCOPE_METADATA_BYTES); return scope;
    }
    catch (error) {
      if (scope.#parentCheckpoint && !scope.#leases.size && !scope.#cleanupOnly.size) {
        // Before the first real grant, no journal, child or recoverable copy
        // exists. Report the genuine refusal instead of waiting for a parent
        // Core that cannot exist until this action returns.
        execution.service.discardUnallocatedCheckpointOutput(scope);
        execution.executor.discardUnallocatedCheckpointOutput(execution, scope);
        scope.#retired = true;
        throw error instanceof AgentParentOutputPending && error.scope === scope ? error.operationError : error;
      }
      throw scope.pending(error);
    }
    finally { scope.#preparing = false; }
  }
  requireUnallocatedCheckpointPreparation(): BestWorkDeferredEffect {
    this.requireCustody();
    if (!this.#preparing || !this.#parentCheckpoint || this.#parentCore || this.#expectation || this.#metadata ||
        this.#journal || this.#children.size || this.#leases.size || this.#cleanupOnly.size || this.#terminal)
      throw new Error("A checkpoint batch with retained work cannot be discarded as unallocated.");
    return this.#parentCheckpoint;
  }
  pending(error: unknown): AgentParentOutputPending {
    return error instanceof AgentParentOutputPending && error.scope === this ? error : new AgentParentOutputPending(issue, this, error);
  }
  requireParentRecovery(service: AgentParentExecution["service"], result: ChatResult, core: MainChatResultCustody): void {
    this.requireCustody();
    if (service !== this.execution.service || result !== this.parentResult || core !== this.parentCore || chatOutputCustodyFor(result) !== core)
      throw new Error("Agent recovery changed its actual parent Service/result/Core.");
    this.requireParentOriginal();
  }
  private requireParentOriginal(): void {
    const result = this.#parentResult, seal = this.#parentSeal;
    if (!result || !seal || result.humanMessage !== seal.human || seal.human.id !== seal.humanId ||
        result.brainMessage !== seal.message || seal.message.id !== seal.messageId || seal.message.content !== seal.content ||
        result.trace !== seal.trace || seal.trace.id !== seal.traceId)
      throw new Error("Agent recovery changed the original parent reply/context identity.");
  }
  requireAttachment(core: MainChatResultCustody, result: ChatResult = this.parentResult): void {
    this.requireParentRecovery(this.execution.service, result, core);
    this.execution.service.requireAgentParentOutputBinding(this, result, core);
    core.requireResult(result);
  }
  private attachCommittedParent(result: ChatResult, core: MainChatResultCustody): void {
    this.requireCustody();
    if (!this.#parentCheckpoint || !this.#terminal || result.brain.id !== this.execution.parentBrainId ||
        result.brainMessage.turnId !== this.execution.parentTurnId || chatOutputCustodyFor(result) !== core ||
        core.delivery().turnId !== this.execution.parentTurnId ||
        this.#parentResult && (result !== this.#parentResult || core !== this.#parentCore))
      throw new Error("Only this checkpoint batch's actual committed parent may adopt its result.");
    if (!this.#parentResult) this.bindParentResult(result, core);
    this.#expectation ??= this.execution.service.bindAgentParentOutput(this, result, core);
  }
  async resumePreparation(): Promise<void> {
    this.require();
    if (this.#preparing || this.#terminal || this.#adoption) throw this.pending(new Error("Agent preparation retains another active phase."));
    if (this.#metadata) return;
    this.#preparing = true;
    try {
      if (!this.#parentCheckpoint) this.#expectation ??= this.execution.service.bindAgentParentOutput(this, this.parentResult, this.parentCore);
      this.#metadata = await this.reserve(0, SCOPE_METADATA_BYTES);
    }
    catch (error) { throw this.pending(error); }
    finally { this.#preparing = false; }
  }
  /** Event-driven wait inside the ORIGINAL ToolExecutor/Controller frame.
   * Caller Stop closes future dispatch, not this completed-outcome custody. */
  waitForRecovery(cause: unknown): Promise<void> {
    this.requireCustody();
    if (this.#recoveryWait) return this.#recoveryWait;
    const waiting = this.waitForRecoveryInPhase(cause); this.#recoveryWait = waiting;
    const settled = () => { if (this.#recoveryWait === waiting) this.#recoveryWait = undefined; };
    void waiting.then(settled, settled); return waiting;
  }
  private async waitForRecoveryInPhase(cause: unknown): Promise<void> {
    this.requireCustody();
    if (this.#waiting || this.#preparing || this.#operation) throw this.pending(new Error("Agent recovery retains another active cohort phase."));
    this.#waiting = true;
    const context = this.execution.executor.agentParentContext(this.execution, this), parent = parentActions.get(context);
    try {
      if (!parent) throw new Error("Agent recovery lost its original Controller action.");
      if (this.#parentCheckpoint && !this.#parentCore) {
        const refusal = cause instanceof AgentParentOutputPending && cause.scope === this ? cause.operationError : undefined;
        if (!(refusal instanceof HostMemoryHeadroomRefused)) throw this.pending(cause);
        if (refusal.limit === "allocation") {
          await this.execution.service.waitForCheckpointAgentRamReview(this, () =>
            parent.controller.publishAgentParentRecovery(parent.event, context, "held", "best-work-agent-ram"));
          parent.controller.publishAgentParentRecovery(parent.event, context, "resuming", "best-work-agent-ram");
          return;
        }
        // The parent has no final Core yet. Keep this exact tool frame and
        // original grant; the pending copy must pass a real new admission
        // after the delay. This timer never adds RAM or starts another child.
        this.require();
        parent.controller.publishAgentParentRecovery(parent.event, context, "held");
        const delay = this.#checkpointPressureDelay;
        this.#checkpointPressureDelay = Math.min(2_000, delay * 2);
        await new Promise<void>(resolve => setTimeout(resolve, delay));
        this.require();
        parent.controller.publishAgentParentRecovery(parent.event, context, "resuming");
        return;
      }
      const reviewing = this.execution.service.agentParentOutputReviewBarrier(this);
      if (reviewing) {
        // A completed child can arrive in an already staged review. That
        // actual notification itself permits a same-copy attempt; do not
        // baseline a new denial AFTER it and lose the only wake-up event.
        parent.controller.publishAgentParentRecovery(parent.event, context, "held");
        await reviewing;
        parent.controller.publishAgentParentRecovery(parent.event, context, "resuming");
        return;
      }
      // Fixed pre-producer attach ACK retry; no new Scope/dispatch.
      this.#expectation ??= this.execution.service.bindAgentParentOutput(this, this.parentResult, this.parentCore);
      const cap = this.execution.service.holdAgentParentOutput(this, cause);
      cap.require(); parent.controller.publishAgentParentRecovery(parent.event, context, "held");
      await cap.waitForRecovery(); cap.require();
      if (await cap.continue() !== this.parentResult) throw new Error("Agent recovery replaced its actual parent result.");
      parent.controller.publishAgentParentRecovery(parent.event, context, "resuming");
    } finally { this.#waiting = false; }
  }
  require(): void {
    this.requireCustody();
    if (this.#carry || this.checkpointCarryPending())
      throw this.pending(new Error("Agent copy awaits its actual reviewed admission handoff."));
    if (!this.#parentCheckpoint || this.#parentResult) this.requireParentOriginal();
    this.execution.service.requireAgentParentOutputEnvironment(this.execution, this.environment, this);
  }
  private requireCustody(): void {
    requireAgentParentOutputScope(this);
    if (this.#retired) throw new Error("Agent parent output is retired.");
    this.execution.executor.requireAgentParentOutputCustody(this.execution, this);
  }
  private checkpointCarryPending(): boolean {
    return this.#checkpointCarry !== undefined || this.#checkpointCarryAck !== undefined && this.environment.registry.checkpointAgentRamScopeFenced(this);
  }
  async reserve(body: number, forecast: number, guard?: () => void): Promise<HostReceiveRamLease> {
    this.require(); guard?.();
    const current = () => { this.require(); guard?.(); };
    let lease: HostReceiveRamLease | undefined;
    try {
      lease = await this.environment.registry.reserveHostReceive(this.execution.parentBrainId, this.environment.workerPid,
        bytes(body), bytes(forecast), this.environment.measure, current, this);
      this.#leases.add(lease); current(); return lease;
    } catch (error) {
      // A real reservation can commit then lose its return ACK. Keep ONLY its
      // actual branded owner; an error flag is never allocation authority.
      if (lease) { this.#leases.delete(lease); this.#cleanupOnly.add(lease); }
      const owner = this.environment.registry.agentParentOutputCleanupLease(this, (error as { retirementOwner?: unknown })?.retirementOwner);
      if (owner) this.#cleanupOnly.add(owner);
      throw this.pending(error);
    }
  }
  private carryInventory(registry: SharedResourceRegistry): Readonly<AgentOutputCarryInventory> {
    this.require();
    if (registry !== this.environment.registry || !this.carryQuiescent())
      throw new Error("Agent RAM review requires its exact quiescent retained cohort/parent.");
    for (const child of this.#children.values()) child.requireCarryOriginal();
    const leases = Object.freeze([...this.#leases]); for (const lease of leases) lease.requireHeld();
    return Object.freeze({ scope: this,
      brainId: this.execution.parentBrainId, workerPid: this.environment.workerPid, mainPid: process.pid,
      mainSession: this.environment.mainSession, originEpoch: this.#originEpoch, currentEpoch: this.environment.runtimeEpoch,
      leases, cleanupOnlyLeases: Object.freeze([...this.#cleanupOnly]),
      sources: Object.freeze([...this.#children.values()].flatMap(child => child.observationSource ? [child.observationSource] : [])),
      operationSources: Object.freeze([...(this.#journal?.sources ?? [])]) });
  }
  private carryQuiescent(): boolean {
    return !this.#preparing && !this.#operation && !this.#journal?.active && ![...this.#children.values()].some(child => child.transferring);
  }
  reviewInventory(registry: SharedResourceRegistry, expectation: ChatOutputReceiveExpectation): AgentParentOutputReviewInventory {
    if (expectation !== this.#expectation) throw new Error("Agent RAM review requires its exact quiescent retained cohort/parent.");
    const inventory = Object.freeze({ ...this.carryInventory(registry), parentResult: this.parentResult, parentCore: this.parentCore, expectation });
    this.#carryInventory = inventory; return inventory;
  }
  checkpointReviewInventory(registry: SharedResourceRegistry): CheckpointAgentOutputReviewInventory {
    const inventory = this.carryInventory(registry), checkpoint = this.requireCheckpointCarryOriginal();
    return Object.freeze({ ...inventory, checkpoint, journal: this.#journal, metadata: this.#metadata,
      terminal: this.#terminal, output: this.#output,
      children: Object.freeze([...this.#children.values()].map(child => child.checkpointCarryState())) });
  }
  private requireCheckpointCarryOriginal(): BestWorkDeferredEffect {
    this.requireCustody();
    const checkpoint = this.#parentCheckpoint, context = this.execution.executor.agentParentContext(this.execution, this),
      parent = parentActions.get(context);
    requireAgentParentActionContext(context);
    if (!checkpoint || parent?.mode !== "checkpoint" || parent.checkpoint !== checkpoint ||
        this.#parentResult || this.#parentCore || this.#expectation || this.#adoption || this.#terminalAdoption || this.#stopRetirement ||
        !this.carryQuiescent() || !this.#leases.size && !this.#cleanupOnly.size)
      throw new Error("Checkpoint RAM carry needs its exact quiescent pre-Core scope.");
    // Dispatch permission can already have ended (Stop); retain only the
    // already-issued checkpoint and graph, never grant another Start.
    requireBestWorkDeferredDispatch(checkpoint);
    return checkpoint;
  }
  stageCheckpointEpochCarry(carry: CheckpointAgentRamCarry, inventory: CheckpointAgentOutputReviewInventory): void {
    this.environment.registry.requireCheckpointAgentRamCarryInventory(carry, this, inventory);
    if (this.#checkpointCarry || this.#carry || inventory.checkpoint !== this.requireCheckpointCarryOriginal())
      throw new Error("Checkpoint RAM carry changed its actual scope or prior transition.");
    this.#checkpointCarry = Object.freeze({ carry, inventory });
  }
  validateCheckpointEpochCarry(carry: CheckpointAgentRamCarry, inventory: CheckpointAgentOutputReviewInventory): void {
    if (this.#checkpointCarry?.carry !== carry || this.#checkpointCarry.inventory !== inventory ||
        this.requireCheckpointCarryOriginal() !== inventory.checkpoint || inventory.journal !== this.#journal ||
        inventory.metadata !== this.#metadata || inventory.terminal !== this.#terminal || inventory.output !== this.#output ||
        inventory.children.length !== this.#children.size)
      throw new Error("Checkpoint RAM carry changed its original journal, child cohort or closure.");
    this.validateCarryInventory(inventory);
    let ordinal = 0;
    for (const child of this.#children.values()) {
      const original = inventory.children[ordinal++]!, current = child.checkpointCarryState();
      if (current.some((value, index) => value !== original[index])) throw new Error("Checkpoint RAM carry changed an exact retained child.");
    }
  }
  acceptCheckpointEpochCarry(carry: CheckpointAgentRamCarry): void {
    const row = this.environment.registry.requireCheckpointAgentRamCarryAccepted(carry, this);
    if (!this.#checkpointCarry && this.#checkpointCarryAck?.carry.deref() === carry && this.#checkpointCarryAck.disposition === "accepted" &&
        this.environment.runtimeEpoch === row.epoch) return;
    if (this.#checkpointCarry?.carry !== carry) throw new Error("Checkpoint RAM accept has another actual staged scope.");
    this.#environment = Object.freeze({ ...this.#environment, runtimeEpoch: row.epoch });
    this.#checkpointCarryAck = Object.freeze({ carry: new WeakRef(carry), disposition: "accepted" });
    this.#checkpointCarry = undefined;
  }
  cancelCheckpointEpochCarry(carry: CheckpointAgentRamCarry): void {
    this.environment.registry.requireCheckpointAgentRamCarryCancelled(carry, this);
    if (!this.#checkpointCarry && this.#checkpointCarryAck?.carry.deref() === carry && this.#checkpointCarryAck.disposition === "cancelled") return;
    if (this.#checkpointCarry?.carry !== carry) throw new Error("Checkpoint RAM cancellation has another actual staged scope.");
    this.#checkpointCarryAck = Object.freeze({ carry: new WeakRef(carry), disposition: "cancelled" });
    this.#checkpointCarry = undefined;
  }
  requireCleanupOnlyLeaseForRegistry(registry: SharedResourceRegistry, lease: HostReceiveRamLease): void {
    requireAgentParentOutputScope(this);
    if (registry !== this.#environment.registry || !this.#cleanupOnly.has(lease))
      throw new Error("Agent cleanup lease has another actual registry/private phase.");
  }
  stageEpochCarry(carry: AgentParentOutputEpochCarry): void {
    if (!this.#expectation) throw new Error("Agent RAM carry has no bound parent expectation.");
    requireAgentParentOutputEpochCarry(carry, this, this.#expectation);
    if (this.#carry && this.#carry !== carry || carry.registry !== this.environment.registry || carry.inventory !== this.#carryInventory)
      throw new Error("Agent RAM carry changed its exact staged inventory.");
    this.#carry = carry; this.validateEpochCarry(carry);
  }
  validateEpochCarry(carry: AgentParentOutputEpochCarry): void {
    this.requireCustody();
    this.requireParentOriginal();
    const inventory = this.#carryInventory;
    if (!inventory || !this.#expectation) throw new Error("Agent RAM carry lost its original inventory.");
    requireAgentParentOutputEpochCarry(carry, this, this.#expectation);
    if (this.#carry !== carry || inventory.parentResult !== this.#parentResult || inventory.parentCore !== this.#parentCore)
      throw new Error("Agent RAM carry changed its original parent/Core.");
    this.validateCarryInventory(inventory);
  }
  private validateCarryInventory(inventory: AgentOutputCarryInventory): void {
    if (inventory.currentEpoch !== this.environment.runtimeEpoch || this.#leases.size !== inventory.leases.length ||
        inventory.leases.some(lease => !this.#leases.has(lease)) || this.#cleanupOnly.size !== inventory.cleanupOnlyLeases.length ||
        inventory.cleanupOnlyLeases.some(lease => !this.#cleanupOnly.has(lease))) throw new Error("Agent RAM carry changed its original held graph/window closure.");
    for (const lease of inventory.leases) lease.requireHeld();
    let index = 0;
    for (const child of this.#children.values()) {
      child.requireCarryOriginal();
      if (child.observationSource && inventory.sources[index++] !== child.observationSource)
        throw new Error("Agent RAM carry changed an original source identity.");
    }
    if (index !== inventory.sources.length) throw new Error("Agent RAM carry lost an original source.");
    const operations = this.#journal?.sources ?? [];
    if (this.#journal?.active || operations.length !== inventory.operationSources.length ||
        operations.some((source, ordinal) => inventory.operationSources[ordinal] !== source))
      throw new Error("Agent RAM carry changed an original operation journal source.");
  }
  acceptEpochCarry(carry: AgentParentOutputEpochCarry): void {
    if (this.#acceptedCarry === carry) return;
    if (!this.#expectation || this.#carry !== carry) throw new Error("Agent RAM accept has another staged transition.");
    requireAgentParentOutputEpochCarry(carry, this, this.#expectation);
    const row = carry.acceptedSelection(this.environment.registry, this, this.#expectation);
    if (row.owner !== this.execution.parentBrainId || row.pid !== process.pid || row.session !== this.environment.mainSession)
      throw new Error("Agent RAM accept has another actual selected parent row.");
    const environment = Object.freeze({ ...this.environment, runtimeEpoch: row.epoch });
    this.#environment = environment; this.#acceptedCarry = carry; this.#carry = undefined; this.#carryInventory = undefined;
  }
  cancelEpochCarry(carry: AgentParentOutputEpochCarry): void {
    if (!this.#expectation || this.#carry !== carry) throw new Error("Agent RAM cancellation has another original transition.");
    carry.requireCancelled(this.environment.registry, this, this.#expectation);
    this.#carry = undefined; this.#carryInventory = undefined;
  }
  async child(lease: AgentForkLease, jobId: string, ordinal: number, turnId: string): Promise<AgentChildOutput> {
    this.require();
    this.execution.executor.requireAgentParentForkLease(this.execution, lease);
    const plan = this.execution.executor.agentOperationPlan(this.execution, this);
    if (jobId !== plan.jobId) throw new Error("Agent output changed its frozen original job identity.");
    if (!Number.isSafeInteger(ordinal) || ordinal < 0 || ordinal >= plan.workers)
      throw new Error("Agent output exceeded its frozen requested worker ordinal.");
    if (lease.rootBrainId !== plan.rootBrainId) throw new Error("Agent output changed its frozen original family.");
    if (this.#terminal || this.#adoption || this.#children.has(ordinal) || !Number.isSafeInteger(ordinal) || ordinal < 0 ||
        !/^[a-f0-9-]{36}$/.test(jobId) || !/^[a-f0-9-]{36}$/.test(turnId) || this.#rootBrainId && this.#rootBrainId !== lease.rootBrainId)
      throw new Error("Agent output changed its exact job, ordinal, family or turn.");
    await this.reserve(0, CHILD_METADATA_BYTES);
    this.require(); this.execution.executor.requireAgentParentForkLease(this.execution, lease);
    this.execution.executor.requireAgentOperationPlan(this.execution, this, plan);
    const child = new AgentChildOutput(issue, this, lease, jobId, ordinal, turnId);
    this.#rootBrainId ??= lease.rootBrainId; this.#children.set(ordinal, child); return child;
  }
  async prepareOperationJournal(): Promise<void> {
    this.require();
    this.#journal ??= AgentOperationJournal.issue(this);
    await this.#journal.prepare();
  }
  requireOperationJournal(journal: AgentOperationJournal): void {
    this.requireCustody();
    if (this.#journal !== journal) throw new Error("Agent operation changed its privately retained journal.");
  }
  requireOperationWindow(window: Buffer): void {
    this.requireCustody();
    if (!this.#journal) throw new Error("Agent operation has no actual journal owner.");
    this.#journal.requireWindow(window);
  }
  requireOperationSource(source: AgentParentOperationSource): void {
    this.requireCustody();
    if (!this.#journal) throw new Error("Agent operation source has no actual journal owner.");
    this.#journal.requireSource(source);
  }
  async recordOperationDispatch(child: AgentChildOutput): Promise<void> {
    this.requireChild(child);
    if (!this.#journal) throw new Error("Agent dispatch has no durable request journal.");
    await this.#journal.dispatch(child);
  }
  async recordOperationPacket(child: AgentChildOutput): Promise<void> {
    this.requireChild(child);
    if (!this.#journal) throw new Error("Agent packet has no durable request journal.");
    await this.#journal.packet(child);
  }
  requireChild(child: AgentChildOutput): void {
    this.require();
    this.requireChildCustody(child);
  }
  requireChildCustody(child: AgentChildOutput): void {
    this.requireCustody();
    if (!children.has(child) || child.scope !== this || this.#children.get(child.ordinal) !== child)
      throw new Error("Agent output has another actual child/slot.");
  }
  async endScratch(lease: HostReceiveRamLease): Promise<void> {
    if (!scopes.has(this)) throw new Error("Agent scratch has another actual parent issuer.");
    if (this.#endedScratch.has(lease)) return;
    if (this.checkpointCarryPending()) throw this.pending(new Error("Agent scratch awaits its reviewed admission handoff."));
    if (!this.#leases.has(lease) || this.#adoption) throw new Error("Agent scratch has another actual parent phase.");
    await lease.endAllocationPhase(); this.#endedScratch.add(lease); this.#leases.delete(lease);
  }
  async prepareTerminal(output: unknown): Promise<unknown> {
    this.require();
    if (this.#terminal || this.#adoption || this.#output !== undefined) throw new Error("Agent terminal output already has another exact publication.");
    for (const child of this.#children.values()) child.requireTransferredOrUnstarted();
    for (const lease of this.#cleanupOnly) { await lease.endAllocationPhase(); this.#cleanupOnly.delete(lease); }
    await this.reserve(0, graphForecast(output));
    this.require();
    this.#output = immutable(output); return this.#output;
  }
  terminal(result: ToolExecutionResult): void {
    this.require();
    if (this.#terminal && this.#terminal !== result || result.id !== this.execution.executionId || result.toolId !== "agent.fork" ||
        result.action !== "start" || !result.dispatchStarted || !["complete", "failed"].includes(result.state) || result.output !== this.#output)
      throw new Error("Agent output needs the actual completed parent tool execution.");
    for (const child of this.#children.values()) child.requireTransferredOrUnstarted();
    this.#terminal = result;
  }
  requireTerminal(result: ToolExecutionResult, output: unknown): void {
    this.require();
    if (result !== this.#terminal || output !== this.#output || result.output !== output) throw new Error("Agent evidence changed the exact parent terminal graph.");
    for (const child of this.#children.values()) child.requireTransferredOrUnstarted();
  }
  /** Called at real controller evidence/observation boundaries, never by a
   * `delivered` field. Charges remain held; these checks grant no release. */
  requireEvidence(event: ActionEvent, output: unknown): void {
    if (event.brainId !== this.execution.parentBrainId || event.id !== this.execution.parentActionEventId || !event.execution)
      throw new Error("Agent evidence has another actual parent action.");
    this.requireTerminal(event.execution, output);
  }
  /** The Controller still owns this exact event before the final presentation
   * makes a detached snapshot. Do not mutate the original reply to prove it. */
  retainTerminalAdoption(core: MainChatResultCustody, result: ChatResult, event: ActionEvent): void {
    this.requireCustody();
    const context = this.execution.executor.agentParentContext(this.execution, this);
    if (parentActions.get(context)?.event !== event || event.chatTurnId !== this.execution.parentTurnId ||
        this.#parentCore && core !== this.#parentCore || chatOutputCustodyFor(result) !== core || this.#terminalAdoption &&
        (this.#terminalAdoption.result !== result || this.#terminalAdoption.event !== event))
      throw new Error("Agent adoption needs its exact original Controller event and parent Core.");
    core.requireResult(result);
    this.requireEvidence(event, event.execution?.output);
    if (this.#parentCheckpoint && !this.#expectation) {
      this.attachCommittedParent(result, core);
      this.requireEvidence(event, event.execution?.output);
    }
    this.#terminalAdoption ??= Object.freeze({ result, event });
  }
  requireAdoption(core: MainChatResultCustody, result: ChatResult): void {
    requireAgentParentOutputScope(this);
    if (this.#retired) {
      if (this.#retiredCore?.deref() === core && this.#retiredResult?.deref() === result) return;
      throw new Error("Retired agent output cannot attach to a new parent result.");
    }
    if (this.#adoptedCore) {
      if (this.#adoptedCore !== core || this.#adoptedResult !== result) throw new Error("Agent output already belongs to another actual Core/result.");
      core.requireAgentParentOutputRegistration(this, result); return;
    }
    this.require();
    const retained = this.#terminalAdoption, terminal = this.#terminal, output = this.#output;
    if (!terminal || retained?.result !== result || core !== this.#parentCore || chatOutputCustodyFor(result) !== core ||
        result.brain.id !== this.execution.parentBrainId || core.delivery().turnId !== this.execution.parentTurnId ||
        retained.event.execution !== terminal || terminal.output !== output)
      throw new Error("Agent output is not retained by its original parent's actual terminal action graph.");
    this.requireEvidence(retained.event, output);
    // These are the SAME existing parent rows, not a new child read grant.
    // Their admission callback deliberately fenced the original child source,
    // which has already retired after exact parent publication.
    for (const lease of this.#adoption?.leases ?? this.#leases) lease.requireHeld();
  }
  adoption(core: MainChatResultCustody, result: ChatResult): AgentParentOutputAdoption {
    this.requireAdoption(core, result);
    if (this.#retired) throw new Error("Retired agent output has no new parent adoption tuple.");
    this.#adoption ??= Object.freeze({ brainId: this.execution.parentBrainId, parentTurnId: this.execution.parentTurnId,
      parentWorkerPid: this.environment.workerPid, parentRuntimeEpoch: this.environment.runtimeEpoch, registry: this.environment.registry,
      leases: Object.freeze([...this.#leases]) });
    return this.#adoption;
  }
  /** Fixed pointer/fate publication after Core retained all existing tokens. */
  markAdopted(core: MainChatResultCustody, result: ChatResult): void {
    requireAgentParentOutputScope(this);
    if (this.#retired) {
      if (this.#retiredCore?.deref() === core && this.#retiredResult?.deref() === result) return;
      throw new Error("Retired agent adoption has another actual identity.");
    }
    if (this.#adoptedCore && (this.#adoptedCore !== core || this.#adoptedResult !== result)) throw new Error("Agent adoption cannot change its actual Core/result.");
    core.requireAgentParentOutputRegistration(this, result);
    this.#adoptedCore = core; this.#adoptedResult = result;
    this.#terminalAdoption = undefined;
  }
  async retireAdopted(core: MainChatResultCustody): Promise<void> {
    requireAgentParentOutputScope(this);
    if (this.#retired) {
      if (this.#retiredCore?.deref() === core) return;
      throw new Error("Agent retirement has another actual Core.");
    }
    if (this.#adoptedCore !== core || !this.#adoptedResult) throw new Error("Agent output has not actually transferred to this Core.");
    core.requireAgentParentOutputRetirement(this);
    // No source/epoch/quota checks after the real tokens have ended.
    this.#retiredCore = new WeakRef(core); this.#retiredResult = new WeakRef(this.#adoptedResult);
    await this.#journal?.retire(); this.#journal = undefined;
    this.execution.service.retireAgentParentOutputBinding(this);
    this.execution.executor.retireAgentParentOutput(this.execution, this);
    this.#children.clear(); this.#leases.clear(); this.#terminal = undefined; this.#output = undefined;
    // Ended leases retain their original read/copy callbacks, which can close
    // over child graphs. Core owns its tuple until its own map deletion; this
    // retired scope keeps only weak ACK identities, not another copy grant.
    this.#adoption = undefined; this.#metadata = undefined;
    this.#parentResult = undefined; this.#parentCore = undefined; this.#expectation = undefined;
    this.#parentSeal = undefined;
    this.#parentCheckpoint = undefined;
    this.#acceptedCarry = undefined; this.#carry = undefined; this.#carryInventory = undefined;
    this.#checkpointCarryAck = undefined;
    this.#adoptedCore = undefined; this.#adoptedResult = undefined; this.#retired = true;
  }
  /** Native Stop acknowledgement + a sealed original effect replace the
   * final Core only for retirement. No result or neural resume is minted. */
  retireStoppedCheckpointOutput(): Promise<void> {
    if (this.#stopRetired) return Promise.resolve();
    if (this.#stopRetirement) return this.#stopRetirement;
    this.requireCustody();
    const retire = (async () => {
      const { event, result } = this.execution.service.requireStoppedAgentCheckpointOutput(this);
      const context = this.execution.executor.agentParentContext(this.execution, this);
      if (!this.#parentCheckpoint || this.#parentCore || this.#expectation || this.#adoption || this.#carry || this.checkpointCarryPending() ||
          this.#preparing || this.#waiting || this.#operation || this.#journal?.active ||
          parentActions.get(context)?.event !== event || this.#terminal !== result || result.output !== this.#output)
        throw new Error("Stopped checkpoint cannot retire an unsettled agent operation or replace another output owner.");
      for (const child of this.#children.values()) child.requireTransferredOrUnstarted();
      await this.execution.executor.closeStoppedAgentCheckpointLeases(this.execution, this);
      await this.#journal?.retire(); this.#journal = undefined;
      for (const lease of this.#cleanupOnly) { await lease.endAllocationPhase(); this.#cleanupOnly.delete(lease); }
      for (const lease of this.#leases) { await lease.endAllocationPhase(); this.#leases.delete(lease); }
      this.execution.service.requireStoppedAgentCheckpointOutput(this);
      // The actual terminal body is in the sealed evidence, not in another
      // uncharged IPC payload or in a fake committed parent reply.
      const { output: _output, ...summary } = result;
      this.execution.executor.retireAgentParentOutput(this.execution, this);
      event.execution = summary;
      event.statusLabel = "Stopped · original agent result retained";
      retiredStoppedActions.add(event);
      this.#terminal = undefined; this.#output = undefined; this.#metadata = undefined;
      this.#children.clear(); this.#parentCheckpoint = undefined;
      this.#checkpointCarryAck = undefined;
      this.#retired = this.#stopRetired = true;
    })();
    this.#stopRetirement = retire;
    const settled = () => { if (this.#stopRetirement === retire) this.#stopRetirement = undefined; };
    void retire.then(settled, settled);
    return retire;
  }
  /** Copy/cleanup-only retry; never creates a fork, calls a runner or resumes
   * inference. The actual caller still owns any unfinished outer operation. */
  async retryPendingChildren(): Promise<void> {
    this.requireCustody();
    if (this.#operation || this.#preparing || this.#adoption || this.checkpointCarryPending())
      throw this.pending(new Error("Agent output retains another active phase."));
    this.#operation = true;
    try { for (const child of this.#children.values()) if (child.hasResult) await child.transfer(); }
    catch (error) { throw this.pending(error); }
    finally { this.#operation = false; }
  }
}

/** Actual fork lease + child Core are registered before the runner returns. */
export class AgentChildOutput {
  #brainId?: string; #result?: ChatResult; #participant?: NonDesktopChatOutputParticipant;
  #projection?: Readonly<Record<string, unknown>>; #source?: AgentParentObservationSource;
  #storage?: AgentParentObservationStorageLease; #graphLease?: HostReceiveRamLease; #scratchLease?: HostReceiveRamLease;
  #scratch?: Buffer; #transferring = false; #published = false; #backingClosed = false;
  #participantClosed = false; #scratchClosed = false; #released = false; #transferred = false; #retainedFailure?: unknown;
  #packetRecorded = false; #delivery?: Readonly<ChatOutputDelivery>;
  #sourcePreparation?: Promise<void>;
  #forkPreparing: boolean; #binding = false; #running?: object;
  constructor(key: object, readonly scope: AgentParentOutputScope, readonly lease: AgentForkLease,
    readonly jobId: string, readonly ordinal: number, readonly turnId: string) {
    if (key !== issue || !scopes.has(scope)) throw new Error("Agent child output has no actual authorized parent issuer.");
    this.#forkPreparing = scope.parentCheckpoint !== undefined;
    children.add(this);
    for (const key of ["scope", "lease", "jobId", "ordinal", "turnId"]) Object.defineProperty(this, key, { writable: false, configurable: false });
  }
  get brainId(): string { if (!this.#brainId) throw new Error("Agent child has no acknowledged fork identity."); return this.#brainId; }
  get hasResult(): boolean { return this.#result !== undefined; }
  get transferred(): boolean { return this.#transferred; }
  get transferring(): boolean { return this.#transferring; }
  requireCarryOriginal(): void {
    this.scope.requireChildCustody(this);
    if (this.#transferring || this.#retainedFailure) throw new Error("Agent carry requires an unchanged quiescent original child.");
    if (!this.#published && this.#participant) this.#participant.requireSourceIntegrity();
    if (this.#published && (!this.#projection || !Object.isFrozen(this.#projection) || !this.#source || !this.#storage))
      throw new Error("Agent carry lost its immutable published projection.");
  }
  checkpointCarryState(): readonly unknown[] {
    this.requireCarryOriginal();
    if (this.#forkPreparing || this.#binding || this.#running)
      throw new Error("Checkpoint RAM carry awaits the original child's quiescent fork/runner/binding.");
    return Object.freeze([this, this.lease, this.#brainId, this.#result, this.#participant, this.#projection, this.#source, this.#storage,
      this.#graphLease, this.#scratchLease, this.#scratch, this.#published, this.#backingClosed, this.#participantClosed,
      this.#scratchClosed, this.#released, this.#transferred, this.#packetRecorded, this.#delivery, this.#sourcePreparation]);
  }
  async bindChild(brainId: string): Promise<void> {
    this.scope.requireChild(this);
    if (this.#binding || this.#brainId || !brainId || brainId === this.scope.execution.parentBrainId || brainId === this.lease.rootBrainId)
      throw new Error("Agent output cannot change its actual bound child.");
    this.#binding = true;
    try { await this.lease.bindChild(brainId); this.#brainId = brainId; }
    finally { this.#binding = false; }
  }
  finishCheckpointForkPreparation(): void {
    if (!this.#forkPreparing) return;
    this.scope.requireChildCustody(this);
    if (this.#binding) throw new Error("The original checkpoint fork has not acknowledged its binding.");
    this.#forkPreparing = false;
  }
  requireRunner(brainId: string, turnId: string): void {
    this.scope.requireChild(this);
    if (brainId !== this.#brainId || turnId !== this.turnId || this.#result || this.#released)
      throw new Error("Agent runner has another exact fork/turn or already completed outcome.");
  }
  async prepareDispatch(): Promise<void> {
    this.requireRunner(this.brainId, this.turnId);
    await this.scope.recordOperationDispatch(this);
    await this.scope.execution.executor.requireAgentOperationDispatch(this.scope.execution, this.scope);
    this.requireRunner(this.brainId, this.turnId);
  }
  beginRunner(brainId: string, turnId: string): () => void {
    this.requireRunner(brainId, turnId);
    if (this.#running) throw new Error("Agent child already has its exact running frame.");
    const frame = {}; this.#running = frame;
    return () => { if (this.#running === frame) this.#running = undefined; };
  }
  retainResult(result: ChatResult): AgentChildOutput {
    if (!children.has(this)) throw new Error("Agent child result has no actual issued owner.");
    if (this.#result && this.#result !== result || this.#released) throw new Error("Agent child cannot replace its actual completed result.");
    // Retain the original before any validation/registration may throw.
    this.#result = result;
    try {
      // Completed child ownership is independent of the parent's transient
      // review fence/epoch. Retain before any parent admission can refuse.
      this.scope.requireChildCustody(this);
      const core = chatOutputCustodyFor(result);
      if (!core || result.brain.id !== this.brainId || core.delivery().turnId !== this.turnId)
        throw new Error("Agent result needs its actual child Core and exact turn.");
      this.#delivery ??= Object.freeze({ ...core.delivery() });
      this.#participant ??= NonDesktopChatOutputParticipant.internal(result);
      if (!this.#participant) throw new Error("Agent result has no actual non-desktop child participant.");
      // prepare captures its original full-graph guard synchronously BEFORE
      // its first child-owned quota await. A late result arriving in a parent
      // review therefore cannot be freshly baselined after that callback.
      this.#sourcePreparation ??= this.#participant.prepare(result);
      void this.#sourcePreparation.catch(() => undefined);
      return this;
    } catch (error) { this.#retainedFailure = error; throw this.scope.pending(error); }
  }
  private originalProjection(): Readonly<Record<string, unknown>> {
    const result = this.#result;
    if (!result) throw new Error("Agent output has no actual completed result.");
    return { state: "complete", response: result.brainMessage.content, traceId: result.trace.id,
      humanMessageId: result.humanMessage.id, brainMessageId: result.brainMessage.id,
      ...(result.generationEnd ? { generationEnd: result.generationEnd } : {}), actionEvents: result.actionEvents ?? [] };
  }
  requireSource(): void {
    this.scope.requireChild(this);
    if (!this.#result || !this.#participant || this.#retainedFailure || this.#released) throw new Error("Agent original result has not reached a valid retained copy phase.");
    if (!this.#participantClosed) this.#participant.requireSourceIntegrity();
    this.#graphLease?.requireHeld();
  }
  sourceBinding(): Omit<AgentParentObservationBinding, "bytes" | "sha256" | "relativePath"> {
    this.requireSource();
    const parent = this.scope.execution, env = this.scope.environment;
    return { format: "omni-agent-parent-observation-source", version: 1, parentBrainId: parent.parentBrainId,
      parentDirectory: env.parentDirectory, parentWorkerPid: env.workerPid, parentRuntimeEpoch: this.scope.originEpoch,
      mainPid: process.pid, mainSession: env.mainSession, parentExecutionId: parent.executionId,
      parentRequestId: parent.requestId, parentTurnId: parent.parentTurnId, parentActionEventId: parent.parentActionEventId,
      parentNativeActionId: parent.parentNativeActionId, rootBrainId: this.lease.rootBrainId, jobId: this.jobId,
      ordinal: this.ordinal, childBrainId: this.brainId, childTurnId: this.turnId, childLeaseId: this.lease.id };
  }
  requireObservationProjection(projection: Readonly<Record<string, unknown>>, buffer: Buffer): void {
    this.requireSource();
    if (projection !== this.#projection || buffer !== this.#scratch || !this.#graphLease || !this.#scratchLease)
      throw new Error("Agent observation cannot replace its actual admitted projection/window.");
    this.#graphLease.requireHeld(); this.#scratchLease.requireHeld();
  }
  async transfer(): Promise<Readonly<Record<string, unknown>>> {
    if (this.#published) this.scope.requireChildCustody(this);
    else this.scope.requireChild(this);
    if (this.#transferred) { this.requireTransferredOrUnstarted(); return this.#projection!; }
    if (this.#transferring) throw this.scope.pending(new Error("Agent output retains its exact active transfer."));
    this.#transferring = true;
    try {
      if (!this.#published) {
      this.requireSource();
      // The child's real participant protects all original fields across the
      // FIRST parent allocation callback, before a snapshot can be trusted.
      const preparation = this.#sourcePreparation ?? this.#participant!.prepare(this.#result!);
      try { await preparation; } finally { if (this.#sourcePreparation === preparation) this.#sourcePreparation = undefined; }
      this.requireSource();
      const original = this.originalProjection();
      if (!this.#scratchLease) {
        this.#scratchLease = await this.scope.reserve(CHUNK_BYTES, CHUNK_BYTES * 4, () => this.requireSource());
        this.#scratch = Buffer.allocUnsafeSlow(CHUNK_BYTES); this.#scratchLease.bindBacking(this.#scratch);
      }
      // A close ACK may be lost after Core ended its own original leases.
      // Parent custody must also cover the retained complete result/participant
      // until that exact cleanup owner can release all original references.
      const forecast = bytes(graphForecast(original) + graphForecast(this.#result)); this.requireSource();
      this.#graphLease ??= await this.scope.reserve(0, forecast, () => this.requireSource());
      this.requireSource();
      this.#projection ??= immutable(original) as Readonly<Record<string, unknown>>;
      this.#source ??= AgentParentObservationSource.issue(this, this.#projection, this.#scratch!);
      this.#storage ??= await this.scope.environment.registry.reserveAgentParentObservationStorage(this.#source);
      if (!this.#published) { await this.#storage.publish(); this.#storage.requirePublished(this.#source); this.#published = true; }
      }
      const projection = this.#projection;
      if (!this.#source || !this.#storage || !projection) throw new Error("Agent cleanup lost its exact published parent backing/projection.");
      if (!this.#backingClosed) { await this.#storage.releaseOpenBacking(); this.#backingClosed = true; }
      this.#storage.requireClosedPublication(this.#source);
      if (!this.#packetRecorded) { await this.scope.recordOperationPacket(this); this.#packetRecorded = true; }
      // At this point the parent has BOTH the full RAM graph and exact durable
      // backing. Only now may the child result and wave slot retire.
      if (!this.#participantClosed) { await this.#participant!.close(); this.#participantClosed = true; }
      if (!this.#scratchClosed) { await this.scope.endScratch(this.#scratchLease!); this.#scratchClosed = true; this.#scratch = undefined; }
      if (!this.#released) { await this.lease.release({ closeChild: true }); this.#released = true; }
      this.#source.retireReadBacking(); this.#result = undefined; this.#participant = undefined;
      this.#transferred = true;
      return projection;
    } catch (error) {
      const storage = (error as { storageOwner?: unknown })?.storageOwner;
      if (storage && this.#source) {
        try { requireAgentParentObservationStorageLease(storage, this.#source); this.#storage = storage; }
        catch { /* An error field is not a privately issued storage owner. */ }
      }
      throw this.scope.pending(error);
    } finally { this.#transferring = false; }
  }
  requireTransferredOrUnstarted(): void {
    if (!children.has(this)) throw new Error("Agent child output has no actual issuer.");
    if (this.#result && !this.#transferred || this.#retainedFailure) throw this.scope.pending(this.#retainedFailure ?? new Error("Agent child remains retained before parent transfer."));
    if (this.#transferred) {
      if (!this.#source || !this.#storage || !this.#projection || !this.#participantClosed || !this.#scratchClosed || !this.#backingClosed)
        throw new Error("Agent child release is missing its exact transferred publication.");
      this.#storage.requireClosedPublication(this.#source);
    }
  }
  get observationSource(): AgentParentObservationSource | undefined { return this.#source; }
  operationPacketReference(journal: AgentOperationJournal): { packet: AgentOperationFileReference; delivery: Readonly<ChatOutputDelivery> } {
    this.scope.requireOperationJournal(journal); this.scope.requireChild(this);
    if (!this.#source || !this.#storage || !this.#published || !this.#backingClosed || !this.#delivery)
      throw new Error("Agent operation packet requires the actual closed immutable child publication.");
    this.#storage.requireClosedPublication(this.#source);
    const binding = this.#source.binding(this.scope.environment.registry);
    return { packet: Object.freeze({ path: binding.relativePath, bytes: binding.bytes, sha256: binding.sha256 }), delivery: this.#delivery };
  }
}

/** Privately bound immutable graph source. A JSON row/path cannot issue one. */
export class AgentParentObservationSource {
  readonly registry: SharedResourceRegistry;
  #binding: AgentParentObservationBinding; #root: unknown; #buffer?: Buffer;
  #reader?: AgentParentObservationReadScope;
  private constructor(key: object, readonly child: AgentChildOutput, projection: Readonly<Record<string, unknown>>, buffer: Buffer) {
    if (key !== issue || !children.has(child) || !Object.isFrozen(projection) || buffer.length !== CHUNK_BYTES)
      throw new Error("Agent observation has no actual parent-owned immutable source.");
    child.requireObservationProjection(projection, buffer);
    this.registry = child.scope.environment.registry;
    const binding = child.sourceBinding();
    this.#root = Object.freeze({ format: "omni-agent-parent-observation", version: 1, source: Object.freeze(binding), projection });
    this.#buffer = buffer;
    const hash = createHash("sha256"); let size = 0;
    for (const token of tokens(this.#root)) { const used = this.#buffer.write(token, 0, "utf8"); size = bytes(size + used); hash.update(this.#buffer.subarray(0, used)); }
    size = bytes(size + 1); hash.update("\n");
    const sha256 = hash.digest("hex");
    this.#binding = Object.freeze({ ...binding, bytes: size, sha256,
      relativePath: `agent-observations/${binding.parentExecutionId}/${binding.ordinal}-${sha256}.jsonl` });
    sources.add(this);
    Object.defineProperties(this, { registry: { writable: false, configurable: false }, child: { writable: false, configurable: false } });
  }
  static issue(child: AgentChildOutput, projection: Readonly<Record<string, unknown>>, buffer: Buffer): AgentParentObservationSource {
    child.requireSource(); return new AgentParentObservationSource(issue, child, projection, buffer);
  }
  require(registry: SharedResourceRegistry = this.registry): void {
    requireAgentParentObservationSource(this, registry); this.child.scope.requireChild(this.child);
  }
  requireAdmissionOwner(registry: SharedResourceRegistry): void { this.require(registry); }
  binding(registry: SharedResourceRegistry): AgentParentObservationBinding { this.require(registry); return this.#binding; }
  openRead(registry: SharedResourceRegistry): AgentParentObservationReadScope {
    this.require(registry); this.child.requireSource();
    if (this.#reader || !this.#buffer) throw new Error("Agent observation read is already borrowed or its backing retired.");
    const reader = new AgentParentObservationReadScope(issue, this, this.#root, this.#buffer, this.#binding);
    this.#reader = reader; return reader;
  }
  requireRead(reader: AgentParentObservationReadScope): void {
    this.require(); this.child.requireSource();
    if (this.#reader !== reader || !reads.has(reader) || !this.#buffer) throw new Error("Agent observation has another actual read window.");
  }
  closeRead(reader: AgentParentObservationReadScope): void {
    if (!sources.has(this) || this.#reader !== reader) throw new Error("Agent observation read cleanup has another owner.");
    this.#reader = undefined;
  }
  retireReadBacking(): void {
    if (!sources.has(this) || this.#reader) throw new Error("Agent observation still owns a live read borrow.");
    this.#buffer = undefined;
  }
}
export class AgentParentObservationReadScope {
  #closed = false; #iterating = false;
  readonly bytes: number; readonly sha256: string;
  constructor(key: object, readonly source: AgentParentObservationSource, private readonly root: unknown,
    private readonly buffer: Buffer, binding: AgentParentObservationBinding) {
    if (key !== issue || !sources.has(source)) throw new Error("Agent read has no actual source issuer.");
    this.bytes = binding.bytes; this.sha256 = binding.sha256; reads.add(this);
    for (const key of ["source", "bytes", "sha256"]) Object.defineProperty(this, key, { writable: false, configurable: false });
  }
  require(): void {
    if (!reads.has(this) || this.#closed) throw new Error("Agent observation read window ended.");
    this.source.requireRead(this);
  }
  async *chunks(): AsyncGenerator<Uint8Array> {
    this.require(); if (this.#iterating) throw new Error("Agent observation has one exact bounded reader.");
    this.#iterating = true;
    try {
      for (const token of tokens(this.root)) {
        this.require(); const used = this.buffer.write(token, 0, "utf8");
        if (!used || used > CHUNK_BYTES || used !== Buffer.byteLength(token)) throw new Error("Agent source token exceeded its admitted window.");
        yield this.buffer.subarray(0, used); this.require();
      }
      this.buffer[0] = 10; yield this.buffer.subarray(0, 1); this.require();
    } finally { this.#iterating = false; }
  }
  close(): void {
    if (!reads.has(this)) throw new Error("Agent read cleanup has another issuer.");
    if (this.#closed) return;
    if (this.#iterating) throw new Error("Agent read must unwind its iterator before cleanup.");
    this.source.closeRead(this); this.#closed = true;
  }
}
