import { createHash } from "node:crypto";
import type { BrainConfig, ChatMessage, ChatResult } from "../shared/types";
import type { NativeAgentMessageReceipt } from "../shared/nativeAgents";
import { AgentForkCapacityError, type AgentForkLease } from "./agentForkService";
import type { AgentChatRunnerContext, AgentChildRunResult } from "./toolExecutor";

export interface NativeAgentMessageReferences { childId: string; turnId: string; messageId: string }
export interface NativeAgentMessageRunnerOptions {
  acquire(parentId: string, signal: AbortSignal): Promise<AgentForkLease>;
  run(childId: string, text: string, signal: AbortSignal, turnId: string, context?: AgentChatRunnerContext): Promise<AgentChildRunResult>;
  readConfig(parentId: string): Promise<Pick<BrainConfig, "bestWorkEnabled" | "bestWorkExplorationBranches">>;
  /** Main's persisted family relation, not a model-supplied root. */
  rootFor(parentId: string): string | Promise<string>;
  /** Production wraps consumeInternalChatOutput('native-agent-message', ...).
   * Only these closed scalar references may leave actual Core custody. */
  consume(result: ChatResult, references: (actual: ChatResult) => Promise<NativeAgentMessageReferences>): Promise<NativeAgentMessageReferences>;
  /** Fresh admitted ledger read AFTER Core consumption/close is acknowledged. */
  readMessage(childId: string, messageId: string): Promise<ChatMessage | undefined>;
}
interface Attempt {
  parentId: string;
  childId: string;
  requestId: string;
  textSha256: string;
  running: boolean;
  dispatched: boolean;
  released: boolean;
  lease?: AgentForkLease;
  actual?: ChatResult;
  references?: NativeAgentMessageReferences;
  receipt?: NativeAgentMessageReceipt;
  failedReply?: Error;
  parked?: Error;
  unexpectedResult?: boolean;
  failure?: unknown;
  operation?: Promise<NativeAgentMessageReceipt>;
  cleanup?: Promise<NativeAgentMessageReceipt | undefined>;
}
const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const admissionPendingIssuance = {};
function identity(value: unknown, label: string): string {
  if (typeof value !== "string" || !ID.test(value)) throw new Error(`Native-agent ${label} needs an exact saved identity.`);
  return value;
}
function sameReferences(left: NativeAgentMessageReferences, right: NativeAgentMessageReferences): boolean {
  return left.childId === right.childId && left.turnId === right.turnId && left.messageId === right.messageId;
}
/** Main-only evidence that capacity refused before a lease or native dispatch.
 * An ordinary failure, cancellation or parked child cannot issue this marker. */
export class NativeAgentAdmissionPending extends Error {
  readonly status: AgentForkCapacityError["status"];
  constructor(key: object, readonly parentId: string, readonly childId: string, readonly requestId: string, cause: AgentForkCapacityError) {
    if (key !== admissionPendingIssuance || !(cause instanceof AgentForkCapacityError)) throw new Error("Native-agent admission pending requires its actual pre-effect capacity refusal.");
    super(cause.message, { cause }); this.name = "NativeAgentAdmissionPending"; this.status = cause.status;
  }
}
export class NativeAgentMessageCleanupPending extends Error {
  constructor(readonly parentId: string, readonly childId: string, readonly requestId: string, cause: unknown) {
    super("Native-agent result or child cleanup remains held. Retry cleanup of this same request; do not run the message again.", { cause });
    this.name = "NativeAgentMessageCleanupPending";
  }
}
export class NativeAgentMessageParked extends Error {
  constructor(readonly childId: string, readonly turnId: string, readonly checkpointId?: string) {
    super("Native-agent work is preserved at its acknowledged pause boundary. Its lease remains held; no reply or completion was fabricated.");
    this.name = "NativeAgentMessageParked";
  }
}

/** Existing saved-child messages only; no fork/model creation and no private
 * AgentChildOutput transfer scope. One request can invoke the managed runner
 * once. Output consumption, fresh ledger read and child close are separate ACKs.
 */
export class NativeAgentMessageRunner {
  private readonly attempts = new Map<string, Attempt>();
  private readonly shutdown = new AbortController();
  private closed = false;
  private closing?: Promise<void>;
  constructor(private readonly options: NativeAgentMessageRunnerOptions) {}

  send(parentValue: string, childValue: string, text: string, signal: AbortSignal, requestValue: string,
    current: () => Promise<void>): Promise<NativeAgentMessageReceipt> {
    try {
      const parentId = identity(parentValue, "parent"), childId = identity(childValue, "child"), requestId = identity(requestValue, "request");
      if (parentId === childId || typeof text !== "string" || !text.trim() || text.includes("\0")) throw new Error("Send an exact nonempty message to another saved child.");
      if (this.closed) throw new Error("Native-agent message runner is closing.");
      const key = `${parentId}\0${requestId}`, textSha256 = createHash("sha256").update(text).digest("hex"), prior = this.attempts.get(key);
      if (prior) {
        if (prior.childId !== childId || prior.textSha256 !== textSha256) throw new Error("Native-agent message request identity was reused for different work.");
        if (prior.receipt && prior.released) return Promise.resolve({ ...prior.receipt });
        // A failed/unknown invocation is never a new permission to run. Explicit
        // retryCleanup only settles custody of its original actual result.
        return prior.operation!;
      }
      const attempt: Attempt = { parentId, childId, requestId, textSha256, running: true, dispatched: false, released: false };
      this.attempts.set(key, attempt);
      const combined = AbortSignal.any([signal, this.shutdown.signal]);
      attempt.operation = Promise.resolve().then(() => this.dispatch(attempt, text, combined, current));
      attempt.operation.catch(() => undefined);
      return attempt.operation;
    } catch (error) { return Promise.reject(error); }
  }

  private async dispatch(attempt: Attempt, text: string, signal: AbortSignal, current: () => Promise<void>): Promise<NativeAgentMessageReceipt> {
    try {
      signal.throwIfAborted(); await current(); signal.throwIfAborted();
      const lease = await this.options.acquire(attempt.parentId, signal);
      attempt.lease = lease;
      // A cancellation during admission cannot leave the selected child out of
      // its exact family's cleanup/accounting identity. Bind before rechecking.
      await lease.bindChild(attempt.childId);
      const rootId = identity(await this.options.rootFor(attempt.parentId), "root");
      if (rootId !== lease.rootBrainId || rootId === attempt.childId) throw new Error("The native-agent lease does not match its persisted parent/root family.");
      const config = await this.options.readConfig(attempt.parentId);
      const bestWorkEnabled = config.bestWorkEnabled ?? false, branches = config.bestWorkExplorationBranches ?? 16;
      if (typeof bestWorkEnabled !== "boolean" || !Number.isSafeInteger(branches) || branches < 1 || branches > 16) throw new Error("The parent brain's saved Best Work settings are invalid.");
      await current(); signal.throwIfAborted();
      const context: AgentChatRunnerContext = { parentBrainId: attempt.parentId, rootBrainId: rootId,
        bestWorkEnabled, bestWorkExplorationBranches: branches };
      attempt.dispatched = true;
      const result = await this.options.run(attempt.childId, text, signal, attempt.requestId, context);
      if (result && typeof result === "object" && "state" in result && result.state === "parked") {
        if (result.forkId !== attempt.childId || result.turnId !== attempt.requestId) {
          attempt.unexpectedResult = true; throw new Error("The parked native-agent result belongs to another child or turn.");
        }
        attempt.parked = new NativeAgentMessageParked(attempt.childId, attempt.requestId, result.checkpointId);
        throw attempt.parked;
      }
      if (!result || typeof result !== "object" || !Object.hasOwn(result, "brain") || !Object.hasOwn(result, "brainMessage")) {
        attempt.unexpectedResult = true; throw new Error("The native-agent managed runner did not return its actual ChatResult.");
      }
      // Synchronous custody retention precedes every validation/read/cleanup
      // await. No retry can replace this result or invoke run a second time.
      attempt.actual = result as ChatResult;
      const receipt = await this.cleanup(attempt);
      if (!receipt) throw new Error("Native-agent message has no acknowledged reply.");
      return { ...receipt };
    } catch (error) {
      attempt.failure = error;
      if (error instanceof AgentForkCapacityError && !attempt.lease && !attempt.dispatched && !signal.aborted && !this.closed) {
        const key = `${attempt.parentId}\0${attempt.requestId}`;
        // A coordinator may retry its SAME durable queued job only with this
        // no-lease/no-effect proof. Never turn cached unknown work into retry.
        if (this.attempts.get(key) === attempt) this.attempts.delete(key);
        throw new NativeAgentAdmissionPending(admissionPendingIssuance, attempt.parentId, attempt.childId, attempt.requestId, error);
      }
      if (error instanceof AgentForkCapacityError && error.status.paused && attempt.lease) attempt.parked = error;
      if (attempt.parked) throw attempt.parked;
      if (attempt.actual || attempt.unexpectedResult) throw new NativeAgentMessageCleanupPending(attempt.parentId, attempt.childId, attempt.requestId, error);
      try { await this.cleanup(attempt); }
      catch (cleanupError) { throw new NativeAgentMessageCleanupPending(attempt.parentId, attempt.childId, attempt.requestId, cleanupError); }
      throw error;
    } finally { attempt.running = false; }
  }

  private cleanup(attempt: Attempt): Promise<NativeAgentMessageReceipt | undefined> {
    if (attempt.cleanup) return attempt.cleanup;
    const operation = Promise.resolve().then(() => this.cleanupOnce(attempt)); attempt.cleanup = operation;
    void operation.finally(() => { if (attempt.cleanup === operation) attempt.cleanup = undefined; }).catch(() => undefined);
    return operation;
  }
  private async cleanupOnce(attempt: Attempt): Promise<NativeAgentMessageReceipt | undefined> {
    if (attempt.parked) throw attempt.parked;
    if (attempt.unexpectedResult) throw new Error("Unexpected native-agent output remains held for exact source recovery.");
    if (attempt.released) return attempt.receipt;
    if (attempt.actual && !attempt.references) {
      const original = attempt.actual; let issued: NativeAgentMessageReferences | undefined;
      const consumed = await this.options.consume(original, async actual => {
        if (actual !== original) throw new Error("Native-agent output consumption replaced its actual result.");
        if (actual.brain.id !== attempt.childId || actual.brainMessage.turnId !== attempt.requestId || actual.brainMessage.role !== "brain")
          throw new Error("Native-agent output belongs to another child or turn.");
        issued = Object.freeze({ childId: attempt.childId, turnId: attempt.requestId,
          messageId: identity(actual.brainMessage.id, "reply message") });
        return issued;
      });
      if (!issued || !sameReferences(issued, consumed)) throw new Error("Native-agent output consumption returned another reply identity.");
      attempt.references = { ...issued };
    }
    if (attempt.references && !attempt.receipt) {
      const reference = attempt.references, message = await this.options.readMessage(reference.childId, reference.messageId);
      if (!message || message.id !== reference.messageId || message.turnId !== reference.turnId || message.role !== "brain" || typeof message.content !== "string")
        throw new Error("The native-agent reply is not yet confirmed in its fresh saved conversation. Its result and lease remain held.");
      if (message.status === "error") attempt.failedReply = new Error("The saved native-agent reply reports an error; no successful message receipt was fabricated.");
      else attempt.receipt = { childId: reference.childId, turnId: reference.turnId, messageId: reference.messageId, text: message.content };
    }
    if (attempt.lease) await attempt.lease.release({ closeChild: true });
    attempt.released = true; attempt.actual = undefined;
    if (attempt.failedReply) throw attempt.failedReply;
    return attempt.receipt;
  }

  /** Explicit finite cleanup only. No load, resume, send or inference retry.
   * Main can durably recover each confirmed receipt independently, even when
   * another attempt keeps the aggregate cleanup request pending. */
  async retryCleanup(parentValue?: string, requestValue?: string,
    onReceipt?: (receipt: NativeAgentMessageReceipt) => Promise<void>): Promise<NativeAgentMessageReceipt[]> {
    const parent = parentValue === undefined ? undefined : identity(parentValue, "parent");
    const request = requestValue === undefined ? undefined : identity(requestValue, "request");
    if (request !== undefined && parent === undefined) throw new Error("A cleanup request identity requires its parent.");
    const selected = [...this.attempts.values()].filter(attempt => (parent === undefined || attempt.parentId === parent) && (request === undefined || attempt.requestId === request));
    const receipts: NativeAgentMessageReceipt[] = [], failures: unknown[] = [];
    for (const attempt of selected) {
      if (attempt.running) await attempt.operation?.catch(() => undefined);
      try {
        const receipt = await this.cleanup(attempt);
        if (receipt) { await onReceipt?.({ ...receipt }); receipts.push({ ...receipt }); }
      }
      catch (error) { failures.push(error); }
    }
    if (failures.length) throw new AggregateError(failures, "Native-agent cleanup remains unconfirmed; retained results or receipts and any unacknowledged leases remain available.");
    return receipts;
  }
  close(): Promise<void> {
    if (this.closing) return this.closing;
    this.closed = true; this.shutdown.abort(new Error("Native-agent message runner closed."));
    this.closing = (async () => {
      await Promise.allSettled([...this.attempts.values()].map(attempt => attempt.operation));
      await this.retryCleanup();
      for (const [key, attempt] of this.attempts) if (attempt.released) this.attempts.delete(key);
    })();
    // A failed close can be explicitly retried after resources/cleanup recover.
    void this.closing.catch(() => { this.closing = undefined; });
    return this.closing;
  }
}
