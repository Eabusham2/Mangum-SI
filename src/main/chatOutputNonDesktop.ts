import { IncomingMessage, ServerResponse } from "node:http";
import { Socket } from "node:net";
import type { ActionEvent, ChatResult, ChatStreamEvent } from "../shared/types";
import { mobileActionEventForTurnStream } from "./chatActionController";
import { chatOutputCustodyFor, MainChatResultCustody, ChatOutputHeaderTransition } from "./chatOutputCustody";
import { ChatOutputStreamSource, chatOutputStreamSource } from "./chatOutputDesktopSink";
import { HostReceiveRamLease } from "./sharedResourceRegistry";
import { publicMediaSelectionResult } from "./taskMediaPresentation";

const issuance = {}, participants = new WeakSet<NonDesktopChatOutputParticipant>(), networks = new WeakSet<NetworkChatOutputScope>();
const retirements = new Set<NonDesktopChatOutputParticipant>();
const scratchBytes = 2 * 1024 * 1024, chunkUnits = 1024;
class NonDesktopOutputIntegrityError extends Error {}
type Consumer = "clock" | "mcp-app-followup" | "learning-assessment" | "learning-instructions" | "native-agent-message" | "agent-parent-message";
type Data = Record<string, unknown> | unknown[];
type IntegrityGuard = { require(): void; close(): void };
export type NonDesktopChatOutputRecovery = { holdChatOutputForPresentation(result: ChatResult, cause: unknown): {
  require(): void; waitForRecovery(signal?: AbortSignal): Promise<void>; continue(): Promise<ChatResult> } };
const plain = (value: object) => [Object.prototype, null, Array.prototype].includes(Object.getPrototypeOf(value));

/** A further refusal keeps the SAME consumer frame waiting for a real
 * reviewed event/explicit retry, without timer, fresh input or inference. */
async function recoverOutput(result: ChatResult, cause: unknown, recovery: NonDesktopChatOutputRecovery, signal?: AbortSignal): Promise<void> {
  let reason = cause;
  for (;;) {
    const cap = recovery.holdChatOutputForPresentation(result, reason); cap.require(); await cap.waitForRecovery(signal);
    let retained: ChatResult;
    try { retained = await cap.continue(); }
    catch (error) { reason = error; continue; }
    if (retained !== result) throw new Error("Output recovery replaced its original result.");
    return;
  }
}

/** Source-owned bounded traversal, not a full key/value list or text copy.
 * Python's actual result encoder already has its own structural boundary;
 * an unsupported extreme Main graph is retained rather than truncated. */
function* properties(value: Data): Generator<[string, unknown]> {
  if (Array.isArray(value)) {
    for (let index = 0; index < value.length; index++) {
      const field = Object.getOwnPropertyDescriptor(value, String(index));
      if (field && !("value" in field)) throw new Error("Output metadata cannot invoke an array getter.");
      yield [String(index), field?.value];
    }
  } else for (const key in value) {
    if (!Object.prototype.hasOwnProperty.call(value, key)) continue;
    const field = Object.getOwnPropertyDescriptor(value, key)!;
    if (!field.enumerable) continue;
    if (!("value" in field)) throw new Error("Output metadata cannot invoke a getter.");
    yield [key, field.value];
  }
}
function metadataForecast(value: unknown): number {
  let bytes = scratchBytes;
  const ancestors = new Set<object>(), stack: Array<{ values: Iterator<unknown>; owner?: object }> = [{ values: [value][Symbol.iterator]() }];
  function* children(owner: Data): Generator<unknown> {
    for (const [key, child] of properties(owner)) { bytes += 1024 + key.length * 16; yield child; }
  }
  while (stack.length) {
    if (stack.length > 4096) throw new Error("Output metadata exceeds the bounded structural workspace; the original result is retained.");
    const frame = stack[stack.length - 1]!, next = frame.values.next();
    if (next.done) { if (frame.owner) ancestors.delete(frame.owner); stack.pop(); continue; }
    const child = next.value;
    if (typeof child === "string" || child === null || child === undefined || typeof child === "boolean" || typeof child === "number" && Number.isFinite(child)) {
      // JS strings are immutable borrowed values, NOT duplicated text here.
      bytes += 128; continue;
    }
    if (typeof child !== "object" || !plain(child) || ancestors.has(child)) throw new Error("Output requires an acyclic, plain closed data graph.");
    bytes += 2048 + (Array.isArray(child) ? child.length * 32 : 0); ancestors.add(child);
    stack.push({ values: children(child as Data), owner: child });
    if (!Number.isSafeInteger(bytes)) throw new Error("Output metadata exceeds exactly representable RAM accounting.");
  }
  return bytes;
}
function snapshot(value: unknown, remoteEncoded = false): unknown {
  const known = new WeakMap<object, Data>(), pending: Array<{ source: Data; target: Data; escaped: boolean }> = [];
  const visit = (item: unknown): unknown => {
    if (remoteEncoded && item === undefined) return Object.freeze({ $omniRemote: "undefined-v1" });
    if (!item || typeof item !== "object") return item;
    const previous = known.get(item); if (previous) return previous;
    if (!plain(item)) throw new Error("Output snapshot has a non-data source.");
    const escaped = remoteEncoded && !Array.isArray(item) && Object.hasOwn(item, "$omniRemote");
    const target: Data = escaped ? { $omniRemote: "object-v1", entries: [] }
      : Array.isArray(item) ? new Array(item.length) : Object.create(null);
    known.set(item, target); pending.push({ source: item as Data, target, escaped }); return target;
  };
  const root = visit(value);
  while (pending.length) {
    const { source, target, escaped } = pending.pop()!;
    for (const [key, child] of properties(source)) {
      if (remoteEncoded && (["__proto__", "prototype", "constructor"].includes(key) || key.includes("\0")))
        throw new NonDesktopOutputIntegrityError("Remote output contains an unsupported structured key; its exact source is retained.");
      if (escaped) ((target as Record<string, unknown>).entries as unknown[]).push(Object.freeze([key, visit(child)]));
      else Object.defineProperty(target, key, { value: visit(child), enumerable: true, configurable: false, writable: false });
    }
    if (escaped) Object.freeze((target as Record<string, unknown>).entries);
    Object.freeze(target);
  }
  return root;
}
function* quoted(text: string): Generator<string> {
  yield '"';
  for (let offset = 0; offset < text.length;) {
    let end = Math.min(text.length, offset + chunkUnits);
    if (end < text.length && /[\uD800-\uDBFF]/.test(text[end - 1]!) && /[\uDC00-\uDFFF]/.test(text[end]!)) end--;
    const part = JSON.stringify(text.slice(offset, end)); yield part.slice(1, -1); offset = end;
  }
  yield '"';
}
/** Exact JSON spelling, one bounded token at a time; no full JSON string. */
function* jsonTokens(root: unknown): Generator<string> {
  type Frame = { iterator: Iterator<[string, unknown]>; array: boolean; first: boolean };
  const stack: Frame[] = []; let value = root, hasValue = true;
  for (;;) {
    if (hasValue) {
      hasValue = false;
      if (typeof value === "string") yield* quoted(value);
      else if (value === null || value === undefined) yield "null";
      else if (typeof value === "boolean" || typeof value === "number" && Number.isFinite(value)) yield JSON.stringify(value);
      else {
        if (!value || typeof value !== "object" || !plain(value)) throw new Error("Output JSON has an unsupported closed value.");
        const array = Array.isArray(value); yield array ? "[" : "{";
        stack.push({ iterator: properties(value as Data), array, first: true });
      }
    }
    const frame = stack[stack.length - 1]; if (!frame) return;
    let next = frame.iterator.next();
    while (!frame.array && !next.done && next.value[1] === undefined) next = frame.iterator.next();
    if (next.done) { yield frame.array ? "]" : "}"; stack.pop(); continue; }
    if (!frame.first) yield ","; frame.first = false;
    if (!frame.array) { yield* quoted(next.value[0]); yield ":"; }
    value = next.value[1]; hasValue = true;
  }
}

/** Only actual issued instances may join Core's producer/copy set. */
export class NonDesktopChatOutputParticipant {
  readonly result: ChatResult;
  readonly custody: MainChatResultCustody;
  readonly brainId: string;
  #active = true; #phaseClosed = false; #closed = false;
  #stage: "scratch" | "metadata" = "scratch";
  #forecast = scratchBytes;
  #leases = new Set<HostReceiveRamLease>();
  #scratch?: HostReceiveRamLease; #metadata?: HostReceiveRamLease;
  #guard?: IntegrityGuard; #value?: unknown; #sourceValue?: unknown;
  #headerTicket?: { scope: ChatOutputHeaderTransition; invariant: IntegrityGuard; original: IntegrityGuard;
    next?: IntegrityGuard; originalClosed: boolean; invariantClosed: boolean };
  #preparing = false; #writing = false;
  private constructor(key: object, result: ChatResult, readonly terminal: boolean, private readonly current: () => void,
    private readonly mobile = false, private readonly internalConsumer = false, private readonly remoteEncoded = false) {
    const custody = chatOutputCustodyFor(result);
    if (key !== issuance || !custody) throw new Error("Non-desktop output needs its actual privately issued result.");
    this.result = result; this.custody = custody; this.brainId = result.brain.id; participants.add(this);
    for (const field of ["result", "custody", "brainId", "terminal"]) Object.defineProperty(this, field, { writable: false, configurable: false });
    // Synchronous registration precedes the FIRST allocation/admission await.
    custody.attachNonDesktopParticipant(this);
  }
  static internal(result: ChatResult): NonDesktopChatOutputParticipant | undefined {
    if (!chatOutputCustodyFor(result)) return undefined;
    return new NonDesktopChatOutputParticipant(issuance, result, true, () => undefined, false, true);
  }
  static network(scope: NetworkChatOutputScope, result: ChatResult, terminal: boolean,
    source?: ChatOutputStreamSource, event?: ChatStreamEvent): NonDesktopChatOutputParticipant {
    scope.requireResult(result);
    return new NonDesktopChatOutputParticipant(issuance, result, terminal, () => {
      scope.requireWritable(); source?.require(event);
    }, true);
  }
  static remote(scope: NetworkChatOutputScope, result: ChatResult): NonDesktopChatOutputParticipant {
    scope.requireRemoteResult(result);
    return new NonDesktopChatOutputParticipant(issuance, result, true, () => scope.requireWritable(), false, false, true);
  }
  require(custody: MainChatResultCustody): void {
    this.requireReadCustody(custody); custody.requireResult(this.result);
  }
  requireReadCustody(custody: MainChatResultCustody): void {
    if (!participants.has(this) || !this.#active || this.custody !== custody || this.#closed) throw new Error("Non-desktop participant has another actual Core/lifetime.");
    custody.requireIntegrityResult(this.result);
  }
  allocation(custody: MainChatResultCustody): Readonly<{ forecastBytes: number }> {
    this.require(custody); if (this.#phaseClosed) throw new Error("The non-desktop copy phase is already closed.");
    this.current(); this.#guard?.require(); return { forecastBytes: this.#forecast };
  }
  requireIntegrityValue(custody: MainChatResultCustody, value: unknown, transition?: ChatOutputHeaderTransition): void {
    this.requireReadCustody(custody);
    if (transition) transition.require(custody, this);
    if ((!this.#preparing && !transition) || this.#phaseClosed || value !== this.#sourceValue && !(this.internalConsumer && value === this.result))
      throw new Error("Non-desktop integrity read is not its actual current source/root value.");
  }
  requireSourceIntegrity(): void {
    this.require(this.custody);
    if (this.#headerTicket) throw new Error("Internal consumer awaits its exact admitted header transition.");
    this.#guard?.require();
  }
  requireHeaderBaseline(custody: MainChatResultCustody): void {
    this.requireReadCustody(custody);
    if (this.#headerTicket) throw new Error("Internal source retains its exact prior header transition.");
    this.#guard?.require();
  }
  private captureIntegrity(transition?: ChatOutputHeaderTransition, invariant = false): IntegrityGuard {
    let valueGuard: IntegrityGuard | undefined;
    try {
      valueGuard = this.custody.borrowIntegrityGuard(this, this.#sourceValue, transition, invariant);
      const sourceGuard = valueGuard;
      const resultGuard = this.internalConsumer ? this.custody.borrowIntegrityGuard(this, this.result, transition, invariant) : undefined;
      return { require() {
        try { sourceGuard.require(); resultGuard?.require(); }
        catch (error) { throw new NonDesktopOutputIntegrityError(error instanceof Error ? error.message : String(error)); }
      }, close() { resultGuard?.close(); sourceGuard.close(); } };
    } catch (error) { valueGuard?.close(); throw new NonDesktopOutputIntegrityError(error instanceof Error ? error.message : String(error)); }
  }
  prepareHeaderTransition(scope: ChatOutputHeaderTransition): void {
    const phase = scope.require(this.custody, this);
    if ((!this.internalConsumer && !this.remoteEncoded) || !this.#guard) { this.#guard?.require(); return; }
    if (this.#headerTicket) {
      if (this.#headerTicket.scope !== scope) throw new Error("Internal source retains a different header transition.");
      if (this.#headerTicket.invariantClosed) this.#headerTicket.next!.require();
      else this.#headerTicket.invariant.require();
      return;
    }
    if (phase !== "preparing") throw new Error("Internal source cannot rebaseline after an unowned header assignment.");
    this.#guard.require();
    this.#headerTicket = { scope, invariant: this.captureIntegrity(scope, true), original: this.#guard,
      originalClosed: false, invariantClosed: false };
  }
  rebindHeaderTransition(scope: ChatOutputHeaderTransition): void {
    if (scope.require(this.custody, this) !== "rebind") throw new Error("Internal header guard is outside its exact callback-free rebind.");
    const ticket = this.#headerTicket;
    if (!ticket) { this.#guard?.require(); return; }
    if (ticket.scope !== scope) throw new Error("Internal header guard has another actual transition.");
    if (!ticket.invariantClosed) ticket.invariant.require();
    ticket.next ??= this.captureIntegrity(scope);
    ticket.next.require(); this.#guard = ticket.next;
    if (!ticket.originalClosed) { ticket.original.close(); ticket.originalClosed = true; }
  }
  finishHeaderTransition(scope: ChatOutputHeaderTransition): void {
    if (scope.require(this.custody, this) !== "finishing") throw new Error("Internal header guard cannot finish another transition phase.");
    const ticket = this.#headerTicket; if (!ticket) return;
    if (ticket.scope !== scope || !ticket.next || !ticket.originalClosed) throw new Error("Internal header guard is not rebound to its exact authorized header.");
    ticket.next.require();
    if (!ticket.invariantClosed) { ticket.invariant.close(); ticket.invariantClosed = true; }
  }
  releaseHeaderTransition(scope: ChatOutputHeaderTransition): void {
    if (scope.require(this.custody, this) !== "finishing") throw new Error("Internal header release is outside its exact transition.");
    const ticket = this.#headerTicket; if (!ticket) return;
    if (ticket.scope !== scope || !ticket.invariantClosed || !ticket.originalClosed || this.#guard !== ticket.next)
      throw new Error("Internal header transition still owns an unfinished integrity guard.");
    this.#headerTicket = undefined;
  }
  admitted(custody: MainChatResultCustody, lease: HostReceiveRamLease): void {
    if (!participants.has(this) || this.custody !== custody || !(lease instanceof HostReceiveRamLease)) throw new Error("Non-desktop allocation lacks its actual source.");
    this.#leases.add(lease); if (this.#stage === "scratch") this.#scratch = lease; else this.#metadata = lease;
  }
  requireRetirement(custody: MainChatResultCustody, lease?: HostReceiveRamLease): void {
    if (!participants.has(this) || this.custody !== custody || !this.#phaseClosed || lease && !this.#leases.has(lease))
      throw new Error("Non-desktop copy has not reached its actual closed phase.");
  }
  async prepare(value: unknown): Promise<void> {
    this.require(this.custody);
    if (this.#preparing || this.#writing || this.#phaseClosed || this.#sourceValue !== undefined && value !== this.#sourceValue)
      throw new Error("Non-desktop output already owns another allocation/source phase.");
    this.#preparing = true; this.#sourceValue = value;
    try {
    if (this.#headerTicket) throw new Error("Internal output awaits its exact admitted header transition.");
    if (!this.#guard) this.#guard = this.captureIntegrity();
    this.#guard.require();
    if (!this.#scratch) { this.#stage = "scratch"; this.#forecast = scratchBytes; await this.custody.admitMainCopy(this); }
    // Unbounded metadata enumeration starts only under this real scratch
    // allowance; bounded structural frames never build a full key list.
    this.#scratch!.requireHeld();
    const baseForecast = metadataForecast(value), forecast = this.remoteEncoded ? baseForecast * 4 : baseForecast;
    if (!Number.isSafeInteger(forecast)) throw new Error("Remote output metadata exceeds exactly representable RAM accounting.");
    this.#guard.require(); this.current();
    if (!this.#metadata) {
      this.#stage = "metadata"; this.#forecast = forecast;
      await this.custody.admitMainCopy(this);
    }
    this.#guard.require(); this.current();
    if (this.#value === undefined) {
      const frame = value as { type?: string; event?: ChatStreamEvent };
      const projected = this.mobile && this.terminal ? { ...value as Record<string, unknown>,
        actionEvents: ((value as Record<string, unknown>).actionEvents as ActionEvent[]).map(mobileActionEventForTurnStream) }
        : this.mobile && frame.type === "stream" && frame.event?.type === "chat-action" ? { ...frame,
          event: { ...frame.event, actionEvent: mobileActionEventForTurnStream(frame.event.actionEvent) } }
        : this.remoteEncoded && this.terminal ? { ...value as Record<string, unknown>,
          value: publicMediaSelectionResult((value as { value: ChatResult }).value) } : value;
      this.#value = snapshot(projected, this.remoteEncoded);
    }
    } finally { this.#preparing = false; }
  }
  async write(response: ServerResponse): Promise<void> {
    this.require(this.custody); if (this.#value === undefined) throw new Error("Output has no actual immutable admitted metadata snapshot.");
    if (this.#writing || this.#preparing || this.#phaseClosed) throw new Error("Non-desktop output already owns its exact writer.");
    this.#writing = true;
    try {
    let pending = "", pendingBytes = 0;
    for (const text of jsonTokens(this.#value)) {
      const bytes = Buffer.byteLength(text);
      if (pendingBytes + bytes > 16384) {
        this.current(); await socketWrite(response, Buffer.from(pending, "utf8")); pending = ""; pendingBytes = 0;
      }
      pending += text; pendingBytes += bytes;
    }
    this.current(); await socketWrite(response, Buffer.from(pending + "\n", "utf8"));
    } finally { this.#writing = false; }
  }
  async close(): Promise<void> {
    if (!participants.has(this)) throw new Error("Non-desktop cleanup has no issued participant.");
    if (this.#preparing || this.#writing) throw new Error("Non-desktop output must unwind its actual allocation/write before cleanup.");
    if (this.#headerTicket) throw new Error("Non-desktop output retains its exact pending header transition.");
    this.#phaseClosed = true;
    try {
      this.#guard?.close(); this.#guard = undefined;
      this.#value = undefined; this.#sourceValue = undefined;
      for (const lease of this.#leases) await this.custody.retireMainCopy(this, lease);
      this.#closed = true;
      await this.custody.closeNonDesktopParticipant(this); this.#active = false; retirements.delete(this);
    } catch (error) { retirements.add(this); throw error; }
  }
}

async function socketWrite(response: ServerResponse, bytes: Buffer): Promise<void> {
  if (response.destroyed || response.writableEnded) throw new Error("The actual output socket has closed.");
  await new Promise<void>((resolve, reject) => {
    let settled = false;
    const finish = (error?: Error | null) => { if (settled) return; settled = true; response.off("close", closed); response.off("error", failed); error ? reject(error) : resolve(); };
    const closed = () => finish(new Error("The output socket closed before its queued bytes settled.")), failed = (error: Error) => finish(error);
    response.once("close", closed); response.once("error", failed);
    try { response.write(bytes, finish); } catch (error) { finish(error instanceof Error ? error : new Error(String(error))); }
  });
}

/** Actual same-request HTTP owner. Off-device RAM/adoption is not claimed. */
export class NetworkChatOutputScope {
  readonly #socket: Socket;
  #finished = false; #closed = false; #terminal?: NonDesktopChatOutputParticipant;
  #participants = new Set<NonDesktopChatOutputParticipant>();
  #events = new WeakMap<object, { write(): Promise<void> }>();
  private constructor(key: object, readonly request: IncomingMessage, readonly response: ServerResponse,
    readonly brainId: string, readonly turnId: string, private readonly remoteEncoded = false) {
    if (key !== issuance || !(request instanceof IncomingMessage) || !(response instanceof ServerResponse) ||
        !(request.socket instanceof Socket) || response.req !== request || response.socket !== request.socket)
      throw new Error("Network output needs the actual paired Node request/response/socket.");
    this.#socket = request.socket; networks.add(this);
    response.once("finish", () => { this.#finished = true; }); response.once("close", () => { this.#closed = true; });
  }
  static mobile(request: IncomingMessage, response: ServerResponse, brainId: string, turnId: string): NetworkChatOutputScope {
    return new NetworkChatOutputScope(issuance, request, response, brainId, turnId);
  }
  static remote(request: IncomingMessage, response: ServerResponse, brainId: string, turnId: string): NetworkChatOutputScope {
    return new NetworkChatOutputScope(issuance, request, response, brainId, turnId, true);
  }
  requireRemoteResult(result: ChatResult): void {
    if (!this.remoteEncoded) throw new Error("This actual HTTP owner has no remote reply phase.");
    this.requireResult(result);
  }
  /** COMPONENT remote path only; parent gateway owns authentication/gating.
   * Metadata is losslessly tagged under its actual separate copy allowance. */
  async prepareRemoteResult(result: ChatResult, recovery: NonDesktopChatOutputRecovery): Promise<void> {
    this.requireRemoteResult(result);
    this.#terminal ??= NonDesktopChatOutputParticipant.remote(this, result); this.#participants.add(this.#terminal);
    const value = { ok: true, value: result };
    for (;;) {
      try { await this.#terminal.prepare(value); return; }
      catch (error) {
        if (error instanceof NonDesktopOutputIntegrityError || this.#closed || this.response.destroyed) throw error;
        const closed = new AbortController(), stop = () => closed.abort(new Error("The actual remote output socket closed."));
        this.response.once("close", stop);
        try { await recoverOutput(result, error, recovery, closed.signal); }
        finally { this.response.off("close", stop); }
      }
    }
  }
  async writeRemoteResult(): Promise<void> {
    if (!this.remoteEncoded || !this.#terminal) throw new Error("Remote output has no actual admitted result producer.");
    await this.#terminal.write(this.response);
  }
  requireWritable(): void {
    if (!networks.has(this) || this.response.req !== this.request || this.request.socket !== this.#socket ||
        this.response.socket !== this.#socket || this.#closed || this.response.destroyed || this.response.writableEnded)
      throw new Error("Network reply no longer owns its actual writable request/socket.");
  }
  requireResult(result: ChatResult): void {
    const custody = chatOutputCustodyFor(result); if (!networks.has(this) || !custody) throw new Error("Network reply has no issued Main result source.");
    const target = custody.delivery();
    if (target.brainId !== this.brainId || target.turnId !== this.turnId) throw new Error("Network reply changed its actual original brain/turn.");
    custody.requireResult(result);
  }
  /** Registers before returning, including when queued behind earlier tokens. */
  early(event: ChatStreamEvent): { write(): Promise<void> } | undefined {
    const prior = this.#events.get(event); if (prior) return prior;
    const source = chatOutputStreamSource(event); if (!source) return undefined;
    source.require(event); this.requireResult(source.result);
    let operation: Promise<void> | undefined;
    const participant = NonDesktopChatOutputParticipant.network(this, source.result, false, source, event); this.#participants.add(participant);
    const writer = { write: () => {
      if (operation) return operation;
      operation = (async () => { await participant.prepare({ type: "stream", event }); await participant.write(this.response); await participant.close(); })();
      return operation;
    } }; this.#events.set(event, writer); return writer;
  }
  async terminal(result: ChatResult, recovery: NonDesktopChatOutputRecovery, predecessor: Promise<void> = Promise.resolve()): Promise<void> {
    this.requireResult(result);
    this.#terminal ??= NonDesktopChatOutputParticipant.network(this, result, true); this.#participants.add(this.#terminal);
    const participant = this.#terminal;
    const value = { type: "result", turnId: this.turnId, humanMessage: result.humanMessage,
      brainMessage: result.brainMessage, actionEvents: result.actionEvents ?? [] };
    await predecessor;
    for (;;) {
      try {
        // Do not pre-map/copy an unbounded action list before admission.
        await participant.prepare(value); break;
      } catch (error) {
        if (error instanceof NonDesktopOutputIntegrityError) throw error;
        if (this.#closed || this.response.destroyed) throw error;
        const closed = new AbortController(), stop = () => closed.abort(new Error("The actual output socket closed."));
        this.response.once("close", stop);
        try { await recoverOutput(result, error, recovery, closed.signal); }
        finally { this.response.off("close", stop); }
      }
    }
    // I/O failures never re-enter the allocation loop or duplicate JSON bytes.
    await participant.write(this.response);
  }
  async finish(): Promise<void> {
    if (!networks.has(this)) throw new Error("Network finish has no actual source.");
    if (!this.#closed && !this.#finished) await new Promise<void>((resolve, reject) => {
      const cleanup = () => { this.response.off("finish", finished); this.response.off("close", finished); this.response.off("error", fail); };
      const finished = () => { cleanup(); resolve(); }, fail = (error: Error) => { cleanup(); reject(error); };
      this.response.once("finish", finished); this.response.once("close", finished); this.response.once("error", fail);
      if (!this.response.writableEnded && !this.response.destroyed) this.response.end();
    });
    if (!this.#finished && !this.#closed) throw new Error("Network output has no actual finish/close acknowledgement.");
    for (const participant of this.#participants) await participant.close();
  }
}

/** Finite actual-holder cleanup only, never a source/read/delivery grant. */
export async function retryNonDesktopChatOutputCleanup(brainId: string, actualCore?: MainChatResultCustody): Promise<void> {
  for (const participant of retirements) {
    if (participant.brainId === brainId && (!actualCore || participant.custody === actualCore)) await participant.close();
  }
}

function scalarOutcome(kind: Consumer, value: unknown): void {
  if (kind === "mcp-app-followup" || kind === "agent-parent-message") { if (value !== undefined) throw new Error("Internal message consumer cannot return its rich result."); return; }
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Internal consumer requires its closed scalar receipt.");
  const row = value as Record<string, unknown>, allowed = kind === "clock" ? ["committed", "detail"]
    : kind === "native-agent-message" ? ["childId", "turnId", "messageId"] : ["turnId", "committedAt", "policySha256"];
  for (const key of Object.keys(row)) if (!allowed.includes(key) || !["string", "boolean"].includes(typeof row[key]) ||
      typeof row[key] === "string" && Buffer.byteLength(row[key] as string) > 4096) throw new Error("Internal consumer returned an unbounded or non-scalar result.");
}
/** Named, trusted scalar consumption. Never a general result/delivered flag. */
export async function consumeInternalChatOutput<T>(kind: Consumer, result: ChatResult, recovery: NonDesktopChatOutputRecovery | undefined,
  consume: (actual: ChatResult) => Promise<T>): Promise<T> {
  if (chatOutputCustodyFor(result) && !recovery) throw new Error("Internal reply needs its actual Main recovery owner.");
  const participant = NonDesktopChatOutputParticipant.internal(result);
  if (!participant) return consume(result); // Legacy/disconnected evidence gains no new authority.
  try {
    const source = { kind };
    for (;;) {
      try { await participant.prepare(source); break; }
      catch (error) {
        if (error instanceof NonDesktopOutputIntegrityError) throw error;
        await recoverOutput(result, error, recovery!);
      }
    }
    participant.requireSourceIntegrity();
    const value = await consume(result); participant.requireSourceIntegrity(); scalarOutcome(kind, value); return value;
  } finally { await participant.close(); }
}
