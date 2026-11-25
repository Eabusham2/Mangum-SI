import { createHash } from "node:crypto";
import { constants } from "node:fs";
import { lstat, open, type FileHandle } from "node:fs/promises";
import { join, resolve } from "node:path";
import { TextDecoder } from "node:util";
import { checkedChatOutputDelivery, type ChatOutputDelivery } from "../shared/chatOutputDelivery";
import { requireAgentParentOutputScope, type AgentParentOutputScope } from "./agentOutputTransfer";
import { requireBestWorkDeferredDispatch, requireBestWorkDeferredEffect, type BestWorkDeferredEffect } from "./bestWorkDeferredEffect";
import { requireAgentParentOperationStorageLease, type AgentParentOperationStorageLease,
  type HostReceiveRamLease, type SharedResourceRegistry } from "./sharedResourceRegistry";
import type { AgentChildOutput } from "./agentOutputTransfer";

const issue = {}, operationSources = new WeakSet<AgentParentOperationSource>(), operationReads = new WeakSet<AgentParentOperationReadScope>(),
  journals = new WeakSet<AgentOperationJournal>();
const CHUNK = 65536;
export type AgentParentOperationKind = "objective" | "request" | "dispatch-intent" | "packet-reference";
export interface AgentParentOperationBinding {
  readonly format: "omni-agent-operation-source"; readonly version: 1; readonly parentBrainId: string;
  readonly parentDirectory: string; readonly parentWorkerPid: number; readonly parentRuntimeEpoch: number;
  readonly mainPid: number; readonly mainSession: string; readonly parentExecutionId: string; readonly operationId: string;
  readonly kind: AgentParentOperationKind; readonly ordinal: number | null;
  readonly bytes: number; readonly sha256: string; readonly relativePath: string;
}

const sha = /^[a-f0-9]{64}$/;
const uuid = /^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/;
const id = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const nativeId = /^[a-f0-9]{32}$/;
export const AGENT_OPERATION_METADATA_BYTES = 65536;
export interface AgentOperationFileReference { readonly path: string; readonly bytes: number; readonly sha256: string }
interface AgentOperationRequestData {
  readonly format: "omni-agent-operation-request";
  readonly operationId: string; readonly jobId: string; readonly originBrainId: string; readonly rootBrainId: string;
  readonly actionEventId: string;
  readonly intent: { readonly path: string; readonly sha256: string }; readonly invocationSha256: string;
  readonly requestedWorkers: number; readonly bestWork: { readonly enabled: boolean; readonly explorationBranches: number };
  readonly objective: AgentOperationFileReference;
}
export type AgentOperationRequest = AgentOperationRequestData & (
  | { readonly version: 1; readonly parentDelivery: Readonly<ChatOutputDelivery>; readonly parentCheckpoint?: never;
      readonly nativeActionId: string | null }
  | { readonly version: 2; readonly parentCheckpoint: BestWorkDeferredEffect; readonly parentDelivery?: never;
      readonly nativeActionId: string });
export interface AgentOperationDispatchIntent {
  readonly format: "omni-agent-operation-dispatch-intent"; readonly version: 1;
  readonly operationId: string; readonly requestSha256: string; readonly ordinal: number;
  readonly childBrainId: string; readonly childTurnId: string; readonly objectiveSha256: string;
}
export interface AgentOperationPacketReference {
  readonly format: "omni-agent-operation-packet-reference"; readonly version: 1;
  readonly operationId: string; readonly requestSha256: string; readonly ordinal: number;
  readonly childBrainId: string; readonly childTurnId: string; readonly packet: AgentOperationFileReference;
  readonly childDelivery: Readonly<ChatOutputDelivery>;
}
export type AgentOperationRecord = AgentOperationRequest | AgentOperationDispatchIntent | AgentOperationPacketReference;
/** Borrowed immutable scalars from the actual authorized ToolExecutor row.
 * This is not an importable permission or a caller-created execution plan. */
export interface AgentOperationPlan {
  readonly jobId: string; readonly rootBrainId: string; readonly objective: string;
  readonly workers: number; readonly bestWorkEnabled: boolean; readonly explorationBranches: number;
  readonly intentPath: string; readonly intentSha256: string; readonly argumentKeys: readonly string[];
  readonly originalArguments: Readonly<Record<string, unknown>>;
  readonly bestWorkOverride: boolean | undefined; readonly workersArgument: number | undefined;
}
const plain = (value: unknown): value is Record<string, unknown> => value !== null && typeof value === "object" && !Array.isArray(value) &&
  [Object.prototype, null].includes(Object.getPrototypeOf(value));
function fields(value: unknown, names: readonly string[]): asserts value is Record<string, unknown> {
  if (!plain(value) || Object.keys(value).sort().join(",") !== [...names].sort().join(",") || Object.getOwnPropertySymbols(value).length ||
      Object.values(Object.getOwnPropertyDescriptors(value)).some(field => !("value" in field)))
    throw new Error("Agent operation has an unknown/non-data metadata field.");
}
function number(value: unknown, minimum: number): value is number { return typeof value === "number" && Number.isSafeInteger(value) && value >= minimum; }
function ref(value: unknown, path: string): AgentOperationFileReference {
  fields(value, ["path", "bytes", "sha256"]);
  if (value.path !== path || !number(value.bytes, 1) || typeof value.sha256 !== "string" || !sha.test(value.sha256))
    throw new Error("Agent operation file reference is invalid.");
  return Object.freeze({ path, bytes: value.bytes, sha256: value.sha256 });
}
/** Parse inert checkpoint metadata; only the live journal can claim the
 * private handoff that issued it. */
function checkedParentCheckpoint(value: unknown, brain: unknown, native: unknown, turn?: string): BestWorkDeferredEffect {
  const inherited = plain(value) && Object.hasOwn(value, "inheritedExecutionId");
  fields(value, ["brainId", "turnId", "actionId", "checkpointId", ...(inherited ? ["inheritedExecutionId"] : [])]);
  if (typeof value.brainId !== "string" || value.brainId !== brain || !id.test(value.brainId) ||
      typeof value.turnId !== "string" || !id.test(value.turnId) || turn !== undefined && value.turnId !== turn ||
      typeof value.actionId !== "string" || value.actionId !== native || !nativeId.test(value.actionId) ||
      typeof value.checkpointId !== "string" || !nativeId.test(value.checkpointId) ||
      inherited && (typeof value.inheritedExecutionId !== "string" || !sha.test(value.inheritedExecutionId)))
    throw new Error("Agent operation parent checkpoint does not match its exact native action and turn.");
  const { brainId, turnId, actionId, checkpointId, inheritedExecutionId } = value;
  return Object.freeze({ brainId, turnId, actionId, checkpointId, ...(typeof inheritedExecutionId === "string" ? { inheritedExecutionId } : {}) });
}
/** Closed historical DATA only. No validator result grants dispatch, RAM,
 * source custody, native consumption or an imported execution continuation. */
export function checkedAgentOperationRecord(value: unknown): AgentOperationRecord {
  if (!plain(value) || Object.getOwnPropertySymbols(value).length ||
      Object.values(Object.getOwnPropertyDescriptors(value)).some(field => !("value" in field)) ||
      (value.version !== 1 && !(value.version === 2 && value.format === "omni-agent-operation-request")) ||
      typeof value.operationId !== "string" || !uuid.test(value.operationId))
    throw new Error("Agent operation record identity/version is invalid.");
  const operationId = value.operationId;
  if (value.format === "omni-agent-operation-request") {
    const checkpoint = value.version === 2;
    fields(value, ["format", "version", "operationId", "jobId", "originBrainId", "rootBrainId",
      checkpoint ? "parentCheckpoint" : "parentDelivery", "actionEventId", "nativeActionId",
      "intent", "invocationSha256", "requestedWorkers", "bestWork", "objective"]);
    fields(value.intent, ["path", "sha256"]); fields(value.bestWork, ["enabled", "explorationBranches"]);
    if (typeof value.jobId !== "string" || !uuid.test(value.jobId) || ![value.originBrainId, value.rootBrainId, value.actionEventId].every(part => typeof part === "string" && id.test(part)) ||
        !(value.nativeActionId === null && !checkpoint || typeof value.nativeActionId === "string" && nativeId.test(value.nativeActionId)) ||
        value.intent.path !== `operational-tool-intents/${operationId}.json` || typeof value.intent.sha256 !== "string" || !sha.test(value.intent.sha256) ||
        typeof value.invocationSha256 !== "string" || !sha.test(value.invocationSha256) || !number(value.requestedWorkers, 1) ||
        typeof value.bestWork.enabled !== "boolean" || !number(value.bestWork.explorationBranches, 1) || value.bestWork.explorationBranches > 16 ||
        !plain(value.objective) || typeof value.objective.sha256 !== "string") throw new Error("Agent operation request metadata is invalid.");
    const parent = checkpoint
      ? { parentCheckpoint: checkedParentCheckpoint(value.parentCheckpoint, value.originBrainId, value.nativeActionId) }
      : { parentDelivery: checkedChatOutputDelivery(value.parentDelivery, String(value.originBrainId)) };
    const objective = ref(value.objective, `agent-operations/${operationId}/objective-${value.objective.sha256}.utf8`);
    return Object.freeze({ ...value, ...parent, objective, intent: Object.freeze({ ...value.intent }), bestWork: Object.freeze({ ...value.bestWork }) }) as unknown as AgentOperationRequest;
  }
  const packet = value.format === "omni-agent-operation-packet-reference";
  if (!packet && value.format !== "omni-agent-operation-dispatch-intent") throw new Error("Unknown agent operation record kind.");
  fields(value, packet ? ["format", "version", "operationId", "requestSha256", "ordinal", "childBrainId", "childTurnId", "packet", "childDelivery"]
    : ["format", "version", "operationId", "requestSha256", "ordinal", "childBrainId", "childTurnId", "objectiveSha256"]);
  if (typeof value.requestSha256 !== "string" || !sha.test(value.requestSha256) || !number(value.ordinal, 0) ||
      ![value.childBrainId, value.childTurnId].every(part => typeof part === "string" && id.test(part))) throw new Error("Agent ordinal metadata is invalid.");
  if (!packet) {
    if (typeof value.objectiveSha256 !== "string" || !sha.test(value.objectiveSha256)) throw new Error("Agent dispatch objective digest is invalid.");
    return Object.freeze({ ...value }) as unknown as AgentOperationDispatchIntent;
  }
  if (!plain(value.packet) || typeof value.packet.sha256 !== "string") throw new Error("Agent packet reference is invalid.");
  const childDelivery = checkedChatOutputDelivery(value.childDelivery, String(value.childBrainId));
  if (childDelivery.turnId !== value.childTurnId) throw new Error("Agent packet child delivery has another turn.");
  return Object.freeze({ ...value, childDelivery,
    packet: ref(value.packet, `agent-observations/${operationId}/${value.ordinal}-${value.packet.sha256}.jsonl`) }) as unknown as AgentOperationPacketReference;
}

export async function readAgentOperationRecord(path: string, admit: (bytes: number) => Promise<void>): Promise<{
  record: AgentOperationRecord; bytes: number; sha256: string }> {
  const file = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
  try {
    const before = await file.stat({ bigint: true });
    if (!before.isFile() || before.size < 1n || before.size > BigInt(AGENT_OPERATION_METADATA_BYTES)) throw new Error("Agent operation metadata is not bounded regular data.");
    await admit(Number(before.size) * 16 + AGENT_OPERATION_METADATA_BYTES);
    const named = await lstat(path, { bigint: true }), admitted = await file.stat({ bigint: true });
    if (!named.isFile() || named.isSymbolicLink() || named.dev !== before.dev || named.ino !== before.ino ||
        named.size !== before.size || named.mtimeNs !== before.mtimeNs || named.ctimeNs !== before.ctimeNs ||
        admitted.dev !== before.dev || admitted.ino !== before.ino || admitted.size !== before.size ||
        admitted.mtimeNs !== before.mtimeNs || admitted.ctimeNs !== before.ctimeNs)
      throw new Error("Agent operation metadata name changed across admission.");
    const raw = Buffer.allocUnsafeSlow(Number(before.size)); let used = 0;
    while (used < raw.length) {
      const read = await file.read(raw, used, raw.length - used, used);
      if (!read.bytesRead) throw new Error("Agent operation metadata ended before its exact prepaid byte count.");
      used += read.bytesRead;
    }
    const after = await file.stat({ bigint: true }), last = await lstat(path, { bigint: true });
    if (before.dev !== after.dev || before.ino !== after.ino || before.size !== after.size || before.mtimeNs !== after.mtimeNs || before.ctimeNs !== after.ctimeNs)
      throw new Error("Agent operation metadata changed across admission/read.");
    if (!last.isFile() || last.isSymbolicLink() || last.dev !== after.dev || last.ino !== after.ino || last.size !== after.size ||
        last.mtimeNs !== after.mtimeNs || last.ctimeNs !== after.ctimeNs)
      throw new Error("Agent operation metadata lost its immutable name.");
    const record = checkedAgentOperationRecord(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(raw)));
    return { record, bytes: raw.length, sha256: createHash("sha256").update(raw).digest("hex") };
  } finally { await file.close(); }
}

/** Bounded Unicode-preserving source runs. Invalid JS text is refused before
 * publication/effects, never replaced with U+FFFD by Buffer's encoder. */
export function requireWellFormedAgentObjective(value: string): void {
  for (let index = 0; index < value.length; index++) {
    const unit = value.charCodeAt(index);
    if (unit >= 0xd800 && unit <= 0xdbff) {
      const next = value.charCodeAt(++index);
      if (!(next >= 0xdc00 && next <= 0xdfff)) throw new Error("Agent objective contains invalid Unicode; no child was dispatched.");
    } else if (unit >= 0xdc00 && unit <= 0xdfff) throw new Error("Agent objective contains invalid Unicode; no child was dispatched.");
  }
}
function* utf8Runs(value: string): Generator<string> {
  for (let offset = 0; offset < value.length;) {
    let end = Math.min(value.length, offset + 4096);
    if (end < value.length && /[\uD800-\uDBFF]/.test(value[end - 1]!)) end--;
    const run = value.slice(offset, end);
    requireWellFormedAgentObjective(run);
    yield run; offset = end;
  }
}
export function requireAgentParentOperationSource(value: unknown, registry: SharedResourceRegistry): asserts value is AgentParentOperationSource {
  if (!(value instanceof AgentParentOperationSource) || !operationSources.has(value) || value.scope.environment.registry !== registry)
    throw new Error("Agent operation storage needs its actual private Scope-issued source.");
}

/** Separate from a completed-child packet source. Only the actual journal can
 * construct these; JSON records are never accepted as source capabilities. */
export class AgentParentOperationSource {
  #binding: AgentParentOperationBinding; #reader?: AgentParentOperationReadScope;
  #closedReads = new WeakSet<AgentParentOperationReadScope>();
  #text: string; #window?: Buffer;
  constructor(key: object, readonly scope: AgentParentOutputScope, kind: AgentParentOperationKind, ordinal: number | null,
    body: string | AgentOperationRecord, window: Buffer) {
    if (key !== issue) throw new Error("Agent operation source has no private journal issuer.");
    requireAgentParentOutputScope(scope); scope.require(); scope.requireOperationWindow(window);
    if (kind === "objective" ? typeof body !== "string" || ordinal !== null : typeof body === "string")
      throw new Error("Agent operation source changed its closed record kind.");
    this.#text = typeof body === "string" ? body : `${JSON.stringify(checkedAgentOperationRecord(body))}\n`;
    if (kind !== "objective" && Buffer.byteLength(this.#text) > AGENT_OPERATION_METADATA_BYTES)
      throw new Error("Agent operation metadata exceeds its explicit fixed schema window.");
    this.#window = window;
    const checksum = createHash("sha256"); let size = 0;
    for (const run of utf8Runs(this.#text)) {
      const used = window.write(run, 0, "utf8"); checksum.update(window.subarray(0, used)); size += used;
      if (!Number.isSafeInteger(size)) throw new Error("Agent operation source exceeds exact byte accounting.");
    }
    const sha256 = checksum.digest("hex"), operationId = scope.execution.executionId;
    const leaf = kind === "objective" ? `objective-${sha256}.utf8` : kind === "request" ? `request-${sha256}.json`
      : `${kind === "dispatch-intent" ? "dispatch" : "packets"}/${ordinal}-${sha256}.json`;
    this.#binding = Object.freeze({ format: "omni-agent-operation-source", version: 1,
      parentBrainId: scope.execution.parentBrainId, parentDirectory: scope.environment.parentDirectory,
      parentWorkerPid: scope.environment.workerPid, parentRuntimeEpoch: scope.originEpoch, mainPid: process.pid,
      mainSession: scope.environment.mainSession, parentExecutionId: operationId, operationId, kind, ordinal,
      bytes: size, sha256, relativePath: `agent-operations/${operationId}/${leaf}` });
    Object.defineProperty(this, "scope", { writable: false, configurable: false }); operationSources.add(this);
  }
  requireAdmissionOwner(registry: SharedResourceRegistry): void {
    requireAgentParentOperationSource(this, registry); this.scope.requireOperationSource(this); this.scope.require();
  }
  require(registry: SharedResourceRegistry = this.scope.environment.registry): void { this.requireAdmissionOwner(registry); }
  binding(registry: SharedResourceRegistry): AgentParentOperationBinding { this.require(registry); return this.#binding; }
  openRead(registry: SharedResourceRegistry): AgentParentOperationReadScope {
    this.require(registry);
    if (this.#reader || !this.#window) throw new Error("Agent operation retains another read or retired window.");
    const read = new AgentParentOperationReadScope(issue, this, this.#text, this.#window, this.#binding);
    this.#reader = read; return read;
  }
  requireRead(read: AgentParentOperationReadScope): void {
    this.require(); if (this.#reader !== read || !operationReads.has(read)) throw new Error("Agent operation has another actual reader.");
  }
  closeRead(read: AgentParentOperationReadScope): void {
    if (!operationSources.has(this)) throw new Error("Agent operation read cleanup has another owner.");
    if (this.#closedReads.has(read)) return;
    if (this.#reader !== read) throw new Error("Agent operation read cleanup has another owner.");
    this.#closedReads.add(read); this.#reader = undefined;
  }
  retireReadBacking(): void {
    if (!operationSources.has(this) || this.#reader) throw new Error("Agent operation still retains a live read.");
    this.#window = undefined; this.#text = "";
  }
}
export class AgentParentOperationReadScope {
  #closed = false; #iterating = false;
  #text?: string; #window?: Buffer;
  readonly bytes: number; readonly sha256: string;
  constructor(key: object, readonly source: AgentParentOperationSource, text: string, window: Buffer,
    binding: AgentParentOperationBinding) {
    if (key !== issue || !operationSources.has(source)) throw new Error("Agent operation read has no private source issuer.");
    this.bytes = binding.bytes; this.sha256 = binding.sha256; this.#text = text; this.#window = window; operationReads.add(this);
    for (const field of ["source", "bytes", "sha256"]) Object.defineProperty(this, field, { writable: false, configurable: false });
  }
  require(): void {
    if (!operationReads.has(this) || this.#closed) throw new Error("Agent operation read ended."); this.source.requireRead(this);
  }
  async *chunks(): AsyncGenerator<Uint8Array> {
    this.require(); if (this.#iterating) throw new Error("Agent operation has one bounded reader.");
    this.#iterating = true;
    try { for (const run of utf8Runs(this.#text!)) { this.require(); const used = this.#window!.write(run, 0, "utf8");
      if (!used || used > CHUNK) throw new Error("Agent operation exceeded its admitted read window.");
      yield this.#window!.subarray(0, used); this.require(); } }
    finally { this.#iterating = false; }
  }
  close(): void {
    if (!operationReads.has(this)) throw new Error("Agent operation read cleanup has another issuer.");
    if (this.#closed) return; if (this.#iterating) throw new Error("Agent operation iterator must unwind before close.");
    this.source.closeRead(this); this.#text = undefined; this.#window = undefined; this.#closed = true;
  }
}

type Publication = { readonly source: AgentParentOperationSource; readonly reference: AgentOperationFileReference;
  storage?: AgentParentOperationStorageLease; published: boolean; closed: boolean; retired: boolean };

function* quoted(value: string): Generator<string> {
  yield '"'; for (const run of utf8Runs(value)) yield JSON.stringify(run).slice(1, -1); yield '"';
}
function hashTokens(window: Buffer, parts: Iterable<string>): string {
  const hash = createHash("sha256");
  for (const part of parts) {
    const used = window.write(part, 0, "utf8");
    if (used !== Buffer.byteLength(part) || used > CHUNK) throw new Error("Agent intent hashing exceeded its admitted window.");
    hash.update(window.subarray(0, used));
  }
  return hash.digest("hex");
}
function* argumentTokens(plan: AgentOperationPlan, sorted: boolean): Generator<string> {
  yield "{"; let first = true;
  for (const key of sorted ? [...plan.argumentKeys].sort() : plan.argumentKeys) {
    const value = key === "objective" ? plan.objective : key === "workers" ? plan.workersArgument : plan.bestWorkOverride;
    if (value === undefined) continue;
    if (!first) yield ","; first = false; yield JSON.stringify(key); yield ":";
    if (typeof value === "string") yield* quoted(value); else yield JSON.stringify(value);
  }
  yield "}";
}
function* invocationTokens(scope: AgentParentOutputScope, plan: AgentOperationPlan): Generator<string> {
  // Same closed canonical law as nativeToolInvocationSha256, without a whole
  // objective JSON string or second full UTF-8 allocation.
  yield '{"action":"start","arguments":'; yield* argumentTokens(plan, true);
  yield ',"brainId":'; yield* quoted(scope.execution.parentBrainId); yield ',"toolId":"agent.fork"}';
}

/** One genuine Scope owns this serial immutable journal. Files are historical
 * DATA only: an interrupted dispatch never becomes a cold resend grant. */
export class AgentOperationJournal {
  #plan?: AgentOperationPlan; #window?: Buffer; #windowLease?: HostReceiveRamLease;
  readonly #parentCheckpoint: BestWorkDeferredEffect | undefined;
  #publications = new Map<string, Publication>(); #sources: AgentParentOperationSource[] = [];
  #tail: Promise<void> = Promise.resolve(); #busy = false; #queued = 0;
  #intentFile?: FileHandle; #intent?: { sha256: string; invocationSha256: string };
  #intentIdentity?: { path: string; stamp: string };
  #objective?: Publication; #request?: Publication;
  private constructor(key: object, readonly scope: AgentParentOutputScope) {
    if (key !== issue) throw new Error("Agent operation journal has no private issuer.");
    requireAgentParentOutputScope(scope); scope.require();
    this.#plan = scope.execution.executor.agentOperationPlan(scope.execution, scope);
    this.#parentCheckpoint = scope.parentCheckpoint;
    this.checkpointForDispatch();
    journals.add(this); Object.defineProperty(this, "scope", { writable: false, configurable: false });
  }
  static issue(scope: AgentParentOutputScope): AgentOperationJournal { return new AgentOperationJournal(issue, scope); }
  private get plan(): AgentOperationPlan {
    if (!this.#plan) throw new Error("Agent operation original request data has retired."); return this.#plan;
  }
  require(): void {
    if (!journals.has(this)) throw new Error("Agent operation journal is not privately issued.");
    this.scope.requireOperationJournal(this);
    this.scope.require();
    if (this.scope.parentCheckpoint !== this.#parentCheckpoint)
      throw new Error("Agent operation cannot replace its original parent checkpoint binding.");
    this.scope.execution.executor.requireAgentOperationPlan(this.scope.execution, this.scope, this.plan);
  }
  private checkpointForDispatch(): BestWorkDeferredEffect | undefined {
    const checkpoint = this.#parentCheckpoint;
    if (checkpoint === undefined) return undefined;
    requireBestWorkDeferredDispatch(checkpoint);
    requireBestWorkDeferredEffect(checkpoint);
    const { parentBrainId, parentNativeActionId, parentTurnId } = this.scope.execution;
    return checkedParentCheckpoint(checkpoint, parentBrainId, parentNativeActionId, parentTurnId);
  }
  get active(): boolean { return this.#busy || this.#queued !== 0; }
  get sources(): readonly AgentParentOperationSource[] { return this.#sources; }
  requireWindow(window: Buffer): void {
    if (!journals.has(this) || this.#window !== window || !this.#windowLease) throw new Error("Agent operation has another admitted window.");
    this.#windowLease.requireHeld();
  }
  requireSource(source: AgentParentOperationSource): void {
    if (!journals.has(this) || !this.#sources.includes(source)) throw new Error("Agent operation has another privately retained source.");
  }
  private async exclusive<T>(operation: () => Promise<T>): Promise<T> {
    this.require(); this.#queued++;
    const prior = this.#tail; let release!: () => void;
    this.#tail = new Promise<void>(resolve => { release = resolve; });
    await prior; this.#queued--; this.#busy = true;
    try { this.require(); return await operation(); }
    catch (error) { throw this.scope.pending(error); }
    finally { this.#busy = false; release(); }
  }
  private async window(): Promise<Buffer> {
    if (!this.#windowLease) this.#windowLease = await this.scope.reserve(CHUNK, CHUNK * 4);
    if (!this.#window) { const window = Buffer.allocUnsafeSlow(CHUNK); this.#windowLease.bindBacking(window); this.#window = window; }
    this.requireWindow(this.#window); return this.#window;
  }
  private async publication(key: string, kind: AgentParentOperationKind, ordinal: number | null,
    body: string | AgentOperationRecord): Promise<Publication> {
    let item = this.#publications.get(key);
    if (!item) {
      const window = await this.window();
      // Fixed metadata schema + bounded encoding/record/source bookkeeping.
      // Objective text itself stays borrowed from the actual immutable plan.
      await this.scope.reserve(0, kind === "objective" ? CHUNK : AGENT_OPERATION_METADATA_BYTES * 8);
      this.require();
      const source = new AgentParentOperationSource(issue, this.scope, kind, ordinal, body, window);
      this.#sources.push(source);
      const binding = source.binding(this.scope.environment.registry);
      item = { source, reference: Object.freeze({ path: binding.relativePath, bytes: binding.bytes, sha256: binding.sha256 }),
        published: false, closed: false, retired: false };
      this.#publications.set(key, item);
    }
    await this.publish(item); return item;
  }
  private async publish(item: Publication): Promise<void> {
    try {
      if (!item.storage) item.storage = await this.scope.environment.registry.reserveAgentParentOperationStorage(item.source);
      if (!item.published) { await item.storage.publish(); item.storage.requirePublished(item.source); item.published = true; }
      if (!item.closed) { await item.storage.releaseOpenBacking(); item.closed = true; }
      item.storage.requireClosedPublication(item.source);
      if (!item.retired) { item.source.retireReadBacking(); item.retired = true; }
    } catch (error) {
      const storage = (error as { storageOwner?: unknown })?.storageOwner;
      if (storage) {
        try { requireAgentParentOperationStorageLease(storage, item.source); item.storage = storage; }
        catch { /* Error-shaped data never supplies storage ownership. */ }
      }
      throw error;
    }
  }
  private async intent(): Promise<{ sha256: string; invocationSha256: string }> {
    const window = await this.window(), plan = this.plan;
    const path = join(this.scope.environment.parentDirectory, "engine", "operational-tool-intents", `${this.scope.execution.executionId}.json`);
    if (resolve(plan.intentPath) !== resolve(path)) throw new Error("Agent operation changed its actual authorized intent path.");
    if (!this.#intent) {
      this.#intentFile ??= await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
      const file = this.#intentFile, before = await file.stat({ bigint: true });
      if (!before.isFile() || before.size < 1n || before.size > BigInt(CHUNK)) throw new Error("Agent authorized intent is not bounded immutable metadata.");
      await this.scope.reserve(0, Number(before.size) * 16 + CHUNK);
      this.require();
      let used = 0;
      while (used < Number(before.size)) {
        const read = await file.read(window, used, Number(before.size) - used, used);
        if (!read.bytesRead) throw new Error("Agent authorized intent ended before its declared bytes."); used += read.bytesRead;
      }
      const rawSha = createHash("sha256").update(window.subarray(0, used)).digest("hex");
      if (rawSha !== plan.intentSha256)
        throw new Error("Agent operation original intent bytes no longer match its persisted digest.");
      const record = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(window.subarray(0, used))) as Record<string, unknown>;
      const after = await file.stat({ bigint: true }), named = await lstat(path, { bigint: true });
      if (!named.isFile() || named.isSymbolicLink() || named.dev !== before.dev || named.ino !== before.ino ||
          before.dev !== after.dev || before.ino !== after.ino || before.size !== after.size || before.mtimeNs !== after.mtimeNs || before.ctimeNs !== after.ctimeNs)
        throw new Error("Agent authorized intent changed across journal admission/read.");
      const invocationSha256 = hashTokens(window, invocationTokens(this.scope, plan));
      const argumentSha256 = hashTokens(window, argumentTokens(plan, false));
      const native = record.nativeEffect as Record<string, unknown> | undefined;
      if (record.format !== "omni-authorized-tool-intent" || record.formatVersion !== 1 || record.state !== "authorized-before-side-effects" ||
          record.id !== this.scope.execution.executionId || record.requestId !== this.scope.execution.requestId ||
          record.brainId !== this.scope.execution.parentBrainId || record.toolId !== "agent.fork" || record.action !== "start" ||
          record.argumentSha256 !== argumentSha256 || !Array.isArray(record.argumentKeys) ||
          [...plan.argumentKeys].sort().join(",") !== record.argumentKeys.join(",") || record.nativeClaim !== undefined ||
          this.#parentCheckpoint !== undefined && (!plain(native) || native.format !== "omni-main-native-tool-intent" || native.version !== 1) ||
          native !== undefined && (native.invocationSha256 !== invocationSha256 || native.brainId !== this.scope.execution.parentBrainId ||
            native.chatTurnId !== this.scope.execution.parentTurnId || native.actionEventId !== this.scope.execution.parentActionEventId ||
            native.nativeActionId !== this.scope.execution.parentNativeActionId))
        throw new Error("Agent request does not match its original authorized tool intent.");
      this.#intent = { sha256: rawSha, invocationSha256 };
      this.#intentIdentity = { path, stamp: [before.dev, before.ino, before.size, before.mtimeNs, before.ctimeNs].join(":") };
    }
    if (this.#intentFile) { await this.#intentFile.close(); this.#intentFile = undefined; }
    return this.#intent;
  }
  private async prepareInPhase(): Promise<void> {
    this.checkpointForDispatch();
    this.#objective ??= await this.publication("objective", "objective", null, this.plan.objective);
    const intent = await this.intent();
    const checkpoint = this.checkpointForDispatch();
    const request = checkedAgentOperationRecord({ format: "omni-agent-operation-request", version: checkpoint === undefined ? 1 : 2,
      operationId: this.scope.execution.executionId, jobId: this.plan.jobId, originBrainId: this.scope.execution.parentBrainId,
      rootBrainId: this.plan.rootBrainId,
      ...(checkpoint === undefined ? { parentDelivery: this.scope.parentCore.delivery() } : { parentCheckpoint: checkpoint }),
      actionEventId: this.scope.execution.parentActionEventId, nativeActionId: this.scope.execution.parentNativeActionId,
      intent: { path: `operational-tool-intents/${this.scope.execution.executionId}.json`, sha256: intent.sha256 },
      invocationSha256: intent.invocationSha256, requestedWorkers: this.plan.workers,
      bestWork: { enabled: this.plan.bestWorkEnabled, explorationBranches: this.plan.explorationBranches }, objective: this.#objective.reference });
    this.#request ??= await this.publication("request", "request", null, request);
    const pin = this.#intentIdentity;
    if (!pin) throw new Error("Agent operation lost its original immutable intent identity.");
    const named = await lstat(pin.path, { bigint: true }); this.require();
    if (!named.isFile() || named.isSymbolicLink() ||
        [named.dev, named.ino, named.size, named.mtimeNs, named.ctimeNs].join(":") !== pin.stamp)
      throw new Error("Agent operation's original authorized intent changed before dispatch.");
    this.checkpointForDispatch();
  }
  prepare(): Promise<void> { return this.exclusive(() => this.prepareInPhase()); }
  dispatch(child: AgentChildOutput): Promise<void> {
    return this.exclusive(async () => {
      await this.prepareInPhase(); child.requireRunner(child.brainId, child.turnId);
      await this.publication(`dispatch:${child.ordinal}`, "dispatch-intent", child.ordinal,
        checkedAgentOperationRecord({ format: "omni-agent-operation-dispatch-intent", version: 1,
          operationId: this.scope.execution.executionId, requestSha256: this.#request!.reference.sha256,
          ordinal: child.ordinal, childBrainId: child.brainId, childTurnId: child.turnId, objectiveSha256: this.#objective!.reference.sha256 }));
      this.checkpointForDispatch();
    });
  }
  packet(child: AgentChildOutput): Promise<void> {
    return this.exclusive(async () => {
      if (!this.#request || !this.#publications.get(`dispatch:${child.ordinal}`)?.retired)
        throw new Error("Agent packet has no exact durable original dispatch intent.");
      const actual = child.operationPacketReference(this);
      await this.publication(`packet:${child.ordinal}`, "packet-reference", child.ordinal,
        checkedAgentOperationRecord({ format: "omni-agent-operation-packet-reference", version: 1,
          operationId: this.scope.execution.executionId, requestSha256: this.#request.reference.sha256,
          ordinal: child.ordinal, childBrainId: child.brainId, childTurnId: child.turnId,
          packet: actual.packet, childDelivery: actual.delivery }));
    });
  }
  async retire(): Promise<void> {
    if (!journals.has(this) || this.active || this.#intentFile || [...this.#publications.values()].some(item => !item.retired))
      throw new Error("Agent operation journal still owns unfinished source/file work.");
    this.#sources = []; this.#publications.clear(); this.#objective = undefined; this.#request = undefined;
    this.#window = undefined; this.#windowLease = undefined; this.#plan = undefined; this.#intentIdentity = undefined;
  }
}
