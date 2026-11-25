import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { constants as bufferConstants } from "node:buffer";
import { createHash, createHmac, randomBytes } from "node:crypto";
import { constants, fstatSync, lstatSync, realpathSync, type BigIntStats } from "node:fs";
import { open, type FileHandle } from "node:fs/promises";
import { isAbsolute, join, relative, resolve, sep } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { checkedChatOutputDelivery, sameChatOutputDelivery, type ChatOutputDelivery } from "../shared/chatOutputDelivery";
import { checkedChatOutputResume, sameChatOutputResume, type ChatOutputResume } from "../shared/chatOutputResume";
import { canonicalArrayValueRanges, canonicalObjectFieldRange } from "./canonicalJsonRanges";
import { HostReceiveRamLease, HostResultStorageLease, SharedResourceRegistry, type HostReceiveMemoryReading,
  type HostReceiveEpochCarry, type SharedRamSelection } from "./sharedResourceRegistry";
import { chatOutputRamCanonical, checkedChatOutputRamAuthority, checkedChatOutputRamQuery,
  type ChatOutputRamQuery, type ChatOutputRamAuthorityData, type ChatOutputRamReviewBody } from "../shared/chatOutputRam";
import { sqliteFilename } from "./sqliteFilename";
import type { BrainDocument, ChatResult } from "../shared/types";
import { ChatOutputReceiveSource, hasAdmittedChatParse, type ChatOutputIntegrityWindow } from "./chatOutputReceive";
import { admittedChatRootSpans } from "./chatAdmittedRangeGuard";
import { EngineSupervisor, requireChatOutputSavedOriginDispatch, requireChatOutputSavedOriginRejection,
  requireChatOutputSavedOriginNotWritten } from "./engineSupervisor";
import { issueChatOutputSavedOrigin, type ChatOutputSavedOrigin, type ChatOutputSavedOriginOwnerContext } from "./chatOutputSavedOrigin";
import { checkedChatOutputSavedOriginRefusal, type ChatOutputSavedOriginAttempt, type ChatOutputSavedOriginRefusal } from "../shared/chatOutputSavedOrigin";
import { ChatOutputDesktopPublication, ChatOutputDesktopSink } from "./chatOutputDesktopSink";
import { NonDesktopChatOutputParticipant } from "./chatOutputNonDesktop";
import { requireIssuedGlobalResidency } from "./runtimeResidencyCollector";
import { captureBoundedChatOutputProjection } from "./chatOutputProjectionGuard";
import { requireAgentParentOutputScope, type AgentParentOutputScope } from "./agentOutputTransfer";

const issuance = {}, expectations = new WeakSet<ChatOutputReceiveExpectation>(), proofs = new WeakSet<ChatOutputReceiveProof>();
const configurationPermits = new WeakSet<ChatOutputConfigurationApplyPermit>();
const ramAuthorities = new WeakSet<ChatOutputRamAuthority>();
const mainCustodians = new WeakSet<MainChatResultCustody>(), mainResults = new WeakMap<object, MainChatResultCustody>();
const headerTransitions = new WeakSet<ChatOutputHeaderTransition>();
const desktopIntegrityRecords = new WeakSet<DesktopAdmissionIntegrity>();
const reviewHoldRecords = new WeakMap<ChatOutputReviewHold, {
  core?: MainChatResultCustody;
  readonly originalCore: WeakRef<MainChatResultCustody>;
  readonly expectation: WeakRef<ChatOutputReceiveExpectation>;
  readonly originalResult: WeakRef<ChatResult>;
  readonly kind: "live-review" | "ending-cleanup";
  releasing: boolean;
  settled: boolean;
  attempt?: Promise<void>;
}>();
const id = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/, digest = /^[a-f0-9]{64}$/;
const chunkBytes = 32768;
type OriginalMethod = ChatOutputDelivery["originalMethod"];
type RecordValue = Record<string, unknown>;
const record = (value: unknown): RecordValue => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Committed chat output requires an actual object source.");
  return value as RecordValue;
};
const hash = (value: Buffer) => createHash("sha256").update(value).digest("hex");
const identifier = (value: unknown): string => {
  if (typeof value !== "string" || !id.test(value)) throw new Error("Committed chat output changed its saved scalar identity.");
  return value;
};
const sameFile = (left: BigIntStats, right: BigIntStats, directory = false) => left.dev === right.dev && left.ino === right.ino &&
  left.birthtimeNs === right.birthtimeNs && (directory || left.size === right.size && left.mtimeNs === right.mtimeNs && left.ctimeNs === right.ctimeNs);

/** This is the actual Main map entry, not a portable/renderer request record. */
export interface ChatOutputTurnOwner {
  readonly brainId: string; readonly turnId: string; readonly inputSha256: string;
  readonly inheritedExecutionId?: string; readonly detached?: unknown;
}
interface ExpectationInput {
  readonly owners: ReadonlyMap<string, ChatOutputTurnOwner>; readonly ownerKey: string; readonly owner: ChatOutputTurnOwner;
  readonly originalMethod: OriginalMethod; readonly brainDirectory: string; readonly registry: SharedResourceRegistry;
  readonly memoryReading: () => Promise<HostReceiveMemoryReading>;
}
interface HeldFile { readonly handle: FileHandle; readonly path: string; readonly stat: BigIntStats; readonly directory: boolean; closed: boolean }
interface LedgerBinding { readonly field: "humanMessage" | "message" | "trace"; readonly identifier: string; readonly sha256: string; readonly sequence: number }

/** A secret source handshake issued only by the actual correlated Worker. */
export class ChatOutputRamAuthority {
  #data: Readonly<ChatOutputRamAuthorityData>;
  constructor(key: object, readonly expectation: ChatOutputReceiveExpectation, readonly child: ChildProcessWithoutNullStreams,
    readonly query: ChatOutputRamQuery, data: unknown) {
    if (key !== issuance || !expectations.has(expectation)) throw new Error("RAM authority has no actual Main source issuer.");
    this.#data = checkedChatOutputRamAuthority(data); ramAuthorities.add(this);
  }
  require(expectation: ChatOutputReceiveExpectation): void {
    if (!ramAuthorities.has(this) || this.expectation !== expectation) throw new Error("RAM authority has another original source owner.");
    expectation.requireRamAuthorityOwner(this);
  }
  sourceEpoch(): number { this.require(this.expectation); return this.#data.epoch; }
  sourceBudget(): number { this.require(this.expectation); return this.#data.budget; }
  signedReview(registry: SharedResourceRegistry, selection: SharedRamSelection, kind: "increase" | "restoration", ramPercent: number):
    { body: ChatOutputRamReviewBody; bodyJson: string; mac: string } {
    this.require(this.expectation);
    const selected = registry.requireOutputRamReviewSelection(this.expectation, selection, this.#data.epoch, this.#data.budget, kind);
    if (!Number.isFinite(ramPercent) || (kind === "increase" ? ramPercent < 30 || ramPercent > 100 : ramPercent !== 0 && (ramPercent < 30 || ramPercent > 100)))
      throw new Error("RAM review cannot sign an invalid or bundled memory setting.");
    const body: ChatOutputRamReviewBody = { kind, sourceSha256: this.#data.sourceSha256, policySha256: this.#data.policySha256,
      oldEpoch: this.#data.epoch, newEpoch: selected.epoch, oldBudget: this.#data.budget, newBudget: selected.budget,
      ramPercent, mainPid: this.#data.mainPid, mainSession: this.#data.mainSession, workerPid: this.#data.workerPid };
    const bodyJson = chatOutputRamCanonical(body);
    return { body, bodyJson, mac: createHmac("sha256", Buffer.from(this.#data.reviewKey, "hex")).update(bodyJson, "utf8").digest("hex") };
  }
}

/** Only the eventual actual host-receipt AND all-sink retirement owner may
 * issue this. A delivery/commit receipt alone cannot change Worker policy. */
export class ChatOutputConfigurationApplyPermit {
  constructor(key: object, private readonly expectation: ChatOutputReceiveExpectation, private readonly delivery: Readonly<ChatOutputDelivery>) {
    if (key !== issuance || !expectations.has(expectation)) throw new Error("Chat configuration permit needs its actual completed delivery custodian.");
    configurationPermits.add(this);
  }
  require(expectation: ChatOutputReceiveExpectation, delivery: Readonly<ChatOutputDelivery>): void {
    if (!configurationPermits.has(this) || expectation !== this.expectation || !sameChatOutputDelivery(this.delivery, checkedChatOutputDelivery(delivery)))
      throw new Error("Chat configuration change awaits its actual host-receipt and no-future-copy custodian.");
    expectation.requireCompletedDelivery(delivery);
  }
}

/** Retained before the first open/stat/admission, including uncertain cleanup. */
class ProofResources {
  readonly files: HeldFile[] = [];
  lease?: HostReceiveRamLease;
  buffer?: Buffer;
  scratch?: Buffer;
  database?: DatabaseSync;
  closed = false;
  async file(path: string, directory = false): Promise<HeldFile> {
    const handle = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (directory ? constants.O_DIRECTORY ?? 0 : 0));
    // Record the descriptor BEFORE its first fallible stat. A failed initial
    // stat must not strand an FD outside the retained retirement owner.
    const held = { handle, path, directory, closed: false } as HeldFile;
    this.files.push(held);
    const stat = fstatSync(handle.fd, { bigint: true });
    Object.defineProperty(held, "stat", { value: stat, enumerable: true });
    if (directory ? !stat.isDirectory() : !stat.isFile()) throw new Error("Committed chat source is not its actual regular file/directory.");
    this.requireFiles(); return held;
  }
  requireFiles(): void {
    if (this.closed) throw new Error("Committed chat source proof has retired.");
    for (const held of this.files) {
      if (held.closed || !held.stat) throw new Error("Committed chat source has an incomplete descriptor guard.");
      const named = lstatSync(held.path, { bigint: true }), actual = fstatSync(held.handle.fd, { bigint: true });
      if (named.isSymbolicLink() || !sameFile(held.stat, named, held.directory) || !sameFile(held.stat, actual, held.directory))
        throw new Error("Committed chat output lost its exact selected file/path identity.");
    }
  }
  async close(): Promise<void> {
    if (this.closed) return;
    // Cleanup is deliberately not a semantic current-parent check. Once the
    // bytes are authenticated, a later legitimate turn may advance that file.
    if (this.database?.isOpen) this.database.close();
    for (const held of [...this.files].reverse()) {
      if (!held.closed) { await held.handle.close(); held.closed = true; }
    }
    await this.lease?.endAllocationPhase();
    this.buffer = undefined; this.scratch = undefined; this.closed = true;
  }
}

export class ChatOutputReceiveProof {
  readonly brainDirectory: string;
  #closed = false;
  constructor(key: object, private readonly expectation: ChatOutputReceiveExpectation, private readonly target: Readonly<ChatOutputDelivery>,
    private readonly rawRequestId: string, private readonly resources: ProofResources, private readonly receipt: RecordValue,
    private readonly ledger: readonly LedgerBinding[]) {
    if (key !== issuance || !expectations.has(expectation)) throw new Error("Chat output proof requires its actual Main-issued expectation.");
    this.brainDirectory = expectation.brainDirectory;
    Object.defineProperty(this, "brainDirectory", { writable: false, configurable: false });
    proofs.add(this); this.require(target, rawRequestId);
  }
  /** Callback-free selected-parent/FD/actual-map checks across quota awaits. */
  require(target: Readonly<ChatOutputDelivery>, rawRequestId: string): void {
    if (!proofs.has(this) || this.#closed || rawRequestId !== this.rawRequestId || !sameChatOutputDelivery(this.target, checkedChatOutputDelivery(target)))
      throw new Error("Chat output proof has another actual result/request owner.");
    this.expectation.requireBound(target, rawRequestId); this.resources.requireFiles(); this.resources.lease?.require();
  }
  verifyResult(body: Buffer, parsedResult: unknown, localAdmittedParse?: true): void {
    this.require(this.target, this.rawRequestId);
    const value = record(parsedResult), receipt = record(value.turnReceipt);
    const spans = localAdmittedParse === true && hasAdmittedChatParse(this, body, parsedResult)
      ? admittedChatRootSpans(body, value, receipt, this) : undefined;
    const receiptRange = spans?.turnReceipt ?? canonicalObjectFieldRange(body, "turnReceipt");
    if (!receiptRange || hash(body.subarray(receiptRange.start, receiptRange.end)) !== this.target.turnReceiptSha256 ||
        value.brainId !== this.target.brainId || value.turnCommitted !== true || value.suspended === true ||
        receipt.turnId !== this.target.turnId || receipt.inputSha256 !== this.target.inputSha256)
      throw new Error("Chat output body has no exact committed root turn receipt.");
    for (const binding of this.ledger) {
      const range = spans?.[binding.field] ?? canonicalObjectFieldRange(body, binding.field), payload = record(value[binding.field]);
      if (!range || hash(body.subarray(range.start, range.end)) !== binding.sha256 ||
          payload.id !== binding.identifier || (binding.field !== "humanMessage" || this.target.executionId === null) &&
          (payload.turn_id ?? payload.turnId) !== this.target.turnId)
        throw new Error("Chat output body diverged from its committed native ledger payload.");
    }
    const human = record(value.humanMessage), message = record(value.message), trace = record(value.trace);
    if (this.target.executionId !== null) {
      const alias = record(value.inheritedInputAlias);
      if (Object.keys(alias).sort().join(",") !== "attentionEpoch,humanMessageId,inputSha256,originalTurnId" ||
          alias.humanMessageId !== this.receipt.humanMessageId || alias.humanMessageId !== human.id ||
          typeof alias.originalTurnId !== "string" || !id.test(alias.originalTurnId) || alias.originalTurnId !== human.turn_id ||
          !Number.isSafeInteger(alias.attentionEpoch) || Number(alias.attentionEpoch) < 0 ||
          alias.attentionEpoch !== (human.attention_epoch ?? human.attentionEpoch ?? 0) || alias.inputSha256 !== this.target.inputSha256)
        throw new Error("Inherited chat output changed its authenticated historical human input alias.");
    }
    if (human.role !== "human" || message.role !== "brain" || typeof message.content !== "string" ||
        [value.text, value.response, value.content].some(text => text !== message.content) ||
        trace.input_sha256 !== this.target.inputSha256 || trace.parameter_checksum_after !== this.receipt.parameterChecksumAfter ||
        (this.target.executionId !== null && (value.executionId !== this.target.executionId || value.turnId !== this.target.turnId)))
      throw new Error("Chat output body changed its original aliases/input/root mapping.");
    this.require(this.target, this.rawRequestId);
  }
  async close(): Promise<void> {
    if (!proofs.has(this)) throw new Error("Chat proof cleanup has another actual owner.");
    if (this.#closed) return;
    await this.resources.close(); this.#closed = true; this.expectation.retired(this.resources);
  }
}

const nativeChatOutputVerifier = ChatOutputReceiveProof.prototype.verifyResult;
export function isCanonicalChatOutputVerifier(value: unknown): boolean { return value === nativeChatOutputVerifier; }

/** A Main-only request capability. BEGIN fields can never issue this object. */
export class ChatOutputReceiveExpectation {
  readonly brainDirectory: string;
  #request?: { id: string; method: OriginalMethod; child: ChildProcessWithoutNullStreams };
  #retry = new Map<string, Readonly<ChatOutputDelivery>>();
  #pendingResume?: Readonly<ChatOutputResume>;
  #savedOriginOwner?: Readonly<ChatOutputSavedOriginOwnerContext>;
  #savedOriginSelection?: Readonly<{ checkpointId: string }>;
  #savedOrigin?: ChatOutputSavedOrigin;
  #savedOriginDispatched = false;
  #savedOriginAttempt?: Readonly<ChatOutputSavedOriginAttempt>;
  #savedOriginRefusal?: Readonly<ChatOutputSavedOriginRefusal>;
  #savedOriginNotWritten = false;
  #resumeRequest?: { id: string; value: Readonly<ChatOutputResume> };
  #target?: Readonly<ChatOutputDelivery>;
  #epoch: number;
  #proving = false;
  #reviewedBudgetHandoff?: number;
  #receiveEpochCarry?: HostReceiveEpochCarry;
  #acceptedBudgetCarry?: { previousEpoch: number; newEpoch: number; carry: HostReceiveEpochCarry };
  #cancelledBudgetCarry?: { previousEpoch: number; carry?: HostReceiveEpochCarry };
  #metadataPressure?: { target: Readonly<ChatOutputDelivery>; rawId: string; resources: ProofResources; parent: HeldFile; ledger: HeldFile };
  #resources = new Set<ProofResources>();
  #failedResources = new Set<ProofResources>();
  constructor(key: object, private readonly input: ExpectationInput) {
    if (key !== issuance || !(input.owners instanceof Map) || !(input.registry instanceof SharedResourceRegistry) ||
        !isAbsolute(input.brainDirectory) || !["chat", "resume_chat", "resume_inherited_chat"].includes(input.originalMethod))
      throw new Error("Chat output expectation requires its actual Main map, path and shared resource owner.");
    this.brainDirectory = resolve(input.brainDirectory);
    this.#epoch = input.registry.activeRuntimeEpoch(input.owner.brainId) ?? -1;
    Object.defineProperty(this, "brainDirectory", { writable: false, configurable: false });
    expectations.add(this); this.requireOwner();
  }
  private requireTurn(): void {
    const { owner, owners, ownerKey, originalMethod, registry } = this.input;
    if (!expectations.has(this) || owners.get(ownerKey) !== owner || owner.detached || !id.test(owner.brainId) || !id.test(owner.turnId) ||
        !digest.test(owner.inputSha256) || (originalMethod === "resume_inherited_chat") !== (owner.inheritedExecutionId !== undefined) ||
        owner.inheritedExecutionId !== undefined && !id.test(owner.inheritedExecutionId) || this.#epoch < 0)
      throw new Error("Chat output lost its actual Main turn/resource-epoch owner.");
  }
  private requireOwner(): void {
    this.requireTurn();
    if (this.input.registry.activeRuntimeEpoch(this.input.owner.brainId) !== this.#epoch)
      throw new Error("Chat output lost its actual Main turn/resource-epoch owner.");
  }
  bindRequest(rawId: string, method: OriginalMethod, child: ChildProcessWithoutNullStreams): void {
    this.requireOwner();
    if (!id.test(rawId) || this.#request || method !== this.input.originalMethod || !Number.isSafeInteger(child.pid) || child.pid === process.pid ||
        child.killed || child.exitCode !== null || !child.stdin.writable) throw new Error("Chat output cannot bind another actual raw RPC/worker.");
    this.#request = { id: rawId, method, child };
  }
  /** Exact live Main provenance for the separate saved-publication verifier.
   * Returning these data does not authenticate any selected file or cursor. */
  savedOriginOwner(child: ChildProcessWithoutNullStreams): Readonly<ChatOutputSavedOriginOwnerContext> {
    this.requireOwner();
    const request = this.#request, owner = this.input.owner;
    if (!request || request.child !== child || !["resume_chat", "resume_inherited_chat"].includes(request.method) ||
        child.killed || child.exitCode !== null || !child.stdin.writable)
      throw new Error("Saved chat origin requires its exact actual bound resume Worker.");
    this.#savedOriginOwner ??= Object.freeze({ brainDirectory: this.brainDirectory, brainId: owner.brainId,
      turnId: owner.turnId, inputSha256: owner.inputSha256, executionId: owner.inheritedExecutionId ?? null,
      registry: this.input.registry, memoryReading: this.input.memoryReading });
    return this.#savedOriginOwner;
  }
  requireSavedOriginOwner(context: Readonly<ChatOutputSavedOriginOwnerContext>, child: ChildProcessWithoutNullStreams): void {
    this.requireOwner();
    const owner = this.input.owner;
    if (!this.#savedOriginOwner || context !== this.#savedOriginOwner || this.savedOriginOwner(child) !== context ||
        context.brainDirectory !== this.brainDirectory || context.brainId !== owner.brainId || context.turnId !== owner.turnId ||
        context.inputSha256 !== owner.inputSha256 || context.executionId !== (owner.inheritedExecutionId ?? null) ||
        context.registry !== this.input.registry || context.memoryReading !== this.input.memoryReading)
      throw new Error("Saved chat origin changed its actual private Main context or loaded Worker.");
  }
  requireSavedOriginDispatch(context: Readonly<ChatOutputSavedOriginOwnerContext>, rawId: string,
    method: string, child: ChildProcessWithoutNullStreams): void {
    this.requireSavedOriginOwner(context, child);
    if (rawId !== this.#request?.id || method !== this.#request.method)
      throw new Error("Saved chat origin changed its current raw resume transport.");
    requireChatOutputSavedOriginDispatch(this, child, rawId, method);
  }
  /** Opt-in assertion of the already selected checkpoint, not a path/source
   * grant. No production caller enables cold finalization through this seam
   * until its separate Worker/Complete qualification is finished. */
  selectSavedOriginCheckpoint(checkpointId: string): void {
    this.requireOwner();
    if (this.#request || this.#savedOriginSelection || this.input.originalMethod !== "resume_chat" ||
        this.input.owner.inheritedExecutionId !== undefined || !/^[a-f0-9]{32}$/.test(checkpointId))
      throw new Error("Saved chat origin requires one unbound single-brain selected resume checkpoint.");
    this.#savedOriginSelection = Object.freeze({ checkpointId });
  }
  needsSavedOriginPreparation(): boolean { this.requireOwner(); return this.#savedOriginSelection !== undefined; }
  async prepareSavedOriginBeforeWrite(child: ChildProcessWithoutNullStreams): Promise<void> {
    if (!this.#savedOriginSelection) return;
    this.requireSavedOriginOwner(this.savedOriginOwner(child), child);
    if (this.#savedOrigin) throw new Error("Saved chat origin cannot repeat or rebaseline an earlier preparation attempt.");
    // Own descriptors, buffers and failed cleanup before the first await.
    this.#savedOrigin = issueChatOutputSavedOrigin(this, child);
    await this.#savedOrigin.prepare(this.#savedOriginSelection);
    this.#savedOrigin.require();
  }
  bindSavedOriginAtWrite(rawId: string, method: string, child: ChildProcessWithoutNullStreams): void {
    if (!this.#savedOriginSelection) return;
    if (!this.#savedOrigin || this.#savedOriginDispatched) throw new Error("Saved chat origin has no single prepared dispatch owner.");
    this.#savedOrigin.bindDispatch(rawId, method, child); this.#savedOriginDispatched = true;
  }
  savedOriginDispatchParameters(rawId: string, method: string, child: ChildProcessWithoutNullStreams): Readonly<ChatOutputSavedOriginAttempt> | undefined {
    if (!this.#savedOriginSelection) return;
    this.requireSavedOriginDispatch(this.savedOriginOwner(child), rawId, method, child);
    if (!this.#savedOrigin || !this.#savedOriginDispatched || this.#savedOriginAttempt || method !== "resume_chat")
      throw new Error("Saved-origin attempt requires its one exact private dispatched source.");
    this.#savedOrigin.requireBound(this, rawId, method, child);
    const source = this.#savedOrigin.sourceIdentity();
    this.#savedOriginAttempt = Object.freeze({ format: "omni-chat-saved-origin-attempt", version: 1,
      attemptNonce: randomBytes(32).toString("hex"), brainId: this.input.owner.brainId,
      checkpointId: this.#savedOriginSelection.checkpointId,
      sourceParentSha256: source.rootMetadataSha256, manifestSha256: source.capsuleSha256 });
    return this.#savedOriginAttempt;
  }
  /** Only the actual pending error-consumption scope may issue this narrow
   * failure disposition. It ends Main metadata reads, not the saved turn. */
  noteSavedOriginRefusal(value: unknown, rawId: string, method: string, child: ChildProcessWithoutNullStreams): void {
    requireChatOutputSavedOriginRejection(this, child, rawId, method);
    this.requireSavedOriginOwner(this.savedOriginOwner(child), child);
    const refusal = checkedChatOutputSavedOriginRefusal(value), attempt = this.#savedOriginAttempt;
    if (!attempt || !this.#savedOrigin || !this.#savedOriginDispatched || this.#savedOriginRefusal ||
        this.#target || this.#pendingResume || this.#metadataPressure || this.#proving ||
        this.#request?.id !== rawId || this.#request.method !== method || method !== "resume_chat" ||
        refusal.requestId !== rawId || refusal.method !== method ||
        ["attemptNonce", "brainId", "checkpointId", "sourceParentSha256", "manifestSha256"].some(field =>
          refusal[field as keyof ChatOutputSavedOriginRefusal] !== attempt[field as keyof ChatOutputSavedOriginAttempt]))
      throw new Error("Saved-origin refusal lost its actual current request/source/nonce.");
    this.#savedOrigin.requireBound(this, rawId, method, child);
    const source = this.#savedOrigin.sourceIdentity();
    if (source.rootMetadataSha256 !== refusal.sourceParentSha256 || source.capsuleSha256 !== refusal.manifestSha256)
      throw new Error("Saved-origin refusal changed its actual immutable selected source.");
    this.#savedOriginRefusal = refusal;
  }
  noteSavedOriginNotWritten(rawId: string, method: string, child: ChildProcessWithoutNullStreams): void {
    if (!this.#savedOrigin) return;
    requireChatOutputSavedOriginNotWritten(this, child, rawId, method);
    this.requireSavedOriginOwner(this.savedOriginOwner(child), child);
    this.#savedOriginNotWritten = true;
  }
  private originalRequestIdentity(): { id: string; method: OriginalMethod } {
    const request = this.#request;
    if (!request) throw new Error("Chat output has no actual dispatched request owner.");
    // This target exists only after the selected-parent AND native ledger
    // proof succeeded, never from a BEGIN or completion-shaped JSON record.
    // It outlives retirement of the now-unneeded saved-origin read buffers.
    if (this.#target) return { id: this.#target.originalRequestId, method: this.#target.originalMethod };
    if (this.#savedOriginDispatched) {
      if (!this.#savedOrigin) throw new Error("Saved chat publication lost its original dispatched proof.");
      this.#savedOrigin.requireBound(this, request.id, request.method, request.child);
      const publication = this.#savedOrigin.publication();
      return { id: publication.originalRequestId, method: publication.originalMethod };
    }
    return { id: request.id, method: request.method };
  }
  requireInitialReceive(target: Readonly<ChatOutputDelivery>, rawId: string, method: string,
    child: ChildProcessWithoutNullStreams): void {
    if (!this.#request || rawId !== this.#request.id || method !== this.#request.method || child !== this.#request.child)
      throw new Error("Initial chat receive changed its actual current transport.");
    this.requireBound(target, rawId);
  }
  requireNoUnfinishedSavedOrigin(): void {
    if (this.#savedOrigin) throw new Error("The actual saved chat origin still owns its read/dispatch lifetime.");
  }
  async retireSavedOrigin(custody: MainChatResultCustody): Promise<void> {
    if (!this.#savedOrigin) return;
    custody.requireSavedOriginRetirement(this);
    await this.#savedOrigin.close(); this.#savedOrigin = undefined;
  }
  bindRetryRequest(rawId: string, child: ChildProcessWithoutNullStreams, target: Readonly<ChatOutputDelivery>): void {
    if (this.#reviewedBudgetHandoff !== undefined) throw new Error("Chat receive awaits its finite reviewed budget transition.");
    this.requireBound(target, this.#request?.id ?? "");
    const retained = this.#target ?? this.#metadataPressure?.target;
    if (!id.test(rawId) || this.#retry.has(rawId) || child !== this.#request!.child || !retained || !sameChatOutputDelivery(retained, target))
      throw new Error("Chat output retry lost its exact original target/worker.");
    this.#retry.set(rawId, checkedChatOutputDelivery(target));
  }
  /** Called only for an actual correlated error on this originally issued
   * request/child. Its scalars grant no completion/body/parent authority. */
  noteOutputPending(data: unknown, rawId: string, method: string, child: ChildProcessWithoutNullStreams): void {
    this.requireOwner();
    const request = this.#request, row = record(data);
    const stageOne = row.chatFinalizationPending === true;
    const fields = stageOne ? ["chatFinalizationPending", "recoverable", "sourcePreserved", "committed", "neuralWorkRepeated",
      "brainId", "resumeId", "originalRequestId", "originalMethod", "turnId", "inputSha256", "executionId"] :
      ["chatOutputSourcePending", "recoverable", "sourcePreserved", "neuralWorkRepeated", "brainId", "resumeId",
        "originalRequestId", "originalMethod", "turnId", "inputSha256", "executionId", "stage"];
    if (!request || child !== request.child || child.killed || child.exitCode !== null || !child.stdin.writable ||
        !(rawId === request.id && method === request.method ||
          rawId === this.#resumeRequest?.id && method === "chat_output_resume") ||
        Object.keys(row).sort().join(",") !== fields.sort().join(",") || row.recoverable !== true || row.sourcePreserved !== true ||
        row.neuralWorkRepeated !== false || (stageOne ? row.committed !== false : row.chatOutputSourcePending !== true || row.stage !== "result-materialization"))
      throw new Error("Chat output pressure has no exact original pending Main request/child.");
    const value = checkedChatOutputResume({ format: "omni-chat-output-resume", version: 1, brainId: row.brainId,
      storagePath: this.brainDirectory, originalRequestId: row.originalRequestId, originalMethod: row.originalMethod,
      turnId: row.turnId, inputSha256: row.inputSha256, executionId: row.executionId, resumeId: row.resumeId });
    const owner = this.input.owner;
    const original = this.originalRequestIdentity();
    if (value.brainId !== owner.brainId || value.turnId !== owner.turnId || value.inputSha256 !== owner.inputSha256 ||
        value.executionId !== (owner.inheritedExecutionId ?? null) || value.originalRequestId !== original.id || value.originalMethod !== original.method ||
        this.#target || this.#pendingResume && !sameChatOutputResume(this.#pendingResume, value))
      throw new Error("Chat output pressure changed its original root/turn/input or private continuation identity.");
    this.#pendingResume ??= value;
  }
  /** One current resume binding, never an unbounded history of retry grants. */
  bindResumeRequest(rawId: string, child: ChildProcessWithoutNullStreams, params: Readonly<ChatOutputResume>): void {
    this.requireOwner();
    const value = checkedChatOutputResume(params), request = this.#request;
    if (!request || child !== request.child || child.killed || child.exitCode !== null || !child.stdin.writable ||
        this.#reviewedBudgetHandoff !== undefined || this.#target || !this.#pendingResume || !sameChatOutputResume(this.#pendingResume, value) ||
        !id.test(rawId) || rawId === request.id || rawId === this.#resumeRequest?.id || this.#retry.has(rawId))
      throw new Error("Chat output resume lost its exact retained invocation/source/child.");
    this.#resumeRequest = { id: rawId, value };
  }
  retainedResume(): Readonly<ChatOutputResume> | undefined {
    this.requireOwner();
    const request = this.#request;
    if (!request || request.child.killed || request.child.exitCode !== null || !request.child.stdin.writable)
      throw new Error("Chat output resume has no original loaded child owner.");
    return this.#target ? undefined : this.#pendingResume;
  }
  ramReviewParameters(): ChatOutputRamQuery {
    this.requireTurn();
    const recovery = this.#target ?? this.#metadataPressure?.target;
    const source = recovery ? { kind: "committed-body" as const, delivery: recovery } : this.#pendingResume ? {
      kind: "retained-output" as const, originalRequestId: this.#pendingResume.originalRequestId, originalMethod: this.#pendingResume.originalMethod,
      turnId: this.#pendingResume.turnId, inputSha256: this.#pendingResume.inputSha256, executionId: this.#pendingResume.executionId,
      resumeId: this.#pendingResume.resumeId } : undefined;
    if (!source || !this.#request) throw new Error("RAM review has no actual pending original request/result.");
    return checkedChatOutputRamQuery(Object.freeze({ format: "omni-chat-output-ram-source", version: 1,
      brainId: this.input.owner.brainId, storagePath: this.brainDirectory, source: Object.freeze(source) }));
  }
  acceptRamAuthority(data: unknown, child: ChildProcessWithoutNullStreams): ChatOutputRamAuthority {
    this.requireOwner();
    const value = checkedChatOutputRamAuthority(data), query = this.ramReviewParameters();
    if (!this.#request || this.#request.child !== child || child.killed || child.exitCode !== null || !child.stdin.writable ||
        value.brainId !== query.brainId || value.workerPid !== child.pid || value.mainPid !== process.pid ||
        value.mainSession !== this.input.registry.inventorySession || value.epoch !== this.#epoch ||
        value.budget !== this.input.registry.status().activeRuntimeBudgets.find(row => row.brainId === query.brainId)?.budgetBytes ||
        value.sourceSha256 !== createHash("sha256").update(chatOutputRamCanonical(query), "utf8").digest("hex"))
      throw new Error("RAM authority changed its actual original child/source/ledger session.");
    return new ChatOutputRamAuthority(issuance, this, child, query, value);
  }
  requireRamQueryChild(child: ChildProcessWithoutNullStreams | undefined): void {
    this.requireTurn();
    if (!child || this.#request?.child !== child || child.killed || child.exitCode !== null || !child.stdin.writable)
      throw new Error("Reply RAM query requires its actual original loaded Worker child.");
    this.ramReviewParameters();
  }
  requireRamAuthorityOwner(authority: ChatOutputRamAuthority): void {
    this.requireTurn();
    if (!ramAuthorities.has(authority) || authority.expectation !== this || this.#request?.child !== authority.child ||
        authority.child.killed || authority.child.exitCode !== null || !authority.child.stdin.writable ||
        chatOutputRamCanonical(authority.query) !== chatOutputRamCanonical(this.ramReviewParameters()))
      throw new Error("RAM authority lost its actual original source/child custody.");
  }
  requireBound(target: Readonly<ChatOutputDelivery>, rawId: string): void {
    this.requireOwner();
    const checked = checkedChatOutputDelivery(target), request = this.#request, owner = this.input.owner;
    const original = this.originalRequestIdentity();
    const retry = this.#retry.get(rawId);
    const resumed = rawId === this.#resumeRequest?.id && this.#pendingResume &&
      sameChatOutputResume(this.#resumeRequest.value, this.#pendingResume);
    if (!request || checked.brainId !== owner.brainId || checked.turnId !== owner.turnId || checked.inputSha256 !== owner.inputSha256 ||
        checked.executionId !== (owner.inheritedExecutionId ?? null) || checked.originalRequestId !== original.id || checked.originalMethod !== original.method ||
        request.child.killed || request.child.exitCode !== null || !request.child.stdin.writable ||
        rawId !== request.id && !resumed && (!retry || !sameChatOutputDelivery(retry, checked)) ||
        this.#target && !sameChatOutputDelivery(this.#target, checked))
      throw new Error("Chat output changed its exact originally dispatched source.");
  }
  retired(resources: ProofResources): void { this.#resources.delete(resources); this.#failedResources.delete(resources); }
  private holdsMetadataPressure(resources: ProofResources): boolean { return this.#metadataPressure?.resources === resources; }
  async retryCleanup(): Promise<void> {
    for (const resources of [...this.#failedResources]) { await resources.close(); this.retired(resources); }
    if (this.#savedOrigin && (!this.#savedOriginDispatched || this.#savedOriginNotWritten || this.#savedOriginRefusal)) {
      await this.#savedOrigin.close(); this.#savedOrigin = undefined; this.#savedOriginSelection = undefined;
      this.#savedOriginAttempt = undefined; this.#savedOriginDispatched = false;
    }
  }
  /** Identity for a readonly re-delivery request, never a body/ACK grant. */
  retainedDeliveryTarget(): Readonly<ChatOutputDelivery> | undefined {
    this.requireOwner(); return this.#target ?? this.#metadataPressure?.target;
  }
  requireCompletedDelivery(delivery: Readonly<ChatOutputDelivery>): void {
    if (!this.#target || !this.#request || !sameChatOutputDelivery(this.#target, checkedChatOutputDelivery(delivery)))
      throw new Error("Chat configuration application awaits its actual authenticated completion target.");
    this.requireBound(delivery, this.#request.id);
  }
  requireConfigurationApplication(delivery: Readonly<ChatOutputDelivery>, permit?: ChatOutputConfigurationApplyPermit): void {
    if (!(permit instanceof ChatOutputConfigurationApplyPermit))
      throw new Error("Chat configuration change awaits its actual host-receipt and no-future-copy custodian.");
    permit.require(this, delivery);
  }
  /** The object, not these scalar diagnostics, is recovery authority. A
   * source-metadata pause authenticates NO completion target or host receipt. */
  requireBudgetRecovery(): Readonly<{ brainId: string; workerPid: number; previousEpoch: number } &
    ({ stage: "source-metadata" } | { stage: "committed-body"; delivery: Readonly<ChatOutputDelivery> } |
      { stage: "retained-output"; resume: Readonly<ChatOutputResume> })> {
    this.requireOwner();
    if (!this.#request) throw new Error("Chat receive budget recovery awaits its actual originally dispatched request.");
    const base = { brainId: this.input.owner.brainId, workerPid: this.#request.child.pid!, previousEpoch: this.#epoch };
    if (this.#target) {
      this.requireBound(this.#target, this.#request.id);
      return Object.freeze({ ...base, stage: "committed-body", delivery: this.#target });
    }
    if (this.#pendingResume) return Object.freeze({ ...base, stage: "retained-output", resume: this.#pendingResume });
    const pressure = this.#metadataPressure;
    if (!pressure || pressure.resources.lease || pressure.resources.buffer)
      throw new Error("Chat receive budget recovery awaits its actual held selected-file metadata pressure boundary.");
    this.requireBound(pressure.target, pressure.rawId); pressure.resources.requireFiles();
    return Object.freeze({ ...base, stage: "source-metadata" });
  }
  /** Registry-only runtime capability check; a shaped stage/epoch is not it. */
  requireRegistryBudgetCarry(registry: SharedResourceRegistry, brainId: string, previousEpoch: number): void {
    this.requireTurn();
    if (this.input.registry !== registry || this.input.owner.brainId !== brainId || this.#epoch !== previousEpoch ||
        this.#reviewedBudgetHandoff !== previousEpoch || !this.#request ||
        (!this.#target && !this.#metadataPressure && !this.#pendingResume))
      throw new Error("Reply RAM carry has no actual latched source/registry expectation.");
  }
  async prepareReviewedBudgetIncrease(): Promise<number> {
    if (this.#reviewedBudgetHandoff !== undefined || this.#proving) throw new Error("Chat receive already owns its finite proof/budget transition.");
    this.requireBudgetRecovery();
    // Set the latch BEFORE cleanup yields. No new proof/body allocation may
    // race selection/save, including an async cleanup callback.
    this.#reviewedBudgetHandoff = this.#epoch;
    try {
      await this.retryCleanup(); await this.input.registry.retryHostReceiveRetirements(); this.requireBudgetRecovery();
      this.#receiveEpochCarry = this.input.registry.prepareHostReceiveEpochCarry(this, this.input.owner.brainId, this.#epoch);
    } catch (error) { this.#reviewedBudgetHandoff = undefined; throw error; }
    return this.#epoch;
  }
  /** A factual read of this exact private preparation, not an epoch grant. */
  hasReviewedBudgetHandoff(previousEpoch: number): boolean {
    this.requireTurn();
    if (this.#epoch !== previousEpoch) throw new Error("Reply preparation belongs to another actual source epoch.");
    return this.#reviewedBudgetHandoff === previousEpoch;
  }
  cancelReviewedBudgetIncrease(previousEpoch: number): void {
    this.requireTurn();
    const cancelled = this.#cancelledBudgetCarry;
    if (this.#reviewedBudgetHandoff === undefined && this.#epoch === previousEpoch && cancelled?.previousEpoch === previousEpoch) {
      if (this.input.registry.activeRuntimeEpoch(this.input.owner.brainId) !== previousEpoch)
        throw new Error("Reply cancellation acknowledgement changed its actual original declaration.");
      if (cancelled.carry) this.input.registry.requireHostReceiveEpochCarryCancelled(cancelled.carry, this);
      return;
    }
    this.requireBudgetRecovery();
    if (this.#reviewedBudgetHandoff !== previousEpoch || this.#epoch !== previousEpoch)
      throw new Error("Chat receive cannot cancel another reviewed budget transition.");
    this.#cancelledBudgetCarry = { previousEpoch, carry: this.#receiveEpochCarry };
    if (this.#receiveEpochCarry) this.input.registry.cancelHostReceiveEpochCarry(this.#receiveEpochCarry, this);
    this.#receiveEpochCarry = undefined;
    this.#reviewedBudgetHandoff = undefined;
  }
  /** Only the existing reviewed RAM-selection caller uses this after commit.
   * Only the real registry carry may retain existing allocations unchanged. */
  acceptReviewedBudgetEpoch(previousEpoch: number, newEpoch: number): void {
    this.requireTurn();
    const accepted = this.#acceptedBudgetCarry;
    if (this.#reviewedBudgetHandoff === undefined && this.#epoch === newEpoch && accepted?.previousEpoch === previousEpoch &&
        accepted.newEpoch === newEpoch) {
      this.input.registry.requireHostReceiveEpochCarryAccepted(accepted.carry, this, newEpoch);
      return;
    }
    if ((!this.#target && !this.#metadataPressure && !this.#pendingResume) || !this.#request || previousEpoch !== this.#epoch ||
        this.#reviewedBudgetHandoff !== previousEpoch || !Number.isSafeInteger(newEpoch) || newEpoch <= previousEpoch ||
        this.input.registry.activeRuntimeEpoch(this.input.owner.brainId) !== newEpoch || this.#request.child.killed ||
        this.#request.child.exitCode !== null || !this.#request.child.stdin.writable)
      throw new Error("Reviewed chat budget handoff changed its exact source/epoch or still-live allocations.");
    this.#metadataPressure?.resources.requireFiles();
    if (!this.#receiveEpochCarry) throw new Error("Reply RAM increase has no actual retained lease epoch transition.");
    // Own the real receipt before its callback-free Registry mutation; a lost
    // return acknowledgement can only repeat this same transition.
    this.#acceptedBudgetCarry = { previousEpoch, newEpoch, carry: this.#receiveEpochCarry };
    this.input.registry.acceptHostReceiveEpochCarry(this.#receiveEpochCarry, this, newEpoch);
    this.#receiveEpochCarry = undefined;
    this.#epoch = newEpoch; this.#reviewedBudgetHandoff = undefined;
  }
  async require(targetValue: Readonly<ChatOutputDelivery>, rawId: string, method: string,
    child: ChildProcessWithoutNullStreams): Promise<ChatOutputReceiveProof> {
    if (this.#reviewedBudgetHandoff !== undefined || this.#proving) throw new Error("Chat receive awaits its finite proof/reviewed budget transition.");
    const target = checkedChatOutputDelivery(targetValue);
    this.requireBound(target, rawId);
    if (child !== this.#request!.child || method !== (rawId === this.#request!.id ? this.#request!.method :
        rawId === this.#resumeRequest?.id ? "chat_output_resume" : "chat_result_delivery"))
      throw new Error("Chat output proof request changed its actual child/method.");
    const pressure = this.#metadataPressure;
    if (pressure && !sameChatOutputDelivery(pressure.target, target))
      throw new Error("Metadata-pressure retry cannot substitute another original target/request.");
    this.#metadataPressure = undefined; this.#proving = true;
    const resources = pressure?.resources ?? new ProofResources(); this.#resources.add(resources);
    const current = () => { this.requireBound(target, rawId); resources.requireFiles(); };
    try {
      if (realpathSync(this.brainDirectory) !== this.brainDirectory) throw new Error("Chat output source directory cannot contain symlinks.");
      let parent: HeldFile, ledgerFile: HeldFile;
      if (pressure) { current(); parent = pressure.parent; ledgerFile = pressure.ledger; }
      else {
        await resources.file(this.brainDirectory, true); current();
        await resources.file(join(this.brainDirectory, "engine"), true); current();
        parent = await resources.file(join(this.brainDirectory, "engine", "brain.json")); current();
        ledgerFile = await resources.file(join(this.brainDirectory, "engine", "conversation.sqlite3")); current();
      }
      const bytes = Number(parent.stat.size), forecast = bytes * 48 + 2 * 1024 * 1024;
      if (!Number.isSafeInteger(bytes) || bytes < 2 || bytes > bufferConstants.MAX_LENGTH || bytes > bufferConstants.MAX_STRING_LENGTH || !Number.isSafeInteger(forecast))
        throw new Error("Committed chat parent is retained; this platform cannot admit its exact metadata proof.");
      try {
        resources.lease = await this.input.registry.reserveHostReceive(target.brainId, child.pid!, bytes, forecast, this.input.memoryReading, current);
      } catch (error) {
        // Only the actual stat-held, original Main invocation reaches this
        // pre-auth quota recovery. No JSON completion is authenticated yet.
        current(); this.#metadataPressure = { target, rawId, resources, parent, ledger: ledgerFile };
        if (error instanceof Error) Object.assign(error, { chatMetadataAdmissionPending: true, retirementOwner: this });
        throw error;
      }
      this.#metadataPressure = undefined;
      current(); resources.buffer = Buffer.allocUnsafeSlow(bytes); resources.lease.bindBacking(resources.buffer);
      for (let offset = 0; offset < bytes;) {
        current(); const read = await parent.handle.read(resources.buffer, offset, Math.min(chunkBytes, bytes - offset), offset);
        current(); if (!read.bytesRead) throw new Error("Committed chat selected parent ended before its exact stat size.");
        offset += read.bytesRead;
      }
      if (hash(resources.buffer) !== target.parentSha256) throw new Error("Chat output target does not name the actual selected root parent.");
      const metadata = record(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(resources.buffer)));
      if (metadata.brain_id !== target.brainId || !Array.isArray(metadata.completed_chat_turns)) throw new Error("Chat output selected parent belongs to another root.");
      const receiptArray = canonicalObjectFieldRange(resources.buffer, "completed_chat_turns");
      let receipt: RecordValue | undefined;
      if (receiptArray) for (const range of canonicalArrayValueRanges(resources.buffer, receiptArray)) {
        const candidate = record(JSON.parse(resources.buffer.subarray(range.start, range.end).toString("utf8")));
        if (candidate.turnId === target.turnId && candidate.inputSha256 === target.inputSha256) {
          if (receipt || hash(resources.buffer.subarray(range.start, range.end)) !== target.turnReceiptSha256)
            throw new Error("Chat output changed or duplicated its exact root completion receipt.");
          receipt = candidate;
        }
      }
      if (!receipt || receipt.format !== "omni-completed-chat-turn" || receipt.formatVersion !== 1 ||
          !Number.isSafeInteger(receipt.inferenceCount) || Number(receipt.inferenceCount) < 1 ||
          typeof receipt.parameterChecksumAfter !== "string" || !digest.test(receipt.parameterChecksumAfter))
        throw new Error("Chat output has no actual committed turn receipt.");
      if (target.executionId !== null) {
        const entries = record(metadata.connected_executions).entries;
        const entry = Array.isArray(entries) ? entries.map(record).find(value => value.id === target.executionId) : undefined;
        const completion = record(entry?.completion);
        if (!entry || entry.status !== "complete" || entry.rootTurnId !== target.turnId || completion.turnId !== target.turnId ||
            entry.rootHumanMessageId !== receipt.humanMessageId ||
            typeof completion.resultPath !== "string" || typeof completion.sha256 !== "string" || !digest.test(completion.sha256))
          throw new Error("Inherited chat output has not committed its root completion fate.");
        const path = resolve(this.brainDirectory, completion.resultPath), rel = relative(this.brainDirectory, path);
        if (isAbsolute(completion.resultPath) || rel === "" || rel.startsWith(`..${sep}`) || rel === ".." || realpathSync(path) !== path)
          throw new Error("Inherited chat completion escaped its actual root-owned path.");
        const completionFile = await resources.file(path); current(); resources.scratch = Buffer.allocUnsafeSlow(chunkBytes);
        const checksum = createHash("sha256");
        for (let offset = 0; offset < Number(completionFile.stat.size);) {
          current(); const read = await completionFile.handle.read(resources.scratch, 0, Math.min(chunkBytes, Number(completionFile.stat.size) - offset), offset);
          current(); if (!read.bytesRead) throw new Error("Inherited completion ended before its selected file boundary.");
          checksum.update(resources.scratch.subarray(0, read.bytesRead)); offset += read.bytesRead;
        }
        if (checksum.digest("hex") !== completion.sha256) throw new Error("Inherited root completion receipt file checksum changed.");
      }
      resources.database = new DatabaseSync(sqliteFilename(ledgerFile.path), { readOnly: true });
      resources.database.exec("PRAGMA query_only=ON; PRAGMA cache_size=-256; BEGIN;"); current();
      const database = resources.database, conversation = record(metadata.conversation);
      const boundedHead = database.prepare("SELECT sequence,LENGTH(CAST(row_sha256 AS BLOB)) AS bytes FROM entries ORDER BY sequence DESC LIMIT 1").get();
      if (!boundedHead || !Number.isSafeInteger(boundedHead.sequence) || Number(boundedHead.sequence) < 1 || boundedHead.bytes !== 64)
        throw new Error("Chat output native ledger head has no bounded scalar identity.");
      const head = database.prepare("SELECT sequence,row_sha256 FROM entries WHERE sequence=?").get(Number(boundedHead.sequence));
      if (database.prepare("SELECT value FROM meta WHERE key='brain_id'").get()?.value !== target.brainId ||
          database.prepare("SELECT value FROM meta WHERE key='format'").get()?.value !== "omni-neural-conversation-ledger" ||
          !head || head.sequence !== conversation.headSequence || head.row_sha256 !== conversation.headSha256)
        throw new Error("Chat output has another saved root/native conversation head.");
      const bindings: LedgerBinding[] = [];
      for (const [field, kind, receiptField] of [["humanMessage", "message", "humanMessageId"], ["message", "message", "brainMessageId"], ["trace", "trace", "traceId"]] as const) {
        const messageId = identifier(receipt[receiptField]);
        // Never read/decode the potentially huge payload_json before the body
        // RAM grant. Indexed scalar digests/lengths suffice for this proof.
        const bounded = database.prepare("SELECT sequence,LENGTH(CAST(payload_sha256 AS BLOB)) AS bytes FROM entries WHERE entry_key=? AND kind=?")
          .get(`${kind}:${messageId}`, kind);
        if (!bounded || !Number.isSafeInteger(bounded.sequence) || Number(bounded.sequence) < 1 || bounded.bytes !== 64)
          throw new Error("Chat output completion references no exact native ledger payload.");
        const row = database.prepare("SELECT payload_sha256 FROM entries WHERE sequence=?").get(Number(bounded.sequence));
        if (!row || typeof row.payload_sha256 !== "string" || !digest.test(row.payload_sha256)) throw new Error("Chat output changed its bounded payload digest.");
        bindings.push({ field, identifier: messageId, sha256: row.payload_sha256, sequence: Number(bounded.sequence) });
      }
      // Bind every selected payload digest to the ACTUAL saved parent head,
      // not merely another mutable scalar in SQLite. Walk only the scalar
      // suffix down to the earliest selected receipt row; no payload JSON.
      const earliest = Math.min(...bindings.map(binding => binding.sequence));
      let expectedHash = conversation.headSha256, expectedSequence = conversation.headSequence;
      if (typeof expectedHash !== "string" || !digest.test(expectedHash) || !Number.isSafeInteger(expectedSequence) || Number(expectedSequence) < earliest)
        throw new Error("Chat output parent has no valid anchored native ledger head.");
      const boundedHeaders = database.prepare("SELECT sequence,LENGTH(CAST(entry_key AS BLOB)) AS key_bytes,LENGTH(CAST(kind AS BLOB)) AS kind_bytes,LENGTH(CAST(created_at AS BLOB)) AS time_bytes,LENGTH(CAST(payload_sha256 AS BLOB)) AS payload_bytes,LENGTH(CAST(previous_sha256 AS BLOB)) AS previous_bytes,LENGTH(CAST(row_sha256 AS BLOB)) AS row_bytes FROM entries WHERE sequence=?");
      const header = database.prepare("SELECT sequence,entry_key,kind,created_at,attention_epoch,payload_sha256,previous_sha256,row_sha256 FROM entries WHERE sequence=?");
      for (let sequence = Number(expectedSequence); sequence >= earliest; sequence--) {
        current(); const size = boundedHeaders.get(sequence);
        if (!size || !Number.isSafeInteger(size.key_bytes) || Number(size.key_bytes) < 1 || Number(size.key_bytes) > 2048 ||
            !Number.isSafeInteger(size.kind_bytes) || Number(size.kind_bytes) < 1 || Number(size.kind_bytes) > 16 ||
            !Number.isSafeInteger(size.time_bytes) || Number(size.time_bytes) < 1 || Number(size.time_bytes) > 128 ||
            size.payload_bytes !== 64 || size.previous_bytes !== 64 || size.row_bytes !== 64)
          throw new Error("Chat output native hash-chain header exceeds its bounded scalar proof.");
        const row = header.get(sequence)!;
        if (!Number.isSafeInteger(row.attention_epoch) || Number(row.attention_epoch) < 0 || typeof row.entry_key !== "string" ||
            typeof row.created_at !== "string" || !["message", "action", "trace"].includes(String(row.kind)) ||
            typeof row.payload_sha256 !== "string" || !digest.test(row.payload_sha256) || typeof row.previous_sha256 !== "string" ||
            !digest.test(row.previous_sha256) || row.row_sha256 !== expectedHash)
          throw new Error("Chat output native hash-chain scalar membership changed.");
        const canonicalHeader = JSON.stringify({ attentionEpoch: row.attention_epoch, createdAt: row.created_at, entryKey: row.entry_key,
          kind: row.kind, payloadSha256: row.payload_sha256, previousSha256: row.previous_sha256, sequence });
        if (createHash("sha256").update(canonicalHeader).digest("hex") !== expectedHash)
          throw new Error("Chat output native hash-chain no longer anchors its selected payload to the parent.");
        for (const binding of bindings) if (binding.sequence === sequence &&
            (row.entry_key !== `${binding.field === "trace" ? "trace" : "message"}:${binding.identifier}` || row.payload_sha256 !== binding.sha256))
          throw new Error("Chat output selected payload has another anchored ledger identity.");
        expectedHash = row.previous_sha256;
      }
      current();
      const proof = new ChatOutputReceiveProof(issuance, this, target, rawId, resources, receipt, bindings);
      this.#target ??= target;
      return proof;
    } catch (error) {
      if (this.holdsMetadataPressure(resources)) throw error;
      try { await resources.close(); this.#resources.delete(resources); }
      catch (cleanupError) {
        this.#failedResources.add(resources);
        if (error instanceof Error) Object.assign(error, { sourceCleanupPending: true, cleanupError, retirementOwner: this });
      }
      throw error;
    } finally { this.#proving = false; }
  }
}

export function issueChatOutputReceiveExpectation(input: ExpectationInput): ChatOutputReceiveExpectation {
  return new ChatOutputReceiveExpectation(issuance, input);
}

/** Size the ACTUAL closed full-result graph without stringifying or cloning
 * it first. Aliases are deliberately counted per occurrence; cycles refuse.
 * The iterator stack/ancestor set grows with depth, not reply/history length. */
export function chatResultCopyForecast(value: unknown): number {
  let bytes = 1048576;
  const add = (amount: number) => { bytes += amount; if (!Number.isSafeInteger(bytes) || bytes < 0) throw new Error("Full chat copy exceeds an exactly representable RAM forecast; original output is retained."); };
  const ancestors = new Set<object>();
  function* children(object: object): Generator<unknown> {
    for (const key in object) {
      if (!Object.prototype.hasOwnProperty.call(object, key)) continue;
      const property = Object.getOwnPropertyDescriptor(object, key)!;
      if (!property.enumerable) continue;
      if (!("value" in property)) throw new Error("Chat result copy cannot invoke a getter as source authority.");
      add(256 + key.length * 32); yield property.value;
    }
  }
  const stack: Array<{ iterator: Iterator<unknown>; owner?: object }> = [{ iterator: [value][Symbol.iterator]() }];
  while (stack.length) {
    const frame = stack[stack.length - 1]!, next = frame.iterator.next();
    if (next.done) { if (frame.owner) ancestors.delete(frame.owner); stack.pop(); continue; }
    const child = next.value;
    if (typeof child === "string") { add(256 + child.length * 32); continue; }
    if (child === null || child === undefined || typeof child === "boolean" || typeof child === "number" && Number.isFinite(child)) { add(64); continue; }
    if (typeof child !== "object" || ![Object.prototype, null, Array.prototype].includes(Object.getPrototypeOf(child)))
      throw new Error("Chat result copy requires its actual closed data graph.");
    if (ancestors.has(child)) throw new Error("Chat result copy cannot serialize a cyclic result; the original body is retained.");
    add(512 + (Array.isArray(child) ? child.length * 16 : 0)); ancestors.add(child);
    stack.push({ iterator: children(child), owner: child });
  }
  return bytes;
}

interface MainCustodyInput {
  readonly source: ChatOutputReceiveSource; readonly rawWorkerResult: unknown; readonly result: ChatResult;
  readonly storage: HostResultStorageLease; readonly expectation: ChatOutputReceiveExpectation;
  readonly engine: EngineSupervisor; readonly registry: SharedResourceRegistry;
  readonly memoryReading: () => Promise<HostReceiveMemoryReading>;
  readonly finished: (custody: MainChatResultCustody, permit: ChatOutputConfigurationApplyPermit) => Promise<void>;
}

/** Process-local review custody only. Its diagnostic kind is selected by the
 * actual Core, never a renderer/epoch flag. It grants no copy or execution. */
export class ChatOutputReviewHold {
  readonly kind: "live-review" | "ending-cleanup";
  constructor(key: object, core: MainChatResultCustody, expectation: ChatOutputReceiveExpectation,
    result: ChatResult, kind: "live-review" | "ending-cleanup") {
    if (key !== issuance || !mainCustodians.has(core) || !expectations.has(expectation))
      throw new Error("Reply review hold has no actual private Core/expectation issuer.");
    this.kind = kind;
    reviewHoldRecords.set(this, { core, originalCore: new WeakRef(core), expectation: new WeakRef(expectation),
      originalResult: new WeakRef(result), kind, releasing: false, settled: false });
    Object.freeze(this);
  }
}

type OutputHeader = Pick<BrainDocument, "config" | "name" | "updatedAt">;
type HeaderParticipant = NonDesktopChatOutputParticipant | DesktopAdmissionIntegrity;
type ReadIntegrityGuard = { require(): void; close(): void };
interface HeaderAlias {
  result: ChatResult; brain: BrainDocument; old: OutputHeader;
  full: { require(): void }; header: { readonly signature: string; require(): void }; invariant: { require(): void };
}
interface HeaderTransitionState {
  scope: ChatOutputHeaderTransition; window: ChatOutputIntegrityWindow; lease: HostReceiveRamLease;
  result: ChatResult; expectation: ChatOutputReceiveExpectation; aliases: HeaderAlias[];
  participants: ReadonlySet<HeaderParticipant>; headerOwners: ReadonlySet<object>;
  saved: OutputHeader; next: OutputHeader; savedGuard: { require(): void }; nextGuard: { require(): void };
  requireSavedReview(): void; phase: "preparing" | "assigning" | "rebind" | "finishing";
}

/** This exact callback-free transition is issued only after its real header
 * copy was admitted. It is not a generic source-reset/rebaseline permission. */
export class ChatOutputHeaderTransition {
  constructor(key: object, private readonly core: MainChatResultCustody, private readonly lease: HostReceiveRamLease) {
    if (key !== issuance || !mainCustodians.has(core) || !(lease instanceof HostReceiveRamLease))
      throw new Error("Reply header transition has no actual admitted Core issuer.");
    headerTransitions.add(this); Object.freeze(this);
  }
  require(core: MainChatResultCustody, participant: HeaderParticipant): HeaderTransitionState["phase"] {
    if (!headerTransitions.has(this) || this.core !== core) throw new Error("Reply header transition has another actual Core.");
    this.lease.requireHeld(); return core.requireHeaderTransition(this, participant);
  }
  hasHeaderOwner(core: MainChatResultCustody, participant: HeaderParticipant, owner: object): boolean {
    this.require(core, participant); return core.headerTransitionOwnsHeader(this, participant, owner);
  }
}

/** Original-result integrity for an actual desktop admission, not a fabricated
 * non-desktop participant. Invalid signatures remain owned across retries. */
class DesktopAdmissionIntegrity {
  #active = true; #invalid = false; #attempts = 0;
  #leases = new Set<HostReceiveRamLease>();
  #guard: ReadIntegrityGuard;
  #ticket?: { scope: ChatOutputHeaderTransition; original: ReadIntegrityGuard; invariant: ReadIntegrityGuard;
    next?: ReadIntegrityGuard; originalClosed: boolean; invariantClosed: boolean };
  constructor(key: object, readonly core: MainChatResultCustody, readonly result: ChatResult, readonly pid: number,
    private readonly source: ChatOutputReceiveSource) {
    if (key !== issuance || !mainCustodians.has(core) || !(source instanceof ChatOutputReceiveSource))
      throw new Error("Desktop integrity requires its actual Core/result issuer.");
    desktopIntegrityRecords.add(this);
    this.#guard = this.#capture(); Object.freeze(this);
  }
  #owner(): void {
    if (!desktopIntegrityRecords.has(this) || !this.#active) throw new Error("Desktop integrity has no active original admission owner.");
    this.core.requireIntegrityResult(this.result);
  }
  #capture(scope?: ChatOutputHeaderTransition, invariant = false): ReadIntegrityGuard {
    this.#owner();
    if (scope) scope.require(this.core, this);
    const window = this.source.borrowIntegrityWindow();
    try {
      const headers = invariant && scope ? Object.freeze({ has: (owner: object) => scope.hasHeaderOwner(this.core, this, owner) }) : undefined;
      const guard = captureBoundedChatOutputProjection(this.result, window.workspaceBytes, () => {
        this.#owner(); window.require(this.source);
      }, headers);
      return Object.freeze({ require: () => guard.require(), close: () => window.close() });
    } catch (error) { window.close(); throw error; }
  }
  requireHeaderBaseline(core: MainChatResultCustody): void {
    if (core !== this.core) throw new Error("Desktop integrity has another header owner.");
    this.validate();
  }
  validate(): void {
    this.#owner();
    if (this.#ticket) throw new Error("Desktop copy awaits its exact retained header transition.");
    try { this.#guard.require(); this.#invalid = false; }
    catch (error) { this.#invalid = true; throw error; }
  }
  beginAttempt(key: object): void {
    if (key !== issuance) throw new Error("Desktop admission has another attempt issuer.");
    this.validate(); this.#attempts++;
  }
  endAttempt(key: object): void {
    if (key !== issuance || !this.#attempts) throw new Error("Desktop admission cannot retire another attempt.");
    this.#attempts--;
  }
  addLease(key: object, lease: HostReceiveRamLease): void {
    if (key !== issuance || !this.#attempts || !(lease instanceof HostReceiveRamLease)) throw new Error("Desktop integrity cannot bind an unissued copy lease.");
    this.#leases.add(lease);
  }
  removeLease(key: object, lease: HostReceiveRamLease): void {
    if (key !== issuance) throw new Error("Desktop integrity cannot retire another copy association.");
    this.#leases.delete(lease);
  }
  closeIfUnused(key: object): boolean {
    if (key !== issuance) throw new Error("Desktop integrity cleanup has another issuer.");
    if (this.#attempts || this.#leases.size || this.#ticket) return false;
    try { this.validate(); } catch { return false; } // Original invalid signature stays pinned, never reset.
    if (this.#invalid) return false;
    this.#guard.close(); this.#active = false; return true;
  }
  prepareHeaderTransition(scope: ChatOutputHeaderTransition): void {
    const phase = scope.require(this.core, this);
    if (this.#ticket) {
      if (this.#ticket.scope !== scope) throw new Error("Desktop integrity retains another header transition.");
      if (this.#ticket.invariantClosed) this.#ticket.next!.require(); else this.#ticket.invariant.require();
      return;
    }
    if (phase !== "preparing") throw new Error("Desktop integrity cannot rebaseline an unowned header assignment.");
    this.validate();
    this.#ticket = { scope, original: this.#guard, invariant: this.#capture(scope, true), originalClosed: false, invariantClosed: false };
  }
  rebindHeaderTransition(scope: ChatOutputHeaderTransition): void {
    if (scope.require(this.core, this) !== "rebind") throw new Error("Desktop integrity is outside its exact header rebind.");
    const ticket = this.#ticket;
    if (!ticket || ticket.scope !== scope) throw new Error("Desktop integrity has no exact retained header ticket.");
    if (!ticket.invariantClosed) ticket.invariant.require();
    ticket.next ??= this.#capture(scope); ticket.next.require(); this.#guard = ticket.next;
    if (!ticket.originalClosed) { ticket.original.close(); ticket.originalClosed = true; }
  }
  finishHeaderTransition(scope: ChatOutputHeaderTransition): void {
    if (scope.require(this.core, this) !== "finishing") throw new Error("Desktop integrity is outside its exact header finish.");
    const ticket = this.#ticket;
    if (!ticket || ticket.scope !== scope || !ticket.next || !ticket.originalClosed) throw new Error("Desktop integrity has not rebound its exact header.");
    ticket.next.require();
    if (!ticket.invariantClosed) { ticket.invariant.close(); ticket.invariantClosed = true; }
  }
  releaseHeaderTransition(scope: ChatOutputHeaderTransition): void {
    if (scope.require(this.core, this) !== "finishing") throw new Error("Desktop integrity cannot release another header phase.");
    const ticket = this.#ticket;
    if (!ticket || ticket.scope !== scope || !ticket.invariantClosed || !ticket.originalClosed || this.#guard !== ticket.next)
      throw new Error("Desktop integrity retains an unfinished header ticket.");
    this.#ticket = undefined; this.#invalid = false;
  }
}

function requireWritableOutputHeader(brain: BrainDocument, brainId: string): void {
  if (brain.id !== brainId || ![Object.prototype, null].includes(Object.getPrototypeOf(brain)))
    throw new Error("Reviewed reply header cannot replace a foreign or non-data brain.");
  for (const field of ["config", "name", "updatedAt"]) {
    const descriptor = Object.getOwnPropertyDescriptor(brain, field);
    if (descriptor ? !("value" in descriptor) || !descriptor.writable : !Object.isExtensible(brain))
      throw new Error("Reviewed reply header is not an actual writable data header.");
  }
}
const outputHeader = (brain: OutputHeader): OutputHeader => ({ config: brain.config, name: brain.name, updatedAt: brain.updatedAt });

/** Real Main body+intents/receive lifetime. No serialized target can issue it. */
export class MainChatResultCustody {
  #result: ChatResult;
  #known = new WeakSet<object>();
  #knownRefs = new Set<WeakRef<ChatResult>>();
  #headerTransition?: HeaderTransitionState;
  #desktopIntegrity = new Set<DesktopAdmissionIntegrity>();
  #desktopIntegrityByResult = new WeakMap<ChatResult, Map<number, DesktopAdmissionIntegrity>>();
  #desktopIntegrityLeases = new Map<HostReceiveRamLease, DesktopAdmissionIntegrity>();
  #desktopSinks = new Set<ChatOutputDesktopSink>();
  #desktopPublications = new Set<ChatOutputDesktopPublication>();
  #nonDesktopParticipants = new Set<NonDesktopChatOutputParticipant>();
  #closedNonDesktopParticipants = new WeakSet<NonDesktopChatOutputParticipant>();
  #mainCopies = new WeakMap<HostReceiveRamLease, NonDesktopChatOutputParticipant>();
  #retiredDesktopSinks = new WeakSet<ChatOutputDesktopSink>();
  #closedDesktopPublications = new WeakSet<ChatOutputDesktopPublication>();
  #copies = new Set<HostReceiveRamLease>();
  #retiredCopies = new WeakSet<HostReceiveRamLease>();
  #unusedCopies = new Set<HostReceiveRamLease>();
  #agentParentOutputs = new Map<AgentParentOutputScope, {
    readonly result: ChatResult;
    readonly binding: ReturnType<AgentParentOutputScope["adoption"]>;
    adopted: boolean;
  }>();
  #pendingAgentParentOutputs = new Map<AgentParentOutputScope, ChatResult>();
  #reviewLifetimes = new Set<ChatOutputReviewHold>();
  #agentParentOutputReceipts = new WeakMap<AgentParentOutputScope, {
    readonly result: WeakRef<ChatResult>;
    retired: boolean;
  }>();
  #agentParentLeaseOwners = new WeakMap<HostReceiveRamLease, AgentParentOutputScope>();
  #agentParentOutputRetiring?: AgentParentOutputScope;
  #workerReceipted = false;
  #receiveRetired = false;
  #storageClosed = false;
  #productionClosed = false;
  #terminalDesktopClosed = false;
  #ending = false;
  #ended = false;
  #workerPid: number;
  #replyIdentity: Readonly<{ messageId: string; content: string; traceId: string }>;
  #finish?: Promise<void>;
  #permit?: ChatOutputConfigurationApplyPermit;
  #desktopProcesses = new WeakMap<HostReceiveRamLease, { pid: number; birth: string }>();
  constructor(key: object, private readonly input: MainCustodyInput) {
    if (key !== issuance || !(input.source instanceof ChatOutputReceiveSource) || !(input.storage instanceof HostResultStorageLease) ||
        !(input.expectation instanceof ChatOutputReceiveExpectation) || !(input.engine instanceof EngineSupervisor) || !(input.registry instanceof SharedResourceRegistry))
      throw new Error("Main chat result requires its actual received/durable/root resource custodians.");
    input.source.requireResult(input.rawWorkerResult); input.storage.requirePublished(input.source);
    input.expectation.requireCompletedDelivery(input.source.target);
    input.source.requireReplyProjection(input.result.brainMessage.id, input.result.brainMessage.content, input.result.trace.id);
    if (input.result.brain.id !== input.source.target.brainId) throw new Error("Main chat projection changed its actual brain owner.");
    const pid = input.engine.pidForBrain(input.source.target.brainId);
    if (!Number.isSafeInteger(pid) || pid === process.pid) throw new Error("Main chat result lost its actual loaded Worker.");
    this.#workerPid = pid!; this.#result = input.result;
    this.#replyIdentity = Object.freeze({ messageId: input.result.brainMessage.id, content: input.result.brainMessage.content, traceId: input.result.trace.id });
    this.#known.add(input.result); this.#knownRefs.add(new WeakRef(input.result)); mainCustodians.add(this); mainResults.set(input.result, this);
  }
  delivery(): Readonly<ChatOutputDelivery> { this.require(); return this.input.source.target; }
  requireMainOnlyBudgetRecovery(expectation: ChatOutputReceiveExpectation): void {
    if (!mainCustodians.has(this) || this.#ended || this.input.expectation !== expectation || !this.#workerReceipted)
      throw new Error("Main-only reply RAM recovery awaits this exact custodian's actual Worker host receipt.");
  }
  requireBudgetResult(result: ChatResult, expectation: ChatOutputReceiveExpectation): void {
    if (!this.#ending) { this.requireIntegrityResult(result); if (this.input.expectation !== expectation) throw new Error("Reply RAM recovery has another actual source."); return; }
    this.requireMainOnlyBudgetRecovery(expectation);
    if (!this.#known.has(result) || mainResults.get(result) !== this || result.brainMessage.id !== this.#replyIdentity.messageId ||
        result.brainMessage.content !== this.#replyIdentity.content || result.trace.id !== this.#replyIdentity.traceId)
      throw new Error("Reply RAM cleanup cannot bind a copied or changed original result.");
  }
  outputBudgetNeedsWorker(expectation: ChatOutputReceiveExpectation): boolean {
    if (!mainCustodians.has(this) || this.#ended || this.input.expectation !== expectation)
      throw new Error("Reply RAM stage has no actual original custodian.");
    return !this.#workerReceipted;
  }
  /** Pin BEFORE the review's first asynchronous preparation. Each nested
   * accepted review has its own actual hold, not a shared boolean/reforged ID. */
  holdReviewedOutput(expectation: ChatOutputReceiveExpectation): ChatOutputReviewHold {
    if (!mainCustodians.has(this) || this.#ended || this.input.expectation !== expectation || !expectations.has(expectation))
      throw new Error("Reply review requires this actual Core's current issued expectation.");
    this.requireBudgetResult(this.#result, expectation);
    const kind = this.#ending ? "ending-cleanup" : "live-review";
    const hold = new ChatOutputReviewHold(issuance, this, expectation, this.#result, kind);
    if (kind === "live-review") this.#reviewLifetimes.add(hold);
    return hold;
  }
  /** Exact same-hold ACK retry only: no source/lease/epoch read after resource
   * retirement. Live release awaits real finish; ending cleanup acknowledges
   * only its review receipt and never self-awaits the original writer waiter. */
  async releaseReviewedOutput(hold: ChatOutputReviewHold): Promise<void> {
    const held = reviewHoldRecords.get(hold);
    if (!(hold instanceof ChatOutputReviewHold) || !held || !mainCustodians.has(this) ||
        held.originalCore.deref() !== this || held.expectation.deref() !== this.input.expectation)
      throw new Error("Reply review release has another actual private hold/Core owner.");
    if (held.settled) return;
    if (held.attempt) return held.attempt;
    const attempt = (async () => {
      if (held.kind === "live-review") {
        if (!held.releasing && !this.#reviewLifetimes.has(hold))
          throw new Error("Reply review retains an unknown original live registration.");
        // Retain this fixed release intent before a deletion/finish ACK can
        // fail. Other actual holds still prevent every final-copy boundary.
        held.releasing = true; this.#reviewLifetimes.delete(hold);
        if (!this.#ended) await this.maybeFinish();
      } else {
        // Already-ending cleanup is NOT retroactive producer custody and is
        // NOT a promise that Core has finished. Its original caller owns that
        // separate existing completion, possibly queued on this brain writer.
        held.releasing = true;
      }
      held.settled = true; held.core = undefined;
    })();
    held.attempt = attempt;
    try { await attempt; }
    finally { if (held.attempt === attempt) held.attempt = undefined; }
  }
  private require(): void {
    if (!mainCustodians.has(this) || this.#ended || this.#ending) throw new Error("Main chat result has no open issued copy custody.");
    this.input.source.require();
    if (this.#headerTransition) throw new Error("Reply publication awaits its exact admitted header transition.");
  }
  requireResult(result: ChatResult): void {
    this.require();
    this.requireIntegrityResult(result);
  }
  /** Read-only known-result proof. This grants no copy/publication permission
   * while an exact header transition remains retained. */
  requireIntegrityResult(result: ChatResult): void {
    if (!mainCustodians.has(this) || this.#ended || this.#ending) throw new Error("Main chat integrity has no open issued source.");
    this.input.source.require();
    if (!this.#known.has(result) || mainResults.get(result) !== this) throw new Error("Main chat copy cannot bind a copied or different result object.");
    this.input.source.requireReplyProjection(result.brainMessage.id, result.brainMessage.content, result.trace.id);
  }
  private async reserveCopy(result: ChatResult, forecast: number, requireCurrent: () => void,
    measure = this.input.memoryReading, desktopIntegrity?: DesktopAdmissionIntegrity): Promise<HostReceiveRamLease> {
    this.requireResult(result);
    const current = () => {
      this.requireResult(result); requireCurrent();
      if (this.input.engine.pidForBrain(this.input.source.target.brainId) !== this.#workerPid)
        throw new Error("Main chat copy lost its actual original loaded Worker owner.");
    };
    current();
    const lease = await this.input.registry.reserveHostReceive(this.input.source.target.brainId, this.#workerPid, 0, forecast, measure, current);
    this.#copies.add(lease);
    if (desktopIntegrity) {
      desktopIntegrity.addLease(issuance, lease); this.#desktopIntegrityLeases.set(lease, desktopIntegrity);
    }
    try { current(); return lease; }
    catch (error) {
      this.#unusedCopies.add(lease);
      try { await this.retryUnusedCopies(); } catch { /* Exact unused allocation stays owned for a finite retry. */ }
      throw error;
    }
  }
  private async retryUnusedCopies(): Promise<void> {
    for (const lease of this.#unusedCopies) {
      await lease.endAllocationPhase();
      this.#unusedCopies.delete(lease); this.#copies.delete(lease); this.#desktopProcesses.delete(lease);
      const integrity = this.#desktopIntegrityLeases.get(lease);
      if (integrity) {
        integrity.removeLease(issuance, lease); this.#desktopIntegrityLeases.delete(lease); this.releaseDesktopIntegrityIfUnused(integrity);
      }
    }
  }
  /** A sink has not escaped its issuer: no rich payload/receipt was published.
   * Only the exact issued desktop allocation with no attached sink may retire. */
  async retireUnusedDesktopCopy(lease: HostReceiveRamLease): Promise<void> {
    if (!mainCustodians.has(this) || !this.#copies.has(lease) || !this.#desktopProcesses.has(lease) ||
        [...this.#desktopSinks].some(sink => sink.holdsAllocation(lease, this)))
      throw new Error("Desktop cleanup cannot retire another or already-published copy.");
    this.#unusedCopies.add(lease); await this.retryUnusedCopies();
  }
  async admitDesktopCopy(result: ChatResult, actualSenderPid: number, requireCurrent: () => void): Promise<HostReceiveRamLease> {
    this.requireResult(result);
    if (this.#productionClosed || !Number.isSafeInteger(actualSenderPid) || actualSenderPid < 1 || actualSenderPid === process.pid)
      throw new Error("Desktop copy requires its actual open publication and renderer process.");
    let byPid = this.#desktopIntegrityByResult.get(result);
    if (!byPid) { byPid = new Map(); this.#desktopIntegrityByResult.set(result, byPid); }
    let integrity = byPid.get(actualSenderPid);
    if (!integrity) {
      integrity = new DesktopAdmissionIntegrity(issuance, this, result, actualSenderPid, this.input.source);
      byPid.set(actualSenderPid, integrity); this.#desktopIntegrity.add(integrity);
    }
    // Original signature BEFORE even the unused-copy cleanup callback. A
    // rejected source is deliberately NOT freshly baselined on a retry.
    integrity.beginAttempt(issuance);
    let lease: HostReceiveRamLease | undefined;
    try {
    await this.retryUnusedCopies(); integrity.validate();
    // Graph values are already owned by this real projection/receive frame;
    // the new IPC/renderer copies receive their own allocation forecast.
    const forecast = chatResultCopyForecast(result);
    let birth: string | undefined;
    const current = () => {
      requireCurrent(); integrity!.validate();
      if (chatResultCopyForecast(result) > forecast) throw new Error("Desktop chat result grew during its actual copy admission.");
    };
    lease = await this.reserveCopy(result, forecast, current, async () => {
      const reading = await this.input.memoryReading();
      const actual = requireIssuedGlobalResidency(reading.residency).familyBirths[String(actualSenderPid)];
      if (!actual || birth !== undefined && actual !== birth) throw new Error("Desktop chat copy requires its actual observed renderer process birth.");
      birth = actual; return reading;
    }, integrity);
    if (!birth) throw new Error("Desktop chat copy has no actual renderer birth observation.");
    this.#desktopProcesses.set(lease, { pid: actualSenderPid, birth });
    // The real sink keeps this issued token through adoption/discard and a
    // newer global Main-inclusive RSS sample. No `delivered` flag ends it.
    return lease;
    } catch (error) {
      if (lease) {
        this.#unusedCopies.add(lease);
        try { await this.retryUnusedCopies(); } catch { /* Exact unused allocation remains owned. */ }
      }
      throw error;
    } finally {
      integrity.endAttempt(issuance); this.releaseDesktopIntegrityIfUnused(integrity);
    }
  }
  private releaseDesktopIntegrityIfUnused(integrity: DesktopAdmissionIntegrity): void {
    if (!this.#desktopIntegrity.has(integrity) || !integrity.closeIfUnused(issuance)) return;
    this.#desktopIntegrity.delete(integrity);
    const byPid = this.#desktopIntegrityByResult.get(integrity.result);
    if (byPid?.get(integrity.pid) === integrity) byPid.delete(integrity.pid);
  }
  desktopCopyProcessBirth(lease: HostReceiveRamLease, actualSenderPid: number): string {
    this.require(); lease.requireHeld();
    const actual = this.#desktopProcesses.get(lease);
    if (!actual || actual.pid !== actualSenderPid || !this.#copies.has(lease)) throw new Error("Desktop chat copy has another actual allocation/process source.");
    return actual.birth;
  }
  async replaceResultBrain(result: ChatResult, brain: BrainDocument): Promise<ChatResult> {
    this.requireResult(result);
    if (this.#productionClosed || brain.id !== this.input.source.target.brainId) throw new Error("Chat result replacement changed its actual open brain owner.");
    // This is only the actual shallow record/reference copy. The later full
    // graph IPC clone has a separate result-sized reservation above.
    await this.reserveCopy(result, 65536, () => { if (brain.id !== result.brain.id) throw new Error("Chat result brain replacement drifted during admission."); });
    const next = { ...result, brain };
    this.#known.add(next); this.#knownRefs.add(new WeakRef(next)); mainResults.set(next, this); this.#result = next;
    return next;
  }
  /** Final host action/turn metadata gets a new admitted Main record, under
   * this SAME source custodian. Already-published reply records stay intact. */
  async replaceResultPresentation(result: ChatResult, presentation: Pick<ChatResult, "actionEvents" | "turnMetadata">): Promise<ChatResult> {
    this.requireResult(result);
    if (this.#productionClosed) throw new Error("Chat result presentation has no open original producer.");
    const additions = { ...(presentation.actionEvents?.length ? { actionEvents: presentation.actionEvents } : {}),
      ...(presentation.turnMetadata !== undefined ? { turnMetadata: presentation.turnMetadata } : {}) };
    if (!Object.keys(additions).length) return result;
    // A new alias cannot bless a graph that an earlier actual copy rejected.
    for (const participant of this.headerParticipants()) participant.requireHeaderBaseline(this);
    const window = this.input.source.borrowIntegrityWindow();
    try {
      const current = (): void => {
        this.requireResult(result); window.require(this.input.source);
        if (this.#productionClosed) throw new Error("Chat result presentation producer closed during admission.");
      };
      const original = captureBoundedChatOutputProjection(result, window.workspaceBytes, current);
      const metadata = captureBoundedChatOutputProjection(additions, window.workspaceBytes, current);
      const unchanged = (): void => { current(); original.require(); metadata.require(); };
      // Final host metadata needs its own snapshot: an Ask action can change
      // later without changing this already-admitted reply. No neural body or
      // original result is cloned; renderer/network copies remain separate.
      await this.reserveCopy(result, Math.max(65536, chatResultCopyForecast(additions)), unchanged);
      unchanged();
      const copied = structuredClone(additions);
      unchanged();
      const next = { ...result, ...copied };
      this.#known.add(next); this.#knownRefs.add(new WeakRef(next)); mainResults.set(next, this); this.#result = next;
      return next;
    } finally { window.close(); }
  }
  /** A reviewed configuration changes only future presentation headers. The
   * original result identity/body/actions and already-sent IPC copies stay as
   * they were; only this newly admitted in-process header copy is assigned. */
  async refreshKnownResultConfiguration(result: ChatResult, expectation: ChatOutputReceiveExpectation,
    saved: Pick<BrainDocument, "id" | "config" | "name" | "updatedAt">, requireSavedReview: () => void): Promise<void> {
    if (!mainCustodians.has(this) || this.input.expectation !== expectation || !this.#known.has(result) || mainResults.get(result) !== this)
      throw new Error("Reply header refresh has another actual original custodian.");
    if (this.#headerTransition) {
      const held = this.#headerTransition;
      if (held.result !== result || held.expectation !== expectation || saved.id !== this.input.source.target.brainId)
        throw new Error("Reply header transition retains a different original source.");
      requireSavedReview();
      try { this.finishHeaderTransition(held); }
      finally { if (this.#headerTransition !== held) held.window.close(); }
      return;
    }
    // Cleanup is not a new producer. In particular, do not reopen the source
    // after its read workspace has begun retiring.
    if (this.#ending || this.#ended || this.#productionClosed) return;
    this.requireResult(result); requireSavedReview();
    // Never capture a new header invariant from a graph already rejected by
    // an existing desktop/internal owner. Restoration must match ORIGINAL
    // evidence before a reviewed header can be admitted/rebound.
    for (const participant of this.headerParticipants()) participant.requireHeaderBaseline(this);
    if (saved.id !== this.input.source.target.brainId) throw new Error("Reviewed reply header has another brain owner.");
    const window = this.input.source.borrowIntegrityWindow();
    try {
    const current = () => { this.requireIntegrityResult(result); requireSavedReview(); window.require(this.input.source); };
    // This bounded list contains borrowed references/digests only during the
    // read scan. Persistent alias registration uses WeakRefs, not rich docs.
    const aliases: HeaderAlias[] = [], headerOwners = new Set<object>();
    const aliasLimit = Math.floor((window.workspaceBytes - 262144) / 4096);
    const savedHeader = outputHeader(saved), guardBytes = Math.max(133120, window.workspaceBytes - 262144);
    const savedGuard = captureBoundedChatOutputProjection(savedHeader, guardBytes, current);
    for (const reference of this.#knownRefs) {
      const alias = reference.deref();
      if (!alias) { this.#knownRefs.delete(reference); continue; }
      if (aliases.length >= aliasLimit) throw new Error("Reply header aliases exceed the held bounded integrity workspace.");
      this.requireResult(alias); requireWritableOutputHeader(alias.brain, saved.id); headerOwners.add(alias.brain);
      const value = outputHeader(alias.brain);
      aliases.push({ result: alias, brain: alias.brain, old: value, header: captureBoundedChatOutputProjection(value, guardBytes, current),
        full: captureBoundedChatOutputProjection(alias, guardBytes, current), invariant: { require() { throw new Error("Header invariant has not been captured."); } } });
    }
    for (const alias of aliases) alias.invariant = captureBoundedChatOutputProjection(alias.result, guardBytes, current, headerOwners);
    const requireAliases = () => {
      current(); savedGuard.require();
      let index = 0;
      for (const reference of this.#knownRefs) {
        const alias = reference.deref(); if (!alias) continue;
        const old = aliases[index++];
        if (!old || old.result !== alias || alias.brain !== old.brain || alias.brain.config !== old.old.config || alias.brain.name !== old.old.name || alias.brain.updatedAt !== old.old.updatedAt)
          throw new Error("Actual reply header aliases changed during reviewed copy admission.");
        this.requireResult(alias); requireWritableOutputHeader(alias.brain, saved.id); old.header.require(); old.full.require();
      }
      if (index !== aliases.length) throw new Error("Actual reply header aliases changed during reviewed copy admission.");
    };
    requireAliases();
    if (aliases.every(alias => alias.header.signature === savedGuard.signature)) return;
    const forecast = chatResultCopyForecast(savedHeader);
    const lease = await this.reserveCopy(result, forecast, requireAliases);
    requireAliases();
    const next = { ...savedHeader, config: structuredClone(savedHeader.config) };
    requireAliases();
    if (this.#nonDesktopParticipants.size + this.#desktopIntegrity.size > aliasLimit)
      throw new Error("Reply participants exceed the actual bounded header-transition workspace.");
    const scope = new ChatOutputHeaderTransition(issuance, this, lease);
    const state: HeaderTransitionState = { scope, window, lease, result, expectation, aliases, headerOwners,
      participants: new Set(this.headerParticipants()), saved: savedHeader, next, savedGuard,
      nextGuard: captureBoundedChatOutputProjection(next, guardBytes, current), requireSavedReview, phase: "preparing" };
    this.#headerTransition = state;
    this.finishHeaderTransition(state);
    } finally { if (this.#headerTransition?.window !== window) window.close(); }
  }
  private *headerParticipants(): Generator<HeaderParticipant> { yield* this.#nonDesktopParticipants; yield* this.#desktopIntegrity; }
  requireHeaderTransition(scope: ChatOutputHeaderTransition, participant: HeaderParticipant): HeaderTransitionState["phase"] {
    const held = this.#headerTransition;
    if (!held || held.scope !== scope || !headerTransitions.has(scope) || !held.participants.has(participant) ||
        !(participant instanceof NonDesktopChatOutputParticipant ? this.#nonDesktopParticipants.has(participant) :
          desktopIntegrityRecords.has(participant) && this.#desktopIntegrity.has(participant)) || !this.#copies.has(held.lease))
      throw new Error("Reply header transition cannot bind another actual participant/copy lease.");
    this.requireIntegrityResult(participant.result); held.window.require(this.input.source); return held.phase;
  }
  headerTransitionOwnsHeader(scope: ChatOutputHeaderTransition, participant: HeaderParticipant, owner: object): boolean {
    this.requireHeaderTransition(scope, participant); return this.#headerTransition!.headerOwners.has(owner);
  }
  private finishHeaderTransition(held: HeaderTransitionState): void {
    if (this.#headerTransition !== held) throw new Error("Reply header transition lost its exact retained owner.");
    this.requireIntegrityResult(held.result); held.requireSavedReview(); held.window.require(this.input.source); held.lease.requireHeld();
    held.savedGuard.require(); held.nextGuard.require();
    if (this.#nonDesktopParticipants.size + this.#desktopIntegrity.size !== held.participants.size ||
        [...this.headerParticipants()].some(participant => !held.participants.has(participant)))
      throw new Error("Reply header transition changed its actual registered participants.");
    let index = 0;
    for (const reference of this.#knownRefs) {
      const actual = reference.deref(); if (!actual) continue;
      const alias = held.aliases[index++];
      if (!alias || alias.result !== actual || actual.brain !== alias.brain)
        throw new Error("Reply header transition changed its actual known aliases.");
      requireWritableOutputHeader(actual.brain, this.input.source.target.brainId); alias.invariant.require(); alias.header.require();
      for (const key of ["config", "name", "updatedAt"] as const) {
        if (actual.brain[key] !== alias.old[key] && actual.brain[key] !== held.next[key])
          throw new Error("Reply header transition found an unauthorized old/new header value.");
      }
      if (held.phase === "preparing") alias.full.require();
    }
    if (index !== held.aliases.length) throw new Error("Reply header transition changed its actual known aliases.");
    for (const participant of held.participants) participant.prepareHeaderTransition(held.scope);
    // No await or resource callback from here through assignment/rebind.
    held.phase = "assigning";
    for (const alias of held.aliases) {
      alias.brain.config = held.next.config; alias.brain.name = held.next.name; alias.brain.updatedAt = held.next.updatedAt;
    }
    held.phase = "rebind";
    for (const participant of held.participants) participant.rebindHeaderTransition(held.scope);
    held.phase = "finishing";
    for (const participant of held.participants) participant.finishHeaderTransition(held.scope);
    for (const participant of held.participants) participant.releaseHeaderTransition(held.scope);
    this.#headerTransition = undefined;
  }
  attachDesktopSink(sink: ChatOutputDesktopSink): void {
    this.require();
    if (!(sink instanceof ChatOutputDesktopSink) || this.#productionClosed || this.#terminalDesktopClosed) throw new Error("Chat copy has no actual current desktop sink.");
    sink.requireResult(this.#result, this);
    let bound = false;
    for (const [lease, integrity] of this.#desktopIntegrityLeases) if (sink.holdsAllocation(lease, this)) {
      integrity.validate(); bound = true; break;
    }
    if (!bound) throw new Error("Desktop sink has no exact retained original admission integrity owner.");
    this.#desktopSinks.add(sink);
  }
  attachDesktopPublication(publication: ChatOutputDesktopPublication): void {
    this.require();
    if (!(publication instanceof ChatOutputDesktopPublication) || this.#productionClosed || this.#terminalDesktopClosed) throw new Error("Chat copy has no actual open desktop publication.");
    publication.requireResult(this.#result, this); this.#desktopPublications.add(publication);
  }
  async closeDesktopPublication(publication: ChatOutputDesktopPublication): Promise<void> {
    if (!(publication instanceof ChatOutputDesktopPublication)) throw new Error("Chat result cannot close another publication.");
    publication.requireClosed(this);
    if (this.#closedDesktopPublications.has(publication)) {
      if (this.#ended) return;
      await this.maybeFinish(); return;
    }
    this.require();
    if (!this.#desktopPublications.has(publication))
      throw new Error("Chat result cannot close another publication.");
    this.#desktopPublications.delete(publication); this.#closedDesktopPublications.add(publication);
    if (publication.isTerminal(this)) this.#terminalDesktopClosed = true;
    // Adopting an early saved-reply event must not close the still-open
    // terminal result producer while action learning is finishing.
    if (this.#terminalDesktopClosed && !this.#desktopPublications.size) this.#productionClosed = true;
    await this.maybeFinish();
  }
  async desktopSinkRetired(sink: ChatOutputDesktopSink): Promise<void> {
    if (!(sink instanceof ChatOutputDesktopSink)) throw new Error("Chat result cannot retire another desktop sink.");
    sink.requireRetired(this);
    if (this.#retiredDesktopSinks.has(sink)) {
      if (this.#ended) return;
      await this.maybeFinish(); return;
    }
    this.require();
    if (!this.#desktopSinks.has(sink)) throw new Error("Chat result cannot retire another desktop sink.");
    this.#desktopSinks.delete(sink); this.#retiredDesktopSinks.add(sink);
    for (const [lease, integrity] of this.#desktopIntegrityLeases) if (sink.holdsAllocation(lease, this)) {
      integrity.removeLease(issuance, lease); this.#desktopIntegrityLeases.delete(lease); this.releaseDesktopIntegrityIfUnused(integrity);
    }
    await this.maybeFinish();
  }
  async acknowledgeWorker(): Promise<void> {
    this.require(); this.input.storage.requirePublished(this.input.source);
    if (!this.#workerReceipted) {
      await this.input.engine.acknowledgeChatOutputDelivery(this.input.source.target, this.input.source.brainDirectory, new AbortController().signal);
      this.#workerReceipted = true;
    }
    await this.maybeFinish();
  }
  attachNonDesktopParticipant(participant: NonDesktopChatOutputParticipant): void {
    this.require();
    if (!(participant instanceof NonDesktopChatOutputParticipant) || this.#productionClosed)
      throw new Error("Non-desktop output cannot attach to a closed or foreign producer.");
    participant.require(this); this.#nonDesktopParticipants.add(participant);
  }
  /** Integrity before FIRST new-copy admission, borrowing only the actual
   * still-held original read workspace. No copy or renderer grant is issued. */
  borrowIntegrityGuard(participant: NonDesktopChatOutputParticipant, value: unknown,
    transition?: ChatOutputHeaderTransition, nonHeaderInvariant = false): { require(): void; close(): void } {
    if (transition) transition.require(this, participant); else this.require();
    if (!(participant instanceof NonDesktopChatOutputParticipant) || !this.#nonDesktopParticipants.has(participant))
      throw new Error("Main integrity read has no registered private participant.");
    participant.requireIntegrityValue(this, value, transition);
    if (nonHeaderInvariant && (!transition || this.#headerTransition?.scope !== transition))
      throw new Error("Non-header integrity requires its exact private admitted transition.");
    const window = this.input.source.borrowIntegrityWindow();
    try {
      const guard = captureBoundedChatOutputProjection(value, window.workspaceBytes, () => {
        this.requireIntegrityResult(participant.result); participant.requireReadCustody(this); window.require(this.input.source);
      }, nonHeaderInvariant ? this.#headerTransition!.headerOwners : undefined);
      return Object.freeze({ require: () => guard.require(), close: () => window.close() });
    } catch (error) { window.close(); throw error; }
  }
  async admitMainCopy(participant: NonDesktopChatOutputParticipant): Promise<HostReceiveRamLease> {
    this.require();
    if (!(participant instanceof NonDesktopChatOutputParticipant) || !this.#nonDesktopParticipants.has(participant))
      throw new Error("Main output copy has no registered private participant.");
    const current = () => {
      this.requireResult(participant.result); participant.allocation(this);
      if (this.input.engine.pidForBrain(this.input.source.target.brainId) !== this.#workerPid)
        throw new Error("Main output copy changed its actual loaded Worker.");
    };
    const spec = participant.allocation(this);
    const lease = await this.input.registry.reserveHostReceive(this.input.source.target.brainId, this.#workerPid,
      0, spec.forecastBytes, this.input.memoryReading, current);
    // Issue actual cleanup ownership BEFORE the last fallible source check.
    this.#copies.add(lease); this.#mainCopies.set(lease, participant); participant.admitted(this, lease);
    current(); return lease;
  }
  async retireMainCopy(participant: NonDesktopChatOutputParticipant, lease: HostReceiveRamLease): Promise<void> {
    if (!(participant instanceof NonDesktopChatOutputParticipant) || this.#mainCopies.get(lease) !== participant)
      throw new Error("Main output cleanup cannot retire another participant's allocation.");
    participant.requireRetirement(this, lease);
    await lease.endAllocationPhase(); this.#copies.delete(lease);
  }
  async closeNonDesktopParticipant(participant: NonDesktopChatOutputParticipant): Promise<void> {
    if (!(participant instanceof NonDesktopChatOutputParticipant)) throw new Error("Main output producer has no issued participant.");
    participant.requireRetirement(this);
    if (this.#closedNonDesktopParticipants.has(participant)) { if (!this.#ended) await this.maybeFinish(); return; }
    this.require();
    if (!this.#nonDesktopParticipants.has(participant)) throw new Error("Main output producer cannot close a different participant.");
    this.#nonDesktopParticipants.delete(participant); this.#closedNonDesktopParticipants.add(participant);
    if (participant.terminal) this.#productionClosed = true;
    await this.maybeFinish();
  }
  /** A real tool producer must hold the parent BEFORE its first reservation.
   * Service installs its authentic pending/result binding before invoking this
   * callback-free attachment. No terminal tuple or allocation is fabricated. */
  attachAgentParentOutput(scope: AgentParentOutputScope): void {
    requireAgentParentOutputScope(scope);
    const result = scope.parentResult;
    this.requireResult(result); scope.requireAttachment(this, result);
    const pending = this.#pendingAgentParentOutputs.get(scope);
    if (pending && pending !== result) throw new Error("Agent producer changed its original attached parent result.");
    if (this.#agentParentOutputs.has(scope)) return; // The same producer already transferred its real tokens.
    if (this.#productionClosed && !pending)
      throw new Error("Agent producer cannot first attach after the actual parent production closed.");
    this.#pendingAgentParentOutputs.set(scope, result);
  }
  /** Transfer only already-admitted parent rows from the actual private tool
   * scope. This synchronously retains their existing tokens; it is NOT a new
   * copy, a second reservation, or a JSON receipt's allocation authority. */
  adoptAgentParentOutput(scope: AgentParentOutputScope, result: ChatResult): void {
    requireAgentParentOutputScope(scope);
    const receipt = this.#agentParentOutputReceipts.get(scope);
    if (receipt?.retired) {
      if (receipt.result.deref() !== result || !this.#known.has(result) || mainResults.get(result) !== this)
        throw new Error("Retired parent agent output has another exact result/Core acknowledgement.");
      return; // Fixed same-owner ACK only; all copy APIs remain closed.
    }
    const prior = this.#agentParentOutputs.get(scope);
    if (prior) {
      if (!mainCustodians.has(this) || this.#ended || prior.result !== result)
        throw new Error("Parent agent output changed its retained adoption identity.");
      if (prior.adopted) {
        // Its tokens/source may already be retiring. Only a pending-fence
        // deletion ACK remains; never re-read a retired lease or old epoch.
        this.#pendingAgentParentOutputs.delete(scope); return;
      }
      // Fixed registration/ACK cleanup only. No new source, epoch, copy or
      // carry-forward permission is inferred from this exact retained record.
      for (const lease of prior.binding.leases) {
        const owner = this.#agentParentLeaseOwners.get(lease);
        if (owner && owner !== scope || this.#copies.has(lease) && owner !== scope)
          throw new Error("Parent agent output found another registered token owner.");
        lease.requireHeld();
      }
      for (const lease of prior.binding.leases) {
        this.#agentParentLeaseOwners.set(lease, scope); this.#copies.add(lease);
      }
      scope.markAdopted(this, result); prior.adopted = true; this.#pendingAgentParentOutputs.delete(scope); return;
    }
    this.requireResult(result);
    if (this.#productionClosed && !this.#pendingAgentParentOutputs.has(scope))
      throw new Error("Parent agent output cannot first attach after the actual copy producer closed.");
    scope.requireAdoption(this, result);
    const binding = scope.adoption(this, result);
    if (!Object.isFrozen(binding) || !Object.isFrozen(binding.leases) || binding.registry !== this.input.registry ||
        binding.brainId !== this.input.source.target.brainId || binding.parentTurnId !== this.input.source.target.turnId ||
        binding.parentWorkerPid !== this.#workerPid || this.input.engine.pidForBrain(binding.brainId) !== this.#workerPid ||
        !Number.isSafeInteger(binding.parentRuntimeEpoch) || binding.parentRuntimeEpoch !== this.input.registry.activeRuntimeEpoch(binding.brainId))
      throw new Error("Parent agent output has another actual Core, Worker, registry or admitted RAM epoch.");
    // Scope's pre-admitted metadata envelope owns this bounded bookkeeping.
    // Validate the complete tuple before registering ANY extant token.
    const exact = new Set<HostReceiveRamLease>();
    for (const lease of binding.leases) {
      const owner = this.#agentParentLeaseOwners.get(lease);
      if (!(lease instanceof HostReceiveRamLease) || exact.has(lease) || owner || this.#copies.has(lease))
        throw new Error("Parent agent output cannot duplicate or adopt a foreign copy allocation.");
      lease.requireHeld(); exact.add(lease);
    }
    const held = { result, binding, adopted: false };
    // Prepare the tiny weak retirement identity while this actual scope's
    // metadata/tokens are still admitted, not after final resource retirement.
    this.#agentParentOutputReceipts.set(scope, { result: new WeakRef(result), retired: false });
    this.#agentParentOutputs.set(scope, held);
    for (const lease of binding.leases) {
      this.#agentParentLeaseOwners.set(lease, scope); this.#copies.add(lease);
    }
    // Keep the registration on an uncertain mark ACK. An exact same-scope
    // retry may settle it; no rollback can strand already transferred rows.
    scope.markAdopted(this, result); held.adopted = true; this.#pendingAgentParentOutputs.delete(scope);
  }
  /** Await only this actual adoption's existing completion work. Other live
   * producers are a no-op here, not a fabricated no-future-copy receipt. */
  async completeAgentParentOutputAdoption(scope: AgentParentOutputScope, result: ChatResult): Promise<void> {
    requireAgentParentOutputScope(scope);
    const held = this.#agentParentOutputs.get(scope), receipt = this.#agentParentOutputReceipts.get(scope);
    if (!mainCustodians.has(this) || !receipt || receipt.result.deref() !== result || !this.#known.has(result) ||
        mainResults.get(result) !== this || this.#pendingAgentParentOutputs.has(scope) ||
        (held ? !held.adopted || held.result !== result : !receipt.retired))
      throw new Error("Parent agent completion has no exact fully acknowledged adoption.");
    if (!this.#ended) await this.maybeFinish();
  }
  /** Exact already-registered ownership only; this permits a fixed mark ACK,
   * never another source read, copy, resource grant or epoch transition. */
  requireAgentParentOutputRegistration(scope: AgentParentOutputScope, result: ChatResult): void {
    requireAgentParentOutputScope(scope);
    const held = this.#agentParentOutputs.get(scope);
    if (!mainCustodians.has(this) || this.#ended || !held || held.result !== result || !this.#known.has(result) ||
        mainResults.get(result) !== this || held.binding.leases.some(lease =>
          this.#agentParentLeaseOwners.get(lease) !== scope || !this.#copies.has(lease)))
      throw new Error("Parent agent output has no exact retained Core/token registration.");
  }
  /** Called by the actual branded scope, solely in Core's lexical final
   * cleanup slot. A caller-held reference or portable receipt cannot end it. */
  requireAgentParentOutputRetirement(scope: AgentParentOutputScope): void {
    requireAgentParentOutputScope(scope);
    const held = this.#agentParentOutputs.get(scope);
    if (!mainCustodians.has(this) || this.#ended || !this.#ending || this.#agentParentOutputRetiring !== scope || !held || !held.adopted ||
        !this.#workerReceipted || !this.#productionClosed || this.#desktopSinks.size || this.#desktopPublications.size ||
        this.#nonDesktopParticipants.size || this.#pendingAgentParentOutputs.size || this.#reviewLifetimes.size ||
        !this.#storageClosed || !this.#receiveRetired ||
        held.binding.leases.some(lease => !this.#retiredCopies.has(lease)))
      throw new Error("Parent agent output retirement awaits its actual no-future-copy Core boundary.");
  }
  /** Exact cleanup/configuration retry after the real production ended. */
  async retryCompletion(): Promise<void> {
    if (!mainCustodians.has(this) || !this.#workerReceipted || !this.#productionClosed || this.#desktopSinks.size || this.#desktopPublications.size ||
        this.#nonDesktopParticipants.size || this.#pendingAgentParentOutputs.size || this.#reviewLifetimes.size)
      throw new Error("Chat completion retry has no actual ended copy/receipt boundary.");
    if (this.#ended) return;
    await this.maybeFinish();
  }
  requireSavedOriginRetirement(expectation: ChatOutputReceiveExpectation): void {
    if (!mainCustodians.has(this) || this.input.expectation !== expectation || !this.#ending || !this.#workerReceipted ||
        !this.#productionClosed || this.#desktopSinks.size || this.#desktopPublications.size || this.#nonDesktopParticipants.size ||
        this.#pendingAgentParentOutputs.size || this.#agentParentOutputs.size || this.#reviewLifetimes.size ||
        !this.#storageClosed || !this.#receiveRetired)
      throw new Error("Saved chat origin retirement awaits the actual no-future-copy Core boundary.");
  }
  private async maybeFinish(): Promise<void> {
    if (!this.#workerReceipted || !this.#productionClosed || this.#desktopSinks.size || this.#desktopPublications.size ||
        this.#nonDesktopParticipants.size || this.#pendingAgentParentOutputs.size || this.#reviewLifetimes.size) return;
    if (this.#finish) return this.#finish;
    this.#ending = true;
    const finish = (async () => {
      // A lost fixed-mark ACK is settled against the actual retained
      // registration BEFORE any of its extant tokens begin retirement.
      for (const [scope, held] of this.#agentParentOutputs) if (!held.adopted) {
        scope.markAdopted(this, held.result); held.adopted = true;
      }
      for (const lease of this.#copies) { await lease.endAllocationPhase(); this.#retiredCopies.add(lease); }
      if (!this.#storageClosed) { await this.input.storage.releaseOpenBacking(); this.#storageClosed = true; }
      if (!this.#receiveRetired) { await this.input.engine.endChatOutputReceive(this.input.source.target); this.#receiveRetired = true; }
      for (const scope of this.#agentParentOutputs.keys()) {
        this.#agentParentOutputRetiring = scope;
        try {
          await scope.retireAdopted(this);
          const receipt = this.#agentParentOutputReceipts.get(scope);
          if (!receipt) throw new Error("Parent agent retirement lost its prepared weak ACK identity.");
          receipt.retired = true; this.#agentParentOutputs.delete(scope);
        }
        finally { this.#agentParentOutputRetiring = undefined; }
      }
      await this.input.expectation.retireSavedOrigin(this);
      this.#permit ??= new ChatOutputConfigurationApplyPermit(issuance, this.input.expectation, this.input.source.target);
      await this.input.finished(this, this.#permit);
      this.#ended = true;
    })();
    this.#finish = finish;
    try { await finish; }
    catch (error) { this.#finish = undefined; throw error; }
  }
}

export function chatOutputCustodyFor(result: unknown): MainChatResultCustody | undefined {
  return result && typeof result === "object" ? mainResults.get(result) : undefined;
}
export function issueMainChatResultCustody(input: MainCustodyInput): MainChatResultCustody {
  return new MainChatResultCustody(issuance, input);
}
