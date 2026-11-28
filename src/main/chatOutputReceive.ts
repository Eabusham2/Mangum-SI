import { constants as bufferConstants } from "node:buffer";
import { createHash } from "node:crypto";
import { isAbsolute } from "node:path";
import { checkedChatOutputDelivery, sameChatOutputDelivery, type ChatOutputDelivery } from "../shared/chatOutputDelivery";
import { ChatOutputReceiveProof, isCanonicalChatOutputVerifier } from "./chatOutputCustody";
import { HostReceiveRamLease } from "./sharedResourceRegistry";

export const CHAT_OUTPUT_RECEIVE_METHOD = "chat_output_receive";
export const CHAT_OUTPUT_CHUNK_BYTES = 32768;
const format = "omni-chat-output-receive", identifier = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const sha = /^[a-f0-9]{64}$/, receiveIdentifier = /^[a-f0-9]{32}$/, sourceKey = {};
const sources = new WeakSet<ChatOutputReceiveSource>(), readers = new WeakSet<ChatOutputReceiveReadScope>();
const integrityWindows = new WeakSet<ChatOutputIntegrityWindow>();
const nativeAllocate = Buffer.allocUnsafeSlow, nativeParse = JSON.parse, apply = Reflect.apply;
const nativeDecoder = TextDecoder, nativeDecode = nativeDecoder.prototype.decode;
const SPAN_REUSE_MINIMUM = 65536;
const localParses = new WeakMap<ChatOutputReceiveProof, { body: Buffer; value: unknown }>();
const localGet = WeakMap.prototype.get, localSet = WeakMap.prototype.set, localDelete = WeakMap.prototype.delete;

/** Synchronous, exact-pair observation only. Does not issue proof authority. */
export function hasAdmittedChatParse(proof: ChatOutputReceiveProof, body: Buffer, value: unknown): boolean {
  const scoped = apply(localGet, localParses, [proof]) as { body: Buffer; value: unknown } | undefined;
  return scoped !== undefined && scoped.body === body && scoped.value === value;
}
const record = (value: unknown): Record<string, unknown> => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Chat output receive needs a closed frame.");
  return value as Record<string, unknown>;
};
const exact = (value: Record<string, unknown>, names: readonly string[]): boolean => Object.keys(value).sort().join(",") === [...names].sort().join(",");
const count = (value: unknown): value is number => Number.isSafeInteger(value) && Number(value) >= 0;
const common = ["format", "version", "phase", "requestId"];

export interface ChatOutputReceiveBegin {
  readonly format: "omni-chat-output-receive"; readonly version: 1; readonly phase: "begin";
  readonly requestId: string; readonly delivery: Readonly<ChatOutputDelivery>; readonly bodyBytes: number; readonly bodyRawSha256: string;
}
export interface ChatOutputReceiveControl extends Omit<ChatOutputReceiveBegin, "phase"> {
  readonly phase: "control"; readonly receiveId: string; readonly status: "ready" | "denied";
}
export function checkedChatOutputReceiveBegin(value: unknown): ChatOutputReceiveBegin {
  const row = record(value);
  if (!exact(row, [...common, "delivery", "bodyBytes", "bodyRawSha256"]) || row.format !== format || row.version !== 1 || row.phase !== "begin" ||
      typeof row.requestId !== "string" || !identifier.test(row.requestId) || !count(row.bodyBytes) || row.bodyBytes < 2 ||
      typeof row.bodyRawSha256 !== "string" || !sha.test(row.bodyRawSha256)) throw new Error("Chat receive changed its exact original RPC/body identity.");
  return Object.freeze({ ...row, delivery: checkedChatOutputDelivery(row.delivery) }) as unknown as ChatOutputReceiveBegin;
}
export function chatOutputReceiveForecast(bodyBytes: number): number {
  if (!count(bodyBytes) || bodyBytes < 2 || bodyBytes > bufferConstants.MAX_LENGTH || bodyBytes > bufferConstants.MAX_STRING_LENGTH)
    throw new Error("Exact committed chat output is retained; this Node platform cannot materialize it as one Buffer/string.");
  const forecast = bodyBytes * 48 + 1024 * 1024;
  if (!Number.isSafeInteger(forecast)) throw new Error("Chat receive needs an exactly representable allocation forecast.");
  return forecast;
}
function requireOriginalDigest(body: Buffer, target: Readonly<ChatOutputDelivery>): void {
  const ordered = Object.fromEntries(Object.keys(target).sort().map(key => [key, target[key as keyof ChatOutputDelivery]]));
  const tail = Buffer.from(`,"chatDelivery":${JSON.stringify(ordered)}}`, "utf8");
  if (body.length <= tail.length || body[0] !== 123 || !body.subarray(body.length - tail.length).equals(tail) ||
      createHash("sha256").update(body.subarray(0, body.length - tail.length)).update("}").digest("hex") !== target.resultSha256)
    throw new Error("Chat receive changed the immutable original result/envelope digest.");
}

/** Exclusive bounded borrow. Copies never expose a writable backing alias. */
export class ChatOutputReceiveReadScope {
  #active = true;
  constructor(key: object, readonly source: ChatOutputReceiveSource, private readonly copy: (offset: number, bytes: number) => Buffer,
    private readonly release: () => void) {
    if (key !== sourceKey || !sources.has(source)) throw new Error("Chat output read requires its actual issued source.");
    readers.add(this);
  }
  read(offset: number, bytes: number): Buffer {
    if (!readers.has(this) || !this.#active) throw new Error("Chat output read has expired its actual source scope.");
    this.source.require();
    if (!count(offset) || !count(bytes) || bytes > CHAT_OUTPUT_CHUNK_BYTES || offset + bytes > this.source.bodyBytes)
      throw new Error("Chat output read exceeds its exact bounded source range.");
    return this.copy(offset, bytes);
  }
  close(): void {
    if (!readers.has(this)) throw new Error("Chat output read has another source owner.");
    if (!this.#active) return;
    this.release(); this.#active = false;
  }
}

/** Bounded read-only scratch borrowed from the STILL-HELD real receive lease.
 * This does not expose bytes or admit a new metadata/output copy. */
export class ChatOutputIntegrityWindow {
  readonly workspaceBytes: number;
  #active = true;
  constructor(key: object, private readonly source: ChatOutputReceiveSource, private readonly lease: HostReceiveRamLease) {
    if (key !== sourceKey || !sources.has(source) || !(lease instanceof HostReceiveRamLease))
      throw new Error("Chat integrity read requires the actual held receive owner.");
    this.workspaceBytes = lease.readonlyWorkspaceBytes(); integrityWindows.add(this);
    Object.freeze(this);
  }
  require(source: ChatOutputReceiveSource): void {
    if (!integrityWindows.has(this) || !this.#active || source !== this.source) throw new Error("Chat integrity read has another actual source.");
    source.require();
    if (this.lease.readonlyWorkspaceBytes() !== this.workspaceBytes)
      throw new Error("Chat integrity read lost its actual reserved workspace.");
  }
  close(): void {
    if (!integrityWindows.has(this)) throw new Error("Chat integrity read has another actual cleanup owner.");
    if (!this.#active) return;
    this.source.releaseIntegrityWindow(sourceKey, this); this.#active = false;
  }
}

/** Only a completed real admitted receiver can issue this capability. */
export class ChatOutputReceiveSource {
  readonly target: Readonly<ChatOutputDelivery>;
  readonly connectedMini?: Readonly<{ architectureSha256: string }>;
  readonly bodyBytes: number;
  readonly bodyRawSha256: string;
  readonly brainDirectory: string;
  #body: Buffer;
  #result: unknown;
  #lease: HostReceiveRamLease;
  #proof: ChatOutputReceiveProof;
  #active = true;
  #ending = false;
  #reader?: ChatOutputReceiveReadScope;
  #integrityWindows = new Set<ChatOutputIntegrityWindow>();
  #reply: Readonly<{ messageId: string; content: string; traceId: string }>;
  constructor(key: object, body: Buffer, result: unknown, begin: ChatOutputReceiveBegin, lease: HostReceiveRamLease,
    proof: ChatOutputReceiveProof) {
    if (key !== sourceKey || !(lease instanceof HostReceiveRamLease) || !(proof instanceof ChatOutputReceiveProof) || body.length !== begin.bodyBytes ||
        typeof proof.brainDirectory !== "string" || !isAbsolute(proof.brainDirectory))
      throw new Error("Chat output source requires its actual admitted completed receiver.");
    proof.require(begin.delivery, begin.requestId);
    this.#body = body; this.#result = result; this.#lease = lease; this.#proof = proof;
    const parsed = record(result), message = record(parsed.message), trace = record(parsed.trace);
    if (typeof message.id !== "string" || typeof message.content !== "string" || typeof trace.id !== "string")
      throw new Error("Chat output source has no immutable verified reply identity.");
    this.#reply = Object.freeze({ messageId: message.id, content: message.content, traceId: trace.id });
    this.target = checkedChatOutputDelivery(begin.delivery); this.bodyBytes = body.length; this.bodyRawSha256 = begin.bodyRawSha256;
    this.brainDirectory = proof.brainDirectory;
    this.connectedMini = proof.connectedMini;
    sources.add(this); this.require();
    for (const field of ["target", "bodyBytes", "bodyRawSha256", "brainDirectory", "connectedMini"]) Object.defineProperty(this, field, { writable: false, configurable: false });
  }
  require(): void {
    if (!sources.has(this) || !this.#active || this.#ending) throw new Error("Chat output source has no active issued receive custody.");
    this.#lease.requireHeld();
  }
  requireResult(value: unknown): void {
    this.require(); if (value !== this.#result) throw new Error("Chat output source cannot bind a copied or different parsed result.");
  }
  requireReplyProjection(messageId: string, content: string, traceId: string): void {
    this.require();
    if (messageId !== this.#reply.messageId || content !== this.#reply.content || traceId !== this.#reply.traceId)
      throw new Error("Chat output projection changed its original immutable reply identity/text.");
  }
  borrowIntegrityWindow(): ChatOutputIntegrityWindow {
    this.require(); this.#lease.requireCopyBoundary();
    const window = new ChatOutputIntegrityWindow(sourceKey, this, this.#lease);
    this.#integrityWindows.add(window); return window;
  }
  releaseIntegrityWindow(key: object, window: ChatOutputIntegrityWindow): void {
    if (key !== sourceKey || !sources.has(this) || !this.#integrityWindows.has(window))
      throw new Error("Chat integrity cleanup cannot release a foreign active read window.");
    this.#integrityWindows.delete(window);
  }
  openRead(): ChatOutputReceiveReadScope {
    this.require(); this.#lease.requireCopyBoundary(); if (this.#reader) throw new Error("Chat output source already has an actual exclusive read scope.");
    let scope!: ChatOutputReceiveReadScope;
    scope = new ChatOutputReceiveReadScope(sourceKey, this, (offset, bytes) => {
      if (this.#reader !== scope) throw new Error("Chat output read lost its actual source owner.");
      this.#lease.requireCopyBoundary();
      return Buffer.from(this.#body.subarray(offset, offset + bytes));
    }, () => {
      if (this.#reader !== scope) throw new Error("Chat output read cannot retire another active scope.");
      this.#reader = undefined;
    });
    this.#reader = scope; return scope;
  }
  beginEnd(key: object): void {
    if (key !== sourceKey || !sources.has(this) || !this.#active) throw new Error("Chat output retirement has another actual source.");
    if (this.#reader || this.#integrityWindows.size) throw new Error("Chat output source retains its actual in-flight copy/read scope.");
    this.#ending = true;
  }
  async closeProof(key: object): Promise<void> {
    if (key !== sourceKey || !this.#ending) throw new Error("Chat source proof retirement requires its actual copy boundary.");
    await this.#proof.close();
  }
  retired(key: object): void {
    if (key !== sourceKey || !this.#ending || this.#reader || this.#integrityWindows.size) throw new Error("Chat output source lacks its real retirement boundary.");
    this.#active = false; this.#body = Buffer.alloc(0); this.#result = undefined;
  }
}

export class AdmittedChatOutputReceive {
  readonly begin: ChatOutputReceiveBegin;
  #body?: Buffer;
  #nativeBacking = false;
  #hash = createHash("sha256");
  #offset = 0;
  #state: "receiving" | "complete" | "failed" | "retired" = "receiving";
  #source?: ChatOutputReceiveSource;
  constructor(begin: ChatOutputReceiveBegin, readonly receiveId: string, readonly lease: HostReceiveRamLease,
    private readonly proof: ChatOutputReceiveProof, private readonly requireOwner: () => void) {
    this.begin = checkedChatOutputReceiveBegin(begin);
    if (!(lease instanceof HostReceiveRamLease) || !(proof instanceof ChatOutputReceiveProof) ||
        typeof receiveId !== "string" || !receiveIdentifier.test(receiveId)) throw new Error("Chat receive requires its actual allocation, source proof and Main wire identity.");
    chatOutputReceiveForecast(this.begin.bodyBytes);
    if (lease.bodyBytes !== this.begin.bodyBytes) throw new Error("Chat body differs from its actual admitted backing size.");
    this.require();
    if (this.begin.bodyBytes >= SPAN_REUSE_MINIMUM) {
      const factory = Buffer, allocate = factory.allocUnsafeSlow;
      this.#body = apply(allocate, factory, [this.begin.bodyBytes]);
      this.#nativeBacking = allocate === nativeAllocate;
    } else this.#body = Buffer.allocUnsafeSlow(this.begin.bodyBytes);
    lease.bindBacking(this.#body); this.require();
  }
  private require(): void { this.requireOwner(); this.proof.require(this.begin.delivery, this.begin.requestId); this.lease.require(); }
  control(status: "ready" | "denied"): ChatOutputReceiveControl { return { ...this.begin, phase: "control", receiveId: this.receiveId, status }; }
  consume(value: unknown): { complete: false } | { complete: true; result: unknown; source: ChatOutputReceiveSource } {
    const row = record(value);
    if (this.#state !== "receiving" || row.format !== format || row.version !== 1 || row.requestId !== this.begin.requestId || row.receiveId !== this.receiveId)
      throw new Error("Chat receive frame has another actual pending source.");
    this.require();
    if (row.phase === "chunk") {
      if (!exact(row, [...common, "receiveId", "offset", "dataBase64"]) || row.offset !== this.#offset || typeof row.dataBase64 !== "string" ||
          !row.dataBase64.length || row.dataBase64.length > Math.ceil(CHAT_OUTPUT_CHUNK_BYTES / 3) * 4 || row.dataBase64.length % 4 ||
          !/^[A-Za-z0-9+/]*={0,2}$/.test(row.dataBase64)) throw new Error("Chat receive lost its bounded contiguous byte frame.");
      const chunk = Buffer.from(row.dataBase64, "base64");
      if (!chunk.length || chunk.length > CHAT_OUTPUT_CHUNK_BYTES || chunk.toString("base64") !== row.dataBase64 || this.#offset + chunk.length > this.begin.bodyBytes)
        throw new Error("Chat receive chunk exceeds its admitted exact body.");
      chunk.copy(this.#body!, this.#offset); this.#hash.update(chunk); this.#offset += chunk.length; return { complete: false };
    }
    if (row.phase !== "end" || !exact(row, [...common, "receiveId", "bodyBytes", "bodyRawSha256"]) || row.bodyBytes !== this.begin.bodyBytes ||
        row.bodyRawSha256 !== this.begin.bodyRawSha256 || this.#offset !== this.begin.bodyBytes || this.#hash.digest("hex") !== this.begin.bodyRawSha256)
      throw new Error("Chat receive did not finish its exact body/hash.");
    requireOriginalDigest(this.#body!, this.begin.delivery);
    let result: unknown, local = false;
    if (this.#nativeBacking) {
      const parse = JSON.parse, Decoder = TextDecoder;
      const decoder = new Decoder("utf-8", { fatal: true }), decode = decoder.decode;
      result = apply(parse, JSON, [apply(decode, decoder, [this.#body!])]);
      local = parse === nativeParse && Decoder === nativeDecoder && decode === nativeDecode;
    } else result = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(this.#body!));
    if (!sameChatOutputDelivery(checkedChatOutputDelivery(record(result).chatDelivery), this.begin.delivery)) throw new Error("Chat receive parsed another original turn owner.");
    const proof = this.proof;
    const verify = proof.verifyResult;
    if (local && isCanonicalChatOutputVerifier(verify) && apply(localGet, localParses, [proof]) === undefined) {
      apply(localSet, localParses, [proof, { body: this.#body!, value: result }]);
      try { apply(verify, proof, [this.#body!, result, true]); }
      finally { apply(localDelete, localParses, [proof]); }
    } else apply(verify, proof, [this.#body!, result]);
    this.require(); this.#source = new ChatOutputReceiveSource(sourceKey, this.#body!, result, this.begin, this.lease, this.proof); this.#state = "complete";
    return { complete: true, result, source: this.#source };
  }
  fail(): void { if (this.#state === "receiving") this.#state = "failed"; }
  async endAllocationPhase(): Promise<void> {
    if (this.#state === "retired") return;
    if (this.#state === "receiving") throw new Error("Chat receive cannot retire before its actual terminal frame.");
    this.#source?.beginEnd(sourceKey);
    if (this.#source) await this.#source.closeProof(sourceKey);
    else await this.proof.close();
    await this.lease.endAllocationPhase();
    this.#source?.retired(sourceKey); this.#body = undefined; this.#state = "retired";
  }
}
