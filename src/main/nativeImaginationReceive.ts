/** Bounded Main custody for one actual file-only native result receive.
 * A status/target is DATA, not an allocation. Only the registry-issued real
 * HostReceiveRamLease can construct this scope before any claim/body copy.
 */
import { createHash } from "node:crypto";
import { TextDecoder } from "node:util";
import { AsyncLocalStorage } from "node:async_hooks";
import { join } from "node:path";
import { HostReceiveRamLease } from "./sharedResourceRegistry";
import { checkedInheritedImaginationDelivery, sameNativeImaginationDelivery,
  type InheritedImaginationDelivery } from "./ultraInheritedImagination";

export interface NativeImaginationReceiveSource {
  readonly brainId: string;
  readonly streamId: string;
  readonly neuralActionId: string;
  readonly ownerNonce: string;
  readonly sourceResultBytes: number;
  readonly sourceResultSha256: string;
  readonly artifactSha256: string;
  readonly artifactBytes: number;
}
export interface NativeImaginationReceiveAllocation {
  readonly purpose: "result-file" | "publication-proof";
  readonly brainId: string;
  readonly sourceId: string;
  readonly sourceSha256: string;
  readonly bodyBytes: number;
  readonly forecastBytes: number;
}
export type NativeImaginationReceiveAdmission = (source: Readonly<NativeImaginationReceiveAllocation>, workerPid: number,
  requireCurrent: () => void) => Promise<HostReceiveRamLease>;

const KEY = {}, issued = new WeakSet<NativeImaginationReceive>();
const targets = new WeakMap<object, NativeImaginationReceive>();
const retained = new Set<NativeImaginationReceive>();
const byDelivery = new Map<string, Set<NativeImaginationReceive>>();
const proofRetirements = new Set<HostReceiveRamLease>();
const proofBudget = new AsyncLocalStorage<{ brainId: string; require: (bytes: number) => Promise<void> }>();
const projectionFields = new Set(["path", "artifactPath", "dataUrl", "mediaUrl", "jobId", "state", "nativeDelivery", "nativeResultJson"]);
const sourceFields = ["artifactBytes", "artifactSha256", "brainId", "neuralActionId", "ownerNonce", "sourceResultBytes", "sourceResultSha256", "streamId"];
const sourceId = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/, sha = /^[a-f0-9]{64}$/;

/** Closed primitives BEFORE any real lease callback can reenter its caller. */
function snapshotSource(value: Readonly<NativeImaginationReceiveSource>): Readonly<NativeImaginationReceiveSource> {
  if (!value || typeof value !== "object" || ![Object.prototype, null].includes(Object.getPrototypeOf(value)))
    throw new Error("Native receive source must be closed plain data.");
  const fields = Object.getOwnPropertyDescriptors(value), keys = Reflect.ownKeys(fields);
  if (keys.length !== sourceFields.length || keys.some((key, index) => typeof key !== "string") ||
      Object.keys(fields).sort().some((key, index) => key !== sourceFields[index]))
    throw new Error("Native receive source has another closed field set.");
  const snapshot: Record<string, unknown> = {};
  for (const key of sourceFields) {
    const field = fields[key];
    if (!field || !("value" in field) || !field.enumerable) throw new Error("Native receive source cannot evaluate accessors.");
    snapshot[key] = field.value;
  }
  if (["brainId", "streamId"].some(key => typeof snapshot[key] !== "string" || !sourceId.test(snapshot[key] as string)) ||
      typeof snapshot.neuralActionId !== "string" || !/^[a-f0-9]{32}$/.test(snapshot.neuralActionId) ||
      typeof snapshot.ownerNonce !== "string" || !/^[a-f0-9]{32}$/.test(snapshot.ownerNonce) ||
      ["sourceResultSha256", "artifactSha256"].some(key => typeof snapshot[key] !== "string" || !sha.test(snapshot[key] as string)) ||
      ["sourceResultBytes", "artifactBytes"].some(key => !Number.isSafeInteger(snapshot[key]) || Number(snapshot[key]) < 1))
    throw new Error("Native receive source lost its immutable primitive descriptor.");
  nativeImaginationReceiveForecast(Number(snapshot.sourceResultBytes));
  return Object.freeze(snapshot) as unknown as Readonly<NativeImaginationReceiveSource>;
}

/** Bounded streaming semantic seal, separate from the exact raw-source SHA.
 * No whole stringify/clone is made. Original containers become immutable in
 * place; later projections may reference only those genuinely parsed objects.
 */
function dataSeal(value: Record<string, unknown>, sourceBytes: number, objects: WeakSet<object>, freeze: boolean): string {
  const limit = sourceBytes * 8 + 1024, digest = createHash("sha256"), parents = new Set<object>();
  let bytes = 0, nodes = 0;
  const emit = (part: string): void => {
    bytes += Buffer.byteLength(part, "utf8");
    if (bytes > limit) throw new Error("Native received data exceeds its original admitted byte bound.");
    digest.update(part, "utf8");
  };
  const quoted = (text: string): void => {
    if (text.length > limit - bytes) throw new Error("Native received string exceeds its original admitted byte bound.");
    emit('"'); let part = "";
    for (const character of text) {
      const point = character.codePointAt(0)!;
      part += character === '"' ? '\\"' : character === "\\" ? "\\\\" :
        point < 32 || point >= 0xD800 && point <= 0xDFFF ? `\\u${point.toString(16).padStart(4, "0")}` : character;
      if (part.length >= 4096) { emit(part); part = ""; }
    }
    if (part) emit(part); emit('"');
  };
  type Work = { value: unknown; root?: boolean } | { text: string } | { close: object; text: string };
  const work: Work[] = [{ value, root: true }];
  while (work.length) {
    const next = work.pop()!;
    if ("close" in next) { emit(next.text); parents.delete(next.close); if (freeze) { Object.freeze(next.close); objects.add(next.close); } continue; }
    if ("text" in next) { emit(next.text); continue; }
    const item = next.value;
    if (++nodes > sourceBytes + 16) throw new Error("Native received structure exceeds its original admitted node bound.");
    if (typeof item === "string") { quoted(item); continue; }
    if (item === null || typeof item === "boolean") { emit(String(item)); continue; }
    if (typeof item === "number" && Number.isFinite(item)) { emit(Object.is(item, -0) ? "-0" : JSON.stringify(item)); continue; }
    if (!item || typeof item !== "object" || parents.has(item) || !next.root && !freeze && !objects.has(item))
      throw new Error("Native received data changed its original sealed containers.");
    const array = Array.isArray(item), prototype = Object.getPrototypeOf(item);
    if ((!array && prototype !== Object.prototype && prototype !== null) || array && prototype !== Array.prototype || Object.getOwnPropertySymbols(item).length)
      throw new Error("Native received data cannot invoke implicit conversions or symbol fields.");
    const fields: Array<[string, unknown]> = [];
    if (array) {
      const length = Object.getOwnPropertyDescriptor(item, "length")?.value;
      if (!Number.isSafeInteger(length) || length > sourceBytes) throw new Error("Native received array exceeds its original admitted bound.");
      for (let index = 0; index < length; index++) {
        const field = Object.getOwnPropertyDescriptor(item, String(index));
        if (!field || !("value" in field) || !field.enumerable) throw new Error("Native received array is sparse or contains an accessor.");
        fields.push([String(index), field.value]);
      }
    } else for (const key in item) {
      if (!Object.hasOwn(item, key) || next.root && projectionFields.has(key)) continue;
      if (fields.length >= sourceBytes) throw new Error("Native received object exceeds its original admitted bound.");
      const field = Object.getOwnPropertyDescriptor(item, key)!;
      if (!("value" in field)) throw new Error("Native received data cannot evaluate an accessor.");
      fields.push([key, field.value]);
    }
    parents.add(item); emit(array ? "[" : "{"); work.push({ close: item, text: array ? "]" : "}" });
    for (let index = fields.length - 1; index >= 0; index--) {
      const [key, field] = fields[index]!;
      work.push({ value: field });
      if (!array) { work.push({ text: ":" }); work.push({ value: key }); }
      if (index) work.push({ text: "," });
    }
  }
  return digest.digest("hex");
}
const keyFor = (value: InheritedImaginationDelivery): string => {
  const v = checkedInheritedImaginationDelivery(value);
  return JSON.stringify(Object.keys(v).sort().map(key => [key, v[key as keyof InheritedImaginationDelivery]]));
};

export function nativeImaginationReceiveForecast(bytes: number): number {
  const result = 128 * bytes + 524288;
  if (!Number.isSafeInteger(bytes) || bytes < 1 || !Number.isSafeInteger(result))
    throw new Error("Native result receive exceeds exact allocation accounting.");
  return result;
}

export class NativeImaginationReceiveUnqualified extends Error {
  readonly code = "NATIVE_IMAGINATION_RECEIVE_UNQUALIFIED";
  constructor(message: string) { super(message); this.name = "NativeImaginationReceiveUnqualified"; }
}
export class NativeImaginationReceiveCleanupPending extends Error {
  constructor(readonly receive: NativeImaginationReceive, readonly operationError: unknown) {
    super("Native result receive retains its original real allocation for cleanup.");
    this.name = "NativeImaginationReceiveCleanupPending";
  }
}

export class NativeImaginationReceive {
  #lease: HostReceiveRamLease;
  #body: Buffer | undefined;
  #offset = 0;
  #digest = createHash("sha256");
  #source: Readonly<NativeImaginationReceiveSource>;
  #delivery?: InheritedImaginationDelivery;
  #json?: string;
  #dataSeal?: string;
  #objects = new WeakSet<object>();
  #path?: string;
  #dataUrl?: unknown;
  #ending = false;
  #busy = false;
  #retired = false;
  #consumers = new Set<object>();
  #publicationAcknowledged = false;
  #consumerWaiters = new Set<() => void>();
  #retirement?: Promise<void>;
  #unused = false;

  private constructor(key: object, source: Readonly<NativeImaginationReceiveSource>, lease: HostReceiveRamLease) {
    const original = snapshotSource(source);
    if (key !== KEY || !(lease instanceof HostReceiveRamLease) || lease.bodyBytes !== original.sourceResultBytes)
      throw new Error("Native result receive has no actual exact registry lease.");
    this.#lease = lease; this.#source = original;
    issued.add(this); retained.add(this); // BEFORE the actual buffer allocation.
    try {
      lease.requireCopyBoundary();
      this.#body = Buffer.allocUnsafeSlow(original.sourceResultBytes);
      lease.bindBacking(this.#body);
    } catch (error) {
      this.#ending = true;
      throw new NativeImaginationReceiveCleanupPending(this, error);
    }
  }
  static prepare(source: Readonly<NativeImaginationReceiveSource>, lease: HostReceiveRamLease): NativeImaginationReceive {
    return new NativeImaginationReceive(KEY, source, lease);
  }
  require(): void {
    if (!issued.has(this) || this.#retired || this.#ending) throw new Error("Native receive has no active actual copy scope.");
    this.#lease.requireCopyBoundary();
  }
  requirePublicationSpace(bytes: number): void {
    this.require();
    if (!Number.isSafeInteger(bytes) || bytes < 0 || this.#lease.readonlyWorkspaceBytes() < bytes)
      throw new NativeImaginationReceiveUnqualified("Native publication copy exceeds its actual admitted receive workspace.");
  }
  publicationWorkspaceBytes(): number { this.require(); return this.#lease.readonlyWorkspaceBytes(); }
  append(offset: number, bytes: Buffer): void {
    this.require();
    if (!this.#body || offset !== this.#offset || !Buffer.isBuffer(bytes) || bytes.length < 1 || bytes.length > 65536 ||
        offset + bytes.length > this.#body.length) throw new Error("Native result chunk changed its exact source interval.");
    bytes.copy(this.#body, offset); this.#digest.update(bytes); this.#offset += bytes.length;
  }
  finish(value: unknown, storagePath: string): Record<string, unknown> {
    this.require();
    const delivery = checkedInheritedImaginationDelivery(value), source = this.#source;
    if (!this.#body || this.#offset !== source.sourceResultBytes || this.#delivery ||
        this.#digest.digest("hex") !== source.sourceResultSha256 || delivery.brainId !== source.brainId ||
        delivery.turnId !== source.streamId || delivery.rootActionId !== source.neuralActionId ||
        delivery.resultSha256 !== source.sourceResultSha256 || delivery.artifactSha256 !== source.artifactSha256 ||
        delivery.artifactBytes !== source.artifactBytes)
      throw new Error("Native received bytes differ from their original exact file source.");
    const text = new TextDecoder("utf-8", { fatal: true }).decode(this.#body);
    const valueJson: unknown = JSON.parse(text);
    if (!valueJson || typeof valueJson !== "object" || Array.isArray(valueJson)) throw new Error("Native result file contains no result object.");
    const original = valueJson as Record<string, unknown>;
    if (original.artifactSha256 !== delivery.artifactSha256 || !["image", "audio", "video"].includes(String(original.modality)) ||
        !["image/png", "image/apng", "audio/wav", "video/mp4"].includes(String(original.mimeType)))
      throw new Error("Native result file changed its original artifact route.");
    this.#dataSeal = dataSeal(original, source.sourceResultBytes, this.#objects, true);
    this.#dataUrl = original.dataUrl;
    if (this.#dataUrl !== undefined && this.#dataUrl !== null && typeof this.#dataUrl !== "string")
      throw new Error("Native source has a non-scalar inline media projection.");
    this.#delivery = delivery; this.#json = text;
    targets.set(delivery, this);
    const key = keyFor(delivery), scopes = byDelivery.get(key) ?? new Set<NativeImaginationReceive>();
    scopes.add(this); byDelivery.set(key, scopes);
    const path = this.#path = join(storagePath, "engine", ...delivery.artifactPath.split("/"));
    const output = { ...original, path, ...(Object.hasOwn(original, "artifactPath") ? { artifactPath: path } : {}),
      nativeDelivery: delivery, nativeResultJson: text };
    this.requireOutput(output); return output;
  }
  requireOutput(value: Record<string, unknown>): void {
    this.require();
    if (!value || typeof value !== "object" || ![Object.prototype, null].includes(Object.getPrototypeOf(value)))
      throw new Error("Native result copy requires its original plain projection.");
    const field = (key: string): unknown => {
      const descriptor = Object.getOwnPropertyDescriptor(value, key);
      if (descriptor && (!("value" in descriptor) || !descriptor.enumerable)) throw new Error("Native result copy cannot evaluate projection accessors.");
      return descriptor?.value;
    };
    if (!this.#delivery || field("nativeDelivery") !== this.#delivery || field("nativeResultJson") !== this.#json ||
        field("artifactSha256") !== this.#delivery.artifactSha256) throw new Error("Native result copy lost its actual receive source.");
    const path = field("path"), artifactPath = field("artifactPath"), inline = field("dataUrl"), media = field("mediaUrl"), job = field("jobId"), state = field("state");
    if (path !== undefined && path !== this.#path || artifactPath !== undefined && artifactPath !== this.#path ||
        inline !== undefined && inline !== this.#dataUrl || job !== undefined && (typeof job !== "string" || !sourceId.test(job)) ||
        state !== undefined && state !== "complete" || media !== undefined && (typeof media !== "string" ||
          !new RegExp(`^omni-media://artifact/[a-f0-9]{48}/${this.#delivery.artifactSha256}$`).test(media)))
      throw new Error("Native result copy changed an exact bounded host projection.");
    if (dataSeal(value, this.#source.sourceResultBytes, this.#objects, false) !== this.#dataSeal)
      throw new Error("Native result copy changed original received sealed data.");
    Object.freeze(value); // No caller may change fields across an awaited consumer.
  }
  enterConsumer(value: Record<string, unknown>): () => void {
    if (this.#publicationAcknowledged) throw new Error("Native receive cannot start another consumer after its durable acknowledgement.");
    this.requireOutput(value);
    const token = {}; this.#consumers.add(token);
    return () => {
      if (!this.#consumers.delete(token)) throw new Error("Native receive consumer was already closed.");
      if (!this.#consumers.size) { for (const done of this.#consumerWaiters) done(); this.#consumerWaiters.clear(); }
    };
  }
  enterPublicationReader(): () => void {
    if (this.#publicationAcknowledged) throw new Error("Native publication cannot begin another reader after acknowledgement.");
    this.require();
    const token = {}; this.#consumers.add(token);
    return () => {
      if (!this.#consumers.delete(token)) throw new Error("Native publication reader already ended.");
      if (!this.#consumers.size) { for (const done of this.#consumerWaiters) done(); this.#consumerWaiters.clear(); }
    };
  }
  acknowledgePublication(): void {
    if (!issued.has(this) || !this.#delivery) throw new Error("Native receive has no actual delivered source to acknowledge.");
    this.#publicationAcknowledged = true;
  }
  async retireAfterPublication(): Promise<void> {
    if (this.#retired) return;
    if (this.#retirement) return this.#retirement;
    if (this.#delivery && !this.#publicationAcknowledged && !this.#unused) throw new Error("Native receive awaits its actual durable publication acknowledgement.");
    const operation = (async () => {
      if (this.#consumers.size) await new Promise<void>(done => this.#consumerWaiters.add(done));
      if (this.#busy) throw new Error("Native receive cleanup cannot reenter its own allocation phase.");
      this.#busy = true; this.#ending = true;
      try {
        // The real allocation ends only after a new verified family sample.
        // The backing stays alive through that sample; no bytes-freed claim.
        await this.#lease.endAllocationPhase();
        this.#body = undefined; this.#json = undefined; this.#dataSeal = undefined;
        this.#dataUrl = undefined; this.#path = undefined; this.#objects = new WeakSet();
        this.#retired = true; retained.delete(this);
        if (this.#delivery) {
          targets.delete(this.#delivery);
          const key = keyFor(this.#delivery), scopes = byDelivery.get(key);
          scopes?.delete(this); if (!scopes?.size) byDelivery.delete(key);
        }
      } finally { this.#busy = false; }
    })();
    this.#retirement = operation;
    try { await operation; }
    finally { if (this.#retirement === operation) this.#retirement = undefined; }
  }
  async retireFailedReceive(): Promise<void> {
    // Only a receive that never exposed a parsed result can use this path.
    if (this.#delivery) throw new Error("A delivered native receive awaits its durable publication acknowledgement.");
    await this.retireAfterPublication();
  }
  async abandonUnusedReceive(): Promise<void> {
    // Only Main copies end here. No Worker acknowledgement, artifact deletion,
    // neural rollback or claim of unperformed generation is made.
    if (this.#consumers.size || this.#publicationAcknowledged) throw new Error("Native receive still has real publication consumers.");
    this.#unused = true;
    await this.retireAfterPublication();
  }
  get retirementPending(): boolean { return (this.#ending || this.#publicationAcknowledged) && !this.#retired; }
  get retirementReady(): boolean { return this.retirementPending && !this.#consumers.size; }
}

export function receivedNativeImagination(value: unknown): NativeImaginationReceive | undefined {
  const scope = nativeImaginationReceiveForCleanup(value);
  if (scope) scope.requireOutput(value as Record<string, unknown>);
  return scope;
}

/** Small observation DATA only. Neither a copied target nor this pointer can
 * issue live ownership, a receive allocation or another native computation.
 */
export function nativeImaginationObservationPointer(output: unknown): Readonly<Record<string, unknown>> | undefined {
  if (!output || typeof output !== "object") return undefined;
  const field = Object.getOwnPropertyDescriptor(output, "nativeDelivery");
  if (!field) {
    if ("nativeDelivery" in output) throw new Error("Native observation cannot inherit a delivery marker.");
    return undefined;
  }
  if (!("value" in field) || !field.enumerable || !field.value || typeof field.value !== "object")
    throw new Error("Native observation requires original plain delivery data, not accessors.");
  const scope = targets.get(field.value);
  if (!scope) throw new Error("Native observation has no actual admitted Main receive.");
  scope.requireOutput(output as Record<string, unknown>);
  return Object.freeze({ format: "omni-ultra-inherited-imagination-observation", version: 1, delivery: field.value });
}
/** Cleanup custody only; this never qualifies another read/copy. */
export function nativeImaginationReceiveForCleanup(value: unknown): NativeImaginationReceive | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const target = Object.getOwnPropertyDescriptor(value, "nativeDelivery");
  if (!target || !("value" in target) || !target.value || typeof target.value !== "object") return undefined;
  const scope = targets.get(target.value);
  return scope;
}

export async function retireNativeImaginationPublicationReceives(delivery: InheritedImaginationDelivery): Promise<void> {
  const scopes = [...(byDelivery.get(keyFor(delivery)) ?? [])];
  for (const scope of scopes) scope.acknowledgePublication();
  for (const scope of scopes) await scope.retireAfterPublication();
}
export async function retryNativeImaginationReceiveRetirements(): Promise<void> {
  // A caller may itself hold one consumer while acquiring another real copy
  // grant. Never wait for that consumer from inside the admission callback.
  for (const scope of [...retained]) if (scope.retirementReady) await scope.retireAfterPublication();
  for (const lease of [...proofRetirements]) {
    await lease.endAllocationPhase(); proofRetirements.delete(lease);
  }
}

/** Existing admitted copy space while independently verifying retained files. */
export async function admitNativeImaginationPublicationRead(brainId: string, bytes: number): Promise<void> {
  const budget = proofBudget.getStore();
  if (!budget || budget.brainId !== brainId) throw new NativeImaginationReceiveUnqualified(
    "Native publication file reads await their actual same-owner registry allocation.");
  await budget.require(bytes);
}

export async function withNativeImaginationPublicationRead<T>(brainId: string, delivery: InheritedImaginationDelivery | undefined,
  reserve: (bytes: number) => Promise<HostReceiveRamLease>, operation: () => Promise<T>): Promise<T> {
  if (proofBudget.getStore()) throw new Error("Native publication read cannot replace another active copy budget.");
  const borrowed = delivery ? [...(byDelivery.get(keyFor(delivery)) ?? [])][0] : undefined;
  const closeBorrowed = borrowed?.enterPublicationReader();
  const leases: HostReceiveRamLease[] = [];
  let largest = 0;
  const require = async (bytes: number): Promise<void> => {
    if (!Number.isSafeInteger(bytes) || bytes < 0) throw new Error("Native publication read extent is invalid.");
    if (borrowed && bytes <= borrowed.publicationWorkspaceBytes()) { borrowed.requirePublicationSpace(bytes); return; }
    if (bytes <= largest) { for (const lease of leases) lease.requireCopyBoundary(); return; }
    const lease = await reserve(bytes);
    if (!(lease instanceof HostReceiveRamLease) || lease.bodyBytes !== 0 || lease.readonlyWorkspaceBytes() < bytes)
      throw new Error("Native publication reader did not receive its actual registry workspace.");
    leases.push(lease); largest = bytes;
    lease.requireCopyBoundary();
  };
  let failure: unknown;
  try {
    await require(1048576);
    return await proofBudget.run({ brainId, require }, operation);
  } catch (error) { failure = error; throw error; }
  finally {
    closeBorrowed?.();
    try {
      for (const lease of leases) { proofRetirements.add(lease); await lease.endAllocationPhase(); proofRetirements.delete(lease); }
    } catch (cleanup) {
      const error = new Error("Native publication reader retains its exact real allocation for retirement.", { cause: cleanup });
      Object.assign(error, { operationError: failure });
      throw error;
    }
  }
}
