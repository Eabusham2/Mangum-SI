import { createHash, randomUUID } from "node:crypto";
import { constants, createReadStream } from "node:fs";
import { lstat, mkdir, open, opendir, readFile, readdir, rename, unlink } from "node:fs/promises";
import { dirname, join } from "node:path";
import { StringDecoder } from "node:string_decoder";
import { freemem } from "node:os";
import { getHeapStatistics } from "node:v8";
import { DatabaseSync } from "node:sqlite";
import type { ActionEvent, ToolExecutionResult, ToolInvocation } from "../shared/types";
import { sqliteFilename } from "./sqliteFilename";
import { checkedUltraToolTiming } from "../shared/ultraToolTiming";
import { readUnresolvedNativeToolIntent, unresolvedNativeToolIntentError, type UnresolvedNativeToolIntent } from "./toolIntentJournal";
import { checkedInheritedImaginationDelivery, sameNativeImaginationDelivery,
  type InheritedImaginationDelivery } from "./ultraInheritedImagination";
import { admitNativeImaginationPublicationRead, receivedNativeImagination } from "./nativeImaginationReceive";
import { rewriteNativeJsonValues } from "./nativeJsonValues";

export interface NativeImaginationAcknowledgementObligation {
  format: "omni-main-native-imagination-publication";
  version: 1;
  delivery: InheritedImaginationDelivery;
  state: "pending" | "retired";
  attempts: number;
  updatedAt: string;
  error?: string;
}

export interface CompletedActionEvidenceReceipt {
  brainId: string; evidenceId: string; executionId: string; evidenceSha256: string;
  committed: true; processed: boolean; duplicate: boolean;
  sourceIdentity?: string; commitSequence?: number;
  webImage?: import("../shared/webImages").WebImageLearningReceipt;
  connectedMini?: {
    format: "omni-mini-connected-action-result-learning"; version: 1;
    traceId: string; turnId: string; neuralActionId: string; actionEventId: string; nativeTraceId: string;
    observationId: string; payloadSha256: string; payloadBytes: number; parameterChecksumBefore: string;
    parameterChecksumAfter: string; trainingWindows: number; regions: string[];
  };
  connectedMiniSelectedRootSha256?: string;
}
export interface CompletedActionEvidenceJob {
  format: "omni-action-result-learning-job-v1";
  brainId: string; evidenceId: string; executionId: string; evidenceSha256: string;
  state: "pending" | "complete";
  createdAt: string; updatedAt: string; attempts: number;
  provenance: Record<string, unknown>;
  route?: { eventId: string; utterance: string; toolId: string; action: string; arguments: Record<string, unknown>;
    /** Stamped only from the actual Main action context, never tool arguments. */
    chatTurnId?: string };
  routeComplete: boolean;
  /** Separate capability training was not performed. The exact consequence
   * receipt is retained without representing a refused route as trained. */
  routeDisposition?: "unsupported-connected-mini" | "forgetting-source-refused";
  receipt?: CompletedActionEvidenceReceipt;
  error?: string;
  /** Learning-only continuation of a retained native cursor, never an effect/grant. */
  mergeContinuation?: { pendingId: string; originalEvidenceId: string; parentId: string };
  /** Durable host-publication acknowledgement, independent of neural learning. */
  nativeImagination?: NativeImaginationAcknowledgementObligation | null;
}

const digest = (text: string): string => createHash("sha256").update(text, "utf8").digest("hex");
const hex = /^[a-f0-9]{64}$/;
const uuid = /^[a-f0-9-]{36}$/i;
const CHUNK = 64 * 1024;
const safeId = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;

export interface CleanedActionEvidenceTombstone {
  format: "omni-cleaned-action-evidence"; version: 1;
  brainId: string; evidenceId: string; evidenceSha256: string; operationId: string;
  originBrainId: string; executionId: string; actionEventId: string;
  chatTurnId?: string; neuralActionId?: string;
  /** Hash of protocol identity plus the canonical operand hash, never raw operands. */
  effectSha256: string;
  /** Explicit remapped learning-only identity; immutable source attribution stays. */
  capturedEvidenceId?: string;
}
export interface UnlearningEvidenceRecord {
  id: string; sha256: string; text: string; logicalId: string; turnId?: string; actionEventId?: string;
}
export function validateCleanedActionEvidenceTombstone(value: unknown, brainId?: string): CleanedActionEvidenceTombstone {
  const row = value as CleanedActionEvidenceTombstone;
  const required = ["format", "version", "brainId", "evidenceId", "evidenceSha256", "operationId", "originBrainId", "executionId", "actionEventId", "effectSha256"];
  if (!row || typeof row !== "object" || Array.isArray(row) || row.format !== "omni-cleaned-action-evidence" || row.version !== 1 ||
      required.some(key => !Object.hasOwn(row, key)) || Object.keys(row).some(key => ![...required, "chatTurnId", "neuralActionId", "capturedEvidenceId"].includes(key)) ||
      ![row.brainId, row.originBrainId, row.operationId, row.actionEventId].every(value => typeof value === "string" && safeId.exec(value)?.[0] === value) ||
      brainId !== undefined && row.brainId !== brainId || !uuid.test(row.executionId) ||
      ![row.evidenceId, row.evidenceSha256, row.effectSha256].every(value => typeof value === "string" && hex.exec(value)?.[0] === value) ||
      (row.capturedEvidenceId ?? row.evidenceId) !== digest(`${row.originBrainId}\0${row.executionId}\0completed-action-result-v1`) ||
      row.capturedEvidenceId !== undefined && (typeof row.capturedEvidenceId !== "string" || !hex.test(row.capturedEvidenceId)) ||
      row.chatTurnId !== undefined && (typeof row.chatTurnId !== "string" || safeId.exec(row.chatTurnId)?.[0] !== row.chatTurnId) ||
      row.neuralActionId !== undefined && (typeof row.neuralActionId !== "string" || !/^[a-f0-9]{32}$/.test(row.neuralActionId)))
    throw new Error("Invalid cleaned completed-effect tombstone.");
  return row;
}
function effectHash(toolId: string, action: string, args: Record<string, unknown>): string {
  return digest(JSON.stringify([toolId, action, effectArguments(args, toolId)]));
}

function effectArguments(value: Record<string, unknown>, toolId: string): string {
  const normalized = { ...value };
  if (toolId === "modality.imagine") { delete normalized.neuralActionId; delete normalized.chatTurnId; }
  const canonical = (item: unknown): string => Array.isArray(item) ? `[${item.map(canonical).join(",")}]` : item && typeof item === "object"
    ? `{${Object.keys(item).filter(key => (item as Record<string, unknown>)[key] !== undefined).sort().map(key => `${JSON.stringify(key)}:${canonical((item as Record<string, unknown>)[key])}`).join(",")}}`
    : JSON.stringify(item);
  return digest(canonical(normalized));
}

export function actualTerminalToolOutcome(value: ToolExecutionResult | undefined): value is ToolExecutionResult {
  return Boolean(value && typeof value.finishedAt === "string" && Number.isFinite(Date.parse(value.finishedAt)) &&
    (value.state === "complete" || value.state === "failed" && value.dispatchStarted === true));
}

async function readSavedEvidenceJob(path: string): Promise<CompletedActionEvidenceJob> {
  const info = await lstat(path), reserve = 64 * 1024 * 1024, need = info.size * 12;
  if (!info.isFile() || info.isSymbolicLink()) throw new Error("Saved evidence manifest is not a regular owned file.");
  if (getHeapStatistics().heap_size_limit - process.memoryUsage().heapUsed - reserve < need || freemem() - reserve < need) {
    throw new Error("Saved evidence metadata awaits physical transfer RAM.");
  }
  return validateActionEvidenceJob(JSON.parse(await readFile(path, "utf8")));
}

export async function actionEvidenceFileHash(path: string): Promise<string> {
  const info = await lstat(path);
  if (!info.isFile() || info.isSymbolicLink()) throw new Error("Evidence must be a regular owned file.");
  const sha = createHash("sha256");
  for await (const chunk of createReadStream(path, { highWaterMark: CHUNK })) sha.update(chunk);
  return sha.digest("hex");
}

async function evidenceHeader(path: string, admit: (bytes: number) => Promise<void>): Promise<Record<string, unknown>> {
  const decoder = new StringDecoder("utf8"); let prefix = "";
  let position = 0, depth = 0, quotedValue = false, escaped = false, expectingKey = false,
    keyStart = -1, separator = -1;
  for await (const bytes of createReadStream(path, { highWaterMark: CHUNK })) {
    await admit((prefix.length + (bytes as Buffer).length) * 8);
    prefix += decoder.write(bytes as Buffer);
    for (; position < prefix.length; position += 1) {
      const character = prefix[position]!;
      if (quotedValue) {
        if (escaped) { escaped = false; continue; }
        if (character === "\\") { escaped = true; continue; }
        if (character !== '"') continue;
        quotedValue = false;
        if (keyStart >= 0) {
          const key = JSON.parse(prefix.slice(keyStart, position + 1)) as string;
          keyStart = -1; expectingKey = false;
          if (key === "outputPresent") return JSON.parse(`${prefix.slice(0, separator)}}`) as Record<string, unknown>;
        }
        continue;
      }
      if (character === '"') { quotedValue = true; keyStart = depth === 1 && expectingKey ? position : -1; }
      else if (character === "{" || character === "[") { depth += 1; if (depth === 1) expectingKey = true; }
      else if (character === "}" || character === "]") depth -= 1;
      else if (character === "," && depth === 1) { expectingKey = true; separator = position; }
    }
  }
  throw new Error("Evidence has no complete actual-outcome header.");
}

function* quoted(text: string): Generator<string> {
  yield '"';
  let chunk = "";
  for (const character of text) {
    const point = character.codePointAt(0)!;
    chunk += character === '"' ? '\\"' : character === "\\" ? "\\\\" :
      point < 0x20 || (point >= 0xD800 && point <= 0xDFFF) ? `\\u${point.toString(16).padStart(4, "0")}` : character;
    if (chunk.length >= CHUNK) { yield chunk; chunk = ""; }
  }
  if (chunk) yield chunk;
  yield '"';
}

/** Bounded JSON wire chunks; never stringify an entire result into RAM. */
export function* actionEvidenceJsonChunks(value: unknown, parents = new Set<object>()): Generator<string> {
  if (typeof value === "string") { yield* quoted(value); return; }
  if (value === null || typeof value === "boolean") { yield String(value); return; }
  if (typeof value === "number") {
    if (!Number.isFinite(value)) throw new Error("Completed evidence contains a nonfinite value.");
    yield JSON.stringify(value); return;
  }
  if (typeof value !== "object" || parents.has(value)) throw new Error("Completed evidence must be noncyclic explicit JSON data.");
  if (!Array.isArray(value) && ![Object.prototype, null].includes(Object.getPrototypeOf(value))) throw new Error("Completed evidence cannot invoke implicit object conversion.");
  if (Object.getOwnPropertySymbols(value).length) throw new Error("Completed evidence contains non-JSON keys.");
  parents.add(value);
  try {
    yield Array.isArray(value) ? "[" : "{";
    let count = 0;
    if (Array.isArray(value)) {
      for (let index = 0; index < value.length; index += 1) {
        const field = Object.getOwnPropertyDescriptor(value, String(index));
        if (!field || !("value" in field)) throw new Error("Completed evidence has a sparse/accessor array.");
        if (count++) yield ",";
        yield* actionEvidenceJsonChunks(field.value, parents);
      }
    } else {
      for (const key in value) {
        if (!Object.hasOwn(value, key)) continue;
        const field = Object.getOwnPropertyDescriptor(value, key)!;
        if (!("value" in field)) throw new Error("Completed evidence cannot evaluate accessors.");
        if (field.value === undefined) continue; // an absent optional JSON field, not invented data
        if (count++) yield ",";
        yield* quoted(key); yield ":";
        yield* actionEvidenceJsonChunks(field.value, parents);
      }
    }
    yield Array.isArray(value) ? "]" : "}";
  } finally { parents.delete(value); }
}

export function validateActionEvidenceJob(value: unknown, brainId?: string): CompletedActionEvidenceJob {
  const job = value as CompletedActionEvidenceJob;
  if (!job || job.format !== "omni-action-result-learning-job-v1" ||
      typeof job.brainId !== "string" || (brainId !== undefined && job.brainId !== brainId) ||
      !hex.test(job.evidenceId) || !uuid.test(job.executionId) || !hex.test(job.evidenceSha256) ||
      !["pending", "complete"].includes(job.state) || !job.provenance || typeof job.provenance !== "object" ||
      !Number.isSafeInteger(job.attempts) || job.attempts < 0 || typeof job.routeComplete !== "boolean") {
    throw new Error("Invalid durable completed-action evidence job.");
  }
  if (job.mergeContinuation && (!hex.test(job.mergeContinuation.pendingId) || !hex.test(job.mergeContinuation.originalEvidenceId) ||
    !/^[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}$/.test(job.mergeContinuation.parentId) ||
    Object.keys(job.mergeContinuation).sort().join(",") !== "originalEvidenceId,parentId,pendingId")) {
    throw new Error("Invalid merged action-result learning continuation.");
  }
  if (job.route?.chatTurnId !== undefined && (typeof job.route.chatTurnId !== "string" || safeId.exec(job.route.chatTurnId)?.[0] !== job.route.chatTurnId ||
      job.provenance.chatTurnId !== undefined && job.provenance.chatTurnId !== job.route.chatTurnId))
    throw new Error("Completed route evidence lost its actual Main chat-turn identity.");
  if (job.receipt) validateActionEvidenceReceipt(job.receipt, job);
  if (job.nativeImagination) {
    const pending = job.nativeImagination;
    checkedInheritedImaginationDelivery(pending.delivery);
    if (pending.format !== "omni-main-native-imagination-publication" || pending.version !== 1 ||
        !["pending", "retired"].includes(pending.state) || !Number.isSafeInteger(pending.attempts) || pending.attempts < 0 ||
        typeof pending.updatedAt !== "string" || !Number.isFinite(Date.parse(pending.updatedAt)) ||
        (pending.error !== undefined && typeof pending.error !== "string") ||
        Object.keys(pending).some(key => !["format", "version", "delivery", "state", "attempts", "updatedAt", "error"].includes(key)) ||
        pending.delivery.authorizationExecutionId !== job.executionId ||
        pending.delivery.brainId !== job.provenance.originBrainId || pending.delivery.turnId !== job.provenance.chatTurnId ||
        pending.delivery.rootActionId !== job.provenance.neuralActionId || job.provenance.toolId !== "modality.imagine" ||
        job.provenance.action !== "generate" || job.provenance.executionState !== "complete")
      throw new Error("Native imagination publication obligation lost its original execution.");
  }
  if (job.provenance.ultraTiming !== undefined) checkedUltraToolTiming(job.provenance.ultraTiming,
    { brainId: String(job.provenance.originBrainId), executionId: job.executionId });
  if (job.routeDisposition !== undefined && (job.routeComplete || !job.route || !job.receipt ||
      (job.routeDisposition === "unsupported-connected-mini" ? !job.receipt.connectedMini :
        job.routeDisposition !== "forgetting-source-refused" || !!job.receipt.connectedMini)))
    throw new Error("Completed evidence has no exact route disposition.");
  if (job.state === "complete" && (!job.receipt || !job.routeComplete && !job.routeDisposition)) throw new Error("Completed evidence job lacks exact neural/route receipts.");
  return job;
}

export { readSavedEvidenceJob as readSavedActionEvidenceJob };

/** Recover an immutable captured outcome without modifying its source queue. */
export async function readUnmanifestedActionEvidence(path: string, brainId: string, evidenceId: string,
  admit: (bytes: number) => Promise<void>): Promise<CompletedActionEvidenceJob> {
  const header = await evidenceHeader(path, admit);
  if (header.format !== "omni-completed-action-result-v1" || header.evidenceId !== evidenceId || !uuid.test(String(header.executionId)) ||
    typeof header.completedAt !== "string" || !Number.isFinite(Date.parse(header.completedAt))) throw new Error("Orphan evidence has invalid identity.");
  const { executionId, evidenceId: _id, startedAt: _started, arguments: _arguments, learningRoute, ...provenance } = header;
  const route = learningRoute as CompletedActionEvidenceJob["route"];
  return validateActionEvidenceJob({ format: "omni-action-result-learning-job-v1", brainId, evidenceId,
    executionId: String(executionId), evidenceSha256: await actionEvidenceFileHash(path), state: "pending",
    createdAt: header.completedAt, updatedAt: header.completedAt, attempts: 0, provenance, ...(route ? { route } : {}), routeComplete: !route });
}

export function validateActionEvidenceReceipt(value: unknown, expected: Pick<CompletedActionEvidenceJob,
  "brainId" | "evidenceId" | "executionId" | "evidenceSha256">): CompletedActionEvidenceReceipt {
  const result = value as CompletedActionEvidenceReceipt;
  if (!result || result.brainId !== expected.brainId || result.evidenceId !== expected.evidenceId ||
      result.executionId !== expected.executionId || result.evidenceSha256 !== expected.evidenceSha256 ||
      result.committed !== true || typeof result.processed !== "boolean" || typeof result.duplicate !== "boolean" ||
      (!result.processed && !result.duplicate)) throw new Error("Completed-action learning receipt has a different owner or is not committed.");
  if (result.webImage) {
    const image = result.webImage;
    if (image.format !== "omni-web-image-learning" || image.version !== 1 || ![image.selectionSha256, image.referenceId, image.sourceSha256, image.sourceIdentity, image.transactionId].every(value => hex.test(value)) ||
      !Number.isSafeInteger(image.sourceBytes) || image.sourceBytes < 1 || image.committed !== true || image.duplicate !== result.duplicate || image.sourceIdentity !== result.sourceIdentity) throw new Error("Selected image has no exact committed native media receipt.");
  }
  if (result.connectedMini !== undefined || result.connectedMiniSelectedRootSha256 !== undefined) {
    const mini = result.connectedMini, values = mini && [mini.traceId, mini.observationId, mini.payloadSha256,
      mini.parameterChecksumBefore, mini.parameterChecksumAfter, result.sourceIdentity, result.connectedMiniSelectedRootSha256];
    if (!mini || Object.keys(mini).length !== 14 || mini.format !== "omni-mini-connected-action-result-learning" || mini.version !== 1 ||
        !values?.every(value => typeof value === "string" && hex.test(value)) || mini.traceId !== result.sourceIdentity ||
        mini.parameterChecksumBefore === mini.parameterChecksumAfter || result.processed === result.duplicate || result.webImage !== undefined ||
        typeof mini.nativeTraceId !== "string" || !/^[a-f0-9]{32}$/.test(mini.nativeTraceId) ||
        typeof mini.neuralActionId !== "string" || !/^[a-f0-9]{32}$/.test(mini.neuralActionId) ||
        ![mini.turnId, mini.actionEventId].every(id => typeof id === "string" && safeId.test(id)) ||
        !Number.isSafeInteger(mini.payloadBytes) || mini.payloadBytes < 1 || mini.payloadBytes > 32 * 1024 ||
        !Number.isSafeInteger(mini.trainingWindows) || mini.trainingWindows < 1 || mini.trainingWindows > mini.payloadBytes + 1 ||
        typeof result.commitSequence !== "number" || !Number.isSafeInteger(result.commitSequence) || result.commitSequence < 1 ||
        !Array.isArray(mini.regions) || mini.regions.length < 2 || mini.regions.some((id, index) => id !== `mini-region-${index}`))
      throw new Error("Completed read-only outcome has no exact selected Connected Mini learning receipt.");
  }
  return result;
}

export class CompletedActionEvidenceStore {
  readonly directory: string;
  private readonly staged = new Map<string, Promise<CompletedActionEvidenceJob>>();
  private recoveryIndexTail: Promise<unknown> = Promise.resolve();
  private recoveryIndexFresh = false;
  private readonly jobWrites = new Map<string, Promise<unknown>>();
  private readonly sourceWrites = new Map<string, Promise<unknown>>();
  constructor(readonly enginePath: string, readonly brainId: string,
    private readonly admit: (bytes: number, directory: string, writing?: boolean) => Promise<void>) {
    this.directory = join(enginePath, "action-result-learning");
  }
  evidencePath(id: string): string { if (!hex.test(id)) throw new Error("Invalid evidence ID."); return join(this.directory, "evidence", `${id}.jsonl`); }
  jobPath(id: string): string { if (!hex.test(id)) throw new Error("Invalid evidence ID."); return join(this.directory, "jobs", `${id}.json`); }
  private tombstonePath(id: string): string { if (!hex.test(id)) throw new Error("Invalid evidence ID."); return join(this.directory, "tombstones", `${id}.json`); }
  private async sourceWrite<T>(ids: readonly string[], operation: () => Promise<T>, index = 0): Promise<T> {
    const id = ids[index];
    if (id === undefined) return operation();
    const prior = this.sourceWrites.get(id) ?? Promise.resolve();
    const pending = prior.catch(() => undefined).then(() => this.sourceWrite(ids, operation, index + 1));
    this.sourceWrites.set(id, pending);
    try { return await pending; } finally { if (this.sourceWrites.get(id) === pending) this.sourceWrites.delete(id); }
  }
  private async ownedDirectory(kind: "evidence" | "jobs" | "tombstones"): Promise<string | undefined> {
    const engine = await lstat(this.enginePath);
    if (!engine.isDirectory() || engine.isSymbolicLink()) throw new Error("Evidence owner no longer has a real engine directory.");
    for (const path of [this.directory, join(this.directory, kind)]) {
      const info = await lstat(path).catch((error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return undefined; throw error; });
      if (!info) return undefined;
      if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Evidence inventory directory is unsafe.");
    }
    return join(this.directory, kind);
  }
  private async ownedBytes(path: string): Promise<Buffer> {
    const file = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
    try {
      const before = await file.stat({ bigint: true }), named = await lstat(path, { bigint: true });
      if (!before.isFile() || named.isSymbolicLink() || before.dev !== named.dev || before.ino !== named.ino || before.size > BigInt(Number.MAX_SAFE_INTEGER))
        throw new Error("Evidence cleanup source is not an owned regular file.");
      await this.admit(Number(before.size) * 12 + 131072, this.directory, false);
      const bytes = await file.readFile(), after = await file.stat({ bigint: true }), final = await lstat(path, { bigint: true });
      if (before.dev !== after.dev || before.ino !== after.ino || before.size !== after.size || before.mtimeNs !== after.mtimeNs || before.ctimeNs !== after.ctimeNs ||
          final.isSymbolicLink() || before.dev !== final.dev || before.ino !== final.ino || before.size !== final.size || before.mtimeNs !== final.mtimeNs || before.ctimeNs !== final.ctimeNs)
        throw new Error("Evidence cleanup source changed during its exact read.");
      return bytes;
    } finally { await file.close(); }
  }
  private async tombstone(id: string): Promise<CleanedActionEvidenceTombstone | undefined> {
    if (!await this.ownedDirectory("tombstones")) return undefined;
    try {
      const row = validateCleanedActionEvidenceTombstone(JSON.parse((await this.ownedBytes(this.tombstonePath(id))).toString("utf8")), this.brainId);
      if (row.evidenceId !== id) throw new Error("Cleaned effect tombstone filename changed its exact identity.");
      return row;
    }
    catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined; throw error; }
  }
  private async requireUncleaned(id: string): Promise<void> {
    if (await this.tombstone(id)) throw new Error("This completed effect's source was cleaned by user request; it cannot be restored, learned or repeated.");
  }
  private async evidenceSource(id: string): Promise<{ bytes: Buffer; sha256: string; body: Record<string, unknown>; text: string }> {
    if (!await this.ownedDirectory("evidence")) throw new Error("Evidence cleanup source is unavailable.");
    const bytes = await this.ownedBytes(this.evidencePath(id)), text = bytes.toString("utf8"), sha256 = createHash("sha256").update(bytes).digest("hex");
    if (!Buffer.from(text, "utf8").equals(bytes)) throw new Error("Evidence source is not exact UTF-8 text.");
    rewriteNativeJsonValues(text, new Map());
    const body = JSON.parse(text) as Record<string, unknown>;
    const job = await this.read(id), merge = job?.provenance.mergeSource as Record<string, unknown> | undefined;
    const capturedId = merge?.capturedEvidenceId ?? merge?.evidenceId ?? id;
    if (!body || body.format !== "omni-completed-action-result-v1" || body.evidenceId !== capturedId || !uuid.test(String(body.executionId)) ||
        typeof body.originBrainId !== "string" || safeId.exec(body.originBrainId)?.[0] !== body.originBrainId ||
        capturedId !== digest(`${body.originBrainId}\0${body.executionId}\0completed-action-result-v1`) ||
        capturedId !== id && (!job || !merge || merge.evidenceSha256 !== sha256) ||
        !body.arguments || typeof body.arguments !== "object" || Array.isArray(body.arguments) ||
        typeof body.toolId !== "string" || typeof body.action !== "string" || typeof body.actionEventId !== "string" ||
        safeId.exec(body.actionEventId)?.[0] !== body.actionEventId || !["complete", "failed"].includes(String(body.executionState)) ||
        body.executionState === "failed" && body.dispatchStarted !== true)
      throw new Error("Evidence cleanup source lost its actual completed owner/binding.");
    if (job && (job.evidenceSha256 !== sha256 || job.executionId !== body.executionId)) throw new Error("Evidence source differs from its exact queue seal.");
    return { bytes, sha256, body, text };
  }
  /** Page actual full bodies; the caller privately aliases their identities for
   * classification. The limit bounds one page, never the total history. */
  async unlearningInventory(afterId?: string, limit = 32): Promise<{ records: UnlearningEvidenceRecord[]; nextAfterId?: string }> {
    if (afterId !== undefined && !hex.test(afterId) || !Number.isSafeInteger(limit) || limit < 1) throw new Error("Invalid evidence cleanup cursor/page size.");
    const directory = await this.ownedDirectory("evidence");
    if (!directory) return { records: [] };
    const ids: string[] = [];
    for await (const entry of await opendir(directory)) {
      if (entry.name.endsWith(".tmp")) continue;
      if (!/^[a-f0-9]{64}\.jsonl$/.test(entry.name) || !entry.isFile() || entry.isSymbolicLink()) throw new Error("Evidence cleanup inventory is unsafe.");
      const id = entry.name.slice(0, -6);
      if (afterId !== undefined && id <= afterId) continue;
      if (await this.tombstone(id)) throw new Error("Cleaned evidence still has raw bytes; finish its exact cleanup before another inventory.");
      if (ids.length <= limit || id < ids[ids.length - 1]!) {
        await this.admit((ids.length + 1) * 512, this.directory, false);
        ids.push(id); ids.sort(); if (ids.length > limit + 1) ids.pop();
      }
    }
    const records: UnlearningEvidenceRecord[] = [];
    let retainedBytes = 0;
    for (const id of ids.slice(0, limit)) {
      const source = await this.evidenceSource(id);
      retainedBytes += source.bytes.length;
      await this.admit(retainedBytes * 12 + 131072, this.directory, false);
      records.push({ id, logicalId: id, sha256: source.sha256, text: source.text,
        ...(typeof source.body.chatTurnId === "string" ? { turnId: source.body.chatTurnId } : {}),
        actionEventId: String(source.body.actionEventId) });
    }
    return { records, ...(ids.length > limit ? { nextAfterId: records.at(-1)!.id } : {}) };
  }
  /** Main already holds its owner writer and committed source fence. No paths,
   * new execution grants or inferred records can enter this CAS deletion. */
  async applyUnlearning(selections: readonly { id: string; sha256: string }[], operationId: string,
    requireCurrent: () => Promise<void>): Promise<{ removedEvidence: number; removedJobs: number; tombstonedEffects: number; committed: true }> {
    if (typeof operationId !== "string" || safeId.exec(operationId)?.[0] !== operationId || typeof requireCurrent !== "function" || !Array.isArray(selections))
      throw new Error("Evidence cleanup requires its actual operation and current host authority.");
    const selected = selections.map(value => {
      if (!value || Object.keys(value).sort().join(",") !== "id,sha256" || !hex.test(value.id) || !hex.test(value.sha256)) throw new Error("Invalid exact evidence selection.");
      return { id: value.id, sha256: value.sha256 };
    });
    if (new Set(selected.map(value => value.id)).size !== selected.length) throw new Error("Evidence cleanup cannot repeat a selected identity.");
    return this.sourceWrite(selected.map(value => value.id).sort(), async () => {
      await requireCurrent();
      if (!selected.length) {
        await this.ownedDirectory("evidence");
        return { removedEvidence: 0, removedJobs: 0, tombstonedEffects: 0, committed: true };
      }
      const checked: Array<{ id: string; sha256: string; tombstone: CleanedActionEvidenceTombstone }> = [];
      for (const selection of selected) {
        await requireCurrent();
        const prior = await this.tombstone(selection.id);
        if (prior) {
          if (prior.evidenceSha256 !== selection.sha256) throw new Error("Cleaned evidence selection changed its exact hash.");
          checked.push({ ...selection, tombstone: prior }); continue;
        }
        const source = await this.evidenceSource(selection.id);
        if (source.sha256 !== selection.sha256) throw new Error("Evidence cleanup CAS hash changed; no selected source was removed.");
        const job = await this.read(selection.id);
        if (job?.nativeImagination?.state === "pending") throw new Error("Retire the existing native publication before cleaning its evidence source.");
        const row = source.body;
        const tombstone = validateCleanedActionEvidenceTombstone({ format: "omni-cleaned-action-evidence", version: 1, brainId: this.brainId,
          evidenceId: selection.id, evidenceSha256: selection.sha256, operationId, originBrainId: row.originBrainId, executionId: row.executionId,
          actionEventId: row.actionEventId, ...(row.chatTurnId === undefined ? {} : { chatTurnId: row.chatTurnId }),
          ...(row.neuralActionId === undefined ? {} : { neuralActionId: row.neuralActionId }),
          ...(row.evidenceId === selection.id ? {} : { capturedEvidenceId: row.evidenceId }),
          effectSha256: effectHash(String(row.toolId), String(row.action), row.arguments as Record<string, unknown>) }, this.brainId);
        checked.push({ ...selection, tombstone });
      }
      await requireCurrent(); await this.prepare();
      const directory = join(this.directory, "tombstones");
      await mkdir(directory).catch((error: NodeJS.ErrnoException) => { if (error.code !== "EEXIST") throw error; });
      await this.ownedDirectory("tombstones");
      let removedEvidence = 0, removedJobs = 0;
      for (const item of checked) await this.jobWrite(item.id, async () => {
        await requireCurrent();
        if (!await this.tombstone(item.id)) await this.writeTombstone(item.tombstone, requireCurrent);
        this.recoveryIndexFresh = false;
        const path = this.evidencePath(item.id);
        const present = await lstat(path).catch((error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return undefined; throw error; });
        if (present) {
          if (!present.isFile() || present.isSymbolicLink() || await actionEvidenceFileHash(path) !== item.sha256)
            throw new Error("Evidence cleanup source changed after its tombstone; no changed body was removed.");
          await requireCurrent(); await unlink(path); removedEvidence++;
        }
        const jobPath = this.jobPath(item.id), job = await lstat(jobPath).catch((error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return undefined; throw error; });
        if (job) {
          if (!job.isFile() || job.isSymbolicLink()) throw new Error("Evidence cleanup queue file is unsafe.");
          const raw = validateActionEvidenceJob(JSON.parse((await this.ownedBytes(jobPath)).toString("utf8")), this.brainId);
          if (raw.evidenceSha256 !== item.sha256 || raw.executionId !== item.tombstone.executionId) throw new Error("Evidence cleanup queue changed its exact source.");
          await requireCurrent(); await unlink(jobPath); removedJobs++;
        }
      });
      for (const kind of ["evidence", "jobs", "tombstones"] as const) {
        const directory = await this.ownedDirectory(kind);
        if (directory && process.platform !== "win32") { const file = await open(directory, "r"); try { await file.sync(); } finally { await file.close(); } }
      }
      return { removedEvidence, removedJobs, tombstonedEffects: checked.length, committed: true };
    });
  }
  private async writeTombstone(value: CleanedActionEvidenceTombstone, requireCurrent: () => Promise<void>): Promise<void> {
    const row = validateCleanedActionEvidenceTombstone(value, this.brainId), path = this.tombstonePath(row.evidenceId);
    const temporary = `${path}.${randomUUID()}.tmp`, body = JSON.stringify(row) + "\n";
    await this.admit(Buffer.byteLength(body) * 4 + 65536, this.directory, true);
    await requireCurrent();
    const file = await open(temporary, "wx", 0o600);
    try { await file.writeFile(body, "utf8"); await file.sync(); await file.close(); await requireCurrent(); await rename(temporary, path); }
    catch (error) { await file.close().catch(() => undefined); await unlink(temporary).catch(() => undefined); throw error; }
    if (process.platform !== "win32") { const parent = await open(dirname(path), "r"); try { await parent.sync(); } finally { await parent.close(); } }
  }
  async admitNativePublicationRead(bytes: number): Promise<void> {
    if (!Number.isSafeInteger(bytes) || bytes < 0) throw new Error("Native publication transfer extent is invalid.");
    await admitNativeImaginationPublicationRead(this.brainId, bytes);
    await this.admit(bytes, this.directory, false);
  }
  /** Exact operational replay prevention, not neural memory or text retrieval. */
  recoverNativeEffect(invocation: ToolInvocation, owner: { turnId: string; neuralActionId: string },
    restoreInlineFile?: (original: UnresolvedNativeToolIntent, retained?: ToolExecutionResult) => Promise<ToolExecutionResult | undefined>): Promise<ToolExecutionResult | undefined> {
    const operation = this.recoveryIndexTail.then(async () => {
      const result = await this.recoverNativeEffectOwned(invocation, owner);
      const refreshInline = Boolean(restoreInlineFile && result && (
        result.state === "complete" && result.output && typeof result.output === "object" &&
          (result.output as Record<string, unknown>).generatedDuringChat === true ||
        // A terminal wait failure without a result is not proof that native
        // file publication failed. The immutable failure remains historical.
        result.state === "failed" && result.dispatchStarted === true && result.output === undefined));
      if (result && !refreshInline) return result;
      const original = await readUnresolvedNativeToolIntent(dirname(this.enginePath), invocation,
        { brainId: this.brainId, chatTurnId: owner.turnId, nativeActionId: owner.neuralActionId },
        bytes => this.admit(bytes, this.directory, false));
      if (!original) return result;
      const recovered = await restoreInlineFile?.(original, result);
      if (!recovered) {
        if (result) return result;
        throw unresolvedNativeToolIntentError();
      }
      if (recovered.id !== original.executionId || recovered.startedAt !== original.startedAt || recovered.toolId !== invocation.toolId ||
          recovered.action !== invocation.action || recovered.state !== "complete" || result && recovered.id !== result.id)
        throw new Error("The recovered terminal effect changed its actual Main execution.");
      return recovered;
    });
    this.recoveryIndexTail = operation.catch(() => undefined); return operation;
  }
  private async recoverNativeEffectOwned(invocation: ToolInvocation, owner: { turnId: string; neuralActionId: string }): Promise<ToolExecutionResult | undefined> {
    if (invocation.brainId !== this.brainId || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(owner.turnId) || !/^[a-f0-9]{32}$/.test(owner.neuralActionId)) {
      throw new Error("Retained effect lookup requires a controller-owned native turn/action.");
    }
    const cleaned = await this.ownedDirectory("tombstones");
    if (cleaned) for await (const entry of await opendir(cleaned)) {
      if (entry.name.endsWith(".tmp")) continue;
      if (!/^[a-f0-9]{64}\.json$/.test(entry.name) || !entry.isFile() || entry.isSymbolicLink()) throw new Error("Cleaned effect inventory is unsafe.");
      const row = await this.tombstone(entry.name.slice(0, -5));
      if (row?.chatTurnId !== owner.turnId || row.neuralActionId !== owner.neuralActionId) continue;
      if (row.effectSha256 !== effectHash(invocation.toolId, invocation.action, invocation.arguments))
        throw new Error("A cleaned performed action changed its operands; its external effect will not be repeated.");
      throw new Error("This external effect was already performed and its source was cleaned by user request; it will not be repeated or reconstructed.");
    }
    const directory = join(this.directory, "evidence"), info = await lstat(directory, { bigint: true }).catch((error: NodeJS.ErrnoException) => {
      if (error.code === "ENOENT") return undefined; throw error;
    });
    if (!info) return undefined;
    if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Retained effect directory is unsafe.");
    const indexPath = join(this.directory, "native-effect-index.sqlite3");
    const prior = await lstat(indexPath).catch((error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return undefined; throw error; });
    if (prior && (!prior.isFile() || prior.isSymbolicLink())) throw new Error("Retained effect index is not an owned regular cache.");
    await this.admit(131072, this.directory, true);
    const database = new DatabaseSync(sqliteFilename(indexPath));
    try {
      database.exec("PRAGMA cache_size=-256; PRAGMA journal_mode=DELETE; CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY,value TEXT) WITHOUT ROWID; CREATE TABLE IF NOT EXISTS effects(evidence_id TEXT PRIMARY KEY,sha256 TEXT NOT NULL,turn_id TEXT,native_id TEXT,tool_id TEXT,action TEXT,args_sha256 TEXT) WITHOUT ROWID; CREATE INDEX IF NOT EXISTS by_native ON effects(turn_id,native_id)");
      const epoch = [info.dev, info.ino, info.mtimeNs, info.ctimeNs].join(":"), indexed = database.prepare("SELECT value FROM state WHERE key='evidence-mtime'").get();
      if (!this.recoveryIndexFresh || indexed?.value !== epoch) {
        for await (const entry of await opendir(directory)) {
          if (entry.name.endsWith(".tmp")) continue;
          if (!/^[a-f0-9]{64}\.jsonl$/.test(entry.name) || !entry.isFile() || entry.isSymbolicLink()) throw new Error("Retained effect evidence inventory is unsafe.");
          const evidenceId = entry.name.slice(0, -6);
          if (database.prepare("SELECT 1 FROM effects WHERE evidence_id=?").get(evidenceId)) continue;
          const path = this.evidencePath(evidenceId), header = await evidenceHeader(path, bytes => this.admit(bytes, this.directory, false));
          if (header.format !== "omni-completed-action-result-v1" || header.evidenceId !== evidenceId || !uuid.test(String(header.executionId)) ||
              typeof header.originBrainId !== "string" || digest(`${header.originBrainId}\0${header.executionId}\0completed-action-result-v1`) !== evidenceId) {
            throw new Error("Retained completed effect has invalid immutable provenance.");
          }
          const sha = await actionEvidenceFileHash(path), job = await this.read(evidenceId);
          if (job && job.evidenceSha256 !== sha) throw new Error("Retained effect differs from its durable queue seal.");
          // Fork/import rekeys queue ownership only. Immutable executed data
          // stays attributable to its original owner and cannot grant access.
          if (job && job.brainId !== this.brainId) throw new Error("Retained effect queue belongs to another instance.");
          const args = header.arguments;
          if (!args || typeof args !== "object" || Array.isArray(args)) throw new Error("Retained effect lost its actual operands.");
          await this.admit(4096, this.directory, true);
          database.prepare("INSERT INTO effects VALUES(?,?,?,?,?,?,?)").run(evidenceId, sha,
            typeof header.chatTurnId === "string" ? header.chatTurnId : null, typeof header.neuralActionId === "string" ? header.neuralActionId : null,
            String(header.toolId), String(header.action), effectArguments(args as Record<string, unknown>, String(header.toolId)));
        }
        database.prepare("INSERT OR REPLACE INTO state VALUES('evidence-mtime',?)").run(epoch);
        this.recoveryIndexFresh = true;
      }
      const rows = [...database.prepare("SELECT * FROM effects WHERE turn_id=? AND native_id=? LIMIT 2").iterate(owner.turnId, owner.neuralActionId)];
      if (!rows.length) return undefined;
      const argumentsSha = effectArguments(invocation.arguments, invocation.toolId);
      if (rows.some(row => row.tool_id !== invocation.toolId || row.action !== invocation.action || row.args_sha256 !== argumentsSha)) {
        throw new Error("A restored native action changed the operands of its already-performed external effect; it will not be repeated.");
      }
      if (rows.length !== 1) throw new Error("Conflicting completed receipts exist for this native action; review them instead of repeating the effect.");
      const row = rows[0]!, path = this.evidencePath(String(row.evidence_id)), stat = await lstat(path);
      if (!stat.isFile() || stat.isSymbolicLink()) throw new Error("Retained effect body is unsafe.");
      await this.admit(stat.size * 12 + 131072, this.directory, false);
      const bytes = await readFile(path);
      if (createHash("sha256").update(bytes).digest("hex") !== row.sha256) throw new Error("Retained effect body lost its exact immutable seal.");
      const body = JSON.parse(bytes.toString("utf8")) as Record<string, unknown>;
      if (body.format !== "omni-completed-action-result-v1" || body.evidenceId !== row.evidence_id ||
          digest(`${body.originBrainId}\0${body.executionId}\0completed-action-result-v1`) !== body.evidenceId ||
          !body.arguments || typeof body.arguments !== "object" || Array.isArray(body.arguments) || effectArguments(body.arguments as Record<string, unknown>, invocation.toolId) !== argumentsSha ||
          body.chatTurnId !== owner.turnId || body.neuralActionId !== owner.neuralActionId || body.toolId !== invocation.toolId || body.action !== invocation.action ||
          !uuid.test(String(body.executionId)) || !["complete", "failed"].includes(String(body.executionState)) ||
          typeof body.startedAt !== "string" || !Number.isFinite(Date.parse(body.startedAt)) || typeof body.completedAt !== "string" || !Number.isFinite(Date.parse(body.completedAt)) ||
          typeof body.outputPresent !== "boolean" || body.outputPresent !== Object.hasOwn(body, "output") ||
          body.executionState === "failed" && body.dispatchStarted !== true) throw new Error("Retained effect body is not a terminal execution receipt.");
      return { id: String(body.executionId), toolId: invocation.toolId, action: invocation.action, state: body.executionState as "complete" | "failed",
        startedAt: body.startedAt, finishedAt: body.completedAt, ...(body.dispatchStarted === true ? { dispatchStarted: true } : {}),
        ...(body.ultraTiming === undefined ? {} : { ultraTiming: checkedUltraToolTiming(body.ultraTiming,
          { brainId: String(body.originBrainId), executionId: String(body.executionId) }) }),
        ...(body.outputPresent ? { output: body.output } : {}), ...(typeof body.executionError === "string" ? { error: body.executionError } : {}),
        recoveredEffectReceipt: { evidenceId: String(row.evidence_id), originalActionEventId: String(body.actionEventId), originalBrainId: String(body.originBrainId) } };
    } finally { database.close(); }
  }
  private async prepare(): Promise<void> {
    const engine = await lstat(this.enginePath);
    if (!engine.isDirectory() || engine.isSymbolicLink()) throw new Error("Evidence owner no longer has a real engine directory.");
    for (const path of [this.directory, join(this.directory, "evidence"), join(this.directory, "jobs")]) {
      await mkdir(path).catch((error: NodeJS.ErrnoException) => { if (error.code !== "EEXIST") throw error; });
      const info = await lstat(path);
      if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Evidence state must use owned real directories.");
    }
  }
  async read(id: string): Promise<CompletedActionEvidenceJob | undefined> {
    try {
      if (await this.tombstone(id)) return undefined;
      const path = this.jobPath(id), info = await lstat(path);
      if (!info.isFile() || info.isSymbolicLink()) throw new Error("Evidence job is not an owned regular file.");
      await this.admit(info.size * 8, this.directory, false);
      return validateActionEvidenceJob(JSON.parse(await readFile(path, "utf8")), this.brainId);
    } catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined; throw error; }
  }
  private async jobWrite<T>(id: string, operation: () => Promise<T>): Promise<T> {
    const prior = this.jobWrites.get(id) ?? Promise.resolve();
    const pending = prior.catch(() => undefined).then(operation);
    this.jobWrites.set(id, pending);
    try { return await pending; }
    finally { if (this.jobWrites.get(id) === pending) this.jobWrites.delete(id); }
  }
  async save(job: CompletedActionEvidenceJob): Promise<void> {
    validateActionEvidenceJob(job, this.brainId); await this.requireUncleaned(job.evidenceId); await this.prepare();
    await this.jobWrite(job.evidenceId, async () => {
      await this.requireUncleaned(job.evidenceId);
      const current = await this.read(job.evidenceId);
      if (current?.nativeImagination === null && job.nativeImagination === undefined) job = { ...job, nativeImagination: null };
      if (current?.nativeImagination) {
        if (job.nativeImagination && !sameNativeImaginationDelivery(current.nativeImagination.delivery, job.nativeImagination.delivery))
          throw new Error("Evidence save cannot replace its retained native publication.");
        const incoming = job.nativeImagination;
        job = { ...job, nativeImagination: current.nativeImagination.state === "retired" || !incoming
          ? current.nativeImagination : { ...incoming, attempts: Math.max(incoming.attempts, current.nativeImagination.attempts) } };
      }
      await this.writeJob(job);
    });
  }
  private async writeJob(job: CompletedActionEvidenceJob): Promise<void> {
    validateActionEvidenceJob(job, this.brainId);
    await this.requireUncleaned(job.evidenceId);
    const path = this.jobPath(job.evidenceId), temporary = `${path}.${randomUUID()}.tmp`;
    const file = await open(temporary, "wx", 0o600);
    try {
      for (const part of actionEvidenceJsonChunks(job)) {
        const bytes = Buffer.from(part, "utf8"); await this.admit(bytes.length, this.directory, true);
        let offset = 0;
        while (offset < bytes.length) {
          const result = await file.write(bytes, offset, bytes.length - offset);
          if (result.bytesWritten < 1) throw new Error("Evidence manifest writer made no progress.");
          offset += result.bytesWritten;
        }
      }
      await file.sync(); await file.close(); await this.requireUncleaned(job.evidenceId); await rename(temporary, path);
    } catch (error) { await file.close().catch(() => undefined); await unlink(temporary).catch(() => undefined); throw error; }
    if (process.platform !== "win32") { const parent = await open(join(this.directory, "jobs"), "r"); try { await parent.sync(); } finally { await parent.close(); } }
  }
  private async recoverOrphans(): Promise<void> {
    await this.prepare();
    // A crash between immutable evidence rename and queue-manifest publish
    // does not lose an already captured actual outcome. Recover only its
    // inert header/file hash; never execute the original effect again.
    for (const name of await readdir(join(this.directory, "evidence"))) {
      if (!/^[a-f0-9]{64}\.jsonl$/.test(name)) { if (name.endsWith(".tmp")) continue; throw new Error("Unknown evidence file."); }
      const evidenceId = name.slice(0, -6);
      if (await this.tombstone(evidenceId)) continue;
      if (await this.read(evidenceId)) continue;
      const path = this.evidencePath(evidenceId), header = await evidenceHeader(path,
        bytes => this.admit(bytes, this.directory, false));
      if (header.format !== "omni-completed-action-result-v1" || header.evidenceId !== evidenceId || !uuid.test(String(header.executionId))) {
        throw new Error("Orphan evidence has invalid identity.");
      }
      const { executionId, evidenceId: _id, startedAt: _started, arguments: _arguments, learningRoute, ...provenance } = header;
      const now = new Date().toISOString(), route = learningRoute as CompletedActionEvidenceJob["route"];
      await this.save({ format: "omni-action-result-learning-job-v1", brainId: this.brainId, evidenceId,
        executionId: String(executionId), evidenceSha256: await actionEvidenceFileHash(path), state: "pending",
        createdAt: now, updatedAt: now, attempts: 0, provenance, ...(route ? { route } : {}), routeComplete: !route });
    }
  }
  async pending(): Promise<CompletedActionEvidenceJob[]> {
    await this.recoverOrphans();
    const result: CompletedActionEvidenceJob[] = [];
    for (const name of await readdir(join(this.directory, "jobs"))) {
      if (!/^[a-f0-9]{64}\.json$/.test(name)) { if (name.endsWith(".tmp")) continue; throw new Error("Unknown evidence queue entry."); }
      const job = await this.read(name.slice(0, -5));
      if (job?.state === "pending") { await this.admit((result.length + 1) * 1024, this.directory, false); result.push(job); }
    }
    return result;
  }
  async pendingCount(): Promise<number> {
    // Status polls inspect inert manifests, not every historical result body.
    // Exact body hashes remain mandatory before learning and portability.
    const files = await savedActionEvidenceFiles(this.enginePath, false);
    let count = 0;
    const manifested = new Set<string>();
    for (const [name, path] of files) if (name.startsWith("jobs/")) {
      const job = await readSavedEvidenceJob(path); manifested.add(job.evidenceId);
      if (job.state === "pending") count += 1;
    }
    for (const name of files.keys()) if (name.startsWith("evidence/") && !manifested.has(name.slice(9, -6))) count += 1;
    return count;
  }
  async stage(event: ActionEvent, output: unknown, route?: CompletedActionEvidenceJob["route"], chatTurnId?: string): Promise<CompletedActionEvidenceJob> {
    const execution = event.execution;
    if (event.brainId !== this.brainId || !actualTerminalToolOutcome(execution) ||
        !uuid.test(execution.id) || execution.output !== output) return Promise.reject(new Error("Only an actual completed execution can enter result learning."));
    const endConsumer = receivedNativeImagination(output)?.enterConsumer(output as Record<string, unknown>);
    try {
      const job = await this.stageReceipt(execution, event.action.arguments, event.id, event.neuralActionId, route, chatTurnId);
      return await this.retainNativePublication(job, execution);
    } finally { endConsumer?.(); }
  }
  async stageTool(invocation: ToolInvocation, execution: ToolExecutionResult, chatTurnId?: string, actionEventId?: string): Promise<CompletedActionEvidenceJob> {
    if (invocation.brainId !== this.brainId || !actualTerminalToolOutcome(execution) || !uuid.test(execution.id)) {
      return Promise.reject(new Error("Only an actual completed execution can enter result learning."));
    }
    if (actionEventId !== undefined && (!actionEventId || actionEventId.includes("\0"))) return Promise.reject(new Error("Trusted completed action context is invalid."));
    const endConsumer = receivedNativeImagination(execution.output)?.enterConsumer(execution.output as Record<string, unknown>);
    try {
      const job = await this.stageReceipt(execution, invocation.arguments, actionEventId ?? execution.id,
        typeof invocation.arguments.neuralActionId === "string" ? invocation.arguments.neuralActionId : undefined,
        undefined, chatTurnId);
      return await this.retainNativePublication(job, execution);
    } finally { endConsumer?.(); }
  }

  private async retainNativePublication(job: CompletedActionEvidenceJob, execution: ToolExecutionResult): Promise<CompletedActionEvidenceJob> {
    const output = execution.output;
    if (!output || typeof output !== "object" || Array.isArray(output) || !Object.hasOwn(output, "nativeDelivery")) return job;
    const targetField = Object.getOwnPropertyDescriptor(output, "nativeDelivery");
    const resultField = Object.getOwnPropertyDescriptor(output, "nativeResultJson");
    if (!targetField || !("value" in targetField) || !resultField || !("value" in resultField))
      throw new Error("Native publication requires original plain result data.");
    const delivery = checkedInheritedImaginationDelivery(targetField.value);
    if (delivery.brainId !== this.brainId || delivery.authorizationExecutionId !== execution.id || execution.state !== "complete" ||
        typeof resultField.value !== "string" || digest(resultField.value) !== delivery.resultSha256 ||
        job.provenance.originBrainId !== this.brainId || job.provenance.chatTurnId !== delivery.turnId ||
        job.provenance.neuralActionId !== delivery.rootActionId || job.provenance.toolId !== "modality.imagine" || job.provenance.action !== "generate")
      throw new Error("Native publication does not belong to the actual completed execution.");
    // This is the EXISTING evidence job, not another receipt store. A copied
    // obligation cannot issue a live owner; the drainer re-verifies its files.
    return this.jobWrite(job.evidenceId, async () => {
      const saved = await this.read(job.evidenceId);
      if (!saved || saved.evidenceSha256 !== job.evidenceSha256 || saved.executionId !== execution.id)
        throw new Error("Native publication has no durable completed evidence job.");
      if (saved.nativeImagination) {
        if (!sameNativeImaginationDelivery(saved.nativeImagination.delivery, delivery))
          throw new Error("Native publication changed its original retained target.");
        return saved;
      }
      saved.nativeImagination = { format: "omni-main-native-imagination-publication", version: 1,
        delivery, state: "pending", attempts: 0, updatedAt: new Date().toISOString() };
      await this.writeJob(saved);
      return saved;
    });
  }

  /** Read exact body only after this store's physical transfer admission. */
  async nativePublicationSource(evidenceId: string): Promise<{ job: CompletedActionEvidenceJob; body: Record<string, unknown> }> {
    const job = await this.read(evidenceId);
    if (!job?.nativeImagination || job.brainId !== this.brainId || job.provenance.originBrainId !== this.brainId)
      throw new Error("Native publication is absent, copied or belongs to a historical owner.");
    return { job, body: await this.nativePublicationBody(job) };
  }
  private async nativePublicationBody(job: CompletedActionEvidenceJob): Promise<Record<string, unknown>> {
    const evidenceId = job.evidenceId;
    await this.requireUncleaned(evidenceId);
    const path = this.evidencePath(evidenceId), file = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
    try {
      const before = await file.stat({ bigint: true }), named = await lstat(path, { bigint: true });
      if (!before.isFile() || named.isSymbolicLink() || before.dev !== named.dev || before.ino !== named.ino ||
          before.size > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error("Native publication evidence is not an owned regular file.");
      await this.admitNativePublicationRead(Number(before.size) * 12 + 1048576);
      const raw = await file.readFile(), after = await file.stat({ bigint: true }), final = await lstat(path, { bigint: true });
      if (before.dev !== after.dev || before.ino !== after.ino || before.size !== after.size || before.mtimeNs !== after.mtimeNs ||
          before.ctimeNs !== after.ctimeNs || final.isSymbolicLink() || before.dev !== final.dev || before.ino !== final.ino ||
          before.size !== final.size || before.mtimeNs !== final.mtimeNs || before.ctimeNs !== final.ctimeNs ||
          createHash("sha256").update(raw).digest("hex") !== job.evidenceSha256)
        throw new Error("Native publication evidence changed its exact immutable body.");
      const body = JSON.parse(raw.toString("utf8")) as Record<string, unknown>;
      await this.requireUncleaned(evidenceId);
      return body;
    } finally { await file.close(); }
  }

  async pendingNativePublications(withRead: <T>(job: CompletedActionEvidenceJob, operation: () => Promise<T>) => Promise<T>): Promise<CompletedActionEvidenceJob[]> {
    const present = await lstat(this.directory).catch((error: NodeJS.ErrnoException) => {
      if (error.code === "ENOENT") return undefined; throw error;
    });
    if (!present) return [];
    if (!present.isDirectory() || present.isSymbolicLink()) throw new Error("Native publication queue directory is unsafe.");
    await this.recoverOrphans();
    const result: CompletedActionEvidenceJob[] = [];
    for await (const entry of await opendir(join(this.directory, "jobs"))) {
      if (!/^[a-f0-9]{64}\.json$/.test(entry.name) || !entry.isFile() || entry.isSymbolicLink()) continue;
      let job = await this.read(entry.name.slice(0, -5));
      if (job && job.nativeImagination === undefined && job.provenance.originBrainId === this.brainId &&
          job.provenance.toolId === "modality.imagine" && job.provenance.action === "generate" && job.provenance.executionState === "complete") {
        // A crash can happen after the immutable evidence rename, before the
        // ACK field is added. Recover its DATA from those exact sealed bytes;
        // this does not manufacture a live native owner or repeat generation.
        const body = await withRead(job, () => this.nativePublicationBody(job!));
        const output = body.output;
        if (body.outputPresent === true && output && typeof output === "object" && !Array.isArray(output) && Object.hasOwn(output, "nativeDelivery")) {
          job = await this.retainNativePublication(job, { id: job.executionId, toolId: "modality.imagine", action: "generate",
            state: "complete", dispatchStarted: true, startedAt: String(body.startedAt), finishedAt: String(body.completedAt), output });
        } else {
          await this.jobWrite(job.evidenceId, async () => {
            const current = await this.read(job!.evidenceId);
            if (current && current.nativeImagination === undefined) {
              current.nativeImagination = null; // Immutable body checked; not a native delivery.
              await this.writeJob(current);
            }
          });
          job = await this.read(job.evidenceId);
        }
      }
      // Imported history is data only; it never arms an old delivery target.
      if (job?.nativeImagination?.state === "pending" && job.provenance.originBrainId === this.brainId &&
          job.nativeImagination.delivery.brainId === this.brainId) result.push(job);
    }
    return result;
  }

  async noteNativePublicationAttempt(evidenceId: string, delivery: InheritedImaginationDelivery,
    retired: boolean, error?: string): Promise<void> {
    await this.jobWrite(evidenceId, async () => {
      // Read AFTER taking the same job writer queue as neural learning. An ACK
      // may not replace a newer learning receipt with a stale pending copy.
      const job = await this.read(evidenceId);
      if (!job?.nativeImagination || job.provenance.originBrainId !== this.brainId ||
          !sameNativeImaginationDelivery(job.nativeImagination.delivery, delivery))
        throw new Error("Native acknowledgement cannot replace its durable publication target.");
      if (job.nativeImagination.state === "retired") return;
      job.nativeImagination = { ...job.nativeImagination, state: retired ? "retired" : "pending",
        attempts: job.nativeImagination.attempts + 1, updatedAt: new Date().toISOString(), ...(error ? { error } : {}) };
      if (retired) delete job.nativeImagination.error;
      await this.writeJob(job);
    });
  }
  private stageReceipt(execution: ToolExecutionResult, args: Record<string, unknown>, actionEventId: string,
    neuralActionId?: string, route?: CompletedActionEvidenceJob["route"], chatTurnId?: string): Promise<CompletedActionEvidenceJob> {
    this.recoveryIndexFresh = false;
    const output = execution.output;
    if (execution.state !== "complete") route = undefined; // a failed observation is not positive route supervision
    const evidenceId = digest(`${this.brainId}\0${execution.id}\0completed-action-result-v1`);
    if (execution.recoveredEffectReceipt?.evidenceId === evidenceId && execution.recoveredEffectReceipt.originalBrainId === this.brainId)
      actionEventId = execution.recoveredEffectReceipt.originalActionEventId;
    const current = this.staged.get(evidenceId);
    if (current) return current.then(job => route && !job.route
      ? this.stageReceipt(execution, args, actionEventId, neuralActionId, route, chatTurnId) : job);
    const operation = this.sourceWrite([evidenceId], async () => {
      await this.requireUncleaned(evidenceId); await this.prepare();
      const prior = await this.read(evidenceId);
      if (prior) {
        if (await actionEvidenceFileHash(this.evidencePath(evidenceId)) !== prior.evidenceSha256) throw new Error("Retained execution evidence changed.");
        if (route && !prior.route) { prior.route = route; prior.routeComplete = false; prior.state = "pending"; await this.save(prior); }
        return prior; // immutable completed execution identity, never another effect
      }
      const provenance = { format: "omni-completed-action-result-v1", originBrainId: this.brainId,
        actionEventId, ...(neuralActionId ? { neuralActionId } : {}),
        ...(chatTurnId ? { chatTurnId } : {}), toolId: execution.toolId, action: execution.action,
        completedAt: execution.finishedAt!, executionState: execution.state,
        ...(execution.ultraTiming === undefined ? {} : { ultraTiming: checkedUltraToolTiming(execution.ultraTiming,
          { brainId: this.brainId, executionId: execution.id }) }),
        ...(execution.dispatchStarted ? { dispatchStarted: true } : {}), ...(execution.error ? { executionError: execution.error } : {}) };
      const record = { ...provenance, evidenceId, executionId: execution.id, startedAt: execution.startedAt,
        ...(route ? { learningRoute: route } : {}), arguments: args, outputPresent: output !== undefined,
        ...(output === undefined ? {} : { output }) };
      const path = this.evidencePath(evidenceId), temporary = `${path}.${randomUUID()}.tmp`;
      const file = await open(temporary, "wx", 0o600), sha = createHash("sha256");
      try {
        let chunk = "";
        const write = async (text: string): Promise<void> => {
          const bytes = Buffer.from(text, "utf8"); await this.admit(bytes.length, this.directory);
          let offset = 0;
          while (offset < bytes.length) {
            const result = await file.write(bytes, offset, bytes.length - offset);
            if (result.bytesWritten < 1) throw new Error("Evidence writer made no progress.");
            offset += result.bytesWritten;
          }
          sha.update(bytes);
        };
        for (const part of actionEvidenceJsonChunks(record)) {
          chunk += part;
          if (chunk.length >= CHUNK) { await write(chunk); chunk = ""; }
        }
        await write(`${chunk}\n`); await file.sync(); await file.close();
        await rename(temporary, path);
        if (process.platform !== "win32") { const parent = await open(join(this.directory, "evidence"), "r"); try { await parent.sync(); } finally { await parent.close(); } }
      } catch (error) { await file.close().catch(() => undefined); await unlink(temporary).catch(() => undefined); throw error; }
      const now = new Date().toISOString();
      const job: CompletedActionEvidenceJob = { format: "omni-action-result-learning-job-v1", brainId: this.brainId,
        evidenceId, executionId: execution.id, evidenceSha256: sha.digest("hex"), state: "pending", createdAt: now,
        updatedAt: now, attempts: 0, provenance, ...(route ? { route } : {}), routeComplete: !route };
      await this.save(job); return job;
    }).finally(() => { this.staged.delete(evidenceId); });
    this.staged.set(evidenceId, operation); return operation;
  }
}

/** Exact operational subtree inventory for fork/export/recovery. Never replay. */
export async function savedActionEvidenceFiles(engineDirectory: string, verifyContentHashes = true): Promise<Map<string, string>> {
  const root = join(engineDirectory, "action-result-learning"), files = new Map<string, string>();
  const info = await lstat(root).catch((error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return undefined; throw error; });
  if (!info) return files;
  if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Action evidence root is unsafe.");
  for (const kind of ["jobs", "evidence", "tombstones"]) {
    const directory = join(root, kind), detail = await lstat(directory).catch((error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return undefined; throw error; });
    if (!detail) continue;
    if (!detail.isDirectory() || detail.isSymbolicLink()) throw new Error("Action evidence directory is unsafe.");
    for (const name of await readdir(directory)) {
      if (name.endsWith(".tmp")) continue;
      if (!(kind === "evidence" ? /^[a-f0-9]{64}\.jsonl$/ : /^[a-f0-9]{64}\.json$/).test(name)) throw new Error("Action evidence entry is unsafe.");
      const path = join(directory, name), file = await lstat(path);
      if (!file.isFile() || file.isSymbolicLink()) throw new Error("Action evidence entry is not a regular file.");
      files.set(`${kind}/${name}`, path);
    }
  }
  await validateSavedActionEvidenceFiles(files, verifyContentHashes);
  return files;
}

export async function validateSavedActionEvidenceFiles(files: ReadonlyMap<string, string>, verifyContentHashes = true): Promise<void> {
  for (const [name, path] of files) {
    if (!/^(?:jobs\/[a-f0-9]{64}\.json|evidence\/[a-f0-9]{64}\.jsonl|tombstones\/[a-f0-9]{64}\.json)$/.test(name)) throw new Error("Unsafe saved evidence path.");
    const detail = await lstat(path);
    if (!detail.isFile() || detail.isSymbolicLink()) throw new Error("Saved evidence contains a filesystem link or nonfile.");
  }
  for (const [name, path] of files) if (name.startsWith("tombstones/")) {
    const info = await lstat(path);
    if (getHeapStatistics().heap_size_limit - process.memoryUsage().heapUsed - 64 * 1024 * 1024 < info.size * 12 || freemem() - 64 * 1024 * 1024 < info.size * 12)
      throw new Error("Cleaned effect metadata awaits physical transfer RAM.");
    const row = validateCleanedActionEvidenceTombstone(JSON.parse(await readFile(path, "utf8")));
    if (name !== `tombstones/${row.evidenceId}.json` || files.has(`jobs/${row.evidenceId}.json`) || files.has(`evidence/${row.evidenceId}.jsonl`))
      throw new Error("Cleaned evidence cannot retain or restore its raw body/learning queue.");
  }
  for (const [name, path] of files) if (name.startsWith("jobs/")) {
    const job = await readSavedEvidenceJob(path);
    if (name !== `jobs/${job.evidenceId}.json`) throw new Error("Saved evidence manifest filename changed its identity.");
    const evidence = files.get(`evidence/${job.evidenceId}.jsonl`);
    if (!evidence || verifyContentHashes && await actionEvidenceFileHash(evidence) !== job.evidenceSha256) throw new Error("Action evidence queue/file binding is invalid.");
  }
}

/** Rekey only current queue ownership/receipt; immutable executed data stays. */
export async function rekeyActionEvidenceJobs(engineDirectory: string, brainId: string): Promise<void> {
  const files = await savedActionEvidenceFiles(engineDirectory);
  const replace = async (path: string, value: unknown): Promise<void> => {
    const temporary = `${path}.${randomUUID()}.tmp`, handle = await open(temporary, "wx", 0o600);
    try {
      for (const part of actionEvidenceJsonChunks(value)) {
        const bytes = Buffer.from(part, "utf8"); let offset = 0;
        while (offset < bytes.length) { const result = await handle.write(bytes, offset, bytes.length - offset); if (result.bytesWritten < 1) throw new Error("Rekeyed evidence writer made no progress."); offset += result.bytesWritten; }
      }
      await handle.writeFile("\n", "utf8"); await handle.sync(); await handle.close(); await rename(temporary, path);
    } catch (error) { await handle.close().catch(() => undefined); await unlink(temporary).catch(() => undefined); throw error; }
    if (process.platform !== "win32") { const directory = await open(dirname(path), "r"); try { await directory.sync(); } finally { await directory.close(); } }
  };
  for (const [name, path] of files) if (name.startsWith("jobs/")) {
    const job = await readSavedEvidenceJob(path);
    job.brainId = brainId;
    if (job.receipt) job.receipt = { ...job.receipt, brainId };
    validateActionEvidenceJob(job, brainId);
    await replace(path, job);
  } else if (name.startsWith("tombstones/")) {
    const row = validateCleanedActionEvidenceTombstone(JSON.parse(await readFile(path, "utf8")));
    const replacement = validateCleanedActionEvidenceTombstone({ ...row, brainId });
    // Replace the owned manifest inode; a fork may initially share a hard link.
    await replace(path, replacement);
  }
}
