import { createHash } from "node:crypto";
import { copyFile, mkdir } from "node:fs/promises";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import type {
  ActionEvent,
  ChatMessage,
  ConversationLedgerEntry,
  ConversationLedgerPage,
  ConversationLedgerSummary,
  ThoughtTrace
} from "../shared/types";
import { sqliteFilename } from "./sqliteFilename";
import { ChatOutputDocumentRead } from "./chatOutputDocumentRead";
import { CHAT_CLEANED_PLACEHOLDER, codePointOffsets, type ChatCleanupMarker, type ChatCleanupReceipt,
  type NativeUnlearningSourceSelection } from "../shared/unlearningSources";
import { nativeCandidateArgumentsJson } from "../shared/nativeCandidateTool";

const FORMAT = "omni-conversation-ledger";
const ZERO_HASH = "0".repeat(64);
const SAFE_ID = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/;
const ACTION_PAYLOAD_BRAIN_ID_META = "actionPayloadBrainId";

type Appendable =
  | { kind: "message"; value: ChatMessage }
  | { kind: "action"; value: ActionEvent }
  | { kind: "trace"; value: ThoughtTrace };

interface LedgerRow {
  sequence: number;
  entry_key: string;
  kind: "message" | "action" | "trace";
  created_at: string;
  attention_epoch: number;
  payload_json: string;
  payload_sha256: string;
  previous_sha256: string;
  row_sha256: string;
}

export interface ConversationCleanupSource {
  store: "host-message" | "host-action" | "host-trace";
  id: string; logicalId: string; sha256: string; text: string; sequence: number;
  mode: "spans" | "whole-record"; messageId?: string; turnId?: string;
  pendingDelivery?: true;
}
export interface ConversationCleanupTokenCount {
  format: "omni-native-unlearning-token-count"; version: 1; brainId: string; requestId: string; inputSha256: string;
  tokenizerFingerprint: string; parameterChecksumBefore: string; parameterChecksumAfter: string;
  blocks: Array<{ id: string; beforeTokens: number; afterTokens: number; removedTokens: number }>;
  removedTokens: number; totalBeforeTokens: number; totalAfterTokens: number;
  countingBasis: ChatCleanupMarker["countingBasis"]; learningPerformed: false; contextRetained: false;
}
export interface ConversationCleanupPlan {
  brainId: string; operationId: string; tokenRequestId: string;
  head: { headSequence: number; headSha256: string; suffixStartSequence: number };
  blocks: Array<{ id: string; beforeText: string; afterText: typeof CHAT_CLEANED_PLACEHOLDER }>;
}
export interface PreparedConversationCleanup extends ConversationCleanupPlan {
  selected: NativeUnlearningSourceSelection[];
  removedTokens: number; replacedBlocks: number; removedMessages: number; tokenizerFingerprint: string;
}
interface CleanupDraft {
  ledgerPath: string; rows: LedgerRow[];
  changes: Map<number, { content: string; blocks: Array<{ id: string; start: number; end: number; kind: "span" | "suffix" }>; suffix: boolean }>;
  suppressed: Set<number>; selected: NativeUnlearningSourceSelection[]; suffixTurns: Set<string>; extraLogicalIds: string[];
}
const cleanupDrafts = new WeakMap<ConversationCleanupPlan, CleanupDraft>();
const preparedCleanups = new WeakMap<PreparedConversationCleanup, { draft: CleanupDraft; rows: LedgerRow[] }>();
export class ConversationCleanupConflict extends Error {}
/** Issued only inside the held SQLite transaction, before its first write. */
export class ConversationCleanupHeadConflict extends ConversationCleanupConflict {}

function logicalEntry(kind: LedgerRow["kind"], payload: Record<string, unknown>, fallback: string): string {
  return typeof payload.id === "string" ? `${kind}:${payload.id}` : fallback;
}
function payloadTurn(payload: Record<string, unknown>): string | undefined {
  const value = payload.turnId ?? payload.turn_id ?? payload.chatTurnId;
  return typeof value === "string" && value ? value : undefined;
}
function pointLength(text: string): number { let count = 0; for (const _character of text) count++; return count; }

function sha256(value: string): string {
  return createHash("sha256").update(value).digest("hex");
}

function cleanOperationalPayload(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(cleanOperationalPayload);
  if (typeof value !== "object" || value === null) return value;
  const output: Record<string, unknown> = {};
  for (const [key, child] of Object.entries(value as Record<string, unknown>)) {
    if (["dataUrl", "mediaUrl", "path", "artifactPath"].includes(key)) continue;
    output[key] = cleanOperationalPayload(child);
  }
  return output;
}

function attentionEpoch(value: Record<string, unknown>): number {
  const candidate = value.attentionEpoch ?? value.attention_epoch;
  return typeof candidate === "number" &&
    Number.isSafeInteger(candidate) &&
    candidate >= 0
      ? candidate
      : 0;
}

function entryKey(entry: Appendable): string {
  const value = entry.value as unknown as Record<string, unknown>;
  const id = typeof value.id === "string" ? value.id : sha256(JSON.stringify(value));
  if (entry.kind === "action") {
    return `action:${id}:${String(value.state ?? "unknown")}:${String(value.updatedAt ?? value.createdAt ?? "")}`;
  }
  return `${entry.kind}:${id}`;
}

function rowHash(row: Omit<LedgerRow, "row_sha256">): string {
  return sha256(JSON.stringify({
    sequence: row.sequence,
    entryKey: row.entry_key,
    kind: row.kind,
    createdAt: row.created_at,
    attentionEpoch: row.attention_epoch,
    payloadSha256: row.payload_sha256,
    previousSha256: row.previous_sha256
  }));
}

function semanticValue(value: Record<string, unknown>, ...keys: string[]): unknown {
  for (const key of keys) {
    if (value[key] !== undefined) return value[key];
  }
  return undefined;
}

function stableTraceBinding(value: Record<string, unknown>): Record<string, unknown> {
  return Object.fromEntries(
    Object.entries(value)
      .filter(([key]) =>
        /(?:receipt|checksum|turn_?id|input_?sha256)/i.test(key)
      )
      .sort(([left], [right]) => left.localeCompare(right))
  );
}

function idempotentProjectionDrift(
  kind: Appendable["kind"],
  storedJson: string,
  incomingJson: string
): boolean {
  let stored: Record<string, unknown> | null = null;
  let incoming: Record<string, unknown> | null = null;
  try {
    const storedValue = JSON.parse(storedJson) as unknown;
    const incomingValue = JSON.parse(incomingJson) as unknown;
    stored = typeof storedValue === "object" && storedValue !== null && !Array.isArray(storedValue)
      ? storedValue as Record<string, unknown>
      : null;
    incoming = typeof incomingValue === "object" && incomingValue !== null && !Array.isArray(incomingValue)
      ? incomingValue as Record<string, unknown>
      : null;
  } catch {
    return false;
  }
  if (!stored || !incoming || stored.id !== incoming.id) return false;
  if (kind === "message") {
    return JSON.stringify({
      role: stored.role,
      content: stored.content,
      turnId: semanticValue(stored, "turnId", "turn_id"),
      traceId: semanticValue(stored, "traceId", "trace_id"),
      taskAttachmentIds: semanticValue(stored, "taskAttachmentIds", "task_attachment_ids"),
      ponderSelfReports: semanticValue(stored, "ponderSelfReports", "ponder_self_reports")
    }) === JSON.stringify({
      role: incoming.role,
      content: incoming.content,
      turnId: semanticValue(incoming, "turnId", "turn_id"),
      traceId: semanticValue(incoming, "traceId", "trace_id"),
      taskAttachmentIds: semanticValue(incoming, "taskAttachmentIds", "task_attachment_ids"),
      ponderSelfReports: semanticValue(incoming, "ponderSelfReports", "ponder_self_reports")
    });
  }
  if (kind === "trace") {
    return JSON.stringify({
      input: stored.input,
      seed: stored.seed,
      turnId: semanticValue(stored, "turnId", "turn_id"),
      ponderSelfReports: semanticValue(stored, "ponderSelfReports", "ponder_self_reports"),
      publicReplyTextBinding: semanticValue(stored, "publicTextBinding", "public_reply_text_binding"),
      binding: stableTraceBinding(stored)
    }) === JSON.stringify({
      input: incoming.input,
      seed: incoming.seed,
      turnId: semanticValue(incoming, "turnId", "turn_id"),
      ponderSelfReports: semanticValue(incoming, "ponderSelfReports", "ponder_self_reports"),
      publicReplyTextBinding: semanticValue(incoming, "publicTextBinding", "public_reply_text_binding"),
      binding: stableTraceBinding(incoming)
    });
  }
  const storedAction = stored.action;
  const incomingAction = incoming.action;
  if (
    typeof storedAction !== "object" || storedAction === null || Array.isArray(storedAction) ||
    typeof incomingAction !== "object" || incomingAction === null || Array.isArray(incomingAction)
  ) return false;
  const immutableAction = (value: Record<string, unknown>): Record<string, unknown> => ({
    id: value.id,
    brainId: value.brainId,
    neuralActionId: value.neuralActionId,
    chatTurnId: value.chatTurnId,
    parentPonderActionEventId: value.parentPonderActionEventId,
    replyAnchor: value.replyAnchor,
    state: value.state,
    createdAt: value.createdAt,
    updatedAt: value.updatedAt,
    action: {
      kind: (value.action as Record<string, unknown>).kind,
      source: (value.action as Record<string, unknown>).source,
      toolId: (value.action as Record<string, unknown>).toolId,
      action: (value.action as Record<string, unknown>).action,
      actionId: (value.action as Record<string, unknown>).actionId,
      parentPonderActionId: (value.action as Record<string, unknown>).parentPonderActionId,
      selectionPhase: (value.action as Record<string, unknown>).selectionPhase,
      selectionStep: (value.action as Record<string, unknown>).selectionStep,
      arguments: (value.action as Record<string, unknown>).arguments
    }
  });
  return JSON.stringify(immutableAction(stored)) === JSON.stringify(immutableAction(incoming));
}

export class ConversationLedger {
  static payloadSha256(value: unknown): string { return sha256(JSON.stringify(cleanOperationalPayload(value))); }
  static logicalId(kind: LedgerRow["kind"], value: Record<string, unknown>, fallback: string): string { return logicalEntry(kind, value, fallback); }
  private constructor(
    readonly path: string,
    readonly brainId: string,
    private readonly database: DatabaseSync
  ) {}

  /** Same presentation methods, but no migration/create/write during an
   * already admitted original-output read of the current outer document. */
  static forChatOutputRead(read: ChatOutputDocumentRead): ConversationLedger {
    if (!(read instanceof ChatOutputDocumentRead)) throw new Error("Conversation hydration needs its actual admitted output read.");
    read.requireAdmitted();
    const database = read.database("conversation"), brainId = read.source.target.brainId;
    if (database.prepare("SELECT value FROM meta WHERE key='brainId'").get()?.value !== brainId)
      throw new Error("Current chat conversation belongs to another saved instance.");
    return new ConversationLedger(join(read.source.brainDirectory, "conversation", "ledger.sqlite3"), brainId, database);
  }

  static async open(brainDirectory: string, brainId: string): Promise<ConversationLedger> {
    if (!SAFE_ID.test(brainId)) throw new Error("Invalid conversation ledger brain id.");
    const directory = join(brainDirectory, "conversation");
    await mkdir(directory, { recursive: true });
    const path = join(directory, "ledger.sqlite3");
    const database = new DatabaseSync(sqliteFilename(path));
    database.exec(`
      PRAGMA journal_mode=DELETE;
      PRAGMA synchronous=FULL;
      CREATE TABLE IF NOT EXISTS meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
      );
      CREATE TABLE IF NOT EXISTS entries (
        sequence INTEGER PRIMARY KEY,
        entry_key TEXT NOT NULL UNIQUE,
        kind TEXT NOT NULL CHECK(kind IN ('message','action','trace')),
        created_at TEXT NOT NULL,
        attention_epoch INTEGER NOT NULL,
        payload_json TEXT NOT NULL,
        payload_sha256 TEXT NOT NULL,
        previous_sha256 TEXT NOT NULL,
        row_sha256 TEXT NOT NULL UNIQUE
      );
      CREATE INDEX IF NOT EXISTS entries_kind_sequence
        ON entries(kind, sequence DESC);
      CREATE INDEX IF NOT EXISTS entries_created_sequence
        ON entries(created_at, sequence);
      CREATE TABLE IF NOT EXISTS cleanup_redactions (
        logical_id TEXT PRIMARY KEY, operation_id TEXT NOT NULL, replacement_sha256 TEXT
      );
      CREATE TABLE IF NOT EXISTS cleanup_turns (
        turn_id TEXT PRIMARY KEY, operation_id TEXT NOT NULL
      );
      CREATE TABLE IF NOT EXISTS cleanup_operations (
        operation_id TEXT PRIMARY KEY, receipt_json TEXT NOT NULL
      );
    `);
    const stored = database.prepare("SELECT value FROM meta WHERE key='brainId'").get() as
      { value?: string } | undefined;
    if (stored?.value && stored.value !== brainId) {
      database.close();
      throw new Error("Conversation ledger belongs to another brain.");
    }
    database.prepare("INSERT OR REPLACE INTO meta(key,value) VALUES('brainId',?)").run(brainId);
    database.prepare("INSERT OR IGNORE INTO meta(key,value) VALUES('format',?)").run(FORMAT);
    const ledger = new ConversationLedger(path, brainId, database);
    try {
      ledger.ensureActionPayloadBrainIdentity();
      return ledger;
    } catch (error) {
      ledger.close();
      throw error;
    }
  }

  static async clone(
    sourceBrainDirectory: string,
    targetBrainDirectory: string,
    sourceBrainId: string,
    targetBrainId: string
  ): Promise<void> {
    const source = await ConversationLedger.open(sourceBrainDirectory, sourceBrainId);
    source.integrity();
    source.close();
    const targetDirectory = join(targetBrainDirectory, "conversation");
    await mkdir(targetDirectory, { recursive: true });
    const targetPath = join(targetDirectory, "ledger.sqlite3");
    await copyFile(join(sourceBrainDirectory, "conversation", "ledger.sqlite3"), targetPath);
    const database = new DatabaseSync(sqliteFilename(targetPath));
    try {
      const stored = database.prepare("SELECT value FROM meta WHERE key='brainId'").get() as
        { value?: string } | undefined;
      if (stored?.value !== sourceBrainId) {
        throw new Error("Cloned conversation ledger source identity changed.");
      }
      database.prepare("UPDATE meta SET value=? WHERE key='brainId'").run(targetBrainId);
    } finally {
      database.close();
    }
    // A copied conversation belongs to the new persistent identity. Re-open
    // through the normal migration path so action payloads and the complete
    // append-only hash chain are atomically rebound before the clone appears.
    const target = await ConversationLedger.open(targetBrainDirectory, targetBrainId);
    try {
      target.integrity();
    } finally {
      target.close();
    }
  }

  close(): void {
    this.database.close();
  }

  private ensureActionPayloadBrainIdentity(): void {
    const marker = this.database.prepare(
      "SELECT value FROM meta WHERE key=?"
    ).get(ACTION_PAYLOAD_BRAIN_ID_META) as { value?: string } | undefined;
    if (marker?.value === this.brainId) return;

    // Historical clones changed only meta.brainId after byte-copying the
    // source ledger. Their action payloads therefore still named the parent,
    // and replaying the copied tool journal collided with those rows. Verify
    // the old chain first: migration must never legitimize tampered content.
    this.integrity();
    const rows = this.database.prepare(
      "SELECT * FROM entries ORDER BY sequence"
    ).all() as unknown as LedgerRow[];
    const migrated: LedgerRow[] = [];
    let previous = ZERO_HASH;
    for (const row of rows) {
      let payloadJson = row.payload_json;
      if (row.kind === "action") {
        let parsed: unknown;
        try {
          parsed = JSON.parse(payloadJson) as unknown;
        } catch {
          throw new Error("Conversation ledger action payload is invalid.");
        }
        if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
          throw new Error("Conversation ledger action payload is invalid.");
        }
        const action = parsed as Record<string, unknown>;
        if (
          typeof action.id !== "string" ||
          typeof action.brainId !== "string" ||
          !SAFE_ID.test(action.brainId) ||
          entryKey({ kind: "action", value: action as unknown as ActionEvent }) !==
            row.entry_key
        ) {
          throw new Error("Conversation ledger action identity is invalid.");
        }
        if (action.brainId !== this.brainId) {
          payloadJson = JSON.stringify({ ...action, brainId: this.brainId });
        }
      }
      const payloadSha256 = sha256(payloadJson);
      const base: Omit<LedgerRow, "row_sha256"> = {
        sequence: row.sequence,
        entry_key: row.entry_key,
        kind: row.kind,
        created_at: row.created_at,
        attention_epoch: row.attention_epoch,
        payload_json: payloadJson,
        payload_sha256: payloadSha256,
        previous_sha256: previous
      };
      const migratedRow: LedgerRow = {
        ...base,
        row_sha256: rowHash(base)
      };
      migrated.push(migratedRow);
      previous = migratedRow.row_sha256;
    }

    const update = this.database.prepare(`
      UPDATE entries SET
        payload_json=?, payload_sha256=?, previous_sha256=?, row_sha256=?
      WHERE sequence=?
    `);
    this.database.exec("BEGIN IMMEDIATE");
    try {
      for (const row of migrated) {
        update.run(
          row.payload_json,
          row.payload_sha256,
          row.previous_sha256,
          row.row_sha256,
          row.sequence
        );
      }
      this.database.prepare(
        "INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)"
      ).run(ACTION_PAYLOAD_BRAIN_ID_META, this.brainId);
      this.database.exec("COMMIT");
    } catch (error) {
      this.database.exec("ROLLBACK");
      throw error;
    }
    this.integrity();
  }

  append(entries: Appendable[]): ConversationLedgerSummary {
    this.appendRows(entries);
    return this.summary();
  }

  /** Exact indexed receipt keys only. An already-cleaned turn is never backfilled. */
  hasProjectedNativeTurn(turnId: string, rows: { humanMessageId: string; brainMessageId: string; traceId: string }): boolean {
    if (this.database.prepare("SELECT 1 FROM cleanup_turns WHERE turn_id=?").get(turnId)) return true;
    return this.database.prepare(`SELECT count(*) AS count FROM entries WHERE entry_key IN (?,?,?)`).get(
      `message:${rows.humanMessageId}`, `message:${rows.brainMessageId}`, `trace:${rows.traceId}`)?.count === 3;
  }

  /** A native committed idle utterance has no human turn. A projection or
   * a later cleanup is terminal for its exact original message identity. */
  hasProjectedNativeIdleSpeech(message: ChatMessage): boolean {
    if (message.role !== "brain" || message.turnId !== undefined || !SAFE_ID.test(message.id))
      throw new Error("Native idle speech requires its exact unpaired brain message.");
    const key = `message:${message.id}`;
    if (this.database.prepare("SELECT 1 FROM cleanup_redactions WHERE logical_id=?").get(key)) return true;
    const prior = this.database.prepare("SELECT kind,payload_json,payload_sha256 FROM entries WHERE entry_key=?").get(key);
    if (!prior) return false;
    const expected = JSON.stringify(cleanOperationalPayload(message));
    if (prior.kind !== "message" || prior.payload_json !== expected || prior.payload_sha256 !== sha256(expected))
      throw new Error("Native idle speech recovery differs from its existing host projection.");
    return true;
  }

  /** Same durable append, for callers that verify/report the completed ledger separately. */
  appendRows(entries: Appendable[]): void {
    if (!entries.length) return;
    const last = this.database.prepare(
      "SELECT sequence,row_sha256 FROM entries ORDER BY sequence DESC LIMIT 1"
    ).get() as { sequence?: number; row_sha256?: string } | undefined;
    let sequence = Number(last?.sequence ?? 0);
    let previous = last?.row_sha256 ?? ZERO_HASH;
    const existing = this.database.prepare(
      "SELECT kind,payload_json,payload_sha256 FROM entries WHERE entry_key=?"
    );
    const anchorOffsets = new Map<string, Set<number>>();
    const anchorDigests = new Map<string, { message: ChatMessage; prefixes: Map<number, string> }>();
    for (const entry of entries) if (entry.kind === "action" && entry.value.replyAnchor?.messageId) {
      const anchor = entry.value.replyAnchor;
      const offsets = anchorOffsets.get(anchor.messageId!) ?? new Set<number>();
      offsets.add(anchor.utf16Offset); anchorOffsets.set(anchor.messageId!, offsets);
    }
    const insert = this.database.prepare(`
      INSERT INTO entries(
        sequence,entry_key,kind,created_at,attention_epoch,payload_json,
        payload_sha256,previous_sha256,row_sha256
      ) VALUES(?,?,?,?,?,?,?,?,?)
    `);
    this.database.exec("BEGIN IMMEDIATE");
    try {
      for (const entry of entries) {
        const incoming = entry.value as unknown as Record<string, unknown>;
        // A later action revision has a different entry_key. Fence its stable
        // logical identity/turn instead of permitting forgotten operands to
        // reappear through progress updates or legacy document backfill.
        if (this.database.prepare("SELECT 1 FROM cleanup_redactions WHERE logical_id=?")
          .get(logicalEntry(entry.kind, incoming, entryKey(entry))) || payloadTurn(incoming) &&
          this.database.prepare("SELECT 1 FROM cleanup_turns WHERE turn_id=?").get(payloadTurn(incoming)!)) continue;
        if (entry.kind === "action" && entry.value.replyAnchor) {
          const anchor = entry.value.replyAnchor;
          if (!anchor.messageId || anchor.turnId !== entry.value.chatTurnId ||
              !Number.isSafeInteger(anchor.utf16Offset) || anchor.utf16Offset < 0 || !/^[a-f0-9]{64}$/.test(anchor.prefixSha256))
            throw new Error("Conversation action anchor is not canonically bound.");
          let cached = anchorDigests.get(anchor.messageId);
          if (!cached) {
            const messageRow = existing.get(`message:${anchor.messageId}`) as { payload_json?: string } | undefined;
            const message = messageRow?.payload_json ? JSON.parse(messageRow.payload_json) as ChatMessage : undefined;
            if (message?.role === "brain" && typeof message.content === "string") {
              const prefixes = new Map<number, string>(), digest = createHash("sha256"); let prior = 0;
              for (const offset of [...(anchorOffsets.get(anchor.messageId) ?? [])].sort((left, right) => left - right)) {
                if (!Number.isSafeInteger(offset) || offset < prior || offset > message.content.length) continue;
                digest.update(message.content.slice(prior, offset)); prior = offset;
                prefixes.set(offset, digest.copy().digest("hex"));
              }
              cached = { message, prefixes }; anchorDigests.set(anchor.messageId, cached);
            }
          }
          const message = cached?.message;
          if (!message || message.role !== "brain" || message.turnId !== anchor.turnId ||
              cached?.prefixes.get(anchor.utf16Offset) !== anchor.prefixSha256)
            throw new Error("Conversation action anchor differs from its canonical reply prefix.");
        }
        const key = entryKey(entry);
        const payload = cleanOperationalPayload(entry.value);
        const payloadJson = JSON.stringify(payload);
        const payloadSha256 = sha256(payloadJson);
        const prior = existing.get(key) as {
          kind?: Appendable["kind"];
          payload_json?: string;
          payload_sha256?: string;
        } | undefined;
        if (prior) {
          if (prior.payload_sha256 !== payloadSha256) {
            if (
              prior.kind !== entry.kind ||
              typeof prior.payload_json !== "string" ||
              !idempotentProjectionDrift(entry.kind, prior.payload_json, payloadJson)
            ) {
              throw new Error("Conversation ledger idempotency conflict.");
            }
          }
          continue;
        }
        sequence += 1;
        const source = entry.value as unknown as Record<string, unknown>;
        const createdAt = typeof source.createdAt === "string" &&
          Number.isFinite(Date.parse(source.createdAt))
            ? source.createdAt
            : new Date().toISOString();
        const base: Omit<LedgerRow, "row_sha256"> = {
          sequence,
          entry_key: key,
          kind: entry.kind,
          created_at: createdAt,
          attention_epoch: attentionEpoch(source),
          payload_json: payloadJson,
          payload_sha256: payloadSha256,
          previous_sha256: previous
        };
        const digest = rowHash(base);
        insert.run(
          base.sequence,
          base.entry_key,
          base.kind,
          base.created_at,
          base.attention_epoch,
          base.payload_json,
          base.payload_sha256,
          base.previous_sha256,
          digest
        );
        previous = digest;
      }
      this.database.exec("COMMIT");
    } catch (error) {
      this.database.exec("ROLLBACK");
      throw error;
    }
  }

  backfill(messages: ChatMessage[], traces: ThoughtTrace[]): ConversationLedgerSummary {
    this.backfillRows(messages, traces);
    return this.summary();
  }

  /** Same chronological insert, for callers that report the settled ledger separately. */
  backfillRows(messages: ChatMessage[], traces: ThoughtTrace[]): void {
    const combined = [
      ...messages.map((value, index) => ({
        entry: { kind: "message" as const, value },
        sourceIndex: index,
        kindOrder: 0
      })),
      ...traces.map((value, index) => ({
        entry: { kind: "trace" as const, value },
        sourceIndex: index,
        kindOrder: 1
      }))
    ].sort((left, right) => {
      const leftTime = Date.parse(left.entry.value.createdAt);
      const rightTime = Date.parse(right.entry.value.createdAt);
      const time = (Number.isFinite(leftTime) ? leftTime : 0) -
        (Number.isFinite(rightTime) ? rightTime : 0);
      return time ||
        left.kindOrder - right.kindOrder ||
        left.sourceIndex - right.sourceIndex ||
        left.entry.value.id.localeCompare(right.entry.value.id);
    });
    this.appendRows(combined.map((item) => item.entry));
  }

  summary(): ConversationLedgerSummary {
    const counts = this.database.prepare(`
      SELECT COUNT(*) total,
        SUM(CASE WHEN kind='message' THEN 1 ELSE 0 END) messages,
        SUM(CASE WHEN kind='action' THEN 1 ELSE 0 END) actions,
        SUM(CASE WHEN kind='trace' THEN 1 ELSE 0 END) traces,
        MAX(attention_epoch) attention_epoch
      FROM entries
    `).get() as Record<string, number | null>;
    return {
      format: FORMAT,
      formatVersion: 1,
      totalEntries: Number(counts.total ?? 0),
      messageCount: Number(counts.messages ?? 0),
      actionCount: Number(counts.actions ?? 0),
      traceCount: Number(counts.traces ?? 0),
      ...this.readHead(),
      attentionEpoch: Number(counts.attention_epoch ?? 0)
    };
  }

  private readHead(): Pick<ConversationLedgerSummary, "headSequence" | "headSha256"> {
    const head = this.database.prepare(
      "SELECT sequence,row_sha256 FROM entries ORDER BY sequence DESC LIMIT 1"
    ).get() as { sequence?: number; row_sha256?: string } | undefined;
    return { headSequence: Number(head?.sequence ?? 0), headSha256: head?.row_sha256 ?? ZERO_HASH };
  }

  private presentRow(row: LedgerRow): ConversationLedgerEntry {
    if (sha256(row.payload_json) !== row.payload_sha256 || rowHash(row) !== row.row_sha256) {
      throw new Error("Conversation ledger row checksum failed.");
    }
    const payload = JSON.parse(row.payload_json) as unknown;
    return {
      sequence: row.sequence,
      id: row.entry_key,
      kind: row.kind,
      createdAt: row.created_at,
      attentionEpoch: row.attention_epoch,
      payloadSha256: row.payload_sha256,
      rowSha256: row.row_sha256,
      ...(row.kind === "message" ? { message: payload as ChatMessage } : {}),
      ...(row.kind === "action" ? { action: payload as ActionEvent } : {}),
      ...(row.kind === "trace" ? { trace: payload as ThoughtTrace } : {})
    };
  }

  page(beforeSequence?: number, limitValue = 80): ConversationLedgerPage {
    const limit = Math.max(1, Math.min(200, Math.floor(limitValue)));
    const before = beforeSequence === undefined
      ? Number.MAX_SAFE_INTEGER
      : beforeSequence;
    if (!Number.isSafeInteger(before) || before < 1) {
      throw new Error("Conversation ledger cursor is invalid.");
    }
    const rows = this.database.prepare(`
      SELECT * FROM entries
      WHERE sequence < ? AND kind IN ('message','action')
      ORDER BY sequence DESC LIMIT ?
    `).all(before, limit) as unknown as LedgerRow[];
    rows.reverse();
    const entries = rows.map((row) => this.presentRow(row));
    const first = entries[0]?.sequence;
    const older = first !== undefined && this.database.prepare(`
      SELECT 1 FROM entries WHERE sequence < ? AND kind IN ('message','action') LIMIT 1
    `).get(first) !== undefined;
    const total = this.database.prepare(`
      SELECT COUNT(*) count FROM entries WHERE kind IN ('message','action')
    `).get() as { count: number };
    const head = this.readHead();
    return {
      brainId: this.brainId,
      entries,
      totalEntries: Number(total.count),
      hasOlder: older,
      ...(beforeSequence !== undefined ? { beforeSequence } : {}),
      ...(older && first !== undefined ? { nextBeforeSequence: first } : {}),
      ...head
    };
  }

  search(
    query: string,
    beforeSequence?: number,
    limitValue = 40,
    includePresentationReceipts = true
  ): ConversationLedgerPage {
    const limit = Math.max(1, Math.min(100, Math.floor(limitValue)));
    const before = beforeSequence ?? Number.MAX_SAFE_INTEGER;
    if (!Number.isSafeInteger(before) || before < 1) {
      throw new Error("Conversation history cursor is invalid.");
    }
    const needle = query.toLocaleLowerCase();
    const rows = this.database.prepare(`
      SELECT * FROM entries
      WHERE sequence < ?
        AND kind IN ('message','action','trace')
        AND (? = 1 OR instr(payload_json, '"presentationOnly":true') = 0)
        AND (? = '' OR instr(lower(payload_json), ?) > 0)
      ORDER BY sequence DESC LIMIT ?
    `).all(before, includePresentationReceipts ? 1 : 0, needle, needle, limit) as unknown as LedgerRow[];
    rows.reverse();
    const entries = rows.map((row) => this.presentRow(row));
    const matched = Number((this.database.prepare(`
      SELECT COUNT(*) count FROM entries
      WHERE kind IN ('message','action','trace')
        AND (? = 1 OR instr(payload_json, '"presentationOnly":true') = 0)
        AND (? = '' OR instr(lower(payload_json), ?) > 0)
    `).get(includePresentationReceipts ? 1 : 0, needle, needle) as { count: number }).count);
    return {
      brainId: this.brainId,
      entries,
      totalEntries: matched,
      hasOlder: entries.length === limit,
      ...(beforeSequence !== undefined ? { beforeSequence } : {}),
      ...(entries[0] ? { nextBeforeSequence: entries[0].sequence } : {}),
      ...this.readHead()
    };
  }

  recentEvidence(limitValue = 500): ConversationLedgerEntry[] {
    const limit = Math.max(1, Math.min(2_000, Math.floor(limitValue)));
    const rows = this.database.prepare(
      "SELECT * FROM entries ORDER BY sequence DESC LIMIT ?"
    ).all(limit) as unknown as LedgerRow[];
    return rows.reverse().map((row) => this.presentRow(row));
  }

  /** Full, pageable exact source inventory. Paging never truncates a record or
   * caps how much history the caller may visit. No deletion authority here. */
  cleanupInventory(beforeSequence?: number, limitValue = 80): {
    head: { headSequence: number; headSha256: string }; records: ConversationCleanupSource[]; nextBeforeSequence?: number;
  } {
    const before = beforeSequence ?? Number.MAX_SAFE_INTEGER, limit = Math.max(1, Math.min(200, Math.floor(limitValue)));
    if (!Number.isSafeInteger(before) || before < 1) throw new Error("Cleanup source cursor is invalid.");
    const rows = this.database.prepare("SELECT * FROM entries WHERE sequence<? ORDER BY sequence DESC LIMIT ?")
      .all(before, limit) as unknown as LedgerRow[];
    const records = rows.reverse().map(row => {
      this.presentRow(row);
      const payload = JSON.parse(row.payload_json) as Record<string, unknown>;
      const text = row.kind === "message" ? payload.content : row.payload_json;
      if (typeof text !== "string") throw new Error("Cleanup source has no exact text projection.");
      return { store: `host-${row.kind}` as ConversationCleanupSource["store"], id: row.entry_key,
        logicalId: logicalEntry(row.kind, payload, row.entry_key), sha256: row.payload_sha256, text, sequence: row.sequence,
        mode: row.kind === "message" ? "spans" as const : "whole-record" as const,
        ...(row.kind === "message" && typeof payload.id === "string" ? { messageId: payload.id } : {}),
        ...((payload.deliveryReceipt as ChatMessage["deliveryReceipt"])?.presentationOnly &&
          ["pending", "queued"].includes((payload.deliveryReceipt as NonNullable<ChatMessage["deliveryReceipt"]>).state) ? { pendingDelivery: true as const } : {}),
        ...(payloadTurn(payload) ? { turnId: payloadTurn(payload) } : {}) };
    });
    // The inventory exposes the live head, not ledger-wide counts. A full
    // census repeats this query at every page but still verifies each row.
    return { head: this.readHead(), records,
      ...(rows.length ? { nextBeforeSequence: rows[0]!.sequence } : {}) };
  }

  cleanupMemoryBytes(): number {
    const row = this.database.prepare("SELECT COUNT(*) count,COALESCE(SUM(length(CAST(payload_json AS BLOB))),0) bytes FROM entries")
      .get() as { count: number; bytes: number };
    return Number(row.bytes) * 16 + Number(row.count) * 4096 + 131_072;
  }

  cleanupRequestAnchor(requestTurnId: string): { id: string; messageId: string; sha256: string; sequence: number } {
    if (!SAFE_ID.test(requestTurnId)) throw new Error("Invalid actual cleanup request turn.");
    const rows = this.database.prepare("SELECT * FROM entries WHERE kind='message' AND json_extract(payload_json,'$.role')='human' " +
      "AND COALESCE(json_extract(payload_json,'$.turnId'),json_extract(payload_json,'$.turn_id'))=? " +
      "AND COALESCE(json_extract(payload_json,'$.deliveryReceipt.presentationOnly'),0)<>1 LIMIT 2")
      .all(requestTurnId) as unknown as LedgerRow[];
    if (rows.length !== 1) throw new Error("The actual deletion request has no unique committed human message anchor.");
    const row = rows[0]!; this.presentRow(row); const payload = JSON.parse(row.payload_json) as Record<string, unknown>;
    if (typeof payload.id !== "string") throw new Error("The original human message has no stable source identity.");
    return { id: row.entry_key, messageId: payload.id, sha256: row.payload_sha256, sequence: row.sequence };
  }

  /** Create an opaque, exact writer plan. The suffix anchor is an actual
   * canonical human row resolved from the main-owned request turn, never a
   * model-selected sequence. Private raw removed text is not persisted. */
  planCleanup(operationId: string, selected: readonly NativeUnlearningSourceSelection[], requestTurnId: string,
    extraLogicalIds: string[] = []): ConversationCleanupPlan {
    if (!SAFE_ID.test(operationId) || !SAFE_ID.test(requestTurnId) || extraLogicalIds.some(value => !/^(?:message|action|trace):[^\0]+$/.test(value)))
      throw new Error("Chat cleanup needs its actual operation/request identities.");
    const head = this.integrity(), rows = this.database.prepare("SELECT * FROM entries ORDER BY sequence").all() as unknown as LedgerRow[];
    const payloads = new Map(rows.map(row => [row.sequence, JSON.parse(row.payload_json) as Record<string, unknown>]));
    // Match mergeChatMessagesForPresentation's canonical-over-delivery rule.
    // Receipt revisions are physical duplicate sources, not extra visible
    // utterances and therefore not extra removed-text tokenizer charges.
    const canonicalTurns = new Set<string>(), canonicalIdentities = new Set<string>(), latestReceipts = new Map<string, LedgerRow>();
    const receiptPriority: Record<string, number> = { queued: 0, pending: 1, steered: 2, suspended: 3, detached: 3, stopped: 3, cancelled: 3, failed: 3 };
    for (const row of rows) if (row.kind === "message") {
      const payload = payloads.get(row.sequence)!, receipt = payload.deliveryReceipt as ChatMessage["deliveryReceipt"];
      if (payload.role === "human" && receipt?.presentationOnly !== true) {
        if (payloadTurn(payload)) canonicalTurns.add(payloadTurn(payload)!);
        canonicalIdentities.add(`${String(payload.createdAt)}\0${String(payload.content)}`);
      }
      if (receipt?.presentationOnly) {
        const previous = latestReceipts.get(receipt.turnId), previousReceipt = previous ? payloads.get(previous.sequence)!.deliveryReceipt as NonNullable<ChatMessage["deliveryReceipt"]> : undefined;
        if (!previousReceipt || receiptPriority[receipt.state]! > receiptPriority[previousReceipt.state]! ||
            receiptPriority[receipt.state] === receiptPriority[previousReceipt.state] && Date.parse(receipt.updatedAt) >= Date.parse(previousReceipt.updatedAt))
          latestReceipts.set(receipt.turnId, row);
      }
    }
    const visibleMessages = new Set(rows.filter(row => {
      if (row.kind !== "message") return false;
      const payload = payloads.get(row.sequence)!, receipt = payload.deliveryReceipt as ChatMessage["deliveryReceipt"];
      return !receipt?.presentationOnly || latestReceipts.get(receipt.turnId) === row && !canonicalTurns.has(receipt.turnId) &&
        !canonicalIdentities.has(`${String(payload.createdAt)}\0${String(payload.content)}`);
    }).map(row => row.sequence));
    const protectedDrafts = new Set(rows.filter(row => {
      if (row.kind !== "message") return false;
      const payload = payloads.get(row.sequence)!, receipt = payload.deliveryReceipt as ChatMessage["deliveryReceipt"];
      return receipt?.presentationOnly && ["queued", "pending"].includes(receipt.state) && receipt.turnId !== requestTurnId && !canonicalTurns.has(receipt.turnId);
    }).map(row => row.sequence));
    const anchors = rows.filter(row => row.kind === "message" && payloads.get(row.sequence)!.role === "human" &&
      payloadTurn(payloads.get(row.sequence)!) === requestTurnId &&
      !(payloads.get(row.sequence)!.deliveryReceipt as { presentationOnly?: boolean } | undefined)?.presentationOnly);
    if (anchors.length !== 1) throw new Error("The actual deletion request has no unique committed human message anchor.");
    const anchor = anchors[0]!, byKey = new Map(rows.map(row => [row.entry_key, row]));
    const picked = new Map<string, NativeUnlearningSourceSelection>(), pickedActions = new Set<string>();
    for (const source of selected) {
      if (!["host-message", "host-action", "host-trace"].includes(source.store)) continue;
      const row = byKey.get(source.id), payload = row ? payloads.get(row.sequence)! : undefined;
      if (!row || source.store !== `host-${row.kind}` || source.sha256 !== row.payload_sha256 ||
          source.logicalId !== logicalEntry(row.kind, payload!, row.entry_key) || picked.has(source.id))
        throw new ConversationCleanupConflict("A selected chat source changed before cleanup.");
      if (row.kind !== "message" && (source.suppress !== true || source.spans !== undefined))
        throw new Error("Nonmessage chat cleanup requires an explicit whole-record selection.");
      if (row.kind === "message" && (!source.spans?.length || source.suppress)) throw new Error("Message cleanup requires exact selected content spans.");
      picked.set(source.id, structuredClone(source));
      if (row.kind === "action") pickedActions.add(source.logicalId);
    }
    const blocks: ConversationCleanupPlan["blocks"] = [], changes: CleanupDraft["changes"] = new Map(), suppressed = new Set<number>(),
      chosen: NativeUnlearningSourceSelection[] = [], suffixTurns = new Set<string>();
    const selectedHumanTurns = new Set([...picked.values()].filter(source => source.store === "host-message")
      .map(source => byKey.get(source.id)!).filter(row => payloads.get(row.sequence)!.role === "human" &&
        !(payloads.get(row.sequence)!.deliveryReceipt as ChatMessage["deliveryReceipt"])?.presentationOnly)
      .flatMap(row => payloadTurn(payloads.get(row.sequence)!) ?? []));
    const blockId = (key: string): string => sha256(`${operationId}\0${key}`);
    const markerLength = pointLength(CHAT_CLEANED_PLACEHOLDER);
    let fullGroup: { id: string; block: ConversationCleanupPlan["blocks"][number] } | undefined;
    for (const row of rows) {
      const payload = payloads.get(row.sequence)!, logicalId = logicalEntry(row.kind, payload, row.entry_key);
      if (protectedDrafts.has(row.sequence)) { fullGroup = undefined; continue; }
      if (row.sequence >= anchor.sequence) {
        const groupId = blockId("request-suffix"), turn = payloadTurn(payload); if (turn) suffixTurns.add(turn);
        if (row === anchor) {
          const text = rows.filter(item => item.sequence >= anchor.sequence && visibleMessages.has(item.sequence) && !protectedDrafts.has(item.sequence))
            .map(item => String(payloads.get(item.sequence)!.content)).join("\n");
          blocks.push({ id: groupId, beforeText: text, afterText: CHAT_CLEANED_PLACEHOLDER });
          changes.set(row.sequence, { content: CHAT_CLEANED_PLACEHOLDER,
            blocks: [{ id: groupId, start: 0, end: markerLength, kind: "suffix" }], suffix: true });
        } else suppressed.add(row.sequence);
        chosen.push({ store: `host-${row.kind}` as NativeUnlearningSourceSelection["store"], id: row.entry_key, logicalId,
          sha256: row.payload_sha256, collapseGroupId: groupId, ...(turn ? { turnId: turn } : {}),
          ...(row.kind === "message" && String(payload.content).length ? { spans: [{ start: 0, end: pointLength(String(payload.content)),
            textSha256: sha256(String(payload.content)), placeholder: row === anchor }] } : { suppress: true }) });
        continue;
      }
      const turn = payloadTurn(payload), receipt = payload.deliveryReceipt as ChatMessage["deliveryReceipt"];
      if (row.kind === "message" && receipt?.presentationOnly && !visibleMessages.has(row.sequence) &&
          (turn === requestTurnId || picked.has(row.entry_key) || turn && selectedHumanTurns.has(turn))) {
        // Remove hidden delivery copies too, without converting them into
        // new canonical bubbles or counting the same human content twice.
        suppressed.add(row.sequence); const text = String(payload.content), group = turn === requestTurnId ? blockId("request-suffix") : undefined;
        if (turn === requestTurnId) suffixTurns.add(turn);
        chosen.push({ store: "host-message", id: row.entry_key, logicalId, sha256: row.payload_sha256,
          ...(turn ? { turnId: turn } : {}), ...(group ? { collapseGroupId: group } : {}),
          ...(text.length ? { spans: [{ start: 0, end: pointLength(text), textSha256: sha256(text), placeholder: false }] } : { suppress: true }) });
        continue;
      }
      let source = picked.get(row.entry_key);
      if (!source && row.kind === "action" && pickedActions.has(logicalId))
        source = { store: "host-action", id: row.entry_key, logicalId, sha256: row.payload_sha256, suppress: true,
          ...(payloadTurn(payload) ? { turnId: payloadTurn(payload) } : {}) };
      if (row.kind !== "message") {
        if (source) { suppressed.add(row.sequence); chosen.push(source); }
        if (row.kind === "action" && !source) fullGroup = undefined;
        continue;
      }
      if (!source) { fullGroup = undefined; continue; }
      const text = String(payload.content), originalSpans = source.spans!, offsets = codePointOffsets(text, originalSpans);
      for (let index = 0; index < offsets.length; index++) if (sha256(text.slice(offsets[index]!.start, offsets[index]!.end)) !== originalSpans[index]!.textSha256)
        throw new ConversationCleanupConflict("A selected content span changed before cleanup.");
      const merged: Array<{ start: number; end: number }> = [];
      for (const span of originalSpans) {
        const last = merged.at(-1); if (last?.end === span.start) last.end = span.end; else merged.push({ start: span.start, end: span.end });
      }
      const full = merged.length === 1 && merged[0]!.start === 0 && merged[0]!.end === pointLength(text);
      if (full && fullGroup) {
        fullGroup.block.beforeText += "\n" + text; suppressed.add(row.sequence);
        chosen.push({ ...source, collapseGroupId: fullGroup.id, spans: originalSpans.map(span => ({ ...span, placeholder: false })) });
        continue;
      }
      const mergedOffsets = codePointOffsets(text, merged); let content = "", previousOffset = 0, removedBefore = 0;
      const markers: Array<{ id: string; start: number; end: number; kind: "span" }> = [];
      for (let index = 0; index < merged.length; index++) {
        const span = merged[index]!, offset = mergedOffsets[index]!, id = blockId(`${row.entry_key}:${span.start}:${span.end}`);
        content += text.slice(previousOffset, offset.start) + CHAT_CLEANED_PLACEHOLDER; previousOffset = offset.end;
        const start = span.start - removedBefore + index * markerLength;
        markers.push({ id, start, end: start + markerLength, kind: "span" });
        blocks.push({ id, beforeText: text.slice(offset.start, offset.end), afterText: CHAT_CLEANED_PLACEHOLDER });
        removedBefore += span.end - span.start;
      }
      content += text.slice(previousOffset); changes.set(row.sequence, { content, blocks: markers, suffix: false });
      chosen.push({ ...source, ...(full ? { collapseGroupId: markers[0]!.id } : {}) });
      fullGroup = full ? { id: markers[0]!.id, block: blocks.at(-1)! } : undefined;
    }
    for (const block of blocks) Object.freeze(block); Object.freeze(blocks);
    const plan: ConversationCleanupPlan = { brainId: this.brainId, operationId,
      tokenRequestId: blockId(`token-count:${head.headSha256}:${sha256(nativeCandidateArgumentsJson({ blocks }))}`),
      head: { headSequence: head.headSequence, headSha256: head.headSha256, suffixStartSequence: anchor.sequence }, blocks };
    Object.freeze(plan.head); Object.freeze(plan);
    cleanupDrafts.set(plan, { ledgerPath: this.path, rows, changes, suppressed, selected: chosen, suffixTurns, extraLogicalIds: [...extraLogicalIds] });
    return plan;
  }

  finalizeCleanup(plan: ConversationCleanupPlan, tokenCount: ConversationCleanupTokenCount): PreparedConversationCleanup {
    const draft = cleanupDrafts.get(plan);
    const expectedInput = nativeCandidateArgumentsJson({ brainId: this.brainId, requestId: tokenCount.requestId, blocks: plan.blocks });
    if (!draft || draft.ledgerPath !== this.path || plan.brainId !== this.brainId || tokenCount.requestId !== plan.tokenRequestId || tokenCount.format !== "omni-native-unlearning-token-count" ||
        tokenCount.version !== 1 || tokenCount.brainId !== this.brainId || tokenCount.inputSha256 !== sha256(expectedInput) ||
        !/^[a-f0-9]{64}$/.test(tokenCount.tokenizerFingerprint) || !/^[a-f0-9]{64}$/.test(tokenCount.parameterChecksumBefore) ||
        tokenCount.parameterChecksumAfter !== tokenCount.parameterChecksumBefore || tokenCount.learningPerformed !== false || tokenCount.contextRetained !== false ||
        tokenCount.countingBasis !== "sum-native-encode-removed-text-no-special-tokens" || tokenCount.blocks.length !== plan.blocks.length)
      throw new Error("Chat cleanup lacks exact unchanged-parameter native tokenizer evidence for this private plan.");
    const counts = new Map<string, number>(); let total = 0, afterTotal = 0;
    for (let index = 0; index < plan.blocks.length; index++) {
      const actual = tokenCount.blocks[index]!, expected = plan.blocks[index]!;
      if (actual.id !== expected.id || counts.has(actual.id) || !Number.isSafeInteger(actual.beforeTokens) || actual.beforeTokens < 0 ||
          !Number.isSafeInteger(actual.afterTokens) || actual.afterTokens < 0 || actual.removedTokens !== actual.beforeTokens)
        throw new Error("Native removed-token counts differ from the exact cleanup blocks.");
      counts.set(actual.id, actual.removedTokens); total += actual.removedTokens; afterTotal += actual.afterTokens;
    }
    if (!Number.isSafeInteger(total) || tokenCount.removedTokens !== total || tokenCount.totalBeforeTokens !== total || tokenCount.totalAfterTokens !== afterTotal)
      throw new Error("Native removed-token totals are inconsistent.");
    const selected = structuredClone(draft.selected), replacements = new Map<string, string>();
    const rows = draft.rows.filter(row => !draft.suppressed.has(row.sequence)).map(row => {
      const change = draft.changes.get(row.sequence); if (!change) return { ...row };
      const original = JSON.parse(row.payload_json) as ChatMessage;
      // A cleanup marker is a presentation projection, never a forged native
      // input receipt or a retained link to forgotten media/self-report bytes.
      const payload: ChatMessage = { id: original.id, role: original.role, content: change.content, createdAt: original.createdAt,
        ...(original.turnId === undefined ? {} : { turnId: original.turnId }),
        ...(original.attentionEpoch === undefined ? {} : { attentionEpoch: original.attentionEpoch }),
        ...(original.status === undefined ? {} : { status: original.status }),
        ...(!change.suffix && original.deliveryReceipt?.presentationOnly ? { deliveryReceipt: {
          schemaVersion: 1, presentationOnly: true, turnId: original.deliveryReceipt.turnId,
          state: original.deliveryReceipt.state, updatedAt: original.deliveryReceipt.updatedAt
        } } : {}),
        chatCleanup: { format: "omni-chat-cleanup-marker", version: 1, operationId: plan.operationId,
          blocks: change.blocks.map(block => ({ ...block, removedTokens: counts.get(block.id)!, placeholder: CHAT_CLEANED_PLACEHOLDER })),
          tokenizerFingerprint: tokenCount.tokenizerFingerprint, countingBasis: tokenCount.countingBasis, presentationOnly: true } };
      const payloadJson = JSON.stringify(payload), payloadSha256 = sha256(payloadJson);
      replacements.set(row.entry_key, payloadSha256); return { ...row, payload_json: payloadJson, payload_sha256: payloadSha256 };
    });
    for (const source of selected) if (replacements.has(source.id)) source.replacementSha256 = replacements.get(source.id)!;
    const prepared: PreparedConversationCleanup = { ...plan, selected, removedTokens: total, replacedBlocks: plan.blocks.length,
      removedMessages: draft.rows.filter(row => row.kind === "message" && (draft.suppressed.has(row.sequence) || draft.changes.get(row.sequence)?.content === CHAT_CLEANED_PLACEHOLDER)).length,
      tokenizerFingerprint: tokenCount.tokenizerFingerprint };
    preparedCleanups.set(prepared, { draft, rows }); return prepared;
  }

  commitCleanup(prepared: PreparedConversationCleanup, fence: { revision: number; selectionSha256: string }): ChatCleanupReceipt {
    const binding = preparedCleanups.get(prepared);
    if (!binding || binding.draft.ledgerPath !== this.path || prepared.brainId !== this.brainId ||
        !Number.isSafeInteger(fence.revision) || fence.revision < 1 || !/^[a-f0-9]{64}$/.test(fence.selectionSha256))
      throw new Error("Chat cleanup requires its actual prepared writer plan and durable source fence.");
    const receipt: ChatCleanupReceipt = { format: "omni-chat-cleanup-receipt", version: 1, brainId: this.brainId, operationId: prepared.operationId,
      removedTokens: prepared.removedTokens, replacedBlocks: prepared.replacedBlocks, removedMessages: prepared.removedMessages,
      tokenizerFingerprint: prepared.tokenizerFingerprint, countingBasis: "sum-native-encode-removed-text-no-special-tokens",
      sourceFenceRevision: fence.revision, selectionSha256: fence.selectionSha256, committed: true };
    this.database.exec("PRAGMA secure_delete=ON; BEGIN IMMEDIATE");
    try {
      const current = this.integrity();
      if (current.headSequence !== prepared.head.headSequence || current.headSha256 !== prepared.head.headSha256)
        throw new ConversationCleanupHeadConflict("Chat changed while native token counting was in progress; recapture the cleanup cutoff.");
      this.database.exec("DELETE FROM entries");
      const insert = this.database.prepare("INSERT INTO entries VALUES(?,?,?,?,?,?,?,?,?)"); let previous = ZERO_HASH, sequence = 0;
      for (const row of binding.rows) {
        const base = { ...row, sequence: ++sequence, previous_sha256: previous }, rowSha256 = rowHash(base);
        insert.run(base.sequence, base.entry_key, base.kind, base.created_at, base.attention_epoch,
          base.payload_json, base.payload_sha256, base.previous_sha256, rowSha256); previous = rowSha256;
      }
      const redact = this.database.prepare("INSERT OR REPLACE INTO cleanup_redactions VALUES(?,?,?)");
      for (const source of prepared.selected) redact.run(source.logicalId, prepared.operationId, source.replacementSha256 ?? null);
      for (const logicalId of binding.draft.extraLogicalIds) redact.run(logicalId, prepared.operationId, null);
      for (const turnId of binding.draft.suffixTurns) this.database.prepare("INSERT OR REPLACE INTO cleanup_turns VALUES(?,?)").run(turnId, prepared.operationId);
      this.database.prepare("INSERT INTO cleanup_operations VALUES(?,?)").run(prepared.operationId, JSON.stringify(receipt));
      this.database.exec("COMMIT");
    } catch (error) { this.database.exec("ROLLBACK"); throw error; }
    preparedCleanups.delete(prepared); cleanupDrafts.delete(prepared); this.integrity();
    return receipt;
  }

  cleanupReceipt(operationId: string): ChatCleanupReceipt | undefined {
    if (!SAFE_ID.test(operationId)) throw new Error("Invalid chat cleanup operation.");
    const row = this.database.prepare("SELECT receipt_json FROM cleanup_operations WHERE operation_id=?").get(operationId) as { receipt_json: string } | undefined;
    if (!row) return undefined;
    const receipt = JSON.parse(row.receipt_json) as ChatCleanupReceipt;
    if (receipt.format !== "omni-chat-cleanup-receipt" || receipt.version !== 1 || receipt.brainId !== this.brainId || receipt.operationId !== operationId ||
        receipt.committed !== true || !/^[a-f0-9]{64}$/.test(receipt.selectionSha256) || !Number.isSafeInteger(receipt.sourceFenceRevision) ||
        receipt.sourceFenceRevision < 1) throw new Error("Committed chat cleanup evidence is invalid.");
    return receipt;
  }

  integrity(): ConversationLedgerSummary {
    const rows = this.database.prepare("SELECT * FROM entries ORDER BY sequence").all() as
      unknown as LedgerRow[];
    let previous = ZERO_HASH;
    let expectedSequence = 1;
    for (const row of rows) {
      if (
        row.sequence !== expectedSequence ||
        row.previous_sha256 !== previous ||
        sha256(row.payload_json) !== row.payload_sha256 ||
        rowHash(row) !== row.row_sha256
      ) {
        throw new Error("Conversation ledger integrity verification failed.");
      }
      previous = row.row_sha256;
      expectedSequence += 1;
    }
    return this.summary();
  }
}
