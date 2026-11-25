/** Shared saved neural ledger chain/head/source validation. Read-only only. */
import { createHash } from "node:crypto";
import { DatabaseSync } from "node:sqlite";
import { sqliteFilename } from "./sqliteFilename";

const isRecord = (value: unknown): value is Record<string, any> => value !== null && typeof value === "object" && !Array.isArray(value);
const sha256 = (value: string): string => createHash("sha256").update(value).digest("hex");
const canonicalJson = (value: any): string => value === null || typeof value !== "object" ? JSON.stringify(value) : Array.isArray(value)
  ? `[${value.map(canonicalJson).join(",")}]` : `{${Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0)
    .map(([key, entry]) => `${JSON.stringify(key)}:${canonicalJson(entry)}`).join(",")}}`;

export function validateNeuralConversationLedger(path: string, expectedBrainId: string, expectedState?: unknown): void {
  const summary = isRecord(expectedState) ? expectedState.conversation : undefined;
  const committedSequence = isRecord(summary) ? Number(summary.headSequence) : undefined;
  if (committedSequence !== undefined && (!Number.isSafeInteger(committedSequence) || committedSequence < 0)) {
    throw new Error("Neural conversation committed head is invalid.");
  }
  const database = new DatabaseSync(sqliteFilename(path), { readOnly: true });
  try {
    const quick = database.prepare("PRAGMA quick_check").get() as { quick_check?: string } | undefined;
    const identity = database.prepare("SELECT value FROM meta WHERE key='brain_id'").get() as { value?: string } | undefined;
    if (quick?.quick_check !== "ok" || identity?.value !== expectedBrainId) {
      throw new Error("Neural conversation ledger identity or SQLite integrity failed.");
    }
    const rows = database.prepare(`SELECT sequence,entry_key,kind,created_at,attention_epoch,payload_json,
      payload_sha256,previous_sha256,row_sha256 FROM entries ORDER BY sequence`).iterate();
    let previous = "0".repeat(64), count = 0, committedEntries = 0, committedSha256 = previous, epoch = 0;
    const counts = { messageCount: 0, actionCount: 0, traceCount: 0 };
    for (const row of rows) {
      const payloadJson = String(row.payload_json ?? ""), payloadSha256 = sha256(payloadJson);
      const body = { sequence: Number(row.sequence), entryKey: String(row.entry_key), kind: String(row.kind),
        createdAt: String(row.created_at), attentionEpoch: Number(row.attention_epoch), payloadSha256,
        previousSha256: String(row.previous_sha256) };
      if (body.sequence !== count + 1 || !["message", "action", "trace"].includes(body.kind) ||
          !Number.isSafeInteger(body.attentionEpoch) || body.attentionEpoch < 0 || body.previousSha256 !== previous ||
          row.payload_sha256 !== payloadSha256 || row.row_sha256 !== sha256(canonicalJson(body))) {
        throw new Error("Neural conversation ledger hash chain failed.");
      }
      previous = String(row.row_sha256); count += 1;
      // Preserve and validate durable suffix rows; pending jobs bind only to
      // the prefix committed by the selected complete parent.
      if (committedSequence === undefined || body.sequence <= committedSequence) {
        committedEntries += 1; committedSha256 = previous; epoch = Math.max(epoch, body.attentionEpoch);
        counts[`${body.kind}Count` as keyof typeof counts] += 1;
      }
    }
    if (summary !== undefined && canonicalJson(summary) !== canonicalJson({ format: "omni-neural-conversation-ledger", formatVersion: 1,
      totalEntries: committedEntries, ...counts, attentionEpoch: epoch, headSequence: committedEntries, headSha256: committedSha256 })) {
      throw new Error("Neural conversation head does not match its saved ledger.");
    }
    if (isRecord(expectedState) && Array.isArray(expectedState.pending_chat_slow_learning)) {
      const messages = database.prepare("SELECT 1 FROM entries WHERE kind='message' AND json_extract(payload_json,'$.id')=? AND sequence<=?");
      for (const pending of expectedState.pending_chat_slow_learning) {
        if (!isRecord(pending) || typeof pending.humanMessageId !== "string" || !messages.get(pending.humanMessageId, committedSequence ?? count)) {
          throw new Error("Pending chat replay has no saved human message in its neural ledger.");
        }
      }
    }
  } finally { database.close(); }
}
