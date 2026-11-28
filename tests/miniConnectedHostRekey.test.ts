import { createHash } from "node:crypto";
import { lstat, mkdir, mkdtemp, readFile, readdir, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, expect, it } from "vitest";
import { BrainActivityLedger } from "../src/main/brainActivityLedger";
import { ConversationLedger } from "../src/main/conversationLedger";
import { stageMiniConnectedHostRekey } from "../src/main/miniConnectedHostRekey";
import { sqliteFilename } from "../src/main/sqliteFilename";
import { nativeCandidateArgumentsJson } from "../src/shared/nativeCandidateTool";
import type { ActionEvent, ChatMessage, JournalEntry, ThoughtTrace, TrainingSource } from "../src/shared/types";

const originalId = "original-mini", targetId = "fresh-connected-mini", when = "2026-11-04T01:00:00.000Z";
const sha = (text: string) => createHash("sha256").update(text).digest("hex");
const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });

async function fixture() {
  const root = await realpath(await mkdtemp(join(tmpdir(), "mini-connected-host-rekey-"))); roots.push(root);
  const input = join(root, "original-scope"), output = join(root, "private-target");
  const message: ChatMessage = { id: "original-message", role: "human", content: `Mention ${originalId} verbatim. 🧠`,
    createdAt: when, turnId: "original-turn", attentionEpoch: 4 };
  const action: ActionEvent = { id: "tool-action", brainId: originalId, chatTurnId: "original-turn", state: "complete",
    createdAt: when, updatedAt: when, attentionEpoch: 4, action: { kind: "tool", source: "human", toolId: "fixture",
      action: "record", arguments: { preserved: originalId, nested: { brainId: originalId } } } };
  const trace: ThoughtTrace = { id: "private-trace", createdAt: when, input: message.content, seed: 23, runtime: "adaptive-core",
    activatedConcepts: [], recalledIdeas: [], driveScores: { novelty: 0, coherence: 0, curiosity: 0 },
    branches: 1, selectedBranch: 0, steps: [], note: "keep exact trace" };
  const journals: JournalEntry[] = [{ id: "journal-keep", kind: "learning", summary: `Exact ${originalId} history`, createdAt: when },
    { id: "journal-forget", kind: "reflection", summary: "removable fixture item", createdAt: when }];
  const training: TrainingSource = { id: "source-data", name: "Input data", kind: "text", bytes: 734, importedAt: when,
    learnedIdeas: 2, learnedConcepts: 5, learnedSynapses: 11, learnedRecords: 7, learnedParameterSteps: 1,
    parametersChanged: true, rawTextRetained: false, policy: "pretrain", contentHash: sha("source-data") };
  const conversation = await ConversationLedger.open(input, originalId), activity = await BrainActivityLedger.open(input, originalId);
  try {
    conversation.append([{ kind: "message", value: message }, { kind: "action", value: action }, { kind: "trace", value: trace }]);
    activity.appendJournals(journals); activity.upsertTrainingSources([training]);
    activity.upsertTrainingSources([{ ...training, learnedRecords: 19, learnedParameterSteps: 3 }]);
    return { root, input, output, message, action, trace, journals, training, conversation: conversation.integrity(), activity: activity.integrity(),
      source: { conversationLedgerPath: conversation.path, activityLedgerPath: activity.path } };
  } finally { conversation.close(); activity.close(); }
}

async function witness(path: string) {
  const { ino, ctimeNs, mtimeNs, nlink } = await lstat(path, { bigint: true });
  return { ino, ctimeNs, mtimeNs, nlink, bytes: await readFile(path) };
}

it("stages real fresh-owner host books with all effective rows, leaving original bytes untouched", async () => {
  const f = await fixture(), original = await Promise.all(Object.values(f.source).map(witness));
  const result = await stageMiniConnectedHostRekey(f.source, originalId, f.output, targetId);
  expect(result).toMatchObject({ conversationLedgerPath: join(f.output, "conversation", "ledger.sqlite3"),
    activityLedgerPath: join(f.output, "activity", "ledger.sqlite3"), activity: f.activity,
    conversation: { headSequence: 3, totalEntries: 3, messageCount: 1, actionCount: 1, traceCount: 1, attentionEpoch: 4 } });
  expect(result.conversation.headSha256).not.toBe(f.conversation.headSha256);
  expect(await Promise.all(Object.values(f.source).map(witness))).toEqual(original);
  expect((await readdir(f.output)).sort()).toEqual(["activity", "conversation"]);
  expect((await readdir(f.root)).sort()).toEqual(["original-scope", "private-target"]);
  const conversation = await ConversationLedger.open(f.output, targetId), activity = await BrainActivityLedger.open(f.output, targetId);
  try {
    expect(conversation.integrity()).toEqual(result.conversation);
    const [message, action, trace] = conversation.recentEvidence();
    expect(message?.message).toEqual(f.message);
    expect(action?.action).toEqual({ ...f.action, brainId: targetId });
    expect(trace?.trace).toEqual(f.trace);
    expect(activity.integrity()).toEqual(f.activity);
    expect([...activity.journals()]).toEqual(f.journals);
    expect([...activity.trainingSources()]).toEqual([{ ...f.training, learnedRecords: 19, learnedParameterSteps: 3 }]);
  } finally { conversation.close(); activity.close(); }
  const raw = new DatabaseSync(sqliteFilename(result.activityLedgerPath), { readOnly: true });
  try {
    const versions = raw.prepare("SELECT payload_json FROM training_source_versions ORDER BY sequence").all();
    expect(versions.map(value => JSON.parse(String(value.payload_json)).learnedRecords)).toEqual([7, 19]);
  } finally { raw.close(); }
});

it("retains exact activity journal exclusions that the stock clone can still enforce", async () => {
  const f = await fixture(), [keep, removed] = f.journals;
  const activity = await BrainActivityLedger.open(f.input, originalId);
  try {
    const selected = activity.unlearningInventory().records.find(row => row.id === removed!.id)!;
    await activity.applyUnlearning([selected], "irreversible-fixture", async () => {});
  } finally { activity.close(); }
  const original = await witness(f.source.activityLedgerPath);
  await stageMiniConnectedHostRekey(f.source, originalId, f.output, targetId);
  const cloned = await BrainActivityLedger.open(f.output, targetId);
  try {
    expect(cloned.appendJournals([removed!]).journalCount).toBe(1);
    expect([...cloned.journals()]).toEqual([keep]);
  } finally { cloned.close(); }
  expect(await witness(f.source.activityLedgerPath)).toEqual(original);
});

it("refuses committed conversation cleanup receipts that the stock clone cannot rebind", async () => {
  const f = await fixture(), conversation = await ConversationLedger.open(f.input, originalId);
  try {
    const plan = conversation.planCleanup("private-cleanup", [], "original-turn");
    const blocks = plan.blocks.map(block => ({ id: block.id, beforeTokens: 3, afterTokens: 1, removedTokens: 3 }));
    const prepared = conversation.finalizeCleanup(plan, { format: "omni-native-unlearning-token-count", version: 1,
      brainId: originalId, requestId: plan.tokenRequestId,
      inputSha256: sha(nativeCandidateArgumentsJson({ brainId: originalId, requestId: plan.tokenRequestId, blocks: plan.blocks })),
      tokenizerFingerprint: "a".repeat(64), parameterChecksumBefore: "b".repeat(64), parameterChecksumAfter: "b".repeat(64),
      blocks, removedTokens: blocks.length * 3, totalBeforeTokens: blocks.length * 3, totalAfterTokens: blocks.length,
      countingBasis: "sum-native-encode-removed-text-no-special-tokens", learningPerformed: false, contextRetained: false });
    conversation.commitCleanup(prepared, { revision: 1, selectionSha256: "c".repeat(64) });
    expect(conversation.cleanupReceipt("private-cleanup")?.brainId).toBe(originalId);
  } finally { conversation.close(); }
  const original = await Promise.all(Object.values(f.source).map(witness));
  await expect(stageMiniConnectedHostRekey(f.source, originalId, f.output, targetId)).rejects.toThrow(/cleanup|exclusion/i);
  expect(await readdir(f.root)).toEqual(["original-scope"]);
  expect(await Promise.all(Object.values(f.source).map(witness))).toEqual(original);
});

it.each(["wrong owner", "broken chain", "sidecar"])("rejects a %s original book before target publication", async reason => {
  const f = await fixture();
  if (reason === "sidecar") await writeFile(f.source.activityLedgerPath + "-wal", "fixture sidecar");
  else {
    const db = new DatabaseSync(sqliteFilename(f.source.conversationLedgerPath));
    try {
      if (reason === "wrong owner") db.prepare("UPDATE meta SET value='foreign' WHERE key='brainId'").run();
      if (reason === "broken chain") db.prepare("UPDATE entries SET payload_json='{}' WHERE sequence=1").run();
    } finally { db.close(); }
  }
  await expect(stageMiniConnectedHostRekey(f.source, originalId, f.output, targetId)).rejects.toThrow(/owner|integrity|sidecar/i);
  expect(await readdir(f.root)).toEqual(["original-scope"]);
});

it("leaves an existing private target untouched", async () => {
  const f = await fixture();
  await mkdir(f.output); await writeFile(join(f.output, "keep.txt"), "other owner data");
  await expect(stageMiniConnectedHostRekey(f.source, originalId, f.output, targetId)).rejects.toThrow(/already exists|new private/i);
  expect(await readdir(f.output)).toEqual(["keep.txt"]);
  expect(await readFile(join(f.output, "keep.txt"), "utf8")).toBe("other owner data");
});

it("does not publish when the source gains a valid new conversation row during staging", async () => {
  const f = await fixture();
  let admitted = 0;
  await expect(stageMiniConnectedHostRekey(f.source, originalId, f.output, targetId, { checkDisk: async () => {
    if (++admitted !== 2) return;
    const source = await ConversationLedger.open(f.input, originalId);
    try { source.append([{ kind: "message", value: { ...f.message, id: "later-row" } }]); } finally { source.close(); }
  } })).rejects.toThrow(/changed/i);
  expect(admitted).toBe(2);
  expect(await readdir(f.root)).toEqual(["original-scope"]);
});

it("rejects a hash-valid conversation action assigned to another original owner", async () => {
  const f = await fixture(), source = await ConversationLedger.open(f.input, originalId);
  try {
    source.append([{ kind: "action", value: { ...f.action, id: "foreign-action", brainId: "foreign-owner" } }]);
    expect(source.integrity().actionCount).toBe(2);
  } finally { source.close(); }
  await expect(stageMiniConnectedHostRekey(f.source, originalId, f.output, targetId)).rejects.toThrow(/wrong original owner/i);
  expect(await readdir(f.root)).toEqual(["original-scope"]);
});
