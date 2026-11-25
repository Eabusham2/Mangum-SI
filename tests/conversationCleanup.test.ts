import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ConversationLedger, ConversationCleanupConflict, type ConversationCleanupPlan, type ConversationCleanupTokenCount,
  type ConversationCleanupSource } from "../src/main/conversationLedger";
import { nativeCandidateArgumentsJson } from "../src/shared/nativeCandidateTool";
import { CHAT_CLEANED_PLACEHOLDER, type NativeUnlearningSourceSelection } from "../src/shared/unlearningSources";
import type { ActionEvent, ChatMessage } from "../src/shared/types";

const sha = (value: string) => createHash("sha256").update(value).digest("hex"), owned: Array<{ root: string; ledger: ConversationLedger }> = [];
afterEach(async () => { for (const fixture of owned.splice(0)) { fixture.ledger.close(); await rm(fixture.root, { recursive: true, force: true }); } });
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-chat-cleanup-component-")), directory = join(root, "owner"); await mkdir(directory);
  const ledger = await ConversationLedger.open(directory, "owner"); owned.push({ root, ledger }); return { root, directory, ledger };
}
function message(id: string, content: string, turnId: string, role: "human" | "brain" = "human"): ChatMessage {
  return { id, content, turnId, role, createdAt: "2026-11-09T00:00:00.000Z", attentionEpoch: 3, status: "complete" };
}
function action(id: string, turnId: string, updatedAt = "2026-11-09T00:00:00.000Z"): ActionEvent {
  return { id, brainId: "owner", chatTurnId: turnId, state: "running", createdAt: "2026-11-09T00:00:00.000Z", updatedAt,
    action: { kind: "evolve", source: "brain", toolId: "brain.weights", action: "unlearn", arguments: { target: "selected secret" } } };
}
function source(ledger: ConversationLedger, id: string): ConversationCleanupSource {
  const row = ledger.cleanupInventory().records.find(row => row.id === `message:${id}`); if (!row) throw new Error("Missing synthetic source"); return row;
}
function selected(row: ConversationCleanupSource, start: number, end: number): NativeUnlearningSourceSelection {
  const points = Array.from(row.text); return { store: row.store, id: row.id, logicalId: row.logicalId, sha256: row.sha256,
    spans: [{ start, end, textSha256: sha(points.slice(start, end).join("")) }] };
}
/** Deliberately synthetic token receipt: this suite verifies binding and
 * presentation accounting, not a running tokenizer or full brain. */
function counted(plan: ConversationCleanupPlan): ConversationCleanupTokenCount {
  const blocks = plan.blocks.map((block, index) => ({ id: block.id, beforeTokens: 7 + index, afterTokens: 2, removedTokens: 7 + index }));
  const total = blocks.reduce((sum, block) => sum + block.beforeTokens, 0);
  return { format: "omni-native-unlearning-token-count", version: 1, brainId: "owner", requestId: plan.tokenRequestId,
    inputSha256: sha(nativeCandidateArgumentsJson({ brainId: "owner", requestId: plan.tokenRequestId, blocks: plan.blocks })),
    tokenizerFingerprint: "a".repeat(64), parameterChecksumBefore: "b".repeat(64), parameterChecksumAfter: "b".repeat(64), blocks,
    removedTokens: total, totalBeforeTokens: total, totalAfterTokens: blocks.length * 2,
    countingBasis: "sum-native-encode-removed-text-no-special-tokens", learningPerformed: false, contextRetained: false };
}
const fence = { revision: 2, selectionSha256: "c".repeat(64) };

it("returns the current matched search page and head without scanning for unrelated totals", async () => {
  const { directory, ledger } = await fixture();
  expect(ledger.search("needle")).toMatchObject({ entries: [], totalEntries: 0, headSequence: 0, headSha256: "0".repeat(64) });
  ledger.append([{ kind: "message", value: message("visible", "NeEdLe one 🧠", "search-turn") },
    { kind: "message", value: { ...message("pending", "needle pending", "pending-turn"),
      deliveryReceipt: { schemaVersion: 1, presentationOnly: true, turnId: "pending-turn", state: "queued",
        updatedAt: "2026-11-09T00:00:00.000Z" } } }]);
  const writer = await ConversationLedger.open(directory, "owner");
  try {
    const newest = writer.append([{ kind: "message", value: message("newer", "needle two", "newer-turn") }]);
    const probe = vi.spyOn(ledger, "summary").mockImplementation(() => { throw new Error("Search only needs the ledger head"); });
    try {
      const found = ledger.search("needle", undefined, 1, false);
      expect(found).toMatchObject({ totalEntries: 2, hasOlder: true, headSequence: newest.headSequence, headSha256: newest.headSha256 });
      expect(found.entries.map(entry => entry.message?.id)).toEqual(["newer"]);
      const older = ledger.search("needle", found.nextBeforeSequence, 4, false);
      expect(older).toMatchObject({ totalEntries: 2, hasOlder: false, headSequence: newest.headSequence, headSha256: newest.headSha256 });
      expect(older.entries.map(entry => entry.message?.id)).toEqual(["visible"]);
      expect(ledger.search("needle").entries.map(entry => entry.message?.id)).toEqual(["visible", "pending", "newer"]);
      expect(probe).not.toHaveBeenCalled();
    } finally { probe.mockRestore(); }
  } finally { writer.close(); }
});

it("pages exact cleanup sources with a live head and no ledger-wide counts", async () => {
  const { directory, ledger } = await fixture();
  const content = "verified 🧠 prefix\ud800 and tail";
  ledger.appendRows([
    { kind: "message", value: message("earlier", content, "older-turn") },
    { kind: "message", value: { ...message("pending", "pending draft", "pending-turn"),
      deliveryReceipt: { schemaVersion: 1, presentationOnly: true, turnId: "pending-turn", state: "queued",
        updatedAt: "2026-11-09T00:00:00.000Z" } } }
  ]);
  const summary = vi.spyOn(ledger, "summary").mockImplementation(() => { throw new Error("Inventory only needs the ledger head"); });
  const newest = await ConversationLedger.open(directory, "owner");
  try {
    const previous = ledger.cleanupInventory(undefined, 1);
    expect(previous.records).toMatchObject([{ id: "message:pending", pendingDelivery: true, sequence: 2 }]);
    expect(previous.nextBeforeSequence).toBe(2);
    const latest = newest.append([{ kind: "action", value: action("after-read", "unrelated-turn") }]);
    const liveHead = { headSequence: latest.headSequence, headSha256: latest.headSha256 };
    const older = ledger.cleanupInventory(previous.nextBeforeSequence, 1);
    expect(older).toEqual({ head: liveHead, records: [
      { store: "host-message", id: "message:earlier", logicalId: "message:earlier",
        sha256: ConversationLedger.payloadSha256(message("earlier", content, "older-turn")), text: content, sequence: 1,
        mode: "spans", messageId: "earlier", turnId: "older-turn" }
    ], nextBeforeSequence: 1 });
    expect(ledger.cleanupInventory(older.nextBeforeSequence)).toEqual({ head: liveHead, records: [] });
    const edited = new DatabaseSync(ledger.path);
    try {
      edited.prepare("UPDATE entries SET payload_json=? WHERE sequence=?").run('{"content":"changed"}', 1);
      expect(() => ledger.cleanupInventory(2, 1)).toThrow("Conversation ledger row checksum failed.");
    } finally { edited.close(); }
    expect(summary).not.toHaveBeenCalled();
  } finally { newest.close(); summary.mockRestore(); }
});

describe("authorized chat-span and inclusive operation-suffix cleanup", () => {
  it("keeps unrelated mixed-message text, removes the actual request suffix once, and shows exact counted marker ranges", async () => {
    const f = await fixture(), mixed = message("mixed", `public 😀selected secret tail ${CHAT_CLEANED_PLACEHOLDER} literal`, "old-turn");
    mixed.taskAttachmentIds = ["original-file-not-deleted"];
    f.ledger.append([{ kind: "message", value: mixed }, { kind: "message", value: message("keep", "unrelated earlier content", "keep-turn") },
      { kind: "message", value: message("request", "unlearn selected secret", "actual-request") },
      { kind: "message", value: message("operation", "Private operation confirmation selected secret", "actual-request", "brain") },
      { kind: "action", value: action("live-unlearning-action", "actual-request") },
      { kind: "message", value: message("confirmation", "yes", "confirmation-turn") }]);
    const original = source(f.ledger, "mixed"), start = Array.from(original.text).join("").indexOf("selected secret") - 1;
    const plan = f.ledger.planCleanup("cleanup-operation", [selected(original, start, start + Array.from("selected secret").length)],
      "actual-request", ["action:live-unlearning-action"]);
    expect(plan.blocks).toHaveLength(2); expect(plan.blocks[1]!.beforeText).toBe("unlearn selected secret\nPrivate operation confirmation selected secret\nyes");
    const tokenCount = counted(plan), prepared = f.ledger.finalizeCleanup(plan, tokenCount), receipt = f.ledger.commitCleanup(prepared, fence);
    expect(receipt).toMatchObject({ committed: true, replacedBlocks: 2, removedTokens: 15, removedMessages: 3 });
    const messages = f.ledger.page().entries.flatMap(entry => entry.message ? [entry.message] : []);
    expect(messages.map(row => row.content)).toEqual([`public 😀${CHAT_CLEANED_PLACEHOLDER} tail ${CHAT_CLEANED_PLACEHOLDER} literal`,
      "unrelated earlier content", CHAT_CLEANED_PLACEHOLDER]);
    expect(messages[0]!.chatCleanup?.blocks).toMatchObject([{ start, end: start + CHAT_CLEANED_PLACEHOLDER.length, removedTokens: 7, kind: "span" }]);
    expect(messages[0]!.chatCleanup?.blocks).toHaveLength(1); // Kept literal is not a regex-discovered cleanup marker.
    expect(messages[2]!.chatCleanup?.blocks).toMatchObject([{ start: 0, end: CHAT_CLEANED_PLACEHOLDER.length, removedTokens: 8, kind: "suffix" }]);
    expect(messages[2]!.taskAttachmentIds).toBeUndefined(); expect(messages[2]!.inputReceipt).toBeUndefined();
    expect(prepared.selected.find(row => row.id === "message:mixed")?.replacementSha256).toMatch(/^[a-f0-9]{64}$/);
    expect(() => f.ledger.integrity()).not.toThrow();
    expect((await readFile(f.ledger.path)).toString("utf8")).not.toContain("selected secret");
  });

  it("merges adjacent selected spans and consecutive full removed messages into one marker per contiguous block", async () => {
    const f = await fixture();
    f.ledger.append([{ kind: "message", value: message("one", "first matching source", "one-turn") },
      { kind: "message", value: message("two", "second matching source", "two-turn") },
      { kind: "message", value: message("mixed", "start ABCD end", "mixed-turn") },
      { kind: "message", value: message("request", "forget matching source", "actual-request") }]);
    const one = source(f.ledger, "one"), two = source(f.ledger, "two"), mixed = source(f.ledger, "mixed");
    const edits = [selected(one, 0, one.text.length), selected(two, 0, two.text.length),
      { ...selected(mixed, 6, 8), spans: [...selected(mixed, 6, 8).spans!, ...selected(mixed, 8, 10).spans!] }];
    const plan = f.ledger.planCleanup("cleanup-contiguous", edits, "actual-request");
    expect(plan.blocks.map(block => block.beforeText)).toEqual(["first matching source\nsecond matching source", "ABCD", "forget matching source"]);
    const prepared = f.ledger.finalizeCleanup(plan, counted(plan)); f.ledger.commitCleanup(prepared, fence);
    expect(f.ledger.page().entries.map(row => row.message?.content)).toEqual([CHAT_CLEANED_PLACEHOLDER, `start ${CHAT_CLEANED_PLACEHOLDER} end`, CHAT_CLEANED_PLACEHOLDER]);
  });

  it("fails CAS without deleting anything when progress changes the cleanup cutoff, then safely recaptures it", async () => {
    const f = await fixture(); f.ledger.append([{ kind: "message", value: message("request", "unlearn selected secret", "actual-request") }]);
    const first = f.ledger.planCleanup("cleanup-cas", [], "actual-request"), prepared = f.ledger.finalizeCleanup(first, counted(first));
    f.ledger.append([{ kind: "action", value: action("late-progress", "actual-request") }]);
    expect(() => f.ledger.commitCleanup(prepared, fence)).toThrow(ConversationCleanupConflict);
    expect(f.ledger.page().entries[0]!.message?.content).toBe("unlearn selected secret");
    const next = f.ledger.planCleanup("cleanup-cas", [], "actual-request"), nextPrepared = f.ledger.finalizeCleanup(next, counted(next));
    f.ledger.commitCleanup(nextPrepared, fence);
    expect(f.ledger.page().entries).toHaveLength(1); expect(f.ledger.page().entries[0]!.message?.content).toBe(CHAT_CLEANED_PLACEHOLDER);
  });

  it("blocks stale legacy rows, changed action versions and late operation rows without blocking later unrelated chat", async () => {
    const f = await fixture(), original = message("request", "unlearn selected secret", "actual-request"), oldAction = action("original-action", "actual-request");
    f.ledger.append([{ kind: "message", value: original }, { kind: "action", value: oldAction }]);
    const plan = f.ledger.planCleanup("cleanup-fence", [], "actual-request", ["action:future-original-action"]);
    f.ledger.commitCleanup(f.ledger.finalizeCleanup(plan, counted(plan)), fence);
    f.ledger.backfill([original], []); f.ledger.append([{ kind: "action", value: { ...oldAction, updatedAt: "2026-11-09T00:01:00.000Z" } },
      { kind: "message", value: message("late-copy", "selected secret", "actual-request", "brain") },
      { kind: "action", value: action("future-original-action", "another-operation-turn") }]);
    expect(f.ledger.page().entries).toHaveLength(1);
    f.ledger.append([{ kind: "message", value: message("new-chat", "later unrelated chat", "new-turn") }]);
    expect(f.ledger.page().entries.map(row => row.message?.content)).toEqual([CHAT_CLEANED_PLACEHOLDER, "later unrelated chat"]);
  });

  it("never accepts a model-guessed anchor, changed source/hash/span, forged plan or fake count binding", async () => {
    const f = await fixture(); f.ledger.append([{ kind: "message", value: message("earlier", "public 😀secret tail", "old") },
      { kind: "message", value: message("request", "unlearn secret", "actual-request") }]);
    const earlier = source(f.ledger, "earlier"), edit = selected(earlier, 8, 14);
    expect(() => f.ledger.planCleanup("bad-anchor", [], "model-guessed-turn")).toThrow("unique committed");
    expect(() => f.ledger.planCleanup("bad-source", [{ ...edit, sha256: "d".repeat(64) }], "actual-request")).toThrow(ConversationCleanupConflict);
    expect(() => f.ledger.planCleanup("bad-span", [{ ...edit, spans: [{ ...edit.spans![0]!, textSha256: "d".repeat(64) }] }], "actual-request")).toThrow(ConversationCleanupConflict);
    const plan = f.ledger.planCleanup("valid-plan", [edit], "actual-request"), count = counted(plan);
    expect(() => f.ledger.finalizeCleanup({ ...plan }, count)).toThrow("exact unchanged-parameter");
    expect(() => f.ledger.finalizeCleanup(plan, { ...count, inputSha256: "d".repeat(64) })).toThrow("exact unchanged-parameter");
    expect(() => f.ledger.finalizeCleanup(plan, { ...count, requestId: "wrong-request" })).toThrow("exact unchanged-parameter");
    expect(() => f.ledger.finalizeCleanup(plan, { ...count, parameterChecksumAfter: "d".repeat(64) })).toThrow("exact unchanged-parameter");
    expect(f.ledger.page().entries.map(row => row.message?.content)).toEqual(["public 😀secret tail", "unlearn secret"]);
  });

  it("requires the exact canonical human request, not a delivery-only row, and keeps another brain untouched", async () => {
    const f = await fixture();
    const request = message("delivery-only", "unlearn secret", "actual-request");
    request.deliveryReceipt = { presentationOnly: true } as ChatMessage["deliveryReceipt"];
    f.ledger.append([{ kind: "message", value: request }]);
    expect(() => f.ledger.planCleanup("delivery-not-anchor", [], "actual-request")).toThrow("unique committed");
    const secondDirectory = join(f.root, "other"); await mkdir(secondDirectory); const second = await ConversationLedger.open(secondDirectory, "other");
    try {
      second.append([{ kind: "message", value: message("other-source", "selected secret belongs to another brain", "other-turn") }]);
      expect(second.page().entries[0]!.message?.content).toBe("selected secret belongs to another brain");
    } finally { second.close(); }
  });

  it("counts canonical human content once while deleting every hidden delivery revision of the same actual request", async () => {
    const f = await fixture(), pending = message("delivery-pending", "unlearn selected secret", "actual-request"),
      stopped = message("delivery-stopped", "unlearn selected secret", "actual-request");
    pending.deliveryReceipt = { schemaVersion: 1, presentationOnly: true, turnId: "actual-request", state: "pending", updatedAt: pending.createdAt };
    stopped.deliveryReceipt = { schemaVersion: 1, presentationOnly: true, turnId: "actual-request", state: "stopped", updatedAt: "2026-11-09T00:00:01.000Z" };
    f.ledger.append([{ kind: "message", value: pending }, { kind: "message", value: message("unrelated-before", "previous unrelated reply", "older-turn", "brain") },
      { kind: "message", value: message("canonical-human", "unlearn selected secret", "actual-request") },
      { kind: "message", value: stopped }, { kind: "message", value: message("reply", "Clean chat too?", "actual-request", "brain") }]);
    const plan = f.ledger.planCleanup("cleanup-duplicate-receipts", [], "actual-request");
    expect(plan.blocks.map(block => block.beforeText)).toEqual(["unlearn selected secret\nClean chat too?"]);
    const receipt = f.ledger.commitCleanup(f.ledger.finalizeCleanup(plan, counted(plan)), fence);
    expect(receipt.removedTokens).toBe(7); expect(receipt.replacedBlocks).toBe(1);
    expect(f.ledger.page().entries.map(row => row.message?.content)).toEqual(["previous unrelated reply", CHAT_CLEANED_PLACEHOLDER]);
    expect((await readFile(f.ledger.path)).toString("utf8")).not.toContain("selected secret");
  });

  it("redacts a canonical mixed message once and removes its hidden raw copy without inventing a second visible human", async () => {
    const f = await fixture(), delivery = message("old-delivery", "public secret tail", "old-turn");
    delivery.deliveryReceipt = { schemaVersion: 1, presentationOnly: true, turnId: "old-turn", state: "pending", updatedAt: delivery.createdAt };
    f.ledger.append([{ kind: "message", value: delivery }, { kind: "message", value: message("canonical-mixed", "public secret tail", "old-turn") },
      { kind: "message", value: message("request", "unlearn secret", "actual-request") }]);
    const canonical = source(f.ledger, "canonical-mixed"), plan = f.ledger.planCleanup("cleanup-hidden-mixed", [selected(canonical, 7, 13)], "actual-request");
    expect(plan.blocks.map(block => block.beforeText)).toEqual(["secret", "unlearn secret"]);
    f.ledger.commitCleanup(f.ledger.finalizeCleanup(plan, counted(plan)), fence);
    expect(f.ledger.page().entries.map(row => row.message?.content)).toEqual([`public ${CHAT_CLEANED_PLACEHOLDER} tail`, CHAT_CLEANED_PLACEHOLDER]);
  });

  it("preserves an already queued unrelated unadmitted draft and its attachments outside the counted cleanup suffix", async () => {
    const f = await fixture(), queued = message("queued-later", "unrelated future draft", "future-turn");
    queued.taskAttachmentIds = ["future-file-handle"];
    queued.deliveryReceipt = { schemaVersion: 1, presentationOnly: true, turnId: "future-turn", state: "queued", updatedAt: queued.createdAt,
      attachmentIds: ["future-file-handle"] };
    f.ledger.append([{ kind: "message", value: message("request", "unlearn secret", "actual-request") },
      { kind: "message", value: queued }, { kind: "message", value: message("operation", "Clean chat too?", "actual-request", "brain") }]);
    const plan = f.ledger.planCleanup("cleanup-preserve-future", [], "actual-request");
    expect(plan.blocks[0]!.beforeText).toBe("unlearn secret\nClean chat too?");
    f.ledger.commitCleanup(f.ledger.finalizeCleanup(plan, counted(plan)), fence);
    const rows = f.ledger.page().entries.flatMap(row => row.message ? [row.message] : []);
    expect(rows).toHaveLength(2); expect(rows[0]!.content).toBe(CHAT_CLEANED_PLACEHOLDER); expect(rows[1]).toEqual(queued);
    expect(f.ledger.cleanupInventory().records.find(row => row.id === "message:queued-later")?.pendingDelivery).toBe(true);
  });
});
