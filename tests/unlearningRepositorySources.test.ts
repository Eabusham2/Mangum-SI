import { afterEach, expect, it } from "vitest";
import { createHash } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { BrainRepository } from "../src/main/brainRepository";
import { ConversationLedger } from "../src/main/conversationLedger";
import { UnlearningSourceFenceStore } from "../src/main/unlearningSourceFenceStore";
import type { ActionEvent, BrainDocument, ChatMessage, ThoughtTrace } from "../src/shared/types";

const roots: string[] = [];
afterEach(async () => { await Promise.all(roots.splice(0).map(root => rm(root, { recursive: true, force: true }))); });
const message = (id: string, content: string, turnId = id): ChatMessage => ({ id, role: "human", content, turnId, createdAt: "2026-11-08T00:00:00Z" });
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-forget-ledger-contract-")); roots.push(root);
  const store = new UnlearningSourceFenceStore(join(root, "private", "fences"));
  // Real repository methods around actual temporary ledgers/policy; no model,
  // saved user brain, engine constructor or training path is involved.
  const repo = Object.create(BrainRepository.prototype) as BrainRepository;
  Object.assign(repo, { root, get: async () => ({ id: "brain" }) });
  repo.setUnlearningSourceFenceStore(store);
  return { root, repo, store, directory: join(root, "brain") };
}

it("keeps declined-cleanup UI history but excludes exact selected sources from model reads", async () => {
  const f = await fixture(), target = message("target", "selected private fact"), safe = message("safe", "unrelated retained text");
  const ledger = await ConversationLedger.open(f.directory, "brain");
  ledger.append([{ kind: "message", value: target }, { kind: "message", value: safe }]); ledger.close();
  const begun = await f.store.begin("brain", "operation");
  const committed = await f.store.commitSelection(begun, [{ store: "host-message", id: "message:target", logicalId: "message:target",
    turnId: target.turnId, sha256: ConversationLedger.payloadSha256(target), suppress: true }], {}, { chatConsent: "declined", unknownReplayState: "none" });
  await f.store.markHostClean(committed); await f.store.markNativeClean(committed);
  expect((await f.repo.conversationPage("brain")).entries.map(row => row.message?.content)).toEqual([target.content, safe.content]);
  expect((await f.repo.searchConversation("brain", "selected")).entries).toEqual([]);
  expect((await f.repo.recentConversationEvidence("brain")).map(row => row.message?.content)).toEqual([safe.content]);
});

it("does not backfill selected legacy copies or late derivatives from a blocked turn", async () => {
  const f = await fixture(), target = message("target", "stale private text", "old-turn"), safe = message("safe", "retained text");
  const begun = await f.store.begin("brain", "operation");
  const committed = await f.store.commitSelection(begun, [{ store: "host-message", id: "message:target", logicalId: "message:target",
    turnId: "old-turn", sha256: ConversationLedger.payloadSha256(target), suppress: true }], {}, { chatConsent: "accepted", unknownReplayState: "none" });
  await f.store.markHostClean(committed); await f.store.markNativeClean(committed);
  await (f.repo as unknown as { compactConversationDocument(brain: BrainDocument): Promise<BrainDocument> }).compactConversationDocument(
    { id: "brain", messages: [target, safe], traces: [], journal: [] } as unknown as BrainDocument);
  await f.repo.appendConversationActions("brain", [{ id: "late-action", brainId: "brain", chatTurnId: "old-turn", state: "complete",
    createdAt: target.createdAt, updatedAt: target.createdAt, action: { kind: "tool", source: "brain", toolId: "web.fetch", action: "fetch", arguments: { content: target.content } } }]);
  const page = await f.repo.conversationPage("brain");
  expect(page.entries).toHaveLength(1); expect(page.entries[0]?.message?.content).toBe(safe.content);
});

it("withholds uncertain exact sources from model reuse without deleting their visible records", async () => {
  const f = await fixture(), uncertain = message("uncertain", "mixed ambiguous passage");
  const ledger = await ConversationLedger.open(f.directory, "brain"); ledger.append([{ kind: "message", value: uncertain }]); ledger.close();
  const begun = await f.store.begin("brain", "operation");
  const committed = await f.store.commitSelection(begun, [{ store: "host-message", id: "message:uncertain", logicalId: "message:uncertain",
    sha256: ConversationLedger.payloadSha256(uncertain), suppress: true, eligibilityOnly: true }], {}, { chatConsent: "accepted", unknownReplayState: "none" });
  await f.store.markHostClean(committed); await f.store.markNativeClean(committed);
  expect((await f.repo.conversationPage("brain")).entries).toHaveLength(1);
  expect(await f.repo.recentConversationEvidence("brain")).toEqual([]);
});

it("keeps newly copied literal passages visible without returning them as model conversation evidence", async () => {
  const f = await fixture(), text = "marker blue 🪁", target = message("target", text, "old"), safe = message("safe", "marker from an unrelated note");
  const copy = message("renamed-copy", `A later message copied ${text} into a longer line.`, "new");
  const ledger = await ConversationLedger.open(f.directory, "brain");
  ledger.append([copy, safe].map(value => ({ kind: "message", value }))); ledger.close(); // Original row no longer exists after cleanup.
  const begun = await f.store.begin("brain", "operation");
  const committed = await f.store.commitSelection(begun, [{ store: "host-message", id: "message:target", logicalId: "message:target",
    turnId: target.turnId, sha256: ConversationLedger.payloadSha256(target),
    spans: [{ start: 0, end: [...text].length, textSha256: createHash("sha256").update(text).digest("hex") }] }],
    {}, { chatConsent: "accepted", unknownReplayState: "none" });
  await f.store.markHostClean(committed); await f.store.markNativeClean(committed);
  expect((await f.repo.conversationPage("brain")).entries.map(row => row.message?.id)).toEqual(["renamed-copy", "safe"]);
  expect((await f.repo.recentConversationEvidence("brain")).map(row => row.message?.id)).toEqual(["safe"]);
  expect((await f.repo.searchConversation("brain", "marker")).entries.map(row => row.message?.id)).toEqual(["safe"]);
});

it("does not admit identical excluded bytes as a new automatic evidence job", async () => {
  const f = await fixture(), digest = createHash("sha256").update("exact saved result").digest("hex");
  const begun = await f.store.begin("brain", "operation");
  const committed = await f.store.commitSelection(begun, [{ store: "host-evidence", id: "old-record", logicalId: "old-record",
    sha256: digest, suppress: true }], {}, { chatConsent: "accepted", unknownReplayState: "none" });
  await f.store.markHostClean(committed); await f.store.markNativeClean(committed);
  expect(await f.repo.automaticLearningSourceAllowed("brain", "host-evidence", "new-record", digest, "new-turn")).toBe(false);
  expect(await f.repo.automaticLearningSourceAllowed("brain", "host-evidence", "new-record", "b".repeat(64), "new-turn")).toBe(true);
});

it("withholds forgotten literals decoded from tool evidence and trace details without editing saved history", async () => {
  const f = await fixture();
  const literal = 'marker "quoted"\n🪁', createdAt = "2026-11-08T00:00:00Z";
  const tool = (id: string, output: unknown): ActionEvent => ({
    id, brainId: "brain", chatTurnId: id, state: "complete", createdAt, updatedAt: createdAt,
    action: { kind: "tool", source: "brain", toolId: "math", action: "calculate", arguments: { expression: "3+4" } },
    execution: { id: `receipt-${id}`, toolId: "math", action: "calculate", state: "complete", startedAt: createdAt, output }
  });
  const trace: ThoughtTrace = { id: "copied-trace", createdAt, input: "A different request", seed: 1, runtime: "adaptive-core",
    activatedConcepts: [], recalledIdeas: [], driveScores: { novelty: 0, coherence: 0, curiosity: 0 }, branches: 1,
    selectedBranch: 0, steps: [{ stage: "context", detail: `A trace copied ${literal} into its detail.` }], note: "Inert evidence" };
  const ledger = await ConversationLedger.open(f.directory, "brain");
  ledger.append([{ kind: "action", value: tool("copied-value", { results: [{ body: `Result says ${literal} here.` }] }) },
    { kind: "action", value: tool("copied-key", { rows: { [literal]: 7 } }) },
    { kind: "trace", value: trace },
    { kind: "action", value: tool("safe-result", { rows: ["unrelated marker", 7] }) }]); ledger.close();
  const started = await f.store.begin("brain", "operation");
  const committed = await f.store.commitSelection(started, [{ store: "host-message", id: "message:old", logicalId: "message:old",
    sha256: "a".repeat(64), spans: [{ start: 0, end: [...literal].length, textSha256: createHash("sha256").update(literal).digest("hex") }] }],
    {}, { chatConsent: "accepted", unknownReplayState: "none" });
  await f.store.markHostClean(committed); await f.store.markNativeClean(committed);
  expect((await f.repo.conversationPage("brain")).entries.map(row => row.action?.id)).toEqual(["copied-value", "copied-key", "safe-result"]);
  expect((await f.repo.recentConversationEvidence("brain")).map(row => row.action?.id ?? row.trace?.id)).toEqual(["safe-result"]);
});
