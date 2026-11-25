import { afterEach, expect, it } from "vitest";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { BrainRepository } from "../src/main/brainRepository";
import { ConversationLedger } from "../src/main/conversationLedger";
import { UnlearningSourceFenceStore } from "../src/main/unlearningSourceFenceStore";
import type { BrainDocument, ChatMessage } from "../src/shared/types";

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
