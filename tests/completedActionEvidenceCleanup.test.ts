import { createHash, randomUUID } from "node:crypto";
import { mkdtemp, mkdir, readFile, lstat, readdir, rm, writeFile, link, symlink, unlink } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { afterEach, describe, expect, it, vi } from "vitest";
import { CompletedActionEvidenceStore, actionEvidenceFileHash, savedActionEvidenceFiles, rekeyActionEvidenceJobs,
  validateCleanedActionEvidenceTombstone } from "../src/main/completedActionEvidence";
import type { ActionEvent } from "../src/shared/types";

const roots: string[] = [], time = "2026-11-08T10:00:00Z", secret = "fictional violet lantern";
afterEach(async () => { await Promise.all(roots.splice(0).map(path => rm(path, { recursive: true, force: true }))); });
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-evidence-cleanup-components-")); roots.push(root);
  const engine = join(root, "brain", "engine"); await mkdir(engine, { recursive: true });
  const admit = vi.fn(async (_bytes: number, _directory: string, _writing?: boolean) => undefined);
  const store = new CompletedActionEvidenceStore(engine, "brain", admit);
  return { root, engine, store, admit };
}
function event(output: unknown = secret): ActionEvent {
  return { id: randomUUID(), brainId: "brain", neuralActionId: randomUUID().replaceAll("-", ""), state: "complete", createdAt: time, updatedAt: time,
    action: { kind: "tool", source: "brain", toolId: "web.fetch", action: "fetch", arguments: { url: "https://example.org/" + secret } },
    execution: { id: randomUUID(), toolId: "web.fetch", action: "fetch", state: "complete", dispatchStarted: true, startedAt: time, finishedAt: time, output } };
}
const current = async (): Promise<void> => undefined;
const tombstonePath = (engine: string, id: string): string => join(engine, "action-result-learning", "tombstones", id + ".json");

describe("selective completed-evidence cleanup (synthetic files and metadata only)", () => {
  it("pages complete actual UTF-8 payloads, exact stored hashes and source identities without truncation", async () => {
    const f = await fixture(), first = event({ body: "🧠actual".repeat(20_000) + "END" }), second = event("unrelated");
    const jobs = [await f.store.stage(first, first.execution!.output, undefined, "turn-one"), await f.store.stage(second, second.execution!.output, undefined, "turn-two")];
    const page = await f.store.unlearningInventory(undefined, 1);
    expect(page.records).toHaveLength(1); expect(page.nextAfterId).toBe(page.records[0]!.id);
    const next = await f.store.unlearningInventory(page.nextAfterId, 1);
    expect(next.records).toHaveLength(1); expect(next.nextAfterId).toBeUndefined();
    const records = [...page.records, ...next.records];
    expect(records.map(row => row.id)).toEqual(jobs.map(job => job.evidenceId).sort());
    for (const row of records) {
      const body = JSON.parse(row.text), bytes = await readFile(f.store.evidencePath(row.id));
      expect(row.text).toBe(bytes.toString("utf8"));
      expect(row.sha256).toBe(createHash("sha256").update(bytes).digest("hex"));
      expect(row.logicalId).toBe(row.id); expect(row.turnId).toBe(body.chatTurnId); expect(row.actionEventId).toBe(body.actionEventId);
    }
    expect(records.some(row => row.text.includes("END"))).toBe(true);
  });

  it("checks the whole selected batch before deleting any body when one exact CAS hash changed", async () => {
    const f = await fixture(), a = event(), b = event("second");
    const one = await f.store.stage(a, a.execution!.output), two = await f.store.stage(b, b.execution!.output);
    await expect(f.store.applyUnlearning([{ id: one.evidenceId, sha256: one.evidenceSha256 },
      { id: two.evidenceId, sha256: "f".repeat(64) }], "cleanup-one", current)).rejects.toThrow(/CAS hash changed/);
    expect(await actionEvidenceFileHash(f.store.evidencePath(one.evidenceId))).toBe(one.evidenceSha256);
    expect(await actionEvidenceFileHash(f.store.evidencePath(two.evidenceId))).toBe(two.evidenceSha256);
    await expect(lstat(tombstonePath(f.engine, one.evidenceId))).rejects.toMatchObject({ code: "ENOENT" });
  });

  it("deletes only selected raw body/route queues, retaining IDs/hashes and protecting originals, sibling links and unrelated outcomes", async () => {
    const f = await fixture(), a = event(), b = event("unrelated");
    const one = await f.store.stage(a, a.execution!.output, { eventId: a.id, utterance: secret, toolId: "web.fetch", action: "fetch", arguments: a.action.arguments }, "old-turn");
    const two = await f.store.stage(b, b.execution!.output, undefined, "other-turn");
    const original = join(f.root, "original-source.txt"), sibling = join(f.root, "sibling-copy.jsonl");
    await writeFile(original, secret); await link(f.store.evidencePath(one.evidenceId), sibling);
    const originalBody = await readFile(sibling);
    expect(await f.store.applyUnlearning([{ id: one.evidenceId, sha256: one.evidenceSha256 }], "cleanup-one", current))
      .toEqual({ removedEvidence: 1, removedJobs: 1, tombstonedEffects: 1, committed: true });
    await expect(lstat(f.store.evidencePath(one.evidenceId))).rejects.toMatchObject({ code: "ENOENT" });
    await expect(lstat(f.store.jobPath(one.evidenceId))).rejects.toMatchObject({ code: "ENOENT" });
    const raw = await readFile(tombstonePath(f.engine, one.evidenceId), "utf8");
    expect(raw).not.toContain(secret); expect(raw).not.toContain('"arguments"'); expect(raw).not.toContain('"output"'); expect(raw).not.toContain('"route"');
    expect(validateCleanedActionEvidenceTombstone(JSON.parse(raw), "brain")).toMatchObject({ evidenceId: one.evidenceId, executionId: one.executionId, chatTurnId: "old-turn" });
    expect(await readFile(original, "utf8")).toBe(secret); expect(await readFile(sibling)).toEqual(originalBody);
    expect(await actionEvidenceFileHash(f.store.evidencePath(two.evidenceId))).toBe(two.evidenceSha256);
    expect((await f.store.pending()).map(job => job.evidenceId)).toEqual([two.evidenceId]); expect(await f.store.pendingCount()).toBe(1);
  });

  it("refuses replay of cleaned performed effects across cached lookup and process restart, including changed operands", async () => {
    const f = await fixture(), action = event(), job = await f.store.stage(action, action.execution!.output, undefined, "old-turn");
    const invocation = { brainId: "brain", toolId: "web.fetch", action: "fetch", arguments: action.action.arguments };
    const owner = { turnId: "old-turn", neuralActionId: action.neuralActionId! };
    expect((await f.store.recoverNativeEffect(invocation, owner))?.output).toBe(secret); // Derived cache already exists.
    await f.store.applyUnlearning([{ id: job.evidenceId, sha256: job.evidenceSha256 }], "cleanup-one", current);
    await expect(f.store.recoverNativeEffect(invocation, owner)).rejects.toThrow(/already performed.*will not be repeated/);
    const restarted = new CompletedActionEvidenceStore(f.engine, "brain", f.admit);
    await expect(restarted.recoverNativeEffect(invocation, owner)).rejects.toThrow(/already performed/);
    await expect(restarted.recoverNativeEffect({ ...invocation, arguments: { url: "https://changed.example" } }, owner)).rejects.toThrow(/changed its operands/);
    expect(await restarted.recoverNativeEffect(invocation, { ...owner, turnId: "other-turn" })).toBeUndefined();
  });

  it("blocks stale staging, saving, orphan recovery and publication reads without reconstructing removed output", async () => {
    const f = await fixture(), action = event(), job = await f.store.stage(action, action.execution!.output, undefined, "old-turn");
    const bytes = await readFile(f.store.evidencePath(job.evidenceId));
    await f.store.applyUnlearning([{ id: job.evidenceId, sha256: job.evidenceSha256 }], "cleanup-one", current);
    await expect(f.store.stage(action, action.execution!.output, undefined, "old-turn")).rejects.toThrow(/cleaned by user request/);
    await expect(f.store.stageTool({ brainId: "brain", toolId: "web.fetch", action: "fetch", arguments: action.action.arguments }, action.execution!, "old-turn")).rejects.toThrow(/cleaned by user request/);
    await expect(f.store.save(job)).rejects.toThrow(/cleaned by user request/);
    await expect(f.store.nativePublicationSource(job.evidenceId)).rejects.toThrow();
    expect(await f.store.read(job.evidenceId)).toBeUndefined(); expect(await f.store.pending()).toEqual([]);
    // Simulate an interrupted old writer restoring bytes after a tombstone.
    await writeFile(f.store.evidencePath(job.evidenceId), bytes); await writeFile(f.store.jobPath(job.evidenceId), JSON.stringify(job));
    expect(await f.store.read(job.evidenceId)).toBeUndefined(); expect(await f.store.pending()).toEqual([]);
    await expect(f.store.unlearningInventory()).rejects.toThrow(/still has raw bytes/);
    await expect(savedActionEvidenceFiles(f.engine)).rejects.toThrow(/cannot retain or restore/);
    expect(await f.store.applyUnlearning([{ id: job.evidenceId, sha256: job.evidenceSha256 }], "cleanup-one", current))
      .toEqual({ removedEvidence: 1, removedJobs: 1, tombstonedEffects: 1, committed: true });
    expect(await f.store.pendingCount()).toBe(0);
  });

  it("is idempotent without pretending already-deleted bodies were removed again", async () => {
    const f = await fixture(), action = event(), job = await f.store.stage(action, action.execution!.output);
    const selection = [{ id: job.evidenceId, sha256: job.evidenceSha256 }];
    await f.store.applyUnlearning(selection, "cleanup-one", current);
    expect(await f.store.applyUnlearning(selection, "cleanup-one", current)).toEqual({ removedEvidence: 0, removedJobs: 0, tombstonedEffects: 1, committed: true });
    await expect(f.store.applyUnlearning([{ ...selection[0]!, sha256: "f".repeat(64) }], "cleanup-one", current)).rejects.toThrow(/changed its exact hash/);
  });

  it("does not delete before current authority and leaves a crash/revocation-safe no-replay tombstone before unlinking", async () => {
    const f = await fixture(), action = event(), job = await f.store.stage(action, action.execution!.output);
    const selection = [{ id: job.evidenceId, sha256: job.evidenceSha256 }];
    await expect(f.store.applyUnlearning(selection, "cleanup-one", async () => { throw new Error("revoked before cleanup"); })).rejects.toThrow("revoked before cleanup");
    await expect(lstat(tombstonePath(f.engine, job.evidenceId))).rejects.toMatchObject({ code: "ENOENT" });
    const revokeAfterTombstone = async (): Promise<void> => {
      const present = await lstat(tombstonePath(f.engine, job.evidenceId)).catch(() => undefined);
      if (present) throw new Error("revoked after durable tombstone");
    };
    await expect(f.store.applyUnlearning(selection, "cleanup-one", revokeAfterTombstone)).rejects.toThrow("revoked after durable tombstone");
    expect(await actionEvidenceFileHash(f.store.evidencePath(job.evidenceId))).toBe(job.evidenceSha256);
    expect(await f.store.pending()).toEqual([]); // No old replay while exact physical cleanup remains incomplete.
    expect((await f.store.applyUnlearning(selection, "cleanup-one", current)).removedEvidence).toBe(1);
  });

  it("preserves a symlink target and refuses unsafe aliases rather than following guessed paths", async () => {
    const f = await fixture(), action = event(), job = await f.store.stage(action, action.execution!.output);
    const protectedFile = join(f.root, "protected-source.jsonl"), raw = await readFile(f.store.evidencePath(job.evidenceId));
    await writeFile(protectedFile, raw); await unlink(f.store.evidencePath(job.evidenceId)); await symlink(protectedFile, f.store.evidencePath(job.evidenceId));
    await expect(f.store.unlearningInventory()).rejects.toThrow(/unsafe/);
    await expect(f.store.applyUnlearning([{ id: job.evidenceId, sha256: job.evidenceSha256 }], "cleanup-one", current)).rejects.toThrow();
    await expect(f.store.applyUnlearning([{ id: "../protected-source", sha256: job.evidenceSha256 }], "cleanup-one", current)).rejects.toThrow(/Invalid exact/);
    expect(await readFile(protectedFile)).toEqual(raw); expect((await lstat(f.store.evidencePath(job.evidenceId))).isSymbolicLink()).toBe(true);
  });

  it("keeps tombstones portable and rekeys a copied queue without modifying the original shared inode", async () => {
    const f = await fixture(), action = event(), job = await f.store.stage(action, action.execution!.output, undefined, "old-turn");
    await f.store.applyUnlearning([{ id: job.evidenceId, sha256: job.evidenceSha256 }], "cleanup-one", current);
    const files = await savedActionEvidenceFiles(f.engine);
    expect([...files.keys()]).toEqual([`tombstones/${job.evidenceId}.json`]);
    const fork = join(f.root, "fork", "engine"); await mkdir(join(fork, "action-result-learning", "tombstones"), { recursive: true });
    await link(tombstonePath(f.engine, job.evidenceId), tombstonePath(fork, job.evidenceId));
    await rekeyActionEvidenceJobs(fork, "fork");
    expect(JSON.parse(await readFile(tombstonePath(f.engine, job.evidenceId), "utf8")).brainId).toBe("brain");
    expect(JSON.parse(await readFile(tombstonePath(fork, job.evidenceId), "utf8")).brainId).toBe("fork");
    const copied = new CompletedActionEvidenceStore(fork, "fork", f.admit);
    await expect(copied.recoverNativeEffect({ brainId: "fork", toolId: "web.fetch", action: "fetch", arguments: action.action.arguments },
      { turnId: "old-turn", neuralActionId: action.neuralActionId! })).rejects.toThrow(/already performed/);
  });

  it("does not invent raw source data for a tombstone and rejects leaked raw fields or wrong-owner manifests", async () => {
    const f = await fixture(), action = event(), job = await f.store.stage(action, action.execution!.output);
    await f.store.applyUnlearning([{ id: job.evidenceId, sha256: job.evidenceSha256 }], "cleanup-one", current);
    const path = tombstonePath(f.engine, job.evidenceId), row = JSON.parse(await readFile(path, "utf8"));
    await writeFile(path, JSON.stringify({ ...row, arguments: { private: secret } }));
    await expect(f.store.read(job.evidenceId)).rejects.toThrow(/Invalid cleaned/);
    await writeFile(path, JSON.stringify({ ...row, brainId: "other-brain" }));
    await expect(f.store.read(job.evidenceId)).rejects.toThrow(/Invalid cleaned/);
  });

  it("cleans an explicitly remapped merged learning record without rewriting its immutable captured attribution", async () => {
    const f = await fixture(), action = event(), original = await f.store.stage(action, action.execution!.output, undefined, "old-turn");
    const localId = createHash("sha256").update("remapped-merged-record").digest("hex"), bytes = await readFile(f.store.evidencePath(original.evidenceId));
    await writeFile(f.store.evidencePath(localId), bytes);
    await f.store.save({ ...original, evidenceId: localId, provenance: { ...original.provenance,
      mergeSource: { parentId: "original-parent", evidenceId: original.evidenceId, capturedEvidenceId: original.evidenceId, evidenceSha256: original.evidenceSha256 } } });
    const inventory = await f.store.unlearningInventory();
    expect(inventory.records.find(row => row.id === localId)?.sha256).toBe(original.evidenceSha256);
    await f.store.applyUnlearning([{ id: localId, sha256: original.evidenceSha256 }], "cleanup-one", current);
    const cleaned = JSON.parse(await readFile(tombstonePath(f.engine, localId), "utf8"));
    expect(cleaned).toMatchObject({ evidenceId: localId, capturedEvidenceId: original.evidenceId, originBrainId: "brain" });
    expect(await readFile(f.store.evidencePath(original.evidenceId))).toEqual(bytes);
  });

  it("does not create operational folders for an empty exact selection", async () => {
    const f = await fixture();
    expect(await f.store.applyUnlearning([], "cleanup-one", current)).toEqual({ removedEvidence: 0, removedJobs: 0, tombstonedEffects: 0, committed: true });
    expect(await readdir(f.engine)).toEqual([]);
  });

  it("waits for an existing native publication obligation to retire before deleting its source", async () => {
    const f = await fixture(), action = event();
    action.action.toolId = "modality.imagine"; action.action.action = "generate";
    action.execution!.toolId = "modality.imagine"; action.execution!.action = "generate";
    const job = await f.store.stage(action, action.execution!.output, undefined, "old-turn"), artifact = "c".repeat(64);
    job.nativeImagination = { format: "omni-main-native-imagination-publication", version: 1, state: "pending", attempts: 0, updatedAt: time,
      delivery: { format: "omni-ultra-inherited-imagination-delivery", version: 1, brainId: "brain", inheritedExecutionId: "b".repeat(64),
        turnId: "old-turn", rootActionId: action.neuralActionId!, sourceBrainId: "original-parent", sourceTurnId: "source-turn",
        sourceActionId: "d".repeat(32), intentSha256: "e".repeat(64), artifactSha256: artifact, resultSha256: "f".repeat(64),
        authorizationExecutionId: action.execution!.id, jobId: randomUUID(), artifactPath: `artifacts/${artifact}.png`, artifactBytes: 8 } };
    await f.store.save(job);
    const selection = [{ id: job.evidenceId, sha256: job.evidenceSha256 }];
    await expect(f.store.applyUnlearning(selection, "cleanup-one", current)).rejects.toThrow(/Retire the existing native publication/);
    expect(await actionEvidenceFileHash(f.store.evidencePath(job.evidenceId))).toBe(job.evidenceSha256);
    await expect(lstat(tombstonePath(f.engine, job.evidenceId))).rejects.toMatchObject({ code: "ENOENT" });
    job.nativeImagination.state = "retired"; await f.store.save(job);
    expect((await f.store.applyUnlearning(selection, "cleanup-one", current)).removedEvidence).toBe(1);
  });

  it("serializes a late capture behind exact cleanup without restoring the same performed source", async () => {
    const f = await fixture(), action = event(), job = await f.store.stage(action, action.execution!.output);
    const [cleaned, late] = await Promise.allSettled([
      f.store.applyUnlearning([{ id: job.evidenceId, sha256: job.evidenceSha256 }], "cleanup-one", current),
      f.store.stage(action, action.execution!.output)
    ]);
    expect(cleaned.status).toBe("fulfilled"); expect(late.status).toBe("rejected");
    expect(await f.store.pending()).toEqual([]);
    await expect(lstat(f.store.evidencePath(job.evidenceId))).rejects.toMatchObject({ code: "ENOENT" });
  });

  it("surfaces actual inventory/write admission refusal without truncating or deleting the selected source", async () => {
    const f = await fixture(), action = event("actual 🧠".repeat(30_000)), job = await f.store.stage(action, action.execution!.output);
    const denied = new CompletedActionEvidenceStore(f.engine, "brain", async (bytes, _path, writing) => {
      if (writing || bytes > 200_000) throw new Error("actual transfer/write RCC paused");
    });
    await expect(denied.unlearningInventory()).rejects.toThrow("actual transfer/write RCC paused");
    await expect(denied.applyUnlearning([{ id: job.evidenceId, sha256: job.evidenceSha256 }], "cleanup-one", current)).rejects.toThrow("actual transfer/write RCC paused");
    expect(await actionEvidenceFileHash(f.store.evidencePath(job.evidenceId))).toBe(job.evidenceSha256);
    expect(await readdir(join(f.engine, "action-result-learning", "evidence"))).toEqual([job.evidenceId + ".jsonl"]);
  });

  it("rechecks authority after tombstone resource admission before persisting the policy or deleting bytes", async () => {
    const f = await fixture(), action = event(), job = await f.store.stage(action, action.execution!.output);
    let authorized = true;
    const store = new CompletedActionEvidenceStore(f.engine, "brain", async (_bytes, _path, writing) => { if (writing) authorized = false; });
    await expect(store.applyUnlearning([{ id: job.evidenceId, sha256: job.evidenceSha256 }], "cleanup-one", async () => {
      if (!authorized) throw new Error("revoked during resource admission");
    })).rejects.toThrow("revoked during resource admission");
    await expect(lstat(tombstonePath(f.engine, job.evidenceId))).rejects.toMatchObject({ code: "ENOENT" });
    expect(await actionEvidenceFileHash(f.store.evidencePath(job.evidenceId))).toBe(job.evidenceSha256);
  });

  it("preserves only an actual Main-stamped route turn and never derives it from tool arguments", async () => {
    const f = await fixture(), action = event(); action.action.arguments.chatTurnId = "model-argument-not-authority";
    const route = { eventId: action.id, utterance: "actual request", toolId: "web.fetch", action: "fetch", arguments: action.action.arguments,
      chatTurnId: "actual-main-turn" };
    const job = await f.store.stage(action, action.execution!.output, route, "actual-main-turn");
    expect(job.route?.chatTurnId).toBe("actual-main-turn");
    expect(JSON.parse(await readFile(f.store.evidencePath(job.evidenceId), "utf8")).learningRoute.chatTurnId).toBe("actual-main-turn");
    await expect(f.store.save({ ...job, route: { ...route, chatTurnId: "wrong-turn" } })).rejects.toThrow(/actual Main chat-turn identity/);
    const other = event(); other.action.arguments.chatTurnId = "model-only";
    const old = await f.store.stage(other, other.execution!.output, { ...route, eventId: other.id, chatTurnId: undefined }, "actual-main-turn");
    expect(old.route?.chatTurnId).toBeUndefined();
    expect(JSON.parse(await readFile(f.store.evidencePath(old.evidenceId), "utf8")).learningRoute).not.toHaveProperty("chatTurnId");
  });
});
