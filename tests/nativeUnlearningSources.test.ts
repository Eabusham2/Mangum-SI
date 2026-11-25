import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { NativeUnlearningSources, type NativeUnlearningSourcesDependencies } from "../src/main/nativeUnlearningSources";
import { ConversationLedger } from "../src/main/conversationLedger";
import { BrainActivityLedger } from "../src/main/brainActivityLedger";
import { BrainWriteCoordinator } from "../src/main/brainWriteCoordinator";
import { UnlearningSourceFenceStore } from "../src/main/unlearningSourceFenceStore";
import { issueUnlearningSourceAdmission } from "../src/main/unlearningSourceAdmission";
import { nativeCandidateArgumentsJson } from "../src/shared/nativeCandidateTool";
import { CHAT_CLEANED_PLACEHOLDER, type NativeUnlearningSourceSelection } from "../src/shared/unlearningSources";
import type { NativeUnlearningSourceTask } from "../src/main/nativeUnlearningService";
import type { ChatMessage } from "../src/shared/types";

const sha = (value: string) => createHash("sha256").update(value).digest("hex"), checksum = "c".repeat(64);
const fixtures: Array<{ root: string; ledger: ConversationLedger; activity: BrainActivityLedger }> = [];
afterEach(async () => { vi.restoreAllMocks(); for (const f of fixtures.splice(0)) { f.ledger.close(); f.activity.close(); await rm(f.root, { recursive: true, force: true }); } });
const msg = (id: string, content: string, turnId: string, role: "human" | "brain" = "human"): ChatMessage =>
  ({ id, content, turnId, role, createdAt: "2026-11-09T01:00:00.000Z", status: "complete" });

/** Synthetic SQLite, fence files, classifier and native receipts only. No
 * complete brain/tokenizer/provider is created, loaded, trained or run. */
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-source-cleanup-component-")), directory = join(root, "owner"); await mkdir(directory);
  const ledger = await ConversationLedger.open(directory, "owner"), activity = await BrainActivityLedger.open(directory, "owner");
  fixtures.push({ root, ledger, activity });
  const messages = [msg("mixed", "public 😀secret tail", "old-turn"), msg("keep", "unrelated chat", "keep-turn"),
    msg("request", "unlearn secret", "actual-request"), msg("reply", "Clean chat too?", "actual-request", "brain")];
  ledger.append(messages.map(value => ({ kind: "message" as const, value })));
  activity.appendJournals([{ id: "journal-secret", kind: "tool", createdAt: messages[0]!.createdAt, summary: "selected secret metadata" },
    { id: "journal-keep", kind: "system", createdAt: messages[0]!.createdAt, summary: "unrelated metadata" }]);
  const control = new AbortController(), originalSource = new AbortController(), coordinator = new BrainWriteCoordinator(), fences = new UnlearningSourceFenceStore(join(root, ".host-policy", "source-fences"));
  const nativeRecords = messages.map((message, index) => ({ store: "native-message" as const, id: `message:${message.id}`, logicalId: `message:${message.id}`,
    sha256: sha(JSON.stringify(message)), text: message.content, messageId: message.id, turnId: message.turnId, sequence: index + 1, mode: "spans" as const }));
  const nativeHead = { sequence: nativeRecords.length, sha256: sha(nativeRecords.map(row => row.sha256).join(":")) },
    replay = { maxSequence: 5, checkpointSha256: "d".repeat(64), count: 3 };
  const nativeReplacements = new Map<string, { hash: string; text: string }>();
  const evidenceRows = [{ id: "evidence-secret", logicalId: "evidence-secret", sha256: "e".repeat(64), text: '{"output":"selected secret"}', turnId: "old-turn" },
    { id: "evidence-keep", logicalId: "evidence-keep", sha256: "f".repeat(64), text: '{"output":"unrelated outcome"}', turnId: "keep-turn" }];
  const evidence = { unlearningInventory: vi.fn(async (afterId?: string) => ({ records: afterId ? [] : [...evidenceRows] })),
    applyUnlearning: vi.fn(async (selected: readonly { id: string; sha256: string }[], _operation: string, requireCurrent: () => Promise<void>) => {
      await requireCurrent(); for (const row of selected) { if (Object.keys(row).sort().join(",") !== "id,sha256") throw new Error("Evidence cleanup accepts exact IDs/hashes only");
        const index = evidenceRows.findIndex(value => value.id === row.id && value.sha256 === row.sha256);
        if (index < 0) throw new Error("Changed synthetic evidence"); evidenceRows.splice(index, 1); }
      return { removedEvidence: selected.length, removedJobs: selected.length, tombstonedEffects: selected.length, committed: true as const };
    }) };
  const pauseRelease = vi.fn(), pause = vi.fn(() => ({ drained: Promise.resolve(), release: pauseRelease })), retireReferences = vi.fn();
  let current = true, sampling = 0;
  const authority = { revision: "current-source-permission", signal: control.signal, assertCurrent: async () => { if (!current) throw new Error("Revoked synthetic scope"); } };
  const cleanupAuthority = { revision: authority.revision, signal: originalSource.signal, assertCurrent: async () => { originalSource.signal.throwIfAborted(); await authority.assertCurrent(); } };
  const task: NativeUnlearningSourceTask = { signal: control.signal, authority, cleanupAuthority,
    context: { actionEventId: "actual-action", chatTurnId: "actual-request" }, requireCurrent: async () => { control.signal.throwIfAborted(); await authority.assertCurrent(); },
    requireCleanupCurrent: () => cleanupAuthority.assertCurrent(),
    sample: vi.fn<NativeUnlearningSourceTask["sample"]>(async (prompt, requestId) => {
      sampling++; const data = JSON.parse(prompt.slice(prompt.lastIndexOf("\n\n") + 2)) as { target: string; offsetUnit?: string; records: Array<{ id: string; sha256: string; text: string }> };
      const spans = data.offsetUnit === "unicode-codepoints";
      const decisions = data.records.map(record => {
        const offset = record.text.indexOf(data.target), start = offset < 0 ? -1 : Array.from(record.text.slice(0, offset)).length;
        return { id: record.id, sha256: record.sha256, decision: start >= 0 ? "remove" : "keep",
          ...(spans && start >= 0 ? { spans: [{ start, end: start + Array.from(data.target).length }] } : {}) };
      });
      const response = JSON.stringify({ decisions });
      return { format: "omni-native-weight-programming-step", version: 1, brainId: "owner", requestId, promptSha256: sha(prompt), response,
        responseSha256: sha(response), parameterChecksumBefore: checksum, parameterChecksumAfter: checksum,
        learningPerformed: false, contextRetained: false, modelSource: "same-brain" };
    }) };
  const dependencies: NativeUnlearningSourcesDependencies = { brainDirectory: () => directory, fences, pause,
    waitOriginOutput: vi.fn(async () => undefined),
    deferWrite: (id, work, signal) => coordinator.run(id, work, signal), checkResources: vi.fn(async () => undefined),
    evidence: () => evidence, retireReferences,
    beginNative: vi.fn(async (params, activeTask) => issueUnlearningSourceAdmission({ brainId: "owner", operationId: String(params.operationId), token: "1".repeat(64) }, {}, () => activeTask.cleanupAuthority.assertCurrent())),
    native: vi.fn(async (method, params, activeTask) => {
      await activeTask.requireCurrent();
      if (method === "weight_unlearning_sources") {
        const records = nativeRecords.filter(row => row.sequence < Number(params.beforeSequence ?? Number.MAX_SAFE_INTEGER));
        return { format: "omni-native-unlearning-sources", version: 1, brainId: "owner", requestId: params.requestId, head: nativeHead,
          records, nextBeforeSequence: records.length ? records[0]!.sequence : null, nativeReplay: replay };
      }
      if (method === "weight_unlearning_count_tokens") {
        const blocks = (params.blocks as Array<{ id: string; beforeText: string }>).map((block, index) => ({ id: block.id,
          beforeTokens: 11 + index, afterTokens: 2, removedTokens: 11 + index })), total = blocks.reduce((sum, block) => sum + block.beforeTokens, 0);
        return { format: "omni-native-unlearning-token-count", version: 1, brainId: "owner", requestId: params.requestId,
          inputSha256: sha(nativeCandidateArgumentsJson(params)), tokenizerFingerprint: "b".repeat(64), parameterChecksumBefore: checksum, parameterChecksumAfter: checksum,
          blocks, removedTokens: total, totalBeforeTokens: total, totalAfterTokens: blocks.length * 2,
          countingBasis: "sum-native-encode-removed-text-no-special-tokens", learningPerformed: false, contextRetained: false };
      }
      if (method === "weight_unlearning_prepare_sources") {
        const selected = (params.selected as NativeUnlearningSourceSelection[]).map(source => {
          const row = nativeRecords.find(value => value.id === source.id && value.sha256 === source.sha256); if (!row) throw new Error("Changed native synthetic source");
          if (source.eligibilityOnly) return { ...source };
          let text = source.suppress ? "" : row.text;
          if (source.spans) {
            const points = Array.from(row.text); let cursor = 0, changed = "";
            for (const span of source.spans) { changed += points.slice(cursor, span.start).join("") + (span.placeholder === false ? "" : CHAT_CLEANED_PLACEHOLDER); cursor = span.end; }
            text = changed + points.slice(cursor).join("");
          }
          const replacementSha256 = sha(JSON.stringify({ id: row.messageId, content: text })); nativeReplacements.set(row.id, { hash: replacementSha256, text });
          return { ...source, replacementSha256 };
        });
        return { format: "omni-native-unlearning-source-plan", version: 1, brainId: "owner", requestId: params.requestId, operationId: params.operationId,
          inputSha256: sha(nativeCandidateArgumentsJson(params)), planSha256: sha(nativeCandidateArgumentsJson({ brainId: "owner", operationId: params.operationId, selected, cutoffs: params.cutoffs })),
          selected, parameterChecksumBefore: checksum, parameterChecksumAfter: checksum };
      }
      const fence = (await fences.read("owner"))!;
      if (params.fenceSha256 !== await fences.fileSha256(fence)) throw new Error("Changed synthetic native apply fence");
      if (fence.chatConsent === "accepted") for (const source of fence.selected.filter(row => row.store.startsWith("native-"))) {
        const row = nativeRecords.find(value => value.id === source.id), replacement = nativeReplacements.get(source.id);
        if (row && replacement) { row.sha256 = replacement.hash; row.text = replacement.text; }
      }
      return { format: "omni-native-unlearning-source-cleanup", version: 1, brainId: "owner", requestId: params.requestId, revision: fence.revision,
        selectionSha256: fence.selectionSha256, parameterChecksumBefore: checksum, parameterChecksumAfter: checksum, committed: true,
        unknownReplayState: fence.unknownReplayState };
    }) };
  const sources = new NativeUnlearningSources(dependencies), operation = sources.begin("owner", "operation");
  return { root, directory, ledger, activity, fences, sources, operation, task, dependencies, nativeRecords, nativeHead, evidence, evidenceRows, pause, pauseRelease,
    retireReferences, sampling: () => sampling, revoke: () => { current = false; }, stop: () => control.abort(new Error("Synthetic job Stop")) };
}

describe("consented stored-source cleanup orchestration", () => {
  it("returns queued custody immediately but waits the original output ACK before fence or private work", async () => {
    const f = await fixture(); let acknowledge!: () => void;
    f.dependencies.waitOriginOutput = vi.fn(() => new Promise<void>(resolve => { acknowledge = resolve; }));
    const ready = f.sources.ready(f.operation, f.task); await Promise.resolve();
    expect(f.dependencies.native).not.toHaveBeenCalled(); expect(await f.fences.read("owner")).toBeUndefined();
    acknowledge(); await ready; expect((await f.fences.read("owner"))!.state).toBe("selecting"); f.sources.release(f.operation);
  });

  it("freezes before private reading, selects with the same-brain parser, cleans selected sources and keeps unknown replay honestly pending", async () => {
    const f = await fixture(); expect(f.pause).toHaveBeenCalledOnce();
    await f.sources.ready(f.operation, f.task); const pending = await f.fences.read("owner");
    expect(pending).toMatchObject({ state: "selecting", chatConsent: "pending", cutoffs: { nativeReplay: { maxSequence: 5, count: 3 } } });
    expect(await f.fences.automaticReplayAllowed("owner", 100)).toBe(false); expect(f.sources.admissionFor(f.task.authority)).toBeDefined();
    const result = await f.sources.select(f.operation, "secret", true, f.task);
    expect(f.sampling()).toBeGreaterThan(0); expect(result.chatCleanup).toMatchObject({ state: "complete", receipt: { removedTokens: 23, replacedBlocks: 2 } });
    expect(result.sourceCleanup).toMatchObject({ state: "pending", unknownReplayState: "unresolved", automaticRelearningBlocked: true });
    expect(f.ledger.page().entries.map(row => row.message?.content)).toEqual([`public 😀${CHAT_CLEANED_PLACEHOLDER} tail`, "unrelated chat", CHAT_CLEANED_PLACEHOLDER]);
    expect(f.activity.unlearningInventory().records.map(row => row.id)).toEqual(["journal-keep"]); expect(f.evidenceRows.map(row => row.id)).toEqual(["evidence-keep"]);
    expect(f.nativeRecords.map(row => row.text).join("\n")).not.toContain("secret");
    const completed = (await f.fences.read("owner"))!; expect(completed).toMatchObject({ state: "complete", hostClean: true, nativeClean: true });
    expect(completed.selected.some(row => row.store === "host-evidence")).toBe(true);
    expect(await f.fences.automaticReplayAllowed("owner", 5)).toBe(false); expect(await f.fences.automaticReplayAllowed("owner", 6)).toBe(true);
    expect(f.sources.admissionFor(f.task.authority)).toBeUndefined(); expect(await f.sources.finish(f.operation, true, f.task)).toEqual(result);
    f.sources.release(f.operation); expect(f.pauseRelease).toHaveBeenCalledOnce();
  });

  it("keeps every visible chat/evidence record when consent is No while still fencing selected automatic sources", async () => {
    const f = await fixture(); await f.sources.ready(f.operation, f.task); const result = await f.sources.select(f.operation, "secret", false, f.task);
    expect(result.chatCleanup).toEqual({ state: "declined" }); expect(f.ledger.page().entries[0]!.message?.content).toBe("public 😀secret tail");
    expect(f.ledger.page().entries.at(-1)!.message?.content).toBe("Clean chat too?"); expect(f.evidence.applyUnlearning).not.toHaveBeenCalled();
    expect(f.activity.unlearningInventory().records).toHaveLength(2);
    const old = f.ledger.cleanupInventory().records.find(row => row.id === "message:mixed")!;
    expect((await f.fences.sourceMatcher("owner", "model"))("host-message", old.logicalId, old.sha256, old.turnId)).toBe(false);
    expect((await f.fences.read("owner"))!.selected.filter(row => row.sha256 === old.sha256)).toEqual(expect.arrayContaining([
      expect.objectContaining({ eligibilityOnly: true, suppress: true }) ]));
    expect((await f.sources.finish(f.operation, false, f.task)).chatCleanup?.state).toBe("declined"); f.sources.release(f.operation);
  });

  it("derives an exact selected native mirror without another potentially contradictory classification", async () => {
    const f = await fixture(); await f.sources.ready(f.operation, f.task); await f.sources.select(f.operation, "secret", true, f.task);
    const matchingPrompts = vi.mocked(f.task.sample).mock.calls.filter(([prompt]) => {
      const data = JSON.parse(prompt.slice(prompt.lastIndexOf("\n\n") + 2)) as { records: Array<{ text: string }> };
      return data.records.some(row => row.text === "public 😀secret tail");
    });
    expect(matchingPrompts).toHaveLength(1); expect(f.nativeRecords[0]!.text).toBe(`public 😀${CHAT_CLEANED_PLACEHOLDER} tail`); f.sources.release(f.operation);
  });

  it("refuses an actual-ID mirror whose selected bytes differ instead of deleting guessed native content", async () => {
    const f = await fixture(); f.nativeRecords[0]!.text = "public 😀xxxxxx tail"; f.nativeRecords[0]!.sha256 = sha("different exact native body");
    await f.sources.ready(f.operation, f.task);
    await expect(f.sources.select(f.operation, "secret", true, f.task)).rejects.toThrow("exact native message mirror");
    expect(f.ledger.page().entries[0]!.message?.content).toBe("public 😀secret tail"); expect(f.evidence.applyUnlearning).not.toHaveBeenCalled();
    expect(vi.mocked(f.dependencies.native).mock.calls.some(call => call[0] === "weight_unlearning_count_tokens")).toBe(false); f.sources.release(f.operation);
  });

  it("does not touch originals, vaults or another brain, and does not delete before exact native token evidence", async () => {
    const f = await fixture(), original = join(f.root, "original-source.txt"); await writeFile(original, "secret original source remains");
    await f.sources.ready(f.operation, f.task); const native = vi.mocked(f.dependencies.native).getMockImplementation()!;
    vi.mocked(f.dependencies.native).mockImplementation(async (...args) => {
      const result = await native(...args) as Record<string, unknown>;
      return args[0] === "weight_unlearning_count_tokens" ? { ...result, parameterChecksumAfter: "a".repeat(64) } : result;
    });
    await expect(f.sources.select(f.operation, "secret", true, f.task)).rejects.toThrow("tokenizer evidence");
    expect(f.ledger.page().entries[0]!.message?.content).toBe("public 😀secret tail"); expect(f.evidence.applyUnlearning).not.toHaveBeenCalled();
    expect(await readFile(original, "utf8")).toBe("secret original source remains"); expect((await f.fences.read("owner"))!.state).toBe("selecting");
    f.sources.release(f.operation);
  });

  it("recovers an actual committed host receipt after an ACK loss without repeating deletion", async () => {
    const f = await fixture(); await f.sources.ready(f.operation, f.task);
    const original = ConversationLedger.prototype.commitCleanup; let attempts = 0;
    vi.spyOn(ConversationLedger.prototype, "commitCleanup").mockImplementation(function (this: ConversationLedger, ...args) {
      attempts++; original.apply(this, args); throw new Error("Synthetic lost host commit ACK");
    });
    const result = await f.sources.select(f.operation, "secret", true, f.task);
    expect(result.chatCleanup?.state).toBe("complete"); expect(attempts).toBe(1); expect(f.evidence.applyUnlearning).toHaveBeenCalledOnce();
    expect(f.ledger.page().entries.filter(row => row.message?.chatCleanup?.blocks[0]?.kind === "suffix")).toHaveLength(1); f.sources.release(f.operation);
  });

  it("refuses a missing actual request binding instead of guessing a deletion suffix", async () => {
    const f = await fixture(); await f.sources.ready(f.operation, f.task);
    await expect(f.sources.select(f.operation, "secret", true, { ...f.task, context: undefined })).rejects.toThrow("no main-owned original");
    expect(f.ledger.page().entries).toHaveLength(4); expect(f.evidence.applyUnlearning).not.toHaveBeenCalled(); f.sources.release(f.operation);
  });

  it("keeps uncertain prefix records physically intact but fences their exact source identities and turn derivatives", async () => {
    const f = await fixture(), originalSample = vi.mocked(f.task.sample).getMockImplementation()!;
    vi.mocked(f.task.sample).mockImplementation(async (...args) => {
      const result = await originalSample(...args), response = JSON.parse(result.response) as { decisions: Array<Record<string, unknown>> };
      response.decisions = response.decisions.map(row => ({ id: row.id, sha256: row.sha256, decision: "uncertain" }));
      const encoded = JSON.stringify(response); return { ...result, response: encoded, responseSha256: sha(encoded) };
    });
    await f.sources.ready(f.operation, f.task); const result = await f.sources.select(f.operation, "secret", true, f.task);
    expect(result.sourceCleanup?.state).toBe("pending");
    expect(f.ledger.page().entries.map(row => row.message?.content)).toEqual(["public 😀secret tail", "unrelated chat", CHAT_CLEANED_PLACEHOLDER]);
    expect(f.evidenceRows).toHaveLength(2); expect(f.activity.unlearningInventory().records).toHaveLength(2);
    const fence = (await f.fences.read("owner"))!, uncertain = fence.selected.find(row => row.id === "message:mixed" && row.store === "host-message")!;
    expect(uncertain).toMatchObject({ eligibilityOnly: true, suppress: true, turnId: "old-turn" }); expect(uncertain.replacementSha256).toBeUndefined();
    const modelSource = await f.fences.sourceMatcher("owner", "model");
    expect(modelSource("host-message", "message:mixed", uncertain.sha256, "old-turn")).toBe(false);
    expect(modelSource("host-action", "action:late-new-id", "9".repeat(64), "old-turn")).toBe(false);
    await f.sources.finish(f.operation, true, f.task); f.sources.release(f.operation);
  });

  it("replans only a proved before-write head conflict, with one physical cleanup and one canonical marker", async () => {
    const f = await fixture(); await f.sources.ready(f.operation, f.task);
    const original = f.fences.commitSelection.bind(f.fences); let commits = 0;
    const commit = vi.spyOn(f.fences, "commitSelection").mockImplementation(async (...args) => {
      const result = await original(...args);
      if (++commits === 1) f.ledger.append([{ kind: "action", value: { id: "late-actual-action", brainId: "owner", state: "running",
        chatTurnId: "actual-request", createdAt: "2026-11-09T01:00:01.000Z", updatedAt: "2026-11-09T01:00:01.000Z",
        action: { kind: "evolve", source: "brain", toolId: "brain.weights", action: "unlearn", arguments: { target: "secret" } } } }]);
      return result;
    });
    const result = await f.sources.select(f.operation, "secret", true, f.task);
    expect(commits).toBe(2); expect(commit.mock.calls[1]![3]).toMatchObject({ replanBeforeWrite: true });
    expect(f.evidence.applyUnlearning).toHaveBeenCalledOnce();
    expect(vi.mocked(f.dependencies.native).mock.calls.filter(call => call[0] === "weight_unlearning_apply")).toHaveLength(1);
    expect(f.ledger.page().entries.filter(row => row.message?.chatCleanup?.blocks[0]?.kind === "suffix")).toHaveLength(1);
    expect(f.ledger.cleanupReceipt("operation")?.sourceFenceRevision).toBe(result.sourceCleanup?.revision);
    f.sources.release(f.operation);
  });

  it("cancels a never-committed selection without leaving a new policy fence or touching chat", async () => {
    const f = await fixture(); await f.sources.ready(f.operation, f.task); f.stop();
    expect(await f.sources.cancel(f.operation, f.task)).toBe(true); expect(await f.fences.read("owner")).toBeUndefined();
    expect(f.ledger.page().entries[0]!.message?.content).toBe("public 😀secret tail"); expect(f.evidence.applyUnlearning).not.toHaveBeenCalled();
    f.sources.release(f.operation);
  });

  it("finishes the already-committing host/native cleanup after job Stop, without carrying Stop into the original cleanup authority", async () => {
    const f = await fixture(); await f.sources.ready(f.operation, f.task);
    const originalCommit = ConversationLedger.prototype.commitCleanup;
    vi.spyOn(ConversationLedger.prototype, "commitCleanup").mockImplementation(function (this: ConversationLedger, ...args) {
      const receipt = originalCommit.apply(this, args); f.stop(); return receipt;
    });
    const result = await f.sources.select(f.operation, "secret", true, f.task);
    expect(result.chatCleanup?.state).toBe("complete"); expect((await f.fences.read("owner"))!).toMatchObject({ state: "complete", hostClean: true, nativeClean: true });
    expect(f.evidence.applyUnlearning).toHaveBeenCalledOnce(); expect(f.nativeRecords.map(row => row.text).join("\n")).not.toContain("secret");
    expect(await f.sources.cancel(f.operation, f.task)).toBe(false); f.sources.release(f.operation);
  });

  it("never turns an older No into a later different-target Yes deletion or relearning grant", async () => {
    const f = await fixture(); await f.sources.ready(f.operation, f.task); await f.sources.select(f.operation, "secret", false, f.task); f.sources.release(f.operation);
    const prior = (await f.fences.read("owner"))!;
    expect(prior.selected.every(row => row.eligibilityOnly && !row.spans && !row.replacementSha256 && !row.collapseGroupId)).toBe(true);
    const nextRequest = msg("second-request", "unlearn public", "second-turn"); f.ledger.append([{ kind: "message", value: nextRequest }]);
    f.nativeRecords.push({ store: "native-message", id: "message:second-request", logicalId: "message:second-request", sha256: sha(JSON.stringify(nextRequest)),
      text: nextRequest.content, messageId: nextRequest.id, turnId: nextRequest.turnId, sequence: 5, mode: "spans" });
    f.nativeHead.sequence = 5; f.nativeHead.sha256 = sha(f.nativeRecords.map(row => row.sha256).join(":"));
    const operation = f.sources.begin("owner", "second-operation"), task = { ...f.task, context: { actionEventId: "second-action", chatTurnId: "second-turn" } };
    await f.sources.ready(operation, task); await f.sources.select(operation, "public", true, task);
    const mixed = f.ledger.page().entries.find(row => row.message?.id === "mixed")!;
    expect(mixed.message!.content).toBe(`${CHAT_CLEANED_PLACEHOLDER} 😀secret tail`);
    expect(f.evidenceRows.some(row => row.id === "evidence-secret")).toBe(true); // Prior declined raw copy was not retroactively deleted.
    const model = await f.fences.sourceMatcher("owner", "model");
    expect(model("host-message", "message:mixed", mixed.payloadSha256, "old-turn")).toBe(false);
    const persisted = (await f.fences.read("owner"))!;
    expect(persisted.selected).toEqual(expect.arrayContaining(prior.selected)); f.sources.release(operation);
  });
});
