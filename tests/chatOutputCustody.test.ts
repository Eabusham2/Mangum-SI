/** Actual filesystem/SQLite/registry allocations with synthetic turn metadata
 * and process inventory. No model, real OS-residency or app-delivery claim. */
import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtemp, mkdir, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, describe, expect, it, vi } from "vitest";
import { issueChatOutputReceiveExpectation, ChatOutputReceiveExpectation, ChatOutputReceiveProof,
  type ChatOutputTurnOwner } from "../src/main/chatOutputCustody";
import type { ChatOutputDelivery } from "../src/shared/chatOutputDelivery";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { createRuntimeResidencyCollector } from "../src/main/runtimeResidencyCollector";
import { parseManagedMemoryInventory } from "../src/main/managedMemoryInventory";
import { BrainRepository } from "../src/main/brainRepository";
import { BrainService } from "../src/main/brainService";
import { DEFAULT_CONFIG, type BrainDocument, type WorkingMemoryResourcePlan } from "../src/shared/types";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import type { ResourcePlanner } from "../src/main/resourcePlanner";
import { chatOutputRamCanonical } from "../src/shared/chatOutputRam";
import type { ChatOutputRamReview } from "../src/main/sharedResourceRegistry";

const mib = 1024 ** 2, gib = 1024 ** 3, roots: string[] = [], cleanup: Array<() => void> = [];
const sha = (value: string | Buffer) => createHash("sha256").update(value).digest("hex");
function canonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  if (value && typeof value === "object") return `{${Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0)
    .map(([key, field]) => `${JSON.stringify(key)}:${canonical(field)}`).join(",")}}`;
  return JSON.stringify(value);
}
afterEach(async () => {
  for (const close of cleanup.splice(0).reverse()) close();
  await Promise.all(roots.splice(0).map(root => rm(root, { recursive: true, force: true })));
});
async function fixture(inherited = false, sourceConfig?: Record<string, unknown>, inheritedComplete = false) {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-chat-proof-"))); roots.push(root);
  const brainDirectory = join(root, "brain"); await mkdir(join(brainDirectory, "engine"), { recursive: true });
  const registry = new SharedResourceRegistry(join(root, "quota.sqlite3"), () => undefined);
  const db = new DatabaseSync(registry.ledgerPath); cleanup.push(() => registry.close(), () => db.close());
  const initialSelection = registry.selectActiveRuntime("brain", gib, 8 * gib);
  db.exec(`CREATE TABLE leases(token TEXT PRIMARY KEY,owner TEXT NOT NULL,kind TEXT NOT NULL,bytes INTEGER NOT NULL,
    state TEXT NOT NULL,pid INTEGER NOT NULL,session TEXT NOT NULL,committed INTEGER,identity TEXT,path TEXT)`);
  const child = { pid: process.pid + 10000, killed: false, exitCode: null, stdin: { writable: true } } as unknown as ChildProcessWithoutNullStreams;
  const collect = createRuntimeResidencyCollector({ owners: () => [{ brainId: "brain", processIds: [child.pid!] }],
    familyProcessIds: () => [process.pid, child.pid!], revision: () => 1,
    read: async ids => parseManagedMemoryInventory({ format: "omni-managed-memory-inventory", version: 1, rootPid: process.pid,
      rows: [{ pid: process.pid, parentPid: 0, rssBytes: 64 * mib, birthToken: "darwin:1700000000:0" },
        { pid: child.pid, parentPid: process.pid, rssBytes: 32 * mib, birthToken: "darwin:1700000001:0" }] }, process.pid, ids),
    publishOwnerProcessInventory: value => { registry.publishOwnerProcessInventory(value); } });
  registry.setRuntimeResidencyCollector(collect);
  const owner: ChatOutputTurnOwner = { brainId: "brain", turnId: "logical-turn", inputSha256: "a".repeat(64),
    ...(inherited ? { inheritedExecutionId: "inherited-execution" } : {}) };
  const owners = new Map([["owner-key", owner]]);
  const human = { id: "human", role: "human", turn_id: inheritedComplete ? "historical-human-turn" : owner.turnId, content: "hello",
    ...(inheritedComplete ? { attention_epoch: 7 } : {}) };
  const message = { id: "reply", role: "brain", turn_id: owner.turnId, content: " exact𐐀€\n " };
  const trace = { id: "trace", turn_id: owner.turnId, input_sha256: owner.inputSha256, parameter_checksum_after: "b".repeat(64), score: 1 };
  const receipt = { format: "omni-completed-chat-turn", formatVersion: 1, turnId: owner.turnId, inputSha256: owner.inputSha256,
    humanMessageId: human.id, brainMessageId: message.id, traceId: trace.id, inferenceCount: 1,
    parameterChecksumAfter: trace.parameter_checksum_after, committedAt: "2026-10-29T00:00:00Z" };
  const native = new DatabaseSync(join(brainDirectory, "engine", "conversation.sqlite3"));
  native.exec(`CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
    CREATE TABLE entries(sequence INTEGER PRIMARY KEY,entry_key TEXT UNIQUE,kind TEXT,created_at TEXT,attention_epoch INTEGER,
      payload_json TEXT,payload_sha256 TEXT,previous_sha256 TEXT,row_sha256 TEXT)`);
  native.prepare("INSERT INTO meta VALUES('brain_id','brain')").run();
  native.prepare("INSERT INTO meta VALUES('format','omni-neural-conversation-ledger')").run();
  let headSha256 = "0".repeat(64);
  for (const [index, kind, payload] of [[1, "message", human], [2, "message", message], [3, "trace", trace]] as const) {
    let raw = canonical(payload); if (kind === "trace") raw = raw.replace('"score":1,', '"score":1.0,');
    const createdAt = "2026-10-29T00:00:00Z", entryKey = `${kind}:${payload.id}`, payloadSha256 = sha(raw);
    const rowSha256 = sha(canonical({ sequence: index, entryKey, kind, createdAt, attentionEpoch: 0, payloadSha256, previousSha256: headSha256 }));
    native.prepare("INSERT INTO entries VALUES(?,?,?,?,?,?,?,?,?)").run(index, entryKey, kind, createdAt, 0, raw, payloadSha256, headSha256, rowSha256);
    headSha256 = rowSha256;
  }
  native.close();
  const completion = Buffer.from("synthetic actual root completion file\n");
  if (inheritedComplete) {
    await mkdir(join(brainDirectory, "engine", "inherited"));
    await writeFile(join(brainDirectory, "engine", "inherited", "result.json"), completion);
  }
  const metadata = { brain_id: "brain", conversation: { headSequence: 3, headSha256 }, completed_chat_turns: [receipt],
    ...(inheritedComplete ? { connected_executions: { entries: [{ id: owner.inheritedExecutionId, status: "complete", rootTurnId: owner.turnId,
      rootHumanMessageId: human.id, completion: { turnId: owner.turnId, resultPath: "engine/inherited/result.json", sha256: sha(completion) } }] } } : {}),
    ...(sourceConfig ? { config: sourceConfig } : {}) };
  const parentPath = join(brainDirectory, "engine", "brain.json"); await writeFile(parentPath, canonical(metadata));
  let admissionCallback: (() => Promise<void>) | undefined, readingCalls = 0, freeBytes = 32 * gib;
  const expectation = issueChatOutputReceiveExpectation({ owners, ownerKey: "owner-key", owner,
    originalMethod: inherited ? "resume_inherited_chat" : "chat", brainDirectory, registry,
    memoryReading: async () => { readingCalls++; await admissionCallback?.(); return { residency: await collect(),
      ownerMaximumBytes: registry.status().activeRuntimeBudgets.find(value => value.brainId === "brain")!.budgetBytes,
      freeBytes, heapAvailableBytes: 8 * gib }; } });
  expectation.bindRequest("actual-raw-rpc", inherited ? "resume_inherited_chat" : "chat", child);
  const result = { brainId: "brain", text: message.content, response: message.content, content: message.content,
    humanMessage: human, message, trace, turnReceipt: receipt, turnCommitted: true, actions: [],
    ...(inheritedComplete ? { executionId: owner.inheritedExecutionId, turnId: owner.turnId,
      inheritedInputAlias: { humanMessageId: human.id, originalTurnId: human.turn_id, attentionEpoch: 7, inputSha256: owner.inputSha256 } } : {}) };
  const original = canonical(result).replace('"score":1,', '"score":1.0,');
  const target: ChatOutputDelivery = { format: "omni-chat-result-delivery", version: 1, brainId: "brain", originalRequestId: "actual-raw-rpc",
    originalMethod: inherited ? "resume_inherited_chat" : "chat", turnId: owner.turnId, inputSha256: owner.inputSha256,
    executionId: owner.inheritedExecutionId ?? null, turnReceiptSha256: sha(canonical(receipt)), parentSha256: sha(await readFile(parentPath)), resultSha256: sha(original) };
  const body = Buffer.from(`${original.slice(0, -1)},"chatDelivery":${canonical(target)}}`);
  return { root, brainDirectory, registry, initialSelection, collect, db, child, owner, owners, expectation, target, body, result: JSON.parse(body.toString()), parentPath,
    readingCalls: () => readingCalls, onAdmission(callback: () => Promise<void>) { admissionCallback = callback; },
    setFreeBytes(bytes: number) { freeBytes = bytes; } };
}

/** Real service/repository/registry/expectation. Plan and worker are deliberately
 * inert boundaries: no model creation, cognition, policy or OS capacity claim. */
async function serviceFixture(options: { desiredMemoryResidentItems?: number; independentWorkers?: boolean } = {}) {
  const f = await fixture(false, { working_memory_slots: DEFAULT_CONFIG.workingMemorySlots });
  const repository = new BrainRepository(f.root, undefined, { bootstrapToolPermissions: false });
  await repository.initialize();
  const brain = await repository.save({ releaseFormat: "stable-1.0", id: "brain", name: "Synthetic RAM recovery",
    config: { ...DEFAULT_CONFIG, name: "Synthetic RAM recovery", storagePoolMode: "manual", storagePoolBytes: gib },
    readiness: { state: "ready" }, messages: [], journal: [], counters: {} } as unknown as BrainDocument);
  const request = vi.fn(async () => ({})), tryRequest = vi.fn(async () => undefined);
  const planner = { plan: vi.fn(async (input: { systemRamMode: string; systemRamSharePercent: number }) => ({ allowed: true,
    resources: { systemRamBudgetBytes: 9 * gib, systemRamMode: input.systemRamMode,
      systemRamSharePercent: input.systemRamSharePercent, configuredMemorySpillBytes: brain.config.memoryOffloadBytes,
      storagePoolMode: brain.config.storagePoolMode, sharedStoragePoolBytes: gib, runtimeOverheadBytes: 8 * mib,
      minimumLayerResidencyBytes: 8 * mib, fullFoundationRuntimeBytes: 32 * mib, safeRamPoolBytes: 32 * gib, availableSafeRamBytes: 24 * gib },
    context: { selectedTokens: brain.config.contextWindowTokens, evidence: { contextOffloadBudgetBytes: brain.config.contextOffloadBudgetBytes,
      selectedContextResidentBytes: mib } },
    offload: { residentMemoryItems: options.desiredMemoryResidentItems ?? brain.config.memoryResidentItems, estimatedSlowdownPercent: brain.config.memoryOffloadSlowdownPercent,
      benchmark: { storageBytesPerSecond: brain.config.storageBytesPerSecond } }
  } as WorkingMemoryResourcePlan)) } as unknown as ResourcePlanner;
  // Deliberately inert Worker boundary: this ACK does NOT establish Python
  // policy adoption. The real Main private issuer/row/fate path is exercised.
  const queryRam = vi.fn(async (expectation: ChatOutputReceiveExpectation) => expectation.acceptRamAuthority({
    format: "omni-chat-output-ram-source-ack", version: 1, brainId: "brain",
    sourceSha256: sha(chatOutputRamCanonical(expectation.ramReviewParameters())), policySha256: "e".repeat(64), reviewKey: "f".repeat(64),
    workerPid: f.child.pid, budget: f.registry.status().activeRuntimeBudgets.find(row => row.brainId === "brain")!.budgetBytes,
    epoch: f.registry.activeRuntimeEpoch("brain"), mainPid: process.pid, mainSession: f.registry.inventorySession
  }, f.child));
  const applyRam = vi.fn(async (expectation: ChatOutputReceiveExpectation, review: ChatOutputRamReview) => {
    review.require(expectation);
    const row = f.db.prepare("SELECT body_json,body_mac FROM chat_output_ram_reviews WHERE token=?").get(review.token)!;
    expect(row.body_json).toBe(review.bodyJson); expect(row.body_mac).toBe(review.mac);
  });
  const service = new BrainService(repository, { request, tryRequest, queryChatOutputRamSource: queryRam, applyChatOutputRamReview: applyRam, independentBrainWorkers: options.independentWorkers,
    prepareBrainOwner: vi.fn(), instanceStatus: vi.fn(async () => ({
    brainId: "brain", learnedRuntimeResident: true, minimumContextTokens: 0, reconnect: [] })) } as unknown as EngineSupervisor,
    planner, undefined, f.registry);
  vi.spyOn(service.instanceLifecycle, "isLoaded").mockReturnValue(true);
  const outputState = service as unknown as { pendingChatOutputExpectations: Map<string, ChatOutputReceiveExpectation>;
    pendingChatOutputs: Map<string, unknown>; liveChatTurns: Map<string, ChatOutputTurnOwner> };
  // This is the same original owner already used by the actual expectation,
  // not an expectation-only stand-in for Service's retained pending reply.
  const pending = { turnKey: "owner-key", owner: f.owner, expectation: f.expectation,
    projection: { input: "hello", taskAttachments: [] }, phase: "held", denialVersion: 1, recoveryVersion: 0, waiters: new Set() };
  outputState.liveChatTurns.set(pending.turnKey, f.owner);
  outputState.pendingChatOutputs.set("brain", pending);
  outputState.pendingChatOutputExpectations.set("brain", f.expectation);
  f.setFreeBytes(0);
  await expect(f.expectation.require(f.target, "actual-raw-rpc", "chat", f.child)).rejects.toThrow();
  const moreRam = { ...brain.config, systemRamMode: "manual" as const, systemRamSharePercent: 60 };
  return { ...f, repository, brain, service, request, tryRequest, moreRam, queryRam, applyRam };
}

describe("actual committed ordinary output source proof", () => {
  it("admits selected metadata first and verifies original raw ledger float lexemes without decoding payloads before the body grant", async () => {
    const f = await fixture();
    const proof = await f.expectation.require(f.target, "actual-raw-rpc", "chat", f.child);
    expect(proof).toBeInstanceOf(ChatOutputReceiveProof); expect(proof.brainDirectory).toBe(f.brainDirectory);
    expect(f.readingCalls()).toBe(1); expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(1);
    proof.verifyResult(f.body, f.result);
    const changed = Buffer.from(f.body.toString().replace('"score":1.0,', '"score":1,'));
    expect(() => proof.verifyResult(changed, JSON.parse(changed.toString()))).toThrow(/ledger payload/);
    await proof.close(); await proof.close(); expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("rejects source replacement during the actual admission callback and retains no unowned descriptor/allocation", async () => {
    const f = await fixture(); f.onAdmission(async () => { await writeFile(f.parentPath, '{"brain_id":"replacement"}'); });
    await expect(f.expectation.require(f.target, "actual-raw-rpc", "chat", f.child)).rejects.toThrow(/file\/path identity/);
    await f.expectation.retryCleanup(); await f.registry.retryHostReceiveRetirements();
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("rejects a raw-SQL payload digest edit even when the last-row digest and selected parent header are unchanged", async () => {
    const f = await fixture();
    const native = new DatabaseSync(join(f.brainDirectory, "engine", "conversation.sqlite3"));
    native.prepare("UPDATE entries SET payload_sha256=? WHERE entry_key='message:reply'").run("e".repeat(64)); native.close();
    await expect(f.expectation.require(f.target, "actual-raw-rpc", "chat", f.child)).rejects.toThrow(/hash-chain/);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("uses the actual Main map/raw RPC/child, not a target-shaped object or missing resume input hash", async () => {
    const f = await fixture();
    expect(() => new ChatOutputReceiveExpectation({}, {} as never)).toThrow(/Main map/);
    await expect(f.expectation.require({ ...f.target, inputSha256: "d".repeat(64) }, "actual-raw-rpc", "chat", f.child)).rejects.toThrow(/originally dispatched/);
    await expect(f.expectation.require(f.target, "logical-turn", "chat", f.child)).rejects.toThrow(/originally dispatched/);
    f.owners.set("owner-key", { ...f.owner });
    await expect(f.expectation.require(f.target, "actual-raw-rpc", "chat", f.child)).rejects.toThrow(/Main turn/);
    expect(f.readingCalls()).toBe(0);
  });

  it("does not let participant-only inherited completion issue a root proof", async () => {
    const f = await fixture(true);
    await expect(f.expectation.require(f.target, "actual-raw-rpc", "resume_inherited_chat", f.child)).rejects.toThrow(/object source/);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("authenticates a historical inherited human alias without relaxing the new reply or trace root turn", async () => {
    const f = await fixture(true, undefined, true);
    const proof = await f.expectation.require(f.target, "actual-raw-rpc", "resume_inherited_chat", f.child);
    proof.verifyResult(f.body, f.result);
    const forged = { ...f.result, inheritedInputAlias: { ...f.result.inheritedInputAlias, attentionEpoch: 6 } };
    expect(() => proof.verifyResult(Buffer.from(canonical(forged).replace('"score":1,', '"score":1.0,')), forged)).toThrow(/historical human input alias/);
    const wrongTrace = { ...f.result, trace: { ...f.result.trace, turn_id: "historical-human-turn" } };
    expect(() => proof.verifyResult(Buffer.from(canonical(wrongTrace)), wrongTrace)).toThrow(/native ledger payload/);
    await proof.close();
  });

  it("retains exact retry identity and performs cleanup without rerequiring a later current parent", async () => {
    const f = await fixture(), proof = await f.expectation.require(f.target, "actual-raw-rpc", "chat", f.child);
    proof.verifyResult(f.body, f.result); f.expectation.bindRetryRequest("retry-raw-rpc", f.child, f.target);
    const retry = await f.expectation.require(f.target, "retry-raw-rpc", "chat_result_delivery", f.child);
    retry.verifyResult(f.body, f.result);
    expect(() => f.expectation.bindRetryRequest("wrong-retry", f.child, { ...f.target, resultSha256: "f".repeat(64) })).toThrow(/originally dispatched/);
    await writeFile(f.parentPath, '{"later":"legitimate parent advancement after acceptance"}');
    expect(() => proof.require(f.target, "actual-raw-rpc")).toThrow(/file\/path identity/);
    await proof.close(); await retry.close();
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("recovers the FIRST real metadata denial through an explicit larger RAM choice without minting a pre-auth target/receipt", async () => {
    const f = await fixture(); f.setFreeBytes(0);
    await expect(f.expectation.require(f.target, "actual-raw-rpc", "chat", f.child)).rejects.toThrow();
    const pending = f.expectation.requireBudgetRecovery();
    expect(pending.stage).toBe("source-metadata"); expect(pending).not.toHaveProperty("delivery");
    const previous = await f.expectation.prepareReviewedBudgetIncrease();
    await expect(f.expectation.require(f.target, "actual-raw-rpc", "chat", f.child)).rejects.toThrow(/finite proof\/reviewed budget/);
    expect(() => f.expectation.bindRetryRequest("while-changing", f.child, f.target)).toThrow(/finite reviewed/);
    f.expectation.cancelReviewedBudgetIncrease(previous);
    await f.expectation.prepareReviewedBudgetIncrease();
    f.registry.selectActiveRuntime("brain", gib, 9 * gib);
    f.expectation.acceptReviewedBudgetEpoch(previous, f.registry.activeRuntimeEpoch("brain")!);
    f.setFreeBytes(32 * gib);
    f.expectation.bindRetryRequest("metadata-retry", f.child, f.target);
    const proof = await f.expectation.require(f.target, "metadata-retry", "chat_result_delivery", f.child);
    proof.verifyResult(f.body, f.result);
    expect(f.expectation.requireBudgetRecovery()).toMatchObject({ stage: "committed-body", delivery: f.target });
    await proof.close(); expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("service RAM review keeps the actual pending body and defers policy replacement until a private receipt/copy permit", async () => {
    const f = await serviceFixture(), before = await readFile(f.parentPath);
    await expect(f.service.updateConfig("brain", { ...f.moreRam, contextWindowTokens: f.moreRam.contextWindowTokens + 1 })).rejects.toThrow(/RAM ceiling increase only/);
    const saved = await f.service.updateConfig("brain", f.moreRam);
    expect(saved.config.systemRamSharePercent).toBe(60);
    expect(f.registry.status().activeRuntimeBudgets[0]!.budgetBytes).toBe(9 * gib);
    expect(f.request).not.toHaveBeenCalled(); expect(f.tryRequest).not.toHaveBeenCalled();
    f.setFreeBytes(32 * gib); f.expectation.bindRetryRequest("service-retry", f.child, f.target);
    const proof = await f.expectation.require(f.target, "service-retry", "chat_result_delivery", f.child);
    proof.verifyResult(f.body, f.result); await proof.close();
    await expect(f.service.applyReviewedOutputConfiguration("brain", f.target)).rejects.toThrow(/permit|receipt|custod/);
    await expect(f.service.applyReviewedOutputConfiguration("brain", f.target, {} as never)).rejects.toThrow(/permit|receipt|custod/);
    expect(f.request).not.toHaveBeenCalled(); expect(await readFile(f.parentPath)).toEqual(before);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("service RAM review restores its exact previous grant after an uncommitted repository save failure", async () => {
    const f = await serviceFixture(), oldEpoch = f.registry.activeRuntimeEpoch("brain")!;
    vi.spyOn(f.repository, "save").mockRejectedValueOnce(new Error("injected precommit save failure"));
    await expect(f.service.updateConfig("brain", f.moreRam)).rejects.toThrow(/precommit save failure/);
    expect((await f.repository.get("brain")).config).toEqual(f.brain.config);
    expect(f.registry.status().activeRuntimeBudgets[0]!.budgetBytes).toBe(8 * gib);
    expect(f.expectation.requireBudgetRecovery().previousEpoch).toBeGreaterThan(oldEpoch);
    expect(f.expectation.requireBudgetRecovery().previousEpoch).toBe(f.registry.activeRuntimeEpoch("brain"));
    expect(f.request).not.toHaveBeenCalled();
    f.setFreeBytes(32 * gib); f.expectation.bindRetryRequest("after-rollback", f.child, f.target);
    const proof = await f.expectation.require(f.target, "after-rollback", "chat_result_delivery", f.child);
    proof.verifyResult(f.body, f.result); await proof.close();
  });

  it("service RAM review resolves a lost actual save acknowledgement without rolling back or regenerating output", async () => {
    const f = await serviceFixture(), save = f.repository.save.bind(f.repository);
    vi.spyOn(f.repository, "save").mockImplementationOnce(async value => { await save(value); throw new Error("injected save ACK loss"); });
    await expect(f.service.updateConfig("brain", f.moreRam)).rejects.toThrow(/save ACK loss/);
    expect((await f.repository.get("brain")).config.systemRamSharePercent).toBe(60);
    expect(f.registry.status().activeRuntimeBudgets[0]!.budgetBytes).toBe(9 * gib);
    expect(f.expectation.requireBudgetRecovery().previousEpoch).toBe(f.registry.activeRuntimeEpoch("brain"));
    expect(f.request).not.toHaveBeenCalled();
    f.setFreeBytes(32 * gib); f.expectation.bindRetryRequest("after-save-ACK-loss", f.child, f.target);
    const proof = await f.expectation.require(f.target, "after-save-ACK-loss", "chat_result_delivery", f.child);
    proof.verifyResult(f.body, f.result); await proof.close();
  });

  it("service RAM review cancels only its prepared handoff when review is revoked before admission", async () => {
    const f = await serviceFixture(), oldEpoch = f.registry.activeRuntimeEpoch("brain")!;
    const hash = (await import("../src/main/resourceConfigurationGuard")).resourceConfigurationHash(f.brain.config);
    await expect(f.service.updateConfig("brain", f.moreRam, { expectedConfigSha256: hash, signal: new AbortController().signal,
      assertCurrent: async () => undefined, applying: async () => { throw new Error("review revoked"); } })).rejects.toThrow(/review revoked/);
    expect(f.registry.activeRuntimeEpoch("brain")).toBe(oldEpoch);
    expect(f.expectation.requireBudgetRecovery().previousEpoch).toBe(oldEpoch);
    expect((await f.repository.get("brain")).config).toEqual(f.brain.config);
    expect(f.request).not.toHaveBeenCalled();
  });

  it("carries an actual live proof holder through only its reviewed epoch without crediting or replacing its RAM token", async () => {
    const f = await serviceFixture(), epoch = f.registry.activeRuntimeEpoch("brain");
    f.setFreeBytes(32 * gib);
    const proof = await f.expectation.require(f.target, "actual-raw-rpc", "chat", f.child);
    const before = f.db.prepare("SELECT * FROM leases ORDER BY token").all();
    await f.service.updateConfig("brain", f.moreRam);
    expect(f.registry.activeRuntimeEpoch("brain")).toBeGreaterThan(epoch!);
    proof.require(f.target, "actual-raw-rpc"); proof.verifyResult(f.body, f.result);
    expect(f.db.prepare("SELECT * FROM leases ORDER BY token").all()).toEqual(before);
    expect(f.request).not.toHaveBeenCalled(); await proof.close();
  });

  it("blocks new copy/receive work during live epoch carry and rejects a raw-SQL or unrelated epoch", async () => {
    const f = await fixture(), proof = await f.expectation.require(f.target, "actual-raw-rpc", "chat", f.child);
    const before = f.db.prepare("SELECT * FROM leases ORDER BY token").all();
    const old = await f.expectation.prepareReviewedBudgetIncrease();
    expect(() => proof.require(f.target, "actual-raw-rpc")).toThrow(/epoch transition/);
    await expect(f.registry.reserveHostReceive("brain", f.child.pid!, 32, 256, async () => ({ residency: await f.collect(),
      ownerMaximumBytes: 9 * gib, freeBytes: 32 * gib, heapAvailableBytes: 8 * gib }), () => undefined)).rejects.toThrow(/epoch transition/);
    f.db.prepare("UPDATE active_runtime_ram SET epoch=epoch+100,budget=? WHERE owner='brain'").run(9 * gib);
    expect(() => f.expectation.acceptReviewedBudgetEpoch(old, old + 100)).toThrow(/registry-issued/);
    f.db.prepare("UPDATE active_runtime_ram SET epoch=?,budget=? WHERE owner='brain'").run(old, 8 * gib);
    f.expectation.cancelReviewedBudgetIncrease(old);
    proof.require(f.target, "actual-raw-rpc");
    expect(f.db.prepare("SELECT * FROM leases ORDER BY token").all()).toEqual(before);
    await proof.close();
  });

  it("settles only the exact accepted epoch after a real registry mutation loses its acknowledgement", async () => {
    const f = await fixture(), proof = await f.expectation.require(f.target, "actual-raw-rpc", "chat", f.child);
    const before = f.db.prepare("SELECT * FROM leases ORDER BY token").all();
    const old = await f.expectation.prepareReviewedBudgetIncrease();
    const selection = f.registry.selectActiveRuntime("brain", gib, 9 * gib);
    const accept = f.registry.acceptHostReceiveEpochCarry.bind(f.registry);
    let loseAck = true;
    const fault = vi.spyOn(f.registry, "acceptHostReceiveEpochCarry").mockImplementation((...args) => {
      accept(...args);
      if (loseAck) { loseAck = false; throw new Error("accepted carry acknowledgement lost"); }
    });
    try {
      expect(() => f.expectation.acceptReviewedBudgetEpoch(old, selection.epoch)).toThrow(/acknowledgement lost/);
      expect(() => f.expectation.acceptReviewedBudgetEpoch(old, selection.epoch)).not.toThrow();
      expect(() => f.expectation.acceptReviewedBudgetEpoch(old, selection.epoch)).not.toThrow();
      expect(() => f.expectation.acceptReviewedBudgetEpoch(old, selection.epoch + 1)).toThrow();
      proof.require(f.target, "actual-raw-rpc"); proof.verifyResult(f.body, f.result);
      expect(f.db.prepare("SELECT * FROM leases ORDER BY token").all()).toEqual(before);
      // Even an authentic earlier receipt cannot authorize a later actual
      // selection; the acknowledgement is not a reusable numerical rebase.
      f.registry.selectActiveRuntime("brain", gib, 10 * gib);
      expect(() => f.expectation.acceptReviewedBudgetEpoch(old, selection.epoch)).toThrow();
    } finally { fault.mockRestore(); await proof.close(); }
  });

  it("settles only the exact cancelled carry after a real cancellation loses its acknowledgement", async () => {
    const f = await fixture(), proof = await f.expectation.require(f.target, "actual-raw-rpc", "chat", f.child);
    const before = f.db.prepare("SELECT * FROM leases ORDER BY token").all();
    const old = await f.expectation.prepareReviewedBudgetIncrease();
    const cancel = f.registry.cancelHostReceiveEpochCarry.bind(f.registry);
    let loseAck = true;
    const fault = vi.spyOn(f.registry, "cancelHostReceiveEpochCarry").mockImplementation((...args) => {
      cancel(...args);
      if (loseAck) { loseAck = false; throw new Error("cancelled carry acknowledgement lost"); }
    });
    try {
      expect(() => f.expectation.cancelReviewedBudgetIncrease(old)).toThrow(/acknowledgement lost/);
      expect(() => f.expectation.cancelReviewedBudgetIncrease(old)).not.toThrow();
      expect(() => f.expectation.cancelReviewedBudgetIncrease(old)).not.toThrow();
      expect(() => f.expectation.cancelReviewedBudgetIncrease(old + 1)).toThrow();
      proof.require(f.target, "actual-raw-rpc"); proof.verifyResult(f.body, f.result);
      expect(f.db.prepare("SELECT * FROM leases ORDER BY token").all()).toEqual(before);
      f.registry.selectActiveRuntime("brain", gib, 9 * gib);
      expect(() => f.expectation.cancelReviewedBudgetIncrease(old)).toThrow();
    } finally { fault.mockRestore(); await proof.close(); }
  });

  it("permits reviewed RAM recovery for a privately correlated predecode owner without authenticating a result target", async () => {
    const f = await fixture();
    f.expectation.noteOutputPending({ chatFinalizationPending: true, recoverable: true, sourcePreserved: true,
      committed: false, neuralWorkRepeated: false, brainId: "brain", resumeId: "d".repeat(32), originalRequestId: "actual-raw-rpc",
      originalMethod: "chat", turnId: f.owner.turnId, inputSha256: f.owner.inputSha256, executionId: null }, "actual-raw-rpc", "chat", f.child);
    expect(f.expectation.requireBudgetRecovery().stage).toBe("retained-output");
    expect(f.expectation.retainedDeliveryTarget()).toBeUndefined();
    const old = await f.expectation.prepareReviewedBudgetIncrease();
    const selection = f.registry.selectActiveRuntime("brain", gib, 9 * gib);
    f.expectation.acceptReviewedBudgetEpoch(old, selection.epoch);
    expect(f.expectation.retainedResume()!.resumeId).toBe("d".repeat(32));
    expect(f.expectation.retainedDeliveryTarget()).toBeUndefined();
  });

  it("service RAM review preserves actual existing device declarations rather than replanning their permission", async () => {
    const f = await serviceFixture();
    f.registry.declareActiveRuntimeDevices(f.initialSelection, [{ deviceId: "fixture:device", executionDevice: "cuda:0",
      memoryGroupId: "fixture:physical-group", ceilingBytes: 3 * gib, sharedWithRam: false }]);
    const before = f.db.prepare("SELECT device_id,execution_device,memory_group_id,ceiling,shared_with_ram FROM active_runtime_devices").all();
    await f.service.updateConfig("brain", f.moreRam);
    expect(f.db.prepare("SELECT device_id,execution_device,memory_group_id,ceiling,shared_with_ram FROM active_runtime_devices").all()).toEqual(before);
    expect(f.db.prepare("SELECT epoch FROM active_runtime_devices").get()!.epoch).toBe(f.registry.activeRuntimeEpoch("brain"));
    expect(f.request).not.toHaveBeenCalled();
  });

  it("retains issued RAM handoff custody when device publication and rollback refresh both fail, then recovers the same output", async () => {
    const f = await serviceFixture();
    f.registry.declareActiveRuntimeDevices(f.initialSelection, [{ deviceId: "fixture:device", executionDevice: "cuda:0",
      memoryGroupId: "fixture:physical-group", ceilingBytes: 3 * gib, sharedWithRam: false }]);
    vi.spyOn(f.registry, "declareActiveRuntimeDevices").mockImplementationOnce(() => { throw new Error("injected device publication failure"); });
    const refresh = f.registry.refreshPendingRuntimeSelections.bind(f.registry); let refreshes = 0;
    vi.spyOn(f.registry, "refreshPendingRuntimeSelections").mockImplementation(async () => {
      if (++refreshes === 2) throw new Error("injected rollback refresh failure");
      await refresh();
    });
    await expect(f.service.updateConfig("brain", f.moreRam)).rejects.toThrow(/device publication failure/);
    expect((f.service as unknown as { reviewedOutputConfigurations: Map<string, unknown> }).reviewedOutputConfigurations.size).toBe(1);
    expect((await f.repository.get("brain")).config).toEqual(f.brain.config);
    expect(() => f.expectation.requireBudgetRecovery()).toThrow(/resource-epoch/);
    const saved = await f.service.updateConfig("brain", f.moreRam);
    expect(saved.config.systemRamSharePercent).toBe(60);
    expect(f.expectation.requireBudgetRecovery().previousEpoch).toBe(f.registry.activeRuntimeEpoch("brain"));
    f.setFreeBytes(32 * gib); f.expectation.bindRetryRequest("after-uncertain-rollback", f.child, f.target);
    const proof = await f.expectation.require(f.target, "after-uncertain-rollback", "chat_result_delivery", f.child);
    proof.verifyResult(f.body, f.result); await proof.close();
    expect(f.request).not.toHaveBeenCalled();
  });

  it("post-permit transaction component resolves a committed desired-config save ACK loss without rolling the worker back", async () => {
    const f = await serviceFixture({ desiredMemoryResidentItems: DEFAULT_CONFIG.memoryResidentItems - 1 });
    await f.service.updateConfig("brain", f.moreRam);
    const privateService = f.service as unknown as { reviewedOutputConfigurations: Map<string, unknown>;
      persistReviewedOutputConfiguration(id: string, current: BrainDocument, pending: unknown): Promise<void> };
    const pending = privateService.reviewedOutputConfigurations.get("brain"), current = await f.repository.get("brain");
    const save = f.repository.save.bind(f.repository);
    vi.spyOn(f.repository, "save").mockImplementationOnce(async value => { await save(value); throw new Error("deferred save ACK loss"); });
    // Test ONLY the isolated transaction body below authorization, never mint
    // a permit or claim a successful real host-receipt/application flow.
    await privateService.persistReviewedOutputConfiguration("brain", current, pending);
    expect(f.request).toHaveBeenCalledTimes(1);
    expect((await f.repository.get("brain")).config.memoryResidentItems).toBe(DEFAULT_CONFIG.memoryResidentItems - 1);
    expect(privateService.reviewedOutputConfigurations.size).toBe(0);
  });

  it("post-permit transaction component retains an unconfirmed read fate instead of inventing a policy outcome", async () => {
    const f = await serviceFixture({ desiredMemoryResidentItems: DEFAULT_CONFIG.memoryResidentItems - 1 });
    await f.service.updateConfig("brain", f.moreRam);
    const privateService = f.service as unknown as { reviewedOutputConfigurations: Map<string, { workerApplied?: boolean }>;
      persistReviewedOutputConfiguration(id: string, current: BrainDocument, pending: unknown): Promise<void> };
    const pending = privateService.reviewedOutputConfigurations.get("brain")!, current = await f.repository.get("brain");
    vi.spyOn(f.repository, "save").mockRejectedValueOnce(new Error("deferred precommit failure"));
    vi.spyOn(f.repository, "get").mockRejectedValueOnce(new Error("fate read unavailable"));
    await expect(privateService.persistReviewedOutputConfiguration("brain", current, pending)).rejects.toThrow(/precommit failure/);
    expect(f.request).toHaveBeenCalledTimes(1); expect(pending.workerApplied).toBe(true);
    expect(privateService.reviewedOutputConfigurations.get("brain")).toBe(pending);
    // A later explicit admitted retry uses the SAME retained record.
    await privateService.persistReviewedOutputConfiguration("brain", await f.repository.get("brain"), pending);
    expect(privateService.reviewedOutputConfigurations.size).toBe(0);
  });

  it("post-permit transaction component retains an uncertain rollback acknowledgement for an explicit same-record retry", async () => {
    const f = await serviceFixture({ desiredMemoryResidentItems: DEFAULT_CONFIG.memoryResidentItems - 1 });
    await f.service.updateConfig("brain", f.moreRam);
    const privateService = f.service as unknown as { reviewedOutputConfigurations: Map<string, { workerApplied?: boolean }>;
      persistReviewedOutputConfiguration(id: string, current: BrainDocument, pending: unknown): Promise<void> };
    const pending = privateService.reviewedOutputConfigurations.get("brain")!, current = await f.repository.get("brain");
    vi.spyOn(f.repository, "save").mockRejectedValueOnce(new Error("deferred precommit failure"));
    f.request.mockResolvedValueOnce({}).mockRejectedValueOnce(new Error("rollback ACK lost"));
    await expect(privateService.persistReviewedOutputConfiguration("brain", current, pending)).rejects.toThrow(/precommit failure/);
    expect(pending.workerApplied).toBe(false); expect(privateService.reviewedOutputConfigurations.get("brain")).toBe(pending);
    expect(f.request).toHaveBeenCalledTimes(2);
    await privateService.persistReviewedOutputConfiguration("brain", await f.repository.get("brain"), pending);
    expect(privateService.reviewedOutputConfigurations.size).toBe(0);
    expect((await f.repository.get("brain")).config.memoryResidentItems).toBe(DEFAULT_CONFIG.memoryResidentItems - 1);
  });

  it("rechecks review permission after actual asynchronous RAM admission and restores the original output grant on revocation", async () => {
    const f = await serviceFixture({ independentWorkers: true }), controller = new AbortController();
    const admission = f.registry.admitRuntime.bind(f.registry);
    vi.spyOn(f.registry, "admitRuntime").mockImplementationOnce(async (...args) => {
      const selected = await admission(...args); controller.abort(new Error("revoked during actual RAM admission")); return selected;
    });
    const configHash = (await import("../src/main/resourceConfigurationGuard")).resourceConfigurationHash(f.brain.config);
    await expect(f.service.updateConfig("brain", f.moreRam, { expectedConfigSha256: configHash, signal: controller.signal,
      assertCurrent: async () => undefined })).rejects.toThrow(/revoked during actual RAM admission/);
    expect((await f.repository.get("brain")).config).toEqual(f.brain.config);
    expect(f.registry.status().activeRuntimeBudgets[0]!.budgetBytes).toBe(8 * gib);
    expect(f.expectation.requireBudgetRecovery().previousEpoch).toBe(f.registry.activeRuntimeEpoch("brain"));
    expect(f.request).not.toHaveBeenCalled();
  });

  it("read-only inspection cannot reselect the pending output epoch or start a background learner", async () => {
    const f = await serviceFixture(), epoch = f.registry.activeRuntimeEpoch("brain");
    const learning = vi.spyOn(f.service, "selectCompletedActionLearningOwner");
    await f.service.queryCortex("brain"); await f.service.querySubstrate("brain");
    expect(f.registry.activeRuntimeEpoch("brain")).toBe(epoch); expect(learning).not.toHaveBeenCalled();
    expect(f.expectation.requireBudgetRecovery().previousEpoch).toBe(epoch);
    await expect(f.service.preflightStart("brain")).rejects.toThrow(/pending reply retains its runtime selection/);
    expect(f.registry.activeRuntimeEpoch("brain")).toBe(epoch);
    expect(f.request.mock.calls.map(call => (call as unknown[])[0])).toEqual(["query_cortex", "query_substrate"]);
  });

  it("preflight cannot publish an epoch when the actual pending owner appears during its asynchronous collector", async () => {
    const f = await serviceFixture({ independentWorkers: true }), epoch = f.registry.activeRuntimeEpoch("brain");
    const expectations = (f.service as unknown as { pendingChatOutputExpectations: Map<string, ChatOutputReceiveExpectation> }).pendingChatOutputExpectations;
    expectations.delete("brain");
    f.registry.setRuntimeResidencyCollector(async () => {
      const frame = await f.collect(); expectations.set("brain", f.expectation); return frame;
    });
    await expect(f.service.preflightStart("brain")).rejects.toThrow(/pending reply retains its runtime selection/);
    expect(f.registry.activeRuntimeEpoch("brain")).toBe(epoch);
    expect(f.expectation.requireBudgetRecovery().previousEpoch).toBe(epoch);
    expect(f.request).not.toHaveBeenCalled();
  });
});
