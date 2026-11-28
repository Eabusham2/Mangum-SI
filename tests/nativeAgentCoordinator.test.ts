import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { NativeAgentCoordinator, type NativeAgentCoordinatorOptions, type NativeAgentMessageReceipt } from "../src/main/nativeAgentCoordinator";
import { DEFAULT_CONFIG, type AgentMergePreview } from "../src/shared/types";
import { BrainService } from "../src/main/brainService";
import type { BrainRepository } from "../src/main/brainRepository";
import { withBrainWrite } from "../src/main/brainWriteCoordinator";
import { NativeAgentMessageRunner } from "../src/main/nativeAgentMessageRunner";
import { AgentForkCapacityError } from "../src/main/agentForkService";
import type { AgentForkStatus } from "../src/shared/agentFork";

const roots: string[] = [], coordinators: NativeAgentCoordinator[] = [];
const now = "2026-11-15T12:00:00.000Z", hash = "a".repeat(64);
type Metadata = Awaited<ReturnType<NativeAgentCoordinatorOptions["repository"]["get"]>>;
function deferred<T = void>() { let resolve!: (value: T) => void; const promise = new Promise<T>(yes => { resolve = yes; }); return { promise, resolve }; }
function required<T>(values: readonly T[], index = 0): T { const value = values[index]; if (value === undefined) throw new Error("Missing fixture value."); return value; }
function metadata(id: string, parentId?: string): Metadata {
  return { id, name: id, updatedAt: now, config: { ...DEFAULT_CONFIG, architectureChoice: "standard", nativeArchitecture: undefined },
    lineage: { rootId: parentId ?? id, generation: parentId ? 1 : 0, ...(parentId ? { parentId } : {}) } };
}
function preview(source = "child", target = "parent"): AgentMergePreview {
  const counts = { neurons: 0, assemblies: 0, synapses: 0, replayExamples: 0 };
  return { sourceBrainId: source, targetBrainId: target, reviewToken: hash, newConcepts: 0, newIdeas: 0, newSynapses: 0,
    newEvidence: 0, duplicateEvidence: 0, newFiles: 0, duplicateFiles: 0, skippedFiles: 0, fileBytes: 0, files: [], conflicts: [], note: "fixture preview",
    substrate: { schemaVersion: 1, engineSchemaVersion: 1, digest: hash, sourceStateSha256: hash, targetStateSha256: hash,
      sourceParameterSha256: hash, targetParameterSha256: hash, sourceConfigSha256: hash, targetConfigSha256: hash,
      sourceCounts: counts, targetCounts: counts, additions: counts, duplicates: counts, divergent: { neurons: 0, assemblies: 0, synapses: 0 }, weightsAveraged: false } };
}
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-native-coordinator-test-")); roots.push(root);
  for (const owner of ["parent", "other"]) await mkdir(join(root, owner));
  const parent = metadata("parent"), child = metadata("child", "parent"), other = metadata("other"), stranger = metadata("stranger", "other");
  const records = new Map([parent, child, other, stranger].map(value => [value.id, value]));
  const authority = { epoch: "owner-1", revision: "grant-1", enabled: true };
  const readiness = { parent: true, child: "idle" as "idle" | "running" | "unknown" };
  const send = vi.fn<NativeAgentCoordinatorOptions["sendChild"]>(async (_parent, childId, text, _signal, turnId, current) => { await current(); return { childId, turnId, text: `Reply to ${text}`, messageId: "actual-message" }; });
  const inspect = vi.fn<NativeAgentCoordinatorOptions["previewMerge"]>(async (source, target, current) => { await current?.(); return preview(source, target); });
  const merge = vi.fn<NativeAgentCoordinatorOptions["merge"]>(async (_source, target, _token, current) => { await current?.(); return { id: target, updatedAt: "2026-11-15T12:00:01.000Z" }; });
  const options: NativeAgentCoordinatorOptions = {
    repository: { list: async () => [...records.values()].map(value => ({ id: value.id, parentId: value.lineage.parentId, instanceKind: value.lineage.parentId ? "fork" : "original" })),
      get: async (id, includeState) => { expect(includeState).toBe(false); const value = records.get(id); if (!value) throw new Error("Missing metadata"); return structuredClone(value); } },
    parentFor: async id => records.get(id)?.lineage.parentId, childStatus: async () => readiness.child, parentReady: async () => readiness.parent,
    authority: async () => ({ ...authority }), sendChild: send, previewMerge: inspect, merge,
    brainRoot: id => join(root, id), admitWrite: vi.fn(async () => {}), admitRead: vi.fn(async () => {}), now: () => new Date(now)
  };
  const coordinator = new NativeAgentCoordinator(options); coordinators.push(coordinator);
  return { coordinator, options, records, parent, child, authority, readiness, send, inspect, merge, root };
}
function canonical(value: unknown): string {
  const sort = (item: unknown): unknown => Array.isArray(item) ? item.map(sort) : item && typeof item === "object"
    ? Object.fromEntries(Object.entries(item).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, child]) => [key, sort(child)])) : item;
  return JSON.stringify(sort(value));
}
afterEach(async () => {
  for (const coordinator of coordinators.splice(0)) await coordinator.close();
  for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true });
});

describe("native agent coordination (no engine)", () => {
  it("admits exact parent messages and fork requests, and does not replay an unconfirmed delivery on restart", async () => {
    const f = await fixture(), current = async () => undefined;
    const message = { id: "reply-1", senderId: "child", senderKind: "native" as const, parentId: "parent", text: "Try the source", forkFrom: "self" as const };
    await expect(f.coordinator.receiveParentMessage({ ...message, senderId: "stranger" }, current)).rejects.toThrow("exact parent's");
    await expect(f.coordinator.receiveParentMessage({ ...message, senderKind: "helper" }, current)).rejects.toThrow("native fork source");
    expect(await f.coordinator.receiveParentMessage(message, current)).toMatchObject({ ...message, state: "queued" });
    expect(await f.coordinator.settleParentMessage("parent", message.id, "queued", "dispatching")).toBe(true);
    expect(await f.coordinator.settleParentMessage("parent", message.id, "queued", "dispatching")).toBe(false);
    await expect(f.coordinator.receiveParentMessage({ ...message, text: "Changed" }, current)).rejects.toThrow("reused");
    await f.coordinator.close();
    const restored = new NativeAgentCoordinator(f.options); coordinators.push(restored);
    expect(await restored.parentInbox("parent")).toEqual([{ ...message, state: "interrupted" }]);
  });
  it("lists only direct native forks, not unrelated brains with a similar identity", async () => {
    const f = await fixture();
    expect(await f.coordinator.list("parent")).toMatchObject([{ id: "child", parentId: "parent", architecture: "standard", kind: "native" }]);
    await expect(f.coordinator.message("parent", "stranger", { requestId: "wrong-parent", text: "Hello" })).rejects.toThrow("exact parent's");
    await expect(f.coordinator.queueMerge("parent", "parent", { requestId: "self" })).rejects.toThrow("exact parent's");
    expect(f.send).not.toHaveBeenCalled(); expect(f.merge).not.toHaveBeenCalled();
  });

  it("queues messages while a child works, then returns only its actual ordinary chat receipt", async () => {
    const f = await fixture(); f.readiness.child = "running";
    const job = await f.coordinator.message("parent", "child", { requestId: "message-1", text: "What have you found?" });
    expect(job.state).toBe("queued"); await f.coordinator.tick("parent"); expect(f.send).not.toHaveBeenCalled();
    f.readiness.child = "idle"; f.readiness.parent = false; await f.coordinator.tick("parent");
    expect(await f.coordinator.wait("parent", job.id)).toMatchObject({ state: "complete", reply: { childId: "child", turnId: job.id, text: "Reply to What have you found?" } });
    expect(f.send).toHaveBeenCalledOnce(); expect(f.merge).not.toHaveBeenCalled();
  });

  it("does not auto merge completed children and waits for both brains before making a current preview", async () => {
    const f = await fixture(); await f.coordinator.tick("parent"); expect(f.inspect).not.toHaveBeenCalled();
    const job = await f.coordinator.queueMerge("parent", "child", { requestId: "merge-1" });
    f.readiness.parent = false; await f.coordinator.tick("parent"); expect(f.inspect).not.toHaveBeenCalled();
    f.readiness.parent = true; f.readiness.child = "running"; await f.coordinator.tick("parent"); expect(f.inspect).not.toHaveBeenCalled();
    f.readiness.child = "idle"; await f.coordinator.tick("parent");
    expect(await f.coordinator.wait("parent", job.id)).toMatchObject({ state: "applied", sourceRetained: true, result: { brainId: "parent" } });
    expect(f.inspect).toHaveBeenCalledOnce();
    const previewSignal = required(f.inspect.mock.calls)[3];
    expect(previewSignal).toBeInstanceOf(AbortSignal);
    expect(f.merge).toHaveBeenCalledExactlyOnceWith("child", "parent", hash, expect.any(Function), previewSignal);
    expect(f.records.has("child")).toBe(true);
  });

  it("rejects cross-architecture merges using the existing family rule", async () => {
    const f = await fixture(); f.child.config.architectureChoice = "basic";
    await expect(f.coordinator.queueMerge("parent", "child", { requestId: "wrong-family" })).rejects.toThrow("Basic with Basic");
    expect(f.inspect).not.toHaveBeenCalled(); expect(f.merge).not.toHaveBeenCalled();
  });

  it("discards a preview if either actual revision changes before apply and captures a fresh one later", async () => {
    const f = await fixture(); let calls = 0;
    f.inspect.mockImplementation(async () => { if (++calls === 1) f.child.updatedAt = "2026-11-15T12:01:00.000Z"; return preview(); });
    const job = await f.coordinator.queueMerge("parent", "child", { requestId: "revision-change" });
    await f.coordinator.tick("parent"); expect(await f.coordinator.wait("parent", job.id)).toMatchObject({ state: "queued" });
    expect(f.merge).not.toHaveBeenCalled();
    await f.coordinator.tick("parent"); expect(await f.coordinator.wait("parent", job.id)).toMatchObject({ state: "applied" });
    expect(f.inspect).toHaveBeenCalledTimes(2); expect(f.merge).toHaveBeenCalledOnce();
  });

  it("does not apply a preview after the parent becomes busy", async () => {
    const f = await fixture(); f.inspect.mockImplementation(async () => { f.readiness.parent = false; return preview(); });
    const job = await f.coordinator.queueMerge("parent", "child", { requestId: "busy-preview" });
    await f.coordinator.tick("parent"); expect(await f.coordinator.wait("parent", job.id)).toMatchObject({ state: "queued" });
    expect(f.merge).not.toHaveBeenCalled();
  });

  it("revalidates saved authority after a delayed preview and before any merge effect", async () => {
    const f = await fixture(); const gate = deferred();
    f.inspect.mockImplementation(async () => { await gate.promise; return preview(); });
    const job = await f.coordinator.queueMerge("parent", "child", { requestId: "revoke-preview" });
    await f.coordinator.tick("parent"); await vi.waitFor(() => expect(f.inspect).toHaveBeenCalledOnce());
    f.authority.revision = "new-grant"; gate.resolve();
    expect(await f.coordinator.wait("parent", job.id)).toMatchObject({ state: "failed", error: expect.stringContaining("permissions changed") });
    expect(f.merge).not.toHaveBeenCalled();
  });

  it("marks authority-invalid queued requests failed instead of retrying them forever", async () => {
    const f = await fixture(); const job = await f.coordinator.queueMerge("parent", "child", { requestId: "revoke-queued" });
    f.authority.enabled = false; await f.coordinator.tick("parent");
    expect(await f.coordinator.status("parent", job.id)).toMatchObject({ state: "failed", error: expect.stringContaining("permissions changed") });
    expect(f.inspect).not.toHaveBeenCalled();
  });

  it("never repeats an applying merge whose outcome is unknown", async () => {
    const f = await fixture(); f.merge.mockRejectedValue(new Error("lost reply after apply"));
    const job = await f.coordinator.queueMerge("parent", "child", { requestId: "uncertain-merge" });
    await f.coordinator.tick("parent"); expect(await f.coordinator.wait("parent", job.id)).toMatchObject({ state: "interrupted" });
    await f.coordinator.tick("parent"); expect(f.merge).toHaveBeenCalledOnce();
    await expect(f.coordinator.queueMerge("parent", "child", { requestId: "try-again" })).rejects.toThrow("unconfirmed merge");
  });

  it("deduplicates exact queue requests without duplicate messages or merges", async () => {
    const f = await fixture(); const input = { requestId: "same-request", text: "Hello" };
    const first = await f.coordinator.message("parent", "child", input);
    expect((await f.coordinator.message("parent", "child", input)).id).toBe(first.id);
    await expect(f.coordinator.message("parent", "child", { ...input, text: "Different" })).rejects.toThrow("reused");
    await f.coordinator.tick("parent"); await f.coordinator.wait("parent", first.id);
    await f.coordinator.message("parent", "child", input); await f.coordinator.tick("parent");
    expect(f.send).toHaveBeenCalledOnce();
  });

  it("serializes parent control jobs so two previews do not race the same target", async () => {
    const f = await fixture(); const gate = deferred();
    f.send.mockImplementation(async (_parent, childId, _text, _signal, turnId) => { await gate.promise; return { childId, turnId, text: "Done" }; });
    const sending = await f.coordinator.message("parent", "child", { requestId: "first-message", text: "Hello" });
    const merging = await f.coordinator.queueMerge("parent", "child", { requestId: "next-merge" });
    await f.coordinator.tick("parent"); await f.coordinator.tick("parent");
    expect(f.inspect).not.toHaveBeenCalled(); gate.resolve(); await f.coordinator.wait("parent", sending.id);
    await f.coordinator.tick("parent"); expect(await f.coordinator.wait("parent", merging.id)).toMatchObject({ state: "applied" });
  });

  it("can cancel a queued merge without previewing or mutating either brain", async () => {
    const f = await fixture(); const job = await f.coordinator.queueMerge("parent", "child", { requestId: "cancel-queued" });
    expect(await f.coordinator.cancel("parent", job.id)).toMatchObject({ state: "cancelled" });
    await f.coordinator.tick("parent"); expect(f.inspect).not.toHaveBeenCalled(); expect(f.merge).not.toHaveBeenCalled();
  });

  it("does not pretend an already applying merge was cancelled", async () => {
    const f = await fixture(); const gate = deferred();
    f.merge.mockImplementation(async () => { await gate.promise; return { id: "parent", updatedAt: now }; });
    const job = await f.coordinator.queueMerge("parent", "child", { requestId: "cancel-applying" });
    await f.coordinator.tick("parent"); await vi.waitFor(() => expect(f.merge).toHaveBeenCalledOnce());
    expect(await f.coordinator.cancel("parent", job.id)).toMatchObject({ state: "applying", detail: expect.stringContaining("cannot be claimed cancelled") });
    gate.resolve(); expect(await f.coordinator.wait("parent", job.id)).toMatchObject({ state: "applied" });
  });

  it("recovers an interrupted durable applying job without calling merge again", async () => {
    const f = await fixture(); const job = await f.coordinator.queueMerge("parent", "child", { requestId: "restart" });
    await f.coordinator.close();
    const path = join(f.root, "parent", "native-agent-coordination.json");
    const wrapper = JSON.parse(await readFile(path, "utf8")) as { document: { jobs: Array<{ job: { state: string } }> }; sha256: string };
    required(wrapper.document.jobs).job.state = "applying";
    await writeFile(path, JSON.stringify({ document: wrapper.document, sha256: createHash("sha256").update(canonical(wrapper.document)).digest("hex") }));
    const restarted = new NativeAgentCoordinator(f.options); coordinators.push(restarted);
    expect(await restarted.status("parent", job.id)).toMatchObject({ state: "interrupted", error: expect.stringContaining("will not be replayed") });
    await restarted.tick("parent"); expect(f.merge).not.toHaveBeenCalled(); expect(f.inspect).not.toHaveBeenCalled();
  });

  it("uses a fresh guarded merge API rather than accepting a caller-supplied review token", async () => {
    const f = await fixture(); const job = await f.coordinator.queueMerge("parent", "child", { requestId: "fresh-token" });
    await f.coordinator.tick("parent"); await f.coordinator.wait("parent", job.id);
    const mergeCall = required(f.merge.mock.calls);
    expect(mergeCall[2]).toBe(hash); expect(typeof mergeCall[3]).toBe("function");
  });

  it("cancels an intent revoked during its durable queue write before any later tick can dispatch it", async () => {
    const f = await fixture(); const gate = deferred(), saving = deferred(); let allowed = true;
    vi.mocked(f.options.admitWrite).mockImplementationOnce(async () => { saving.resolve(); await gate.promise; });
    const queued = f.coordinator.queueMerge("parent", "child", { requestId: "stop-during-write" }, async () => { if (!allowed) throw new Error("request stopped"); });
    void queued.catch(() => undefined); await saving.promise; allowed = false; gate.resolve();
    await expect(queued).rejects.toThrow("request stopped");
    expect(required(await f.coordinator.jobs("parent"))).toMatchObject({ state: "cancelled" });
    await f.coordinator.tick("parent"); expect(f.inspect).not.toHaveBeenCalled(); expect(f.merge).not.toHaveBeenCalled();
  });

  it("does not dispatch a preview after parent close races its pre-dispatch journal write", async () => {
    const f = await fixture(); const gate = deferred(), saving = deferred();
    const job = await f.coordinator.queueMerge("parent", "child", { requestId: "close-before-preview" });
    vi.mocked(f.options.admitWrite).mockImplementationOnce(async () => { saving.resolve(); await gate.promise; });
    const ticking = f.coordinator.tick("parent"); await saving.promise;
    const closing = f.coordinator.closeOwner("parent"); gate.resolve(); await Promise.all([ticking, closing]);
    expect(f.inspect).not.toHaveBeenCalled(); expect(f.merge).not.toHaveBeenCalled();
    expect((await f.coordinator.status("parent", job.id)).state).toBe("failed");
  });

  it("waits out a cancelled preview without ever applying its returned plan", async () => {
    const f = await fixture(); const gate = deferred(); f.inspect.mockImplementation(async () => { await gate.promise; return preview(); });
    const job = await f.coordinator.queueMerge("parent", "child", { requestId: "cancel-preview" });
    await f.coordinator.tick("parent"); await vi.waitFor(() => expect(f.inspect).toHaveBeenCalledOnce());
    expect(await f.coordinator.cancel("parent", job.id)).toMatchObject({ state: "previewing", cancellationRequested: true });
    gate.resolve(); expect(await f.coordinator.wait("parent", job.id)).toMatchObject({ state: "cancelled" });
    expect(f.merge).not.toHaveBeenCalled();
  });
});

describe("existing merge API Main authority checks (constructor-free)", () => {
  it("rechecks after legacy merge plan inspection before any evidence mutation", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-native-merge-revoked-")); roots.push(root);
    const repository = { brainDirectory: (id: string) => join(root, id) } as BrainRepository;
    const validated = deferred(), held = deferred();
    const apply = vi.fn(async () => { throw new Error("Evidence mutation dispatched after refusal"); });
    const service = Object.assign(Object.create(BrainService.prototype), {
      repository, engine: {}, requireInstanceLoaded: vi.fn(),
      loadStoredMergePlan: async () => ({ preview: preview() }),
      validateMergeFiles: async () => { validated.resolve(); await held.promise; }, applyMergeEvidence: apply
    }) as BrainService;
    let grant = true;
    const settling = service.merge("child", "parent", hash, async () => { if (!grant) throw new Error("Companion revoked"); });
    void settling.catch(() => undefined);
    await validated.promise; grant = false; held.resolve();
    await expect(settling).rejects.toThrow("Companion revoked");
    expect(apply).not.toHaveBeenCalled();
  });

  it("checks after foreground awaits and again after the actual writer wait", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-native-merge-owner-test-")); roots.push(root);
    for (const id of ["parent", "child"]) await mkdir(join(root, id));
    const repository = { brainDirectory: (id: string) => join(root, id) } as BrainRepository;
    const holding = deferred(), entered = deferred();
    const writer = withBrainWrite(repository, ["parent", "child"], async () => { entered.resolve(); await holding.promise; });
    await entered.promise;
    const build = vi.fn(async () => ({ preview: preview() })), apply = vi.fn(async () => ({ id: "parent", updatedAt: now }));
    const foreground = vi.fn(async () => {});
    const service = Object.assign(Object.create(BrainService.prototype), { repository, engine: { claimForeground: foreground }, requireInstanceLoaded: vi.fn(), buildMergePlan: build, mergeUnlocked: apply }) as BrainService;
    let allowed = true; const guard = vi.fn(async () => { if (!allowed) throw new Error("grant revoked"); });
    const operation = service.merge("child", "parent", hash, guard);
    void operation.catch(() => undefined);
    await vi.waitFor(() => expect(foreground).toHaveBeenCalledWith("parent"));
    expect(guard).toHaveBeenCalledOnce();
    allowed = false; holding.resolve(); await writer;
    await expect(operation).rejects.toThrow("grant revoked"); expect(apply).not.toHaveBeenCalled();
    expect(guard).toHaveBeenCalledTimes(2);
    const blockedForeground = deferred(), foregroundEntered = deferred();
    foreground.mockImplementation(async () => { foregroundEntered.resolve(); await blockedForeground.promise; });
    allowed = true; const inspecting = service.previewMerge("child", "parent", guard); void inspecting.catch(() => undefined);
    await foregroundEntered.promise;
    allowed = false; blockedForeground.resolve(); await expect(inspecting).rejects.toThrow("grant revoked"); expect(build).not.toHaveBeenCalled();
  });
});

describe("Main-only confirmed native reply recovery", () => {
  async function interrupted() {
    const f = await fixture(); f.send.mockRejectedValue(new Error("Actual result cleanup remains held"));
    const job = await f.coordinator.message("parent", "child", { requestId: "recover-message", text: "Find the answer" });
    await f.coordinator.tick("parent"); expect(await f.coordinator.wait("parent", job.id)).toMatchObject({ state: "interrupted" });
    const receipt: NativeAgentMessageReceipt = { childId: "child", turnId: job.id, messageId: "confirmed-saved-message", text: "Confirmed saved findings" };
    return { ...f, job, receipt };
  }

  it("attaches the confirmed saved reply without re-running the child or replaying revoked permission", async () => {
    const f = await interrupted(); f.authority.enabled = false; f.authority.revision = "changed"; f.child.config.architectureChoice = "basic";
    expect(await f.coordinator.recoverReply("parent", f.receipt)).toMatchObject({ id: f.job.id, state: "complete", reply: f.receipt, detail: expect.stringContaining("Recovered confirmed saved reply") });
    expect(f.send).toHaveBeenCalledOnce(); expect(f.inspect).not.toHaveBeenCalled(); expect(f.merge).not.toHaveBeenCalled();
  });

  it("is idempotent for the same confirmed receipt but cannot overwrite a different committed reply", async () => {
    const f = await interrupted();
    await f.coordinator.recoverReply("parent", f.receipt);
    const writes = vi.mocked(f.options.admitWrite).mock.calls.length;
    expect(await f.coordinator.recoverReply("parent", f.receipt)).toMatchObject({ state: "complete", reply: f.receipt });
    expect(vi.mocked(f.options.admitWrite)).toHaveBeenCalledTimes(writes);
    await expect(f.coordinator.recoverReply("parent", { ...f.receipt, text: "Different answer" })).rejects.toThrow("different committed reply");
    await expect(f.coordinator.recoverReply("parent", { ...f.receipt, messageId: "different-message" })).rejects.toThrow("different committed reply");
    expect(await f.coordinator.status("parent", f.job.id)).toMatchObject({ state: "complete", reply: f.receipt });
    expect(f.send).toHaveBeenCalledOnce();
  });

  it("rejects another parent, child, turn, merge job, or an undispatched queued message", async () => {
    const f = await interrupted();
    await expect(f.coordinator.recoverReply("other", f.receipt)).rejects.toThrow("another parent, child or message job");
    await expect(f.coordinator.recoverReply("parent", { ...f.receipt, childId: "stranger" })).rejects.toThrow("another parent, child or message job");
    await expect(f.coordinator.recoverReply("parent", { ...f.receipt, turnId: "wrong-turn" })).rejects.toThrow("another parent, child or message job");
    const queued = await f.coordinator.message("parent", "child", { requestId: "not-dispatched", text: "Not run" });
    await expect(f.coordinator.recoverReply("parent", { ...f.receipt, turnId: queued.id })).rejects.toThrow("no dispatched outcome");
    const merging = await f.coordinator.queueMerge("parent", "child", { requestId: "not-a-message" });
    await expect(f.coordinator.recoverReply("parent", { ...f.receipt, turnId: merging.id })).rejects.toThrow("another parent, child or message job");
    expect(f.send).toHaveBeenCalledOnce(); expect(f.merge).not.toHaveBeenCalled();
  });

  it("requires closed scalar references and rejects full model data or a missing saved message id", async () => {
    const f = await interrupted(); const expanded = { ...f.receipt, brain: { id: "child" } };
    await expect(f.coordinator.recoverReply("parent", expanded)).rejects.toThrow("closed scalar");
    await expect(f.coordinator.recoverReply("parent", { ...f.receipt, messageId: undefined })).rejects.toThrow("exact saved identity");
    expect(await f.coordinator.status("parent", f.job.id)).toMatchObject({ state: "interrupted" });
  });

  it("does not acknowledge an identical retry from memory after its durable recovery write failed", async () => {
    const f = await interrupted(); vi.mocked(f.options.admitWrite).mockRejectedValueOnce(new Error("disk/RCC pressure"));
    await expect(f.coordinator.recoverReply("parent", f.receipt)).rejects.toThrow("disk/RCC pressure");
    expect(await f.coordinator.status("parent", f.job.id)).toMatchObject({ state: "interrupted" });
    expect(await f.coordinator.status("parent", f.job.id)).not.toHaveProperty("reply");
    await f.coordinator.recoverReply("parent", f.receipt);
    const file = JSON.parse(await readFile(join(f.root, "parent", "native-agent-coordination.json"), "utf8")) as { document: { jobs: Array<{ job: { id: string; state: string; reply?: NativeAgentMessageReceipt } }> } };
    expect(file.document.jobs.find(stored => stored.job.id === f.job.id)?.job).toMatchObject({ state: "complete", reply: f.receipt });
    expect(f.send).toHaveBeenCalledOnce();
  });

  it("preserves a user's cancellation request when a later actual saved result is recovered", async () => {
    const f = await fixture(); const gate = deferred();
    f.send.mockImplementation(async () => { await gate.promise; throw new Error("Cleanup reply held after cancellation"); });
    const job = await f.coordinator.message("parent", "child", { requestId: "cancelled-recovery", text: "Find answer" });
    await f.coordinator.tick("parent"); await vi.waitFor(() => expect(f.send).toHaveBeenCalledOnce());
    await f.coordinator.cancel("parent", job.id); gate.resolve(); await f.coordinator.wait("parent", job.id);
    const receipt: NativeAgentMessageReceipt = { childId: "child", turnId: job.id, messageId: "saved-before-stop", text: "Actual final findings" };
    expect(await f.coordinator.recoverReply("parent", receipt)).toMatchObject({ state: "complete", cancellationRequested: true, reply: receipt });
    expect(f.send).toHaveBeenCalledOnce();
  });

  it("joins the original message settlement outside the writer queue before attaching the same result", async () => {
    const f = await fixture(); const gate = deferred();
    f.send.mockImplementation(async (_parent, childId, _text, _signal, turnId) => { await gate.promise; return { childId, turnId, messageId: "same-actual-message", text: "Actual reply" }; });
    const job = await f.coordinator.message("parent", "child", { requestId: "join-recovery", text: "Find" });
    await f.coordinator.tick("parent"); await vi.waitFor(() => expect(f.send).toHaveBeenCalledOnce());
    const receipt: NativeAgentMessageReceipt = { childId: "child", turnId: job.id, messageId: "same-actual-message", text: "Actual reply" };
    let recovered = false; const recovering = f.coordinator.recoverReply("parent", receipt).then(value => { recovered = true; return value; });
    await new Promise(resolve => setTimeout(resolve, 5)); expect(recovered).toBe(false);
    gate.resolve(); expect(await recovering).toMatchObject({ state: "complete", reply: receipt });
    expect(f.send).toHaveBeenCalledOnce();
  });

  it("repairs an unacknowledged ordinary completion write instead of trusting its cached complete state", async () => {
    const f = await fixture(); let fail = false;
    vi.mocked(f.options.admitWrite).mockImplementation(async () => { if (fail) { fail = false; throw new Error("completion write failed"); } });
    f.send.mockImplementation(async (_parent, childId, _text, _signal, turnId) => { fail = true; return { childId, turnId, messageId: "unpersisted-message", text: "Actual reply" }; });
    const job = await f.coordinator.message("parent", "child", { requestId: "ordinary-write-failure", text: "Find" });
    await f.coordinator.tick("parent"); await expect(f.coordinator.wait("parent", job.id)).rejects.toThrow("completion write failed");
    const receipt: NativeAgentMessageReceipt = { childId: "child", turnId: job.id, messageId: "unpersisted-message", text: "Actual reply" };
    expect(await f.coordinator.recoverReply("parent", receipt)).toMatchObject({ state: "complete", reply: receipt });
    const file = JSON.parse(await readFile(join(f.root, "parent", "native-agent-coordination.json"), "utf8")) as { document: { jobs: Array<{ job: { state: string; reply?: NativeAgentMessageReceipt } }> } };
    expect(required(file.document.jobs).job).toMatchObject({ state: "complete", reply: receipt });
    expect(f.send).toHaveBeenCalledOnce();
  });
});

describe("native message concurrency and shared admission", () => {
  it("allows two different children to make progress concurrently", async () => {
    const f = await fixture(); f.records.set("child-two", metadata("child-two", "parent"));
    const gate = deferred(), entered: string[] = [];
    f.send.mockImplementation(async (_parent, childId, _text, _signal, turnId) => { entered.push(childId); await gate.promise; return { childId, turnId, text: childId }; });
    const one = await f.coordinator.message("parent", "child", { requestId: "parallel-one", text: "First" });
    const two = await f.coordinator.message("parent", "child-two", { requestId: "parallel-two", text: "Second" });
    try {
      await f.coordinator.tick("parent"); await vi.waitFor(() => expect(new Set(entered)).toEqual(new Set(["child", "child-two"])));
      expect(await f.coordinator.status("parent", one.id)).toMatchObject({ state: "sending" });
      expect(await f.coordinator.status("parent", two.id)).toMatchObject({ state: "sending" });
    } finally { gate.resolve(); }
    await Promise.all([f.coordinator.wait("parent", one.id), f.coordinator.wait("parent", two.id)]);
  });

  it("keeps messages to the same child serialized", async () => {
    const f = await fixture(); const gate = deferred();
    f.send.mockImplementationOnce(async (_parent, childId, _text, _signal, turnId) => { await gate.promise; return { childId, turnId, text: "First finished" }; });
    const one = await f.coordinator.message("parent", "child", { requestId: "same-child-one", text: "First" });
    const two = await f.coordinator.message("parent", "child", { requestId: "same-child-two", text: "Second" });
    try {
      await f.coordinator.tick("parent"); await vi.waitFor(() => expect(f.send).toHaveBeenCalledOnce());
      await f.coordinator.tick("parent"); expect((await f.coordinator.status("parent", two.id)).state).toBe("queued");
    } finally { gate.resolve(); }
    await f.coordinator.wait("parent", one.id); await f.coordinator.tick("parent");
    expect(await f.coordinator.wait("parent", two.id)).toMatchObject({ state: "complete" });
    expect(f.send).toHaveBeenCalledTimes(2);
  });

  it("leaves excess distinct-child jobs queued until the shared dispatch gate reports a slot", async () => {
    const f = await fixture(); f.records.set("child-two", metadata("child-two", "parent"));
    let slots = 1; const gate = deferred();
    f.options.canDispatchMessage = vi.fn(async () => { if (!slots) return false; slots--; return true; });
    f.send.mockImplementationOnce(async (_parent, childId, _text, _signal, turnId) => { await gate.promise; slots++; return { childId, turnId, text: "Slot released" }; });
    const one = await f.coordinator.message("parent", "child", { requestId: "capacity-one", text: "First" });
    const two = await f.coordinator.message("parent", "child-two", { requestId: "capacity-two", text: "Second" });
    try {
      await f.coordinator.tick("parent"); await vi.waitFor(() => expect(f.send).toHaveBeenCalledOnce());
      expect(await f.coordinator.status("parent", two.id)).toMatchObject({ state: "queued" });
    } finally { gate.resolve(); }
    await f.coordinator.wait("parent", one.id); await f.coordinator.tick("parent");
    expect(await f.coordinator.wait("parent", two.id)).toMatchObject({ state: "complete" });
  });

  it("keeps merges exclusive and prevents later messages from starving an earlier merge", async () => {
    const f = await fixture(); f.records.set("child-two", metadata("child-two", "parent")); f.records.set("child-three", metadata("child-three", "parent"));
    const messageGate = deferred(), previewGate = deferred();
    f.send.mockImplementation(async (_parent, childId, _text, _signal, turnId) => { if (childId !== "child-three") await messageGate.promise; return { childId, turnId, text: childId }; });
    f.inspect.mockImplementation(async () => { await previewGate.promise; return preview(); });
    const one = await f.coordinator.message("parent", "child", { requestId: "exclusive-one", text: "First" });
    const two = await f.coordinator.message("parent", "child-two", { requestId: "exclusive-two", text: "Second" });
    const merging = await f.coordinator.queueMerge("parent", "child", { requestId: "exclusive-merge" });
    const later = await f.coordinator.message("parent", "child-three", { requestId: "after-merge", text: "Later" });
    try {
      await f.coordinator.tick("parent"); await vi.waitFor(() => expect(f.send).toHaveBeenCalledTimes(2));
      expect(f.inspect).not.toHaveBeenCalled(); expect((await f.coordinator.status("parent", later.id)).state).toBe("queued");
    } finally { messageGate.resolve(); }
    await Promise.all([f.coordinator.wait("parent", one.id), f.coordinator.wait("parent", two.id)]);
    try {
      await f.coordinator.tick("parent"); await vi.waitFor(() => expect(f.inspect).toHaveBeenCalledOnce());
      await f.coordinator.tick("parent"); expect(f.send).toHaveBeenCalledTimes(2);
      expect((await f.coordinator.status("parent", later.id)).state).toBe("queued");
    } finally { previewGate.resolve(); }
    expect(await f.coordinator.wait("parent", merging.id)).toMatchObject({ state: "applied" });
    await f.coordinator.tick("parent"); expect(await f.coordinator.wait("parent", later.id)).toMatchObject({ state: "complete" });
  });

  function preDispatchRefusal() {
    const status: AgentForkStatus = { brainId: "parent", rootBrainId: "parent", enabled: true, maxConcurrent: 1, activeAgents: 1, capacity: 1,
      availableSlots: 0, allocationBytes: 1000, estimatedAgentBytes: 100, paused: false, canReduceAgents: true, policy: null, reason: "Shared slot is temporarily full" };
    const run = vi.fn(async () => { throw new Error("No native dispatch may run for this refusal fixture."); });
    const acquire = vi.fn(async () => { throw new AgentForkCapacityError(status); });
    const runner = new NativeAgentMessageRunner({ acquire, run, readConfig: async () => ({}), rootFor: () => "parent",
      consume: async () => { throw new Error("No output exists."); }, readMessage: async () => undefined });
    return { runner, run, acquire };
  }

  it("requeues only an exact privately issued pre-lease admission refusal, then admits the same job later", async () => {
    const f = await fixture(), refusal = preDispatchRefusal();
    f.send.mockImplementationOnce((parent, child, text, signal, request, current) => refusal.runner.send(parent, child, text, signal, request, current));
    const job = await f.coordinator.message("parent", "child", { requestId: "admission-race", text: "Find" });
    await f.coordinator.tick("parent");
    expect(await f.coordinator.wait("parent", job.id)).toMatchObject({ state: "queued", detail: expect.stringContaining("shared agent admission") });
    expect(refusal.run).not.toHaveBeenCalled(); expect(refusal.acquire).toHaveBeenCalledOnce();
    await f.coordinator.tick("parent"); expect(await f.coordinator.wait("parent", job.id)).toMatchObject({ state: "complete" });
    expect(f.send).toHaveBeenCalledTimes(2); await refusal.runner.close();
  });

  it("does not treat a named ordinary error or another job's admission proof as permission to retry", async () => {
    const f = await fixture(); const spoof = new Error("Unconfirmed work"); spoof.name = "NativeAgentAdmissionPending"; f.send.mockRejectedValue(spoof);
    const one = await f.coordinator.message("parent", "child", { requestId: "spoofed-marker", text: "Find" });
    await f.coordinator.tick("parent"); expect(await f.coordinator.wait("parent", one.id)).toMatchObject({ state: "interrupted" });
    await f.coordinator.tick("parent"); expect(f.send).toHaveBeenCalledOnce();
    const g = await fixture(), refusal = preDispatchRefusal();
    g.send.mockImplementation((parent, child, text, signal, request, current) => refusal.runner.send(parent, child, text, signal, `${request}-other`, current));
    const two = await g.coordinator.message("parent", "child", { requestId: "foreign-marker", text: "Find" });
    await g.coordinator.tick("parent"); expect(await g.coordinator.wait("parent", two.id)).toMatchObject({ state: "interrupted" });
    await g.coordinator.tick("parent"); expect(g.send).toHaveBeenCalledOnce(); await refusal.runner.close();
  });

  it("does not requeue when cancellation arrives after a genuine admission marker was issued", async () => {
    const f = await fixture(), refusal = preDispatchRefusal(), issued = deferred(), gate = deferred();
    f.send.mockImplementation(async (parent, child, text, signal, request, current) => {
      try { return await refusal.runner.send(parent, child, text, signal, request, current); }
      catch (error) { issued.resolve(); await gate.promise; throw error; }
    });
    const job = await f.coordinator.message("parent", "child", { requestId: "cancel-admission", text: "Find" });
    await f.coordinator.tick("parent"); await issued.promise;
    await f.coordinator.cancel("parent", job.id); gate.resolve();
    expect(await f.coordinator.wait("parent", job.id)).toMatchObject({ state: "cancelled", cancellationRequested: true });
    await f.coordinator.tick("parent"); expect(f.send).toHaveBeenCalledOnce(); expect(refusal.run).not.toHaveBeenCalled(); await refusal.runner.close();
  });
});
