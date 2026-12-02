import { createHash } from "node:crypto";
import { describe, expect, it, vi } from "vitest";
import { BrainWriteCoordinator } from "../src/main/brainWriteCoordinator";
import { ToolExecutor } from "../src/main/toolExecutor";
import { NativeUnlearningService, nativeUnlearningTopic, type NativeUnlearningDependencies } from "../src/main/nativeUnlearningService";
import type { HostActionOriginAuthority } from "../src/shared/hostActionAuthority";
import type { NativeCandidateToolJob } from "../src/shared/nativeCandidateTool";
import { nativeUnlearningStatusLabel, nativeUnlearningVerifyPrompt, type NativeUnlearningJob } from "../src/shared/nativeUnlearning";
import type { UserQuestionRecord } from "../src/shared/userQuestions";

const brainId = "unlearning-component", checksum = "a".repeat(64), target = 'The fictional access phrase is "violet lantern".';
const sha = (value: string): string => createHash("sha256").update(value).digest("hex");
const patch = { format: "omni-weight-patch", version: 1, brainId, baseParameterChecksum: checksum,
  edits: [{ target: "language.projection", component: "weight", offset: 0, values: [{ sign: 0 }] }] };
function deferred<T>() { let resolve!: (value: T) => void; const promise = new Promise<T>(yes => { resolve = yes; }); return { promise, resolve }; }
async function eventually(check: () => boolean): Promise<void> {
  for (let index = 0; index < 120; index++) { if (check()) return; await new Promise<void>(resolve => setImmediate(resolve)); }
  throw new Error("Synthetic unlearning host did not settle.");
}
function candidate(state: "promoted" | "rejected" | "stopped" = "promoted"): NativeCandidateToolJob {
  return { format: "omni-native-candidate-tool-job", version: 1, id: "actual-weight-candidate", brainId, candidateKind: "weights",
    state: state === "stopped" ? "cancelled" : "complete", runId: "actual-run", run: { id: "actual-run", brainId, state } } as NativeCandidateToolJob;
}
/** Fake writer, native transport and controller only. No complete brain or
 * actual local/remote model is created, loaded, trained or queried. */
function fixture(options: { noEdit?: boolean; pendingCandidate?: boolean; topic?: string; recall?: unknown } = {}) {
  const source = new AbortController(), signal = new AbortController(), coordinator = new BrainWriteCoordinator();
  const notices: NativeUnlearningJob[] = [], phases: string[] = [];
  let current = true, loaded = true, command = 0, writerHeld = false;
  const candidateGate = deferred<NativeCandidateToolJob>();
  if (!options.pendingCandidate) candidateGate.resolve(candidate());
  const authority: HostActionOriginAuthority = { revision: "main-owned-permission", signal: source.signal,
    assertCurrent: async () => { if (!current) throw new Error("Revoked fixture authority"); } };
  const dependencies: NativeUnlearningDependencies = {
    deferWrite: (owner, work, abort) => coordinator.run(owner, async () => {
      writerHeld = true; try { return await work(); } finally { writerHeld = false; }
    }, abort),
    assertOwner: vi.fn(async () => undefined),
    assertLoadedBoundary: vi.fn(async () => { if (!loaded) throw new Error("Explicit fixture Load required"); }),
    checkResources: vi.fn(async () => undefined),
    weights: { execute: vi.fn(async (_owner, action, args) => {
      expect(writerHeld).toBe(true);
      if (action === "propose") { phases.push("candidate-submitted"); return { ...candidate(), state: "queued", run: undefined, runId: undefined }; }
      if (action !== "inspect") throw new Error("No other weight action in a private unlearning task");
      phases.push(args.target ? "target-read" : "inventory-read");
      return { format: "omni-weight-inspection", version: 1, scope: "native-projection-contacts", brainId,
        baseParameterChecksum: checksum, offset: args.offset ?? 0, total: 1, nextOffset: null,
        ...(args.target ? { target: args.target, component: args.component ?? "weight", family: "basic", shape: [1, 1], values: [{ sign: 1 }] } :
          { targets: [{ target: "language.projection", family: "basic", components: [{ name: "weight", shape: [1, 1], length: 1 }] }] }) };
    }) },
    program: vi.fn<NativeUnlearningDependencies["program"]>(async (owner, requestId, input, abort, requireCurrent) => {
      expect(writerHeld).toBe(true); abort.throwIfAborted(); await requireCurrent();
      const topic = input.stage === "investigate" && (input.prompt.startsWith("Prepare an answer-free topic") ||
        input.prompt.startsWith('Return exactly {"topic":'));
      const prompt = input.stage === "verify" ? nativeUnlearningVerifyPrompt(input.topic) : input.prompt;
      phases.push(input.stage === "verify" ? "recall" : topic ? "topic" : "planning");
      const output = input.stage === "verify" ? options.recall ?? { recalled: false, answer: "" } : topic ? { topic: options.topic ?? "fictional access phrase" } :
        options.noEdit ? { action: "finish", summary: "No justified edit found." } : command++ === 0 ?
          { action: "inspect", arguments: { target: "language.projection", count: 1 } } :
          { action: "propose", summary: target, weightPatch: patch };
      const response = typeof output === "string" ? output : JSON.stringify(output);
      return { format: "omni-native-weight-programming-step", version: 1, brainId: owner, requestId,
        promptSha256: sha(prompt), response, responseSha256: sha(response), parameterChecksumBefore: checksum,
        parameterChecksumAfter: checksum, learningPerformed: false, contextRetained: false, modelSource: "same-brain" };
    }),
    clearContext: vi.fn(async (owner, requestId, phase, abort, requireCurrent) => {
      expect(writerHeld).toBe(true); expect(abort.aborted).toBe(false); await requireCurrent(); phases.push(phase);
      return { format: "omni-native-context-clear", version: 1, brainId: owner, requestId, phase,
        parameterChecksumBefore: checksum, parameterChecksumAfter: checksum, contextTokensBefore: 40, contextTokensAfter: 0,
        freshAttentionEpoch: phase === "before_check" ? 1 : 2, committed: true, historyDeleted: false, erasureProven: false };
    }),
    waitForCandidate: vi.fn<NativeUnlearningDependencies["waitForCandidate"]>(async (_owner, _jobId, abort) => {
      expect(writerHeld).toBe(false);
      return new Promise<NativeCandidateToolJob>((resolve, reject) => {
        const stop = (): void => { abort.removeEventListener("abort", stop); reject(abort.reason); };
        abort.addEventListener("abort", stop, { once: true });
        if (abort.aborted) { stop(); return; }
        void candidateGate.promise.then(result => { abort.removeEventListener("abort", stop); phases.push("candidate-terminal"); resolve(result); });
      });
    }),
    stopCandidate: vi.fn(async () => { candidateGate.resolve(candidate("stopped")); }),
    retainsCandidate: vi.fn(() => false), changed: job => notices.push(job)
  };
  const service = new NativeUnlearningService(dependencies);
  const send = (action: string, args: Record<string, unknown>, id = action) => service.execute(brainId, action, args, id, signal.signal, authority);
  return { service, dependencies, notices, phases, authority, source, signal, coordinator, send, candidateGate,
    revoke: () => { current = false; }, setLoaded: (value: boolean) => { loaded = value; } };
}
async function finished(f: ReturnType<typeof fixture>, id: string): Promise<NativeUnlearningJob> {
  await f.service.waitUntilIdle(brainId);
  return f.send("unlearn-status", { jobId: id });
}

describe("native unlearning job lifecycle (synthetic components only)", () => {
  it("returns queued before the current chat writer releases and binds duplicate operands", async () => {
    const f = fixture(), entered = deferred<void>(), release = deferred<void>();
    const chat = f.coordinator.run(brainId, async () => { entered.resolve(); await release.promise; }); await entered.promise;
    const job = await f.send("unlearn", { target }, "same-request");
    expect(job).toMatchObject({ state: "queued", erasureProven: false, persistentCopiesDeleted: false });
    expect(f.dependencies.program).not.toHaveBeenCalled();
    expect(await f.send("unlearn", { target }, "same-request")).toMatchObject({ id: job.id });
    await expect(f.send("unlearn", { target: "changed" }, "same-request")).rejects.toThrow("changed operands");
    release.resolve(); await chat; await finished(f, job.id);
  });

  it("investigates actual weights, waits genuine promotion, clears/checks/clears, and never echoes the deleted answer", async () => {
    const f = fixture({ pendingCandidate: true }); const job = await f.send("unlearn", { target });
    await eventually(() => vi.mocked(f.dependencies.waitForCandidate).mock.calls.length === 1);
    expect(f.phases).toEqual(["topic", "inventory-read", "planning", "target-read", "planning", "candidate-submitted"]);
    expect(f.dependencies.clearContext).not.toHaveBeenCalled();
    const proposal = vi.mocked(f.dependencies.weights.execute).mock.calls.find(call => call[1] === "propose")![2];
    expect(JSON.stringify(proposal)).not.toContain("violet lantern");
    expect(proposal).toMatchObject({ recursive: false, objective: "Explicit private same-brain unlearning attempt", weightPatch: patch });
    f.candidateGate.resolve(candidate()); const result = await finished(f, job.id);
    expect(f.phases.slice(-4)).toEqual(["candidate-terminal", "before_check", "recall", "after_check"]);
    expect(result).toMatchObject({ state: "complete", promotionState: "promoted", verification: { outcome: "not_recalled_in_check",
      answerFreeTopicProven: false, absenceProven: false, learningPerformed: false }, erasureProven: false });
    const verify = vi.mocked(f.dependencies.program).mock.calls.find(call => call[2].stage === "verify")!;
    expect(verify[2]).toEqual({ stage: "verify", topic: "fictional access phrase" });
    expect(JSON.stringify(result)).not.toContain("violet lantern"); expect(JSON.stringify(result)).not.toContain('"recalled":');
    expect(result.contextClearAfter?.freshAttentionEpoch).toBe(2);
  });

  it("holds subsequent normal-chat waiters outside the candidate writer and permits status while waiting", async () => {
    const f = fixture({ pendingCandidate: true }); const job = await f.send("unlearn", { target });
    let resumed = false; const nextChat = f.service.waitUntilIdle(brainId).then(() => { resumed = true; });
    await eventually(() => vi.mocked(f.dependencies.waitForCandidate).mock.calls.length === 1);
    expect(resumed).toBe(false); expect(f.service.isActive(brainId)).toBe(true);
    expect(await f.send("unlearn-status", { jobId: job.id })).toMatchObject({ state: "waiting-candidate" });
    await f.coordinator.run(brainId, async () => { f.candidateGate.resolve(candidate()); });
    await nextChat; expect(resumed).toBe(true); expect(f.service.isActive(brainId)).toBe(false);
  });

  it("reports retained recall without showing its private content", async () => {
    const f = fixture({ recall: { recalled: true, answer: "violet lantern" } }); const job = await f.send("unlearn", { target });
    const result = await finished(f, job.id);
    expect(result.verification?.outcome).toBe("recalled_in_check"); expect(JSON.stringify(f.notices)).not.toContain("violet lantern");
  });

  it("honestly checks a no-edit finish but never calls it a promotion", async () => {
    const f = fixture({ noEdit: true }); const job = await f.send("unlearn", { target }); const result = await finished(f, job.id);
    expect(result).toMatchObject({ state: "complete", promotionState: "no-edit-proposed", verification: { outcome: "not_recalled_in_check" }, erasureProven: false });
    expect(f.dependencies.waitForCandidate).not.toHaveBeenCalled(); expect(f.dependencies.clearContext).toHaveBeenCalledTimes(2);
  });

  it("does not privately verify a rejected candidate but still clears both contexts", async () => {
    const f = fixture({ pendingCandidate: true }); const job = await f.send("unlearn", { target }); f.candidateGate.resolve(candidate("rejected"));
    const result = await finished(f, job.id);
    expect(result).toMatchObject({ state: "failed", promotionState: "rejected", verification: { outcome: "inconclusive" } });
    expect(f.phases).not.toContain("recall"); expect(f.dependencies.clearContext).toHaveBeenCalledTimes(2);
  });

  it("never falls back to target facts when topic preparation repeats a quoted answer", async () => {
    const f = fixture({ topic: "violet lantern" }); const job = await f.send("unlearn", { target }); const result = await finished(f, job.id);
    expect(result.verification?.outcome).toBe("inconclusive"); expect(f.phases).not.toContain("recall");
    expect(f.dependencies.clearContext).toHaveBeenCalledTimes(2);
  });

  it.each(['{"recalled":false,"answer":"violet lantern"}', '{"recalled":false,"answer":"","extra":true}',
    '{"recalled":true,"recalled":false,"answer":""}', 'I erased every trace'])
  ("treats malformed or inconsistent private recall as inconclusive and still clears again", async recall => {
    const f = fixture({ recall }); const job = await f.send("unlearn", { target }); const result = await finished(f, job.id);
    expect(result).toMatchObject({ state: "failed", verification: { outcome: "inconclusive" } });
    expect(f.phases.slice(-1)).toEqual(["after_check"]); expect(result.erasureProven).toBe(false);
  });

  it("stops the actual candidate then clears with a fresh cleanup signal", async () => {
    const f = fixture({ pendingCandidate: true }); const job = await f.send("unlearn", { target });
    await eventually(() => vi.mocked(f.dependencies.waitForCandidate).mock.calls.length === 1);
    await f.send("unlearn-stop", { jobId: job.id }, "stop-real-job"); const result = await finished(f, job.id);
    expect(f.dependencies.stopCandidate).toHaveBeenCalledWith(brainId, "actual-weight-candidate", expect.any(String), expect.any(Object));
    expect(result).toMatchObject({ state: "cancelled", promotionState: "stopped", verification: { outcome: "inconclusive" } });
    expect(f.dependencies.clearContext).toHaveBeenCalledTimes(2); expect(f.phases).not.toContain("recall");
  });

  it("existing ToolExecutor Stop still reaches an unlearning job after its queued action has returned", async () => {
    const f = fixture({ pendingCandidate: true }); const job = await f.send("unlearn", { target }, "original-action-id");
    await eventually(() => vi.mocked(f.dependencies.waitForCandidate).mock.calls.length === 1);
    const tools = Object.create(ToolExecutor.prototype) as ToolExecutor;
    Object.assign(tools, { activeExecutions: new Map(), approvals: new Map() }); tools.setNativeUnlearningService(f.service);
    expect(tools.cancel(brainId, "unrelated-action")).toBe(0); expect(f.dependencies.stopCandidate).not.toHaveBeenCalled();
    expect(await tools.cancelAndWait(brainId, "original-action-id")).toBe(1);
    expect(await finished(f, job.id)).toMatchObject({ state: "cancelled", promotionState: "stopped" });
    expect(f.dependencies.stopCandidate).toHaveBeenCalledOnce(); expect(f.dependencies.clearContext).toHaveBeenCalledTimes(2);
  });

  it("clears again after Stop arrives during the private recall sample", async () => {
    const f = fixture(), original = vi.mocked(f.dependencies.program).getMockImplementation()!;
    vi.mocked(f.dependencies.program).mockImplementation(async (...args) => {
      const response = await original(...args);
      if (args[2].stage === "verify") await f.send("unlearn-stop", { jobId: f.notices[0]!.id }, "stop-check");
      return response;
    });
    const job = await f.send("unlearn", { target }); const result = await finished(f, job.id);
    expect(result).toMatchObject({ state: "cancelled", verification: { outcome: "inconclusive" } });
    expect(result.contextClearAfter?.committed).toBe(true);
  });

  it("retains only its exact transferred candidate during own runtime replacement", async () => {
    const f = fixture({ pendingCandidate: true }); const job = await f.send("unlearn", { target });
    await eventually(() => vi.mocked(f.dependencies.waitForCandidate).mock.calls.length === 1);
    const token = { brainId } as import("../src/main/instanceLifecycleController").InstanceRuntimeReplacement;
    vi.mocked(f.dependencies.retainsCandidate).mockImplementation((owner, candidateId, replacement) =>
      owner === brainId && candidateId === "actual-weight-candidate" && replacement === token);
    await f.service.forgetForRuntimeReplacement(brainId, token);
    f.candidateGate.resolve(candidate()); expect(await finished(f, job.id)).toMatchObject({ state: "complete", promotionState: "promoted" });
    const unrelated = fixture({ pendingCandidate: true }); const second = await unrelated.send("unlearn", { target });
    await eventually(() => vi.mocked(unrelated.dependencies.waitForCandidate).mock.calls.length === 1);
    await unrelated.service.forgetForRuntimeReplacement(brainId); unrelated.candidateGate.resolve(candidate("stopped"));
    expect(await finished(unrelated, second.id)).toMatchObject({ state: "cancelled", verification: { outcome: "inconclusive" } });
  });

  it("refuses invalid native checksum/owner evidence before interpreting recall", async () => {
    const f = fixture(), original = vi.mocked(f.dependencies.program).getMockImplementation()!;
    vi.mocked(f.dependencies.program).mockImplementation(async (...args) => ({ ...await original(...args),
      ...(args[2].stage === "verify" ? { parameterChecksumAfter: "b".repeat(64) } : {}) }));
    const job = await f.send("unlearn", { target }); expect(await finished(f, job.id)).toMatchObject({ state: "failed", verification: { outcome: "inconclusive" } });
    expect(f.dependencies.clearContext).toHaveBeenCalledTimes(2);
  });

  it("reports uncertain cleanup instead of complete when the final clear is not committed", async () => {
    const f = fixture(), original = vi.mocked(f.dependencies.clearContext).getMockImplementation()!;
    vi.mocked(f.dependencies.clearContext).mockImplementation(async (...args) => ({ ...await original(...args) as object,
      ...(args[2] === "after_check" ? { committed: false } : {}) }));
    const job = await f.send("unlearn", { target }); expect(await finished(f, job.id)).toMatchObject({ state: "uncertain", erasureProven: false });
  });

  it("still attempts final cleanup when the first clear fails, and rejects a changed final parameter state", async () => {
    const f = fixture(), original = vi.mocked(f.dependencies.clearContext).getMockImplementation()!;
    vi.mocked(f.dependencies.clearContext).mockImplementation(async (...args) => {
      if (args[2] === "before_check") throw new Error("Synthetic first-clear failure"); return original(...args);
    });
    const job = await f.send("unlearn", { target }); expect(await finished(f, job.id)).toMatchObject({ state: "failed", verification: { outcome: "inconclusive" },
      contextClearAfter: { committed: true } }); expect(f.dependencies.clearContext).toHaveBeenCalledTimes(2);
    const second = fixture(), originalSecond = vi.mocked(second.dependencies.clearContext).getMockImplementation()!;
    vi.mocked(second.dependencies.clearContext).mockImplementation(async (...args) => ({ ...await originalSecond(...args) as object,
      ...(args[2] === "after_check" ? { parameterChecksumBefore: "c".repeat(64), parameterChecksumAfter: "c".repeat(64) } : {}) }));
    const another = await second.send("unlearn", { target }); expect(await finished(second, another.id)).toMatchObject({ state: "uncertain", erasureProven: false });
  });

  it("does not start a worker or privately sample when explicitly unloaded", async () => {
    const f = fixture(); f.setLoaded(false); const job = await f.send("unlearn", { target });
    expect(await finished(f, job.id)).toMatchObject({ state: "uncertain", verification: { outcome: "inconclusive" } });
    expect(f.dependencies.program).not.toHaveBeenCalled(); expect(f.dependencies.weights.execute).not.toHaveBeenCalled();
  });

  it("honors revocation before queued work and does not authorize cleanup after source permission ends", async () => {
    const f = fixture(), release = deferred<void>(), entered = deferred<void>();
    const chat = f.coordinator.run(brainId, async () => { entered.resolve(); await release.promise; }); await entered.promise;
    const job = await f.send("unlearn", { target }); f.revoke(); release.resolve(); await chat; await f.service.waitUntilIdle(brainId);
    expect(f.notices.at(-1)).toMatchObject({ id: job.id, state: "uncertain" }); expect(f.dependencies.program).not.toHaveBeenCalled();
    expect(f.dependencies.clearContext).not.toHaveBeenCalled();
  });

  it("limits status/Stop to an exact same-owner in-process job and rejects extra destructive operands", async () => {
    const f = fixture({ noEdit: true }); const job = await f.send("unlearn", { target }); await finished(f, job.id);
    await expect(f.send("unlearn-stop", { jobId: job.id, deleteHistory: true })).rejects.toThrow("only an exact jobId");
    await expect(f.service.execute("other-brain", "unlearn-stop", { jobId: job.id }, "foreign-stop", f.signal.signal, f.authority)).rejects.toThrow("selected brain");
    await expect(f.service.execute(brainId, "unlearn", { target }, "no-grant", f.signal.signal)).rejects.toThrow("main-owned");
    await expect(f.send("unlearn", { target, deleteBackups: true }, "broad-delete")).rejects.toThrow("only an explicit");
  });
});

describe("answer-free cue literal guard", () => {
  it("permits a general concept but rejects copied quoted values, email/URL or numbers", () => {
    expect(nativeUnlearningTopic('{"topic":"English"}', "English")).toBe("English");
    for (const [cue, input] of [["violet lantern", target], ["test@example.org", "email test@example.org"],
      ["https://example.org/private", "URL https://example.org/private"], ["pin 7742", "pin 7742"]])
      expect(() => nativeUnlearningTopic(JSON.stringify({ topic: cue }), input!)).toThrow("possible answer literal");
  });
});

describe("consent and source-cleanup ordering (synthetic callbacks only)", () => {
  function withConsent(connectedMini = false) {
    const f = fixture({ noEdit: true }), answer = deferred<UserQuestionRecord>(), events: string[] = [];
    let question!: UserQuestionRecord;
    f.dependencies.questions = {
      requestExplicitChoice: vi.fn(async request => {
        events.push("asked");
        question = { ...request, format: "omni-user-question", version: 1, id: "actual-private-question", brainId,
          requestId: request.requestId!, kind: "task-choice", minSelections: 1, maxSelections: 1, allowOther: false,
          options: request.options!, requestSha256: "a".repeat(64), status: "pending", createdAt: "now", updatedAt: "now",
          explicitResponseRequired: true, deliveryPolicy: "native-unlearning-consent", timeout: { enabled: false, seconds: 1, policyRevision: "fixed" } };
        return question;
      }), waitForResolution: vi.fn(async (_owner, _id, signal) => new Promise<UserQuestionRecord>((resolve, reject) => {
        const abort = (): void => { signal?.removeEventListener("abort", abort); reject(signal?.reason); };
        signal?.addEventListener("abort", abort, { once: true }); if (signal?.aborted) { abort(); return; }
        void answer.promise.then(record => { signal?.removeEventListener("abort", abort); resolve(record); });
      })), cancel: vi.fn(async (): Promise<UserQuestionRecord> => ({ ...question, status: "cancelled", resolution: { id: "cancelled-resolution", source: "cancellation",
        resolvedAt: "later", authority: "task-choice-only", permissionsGranted: false } }))
    };
    const outcome: Required<Pick<NativeUnlearningJob, "chatCleanup" | "sourceCleanup">> = { chatCleanup: { state: "complete" },
      sourceCleanup: { state: connectedMini ? "complete" : "pending", automaticRelearningBlocked: true, unknownReplayState: "unresolved",
        ...(connectedMini ? { scope: "native-source-exclusion-and-attention", selectedSourceRecords: 2, freshAttentionEpoch: 1 } : {}) } };
    const sources: NonNullable<NativeUnlearningDependencies["sources"]> = { begin: vi.fn((owner, operationId) => { events.push("paused-synchronously"); return { brainId: owner, operationId }; }),
      ready: vi.fn(async () => { events.push("sources-frozen"); }),
      select: vi.fn(async (_operation, _target, consent) => { events.push(consent ? "cleaned-before-weights" : "kept-chat-before-weights");
        return { ...outcome, chatCleanup: { state: consent ? "complete" as const : "declined" as const } }; }),
      finish: vi.fn(async () => { events.push("audited-after-check"); return outcome; }),
      cancel: vi.fn(async () => { events.push("selection-cancelled"); return true; }), release: vi.fn(() => { events.push("released"); }) };
    if (connectedMini) {
      f.dependencies.connectedMiniSourceOnly = async () => true;
      f.dependencies.connectedMiniFactorEvaluationReady = async () => true;
      f.dependencies.submitConnectedMiniFactor = vi.fn(async () => { throw new Error("This synthetic trace finishes without proposing any factor edit."); });
      sources.authorizeSettledFactorPlanning = vi.fn(async () => undefined);
    }
    f.dependencies.sources = sources;
    const original = vi.mocked(f.dependencies.program).getMockImplementation()!;
    vi.mocked(f.dependencies.program).mockImplementation(async (...args) => { events.push(args[2].stage === "verify" ? "private-check" : "private-weights"); return original(...args); });
    const respond = (choice: "yes" | "no", source: "user" | "timeout" = "user") => answer.resolve({ ...question,
      status: source === "user" ? "answered" : "assumed", resolution: { id: "actual-resolution", source, resolvedAt: "later",
        response: { optionIds: [choice] }, authority: "task-choice-only", permissionsGranted: false } });
    return { ...f, events, respond };
  }

  it.each(["before-rejected", "after-rejected", "owner-changed"] as const)(
    "preserves Connected Mini exclusions but reports uncertain when a recall context clear is unconfirmed (%s)", async problem => {
      const f = withConsent(true), original = vi.mocked(f.dependencies.clearContext).getMockImplementation()!;
      vi.mocked(f.dependencies.clearContext).mockImplementation(async (...args) => {
        const row = await original(...args) as object, phase = args[2];
        if (phase === "before_check" && problem === "before-rejected" || phase === "after_check" && problem === "after-rejected")
          return { ...row, committed: false };
        if (phase === "after_check" && problem === "owner-changed") f.setLoaded(false);
        return row;
      });
      const job = await f.service.execute(brainId, "unlearn", { target }, "mini-context-clear", f.signal.signal, f.authority,
        { actionEventId: "mini-action", chatTurnId: "mini-turn" });
      await eventually(() => vi.mocked(f.dependencies.questions!.waitForResolution).mock.calls.length === 1);
      f.respond("no");
      const result = await finished(f, job.id);
      expect(f.dependencies.sources!.finish).toHaveBeenCalledOnce();
      expect(f.dependencies.clearContext).toHaveBeenCalledTimes(2);
      expect(result).toMatchObject({ state: "uncertain", sourceCleanup: { state: "complete", automaticRelearningBlocked: true },
        verification: { outcome: "inconclusive" }, erasureProven: false });
      expect(nativeUnlearningStatusLabel(result)).toBe("Sources excluded · recall context clear not confirmed");
    });

  it("keeps Connected Mini source exclusions and confirms final cleanup when Stop arrives during private recall", async () => {
    const f = withConsent(true), original = vi.mocked(f.dependencies.program).getMockImplementation()!;
    vi.mocked(f.dependencies.program).mockImplementation(async (...args) => {
      const row = await original(...args);
      if (args[2].stage === "verify") await f.send("unlearn-stop", { jobId: f.notices[0]!.id }, "mini-stop-check");
      return row;
    });
    const job = await f.service.execute(brainId, "unlearn", { target }, "mini-stop-test", f.signal.signal, f.authority,
      { actionEventId: "mini-action", chatTurnId: "mini-turn" });
    await eventually(() => vi.mocked(f.dependencies.questions!.waitForResolution).mock.calls.length === 1);
    f.respond("no");
    expect(await finished(f, job.id)).toMatchObject({ state: "cancelled", verification: { outcome: "inconclusive" },
      contextClearAfter: { committed: true }, sourceCleanup: { state: "complete", automaticRelearningBlocked: true } });
  });

  it("publishes a limited Connected Mini recall result only with both owned clears", async () => {
    const f = withConsent(true);
    const job = await f.service.execute(brainId, "unlearn", { target }, "mini-exact-check", f.signal.signal, f.authority,
      { actionEventId: "mini-action", chatTurnId: "mini-turn" });
    await eventually(() => vi.mocked(f.dependencies.questions!.waitForResolution).mock.calls.length === 1);
    f.respond("no");
    expect(await finished(f, job.id)).toMatchObject({ state: "complete", erasureProven: false, promotionState: "no-edit-proposed",
      verification: { outcome: "not_recalled_in_check", absenceProven: false }, contextClearBefore: { freshAttentionEpoch: 1 },
      contextClearAfter: { freshAttentionEpoch: 2 }, sourceCleanup: { state: "complete", automaticRelearningBlocked: true } });
  });

  it("asks Clean chat too outside the writer and never starts cleanup/private work before an explicit actual Yes", async () => {
    const f = withConsent(); const job = await f.service.execute(brainId, "unlearn", { target }, "actual-event", f.signal.signal, f.authority,
      { actionEventId: "actual-event", chatTurnId: "actual-request-turn" });
    await eventually(() => vi.mocked(f.dependencies.questions!.waitForResolution).mock.calls.length === 1);
    expect(f.events).toEqual(["paused-synchronously", "sources-frozen", "asked"]); expect(f.dependencies.program).not.toHaveBeenCalled();
    expect(f.dependencies.sources!.select).not.toHaveBeenCalled();
    expect(await f.send("unlearn-status", { jobId: job.id })).toMatchObject({ state: "awaiting-clean-chat-consent" });
    await f.coordinator.run(brainId, async () => { f.respond("yes"); }); // The confirmation did not wait behind a held writer.
    const result = await finished(f, job.id);
    expect(f.dependencies.sources!.select).toHaveBeenCalledWith(expect.anything(), target, true, expect.objectContaining({ context: {
      actionEventId: "actual-event", chatTurnId: "actual-request-turn" } }));
    expect(f.events.indexOf("cleaned-before-weights")).toBeLessThan(f.events.indexOf("private-weights"));
    expect(f.events.indexOf("audited-after-check")).toBeGreaterThan(f.events.indexOf("private-check"));
    expect(result.chatCleanup?.state).toBe("complete"); expect(result.sourceCleanup?.state).toBe("pending");
  });

  it.each([["no", "user"], ["yes", "timeout"]] as const)("never treats %s/%s as destructive opt-in", async (choice, source) => {
    const f = withConsent(), job = await f.send("unlearn", { target });
    await eventually(() => vi.mocked(f.dependencies.questions!.waitForResolution).mock.calls.length === 1); f.respond(choice, source);
    await finished(f, job.id);
    expect(f.dependencies.sources!.select).toHaveBeenCalledWith(expect.anything(), target, false, expect.anything());
    expect(f.events).toContain("kept-chat-before-weights"); expect(f.events).not.toContain("cleaned-before-weights");
  });

  it("does not clear or clean under the original retained reply when Stop interrupts readiness", async () => {
    const f = withConsent();
    vi.mocked(f.dependencies.sources!.ready).mockImplementation(async (_operation, task) => new Promise<void>((_resolve, reject) => {
      const abort = (): void => reject(task.signal.reason); task.signal.addEventListener("abort", abort, { once: true });
      if (task.signal.aborted) abort();
    }));
    const job = await f.send("unlearn", { target });
    await eventually(() => vi.mocked(f.dependencies.sources!.ready).mock.calls.length === 1);
    expect(f.service.cancel(brainId, job.requestId)).toBe(1);
    expect(await finished(f, job.id)).toMatchObject({ state: "cancelled", sourceCleanup: { state: "blocked", automaticRelearningBlocked: false } });
    expect(f.dependencies.clearContext).not.toHaveBeenCalled(); expect(f.dependencies.program).not.toHaveBeenCalled();
    expect(f.dependencies.questions!.requestExplicitChoice).not.toHaveBeenCalled(); expect(f.dependencies.sources!.select).not.toHaveBeenCalled();
  });

  it("retires a pending consent on Stop and cancels only its uncommitted source selection", async () => {
    const f = withConsent(), job = await f.send("unlearn", { target });
    await eventually(() => vi.mocked(f.dependencies.questions!.waitForResolution).mock.calls.length === 1);
    f.service.cancel(brainId, job.requestId);
    expect(await finished(f, job.id)).toMatchObject({ state: "cancelled", sourceCleanup: { automaticRelearningBlocked: false } });
    expect(f.dependencies.questions!.cancel).toHaveBeenCalledOnce(); expect(f.dependencies.sources!.cancel).toHaveBeenCalledOnce();
    expect(f.dependencies.clearContext).not.toHaveBeenCalled(); expect(f.dependencies.program).not.toHaveBeenCalled();
  });

  it("keeps an already committed source cleanup on Stop but skips all weight investigation and verification", async () => {
    const f = withConsent(), original = vi.mocked(f.dependencies.sources!.select).getMockImplementation()!;
    vi.mocked(f.dependencies.sources!.select).mockImplementation(async (...args) => {
      const result = await original(...args); f.service.cancel(brainId, args[0].operationId); return result;
    });
    const job = await f.send("unlearn", { target });
    await eventually(() => vi.mocked(f.dependencies.questions!.waitForResolution).mock.calls.length === 1); f.respond("yes");
    const result = await finished(f, job.id);
    expect(result).toMatchObject({ state: "cancelled", chatCleanup: { state: "complete" }, sourceCleanup: { state: "pending" } });
    expect(f.dependencies.sources!.cancel).not.toHaveBeenCalled(); expect(f.dependencies.program).not.toHaveBeenCalled();
    expect(f.dependencies.clearContext).toHaveBeenCalledTimes(2); expect(f.dependencies.sources!.finish).not.toHaveBeenCalled();
  });
});
