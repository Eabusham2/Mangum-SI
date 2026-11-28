import { mkdir, mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EvolutionController, type EvolutionToolExecutor } from "../src/main/evolutionController";
import type { BrainRepository } from "../src/main/brainRepository";
import type { EngineRequestContext, EngineSupervisor } from "../src/main/engineSupervisor";
import type { HostActionOriginAuthority } from "../src/shared/hostActionAuthority";
import type { EvolutionStartRequest, ToolPermissionLevel } from "../src/shared/types";
import { withBrainWrite } from "../src/main/brainWriteCoordinator";
import { AUTONOMOUS_PRACTICE_REQUIRED_CHECKS } from "../src/shared/autonomousPractice";
import { practiceCompletionReceipt } from "./fixtures/autonomousPractice";

const brainId = "synthetic-controller-owner";
const sha = (char: string) => char.repeat(64);
const syntheticCandidate = "b".repeat(32);
const directCoreNap = { placement: "existing-native-core", modelTopologyPreserved: true, addedMemoryLayerCount: 0,
  existingParametersUpdated: true, targetPaths: ["decoder.blocks.0.feed_forward.down", "decoder.blocks.0.feed_forward.up", "decoder.output_projection"],
  timescales: { completed: true, scope: "nap-only", mechanism: "accumulated-native-gradients",
    ordinaryLearningChanged: false, recyclingPerformed: false,
    groups: [{ groupId: "fast", period: 1, targetIndices: [2] }, { groupId: "slow", period: 4, targetIndices: [0, 1] }] } };
const requiredChecks = ["integrity", "architectureCompatible", "resources", "ternaryCoverage", "objectiveNonRegression", "capabilityRetention",
  "neuralRetention", "changed", "heldOutToken", "heldOutModality", "heldOutTool", "heldOutResources", "statisticallySupportedImprovement"];
const request: EvolutionStartRequest = { brainId, candidateKind: "neural", objective: "Synthetic no-model routing test", texts: [" first \n", "", "second"],
  epochs: 2, learningRate: 0.0001, latentReplay: false, objectives: ["retain exact objective text "], recursive: false };
const roots: string[] = [];
afterEach(async () => { await Promise.all(roots.splice(0).map(root => rm(root, { recursive: true, force: true }))); });
async function fixture(permission: ToolPermissionLevel, loadedTransport = true, weightPermission?: ToolPermissionLevel) {
  const directory = await mkdtemp(join(tmpdir(), "omni-native-candidate-controller-")); roots.push(directory);
  const root = join(directory, brainId); await mkdir(root);
  const origin = new AbortController(); let current = true;
  const authority: HostActionOriginAuthority = { revision: "current-private-runtime-lease", signal: origin.signal,
    assertCurrent: vi.fn(async () => { if (!current) throw new Error("Module lease revoked"); }) };
  const repository = { brainDirectory: () => root, get: vi.fn(async () => ({ id: brainId, concepts: {}, journal: [], updatedAt: "2026-10-15T12:00:00Z",
    toolPermissions: [{ toolId: "source.self-modify", level: permission }, ...(weightPermission ? [{ toolId: "brain.weights", level: weightPermission }] : [])] })), recentConversationEvidence: vi.fn(async () => []) } as unknown as BrainRepository;
  const tools = { execute: vi.fn(), cancel: vi.fn(() => 0) } as unknown as EvolutionToolExecutor;
  const proposal = { id: syntheticCandidate, status: "ready", benchmarkSha256: sha("c"), baselineManifestSha256: sha("d"),
    parentParameterChecksum: sha("e"), parentStateChecksum: sha("f"), candidateParameterChecksum: sha("1"), candidateStateChecksum: sha("2"), candidateDiffSha256: sha("3"),
    sourceIds: [], objectives: [] };
  const evaluated = { candidateId: syntheticCandidate, status: "evaluated", passed: true, checks: Object.fromEntries(requiredChecks.map(name => [name, true])),
    benchmarkSha256: sha("c"), evaluationSha256: sha("4"), failures: [] };
  const promoted = { promoted: true, candidateId: syntheticCandidate, stateChecksumBefore: sha("f"), stateChecksumAfter: sha("2"), rollbackAvailable: true };
  const requestNative = vi.fn(async (method: string, _params: Record<string, unknown>, _timeout: number, _signal: AbortSignal, context: EngineRequestContext) => {
    await context.beforeDispatch?.();
    if (method === "evolution.propose") return proposal;
    if (method === "evolution.evaluate") return evaluated;
    if (method === "evolution.promote") return promoted;
    throw new Error(`Unscoped/unsupported synthetic RPC ${method}`);
  });
  const genericRequest = vi.fn(async () => { throw new Error("Generic request could silently start a worker"); });
  const controller = new EvolutionController(repository, tools, { request: genericRequest,
    ...(loadedTransport ? { requestLoadedNativeCandidate: requestNative } : {}) } as unknown as Pick<EngineSupervisor, "request">);
  return { root, repository, controller, requestNative, genericRequest, proposal, evaluated, promoted, authority, origin, tools, setCurrent: (value: boolean) => { current = value; },
    archive: async () => JSON.parse(await readFile(join(root, "evolution", "archive.json"), "utf8")) as { runs: unknown[]; candidates: Array<Record<string, unknown>> } };
}

describe("authorized native candidate Controller hooks (synthetic RPC only)", () => {
  it("keeps direct GUI Nap auto evaluation and promotion on the loaded-only transport", async () => {
    const f = await fixture("auto");
    Object.assign(f.proposal, { nap: { ...directCoreNap, method: "google-sleep-v2", completed: true, sameBrain: true,
      finalHoldoutsUntouched: true, consolidation: { completed: true }, dreaming: { completed: true } } });
    const run = await f.controller.start({ brainId, candidateKind: "neural", objective: "Nap", nap: true });
    expect(run.state).toBe("promoted");
    expect(f.requestNative.mock.calls.map(call => call[0])).toEqual(["evolution.propose", "evolution.evaluate", "evolution.promote"]);
    for (const call of f.requestNative.mock.calls) expect(call[1].nap).toBe(true);
    expect(f.genericRequest).not.toHaveBeenCalled();
  });

  it("does not cold-load a Nap owner for later manual approval after unloading", async () => {
    const f = await fixture("ask");
    Object.assign(f.proposal, { nap: { ...directCoreNap, method: "google-sleep-v2", completed: true, sameBrain: true,
      finalHoldoutsUntouched: true, consolidation: { completed: true }, dreaming: { completed: true } } });
    const run = await f.controller.start({ brainId, candidateKind: "neural", objective: "Nap", nap: true });
    f.requestNative.mockImplementation(async () => { throw new Error("Native owner is unloaded"); });
    const result = await f.controller.approve({ brainId, candidateId: run.candidateIds[0]! });
    expect(result.state).toBe("rejected");
    expect(result.error).toContain("Native owner is unloaded");
    expect(f.requestNative.mock.calls.map(call => call[0])).toEqual(["evolution.propose", "evolution.evaluate", "evolution.reject"]);
    for (const call of f.requestNative.mock.calls) expect(call[1].nap).toBe(true);
    expect(f.genericRequest).not.toHaveBeenCalled();
  });

  it("can stop a UI Nap waiting behind a chat writer without starting or cancelling a worker", async () => {
    const f = await fixture("ask");
    let release!: () => void;
    const gate = new Promise<void>(resolve => { release = resolve; });
    const writer = withBrainWrite(f.repository, brainId, () => gate);
    const pending = f.controller.start({ brainId, candidateKind: "neural", objective: "Nap", nap: true });
    let runId: string | undefined;
    try {
      for (let attempt = 0; attempt < 200 && !runId; attempt++) {
        await new Promise<void>(resolve => setTimeout(resolve, 2));
        try { runId = ((await f.archive()).runs[0] as { id?: string } | undefined)?.id; } catch { /* creation in progress */ }
      }
      expect(runId).toBeTruthy();
      expect(f.requestNative).not.toHaveBeenCalled();
      const stopped = await f.controller.stop(brainId, runId!);
      expect(stopped.state).toBe("stopped");
      expect(["stopping", "stopped"]).toContain((await pending).state);
      expect(f.requestNative).not.toHaveBeenCalled();
      expect(f.genericRequest).not.toHaveBeenCalled();
    } finally { release(); await writer; }
  });

  it("forwards and archives Nap explicitly without falling back to latent replay", async () => {
    const f = await fixture("ask");
    Object.assign(f.proposal, { nap: { ...directCoreNap, method: "google-sleep-v2", completed: true, sameBrain: true,
      finalHoldoutsUntouched: true, consolidation: { completed: true }, dreaming: { completed: true } } });
    const run = await f.controller.startAuthorized({ brainId, candidateKind: "neural", objective: "Nap", nap: true },
      { authority: f.authority });
    expect(run.state).toBe("experimenting");
    expect(f.requestNative.mock.calls.map(call => call[0])).toEqual(["evolution.propose"]);
    expect(f.requestNative.mock.calls[0]?.[1]).toMatchObject({ nap: true, latentReplay: false });
    expect((await f.archive()).candidates[0]).toMatchObject({ continuationRequest: { nap: true, latentReplay: false },
      workerSnapshot: { nap: { method: "google-sleep-v2", completed: true } } });
    expect(f.tools.execute).not.toHaveBeenCalled();
  });

  it("rejects an old worker's ordinary replay receipt instead of claiming Nap completed", async () => {
    const f = await fixture("auto");
    const run = await f.controller.startAuthorized({ brainId, candidateKind: "neural", objective: "Nap", nap: true },
      { authority: f.authority });
    expect(run).toMatchObject({ state: "failed", error: expect.stringMatching(/did not complete the Nap methodology/) });
    expect(f.requestNative.mock.calls.map(call => call[0])).toEqual(["evolution.propose"]);
  });

  it("rejects the old added-memory Nap pipeline before evaluation or promotion", async () => {
    const f = await fixture("auto");
    Object.assign(f.proposal, { nap: { method: "google-sleep-v2", completed: true, sameBrain: true,
      finalHoldoutsUntouched: true, consolidation: { completed: true }, dreaming: { completed: true } } });
    const run = await f.controller.start({ brainId, candidateKind: "neural", objective: "Nap", nap: true });
    expect(run).toMatchObject({ state: "failed", error: expect.stringContaining("existing brain parameters") });
    expect(f.requestNative.mock.calls.map(call => call[0])).toEqual(["evolution.propose"]);
  });

  it("rejects an older direct-core worker without the requested Nap-only schedules", async () => {
    const f = await fixture("auto");
    Object.assign(f.proposal, { nap: { ...directCoreNap, timescales: undefined, method: "google-sleep-v2",
      completed: true, sameBrain: true, finalHoldoutsUntouched: true,
      consolidation: { completed: true }, dreaming: { completed: true } } });
    const run = await f.controller.start({ brainId, candidateKind: "neural", objective: "Nap", nap: true });
    expect(run).toMatchObject({ state: "failed", error: expect.stringContaining("Nap-only update schedules") });
    expect(f.requestNative.mock.calls.map(call => call[0])).toEqual(["evolution.propose"]);
  });

  it("retains real run/candidate IDs, exact declared native arrays and scoped RPC without source commands or list-triggered Load", async () => {
    const f = await fixture("ask"), ids = vi.fn();
    const run = await f.controller.startAuthorized(request, { authority: f.authority, onRunCreated: ids });
    expect(run).toMatchObject({ state: "experimenting", candidateKind: "neural" });
    expect(ids).toHaveBeenCalledWith(run.id, run.candidateIds[0]);
    expect(f.requestNative.mock.calls.map(call => call[0])).toEqual(["evolution.propose"]);
    expect(f.requestNative.mock.calls[0]?.[1]).toMatchObject({ jobId: run.id, texts: request.texts, objectives: request.objectives, epochs: 2, learningRate: 0.0001 });
    expect(f.requestNative.mock.calls[0]?.[3]).toBe(f.origin.signal);
    expect(f.requestNative.mock.calls[0]?.[4]).toMatchObject({ requestId: run.id, owner: "evolution", brainId });
    expect(f.tools.execute).not.toHaveBeenCalled();
    expect(f.genericRequest).not.toHaveBeenCalled();
    expect(await f.controller.nativeToolRun(brainId, run.id)).toMatchObject({ id: run.id });
    expect(f.requestNative).toHaveBeenCalledTimes(1);
  });

  it("rechecks exact live authority after evaluation before automatic promotion", async () => {
    const f = await fixture("auto");
    f.requestNative.mockImplementation(async method => {
      if (method === "evolution.propose") return f.proposal;
      if (method === "evolution.evaluate") { f.setCurrent(false); return f.evaluated; }
      throw new Error(`Unexpected RPC ${method}`);
    });
    const run = await f.controller.startAuthorized(request, { authority: f.authority });
    expect(run).toMatchObject({ state: "failed", error: "Module lease revoked" });
    expect(f.requestNative.mock.calls.map(call => call[0])).toEqual(["evolution.propose", "evolution.evaluate"]);
    expect(f.requestNative.mock.calls[1]?.[3]).toBe(f.origin.signal);
    expect(f.requestNative.mock.calls[1]?.[4]).toMatchObject({ requestId: `${run.id}.evaluate` });
    expect((await f.archive()).candidates[0]).toMatchObject({ evaluations: [{ passed: true }], state: "failed" });
  });

  it("keeps an actual promoted synthetic receipt after late revoke and persists exact pending ordinary reassessment/error", async () => {
    const f = await fixture("full"), deferredEvents = vi.fn(), learned = vi.fn(async () => undefined);
    f.controller.setRecursiveReassessmentHandler(learned);
    f.requestNative.mockImplementation(async method => {
      if (method === "evolution.propose") return f.proposal;
      if (method === "evolution.evaluate") return f.evaluated;
      if (method === "evolution.promote") { f.setCurrent(false); return f.promoted; }
      throw new Error(`Unexpected RPC ${method}`);
    });
    const run = await f.controller.startAuthorized({ ...request, recursive: true }, { authority: f.authority, deferReassessment: deferredEvents });
    expect(run.state).toBe("promoted"); expect(learned).not.toHaveBeenCalled(); expect(deferredEvents).toHaveBeenCalledTimes(1);
    const candidateId = run.candidateIds[0]!;
    let candidate = (await f.archive()).candidates[0]!;
    expect(candidate).toMatchObject({ state: "promoted", pendingReassessment: { format: "omni-observed-evolution-reassessment", brainId,
      parentCandidateId: candidateId, workerCandidateId: syntheticCandidate, configuration: { ...request, recursive: true } } });
    await expect(f.controller.deliverNativeToolReassessment(brainId, candidateId, { loadedOnly: true, signal: f.origin.signal, assertCurrent: () => f.authority.assertCurrent() })).rejects.toThrow("Module lease revoked");
    candidate = (await f.archive()).candidates[0]!;
    expect(candidate).toMatchObject({ state: "promoted", recursiveError: "Observed reassessment remains pending: Module lease revoked", pendingReassessment: { parentCandidateId: candidateId } });
    expect(learned).not.toHaveBeenCalled();
    expect(f.requestNative.mock.calls.map(call => call[0])).toEqual(["evolution.propose", "evolution.evaluate", "evolution.promote"]);
  });

  it("fails honestly without a loaded-only transport rather than falling back to generic cold-start requests", async () => {
    const f = await fixture("ask", false);
    const run = await f.controller.startAuthorized(request, { authority: f.authority });
    expect(run).toMatchObject({ state: "failed", error: "The loaded-only native candidate transport is unavailable; no worker will be started." });
    expect(f.genericRequest).not.toHaveBeenCalled(); expect(f.requestNative).not.toHaveBeenCalled();
  });
});

describe("autonomous practice uses existing permissioned loaded candidate lifecycle", () => {
  const practiceRequest: EvolutionStartRequest = { brainId, candidateKind: "neural", objective: "Private whole-task practice", practice: true };
  const configure = (f: Awaited<ReturnType<typeof fixture>>) => {
    Object.assign(f.proposal, { candidateType: "neural", practice: practiceCompletionReceipt(), practiceTrainingProofSha256: sha("a") });
    Object.assign(f.evaluated, { checks: Object.fromEntries(AUTONOMOUS_PRACTICE_REQUIRED_CHECKS.map(name => [name, true])), practiceTrainingProofSha256: sha("a") });
  };
  it("forwards practice without replay, then requires whole-task checks and exact proof for automatic promotion", async () => {
    const f = await fixture("auto"); configure(f);
    const run = await f.controller.start(practiceRequest);
    expect(run.state).toBe("promoted");
    expect(f.requestNative.mock.calls.map(call => call[0])).toEqual(["evolution.propose", "evolution.evaluate", "evolution.promote"]);
    for (const call of f.requestNative.mock.calls) expect(call[1].practice).toBe(true);
    expect(f.requestNative.mock.calls[0]![1]).toMatchObject({ texts: [], sourceIds: [], latentReplay: false });
    expect(f.genericRequest).not.toHaveBeenCalled(); expect(f.tools.execute).not.toHaveBeenCalled();
    expect((await f.archive()).candidates[0]).toMatchObject({ continuationRequest: { practice: true, latentReplay: false },
      benchmarkDomains: expect.arrayContaining(["whole-task-strict-success"]), state: "promoted" });
  });
  it("does not accept ordinary or partial worker receipts as autonomous practice", async () => {
    const f = await fixture("auto");
    const run = await f.controller.start(practiceRequest);
    expect(run.state).toBe("failed"); expect(run.error).toContain("practice receipt");
    expect(f.requestNative.mock.calls.map(call => call[0])).toEqual(["evolution.propose"]);
    expect(f.genericRequest).not.toHaveBeenCalled();
  });
  it("cannot publish with old geometry checks or a changed practice proof", async () => {
    for (const mismatch of ["checks", "proof"]) {
      const f = await fixture("auto"); configure(f);
      if (mismatch === "checks") f.evaluated.checks = Object.fromEntries(requiredChecks.map(name => [name, true]));
      else Object.assign(f.evaluated, { practiceTrainingProofSha256: sha("9") });
      const run = await f.controller.start(practiceRequest);
      expect(run.state).toBe("rejected");
      expect(f.requestNative.mock.calls.map(call => call[0])).not.toContain("evolution.promote");
      expect(f.genericRequest).not.toHaveBeenCalled();
    }
  });
  it("honors Off and never starts a missing/unloaded transport", async () => {
    const off = await fixture("off");
    await expect(off.controller.start(practiceRequest)).rejects.toThrow("disabled");
    expect(off.requestNative).not.toHaveBeenCalled();
    const missing = await fixture("ask", false);
    const run = await missing.controller.start(practiceRequest);
    expect(run).toMatchObject({ state: "failed", error: expect.stringContaining("loaded-only") });
    expect(missing.genericRequest).not.toHaveBeenCalled();
  });
  it("can cancel an explicit queued practice before acquiring the existing writer", async () => {
    const f = await fixture("ask"); configure(f);
    let release!: () => void;
    const gate = new Promise<void>(resolve => { release = resolve; });
    const writer = withBrainWrite(f.repository, brainId, () => gate);
    const pending = f.controller.start(practiceRequest);
    let runId: string | undefined;
    try {
      for (let attempt = 0; attempt < 200 && !runId; attempt++) {
        await new Promise<void>(resolve => setTimeout(resolve, 2));
        try { runId = ((await f.archive()).runs[0] as { id?: string } | undefined)?.id; } catch { /* archive being written */ }
      }
      expect(runId).toBeTruthy();
      expect((await f.controller.stop(brainId, runId!)).state).toBe("stopped");
      expect(["stopping", "stopped"]).toContain((await pending).state);
      expect(f.requestNative).not.toHaveBeenCalled(); expect(f.genericRequest).not.toHaveBeenCalled();
    } finally { release(); await writer; }
  });
  it("keeps no-op discovery rejected without pretending to evaluate or promote", async () => {
    const f = await fixture("auto"); configure(f);
    Object.assign(f.proposal, { status: "rejected", reason: "No verified update", candidateParameterChecksum: sha("e"),
      practice: { ...practiceCompletionReceipt(), finalParameterSha256: sha("e"), completed: false, reason: "No verified update", nativeUpdate: null } });
    const run = await f.controller.start(practiceRequest);
    expect(run).toMatchObject({ state: "rejected", error: "No verified update" });
    expect(f.requestNative.mock.calls.map(call => call[0])).toEqual(["evolution.propose"]);
  });
  it("manual review stays loaded-only after the owner unloads", async () => {
    const f = await fixture("ask"); configure(f);
    const run = await f.controller.start(practiceRequest);
    f.requestNative.mockImplementation(async () => { throw new Error("Native owner is unloaded"); });
    const result = await f.controller.approve({ brainId, candidateId: run.candidateIds[0]! });
    expect(result.state).toBe("rejected"); expect(result.error).toContain("unloaded");
    for (const call of f.requestNative.mock.calls) expect(call[1].practice).toBe(true);
    expect(f.genericRequest).not.toHaveBeenCalled();
  });
});

const weightRequest: EvolutionStartRequest = {
  brainId, candidateKind: "weights", objective: "Synthetic direct logical edit", recursive: false,
  weightPatch: { format: "omni-weight-patch", version: 1, brainId, baseParameterChecksum: sha("e"),
    edits: [{ target: "model.layers.0.attention", component: "weight", offset: 0, values: [{ sign: 1 }] }] }
};
describe("weight candidates use their own default-on capability and protected existing evaluator", () => {
  it("allows Auto weight editing with source modification Off and forwards exact patches without training fallback", async () => {
    const f = await fixture("off", true, "auto");
    Object.assign(f.proposal, { candidateType: "weights", directPatchCompleted: true });
    const run = await f.controller.startAuthorized(weightRequest, { authority: f.authority });
    expect(run).toMatchObject({ state: "promoted", candidateKind: "weights" });
    expect(f.requestNative.mock.calls.map(call => call[0])).toEqual(["evolution.propose", "evolution.evaluate", "evolution.promote"]);
    expect(f.requestNative.mock.calls[0]![1]).toMatchObject({ weightPatch: weightRequest.weightPatch, latentReplay: false, texts: [], sourceIds: [] });
    expect(f.genericRequest).not.toHaveBeenCalled(); expect(f.tools.execute).not.toHaveBeenCalled();
    expect((await f.archive()).candidates[0]).toMatchObject({ continuationRequest: weightRequest, promotionPolicy: "auto" });
  });

  it("honors explicit weight Off even when source modification has Full Authority", async () => {
    const f = await fixture("full", true, "off");
    await expect(f.controller.startAuthorized(weightRequest, { authority: f.authority })).rejects.toThrow("disabled");
    expect(f.requestNative).not.toHaveBeenCalled(); expect(f.genericRequest).not.toHaveBeenCalled();
  });

  it("holds Ask promotion until the explicit existing approve path and never cold-loads on review", async () => {
    const f = await fixture("off", true, "ask");
    Object.assign(f.proposal, { candidateType: "weights", directPatchCompleted: true });
    const run = await f.controller.startAuthorized(weightRequest, { authority: f.authority });
    expect(run.state).toBe("experimenting"); expect(f.requestNative).toHaveBeenCalledOnce();
    const candidate = await f.controller.approve({ brainId, candidateId: run.candidateIds[0]! });
    expect(candidate).toMatchObject({ state: "promoted", candidateKind: "weights" });
    expect(f.requestNative.mock.calls.map(call => call[0])).toEqual(["evolution.propose", "evolution.evaluate", "evolution.promote"]);
    expect(f.genericRequest).not.toHaveBeenCalled();
  });

  it("rejects mixed training operands and refuses a training-only proposal receipt as direct editing evidence", async () => {
    const f = await fixture("off", true, "auto");
    await expect(f.controller.startAuthorized({ ...weightRequest, texts: ["not a weight edit"] }, { authority: f.authority })).rejects.toThrow();
    expect(f.requestNative).not.toHaveBeenCalled();
    const run = await f.controller.startAuthorized(weightRequest, { authority: f.authority });
    expect(run.state).toBe("failed");
    expect(f.requestNative.mock.calls.map(call => call[0])).toEqual(["evolution.propose"]);
  });

  it("freezes the direct patch before an asynchronous authority wait", async () => {
    const f = await fixture("off", true, "ask");
    Object.assign(f.proposal, { candidateType: "weights", directPatchCompleted: true });
    let proceed!: () => void;
    const gate = new Promise<void>(resolve => { proceed = resolve; });
    vi.mocked(f.authority.assertCurrent).mockImplementationOnce(() => gate);
    const mutable = structuredClone(weightRequest);
    const work = f.controller.startAuthorized(mutable, { authority: f.authority });
    if (mutable.weightPatch?.format !== "omni-weight-patch") throw new Error("Expected the logical-contact fixture.");
    mutable.weightPatch.edits[0]!.values[0]!.sign = -1;
    proceed(); await work;
    expect(f.requestNative.mock.calls[0]![1].weightPatch).toEqual(weightRequest.weightPatch);
  });
});
