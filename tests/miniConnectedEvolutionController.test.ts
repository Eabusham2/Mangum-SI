import { createHash } from "node:crypto";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it, vi } from "vitest";
import { EvolutionController } from "../src/main/evolutionController";
import type { EngineRequestContext, EngineSupervisor } from "../src/main/engineSupervisor";
import type { BrainRepository } from "../src/main/brainRepository";
import { canonicalBasicData } from "../src/main/basicNativeArchitecture";
import { checkedMiniNapInstallSelection } from "../src/main/miniConnectedNapInstallation";

const digest = (value: string) => createHash("sha256").update(value).digest("hex");
const id = "joined-mini", originalRootSha256 = digest("selected original"), architectureSha256 = digest("retained regions");
const originalParameterSha256 = digest("original factors"), candidateParameterSha256 = digest("trained private factors");
const evaluationSha256 = digest("protected evaluation"), benchmarkSha256 = digest("protected token/media/tool");
const corpus = ["approved explicit text"];

it("rejects a cold selection for a different Connected Mini practice manifest", () => {
  const operationId = "01234567-89ab-cdef-0123-456789abcdef", prospectiveRootSha256 = digest("candidate root");
  const practiceManifestSha256 = digest("exact private tasks");
  const identity = { brainId: id, candidateId: "a".repeat(32), operation: "promote" as const,
    candidateOperationId: "practice-job", manifestSha256: digest("exact candidate"),
    evaluationSha256, promotionOperationId: null };
  const expected = { ...identity, originalRootSha256, prospectiveRootSha256, learnedParameterSha256: candidateParameterSha256,
    originalParameterSha256, practiceManifestSha256 };
  const body = { ...identity, format: "omni-mini-connected-nap-install-selection", version: 1, operationId, architectureSha256,
    sharedStateSha256: digest("untouched state"), learnerSha256: digest("proved learner"), practiceManifestSha256,
    before: { rootSha256: originalRootSha256, parameterSha256: originalParameterSha256 },
    after: { rootSha256: prospectiveRootSha256, parameterSha256: candidateParameterSha256 } };
  const select = (candidate: object) => ({ ...candidate, selectionSha256: digest(canonicalBasicData(candidate)) });
  expect(checkedMiniNapInstallSelection(select(body), expected, operationId)).toMatchObject({ practiceManifestSha256 });
  expect(() => checkedMiniNapInstallSelection(select({ ...body, practiceManifestSha256: digest("different tasks") }), expected, operationId)).toThrow();
  const { practiceManifestSha256: _proof, ...ordinary } = expected;
  expect(() => checkedMiniNapInstallSelection(select(body), ordinary, operationId)).toThrow();
});

it.each([false, true])("routes isolated Connected Mini practice through its loaded worker (passes: %s)", async (passes) => {
  const root = await mkdtemp(join(tmpdir(), "mini-evolution-practice-"));
  const folder = join(root, id);
  try {
    await mkdir(folder);
    const selected = { descriptor: { sha256: architectureSha256 }, selectedRootSha256: originalRootSha256, napEvaluationRegistered: true };
    const repository = { get: async () => ({ id, concepts: {}, journal: [], toolPermissions: [{ toolId: "source.self-modify", level: "full" }],
      config: { nativeArchitecture: { formatVersion: 9 } } }), brainDirectory: () => folder,
      recentConversationEvidence: async () => [], readConnectedMiniLifecycleSource: async () => selected } as unknown as BrainRepository;
    const worker = vi.fn(async (method: string, params: Record<string, unknown>, _ms: number, _signal: AbortSignal, context: EngineRequestContext) => {
      await context.beforeDispatch?.();
      expect(method).toBe("connected_mini_evolution");
      expect(params).toMatchObject({ candidateKind: "neural", practice: true, texts: [], epochs: 1 });
      expect(params).not.toHaveProperty("latentReplay");
      return { format: "omni-mini-connected-evolution", version: 1, brainId: id, operationId: params.jobId, candidateKind: "neural",
        originalRootSha256, architectureSha256, originalParameterSha256,
        candidateParameterSha256: passes ? candidateParameterSha256 : originalParameterSha256,
        source: { mode: "whole-task-practice", sha256: digest("frozen practice tasks"), examples: 3, epochs: 1, optimizerSteps: Number(passes) },
        status: passes ? "candidate-staged" : "holdouts-rejected", evaluation: { sha256: evaluationSha256, benchmarkSha256, passed: passes },
        candidate: passes ? { candidateId: "a".repeat(32), manifestSha256: digest("practice cohort"), prospectiveRootSha256: digest("private root") } : null,
        promotionAuthorized: false };
    });
    const controller = new EvolutionController(repository, { execute: vi.fn(), cancel: vi.fn(() => 0) },
      { requestLoadedNativeCandidate: worker } as unknown as EngineSupervisor);
    const authority = { revision: "current source authority", signal: new AbortController().signal, assertCurrent: async () => undefined };
    let deferred: (() => Promise<unknown>) | undefined;
    const installer: Parameters<EvolutionController["setMiniNapInstaller"]>[0] = vi.fn(async (expected, context) => {
      expect(expected.practiceManifestSha256).toBe(digest("frozen practice tasks"));
      expect(context.authority).toBe(authority);
      await context.assertCurrent();
      throw new Error("fixture stops before cold replacement");
    });
    controller.setMiniNapInstaller(installer);
    const run = await controller.startAuthorized({ brainId: id, candidateKind: "neural", practice: true, objective: "Private task practice", recursive: false },
      { authority, deferInstallation: callback => { deferred = callback; } });
    expect(run.state, run.error).toBe(passes ? "awaiting-review" : "rejected");
    expect(typeof deferred).toBe(passes ? "function" : "undefined");
    expect(installer).not.toHaveBeenCalled();
    if (passes) {
      await expect(deferred!()).rejects.toThrow("fixture stops before cold replacement");
      await expect(deferred!()).rejects.toThrow(/already consumed/);
      expect(installer).toHaveBeenCalledOnce();
    }
    expect(worker).toHaveBeenCalledOnce();
  } finally { await rm(root, { recursive: true, force: true }); }
});

it.each([{ label: "data", candidateKind: "data", depthLayers: 0, expertCount: 0, routerNeurons: 0 },
  { label: "depth", candidateKind: "architecture", depthLayers: 2, expertCount: 0, routerNeurons: 0 },
  { label: "expert", candidateKind: "architecture", depthLayers: 0, expertCount: 2, routerNeurons: 0 },
  { label: "router", candidateKind: "architecture", depthLayers: 0, expertCount: 0, routerNeurons: 8 }] as const)(
  "stages a non-Nap $label candidate on the original loaded owner and never auto-installs it", async ({ candidateKind, depthLayers, expertCount, routerNeurons }) => {
  const root = await mkdtemp(join(tmpdir(), "mini-evolution-data-"));
  const folder = join(root, id);
  try {
    await mkdir(folder);
    const permission = { toolId: "source.self-modify", level: "full" };
    const selected = { descriptor: { sha256: architectureSha256 }, selectedRootSha256: originalRootSha256, napEvaluationRegistered: true };
    const repository = { get: async () => ({ id, concepts: {}, journal: [], toolPermissions: [permission],
      config: { nativeArchitecture: { formatVersion: 9 } } }), brainDirectory: () => folder,
      recentConversationEvidence: async () => [], readConnectedMiniLifecycleSource: async () => selected } as unknown as BrainRepository;
    const send = vi.fn(async (method: string, params: Record<string, unknown>, _ms: number, _signal: AbortSignal, context: EngineRequestContext) => {
      await context.beforeDispatch?.();
      expect(method).toBe("connected_mini_evolution");
      expect(params).toMatchObject({ brainId: id, storagePath: folder, candidateKind, texts: corpus, epochs: 2,
        ...(depthLayers ? { depthLayers } : {}), ...(expertCount ? { expertCount } : {}), ...(routerNeurons ? { routerNeurons } : {}) });
      expect(params.nap).toBeUndefined();
      return { format: "omni-mini-connected-evolution", version: 1, brainId: id, operationId: params.jobId, candidateKind,
        originalRootSha256, architectureSha256, originalParameterSha256, candidateParameterSha256,
        source: { sha256: digest(["omni-mini-connected-evolution-text-v1", candidateKind, "2", digest(corpus[0]!),
          ...(depthLayers ? ["grow-depth", String(depthLayers)] : []), ...(expertCount ? ["grow-experts", String(expertCount)] : []),
          ...(routerNeurons ? ["grow-router", String(routerNeurons)] : [])].join("\0")),
          examples: 1, epochs: 2, optimizerSteps: 4, ...(depthLayers ? { depthLayers } : {}), ...(expertCount ? { expertCount } : {}),
          ...(routerNeurons ? { routerNeurons } : {}) },
        status: "candidate-staged", evaluation: { sha256: evaluationSha256, benchmarkSha256, passed: true },
        candidate: { candidateId: "a".repeat(32), manifestSha256: digest("native cohort"), prospectiveRootSha256: digest("private root") },
        promotionAuthorized: false };
    });
    const fallback = vi.fn(async () => { throw new Error("generic Worker must not be reached"); });
    const controller = new EvolutionController(repository, { execute: vi.fn(), cancel: vi.fn(() => 0) },
      { request: fallback, requestLoadedNativeCandidate: send } as unknown as EngineSupervisor);
    const install = vi.fn(async () => { throw new Error("no installation without direct approval"); });
    controller.setMiniNapInstaller(install);
    const run = await controller.start({ brainId: id, candidateKind, objective: "Learn approved text", texts: corpus, epochs: 2,
      ...(depthLayers ? { architectureChange: { mutation: "grow-depth" as const, addLayers: depthLayers } } : {}),
      ...(expertCount ? { architectureChange: { mutation: "grow-experts" as const, addExperts: expertCount } } : {}),
      ...(routerNeurons ? { architectureChange: { mutation: "grow-router" as const, addNeurons: routerNeurons } } : {}) });
    expect(run.state, run.error).toBe("awaiting-review");
    const candidate = (await controller.listCandidates(id)).find(value => value.runId === run.id);
    expect(candidate).toMatchObject({ candidateKind, state: "awaiting-review", promotionAvailable: true,
      workerSnapshot: { nativeFormat: "mini-connected-evolution" },
      evaluations: [{ passed: true, workerEvaluationSha256: evaluationSha256 }] });
    expect(install).not.toHaveBeenCalled();
    expect(fallback).not.toHaveBeenCalled();
    expect(send).toHaveBeenCalledOnce();
    const original = { rootSha256: originalRootSha256, parameterSha256: originalParameterSha256 },
      trained = { rootSha256: digest("private root"), parameterSha256: candidateParameterSha256 };
    const promotionId = "11111111-1111-1111-1111-111111111111", rollbackId = "22222222-2222-2222-2222-222222222222";
    const installed: string[] = [];
    controller.setMiniNapInstaller(async (expected, context) => {
      await context.assertCurrent();
      expect(expected).toMatchObject({ brainId: id, candidateOperationId: run.id, candidateId: "a".repeat(32),
        manifestSha256: digest("native cohort"), evaluationSha256, originalParameterSha256, learnedParameterSha256: candidateParameterSha256 });
      const promotes = expected.operation === "promote", operationId = promotes ? promotionId : rollbackId;
      const identity = { brainId: id, candidateId: expected.candidateId, operationId };
      const before = promotes ? original : trained, after = promotes ? trained : original;
      const sharedStateSha256 = digest("original application and attention"), learnerSha256 = digest("literal training receipt");
      const intentSha256 = digest("explicit tool intent for " + expected.operation);
      const selection = { format: "omni-mini-connected-nap-install-selection", version: 1, ...identity, operation: expected.operation,
        candidateOperationId: run.id, promotionOperationId: promotes ? null : promotionId, architectureSha256,
        manifestSha256: expected.manifestSha256, evaluationSha256, sharedStateSha256, learnerSha256, before, after };
      const selectionSha256 = digest(canonicalBasicData(selection));
      await context.remember({ selection: { ...selection, selectionSha256 }, intentSha256 } as Parameters<typeof context.remember>[0]);
      const receipt = { format: "omni-mini-connected-nap-installation", version: 1, committed: true, intentSha256,
        ...identity, operation: expected.operation, selectionSha256, manifestSha256: expected.manifestSha256, evaluationSha256,
        learnerSha256, sharedStateSha256, before, after };
      installed.push(expected.operation);
      return { ...identity, [promotes ? "promoted" : "rolledBack"]: true, installed: true, rollbackAvailable: promotes,
        reloadRequired: true, candidateType: "neural", nativeInstallation: { ...receipt, receiptSha256: digest(canonicalBasicData(receipt)) } };
    });
    const target = { brainId: id, candidateId: run.candidateIds[0]! };
    expect(await controller.approve(target)).toMatchObject({ state: "promoted" });
    expect(await controller.rollback(target)).toMatchObject({ state: "rolled-back" });
    expect(installed).toEqual(["promote", "rollback"]);
    expect(fallback).not.toHaveBeenCalled();
    expect(send).toHaveBeenCalledOnce();
  } finally { await rm(root, { recursive: true, force: true }); }
});

it("trains a specifically selected retained source only when its original text and proof are present", async () => {
  const root = await mkdtemp(join(tmpdir(), "mini-evolution-retained-")), folder = join(root, id);
  try {
    await mkdir(folder);
    const retained = "the only authorized retained training text";
    const { contentSha256, textSha256 } = { contentSha256: digest("owned original file"), textSha256: digest(retained) };
    const trainingSourceById = vi.fn(async (_owner: string, selected: string) => selected === "retained"
      ? { id: selected, contentHash: contentSha256, rawTextRetained: true, rawText: retained }
      : { id: selected, contentHash: digest("no text was retained"), rawTextRetained: false });
    const repository = { get: async () => ({ id, concepts: {}, journal: [], toolPermissions: [{ toolId: "source.self-modify", level: "ask" }],
      config: { nativeArchitecture: { formatVersion: 9 } } }), brainDirectory: () => folder,
      recentConversationEvidence: async () => [], trainingSourceById,
      readConnectedMiniLifecycleSource: async () => ({ descriptor: { sha256: architectureSha256 }, selectedRootSha256: originalRootSha256,
        napEvaluationRegistered: true }) } as unknown as BrainRepository;
    const send = vi.fn(async (method: string, params: Record<string, unknown>, _ms: number, _signal: AbortSignal, context: EngineRequestContext) => {
      await context.beforeDispatch?.();
      expect(method).toBe("connected_mini_evolution");
      expect(params).toMatchObject({ candidateKind: "data", texts: [retained], retainedSources: [{ id: "retained", contentSha256, textSha256 }] });
      const sha256 = digest(["omni-mini-connected-evolution-text-v1", "data", "1", textSha256, "retained-sources",
        "retained", contentSha256, textSha256].join("\0"));
      return { format: "omni-mini-connected-evolution", version: 1, brainId: id, operationId: params.jobId, candidateKind: "data",
        originalRootSha256, architectureSha256, originalParameterSha256, candidateParameterSha256,
        source: { sha256, examples: 1, epochs: 1, optimizerSteps: 1 }, status: "holdouts-rejected",
        evaluation: { sha256: evaluationSha256, benchmarkSha256, passed: false }, candidate: null, promotionAuthorized: false };
    });
    const controller = new EvolutionController(repository, { execute: vi.fn(), cancel: vi.fn(() => 0) },
      { requestLoadedNativeCandidate: send } as unknown as EngineSupervisor);
    const first = await controller.start({ brainId: id, candidateKind: "data", objective: "Use the selected text", sourceIds: ["retained"] });
    expect(first.state, first.error).toBe("rejected"); // Authentic evaluation, not a dispatch failure.
    const missing = await controller.start({ brainId: id, candidateKind: "data", objective: "Do not guess the missing text", sourceIds: ["missing"] });
    expect(missing).toMatchObject({ state: "failed", error: expect.stringMatching(/exact retained text/i) });
    for (const architectureChange of [{ mutation: "grow-regions", addRegions: 1, neuronsPerRegion: 8 }] as const) {
      await expect(controller.start({ brainId: id, candidateKind: "architecture", objective: "Keep unsupported growth closed", texts: [retained],
        architectureChange })).rejects.toThrow(/append|layout changes/i);
    }
    expect(send).toHaveBeenCalledOnce();
    expect(trainingSourceById.mock.calls.filter(call => call[1] === "retained").length).toBeGreaterThan(1);
  } finally { await rm(root, { recursive: true, force: true }); }
});
