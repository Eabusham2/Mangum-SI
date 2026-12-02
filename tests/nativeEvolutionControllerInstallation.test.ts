/** Actual archive/controller orchestration with synthetic RPC and selection
 * stand-ins. This does not certify native neural quality or file custody. */
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { createHash } from "node:crypto";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import { EvolutionController, type AuthorizedNativeCandidateOperation, type EvolutionCandidateRecord } from "../src/main/evolutionController";
import { canonicalBasicData } from "../src/main/basicNativeArchitecture";
import { AUTONOMOUS_PRACTICE_REQUIRED_CHECKS } from "../src/shared/autonomousPractice";
import type { BrainRepository } from "../src/main/brainRepository";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import type { HostActionOriginAuthority } from "../src/shared/hostActionAuthority";
import type { EvolutionStartRequest } from "../src/shared/types";

const custody = vi.hoisted(() => new WeakMap<object, Record<string, any>>());
vi.mock("../src/main/ultraNativeEvolution", () => ({ nativeEvolutionSelectionCustody: (value: object) => {
  const held = custody.get(value); if (!held) throw new Error("Unissued protocol fixture selection"); return held;
} }));
const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
function deferred<T>() { let resolve!: (value: T) => void; const promise = new Promise<T>(yes => { resolve = yes; }); return { promise, resolve }; }
async function fixture(mini = false) {
  const temporary = await mkdtemp(join(tmpdir(), "omni-native-controller-install-")); roots.push(temporary);
  const root = join(temporary, "fixture"); await mkdir(root);
  const id = "a".repeat(32), sha = (value: string) => value.repeat(64), origin = new AbortController(); let loaded = true;
  const request: EvolutionStartRequest = { brainId: "fixture", candidateKind: "neural", objective: "Synthetic routing only",
    ...(mini ? { practice: true } : { texts: ["inert evidence"] }), recursive: false };
  const authority: HostActionOriginAuthority = { revision: "source-policy", signal: origin.signal, assertCurrent: async () => { origin.signal.throwIfAborted(); if (!loaded) throw new Error("No loaded boundary"); } };
  const proposal = { id, nativeFormat: "ultra26", status: "ready", benchmarkSha256: sha("b"), baselineManifestSha256: sha("c"),
    parentParameterChecksum: sha("d"), parentStateChecksum: sha("e"), candidateParameterChecksum: sha("f"), candidateStateChecksum: sha("1"), candidateDiffSha256: sha("2") };
  const checkNames = ["integrity", "architectureCompatible", "resources", "ternaryCoverage", "objectiveNonRegression", "capabilityRetention", "neuralRetention",
    "changed", "heldOutToken", "heldOutModality", "heldOutTool", "heldOutResources", "statisticallySupportedImprovement"];
  const evaluation = { nativeFormat: "ultra26", candidateId: id, status: "evaluated", passed: true, benchmarkSha256: sha("b"), evaluationSha256: sha("3"),
    checks: Object.fromEntries(checkNames.map(name => [name, true])), failures: [] };
  const permission = { toolId: "source.self-modify", level: "full", revision: 4, updatedAt: "fixture-policy" };
  const digest = sha("4"), nativeFormat = "mini-littlebit";
  const outcome = { format: "omni-verified-practice-outcome", version: 1, strictSuccess: true, policyBound: true, terminalReason: "actor-finish",
    contractSha256: digest, fixtureSha256: digest, verifierSha256: digest, trajectorySha256: digest, policySha256: digest, outputSha256: digest };
  const repository = { brainDirectory: () => root, get: vi.fn(async () => ({ id: "fixture", concepts: {}, journal: [], toolPermissions: [permission],
    ...(mini ? { config: { nativeArchitecture: { formatVersion: 8 } } } : {}) })),
    recentConversationEvidence: vi.fn(async () => []), prepareNativeEvolutionSelection: vi.fn(async (_brain, candidateId, operation) => {
      const selected = Object.freeze({ brainId: "fixture", candidateId, operation }); custody.set(selected, { evaluation }); return selected;
    }) } as unknown as BrainRepository;
  const requestNative = vi.fn(async (method: string, _params: unknown, _timeout: number, _signal: AbortSignal, context: any) => {
    await context.beforeDispatch?.(); if (!loaded) throw new Error("Native transport has no loaded owner; no Load performed");
    if (method === "evolution.propose") return mini ? { ...proposal, nativeFormat, practiceRequested: true, candidateType: "neural",
      promotionAvailable: false, practiceTrainingProofSha256: digest, practice: { method: "autonomous-whole-task-practice-v1",
        sameBrain: true, noCritic: true, architectureChanged: false, completed: true, manifestSha256: digest,
        sourceParameterSha256: proposal.parentParameterChecksum, finalParameterSha256: proposal.candidateParameterChecksum,
        targetPaths: ["decoder.action_argument_head.output"], creditMethod: "turn-boundary-monte-carlo-reinforce",
        nativeUpdate: { applied: true, changed: true, loss: 0, terms: 1, sourceSha256: digest, beforeSelectedSha256: digest, afterSelectedSha256: sha("5") },
        discovery: [outcome], rewrites: [] } } : proposal;
    if (method === "evolution.evaluate") return mini ? { ...evaluation, nativeFormat, promotionAvailable: false,
      practiceTrainingProofSha256: digest,
      checks: Object.fromEntries(AUTONOMOUS_PRACTICE_REQUIRED_CHECKS.map(name => [name === "ternaryCoverage" ? "miniPackedIntegrity" : name, true])) } : evaluation;
    throw new Error("Old worker promote/cancel route forbidden: " + method);
  });
  const generic = vi.fn(async () => { throw new Error("Generic worker route could Load"); });
  const controller = new EvolutionController(repository, { execute: vi.fn(), cancel: vi.fn(() => 0) },
    { request: generic, requestLoadedNativeCandidate: requestNative } as unknown as EngineSupervisor);
  const installed = { promoted: true, nativeFormat: "ultra26", candidateId: id, stateChecksumBefore: sha("e"), stateChecksumAfter: sha("1"), rollbackAvailable: true };
  return { controller, repository, request, authority, proposal, evaluation, requestNative, generic, permission, installed,
    unloaded: () => { loaded = false; } };
}

it("defers the exact native replacement until its original writer exits and never repeats evaluation", async () => {
  const f = await fixture(); let writer = true, deferredInstall: (() => Promise<EvolutionCandidateRecord>) | undefined;
  const installer = vi.fn(async (_selected, _operationId, context) => { expect(writer).toBe(false); await context.assertCurrent(); return f.installed; });
  f.controller.setNativeEvolutionInstaller(installer);
  const operation: AuthorizedNativeCandidateOperation = { authority: f.authority, deferInstallation: install => { deferredInstall = install; } };
  const started = await f.controller.startAuthorized(f.request, operation);
  expect(started.state, JSON.stringify(started)).toBe("awaiting-review"); expect(installer).not.toHaveBeenCalled();
  expect(f.requestNative.mock.calls.map(call => call[0])).toEqual(["evolution.propose", "evolution.evaluate"]);
  writer = false; expect(await deferredInstall!()).toMatchObject({ state: "promoted" });
  await expect(deferredInstall!()).rejects.toThrow(/already consumed/);
  expect(installer).toHaveBeenCalledOnce(); expect(f.requestNative).toHaveBeenCalledTimes(2); expect(f.generic).not.toHaveBeenCalled();
});

it("defers only the proved Mini practice install and rechecks live policy before dispatch", async () => {
  const f = await fixture(true); let install: (() => Promise<EvolutionCandidateRecord>) | undefined;
  const installer: Parameters<EvolutionController["setMiniFactorInstaller"]>[0] = async (expected, context) => {
    expect(context.authority).toBe(f.authority);
    expect(expected.practiceTrainingProofSha256).toBe("4".repeat(64));
    await context.assertCurrent();
    const operationId = "a1111111-b222-c333-d444-e55555555555";
    const body = { ...expected, format: "omni-mini-factor-install-selection" as const, version: 1 as const, operationId,
      before: { ...expected.before, rootSha256: "6".repeat(64) }, after: { ...expected.after, rootSha256: "7".repeat(64) },
      recordSha256: "8".repeat(64), evaluationFileSha256: "9".repeat(64) };
    await context.remember({ selection: { ...body, selectionSha256: createHash("sha256").update(canonicalBasicData(body)).digest("hex") },
      intentSha256: "0".repeat(64) });
    return { ...f.installed, installed: true, candidateType: "neural", operationId };
  };
  const dispatch = vi.fn(installer);
  f.controller.setMiniFactorInstaller(dispatch);
  const run = await f.controller.startAuthorized(f.request, { authority: f.authority, deferInstallation: callback => { install = callback; } });
  expect(run.state).toBe("awaiting-review");
  expect(dispatch).not.toHaveBeenCalled();
  expect(await install!()).toMatchObject({ state: "promoted", neuralPromotion: { approvalRequired: false } });
  await expect(install!()).rejects.toThrow(/already consumed/);
  expect(dispatch).toHaveBeenCalledOnce();
  expect(f.generic).not.toHaveBeenCalled();

  const revoked = await fixture(true);
  const neverInstall = vi.fn(installer);
  revoked.controller.setMiniFactorInstaller(neverInstall);
  await revoked.controller.startAuthorized(revoked.request, { authority: revoked.authority, deferInstallation: callback => { install = callback; } });
  revoked.permission.level = "ask";
  await expect(install!()).rejects.toThrow(/no longer authorized/);
  expect(neverInstall).not.toHaveBeenCalled();
});

it("uses independently selected saved evaluated custody for unloaded approval without any worker request", async () => {
  const f = await fixture(); let deferredInstall: (() => Promise<EvolutionCandidateRecord>) | undefined;
  const started = await f.controller.startAuthorized(f.request, { authority: f.authority, deferInstallation: install => { deferredInstall = install; } });
  expect(deferredInstall).toBeTypeOf("function"); f.unloaded();
  f.controller.setNativeEvolutionInstaller(async (_selected, _operationId, context) => { expect(context.authority).toBeUndefined(); await context.assertCurrent(); return f.installed; });
  expect(await f.controller.approve({ brainId: "fixture", candidateId: started.candidateIds[0]! })).toMatchObject({ state: "promoted" });
  expect(f.requestNative).toHaveBeenCalledTimes(2); expect(f.generic).not.toHaveBeenCalled();
});

it("Stop awaits the actual native replacement unwind without loading a worker to cancel it", async () => {
  const f = await fixture(), entered = deferred<void>(); let install: (() => Promise<EvolutionCandidateRecord>) | undefined;
  f.controller.setNativeEvolutionInstaller(async (_selected, _operationId, context) => {
    await context.assertCurrent(); entered.resolve();
    await new Promise<void>((_resolve, reject) => context.signal.addEventListener("abort", () => reject(context.signal.reason), { once: true }));
    return f.installed;
  });
  const started = await f.controller.startAuthorized(f.request, { authority: f.authority, deferInstallation: callback => { install = callback; } });
  const installing = install!(); await entered.promise;
  expect(await f.controller.stop("fixture", started.id)).toMatchObject({ state: "stopped" });
  expect(await installing).toMatchObject({ state: "stopping" });
  expect(f.requestNative).toHaveBeenCalledTimes(2); expect(f.generic).not.toHaveBeenCalled();
});
