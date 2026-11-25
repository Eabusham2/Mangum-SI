/** Actual archive/controller orchestration with synthetic RPC and selection
 * stand-ins. This does not certify native neural quality or file custody. */
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import { EvolutionController, type AuthorizedNativeCandidateOperation, type EvolutionCandidateRecord } from "../src/main/evolutionController";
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
async function fixture() {
  const temporary = await mkdtemp(join(tmpdir(), "omni-native-controller-install-")); roots.push(temporary);
  const root = join(temporary, "fixture"); await mkdir(root);
  const id = "a".repeat(32), sha = (value: string) => value.repeat(64), origin = new AbortController(); let loaded = true;
  const request: EvolutionStartRequest = { brainId: "fixture", candidateKind: "neural", objective: "Synthetic routing only", texts: ["inert evidence"], recursive: false };
  const authority: HostActionOriginAuthority = { revision: "source-policy", signal: origin.signal, assertCurrent: async () => { origin.signal.throwIfAborted(); if (!loaded) throw new Error("No loaded boundary"); } };
  const proposal = { id, nativeFormat: "ultra26", status: "ready", benchmarkSha256: sha("b"), baselineManifestSha256: sha("c"),
    parentParameterChecksum: sha("d"), parentStateChecksum: sha("e"), candidateParameterChecksum: sha("f"), candidateStateChecksum: sha("1"), candidateDiffSha256: sha("2") };
  const checkNames = ["integrity", "architectureCompatible", "resources", "ternaryCoverage", "objectiveNonRegression", "capabilityRetention", "neuralRetention",
    "changed", "heldOutToken", "heldOutModality", "heldOutTool", "heldOutResources", "statisticallySupportedImprovement"];
  const evaluation = { nativeFormat: "ultra26", candidateId: id, status: "evaluated", passed: true, benchmarkSha256: sha("b"), evaluationSha256: sha("3"),
    checks: Object.fromEntries(checkNames.map(name => [name, true])), failures: [] };
  const permission = { toolId: "source.self-modify", level: "full", revision: 4, updatedAt: "fixture-policy" };
  const repository = { brainDirectory: () => root, get: vi.fn(async () => ({ id: "fixture", concepts: {}, journal: [], toolPermissions: [permission] })),
    recentConversationEvidence: vi.fn(async () => []), prepareNativeEvolutionSelection: vi.fn(async (_brain, candidateId, operation) => {
      const selected = Object.freeze({ brainId: "fixture", candidateId, operation }); custody.set(selected, { evaluation }); return selected;
    }) } as unknown as BrainRepository;
  const requestNative = vi.fn(async (method: string, _params: unknown, _timeout: number, _signal: AbortSignal, context: any) => {
    await context.beforeDispatch?.(); if (!loaded) throw new Error("Native transport has no loaded owner; no Load performed");
    if (method === "evolution.propose") return proposal;
    if (method === "evolution.evaluate") return evaluation;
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
