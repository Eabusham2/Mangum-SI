/** Actual Service/Repository/Lifecycle composition, inert file and transport
 * seams only. No worker/model is started; neural source proof is not claimed. */
import { EventEmitter } from "node:events";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import { BrainRepository, type NativeEvolutionInstallationWriter } from "../src/main/brainRepository";
import { BrainService } from "../src/main/brainService";
import { withBrainWrite } from "../src/main/brainWriteCoordinator";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import type { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { DEFAULT_CONFIG } from "../src/shared/types";
import type { NativeInstanceStatus } from "../src/shared/instanceLifecycleApi";
import type { VerifiedNativeEvolutionSelection } from "../src/main/ultraNativeEvolution";

const selections = vi.hoisted(() => new WeakMap<object, Record<string, any>>());
vi.mock("../src/main/ultraNativeEvolution", () => ({
  nativeEvolutionSelectionCustody: (value: object) => { const result = selections.get(value); if (!result) throw new Error("Unissued protocol fixture"); return result; },
  validateNativeEvolutionRuntimeSelection: vi.fn(),
  assertNativeEvolutionSuspended: vi.fn(async () => undefined),
  assertNativeEvolutionSelectionCurrent: vi.fn(async () => undefined)
}));
const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
function deferred<T>() { let resolve!: (value: T) => void; const promise = new Promise<T>(yes => { resolve = yes; }); return { promise, resolve }; }
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-native-install-composition-")); roots.push(root);
  const repository = new BrainRepository(root), log: string[] = [], source = new AbortController();
  const selection: VerifiedNativeEvolutionSelection = Object.freeze({ brainId: "fixture", candidateId: "a".repeat(32), operation: "promote" });
  selections.set(selection, { brainDirectory: repository.brainDirectory("fixture"), record: {}, currentMetadataSha256: "b".repeat(64),
    beforeStateChecksum: "c".repeat(64), beforeParameterChecksum: "d".repeat(64) });
  vi.spyOn(repository, "get").mockResolvedValue({ id: "fixture", config: { ...DEFAULT_CONFIG }, readiness: { state: "ready" } } as any);
  let native: NativeInstanceStatus = { brainId: "fixture", learnedRuntimeResident: false, minimumContextTokens: 0, reconnect: [] };
  let epoch: number | undefined = 7, pid: number | undefined = 32123, hostLedger = "current", captured = "";
  const events = new EventEmitter(), snapshotEntered = deferred<void>(), snapshotResume = deferred<void>(); let holdSnapshot = false;
  const engine = Object.assign(events, { independentBrainWorkers: true,
    instanceStatus: vi.fn(async () => structuredClone(native)), pidForBrain: () => pid,
    holdInstanceDispatch: vi.fn(), releaseInstanceDispatch: vi.fn(), claimForeground: vi.fn(async () => undefined),
    requestLoadedNativeCandidate: vi.fn(async (_method, _params, _timeout, _signal, context) => { await context.beforeDispatch?.(); log.push("prepare"); return {}; }),
    request: vi.fn(async (method: string, params: Record<string, any>) => {
      if (method === "load") { log.push("load"); native = { ...native, unloaded: false, learnedRuntimeResident: true }; pid = 32123; epoch = 7; return {}; }
      if (method !== "suspend_instance") throw new Error("Unexpected protocol RPC " + method);
      const expected = params.nativeEvolutionBoundary;
      if (!expected) { log.push("unload"); native = { ...native, learnedRuntimeResident: false, unloaded: true }; return { ...native }; }
      expect(expected).toMatchObject({ format: "omni-ultra-evolution-suspend-request", candidateId: selection.candidateId,
        beforeStateChecksum: "c".repeat(64), priorMetadataSha256: "b".repeat(64) });
      log.push("suspend"); native = { ...native, learnedRuntimeResident: false, unloaded: true };
      return { ...native, nativeEvolutionBoundary: { ...expected, format: "omni-ultra-evolution-suspend-boundary",
        savedMetadataSha256: "e".repeat(64), savedParent: {} } };
    }),
    stopBrain: vi.fn(async () => { log.push("close"); const old = pid; pid = undefined; events.emit("worker-closed", { brainId: "fixture", pid: old }); }) });
  const resources = { activeRuntimeEpoch: () => epoch, releaseActiveRuntime: () => { epoch = undefined; } };
  const service = new BrainService(repository, engine as unknown as EngineSupervisor, undefined, undefined, resources as unknown as SharedResourceRegistry);
  vi.spyOn(service, "preflightStart").mockImplementation(async () => { epoch ??= 7; return undefined; });
  (service as any).selectCompletedActionLearningOwner = vi.fn();
  (service as any).runtimeWorkerEpochs.set("fixture:32123", 7);
  const privateRepository = repository as any;
  privateRepository.snapshotUnlocked = vi.fn(async () => {
    log.push("snapshot"); captured = hostLedger; snapshotEntered.resolve(); if (holdSnapshot) await snapshotResume.promise;
    return { id: "fixture-snapshot" };
  });
  privateRepository.restoreSnapshotUnlocked = vi.fn(async (_id, _snapshot, _hooks, afterPromotion, beforePromotion) => {
    await beforePromotion?.(); log.push("restore"); hostLedger = captured; await afterPromotion?.(); return repository.get("fixture");
  });
  vi.spyOn(repository, "recordNativeEvolutionInstallation").mockImplementation(async (_selection, _snapshot, _operation, _hooks, writer) =>
    repository.runNativeEvolutionWriter(writer!, "fixture", async () => {
      log.push("ack"); return { promoted: true, installed: true, candidateId: selection.candidateId };
    }));
  const context = { signal: source.signal, assertCurrent: async () => { source.signal.throwIfAborted(); } };
  return { repository, engine, service, selection, source, context, log, snapshotEntered, snapshotResume,
    hold: () => { holdSnapshot = true; }, ledger: () => hostLedger, setLedger: (value: string) => { hostLedger = value; } };
}

it("uses the same real Service suspend/load and Repository ticket without FIFO deadlock or host-ledger loss", async () => {
  const f = await fixture(); await f.service.loadInstance("fixture"); f.log.length = 0; f.hold();
  const installation = f.service.installNativeEvolutionSelection(f.selection, "install-composed", f.context);
  await f.snapshotEntered.promise;
  const other = withBrainWrite(f.repository, "fixture", async () => { f.log.push("other"); f.setLedger("later host turn"); });
  await new Promise<void>(resolve => setImmediate(resolve)); expect(f.log).toEqual(["prepare", "snapshot"]);
  f.snapshotResume.resolve();
  expect(await installation).toMatchObject({ promoted: true, installed: true, runtimeReloaded: true, learnedRuntimeResident: true });
  await other;
  expect(f.log).toEqual(["prepare", "snapshot", "suspend", "close", "restore", "ack", "load", "other"]);
  expect(f.ledger()).toBe("later host turn");
});

it("keeps an originally unloaded selection unloaded without model load or invented suspend transport", async () => {
  const f = await fixture();
  expect(await f.service.installNativeEvolutionSelection(f.selection, "install-unloaded", f.context)).toMatchObject({ installed: true,
    runtimeReloaded: false, learnedRuntimeResident: false });
  expect(f.log).toEqual(["snapshot", "restore", "ack"]);
  expect(f.engine.requestLoadedNativeCandidate).not.toHaveBeenCalled(); expect(f.engine.request).not.toHaveBeenCalled();
});

it("an external Unload while snapshot is held revokes installation before any suspend/restore/reload", async () => {
  const f = await fixture(); await f.service.loadInstance("fixture"); f.log.length = 0; f.hold();
  const installation = f.service.installNativeEvolutionSelection(f.selection, "install-external-unload", f.context);
  const rejected = expect(installation).rejects.toThrow(/stopped or changed/);
  await f.snapshotEntered.promise;
  // Explicit user intent is published immediately, not after waiting for FIFO.
  const unloaded = f.service.unloadInstance("fixture"); f.snapshotResume.resolve();
  await rejected; expect(await unloaded).toMatchObject({ learnedRuntimeResident: false });
  expect(f.log).not.toContain("restore"); expect(f.log.filter(value => value === "load")).toEqual([]);
});

it("records a committed installation before a late Stop prevents its optional normal Load", async () => {
  const f = await fixture(); await f.service.loadInstance("fixture"); f.log.length = 0;
  vi.spyOn(f.repository, "recordNativeEvolutionInstallation").mockImplementation(async (_selection, _snapshot, _operation, _hooks, writer?: NativeEvolutionInstallationWriter) =>
    f.repository.runNativeEvolutionWriter(writer!, "fixture", async () => {
      f.log.push("ack"); f.source.abort(new Error("Explicit Stop after durable commit")); return { promoted: true, installed: true };
    }));
  expect(await f.service.installNativeEvolutionSelection(f.selection, "install-stop-after-commit", f.context)).toMatchObject({ installed: true,
    promoted: true, runtimeReloaded: false, learnedRuntimeResident: false, reloadDeferred: "Explicit Stop after durable commit" });
  expect(f.log).toEqual(["prepare", "snapshot", "suspend", "close", "restore", "ack"]);
});
