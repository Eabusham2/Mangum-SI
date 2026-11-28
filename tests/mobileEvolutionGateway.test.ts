import { EventEmitter } from "node:events";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import type { BrainRepository } from "../src/main/brainRepository";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import { EvolutionController } from "../src/main/evolutionController";
import { MobileGateway } from "../src/main/mobileGateway";
import type { InstanceLifecycleState } from "../src/shared/instanceLifecycle";
import type { BrainDocument } from "../src/shared/types";

const BRAIN = "fixture-brain";
const WORKER = "a".repeat(32);
const sha = (digit: string) => digit.repeat(64);
const time = "2026-11-27T14:00:00.000Z";
const proposal = { id: WORKER, status: "ready", benchmarkSha256: sha("b"), baselineManifestSha256: sha("c"),
  parentParameterChecksum: sha("d"), parentStateChecksum: sha("e"), candidateParameterChecksum: sha("f"),
  candidateStateChecksum: sha("1"), candidateDiffSha256: sha("2"), localPath: "/private/fixture/overlay" };
const evaluation = { candidateId: WORKER, status: "evaluated", passed: true, benchmarkSha256: sha("b"), evaluationSha256: sha("3"),
  checks: { integrity: true, architectureCompatible: true, resources: true, ternaryCoverage: true, objectiveNonRegression: true,
    capabilityRetention: true, neuralRetention: true, changed: true, heldOutToken: true, heldOutModality: true,
    heldOutTool: true, heldOutResources: true, statisticallySupportedImprovement: true }, failures: [] };

class UnusedChat extends EventEmitter {
  async sendMobileTurn(): Promise<never> { throw new Error("No chat is part of this fixture."); }
  cancel(): number { return 0; }
}

const cleanups: Array<() => Promise<void>> = [];
afterEach(async () => { for (const close of cleanups.splice(0)) await close(); });

async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-mobile-evolution-fixture-"));
  let phase: InstanceLifecycleState["phase"] = "loaded";
  let workerGate: Promise<void> | undefined;
  const brain = { id: BRAIN, readiness: { state: "ready" }, config: {}, concepts: {},
    toolPermissions: [{ toolId: "source.self-modify", level: "full" }] } as BrainDocument;
  const repository = { root, list: async () => [], get: async (id: string) => {
    if (id !== BRAIN) throw new Error("Unrecognized brain.");
    return brain;
  }, brainDirectory: (id: string) => join(root, id), recentConversationEvidence: async () => [] };
  const calls: Array<{ method: string; args: Record<string, unknown> }> = [];
  const worker = async (method: string, args: Record<string, unknown>) => {
    calls.push({ method, args });
    if (method === "evolution.propose" && args.nap === true) return { ...proposal, status: "rejected", reason: "/private/fixture/holdout",
      nap: { placement: "existing-native-core", modelTopologyPreserved: true, addedMemoryLayerCount: 0, method: "google-sleep-v2",
        sameBrain: true, finalHoldoutsUntouched: true, completed: false, reason: "No eligible material." } };
    if (method === "evolution.propose") return proposal;
    if (method === "evolution.evaluate") return evaluation;
    if (method === "evolution.promote") return { candidateId: WORKER, promoted: true, rollbackAvailable: true,
      stateChecksumBefore: sha("e"), stateChecksumAfter: sha("1") };
    if (method === "evolution.rollback") return { candidateId: WORKER, rolledBack: true, stateChecksumBefore: sha("1"), stateChecksumAfter: sha("e") };
    if (method === "evolution.list") return { candidates: [] };
    if (method === "cancel") return { jobId: args.jobId, cancelled: true, acknowledged: true, candidateIds: args.candidateIds };
    throw new Error(`Unexpected fixture worker request ${method}.`);
  };
  const unscoped = vi.fn(worker);
  const controller = new EvolutionController(repository as unknown as BrainRepository, {
    execute: async () => { throw new Error("Source execution is outside this test."); }, cancel: () => 0
  }, { request: unscoped, requestLoadedNativeCandidate: async (method: string, params: Record<string, unknown>,
    _ms: number, signal: AbortSignal, context: { beforeDispatch?(): Promise<void> }) => {
    await workerGate;
    await context.beforeDispatch?.(); signal.throwIfAborted();
    if (phase !== "loaded") throw new Error("Fixture has no loaded owner.");
    return worker(method, params);
  } } as unknown as EngineSupervisor);
  const gateway = new MobileGateway(repository, {
    ingestPaths: async () => [], instanceStatus: async () => ({ brainId: BRAIN, phase, learnedRuntimeResident: phase === "loaded",
      autoLoad: false, revision: 0, pausedJobIds: [], reconnect: [], updatedAt: time })
  }, new UnusedChat(), undefined, undefined, undefined, undefined, undefined, undefined, undefined, { controller });
  cleanups.push(async () => { await gateway.stop(); await rm(root, { recursive: true, force: true }); });
  const session = await gateway.startPairing({ allowLan: false });
  const base = `http://127.0.0.1:${session.port}`;
  const pair = await fetch(`${base}/v1/pair`, { method: "POST", headers: { "content-type": "application/json", connection: "close" },
    body: JSON.stringify({ code: session.code, deviceName: "Synthetic companion" }) });
  expect(pair.status).toBe(201);
  const { token, device } = await pair.json() as { token: string; device: { id: string } };
  const route = `${base}/v1/brains/${BRAIN}/evolution`;
  const request = (body?: object, auth = true) => fetch(route, { method: body ? "POST" : "GET",
    headers: { ...(auth ? { authorization: `Bearer ${token}` } : {}), "content-type": "application/json", connection: "close" },
    ...(body ? { body: JSON.stringify(body) } : {}) });
  const list = async () => {
    const response = await request();
    expect(response.status).toBe(200);
    return await response.json() as { brainId: string; schemaVersion: number; runs: Array<{
      runId: string; candidateId: string; state: string; activity: string; revision: string; actions: string[];
    }> };
  };
  const control = (command: string, run: { candidateId: string; revision: string }) => request({ command, confirmed: true,
    candidateId: run.candidateId, revision: run.revision });
  return { request, list, control, calls, unscoped, controller, revoke: () => gateway.revoke(device.id),
    holdWorker: (until: Promise<void>) => { workerGate = until; }, setPhase: (next: typeof phase) => { phase = next; } };
}

it("lists only saved public evidence and does not install a phone-started candidate even under Full permissions", async () => {
  const { request, list, calls, unscoped } = await fixture();
  expect((await request(undefined, false)).status).toBe(401);
  expect(await list()).toEqual({ brainId: BRAIN, schemaVersion: 1, runs: [] });
  const started = await request({ command: "train", confirmed: true, objective: "private fixture objective", text: "private fixture example" });
  expect(started.status).toBe(202);
  const { runId } = await started.json() as { runId: string };
  const reviewed = await vi.waitFor(async () => {
    const value = await list();
    expect(value.runs).toEqual([expect.objectContaining({ runId, activity: "evolution", state: "awaiting-review",
      actions: ["stop", "install"], revision: expect.stringMatching(/^[a-f0-9]{64}$/) })]);
    return value;
  });
  expect(JSON.stringify(reviewed)).not.toMatch(/private|workerCandidate|benchmarkSha256/);
  expect(calls).toEqual([{ method: "evolution.propose", args: expect.objectContaining({ texts: ["private fixture example"], epochs: 1,
    latentReplay: false }) }]);
  expect(unscoped).not.toHaveBeenCalled();
});

it("starts Nap only with explicit confirmation on the loaded brain and never accepts host file operands", async () => {
  const { request, list, calls, setPhase } = await fixture();
  expect((await request({ command: "nap" })).status).toBe(400);
  expect((await request({ command: "nap", confirmed: true, napDevelopment: [{ path: "/private/fixture.jsonl", records: 1 }] })).status).toBe(400);
  setPhase("unloaded");
  expect((await request({ command: "nap", confirmed: true })).status).toBe(409);
  expect(calls).toEqual([]);
  setPhase("loaded");
  expect((await request({ command: "nap", confirmed: true })).status).toBe(202);
  await vi.waitFor(async () => {
    expect((await list()).runs).toMatchObject([{ state: "rejected", activity: "nap", actions: [] }]);
  });
  expect(calls).toEqual([{ method: "evolution.propose", args: expect.objectContaining({ nap: true, latentReplay: false, texts: [] }) }]);
  expect(JSON.stringify(await list())).not.toContain("/private/fixture");
});

it("binds Install and Rollback to the exact saved revision and never promotes without the protected evaluation", async () => {
  const { request, list, control, calls } = await fixture();
  expect((await request({ command: "replay", confirmed: true, objective: "Synthetic retained replay" })).status).toBe(202);
  const candidate = await vi.waitFor(async () => {
    const [item] = (await list()).runs;
    expect(item?.actions).toContain("install");
    return item!;
  });
  expect((await control("install", { ...candidate, revision: sha("0") })).status).toBe(409);
  expect((await control("rollback", candidate)).status).toBe(409);
  expect(calls.map(call => call.method)).toEqual(["evolution.propose"]);
  expect((await control("install", candidate)).status).toBe(200);
  const [promoted] = (await list()).runs;
  expect(promoted).toMatchObject({ candidateId: candidate.candidateId, state: "promoted", actions: ["rollback"] });
  expect((await control("rollback", candidate)).status).toBe(409);
  expect((await control("rollback", promoted!)).status).toBe(200);
  expect((await list()).runs).toMatchObject([{ state: "rolled-back", actions: [] }]);
  expect(calls.map(call => call.method).filter(method => method !== "evolution.list"))
    .toEqual(["evolution.propose", "evolution.evaluate", "evolution.promote", "evolution.rollback"]);
});

it("stops the reviewed isolated candidate without sending its private worker identity to the companion", async () => {
  const { request, list, control, calls, unscoped } = await fixture();
  expect((await request({ command: "replay", confirmed: true, objective: "Synthetic Stop fixture" })).status).toBe(202);
  const candidate = await vi.waitFor(async () => {
    const [item] = (await list()).runs;
    expect(item?.actions).toContain("install");
    return item!;
  });
  expect((await control("stop", candidate)).status).toBe(200);
  expect((await list()).runs).toMatchObject([{ state: "stopped", actions: [] }]);
  expect(calls.find(call => call.method === "cancel")?.args).toMatchObject({ jobId: candidate.runId, candidateIds: [WORKER] });
  expect(unscoped).not.toHaveBeenCalled();
});

it("acknowledges a saved run before dispatch and rechecks pairing at the actual worker boundary", async () => {
  const { request, list, calls, controller, holdWorker, revoke } = await fixture();
  let release = () => {};
  holdWorker(new Promise<void>(resolve => { release = resolve; }));
  try {
    expect((await request({ command: "nap", confirmed: true })).status).toBe(202);
    expect((await list()).runs).toMatchObject([{ activity: "nap", state: "experimenting" }]);
    expect(calls).toEqual([]);
    await revoke();
    expect((await request()).status).toBe(401);
  } finally { release(); }
  await vi.waitFor(async () => {
    expect(await controller.listSavedTraining(BRAIN)).toMatchObject([{ state: "failed", actions: [] }]);
  });
  expect(calls).toEqual([]);
});
