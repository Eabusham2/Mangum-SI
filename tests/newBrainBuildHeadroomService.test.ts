/** Main Build boundary control flow; no native Worker is launched. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { EventEmitter } from "node:events";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { BrainService, RuntimeJobManager } from "../src/main/brainService";
import { BrainRepository } from "../src/main/brainRepository";
import { BuildInitializationPlanStore, type InitialFoundationPlan } from "../src/main/buildInitializationPlan";
import { BuildResourceSelectionStore } from "../src/main/buildResourceSelections";
import { ENGINE_REQUEST_NO_DEADLINE, type EngineSupervisor } from "../src/main/engineSupervisor";
import { makeMiniNativeArchitecture } from "../src/main/miniNativeArchitecture";
import { GIB, MIB, ResourcePlanner } from "../src/main/resourcePlanner";
import { PersonalizedBuildMaterialService } from "../src/main/personalizedBuildMaterial";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { UserProfileService } from "../src/main/userProfileService";
import { DEFAULT_CONFIG, type CreateBrainRequest, type RuntimeJob, type WorkingMemoryResourcePlan } from "../src/shared/types";

function inertJobWaiter() {
  const job: RuntimeJob = { id: "inert-long-job", brainId: "inert-owner", kind: "ingestion", state: "running",
    progress: 0, label: "Inert ongoing work", createdAt: new Date(0).toISOString(), updatedAt: new Date(0).toISOString() };
  const cancel = vi.fn(async (_id: string) => ({ ...job, state: "cancelled" as const }));
  const owner = Object.assign(new EventEmitter(), { jobs: new Map([[job.id, job]]), cancel,
    trainingLog: { flush: async () => undefined } });
  return { owner, job, cancel, wait: (timeoutMs?: number) => RuntimeJobManager.prototype.wait.call(
    owner as unknown as RuntimeJobManager, job.id, undefined, timeoutMs) };
}

it("lets a default long-job wait run past ten minutes and receive its eventual completion", async () => {
  vi.useFakeTimers();
  const f = inertJobWaiter();
  try {
    const pending = f.wait().then(job => ({ job }), error => ({ error }));
    await vi.advanceTimersByTimeAsync(11 * 60_000);
    expect(f.cancel).not.toHaveBeenCalled();
    f.job.state = "complete"; f.owner.emit("event", { job: f.job });
    await expect(pending).resolves.toEqual({ job: f.job });
    expect(f.owner.listenerCount("event")).toBe(0);
  } finally { vi.useRealTimers(); }
});

it("still cancels a long-job wait when its caller explicitly requests a positive deadline", async () => {
  vi.useFakeTimers();
  const f = inertJobWaiter();
  try {
    const pending = f.wait(1000).catch(error => error);
    await vi.advanceTimersByTimeAsync(1000);
    expect(f.cancel).toHaveBeenCalledExactlyOnceWith(f.job.id);
    await expect(pending).resolves.toMatchObject({ message: "Runtime job timed out." });
    expect(f.owner.listenerCount("event")).toBe(0);
  } finally { vi.useRealTimers(); }
});

describe("new-build backend headroom before persistence", () => {
  it("refuses a superficially allowed plan with insufficient margin before any create/write/worker action", async () => {
    const create = vi.fn(async () => { throw new Error("Inert persistence boundary must never be reached"); });
    const repository = { root: "/inert/no-brain", configureUltraPortability: vi.fn(), create } as unknown as BrainRepository;
    const request = vi.fn(async () => { throw new Error("No worker is permitted"); });
    const engine = { request } as unknown as EngineSupervisor;
    const plan = {
      allowed: true, blockers: [], resources: { residentFoundationBytes: 100, systemRamBudgetBytes: 109, currentOmniAvailableBytes: 109,
        requiredStoragePoolBytes: 100, sharedStoragePoolBytes: 200, maximumStoragePoolBytes: 1000, storagePoolMode: "manual" },
      context: { evidence: { selectedContextResidentBytes: 0, estimatedResidentMemoryItemBytes: 1, reservedTrainingTransferBytes: 0 } },
      offload: { residentMemoryItems: 0 },
      diskSpace: { diskFreeBytes: 1000, mandatoryReserveBytes: 0, modelBytes: 100, checkpointBytes: 0,
        maximumWorkingMemorySpillBytes: 0, futureGrowthBytes: 0, operationWriteBytes: 0 }
    } as unknown as WorkingMemoryResourcePlan;
    const planner = { plan: vi.fn(async () => plan) } as unknown as ResourcePlanner;
    const service = new BrainService(repository, engine, planner);
    await expect(service.create({ hardwareTier: "personal", personalized: false,
      config: { ...DEFAULT_CONFIG, name: "Inert no-brain headroom check" } })).rejects.toThrow("10% headroom");
    expect(create).not.toHaveBeenCalled();
    expect(request).not.toHaveBeenCalled();
  });
});

const ultraFixtures: Array<{ root: string; registry: SharedResourceRegistry }> = [];
afterEach(async () => {
  for (const { root, registry } of ultraFixtures.splice(0)) {
    registry.close();
    await rm(root, { recursive: true, force: true });
  }
});

async function pendingUltraFixture(architectureChoice: "mini" | "basic" | "standard" | "ultra" = "ultra") {
  const root = await mkdtemp(join(tmpdir(), "omni-ultra-pending-main-"));
  const registry = new SharedResourceRegistry(join(root, "resources.sqlite3"));
  ultraFixtures.push({ root, registry });
  const repository = new BrainRepository(join(root, "brains"));
  let available = 14 * GIB;
  const planner = new ResourcePlanner(root, {
    readResources: async () => ({ totalMemoryBytes: 16 * GIB, availableMemoryBytes: available,
      diskTotalBytes: 256 * GIB, diskFreeBytes: 24 * GIB }),
    benchmark: async () => ({ measuredAt: "2026-11-07T00:00:00Z", sampleBytes: 4 * MIB,
      memoryBytesPerSecond: 12 * GIB, storageBytesPerSecond: 300 * MIB, cacheHit: true })
  });
  const selections = new BuildResourceSelectionStore(join(root, "selections.json"));
  const file = join(root, "lesson.txt"), now = new Date(0).toISOString();
  await writeFile(file, "An owned initial lesson.");
  await selections.put({ id: "owned-lesson", label: "Owned Lesson", kind: "files", paths: [file], bytes: 24,
    state: "selected", itemCount: 1, fileCount: 1, createdAt: now, updatedAt: now });
  const boundary = new Error("Stop at Ultra Worker dispatch");
  const budgetsAtDispatch: number[] = [];
  const request = vi.fn(async (_method: string, _params: Record<string, unknown>, _timeout: number) => {
    budgetsAtDispatch.push(registry.status().globalRamCeilingBytes ?? 0);
    throw boundary;
  });
  const engine = { request } as unknown as EngineSupervisor;
  const service = new BrainService(repository, engine, planner, undefined, registry);
  const plans = new BuildInitializationPlanStore(repository);
  service.setPersonalizedBuildMaterials(new PersonalizedBuildMaterialService({ selections,
    profile: new UserProfileService(join(root, "profile")), directory: join(root, "private-build-materials") }));
  let foundation!: InitialFoundationPlan;
  await expect(service.create({ hardwareTier: architectureChoice === "ultra" ? "ultra-workstation" : "personal", personalized: false,
    config: { ...DEFAULT_CONFIG, name: "Pending native boundary", architectureChoice },
    initialResources: [{ kind: "selection", selectionId: "owned-lesson" }],
    workingMemory: { mode: "manual", requestedItems: "32", requestedContextTokens: "2048",
      storagePoolMode: "manual", storagePoolBytes: String(3 * GIB) } }, undefined,
  async (brain, plan) => {
    foundation = plan;
    await plans.create(brain.id, plan, [{ kind: "selection", selectionId: "owned-lesson" }]);
  })).rejects.toBe(boundary);
  const brain = await repository.get(String(request.mock.calls[0]![1].brainId));
  const initialTimeout = request.mock.calls[0]![2];
  expect(brain.config.nativeArchitecture?.formatVersion).toBe({ mini: 8, basic: 6, standard: 5, ultra: 3 }[architectureChoice]);
  expect(brain.readiness.recovery?.foundation).toEqual({
    hardwareTier: architectureChoice === "ultra" ? "ultra-workstation" : architectureChoice === "mini" ? "workstation" : "personal",
    modalities: [], origin: "ground-up",
    ...(architectureChoice === "basic" ? { basicBirthArchitectureSha256: brain.config.nativeArchitecture?.sha256 } : {})
  });
  request.mockClear(); budgetsAtDispatch.length = 0;
  return { root, repository, registry, planner, plans, service, engine, request, boundary, brain, foundation, file, selections,
    budgetsAtDispatch, initialTimeout, setAvailableBytes: (bytes: number) => { available = bytes; } };
}

it.each(["mini", "basic", "standard", "ultra"] as const)(
  "does not put a wall-clock deadline on initial or retry %s native creation", async architectureChoice => {
    const f = await pendingUltraFixture(architectureChoice);
    await expect(f.service.resumeFoundation(f.brain.id, f.foundation)).rejects.toBe(f.boundary);
    const [method, params, timeout] = f.request.mock.calls[0]!;
    expect(method).toBe("create");
    expect([f.initialTimeout, timeout]).toEqual([ENGINE_REQUEST_NO_DEADLINE, ENGINE_REQUEST_NO_DEADLINE]);
    expect(params).toMatchObject({ config: f.brain.config, nativeArchitecture: f.brain.config.nativeArchitecture });
    expect(f.budgetsAtDispatch[0]).toBeGreaterThan(0);
  });

it("re-admits a no-Root Ultra foundation with its recorded geometry and Main-owned current source bytes", async () => {
  const f = await pendingUltraFixture(), plan = vi.spyOn(f.planner, "plan");
  await writeFile(f.file, Buffer.alloc(2 * MIB, "a"));
  await f.selections.put({ ...(await f.selections.get("owned-lesson"))!, bytes: 2 * MIB });
  await expect(f.service.resumeFoundation(f.brain.id, f.foundation)).rejects.toBe(f.boundary);
  const [method, params, timeout] = f.request.mock.calls[0]!;
  expect(method).toBe("create");
  expect([f.initialTimeout, timeout]).toEqual([ENGINE_REQUEST_NO_DEADLINE, ENGINE_REQUEST_NO_DEADLINE]);
  expect(params).toMatchObject({ brainId: f.brain.id, config: f.brain.config,
    hardwareTier: f.foundation.hardwareTier, modalities: f.foundation.modalities,
    origin: "ground-up", nativeArchitecture: f.brain.config.nativeArchitecture });
  expect((await f.repository.get(f.brain.id)).config).toEqual(f.brain.config);
  expect((await plan.mock.results[0]!.value).resources.trainingSourceBytes).toBe(2 * MIB);
  expect(f.budgetsAtDispatch[0]).toBeGreaterThan(0);
  expect(f.registry.status().activeRuntimeBudgets).toEqual([]);
});

it("refuses a changed Ultra foundation or missing Main-owned source inventory before dispatch", async () => {
  const f = await pendingUltraFixture();
  await expect(f.service.resumeFoundation(f.brain.id, { ...f.foundation, modalities: ["audio"] }))
    .rejects.toThrow(/original.*initialization plan/i);
  const withoutInventory = new BrainService(f.repository, f.engine, f.planner, undefined, f.registry);
  await expect(withoutInventory.resumeFoundation(f.brain.id, f.foundation)).rejects.toThrow(/Main-owned byte inventory/i);
  expect(f.request).not.toHaveBeenCalled();
});

it.each(["foundation", "failed-foundation"] as const)(
  "recovers a dropped Ultra readiness seed only from its validated %s journal", async phase => {
    const f = await pendingUltraFixture();
    await f.repository.save({ ...f.brain, readiness: { ...f.brain.readiness, recovery: undefined } });
    if (phase === "failed-foundation") await f.plans.fail(f.brain.id, "foundation", new Error("Interrupted before the first checkpoint"));
    await expect(f.service.resumeFoundation(f.brain.id, f.foundation)).rejects.toBe(f.boundary);
    expect(f.request.mock.calls[0]?.[1]).toMatchObject({ config: f.brain.config, nativeArchitecture: f.brain.config.nativeArchitecture });
    expect(f.registry.status().activeRuntimeBudgets).toEqual([]);
  });

it("refuses a wrong-identity Ultra recovery journal and still rejects unknown recovery tiers", async () => {
  const f = await pendingUltraFixture(), brain = structuredClone(f.brain);
  brain.readiness.recovery!.foundation.hardwareTier = "unknown-tier" as "micro";
  await f.repository.save(brain);
  expect((await f.repository.get(brain.id)).readiness.recovery).toBeUndefined();
  const journal = await f.plans.get(brain.id);
  await writeFile(join(f.repository.brainDirectory(brain.id), "initialization.json"), JSON.stringify({ ...journal, brainId: "another-mind" }));
  await expect(f.service.resumeFoundation(brain.id, f.foundation)).rejects.toThrow(/recovery plan/i);
  expect(f.request).not.toHaveBeenCalled();
});

it("refuses a pending Ultra retry under live resource pressure without changing its descriptor", async () => {
  const f = await pendingUltraFixture();
  f.setAvailableBytes(MIB);
  await expect(f.service.resumeFoundation(f.brain.id, f.foundation)).rejects.toThrow(/cannot retry safely|10% headroom/i);
  expect(f.request).not.toHaveBeenCalled();
  expect((await f.repository.get(f.brain.id)).config).toEqual(f.brain.config);
  expect(f.registry.status().activeRuntimeBudgets).toEqual([]);
});

it.each(["ready", "learned", "merged", "initial-learning", "failed-initial-learning", "running-task", "material-manifest", "corrupt-root"] as const)(
  "never treats an Ultra %s with a missing or invalid checkpoint as a new foundation", async state => {
    const f = await pendingUltraFixture(), brain = structuredClone(f.brain);
    if (state === "ready") brain.readiness.state = "ready";
    if (state === "learned") brain.counters.plasticityEvents = 1;
    if (state === "merged") brain.lineage.parentIds = ["parent-one", "parent-two"];
    if (state === "initial-learning") await f.plans.foundationReady(brain.id);
    if (state === "failed-initial-learning") await f.plans.fail(brain.id, "initial-learning", new Error("Interrupted learning"));
    if (state === "running-task") await f.plans.taskState(brain.id, "owned-lesson", "running");
    if (state === "material-manifest") await f.plans.taskState(brain.id, "owned-lesson", "pending", { manifestId: "started-material" });
    if (state === "corrupt-root") {
      const engineDirectory = join(f.repository.brainDirectory(brain.id), "engine");
      await mkdir(engineDirectory);
      await writeFile(join(engineDirectory, "brain.json"), "not an authenticated checkpoint");
    } else await f.repository.save(brain);
    await expect(f.service.resumeFoundation(brain.id, f.foundation)).rejects.toThrow();
    expect(f.request).not.toHaveBeenCalled();
  });

function miniBuildFixture(planner?: ResourcePlanner) {
  const create = vi.fn(async () => { throw new Error("Mini Build must not reach persistence"); });
  const request = vi.fn(async () => { throw new Error("Mini Build must not reach a Worker"); });
  const repository = { root: "/inert/no-brain", configureUltraPortability: vi.fn(), create } as unknown as BrainRepository;
  const engine = { request } as unknown as EngineSupervisor;
  const actualPlanner = planner ?? new ResourcePlanner("/inert/no-brain", {
    readResources: async () => ({ totalMemoryBytes: 16 * GIB, availableMemoryBytes: 14 * GIB,
      diskTotalBytes: 256 * GIB, diskFreeBytes: 24 * GIB }),
    benchmark: async () => ({ measuredAt: "2026-11-07T00:00:00.000Z", sampleBytes: 4 * MIB,
      memoryBytesPerSecond: 12 * GIB, storageBytesPerSecond: 300 * MIB, cacheHit: true })
  });
  return { service: new BrainService(repository, engine, actualPlanner), create, request, planner: actualPlanner };
}

const freshMini: CreateBrainRequest = { hardwareTier: "micro", personalized: false,
  config: { ...DEFAULT_CONFIG, name: "Inert Mini Build", architectureChoice: "mini" }, workingMemory: { mode: "auto" } };

it("refuses an explicitly chosen Mini before persistence if its primary storage is too small", async () => {
  const { service, create, request, planner } = miniBuildFixture();
  const plan = vi.spyOn(planner, "plan");
  await expect(service.create({ ...freshMini,
    workingMemory: { mode: "auto", storagePoolMode: "manual", storagePoolBytes: String(64 * MIB) } }))
    .rejects.toThrow(/cannot be built safely:.*storage pool/i);
  expect(plan).toHaveBeenCalledOnce();
  expect(create).not.toHaveBeenCalled();
  expect(request).not.toHaveBeenCalled();
});

it.each(["config", "workingMemory", "outer"] as const)(
  "rejects renderer Mini constructor data in the %s Build request before planning", async placement => {
    const { service, create, request, planner } = miniBuildFixture();
    const plan = vi.spyOn(planner, "plan");
    const selected = { nativeArchitecture: { formatVersion: 8 } };
    const supplied = { ...freshMini,
      ...(placement === "config" ? { config: { ...freshMini.config, ...selected } } : {}),
      ...(placement === "workingMemory" ? { workingMemory: { ...freshMini.workingMemory, mode: "auto", ...selected } } : {}),
      ...(placement === "outer" ? selected : {})
    } as unknown as CreateBrainRequest;
    await expect(service.create(supplied)).rejects.toThrow(/Mini Build.*Main-selected descriptor/);
    expect(plan).not.toHaveBeenCalled();
    expect(create).not.toHaveBeenCalled();
    expect(request).not.toHaveBeenCalled();
  });

it("never lets an apparently allowed Mini Build substitute a missing native descriptor", async () => {
  const planner = { plan: async () => ({ allowed: true, blockers: [] }) } as unknown as ResourcePlanner;
  const { service, create, request } = miniBuildFixture(planner);
  await expect(service.create(freshMini)).rejects.toThrow(/Mini Build.*Main-selected descriptor/);
  expect(create).not.toHaveBeenCalled();
  expect(request).not.toHaveBeenCalled();
});

it.each(["auto", "manual"] as const)("binds an admitted %s Mini Build to Main's issued geometry at persistence", async mode => {
  const { service, create, request, planner } = miniBuildFixture();
  const selection = { mode, architectureChoice: "mini" as const,
    ...(mode === "manual" ? { requestedContextTokens: "2048", requestedItems: "32" } : {}) };
  const reviewed = await planner.plan(selection, { hardwareTier: "micro", enforceContextFloor: true });
  expect(reviewed.allowed).toBe(true);
  const issued = reviewed.nativeArchitecture;
  expect(issued?.formatVersion).toBe(8);
  await expect(service.create({ ...freshMini, config: { ...DEFAULT_CONFIG },
    workingMemory: selection })).rejects.toThrow("Mini Build must not reach persistence");
  expect(create).toHaveBeenCalledWith(expect.objectContaining({ architectureChoice: "mini", nativeArchitecture: issued,
    workingMemoryMode: mode,
    workingMemorySlots: reviewed.selectedItems, contextWindowTokens: reviewed.context.selectedTokens }), expect.anything());
  expect(request).not.toHaveBeenCalled();
});

it("records the pooled Workstation birth and sends that same tier to the Worker when Build detects Micro", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-mini-fixed-birth-main-"));
  try {
    const { planner } = miniBuildFixture();
    const repository = new BrainRepository(root);
    const boundary = new Error("Stop at native Worker dispatch");
    const request = vi.fn(async (_method: string, _params: Record<string, unknown>, _timeout: number) => { throw boundary; });
    const service = new BrainService(repository, { request } as unknown as EngineSupervisor, planner);
    await expect(service.create({ ...freshMini, workingMemory: { mode: "manual", requestedItems: "32", requestedContextTokens: "2048",
      storagePoolMode: "manual", storagePoolBytes: String(3 * GIB) } })).rejects.toBe(boundary);

    expect(request).toHaveBeenCalledOnce();
    const [method, wire, timeout] = request.mock.calls[0]!;
    expect([method, timeout]).toEqual(["create", ENGINE_REQUEST_NO_DEADLINE]);
    expect(wire).toMatchObject({ hardwareTier: "workstation", nativeArchitecture: { formatVersion: 8,
      hardwareTier: "workstation", runtimeProfile: "native-mini-littlebit-f16-pooled-v1",
      shape: { dModel: 192, layers: 6, workingMemoryItems: 32, maxSequenceLength: 2048 },
      sizing: { artifactPayloadBytes: 238_213 } } });
    const saved = await repository.get(String(wire.brainId));
    expect(saved.config.nativeArchitecture).toEqual(wire.nativeArchitecture);
    expect(saved.readiness.recovery?.foundation.hardwareTier).toBe("workstation");
    expect(saved.journal?.some(entry => entry.summary.startsWith("Build profile: workstation;"))).toBe(true);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

it.each([["invalid", /Invalid hardware tier/], ["ultra-workstation", /Ultra/i]] as const)(
  "does not normalize a %s hardware tier into a valid Mini Build", async (hardwareTier, error) => {
    const { service, create, request } = miniBuildFixture();
    await expect(service.create({ ...freshMini, hardwareTier: hardwareTier as CreateBrainRequest["hardwareTier"] })).rejects.toThrow(error);
    expect(create).not.toHaveBeenCalled();
    expect(request).not.toHaveBeenCalled();
  });

it("refuses an allowed plan that contradicts the sealed Mini context", async () => {
  const { service, create, request, planner } = miniBuildFixture();
  const reviewed = await planner.plan({ mode: "auto", architectureChoice: "mini" }, { hardwareTier: "micro", enforceContextFloor: true });
  vi.spyOn(planner, "plan").mockResolvedValue({ ...reviewed, allowed: true, blockers: [],
    context: { ...reviewed.context, selectedTokens: reviewed.context.selectedTokens + 1 } });
  await expect(service.create(freshMini)).rejects.toThrow(/Mini Build.*measured context/);
  expect(create).not.toHaveBeenCalled();
  expect(request).not.toHaveBeenCalled();
});

it.each(["auto", "manual"] as const)("rechecks and retries a durable pending %s Mini Build without treating an absent engine as a Load", async mode => {
  const { planner } = miniBuildFixture();
  // This is a historical born Micro, not a new Build preview.
  const historical = makeMiniNativeArchitecture({ dModel: 64, layers: 2, feedForward: 192, nHeads: 4,
    vsaDimensions: 256, routerNeurons: 64, modalityChannels: 8, imageSize: 8, audioSamples: 128, videoFrames: 2,
    workingMemoryItems: 32, workspaceLatents: 8, vocabSize: 261, maxSequenceLength: 2048, liquidMode: "cfc", liquidSteps: 3 }, "micro");
  const root = await mkdtemp(join(tmpdir(), "omni-mini-pending-main-"));
  const foundation = { hardwareTier: "micro", origin: "ground-up", modalities: ["audio"] } as const;
  const config = { ...DEFAULT_CONFIG, architectureChoice: "mini", nativeArchitecture: historical,
    workingMemoryMode: mode, contextWindowTokens: historical.shape.maxSequenceLength, workingMemorySlots: historical.shape.workingMemoryItems,
    storagePoolBytes: 3 * GIB } as const;
  const document = { id: "mini-pending-main", config, readiness: { state: "initializing",
    recovery: { foundation, resources: [] } } };
  const repository = { root, configureUltraPortability: vi.fn(),
    get: async () => document, brainDirectory: () => root } as unknown as BrainRepository;
  const terminal = new Error("inert Worker dispatch boundary");
  const request = vi.fn(async (_method: string, _params: Record<string, unknown>, _timeout: number) => { throw terminal; });
  const service = new BrainService(repository, { request } as unknown as EngineSupervisor, planner);
  try {
    const selected = { ...foundation, modalities: [...foundation.modalities] };
    await expect(service.resumeFoundation(document.id, selected)).rejects.toBe(terminal);
    expect(request).toHaveBeenCalledOnce();
    const [method, params, timeout] = request.mock.calls[0]!;
    expect([method, timeout]).toEqual(["create", ENGINE_REQUEST_NO_DEADLINE]);
    expect(params).toMatchObject({ brainId: document.id, storagePath: root, hardwareTier: "micro",
      config: { workingMemoryMode: mode, contextWindowTokens: config.contextWindowTokens },
      nativeArchitecture: { sha256: config.nativeArchitecture?.sha256 } });

    request.mockClear();
    document.readiness.state = "ready";
    await expect(service.resumeFoundation(document.id, selected)).rejects.toThrow(/Mini.*journal/);
    expect(request).not.toHaveBeenCalled();

    document.readiness.state = "initializing";
    await expect(service.resumeFoundation(document.id, { ...selected, modalities: ["image"] }))
      .rejects.toThrow(/originally selected initialization plan/);
    await mkdir(join(root, "engine"));
    await writeFile(join(root, "engine", "brain.json"), "not an authenticated journal");
    await expect(service.resumeFoundation(document.id, selected)).rejects.toThrow();
    expect(request).not.toHaveBeenCalled();
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});
