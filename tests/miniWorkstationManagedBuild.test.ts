import { createHash } from "node:crypto";
import { cp, mkdir, mkdtemp, readFile, readdir, realpath, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, delimiter, dirname, join, resolve } from "node:path";
import { expect, it, vi } from "vitest";
import { canonicalBasicData } from "../src/main/basicNativeArchitecture";
import { BrainRepository } from "../src/main/brainRepository";
import { BrainService, RuntimeJobManager } from "../src/main/brainService";
import { BuildInitializationCoordinator } from "../src/main/buildInitializationCoordinator";
import { BuildInitializationPlanStore } from "../src/main/buildInitializationPlan";
import { BuildResourceSelectionStore } from "../src/main/buildResourceSelections";
import type { EngineEvent } from "../src/main/engineSupervisor";
import { EngineSupervisorPool } from "../src/main/engineSupervisorPool";
import { managedMemoryInventoryLaunch, readManagedMemoryInventory } from "../src/main/managedMemoryInventory";
import { MINI_POOLED_RUNTIME_PROFILE } from "../src/main/miniNativeArchitecture";
import { GIB, ResourcePlanner } from "../src/main/resourcePlanner";
import { createRuntimeResidencyCollector } from "../src/main/runtimeResidencyCollector";
import { readSavedMiniRuntimeShape, readSavedMiniRuntimeShapeFromPaths } from "../src/main/savedRuntimeShape";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { DEFAULT_CONFIG, type CreateBrainRequest, type WorkingMemoryPlanRequest } from "../src/shared/types";

const python = process.env.OMNI_MINI_RCC_PYTHON?.trim();
const armed = process.env.OMNI_MINI_VERIFY_WORKSTATION_BUILD === "1" && Boolean(python);
const retainedBuild = process.env.OMNI_MINI_RETRY_RETAINED_BUILD?.trim();
const timeoutMs = 8 * 60 * 60 * 1000;
const sha = (value: string | Buffer) => createHash("sha256").update(value).digest("hex");
const record = (value: unknown): Record<string, unknown> => {
  if (value === null || typeof value !== "object" || Array.isArray(value)) throw new Error("Expected exact native record data.");
  return value as Record<string, unknown>;
};

const geometry = { dModel: 192, layers: 6, workingMemoryItems: 32, workspaceLatents: 8, maxSequenceLength: 2048 };
const storageBytes = 3 * GIB;
const curriculum = {
  id: "omni-local-capability-curriculum-5",
  sha256: "1580d5513347e2f91ee289e0888d00513e58b19babeaa47681c5de8ea19f0b53",
  contractSha256: "a34b1c39da6661ab313dbb0d3379b23ba91209f8e8cc8194ff21688698fec3a3",
  groups: { actionExamples: 34, toolTrajectories: 27, negativeToolExamples: 6, syntheticModalityFixtures: 0, imaginationSelectorFixtures: 0 }
};

async function copyFailedMiniBuild(sourceRoot: string, destination: string) {
  const source = await realpath(sourceRoot);
  if (source !== resolve(sourceRoot) || dirname(source) !== await realpath(tmpdir()) ||
      !/^omni-mini-workstation-build-[A-Za-z0-9]{6}$/.test(basename(source)))
    throw new Error("Only a canonical disposable Workstation test directory may be retried.");
  const library = join(source, "brains");
  if (await realpath(library) !== library) throw new Error("The disposable Mini library is not canonical.");
  const owners = (await readdir(library, { withFileTypes: true })).filter(entry =>
    entry.isDirectory() && /^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/.test(entry.name));
  expect(owners).toHaveLength(1);
  const id = owners[0]!.name, storage = join(library, id);
  if (await realpath(storage) !== storage) throw new Error("The disposable Mini test owner is not canonical.");
  const reviewPlainTree = async (directory: string): Promise<void> => {
    for (const entry of await readdir(directory, { withFileTypes: true })) {
      if (entry.isDirectory()) await reviewPlainTree(join(directory, entry.name));
      else if (!entry.isFile()) throw new Error("Retained Mini test evidence contains a linked or special file.");
    }
  };
  await reviewPlainTree(storage);
  const paths = ["brain.json", "initialization.json", "engine/brain.json", "engine/origin/brain.json"];
  const evidence = await Promise.all(paths.map(path => readFile(join(storage, path))));
  const outer = JSON.parse(evidence[0]!.toString("utf8")), initialization = JSON.parse(evidence[1]!.toString("utf8"));
  const foundation = JSON.parse(evidence[3]!.toString("utf8"));
  expect(outer).toMatchObject({ id, name: "Disposable Workstation Mini Build", readiness: { state: "failed" },
    config: { architectureChoice: "mini", nativeArchitecture: { formatVersion: 8, runtimeProfile: MINI_POOLED_RUNTIME_PROFILE, shape: geometry } } });
  expect(initialization).toMatchObject({ phase: "failed", failure: { phase: "initial-learning" }, tasks: [] });
  expect(foundation.ground_up_training_manifest.trainingReceipt.recordsVisited).toBe(67);
  await cp(storage, join(destination, id), { recursive: true, force: false, errorOnExist: true, preserveTimestamps: true });
  return { id, immutableOriginSha256: sha(evidence[3]!), verifyUnchanged: async () => {
    for (const [index, path] of paths.entries()) expect(sha(await readFile(join(storage, path)))).toBe(sha(evidence[index]!));
  } };
}

it.skipIf(!armed)("completes a genuine managed Workstation Mini Build and cold reopens its learned state", async ({ onTestFinished }) => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-mini-workstation-build-")));
  const elapsed = performance.now();
  const milestone = (label: string, details?: unknown) => console.log(
    `[Workstation Mini +${((performance.now() - elapsed) / 1000).toFixed(1)}s] ${label}${details === undefined ? "" : ` ${JSON.stringify(details)}`}`);
  milestone("isolated verification root", root);
  let engine: EngineSupervisorPool | undefined, registry: SharedResourceRegistry | undefined;
  let retained: Awaited<ReturnType<typeof copyFailedMiniBuild>> | undefined;
  let brainId: string | undefined, passed = false, workerRetired = false;
  let retirement: Promise<void> | undefined;
  const retire = () => retirement ??= (async () => {
    try { if (brainId && engine) await engine.stopBrain(brainId); }
    finally { await engine?.stop(); }
    workerRetired = (engine?.managedProcessIds.length ?? 0) === 0;
    if (!workerRetired) throw new Error("Disposable verifier has an unsettled Worker; retained its evidence.");
  })();
  // Vitest can time out before the Build's awaited RPC unwinds.
  onTestFinished(retire);
  try {
    for (const name of ["OMNI_SHARED_RESOURCE_LEDGER", "OMNI_MEMORY_OWNER_SCOPE", "OMNI_MEMORY_BRAIN_OWNER_ID",
      "OMNI_MEMORY_BRAIN_WORKER_PID", "OMNI_MEMORY_OWNER_SESSION", "OMNI_MEMORY_OWNER_PID",
      "OMNI_ACCELERATOR_SDK_BACKEND", "OMNI_TORCH_ACCELERATOR_BACKEND", "OMNI_PACKAGED_ENGINE_REQUIRED"])
      vi.stubEnv(name, undefined);
    vi.stubEnv("OMNI_HOME", root);
    vi.stubEnv("OMNI_UNLEARNING_SOURCE_FENCE_ROOT", join(root, "private-source-fences"));
    vi.stubEnv("PYTHONPATH", [process.cwd(), resolve("engine"), ...(process.env.PYTHONPATH ?? "").split(delimiter).filter(Boolean).map(path => resolve(path))].join(delimiter));
    vi.stubEnv("OMP_NUM_THREADS", "1");
    vi.stubEnv("OPENBLAS_NUM_THREADS", "1");

    const repository = new BrainRepository(join(root, "brains"));
    await mkdir(repository.root);
    if (retainedBuild) {
      retained = await copyFailedMiniBuild(retainedBuild, repository.root);
      brainId = retained.id;
      milestone("copied the exact failed Build; its original evidence remains untouched", { brainId });
    }
    const planner = new ResourcePlanner(repository.root);
    const shared = registry = new SharedResourceRegistry(join(root, "private-main", "quotas.sqlite3"));
    const acceleration = async () => true;
    const pool = engine = new EngineSupervisorPool({ appPath: process.cwd(), workerPath: resolve("engine/worker.py"),
      pythonCommand: python!, sharedResourceLedgerPath: shared.ledgerPath, memoryOwnerSession: shared.inventorySession,
      readAccelerationEnabled: acceleration });
    const service = new BrainService(repository, pool, planner, undefined, shared, acceleration);
    const coordinator = new BuildInitializationCoordinator(repository, service, new RuntimeJobManager(service, pool),
      new BuildResourceSelectionStore(join(root, "build-selections.json")));
    let revision = 0;
    pool.on("worker-started", (event: { brainId?: string; pid?: number }) => {
      revision++;
      brainId ??= event.brainId;
      milestone("owned Worker started", event);
    });
    pool.on("worker-closed", (event: { brainId?: string; pid?: number }) => { revision++; milestone("owned Worker closed", event); });
    pool.on("diagnostic", value => milestone("Worker diagnostic", String(value)));
    pool.on("activity", (event: { method: string; state: string }) => {
      if (event.method === "learn_experience" || event.method === "learn_capability_pack") milestone("initial lesson", event);
    });
    const launch = managedMemoryInventoryLaunch({ appPath: process.cwd(), pythonCommand: python });
    const collect = createRuntimeResidencyCollector({
      owners: () => pool.ownedBrainIds().map(id => ({ brainId: id, processIds: pool.ownedManagedProcessIds(id) })),
      familyProcessIds: () => [process.pid, ...pool.managedProcessIds], revision: () => revision,
      read: ids => readManagedMemoryInventory(launch, ids), publishOwnerProcessInventory: sample => shared.publishOwnerProcessInventory(sample)
    });
    shared.setRuntimeResidencyCollector(() => shared.withProcessInventoryMeasurement(collect, pool.ownedBrainIds()));

    const workingMemory = { architectureChoice: "mini", hardwareTier: "workstation", mode: "manual", requestedItems: "32",
      requestedContextTokens: "2048", systemRamMode: "manual", systemRamSharePercent: 30, storagePoolMode: "manual",
      storagePoolBytes: String(storageBytes), acceleratorAvailable: false } satisfies WorkingMemoryPlanRequest;
    const config = { ...DEFAULT_CONFIG, name: "Disposable Workstation Mini Build", architectureChoice: "mini" as const,
      workingMemoryMode: "manual" as const, extendedWorkingMemory: false, workingMemorySlots: 32, contextWindowTokens: 2048,
      systemRamMode: "manual" as const, systemRamSharePercent: 30, storagePoolMode: "manual" as const, storagePoolBytes: storageBytes,
      memoryOffloadBytes: 0, contextOffloadBudgetBytes: 0 };
    const request = { hardwareTier: "workstation", personalized: false, config, workingMemory } satisfies CreateBrainRequest;
    const plan = await planner.plan(workingMemory, { hardwareTier: "workstation", architectureChoice: "mini", enforceContextFloor: true });
    milestone("live Main Build admission", { allowed: plan.allowed, blockers: plan.blockers, headroom: plan.buildHeadroom,
      selectedRamBytes: plan.resources.systemRamBudgetBytes, availableSafeRamBytes: plan.resources.availableSafeRamBytes,
      selectedDiskBytes: plan.resources.sharedStoragePoolBytes, diskFreeBytes: plan.diskSpace.diskFreeBytes });
    expect(plan.allowed, plan.blockers.join(" ")).toBe(true);
    const descriptor = plan.nativeArchitecture;
    if (descriptor?.formatVersion !== 8) throw new Error("Live planner did not select native Mini format 8.");
    expect(descriptor).toMatchObject({ hardwareTier: "workstation", runtimeProfile: MINI_POOLED_RUNTIME_PROFILE, shape: geometry,
      sizing: { artifactPayloadBytes: 238_213, logicalWeightCount: 6_353_599 } });
    expect(plan.resources.sharedStoragePoolBytes).toBe(storageBytes);
    expect(plan.resources.configuredMemorySpillBytes).toBe(0);
    expect(plan.context.evidence.contextOffloadBudgetBytes).toBe(0);

    let lastProgress = "", readiness: unknown;
    const reportFoundation = (event: EngineEvent) => {
      if (event.type !== "build-progress") return;
      const data = record(event.data), metrics = record(data.metrics);
      if (retained && (data.phase === "allocating" || data.phase === "capability-curriculum" || data.phase === "action-policy"))
        throw new Error("Retried Mini was about to repeat its already committed built-in curriculum.");
      const witness = `${data.phase}:${metrics.recordsVisited ?? ""}`;
      if (witness !== lastProgress) {
        lastProgress = witness;
        milestone("foundation", { phase: data.phase, recordsVisited: metrics.recordsVisited, message: event.message });
      }
      if (data.phase === "complete") {
        readiness = metrics.readinessChecks;
        milestone("baked foundation closed; completing ordinary desktop initial lessons");
      }
    };
    const ready = retained ? await coordinator.retry(retained.id, reportFoundation) : await coordinator.create(request, reportFoundation);
    brainId = ready.id;
    expect(ready.readiness.state).toBe("ready");
    expect((await repository.get(brainId)).readiness.state).toBe("ready");
    expect(ready.config.nativeArchitecture).toEqual(descriptor);
    if (!retained) expect(readiness).toMatchObject({ nativeCoreInitialized: true, capabilityCurriculum: true, toolTrainingRecorded: true,
      exactMiniForward: true, packedProvenance: true, immutableRecoveryOrigin: true });
    else expect(await new BuildInitializationPlanStore(repository).get(brainId)).toBeUndefined();
    milestone("durable desktop Ready", { brainId, architecture: descriptor.sha256 });

    const storage = repository.brainDirectory(brainId), live = await readSavedMiniRuntimeShape(storage, brainId);
    const origin = join(storage, "engine", "origin"), originRoot = join(origin, "brain.json");
    const original = await readSavedMiniRuntimeShapeFromPaths({ boundaryDirectory: origin, metadataPath: originRoot,
      stateDirectory: join(origin, "state") }, brainId);
    if (retained) expect(original.metadataSha256).toBe(retained.immutableOriginSha256);
    const manifest = record(record(JSON.parse(await readFile(originRoot, "utf8"))).ground_up_training_manifest);
    expect(manifest).toMatchObject({ id: curriculum.id, sha256: curriculum.sha256, sourceRecords: 67, originKind: "ground-up",
      externalWeightFiles: [], pretrainedTextCortex: null, architectureScale: { hardwareTier: "workstation", dimensions: 192, layers: 6,
        nativeArchitectureSha256: descriptor.sha256 } });
    expect(original.descriptor).toEqual(descriptor);
    expect(live.descriptor).toEqual(descriptor);
    const { contentSha256, ...receipt } = record(manifest.trainingReceipt);
    expect(receipt).toMatchObject({ format: "omni-ground-up-training-receipt", formatVersion: 2,
      transaction: "create-before-first-durable-checkpoint", trainingProtocol: "declared-tool-action-only-v2",
      curriculumId: curriculum.id, curriculumSha256: curriculum.sha256, contractSha256: curriculum.contractSha256,
      recordsExpected: 67, recordsVisited: 67, recordGroupsExpected: curriculum.groups, recordGroupsVisited: curriculum.groups,
      completeCoverage: true, parametersChanged: true, substrateChanged: true, pretrainedWeights: false,
      parameterChecksumAfter: original.parameterChecksum });
    expect(receipt.parameterChecksumBefore).toMatch(/^[a-f0-9]{64}$/);
    expect(receipt.parameterChecksumBefore).not.toBe(original.parameterChecksum);
    expect(sha(canonicalBasicData(receipt))).toBe(contentSha256);
    milestone("native birth receipt matches immutable origin", { records: 67, receipt: contentSha256, originChecksum: original.parameterChecksum });

    const inspectMounted = async () => pool.request<{ brainId: string; parameterChecksum: string }>("state",
      { brainId, storagePath: storage, eventLimit: 1 });
    const builtPid = pool.pidForBrain(brainId);
    expect(builtPid).toBeDefined();
    expect(await inspectMounted()).toMatchObject({ brainId, parameterChecksum: live.parameterChecksum });
    expect(await service.unloadInstance(brainId)).toMatchObject({ phase: "unloaded", learnedRuntimeResident: false });
    expect(pool.ownedManagedProcessIds(brainId)).toEqual([]);
    milestone("original managed Worker retired; reopening saved state", { priorPid: builtPid });

    expect(await service.loadInstance(brainId)).toMatchObject({ phase: "loaded", learnedRuntimeResident: true });
    const reopenedPid = pool.pidForBrain(brainId);
    expect(reopenedPid).toBeDefined();
    expect(reopenedPid).not.toBe(builtPid);
    expect(await inspectMounted()).toMatchObject({ brainId, parameterChecksum: live.parameterChecksum });
    const after = await readSavedMiniRuntimeShape(storage, brainId);
    expect(after).toMatchObject({ stateGeneration: live.stateGeneration, parameterChecksum: live.parameterChecksum, descriptor });
    expect(sha(await readFile(originRoot))).toBe(original.metadataSha256);
    expect(await service.unloadInstance(brainId)).toMatchObject({ phase: "unloaded", learnedRuntimeResident: false });
    expect(pool.ownedManagedProcessIds(brainId)).toEqual([]);
    milestone("cold reopen matched selected learned checksum; replacement Worker retired", { pid: reopenedPid, checksum: live.parameterChecksum });
    passed = true;
  } finally {
    try {
      await retire();
    } finally {
      registry?.close();
      vi.unstubAllEnvs();
      try { await retained?.verifyUnchanged(); }
      catch (error) { passed = false; throw error; }
      finally {
        if (passed && workerRetired) await rm(root, { recursive: true, force: true });
        else milestone("verification did not complete; evidence retained", root);
      }
    }
  }
}, timeoutMs);
