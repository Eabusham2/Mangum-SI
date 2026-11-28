import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtemp, readFile, realpath, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { promisify } from "node:util";
import { getHeapStatistics } from "node:v8";
import { expect, it, vi } from "vitest";
import { BrainActivityLedger } from "../src/main/brainActivityLedger";
import { BrainRepository, DEFAULT_TOOL_PERMISSIONS } from "../src/main/brainRepository";
import { BrainService, type NeuralChatStreamEvent } from "../src/main/brainService";
import { chatOutputCustodyFor, withSelectedMiniFileIngestReceipt } from "../src/main/chatOutputCustody";
import { consumeInternalChatOutput } from "../src/main/chatOutputNonDesktop";
import { chatOutputReceiveForecast } from "../src/main/chatOutputReceive";
import { EngineRequestError } from "../src/main/engineSupervisor";
import { EngineSupervisorPool } from "../src/main/engineSupervisorPool";
import { managedMemoryInventoryLaunch, readManagedMemoryInventory } from "../src/main/managedMemoryInventory";
import { MIB, ResourcePlanner, measuredSystemMemory, systemTransferHeadroomBytes } from "../src/main/resourcePlanner";
import { createRuntimeResidencyCollector } from "../src/main/runtimeResidencyCollector";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { sqliteFilename } from "../src/main/sqliteFilename";
import { ToolPermissionStore } from "../src/main/toolPermissionStore";
import { DEFAULT_CONFIG } from "../src/shared/types";
import { pcm16MonoWave } from "./fixtures/miniConnectedPcmFixture";
import { animatedMiniGif, stillMiniGif } from "./fixtures/miniConnectedGifFixture";

const python = process.env.OMNI_MINI_RCC_PYTHON;
const brainId = "saved-connected-mini";

class ObservedDesktopPool extends EngineSupervisorPool {
  readonly failures: unknown[] = [];
  override request<T>(...args: Parameters<EngineSupervisorPool["request"]>): Promise<T> {
    const pending = super.request<T>(...args);
    const [method] = args;
    return method === "load" || method === "suspend_instance" ? this.observeFailure(method, pending) : pending;
  }
  override instanceStatus(...args: Parameters<EngineSupervisorPool["instanceStatus"]>) {
    return this.observeFailure("instance_status", super.instanceStatus(...args));
  }
  private observeFailure<T>(method: string, pending: Promise<T>): Promise<T> {
    void pending.catch((error: unknown) => {
      if (error instanceof EngineRequestError) {
        const data = error.data as { causeClass?: string; status?: Record<string, unknown> } | undefined;
        const status = data?.status;
        this.failures.push({ method, code: error.code, cause: data?.causeClass, verified: status?.ramAdmissionVerified,
          owner: status?.projectedProcessMemoryBytes, ownerLimit: status?.systemRamBudgetBytes,
          global: status?.projectedGlobalMemoryBytes, globalLimit: status?.globalRamCeilingBytes });
      } else this.failures.push({ method, stack: error instanceof Error ? error.stack?.split("\n").slice(0, 7).join("\n") : String(error) });
    });
    return pending;
  }
}

interface DesktopFixture {
  root: string; storage: string; engineDirectory: string; rootPath: string; before: Buffer; outer: string;
  initialRoot: string;
  manifest: unknown; registry: SharedResourceRegistry; pool: ObservedDesktopPool; service: BrainService;
  repository: BrainRepository; runtimeResidency: ReturnType<typeof createRuntimeResidencyCollector>;
}

async function withDesktopFixture(run: (fixture: DesktopFixture) => Promise<void>, quietTools = false): Promise<void> {
  const root = await realpath(await mkdtemp(join(tmpdir(), "mini-connected-brain-service-load-")));
  const registry = new SharedResourceRegistry(join(root, "private-main", "quotas.sqlite3"));
  let engine: EngineSupervisorPool | undefined;
  try {
    for (const name of ["OMNI_SHARED_RESOURCE_LEDGER", "OMNI_MEMORY_OWNER_SCOPE", "OMNI_MEMORY_BRAIN_OWNER_ID",
      "OMNI_MEMORY_BRAIN_WORKER_PID", "OMNI_MEMORY_OWNER_SESSION", "OMNI_MEMORY_OWNER_PID", "OMNI_ACCELERATOR_SDK_BACKEND",
      "OMNI_TORCH_ACCELERATOR_BACKEND", "OMNI_PACKAGED_ENGINE_REQUIRED"]) vi.stubEnv(name, undefined);
    vi.stubEnv("OMNI_HOME", root);
    vi.stubEnv("OMNI_UNLEARNING_SOURCE_FENCE_ROOT", join(root, "private-source-fences"));
    const deps = (process.env.PYTHONPATH ?? "").split(delimiter).filter(Boolean).map(path => resolve(path));
    vi.stubEnv("PYTHONPATH", [process.cwd(), join(process.cwd(), "engine"), ...deps].join(delimiter));
    vi.stubEnv("OPENBLAS_NUM_THREADS", "1"); vi.stubEnv("OMP_NUM_THREADS", "1");
    const fixture = await promisify(execFile)(python!, ["-B", "tests/fixtures/miniConnectedRuntimePlanBridge.py", root], {
      env: { ...process.env, OMNI_SHARED_RESOURCE_LEDGER: join(root, "disposable-builder-quota.sqlite3") }, timeout: 40_000
    });

    const storage = join(root, brainId), engineDirectory = join(storage, "engine");
    const rootPath = join(engineDirectory, "brain.json"), before = await readFile(rootPath);
    const manifest = JSON.parse(await readFile(join(engineDirectory, "mini-connected-sources", "mini-connected-sources.json"), "utf8"));
    const outer = join(storage, "brain.json"), when = "2026-01-01T00:00:00.000Z", name = "Joined fixture";
    const config = { ...DEFAULT_CONFIG, name, architectureChoice: "mini", nativeArchitecture: manifest,
      idleCognition: false, onlineLearning: false, contextWindowTokens: 256, workingMemorySlots: 256, workingMemoryMode: "auto",
      extendedWorkingMemory: false, memoryOffloadBytes: 0, contextOffloadBudgetBytes: 0,
      storagePoolMode: "auto", storagePoolBytes: 128 * MIB };
    const document = JSON.stringify({ schemaVersion: 1, releaseFormat: "stable-1.0", id: brainId, name,
      createdAt: when, updatedAt: when, readiness: { state: "ready", startedAt: when, completedAt: when },
      lineage: { rootId: brainId, generation: 0 }, config,
      ...(quietTools ? { toolPermissions: DEFAULT_TOOL_PERMISSIONS.map(permission => ({ ...permission, level: "off" })) } : {}) });
    await writeFile(outer, document, { flag: "wx" });
    registry.observeSaved(brainId, config.storagePoolBytes); // Already committed by the fixture repository.

    const pool = engine = new ObservedDesktopPool({ appPath: process.cwd(), workerPath: join(process.cwd(), "engine", "worker.py"),
      pythonCommand: python, sharedResourceLedgerPath: registry.ledgerPath, memoryOwnerSession: registry.inventorySession,
      readAccelerationEnabled: async () => false });
    const repository = new BrainRepository(root);
    const service = new BrainService(repository, pool, new ResourcePlanner(root), undefined, registry, async () => false);
    let revision = 0;
    pool.on("worker-started", () => revision++);
    pool.on("worker-closed", () => revision++);
    const launch = managedMemoryInventoryLaunch({ appPath: process.cwd(), pythonCommand: python });
    const collect = createRuntimeResidencyCollector({ owners: () => pool.ownedBrainIds()
      .map(id => ({ brainId: id, processIds: pool.ownedManagedProcessIds(id) })),
      familyProcessIds: () => [process.pid, ...pool.managedProcessIds], revision: () => revision,
      read: ids => readManagedMemoryInventory(launch, ids),
      publishOwnerProcessInventory: inventory => registry.publishOwnerProcessInventory(inventory) });
    const runtimeResidency = () => registry.withProcessInventoryMeasurement(collect, pool.ownedBrainIds());
    registry.setRuntimeResidencyCollector(runtimeResidency);
    await run({ root, storage, engineDirectory, rootPath, before, outer, initialRoot: JSON.stringify(JSON.parse(fixture.stdout.trim()).initial),
      manifest, registry, pool, service, repository, runtimeResidency });
  } finally {
    try { await engine?.stop(); }
    finally { registry.close(); vi.unstubAllEnvs(); await rm(root, { recursive: true, force: true }); }
  }
}

it.skipIf(!python)("creates and restores a real connected Recovery Point without starting a per-brain Worker", async () => {
  await withDesktopFixture(async ({ service, pool, rootPath, before, initialRoot, registry, manifest }) => {
    expect(await service.instanceStatus(brainId)).toMatchObject({ phase: "unloaded", learnedRuntimeResident: false });
    const request = vi.spyOn(pool, "request");
    const snapshot = await service.createRecoveryPoint(brainId, "Cold connected recovery", "cold-create-restore-point");
    await writeFile(rootPath, initialRoot);  // Another genuine Root from the private fixture, no Worker is loaded.
    const restored = await service.restoreRecoveryPoint(brainId, snapshot.id, "cold-restore-mini-point");
    expect(restored).toMatchObject({ id: brainId, config: { architectureChoice: "mini", nativeArchitecture: manifest } });
    expect(await readFile(rootPath)).toEqual(before);
    expect(request.mock.calls.filter(call => call[0] === "suspend_instance")).toEqual([
      expect.arrayContaining([expect.objectContaining({ expectedMiniSelectedRootSha256: createHash("sha256").update(initialRoot).digest("hex") })])
    ]);
    expect(request.mock.calls.some(call => call[0] === "load" || call[0] === "checkpoint")).toBe(false);
    expect(pool.ownedBrainIds()).toEqual([]);
    expect(registry.activeRuntimeEpoch(brainId)).toBeUndefined();
    expect(await service.instanceStatus(brainId)).toMatchObject({ phase: "unloaded", learnedRuntimeResident: false });
  });
}, 65_000);

it.skipIf(!python)("loads and unloads the saved native joined Root via the actual BrainService lifecycle", async () => {
  await withDesktopFixture(async ({ service, pool, repository, outer, manifest, registry, root, engineDirectory, rootPath, before }) => {
    expect(await service.instanceStatus(brainId)).toMatchObject({ phase: "unloaded", learnedRuntimeResident: false });
    expect(pool.pidForBrain(brainId)).toBeUndefined();
    // The repository presents verified provenance without changing the
    // deliberately minimal outer document or requiring neural Load.
    const normalized = await readFile(outer, "utf8");
    expect(await repository.get(brainId)).toMatchObject({ id: brainId, config: { nativeArchitecture: manifest },
      provenance: { originKind: "merged-native", merge: { parentIds: ["left-mini", "right-mini"] } } });
    expect(await readFile(outer, "utf8")).toBe(normalized);
    const loaded = await service.loadInstance(brainId);
    expect(loaded, loaded.error?.message).toMatchObject({ phase: "loaded", learnedRuntimeResident: true });
    expect(pool.pidForBrain(brainId)).toBeGreaterThan(0);
    expect(registry.activeRuntimeEpoch(brainId)).toBeGreaterThan(0);
    const disk = JSON.parse(await readFile(join(root, ".resource-benchmark-v2.json"), "utf8"));
    expect(disk).toMatchObject({ volumeId: String((await stat(engineDirectory, { bigint: true })).dev),
      storageMetric: "durable-sequential-write-fsync-median" });
    expect(disk.storageBytesPerSecond).toBeGreaterThan(0);
    const unloaded = await service.unloadInstance(brainId);
    expect(unloaded, unloaded.error?.message).toMatchObject({ phase: "unloaded", learnedRuntimeResident: false });
    expect(pool.pidForBrain(brainId)).toBeUndefined();
    expect(registry.activeRuntimeEpoch(brainId)).toBeUndefined();
    const database = new DatabaseSync(sqliteFilename(registry.ledgerPath), { readOnly: true });
    try {
      database.exec("PRAGMA busy_timeout=1000");
      expect(database.prepare("SELECT count(*) AS count FROM mini_connected_load_handoffs").get()?.count).toBe(0);
    } finally { database.close(); }
    expect(await readFile(rootPath)).toEqual(before);
    expect(await readFile(outer, "utf8")).toBe(normalized);
  });
}, 100_000);

it.skipIf(!python)("delivers an actual connected Mini chat through Main custody and reads both committed ledgers cold", async () => {
  await withDesktopFixture(async ({ service, pool, registry, repository, rootPath, before, outer, engineDirectory, runtimeResidency }) => {
    const memoryReading = async (id: string) => {
      const selected = registry.status().activeRuntimeBudgets.find(row => row.brainId === id);
      if (!selected) throw new Error("Actual reply needs its current Main RAM grant.");
      const memory = await measuredSystemMemory();
      return { residency: await runtimeResidency(), ownerMaximumBytes: selected.budgetBytes,
        freeBytes: systemTransferHeadroomBytes(memory),
        heapAvailableBytes: Math.max(0, getHeapStatistics().heap_size_limit - process.memoryUsage().heapUsed) };
    };
    const received: Array<{ rawId: string; hash: string; bytes: number; pid: number }> = [];
    pool.setChatOutputReceiveAdmission(async (source, pid, requireCurrent) => {
      requireCurrent(); await registry.retryHostReceiveRetirements(); requireCurrent();
      const lease = await registry.reserveHostReceive(source.delivery.brainId, pid, source.bodyBytes,
        chatOutputReceiveForecast(source.bodyBytes), () => memoryReading(source.delivery.brainId), requireCurrent);
      received.push({ rawId: source.delivery.originalRequestId, hash: source.bodyRawSha256, bytes: source.bodyBytes, pid });
      return lease;
    });
    service.setChatOutputSourceMemoryReading(memoryReading);
    const activity: string[] = [];
    pool.on("activity", event => activity.push(`${event.method}:${event.state}`));
    pool.on("diagnostic", message => activity.push(String(message)));
    const lifecycleDetail = (message?: string) => `${message ?? ""} [${activity.slice(-18).join(", ")}] ${JSON.stringify(pool.failures)}`;
    const coldStatus = await service.instanceStatus(brainId).catch((error: unknown) => {
      throw new Error(lifecycleDetail(error instanceof Error ? error.message : String(error)), { cause: error });
    });
    expect(coldStatus).toMatchObject({ phase: "unloaded", learnedRuntimeResident: false });
    const selectedConfig = JSON.stringify(JSON.parse(await readFile(outer, "utf8")).config);
    const loaded = await service.loadInstance(brainId);
    expect(loaded, lifecycleDetail(loaded.error?.message))
      .toMatchObject({ phase: "loaded", learnedRuntimeResident: true });
    const originalPid = pool.pidForBrain(brainId)!;

    const turnId = "joined-desktop-reply", input = "hi", events: NeuralChatStreamEvent[] = [];
    const result = await service.chat(brainId, input, undefined, event => events.push(event), turnId, 4, undefined, 1_000).catch((error: unknown) => {
      const pause = error instanceof EngineRequestError ? (error.data as { resourcePause?: {
        requestedTokens?: number; maximumForwardTokens?: number; residentBudgetBytes?: number; residentBytes?: number;
        scratchBudgetBytes?: number; requiredAdditionalSpillBytes?: number; livePages?: number;
      } } | undefined)?.resourcePause : undefined;
      if (error instanceof Error && pause?.requestedTokens !== undefined && pause.maximumForwardTokens !== undefined)
        throw new Error(`${error.message} (requested ${pause.requestedTokens}, admitted ${pause.maximumForwardTokens})`, { cause: error });
      if (error instanceof Error && pause?.requiredAdditionalSpillBytes !== undefined)
        throw new Error(`${error.message} (resident ${pause.residentBytes}/${pause.residentBudgetBytes}, ${pause.livePages} pages; ` +
          `requested ${pause.requiredAdditionalSpillBytes} spill bytes under a ${pause.scratchBudgetBytes} byte scratch cap)`, { cause: error });
      throw error;
    });
    const core = chatOutputCustodyFor(result);
    expect(core).toBeDefined();
    const delivery = core!.delivery();
    expect(received).toEqual([{ rawId: delivery.originalRequestId, hash: expect.stringMatching(/^[a-f0-9]{64}$/),
      bytes: expect.any(Number), pid: originalPid }]);
    expect(delivery).toMatchObject({ brainId, turnId, inputSha256: createHash("sha256").update(input).digest("hex") });
    expect(events.filter(event => event.type === "chat-input-accepted")).toHaveLength(1);
    expect(result.humanMessage.content).toBe(input);
    if (result.generationEnd === "no-reply") expect(result.brainMessage.content).toBe("");
    else expect(result.brainMessage.content.trim()).not.toBe("");
    expect(result.trace.id).toBeTruthy();
    expect(result.proposedActions).toEqual([]);
    await consumeInternalChatOutput("agent-parent-message", result, service, async actual => {
      expect(actual).toBe(result);
      expect(chatOutputCustodyFor(actual)).toBe(core);
    });
    expect(service.chatOutputBudgetRecovery(brainId)).toBeUndefined();

    const selected = await readFile(rootPath);
    expect(selected).not.toEqual(before);
    expect(createHash("sha256").update(selected).digest("hex")).toBe(delivery.parentSha256);
    const unloaded = await service.unloadInstance(brainId);
    expect(unloaded, lifecycleDetail(unloaded.error?.message)).toMatchObject({ phase: "unloaded", learnedRuntimeResident: false });
    expect(pool.pidForBrain(brainId)).toBeUndefined();
    const host = await repository.conversationPage(brainId);
    expect(host.entries.filter(row => row.id === `message:${result.humanMessage.id}`).map(row => row.message)).toEqual([result.humanMessage]);
    expect(host.entries.filter(row => row.id === `message:${result.brainMessage.id}`).map(row => row.message)).toEqual([result.brainMessage]);
    const traceHistory = await repository.searchConversation(brainId, result.trace.id);
    expect(traceHistory.entries.filter(row => row.id === `trace:${result.trace.id}`).map(row => row.trace)).toEqual([result.trace]);
    expect(JSON.stringify(JSON.parse(await readFile(outer, "utf8")).config)).toBe(selectedConfig);

    const conversation = JSON.parse(selected.toString("utf8")).applicationState.conversation;
    const image = join(engineDirectory, conversation.path);
    expect(createHash("sha256").update(await readFile(image)).digest("hex")).toBe(conversation.sha256);
    const database = new DatabaseSync(sqliteFilename(image), { readOnly: true });
    try {
      const payload = (key: string) => JSON.parse(String(database.prepare("SELECT payload_json FROM entries WHERE entry_key=?").get(key)?.payload_json));
      expect(payload(`message:${result.humanMessage.id}`)).toMatchObject({ content: input, turn_id: turnId });
      expect(payload(`message:${result.brainMessage.id}`)).toMatchObject({ content: result.brainMessage.content, turn_id: turnId });
      expect(payload(`trace:${result.trace.id}`)).toMatchObject({ id: result.trace.id, turn_id: turnId });
      const completed = createHash("sha256").update(`${brainId}\0${turnId}\0completed-turn-v1`).digest("hex");
      expect(payload(`trace:${completed}`).turnCompleted).toMatchObject({ turnId, humanMessageId: result.humanMessage.id,
        brainMessageId: result.brainMessage.id, traceId: result.trace.id });
    } finally { database.close(); }
    const reopened = await service.loadInstance(brainId);
    expect(reopened, lifecycleDetail(reopened.error?.message))
      .toMatchObject({ phase: "loaded", learnedRuntimeResident: true });
    expect(pool.pidForBrain(brainId)).not.toBe(originalPid);
    expect(await readFile(rootPath)).toEqual(selected);
    expect((await service.unloadInstance(brainId)).phase).toBe("unloaded");
  }, true);
}, 120_000);

it.skipIf(!python)("encodes a still image through the loaded Main/Worker owner or pauses before both commits when RCC is short", async () => {
  await withDesktopFixture(async ({ root, storage, rootPath, outer, service, pool }) => {
    const path = join(root, "one-native-image.png");
    await writeFile(path, Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAANUlEQVR4nGMsqO1SxwZYLCws4BxkNuODt7+w6mCUUDUibBSygWgSCB7jgbO3sNvxg1UIqwQAfkokXtMgbtUAAAAASUVORK5CYII=", "base64"));
    const loaded = await service.loadInstance(brainId);
    expect(loaded, loaded.error?.message).toMatchObject({ phase: "loaded", learnedRuntimeResident: true });
    const workerPid = pool.pidForBrain(brainId), outerBytes = await readFile(outer), initial = await readFile(rootPath);
    const provider = vi.fn(async (method: string, params: Record<string, unknown>) => {
      if (method === "ingest") throw new Error("Generic ingest must not request trusted backend configuration for this exact native route.");
      return params;
    });
    pool.setTrustedBackendRequestProvider(provider);
    const send = pool.ingestLoadedConnectedMiniImage.bind(pool);
    let nativeFailure: unknown;
    const direct = vi.spyOn(pool, "ingestLoadedConnectedMiniImage").mockImplementation(async (...args) => {
      try { return await send(...args); } catch (error) { nativeFailure = error; throw error; }
    });
    const generic = vi.spyOn(pool, "request");
    const result = await service.ingestPaths(brainId, [path], "encode").catch((error: unknown) => error);
    expect(direct).toHaveBeenCalledTimes(1);
    expect(direct.mock.calls[0]?.[1]).toBe(workerPid);
    expect(generic.mock.calls.some(args => args[0] === "ingest")).toBe(false);
    expect(provider.mock.calls.some(args => args[0] === "ingest")).toBe(false);
    expect(pool.pidForBrain(brainId)).toBe(workerPid);
    expect(await readFile(outer)).toEqual(outerBytes);
    if (result instanceof Error) {
      if (process.env.OMNI_MINI_REQUIRE_MANAGED_IMAGE_COMMIT === "1") throw result;
      expect(result.message).toMatch(/working activity spill pool is full/);
      expect(nativeFailure).toBeInstanceOf(EngineRequestError);
      const fault = nativeFailure as EngineRequestError;
      expect(fault.data).toMatchObject({ resourcePause: expect.anything() });
      if (process.env.OMNI_MINI_IMAGE_ACCOUNTING_EVIDENCE === "1")
        console.info("Managed image resource pause", JSON.stringify((fault.data as { resourcePause?: unknown }).resourcePause));
      expect(await readFile(rootPath)).toEqual(initial);
      const activity = await BrainActivityLedger.open(storage, brainId);
      try { expect(activity.getSummary()).toMatchObject({ trainingSourceCount: 0, journalCount: 0 }); } finally { activity.close(); }
      const pending = await service.datasets.latestResumable(brainId);
      expect(pending).toBeDefined();
      expect((await service.datasets.progress(brainId, pending!.manifestId)).lastEntryReceipt).toBeUndefined();
      return;
    }
    expect(result).toMatchObject([{ source: { name: "one-native-image.png", kind: "image", learnedRecords: 1, learnedParameterSteps: 1,
      parametersChanged: true }, coverage: { complete: true, processedRecords: 1 } }]);
    expect(await readFile(rootPath)).not.toEqual(initial);
    expect((await service.unloadInstance(brainId)).phase).toBe("unloaded");
    expect(pool.pidForBrain(brainId)).toBeUndefined();
  }, true);
}, 95_000);

it.skipIf(!python)("commits managed PCM WAV with an exact tail and completes its sealed Dataset receipt cold", async () => {
  await withDesktopFixture(async ({ root, storage, rootPath, outer, repository, service, pool }) => {
    const source = pcm16MonoWave(97), path = join(root, "one-native-tone.wav");
    await writeFile(path, source, { flag: "wx" });
    const manifest = await service.datasets.create(brainId, [path]);
    const loaded = await service.loadInstance(brainId);
    expect(loaded, `${loaded.error?.message ?? ""} ${JSON.stringify(pool.failures)}`).toMatchObject({ phase: "loaded", learnedRuntimeResident: true });
    const workerPid = pool.pidForBrain(brainId), outerBytes = await readFile(outer), initial = await readFile(rootPath);
    const policyPath = new ToolPermissionStore(root).chatOutputReadPath(), initialPolicy = await readFile(policyPath);
    const provider = vi.fn(async (method: string, params: Record<string, unknown>) => {
      if (method === "ingest") throw new Error("The exact loaded WAV transport must not inject generic backend configuration.");
      return params;
    });
    pool.setTrustedBackendRequestProvider(provider);
    const generic = vi.spyOn(pool, "request");
    const direct = vi.spyOn(pool, "ingestLoadedConnectedMiniAudio");
    const wrongRate = Buffer.from(source); wrongRate.writeUInt32LE(48_000, 24);
    const invalid = join(root, "renamed-unsupported.wav");
    await writeFile(invalid, wrongRate, { flag: "wx" });
    await expect(service.ingestPaths(brainId, [invalid], "encode")).rejects.toThrow(/exact original.*PCM16 WAV/i);
    expect(direct).not.toHaveBeenCalled();
    expect(await readFile(rootPath)).toEqual(initial);
    const project = vi.spyOn(BrainActivityLedger.prototype, "commitConnectedMiniAudioIngest").mockImplementationOnce(() => {
      throw new Error("simulated host interruption after actual native WAV selection");
    });
    try {
      const result = await service.ingestManifest(brainId, manifest.id, "encode", undefined, undefined, true, undefined, false);
      expect(result.pauseReason).toMatch(/host interruption after actual native WAV selection/i);
      expect(direct).toHaveBeenCalledTimes(1);
      expect(direct.mock.calls[0]?.[1]).toBe(workerPid);
      expect(pool.pidForBrain(brainId)).toBe(workerPid);
      expect(provider.mock.calls.some(args => args[0] === "ingest")).toBe(false);
      expect(generic.mock.calls.some(args => args[0] === "ingest")).toBe(false);
      const selected = await readFile(rootPath);
      expect(selected).not.toEqual(initial);
      const receipt = (await service.datasets.progress(brainId, manifest.id)).lastEntryReceipt!;
      const sha = createHash("sha256").update(source).digest("hex");
      const traceId = createHash("sha256").update(`${brainId}\0${receipt.transactionKey}\0pcm-wav-v1`).digest("hex");
      expect(receipt).toMatchObject({ sourceId: traceId, sourceKind: "audio", contentHash: sha, sourceBytes: 238, learnedParameterSteps: 2,
        coverage: { processedRecords: 1, modalityCounts: { audio: 1 }, complete: true } });
      const native = await repository.readMiniConnectedSource(brainId);
      expect(native.pcmWavWindowSamples).toBe(64);
      const target = { kind: "audio", sourceBytes: source.length, sourceName: "one-native-tone.wav", transactionKey: receipt.transactionKey, contentSha256: sha,
        selectedRootSha256: createHash("sha256").update(selected).digest("hex") } as const;
      const pick = async (proof: unknown, current: () => void) => { current(); return proof; };
      await expect(withSelectedMiniFileIngestReceipt(storage, native, target, {}, pick)).resolves.toMatchObject({
        id: traceId, audio: { sampleRate: 16_000, windowSize: 64, windows: 2, processedSamples: 97, tailSamples: 33 },
        regions: [{ regionId: "mini-region-0", windowAssemblyIds: [expect.any(String), expect.any(String)], wholeRecordAssemblyId: expect.any(String) },
          { regionId: "mini-region-1", windowAssemblyIds: [expect.any(String), expect.any(String)], wholeRecordAssemblyId: expect.any(String) }],
      });
      await expect(withSelectedMiniFileIngestReceipt(storage, native, { ...target, sourceBytes: 240 }, {}, pick)).rejects.toThrow(/sample or window coverage/i);
      await expect(service.ingestPaths(brainId, [path], "encode")).rejects.toThrow(/already committed to another native transaction/i);
      expect(await readFile(rootPath)).toEqual(selected);

      const noHost = await BrainActivityLedger.open(storage, brainId);
      try { expect(noHost.getSummary()).toMatchObject({ trainingSourceCount: 0, journalCount: 0 }); } finally { noHost.close(); }
      await rm(path);
      expect((await service.unloadInstance(brainId)).phase).toBe("unloaded");
      const cold = await service.ingestManifest(brainId, manifest.id);
      expect(cold).toMatchObject({ paused: false, coverage: { complete: true, processedRecords: 1 },
        results: [{ source: { id: traceId, kind: "audio", bytes: 238, learnedRecords: 1, learnedParameterSteps: 2, rawTextRetained: false } }] });
      expect(pool.pidForBrain(brainId)).toBeUndefined();
      expect(await repository.get(brainId)).toMatchObject({ activity: { trainingSourceCount: 1, trainingSourceVersionCount: 1, journalCount: 1,
        learnedParameterSteps: 2 } });
      expect(await readFile(outer)).toEqual(outerBytes);
      expect(await readFile(policyPath)).toEqual(initialPolicy);
    } finally { project.mockRestore(); }
  }, true);
}, 90_000);

it.skipIf(!python).each([
  { label: "UTF-8 text", filename: "lesson.md", contents: "móss\n", kind: "text", traceSuffix: "plain-text-v1",
    records: 1, windows: 1, normalizedBytes: undefined, dialogue: undefined },
  { label: "CSV", filename: "lesson.csv", contents: "\ufeffx,y\r\n\"a\nó\",b\r\n", kind: "csv", traceSuffix: "csv-rows-v1",
    records: 2, windows: 2, normalizedBytes: 22, dialogue: undefined },
  { label: "JSON Lines dialogue", filename: "lesson.ndjson", kind: "json", traceSuffix: "json-lines-v1", records: 2,
    contents: [
      JSON.stringify({ text: "plain é", id: "not trained" }),
      JSON.stringify({ messages: [{ role: "system", content: "not learned" }, { role: "user", content: "u" },
        { role: "assistant", content: "é!" }, { role: "user", content: "v" }, { role: "assistant", content: "水?" }] }),
    ].join("\n") + "\n",
    windows: 2, normalizedBytes: 48, dialogue: { dialogueRecords: 1, dialoguePairs: 2, targetWindows: 2, targetTokens: 9 } },
  { label: "Parquet dialogue", filename: "lesson.parquet", kind: "parquet", traceSuffix: "parquet-rows-v1", contents: "",
    records: 2, windows: 2, normalizedBytes: 39, dialogue: { dialogueRecords: 2, dialoguePairs: 2, targetWindows: 2, targetTokens: 9 } },
] as const)("commits managed $label and recovers one sealed file receipt after source removal", async (
  { filename, contents, kind, traceSuffix, records, windows, normalizedBytes, dialogue }
) => {
  await withDesktopFixture(async ({ root, storage, rootPath, outer, repository, service, pool }) => {
    const path = join(root, filename);
    if (kind === "parquet")
      await promisify(execFile)(python!, ["-B", "tests/fixtures/miniConnectedParquetFixture.py", path], { timeout: 15_000 });
    else await writeFile(path, contents, { encoding: "utf8", flag: "wx" });
    const data = await readFile(path);
    const manifest = await service.datasets.create(brainId, [path]);
    const loaded = await service.loadInstance(brainId);
    expect(loaded, `${loaded.error?.message ?? ""} ${JSON.stringify(pool.failures)}`).toMatchObject({ phase: "loaded", learnedRuntimeResident: true });
    const pid = pool.pidForBrain(brainId), before = await readFile(rootPath), outerBefore = await readFile(outer);
    const direct = vi.spyOn(pool, "ingestLoadedConnectedMiniText"), generic = vi.spyOn(pool, "request");
    const steps = windows + (dialogue?.dialoguePairs ?? 0);
    const interrupted = vi.spyOn(BrainActivityLedger.prototype, kind === "parquet" ? "commitConnectedMiniParquetIngest"
      : kind === "json" ? "commitConnectedMiniJsonlIngest"
      : kind === "csv" ? "commitConnectedMiniCsvIngest" : "commitConnectedMiniTextIngest").mockImplementationOnce(() => {
      throw new Error("simulated interruption after the actual Mini document checkpoint");
    });
    try {
      const run = await service.ingestManifest(brainId, manifest.id, "encode", undefined, undefined, true, undefined, false);
      expect(run.pauseReason).toMatch(/actual Mini document checkpoint/i);
      expect(direct).toHaveBeenCalledTimes(1);
      expect(direct.mock.calls[0]?.[0].kind).toBe(kind);
      expect(direct.mock.calls[0]?.[1]).toBe(pid);
      expect(pool.pidForBrain(brainId)).toBe(pid);
      expect(generic.mock.calls.some(args => args[0] === "ingest")).toBe(false);
      const selected = await readFile(rootPath);
      expect(selected).not.toEqual(before);
      const receipt = (await service.datasets.progress(brainId, manifest.id)).lastEntryReceipt!;
      const hash = createHash("sha256").update(data).digest("hex");
      const id = createHash("sha256").update(`${brainId}\0${receipt.transactionKey}\0${traceSuffix}`).digest("hex");
      expect(receipt).toMatchObject({ sourceId: id, sourceKind: kind, contentHash: hash, sourceBytes: data.length,
        learnedParameterSteps: steps, coverage: { processedRecords: records, modalityCounts: { [kind]: records }, complete: true } });
      const native = await repository.readMiniConnectedSource(brainId);
      const target = { kind, sourceBytes: data.length, sourceName: filename, transactionKey: receipt.transactionKey,
        contentSha256: hash } as const;
      const inspect = async (proof: unknown, current: () => void) => { current(); return proof; };
      await expect(withSelectedMiniFileIngestReceipt(storage, native, target, {}, inspect)).resolves.toMatchObject({ id,
        [kind === "json" ? "jsonl" : kind]: { sourceBytes: data.length, records, windows,
          ...(normalizedBytes === undefined ? {} : { normalizedBytes }), ...dialogue }, regions: [
          { regionId: "mini-region-0", wholeRecordAssemblyId: expect.any(String) },
          { regionId: "mini-region-1", wholeRecordAssemblyId: expect.any(String) }] });
      await expect(withSelectedMiniFileIngestReceipt(storage, native, { ...target, sourceBytes: data.length + 1 }, {}, inspect))
        .rejects.toThrow(kind === "parquet" ? /Parquet.*coverage/i : kind === "json" ? /JSON Lines.*coverage/i : /source extent/i);
      const activity = await BrainActivityLedger.open(storage, brainId);
      try { expect(activity.getSummary()).toMatchObject({ trainingSourceCount: 0, journalCount: 0 }); }
      finally { activity.close(); }
      await rm(path);
      expect((await service.unloadInstance(brainId)).phase).toBe("unloaded");
      const recovered = await service.ingestManifest(brainId, manifest.id);
      expect(recovered).toMatchObject({ paused: false, coverage: { complete: true, processedRecords: records }, results: [
        { source: { id, kind, bytes: data.length, learnedParameterSteps: steps, rawTextRetained: false } }] });
      expect(pool.pidForBrain(brainId)).toBeUndefined();
      expect(await readFile(rootPath)).toEqual(selected);
      expect(await readFile(outer)).toEqual(outerBefore);
      expect(await repository.get(brainId)).toMatchObject({ activity: { trainingSourceCount: 1, journalCount: 1, learnedParameterSteps: steps } });
    } finally { interrupted.mockRestore(); }
  }, true);
}, 90_000);

it.skipIf(!python)("commits a managed animated GIF, retains ordinary still GIF, and recovers the video receipt cold", async () => {
  await withDesktopFixture(async ({ root, storage, rootPath, outer, repository, service, pool }) => {
    const path = join(root, "three-original-frames.gif"), still = join(root, "one-original-frame.gif");
    await writeFile(path, animatedMiniGif, { flag: "wx" });
    await writeFile(still, stillMiniGif, { flag: "wx" });
    const manifest = await service.datasets.create(brainId, [path]);
    const entries = []; for await (const entry of service.datasets.entries(brainId, manifest.id)) entries.push(entry);
    expect(entries.map(entry => entry.format)).toEqual(["image"]); // No relabeling of stock manifests.
    const loaded = await service.loadInstance(brainId);
    expect(loaded, `${loaded.error?.message ?? ""} ${JSON.stringify(pool.failures)}`).toMatchObject({ phase: "loaded", learnedRuntimeResident: true });
    const pid = pool.pidForBrain(brainId), outerBytes = await readFile(outer);
    const policyPath = new ToolPermissionStore(root).chatOutputReadPath(), policy = await readFile(policyPath);
    const provider = vi.fn(async (method: string, params: Record<string, unknown>) => {
      if (method === "ingest") throw new Error("GIF must not inject generic backend configuration.");
      return params;
    });
    pool.setTrustedBackendRequestProvider(provider);
    const image = vi.spyOn(pool, "ingestLoadedConnectedMiniImage"), video = vi.spyOn(pool, "ingestLoadedConnectedMiniVideo"), generic = vi.spyOn(pool, "request");
    const stillResult = await service.ingestPaths(brainId, [still], "encode");
    expect(stillResult).toMatchObject([{ source: { kind: "image", learnedRecords: 1, learnedParameterSteps: 1 }, coverage: { modalityCounts: { image: 1 } } }]);
    expect(image).toHaveBeenCalledTimes(1);
    expect(image.mock.calls[0]?.[1]).toBe(pid);
    expect(video).not.toHaveBeenCalled();
    const afterStill = await readFile(rootPath), malformed = join(root, "invalid-extent.gif");
    await writeFile(malformed, Buffer.concat([animatedMiniGif, Buffer.from(";")]), { flag: "wx" });
    await expect(service.ingestPaths(brainId, [malformed], "encode")).rejects.toThrow(/GIF.*exact container extent/i);
    expect(image).toHaveBeenCalledTimes(1);
    expect(video).not.toHaveBeenCalled();
    expect(await readFile(rootPath)).toEqual(afterStill);

    const project = vi.spyOn(BrainActivityLedger.prototype, "commitConnectedMiniVideoIngest").mockImplementationOnce(() => {
      throw new Error("simulated host interruption after actual native GIF selection");
    });
    try {
      const result = await service.ingestManifest(brainId, manifest.id, "encode", undefined, undefined, true, undefined, false);
      expect(result.pauseReason).toMatch(/host interruption after actual native GIF selection/i);
      expect(video).toHaveBeenCalledTimes(1);
      expect(video.mock.calls[0]?.[1]).toBe(pid);
      expect(pool.pidForBrain(brainId)).toBe(pid);
      expect(provider.mock.calls.some(args => args[0] === "ingest")).toBe(false);
      expect(generic.mock.calls.some(args => args[0] === "ingest")).toBe(false);
      const selected = await readFile(rootPath);
      expect(selected).not.toEqual(afterStill);
      const receipt = (await service.datasets.progress(brainId, manifest.id)).lastEntryReceipt!;
      const hash = createHash("sha256").update(animatedMiniGif).digest("hex");
      const id = createHash("sha256").update(`${brainId}\0${receipt.transactionKey}\0animated-gif-v1`).digest("hex");
      expect(receipt).toMatchObject({ sourceId: id, sourceKind: "video", contentHash: hash, sourceBytes: animatedMiniGif.length, learnedParameterSteps: 2,
        coverage: { processedRecords: 1, modalityCounts: { video: 1 }, complete: true } });
      const native = await repository.readMiniConnectedSource(brainId);
      expect(native.animatedGifWindowFrames).toBe(2);
      const target = { kind: "gif", contentSha256: hash, sourceBytes: animatedMiniGif.length,
        sourceName: "three-original-frames.gif", transactionKey: receipt.transactionKey } as const;
      const inspect = async (proof: unknown, current: () => void) => { current(); return proof; };
      await expect(withSelectedMiniFileIngestReceipt(storage, native, target, {}, inspect))
        .resolves.toMatchObject({ id, video: { windowSize: 2, windows: 2, processedFrames: 3, tailFrames: 1 },
          regions: [{ regionId: "mini-region-0", windowAssemblyIds: [expect.any(String), expect.any(String)], wholeRecordAssemblyId: expect.any(String) },
            { regionId: "mini-region-1", windowAssemblyIds: [expect.any(String), expect.any(String)], wholeRecordAssemblyId: expect.any(String) }] });
      await expect(withSelectedMiniFileIngestReceipt(storage, native, { ...target, sourceBytes: animatedMiniGif.length + 2 }, {}, inspect))
        .rejects.toThrow(/GIF.*source byte extent/i);
      const activity = await BrainActivityLedger.open(storage, brainId);
      try { expect(activity.getSummary()).toMatchObject({ trainingSourceCount: 1, journalCount: 1 }); } finally { activity.close(); }
      await rm(path);
      expect((await service.unloadInstance(brainId)).phase).toBe("unloaded");
      const completed = await service.ingestManifest(brainId, manifest.id);
      expect(completed).toMatchObject({ paused: false, coverage: { complete: true, processedRecords: 1, modalityCounts: { video: 1 } },
        results: [{ source: { id, kind: "video", learnedRecords: 1, learnedParameterSteps: 2, rawTextRetained: false } }] });
      expect(pool.pidForBrain(brainId)).toBeUndefined();
      expect(video).toHaveBeenCalledTimes(1);
      expect(image).toHaveBeenCalledTimes(1);
      expect(await repository.get(brainId)).toMatchObject({ activity: { trainingSourceCount: 2, trainingSourceVersionCount: 2, journalCount: 2,
        learnedRecords: 2, learnedParameterSteps: 3 } });
      expect(await readFile(outer)).toEqual(outerBytes);
      expect(await readFile(policyPath)).toEqual(policy);
    } finally { project.mockRestore(); }
  }, true);
}, 110_000);
