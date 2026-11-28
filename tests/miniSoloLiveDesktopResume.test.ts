import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { mkdtemp, readFile, readdir, realpath, rm, writeFile } from "node:fs/promises";
import { freemem, tmpdir } from "node:os";
import { delimiter, join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { promisify } from "node:util";
import { getHeapStatistics } from "node:v8";
import { expect, it, vi } from "vitest";
import { BrainRepository, DEFAULT_TOOL_PERMISSIONS } from "../src/main/brainRepository";
import { BrainService, RuntimeJobManager, type NeuralChatStreamEvent } from "../src/main/brainService";
import { chatOutputCustodyFor } from "../src/main/chatOutputCustody";
import { consumeInternalChatOutput } from "../src/main/chatOutputNonDesktop";
import { chatOutputReceiveForecast } from "../src/main/chatOutputReceive";
import { EngineRequestError, type EngineEvent } from "../src/main/engineSupervisor";
import { EngineSupervisorPool } from "../src/main/engineSupervisorPool";
import { managedMemoryInventoryLaunch, readManagedMemoryInventory } from "../src/main/managedMemoryInventory";
import { MIB, ResourcePlanner, measuredSystemMemory, systemTransferHeadroomBytes } from "../src/main/resourcePlanner";
import { createRuntimeResidencyCollector } from "../src/main/runtimeResidencyCollector";
import { readSavedMiniRuntimeShape } from "../src/main/savedRuntimeShape";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { sqliteFilename } from "../src/main/sqliteFilename";
import { reviewedResourceEnvelope } from "../src/shared/resourceEnvelope";
import { DEFAULT_CONFIG, type LiveObservationPacket, type LiveObservationPacketResult } from "../src/shared/types";

const python = process.env.OMNI_MINI_RCC_PYTHON;
const brainId = "mini-solo-live-desktop", turnId = "main-live-retained-png", input = "hi";
const png = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAANUlEQVR4nGMsqO1SxwZYLCws4BxkNuODt7+w6mCUUDUibBSygWgSCB7jgbO3sNvxg1UIqwQAfkokXtMgbtUAAAAASUVORK5CYII=", "base64");
const sha = (value: string | Buffer) => createHash("sha256").update(value).digest("hex");
type AbiWitness = { kernelSha256: string; probeCalls: number; generationCalls: number; refusedCalls: number;
  preparation?: { elapsedMs?: number; migrationDeferred?: string };
  reports: Array<{ status: string; exact?: boolean; qualificationReused?: boolean;
    referenceSeconds?: number[]; candidateSeconds?: number[] }> };
const deferred = <T>() => {
  let resolve!: (value: T | PromiseLike<T>) => void;
  const value = new Promise<T>(done => { resolve = done; });
  return { value, resolve };
};

type WarmFailureHook = (error: unknown, registry: SharedResourceRegistry) => { preserve: boolean; error: Error };
async function withSoloDesktopFixture(run: (scope: { storage: string; engineDirectory: string; nativeRoot: string; when: string;
  registry: SharedResourceRegistry; repository: BrainRepository; engine: EngineSupervisorPool; service: BrainService; log: string[] }) => Promise<void>,
  fixtureWorker: boolean | { cpuArtifact: string; acceleration: boolean; warm?: boolean } = false, warmFailure?: WarmFailureHook) {
  const root = await realpath(await mkdtemp(join(tmpdir(), "mini-solo-live-desktop-"))), storage = join(root, brainId);
  const engineDirectory = join(storage, "engine"), nativeRoot = join(engineDirectory, "brain.json");
  const registry = new SharedResourceRegistry(join(root, "private-main", "quotas.sqlite3"));
  let pool: EngineSupervisorPool | undefined;
  let preserve = false;
  try {
    for (const name of ["OMNI_SHARED_RESOURCE_LEDGER", "OMNI_MEMORY_OWNER_SCOPE", "OMNI_MEMORY_BRAIN_OWNER_ID",
      "OMNI_MEMORY_OWNER_SESSION", "OMNI_MEMORY_OWNER_PID", "OMNI_ACCELERATOR_SDK_BACKEND", "OMNI_TORCH_ACCELERATOR_BACKEND", "OMNI_PACKAGED_ENGINE_REQUIRED"])
      vi.stubEnv(name, undefined);
    vi.stubEnv("OMNI_HOME", root);
    vi.stubEnv("OMNI_UNLEARNING_SOURCE_FENCE_ROOT", join(root, "private-source-fences"));
    vi.stubEnv("PYTHONPATH", [process.cwd(), resolve("engine"), ...(process.env.PYTHONPATH ?? "").split(delimiter).filter(Boolean).map(path => resolve(path))].join(delimiter));
    vi.stubEnv("OPENBLAS_NUM_THREADS", "1"); vi.stubEnv("OMP_NUM_THREADS", "1");
    const poolBytes = 128 * MIB;
    const fixture = await promisify(execFile)(python!, ["-B", "tests/fixtures/miniSoloLiveDesktopBridge.py", storage, String(poolBytes)], {
      env: { ...process.env, OMNI_SHARED_RESOURCE_LEDGER: join(root, "disposable-builder-quota.sqlite3") }, timeout: 40_000
    });
    const { nativeArchitecture, imageSteps } = JSON.parse(fixture.stdout.trim());
    expect(imageSteps).toBeGreaterThan(0);
    const when = "2026-01-01T00:00:00.000Z", name = "Disposable native Mini live fixture";
    const config = { ...DEFAULT_CONFIG, name, architectureChoice: "mini", nativeArchitecture, bestWorkEnabled: false, onlineLearning: false,
      idleCognition: false, contextWindowTokens: 256, workingMemorySlots: 128, workingMemoryMode: "auto", extendedWorkingMemory: false,
      memoryOffloadBytes: 0, contextOffloadBudgetBytes: 0, storagePoolMode: "auto", storagePoolBytes: poolBytes };
    await writeFile(join(storage, "brain.json"), JSON.stringify({ schemaVersion: 1, releaseFormat: "stable-1.0", id: brainId,
      name, createdAt: when, updatedAt: when, readiness: { state: "ready", startedAt: when, completedAt: when }, lineage: { generation: 0, rootId: brainId },
      toolPermissions: DEFAULT_TOOL_PERMISSIONS.map(permission => ({ ...permission, level: "off" })), config }), { flag: "wx" });
    const repository = new BrainRepository(root);
    registry.observeSaved(brainId, poolBytes);
    const cpu = typeof fixtureWorker === "object" ? fixtureWorker : undefined;
    if (cpu) {
      vi.stubEnv("OMNI_MINI_CPU_FIXTURE_KERNEL_ROOT", cpu.cpuArtifact);
      vi.stubEnv("OMNI_MINI_CPU_FIXTURE_WARM", cpu.warm ? "1" : undefined);
    }
    const readAccelerationEnabled = async () => cpu?.acceleration ?? false;
    const engine = pool = new EngineSupervisorPool({ appPath: process.cwd(),
      workerPath: resolve(cpu ? "tests/fixtures/miniCpuObservedDesktopWorker.py" : fixtureWorker ? "tests/fixtures/miniPrimaryKvColdDesktopWorker.py" : "engine/worker.py"),
      pythonCommand: python, sharedResourceLedgerPath: registry.ledgerPath, memoryOwnerSession: registry.inventorySession, readAccelerationEnabled });
    const service = new BrainService(repository, engine, new ResourcePlanner(root), undefined, registry, readAccelerationEnabled);
    let revision = 0;
    engine.on("worker-started", () => revision++); engine.on("worker-closed", () => revision++);
    const launch = managedMemoryInventoryLaunch({ appPath: process.cwd(), pythonCommand: python });
    const collect = createRuntimeResidencyCollector({ owners: () => engine.ownedBrainIds().map(id => ({ brainId: id, processIds: engine.ownedManagedProcessIds(id) })),
      familyProcessIds: () => [process.pid, ...engine.managedProcessIds], revision: () => revision,
      read: ids => readManagedMemoryInventory(launch, ids), publishOwnerProcessInventory: inventory => registry.publishOwnerProcessInventory(inventory) });
    const residency = () => registry.withProcessInventoryMeasurement(collect, engine.ownedBrainIds());
    registry.setRuntimeResidencyCollector(residency);
    const memory = async (id: string) => {
      const grant = registry.status().activeRuntimeBudgets.find(candidate => candidate.brainId === id);
      if (!grant) throw new Error("Fixture receipt has no current grant.");
      return { residency: await residency(), ownerMaximumBytes: grant.budgetBytes, freeBytes: systemTransferHeadroomBytes(await measuredSystemMemory()),
        heapAvailableBytes: Math.max(0, getHeapStatistics().heap_size_limit - process.memoryUsage().heapUsed) };
    };
    engine.setChatOutputReceiveAdmission((source, pid, requireCurrent) => registry.reserveHostReceive(brainId, pid,
      source.bodyBytes, chatOutputReceiveForecast(source.bodyBytes), () => memory(brainId), requireCurrent));
    service.setChatOutputSourceMemoryReading(memory);
    const log: string[] = [];
    if (!warmFailure) {
      engine.on("activity", event => log.push(`${event.method}:${event.state}`));
      engine.on("diagnostic", value => log.push(String(value)));
    }
    await run({ storage, engineDirectory, nativeRoot, when, registry, repository, engine, service, log });
  } catch (error) {
    if (!warmFailure) throw error;
    const failure = warmFailure(error, registry);
    preserve = failure.preserve;
    throw failure.error;
  } finally {
    let workerRetired = false;
    try {
      await pool?.stop();
      workerRetired = (pool?.managedProcessIds.length ?? 0) === 0;
    } catch (error) {
      if (!preserve) throw error;
      // Don't replace the bounded original error (or remove a still-owned
      // directory) if the exact disposable Worker retirement is unclear.
    } finally {
      registry.close(); vi.restoreAllMocks(); vi.unstubAllEnvs();
      if (!preserve) await rm(root, { recursive: true, force: true });
      else console.info("Mini warm failure evidence", JSON.stringify({ workerRetired,
        ...(workerRetired ? { retainedFixtureRoot: root } : { retention: "worker-retirement-unconfirmed" }) }));
    }
  }
}

it.skipIf(!python || !["1", "on"].includes(process.env.OMNI_MINI_CPU_OBSERVE ?? ""))
("observes real Mini CPU ABI use through Desktop chat with Acceleration off and on", async () => {
  const cpuArtifact = await realpath(await mkdtemp(join(tmpdir(), "mini-cpu-observed-abi-")));
  try {
    await promisify(execFile)(python!, ["-B", "scripts/build-mini-native-kernels.py", "--output-directory", cpuArtifact], { timeout: 45_000 });
    async function observe(acceleration: boolean) {
      let proof: { abi: AbiWitness; checksum: string; reply: string; elapsedMs: number } | undefined;
      await withSoloDesktopFixture(async ({ storage, engine, service, log }) => {
        const { parameterChecksum: checksum } = await readSavedMiniRuntimeShape(storage, brainId);
        const witness = deferred<AbiWitness>(), streamId = "mini-cpu-observed-turn";
        engine.on("event", event => {
          if (event.type === "mini-fixture-cpu-abi" && event.brainId === brainId && event.streamId === streamId)
            witness.resolve(event.data as AbiWitness);
        });
        const loaded = await service.loadInstance(brainId);
        expect(loaded, `${loaded.error?.message ?? ""} ${log.slice(-12)}`).toMatchObject({ phase: "loaded", learnedRuntimeResident: true });
        const start = performance.now();
        const result = await service.chat(brainId, "hi", undefined, undefined, streamId, 12, undefined, 1_000);
        const elapsedMs = performance.now() - start;
        const abi = await witness.value;
        console.info("Mini desktop observed ABI", JSON.stringify({ acceleration, elapsedMs, ...abi }));
        let reply = "";
        await consumeInternalChatOutput("agent-parent-message", result, service, async actual => { reply = actual.brainMessage.content; });
        const unloaded = await service.unloadInstance(brainId);
        expect(unloaded, `${unloaded.error?.message ?? ""} ${log.slice(-12)}`).toMatchObject({ phase: "unloaded" });
        proof = { abi, checksum, reply, elapsedMs };
      }, { cpuArtifact, acceleration });
      if (!proof) throw new Error("No completed desktop chat ABI witness.");
      return proof;
    }
    const candidate = await observe(true);
    expect(candidate.abi.refusedCalls).toBe(0);
    expect(candidate.abi.probeCalls).toBeGreaterThan(0);
    expect(candidate.abi.reports[0]?.exact).toBe(true);
    if (process.env.OMNI_MINI_CPU_OBSERVE === "on") return;
    const baseline = await observe(false);
    console.info("Mini desktop CPU observation (single instrumented cold pair, not a speed claim)", {
      offMs: baseline.elapsedMs, onMs: candidate.elapsedMs, replyBytes: Buffer.byteLength(candidate.reply),
      off: baseline.abi, on: candidate.abi,
    });
    expect(candidate.checksum).toBe(baseline.checksum);
    expect(candidate.reply).toBe(baseline.reply);
    expect(candidate.abi.kernelSha256).toBe(baseline.abi.kernelSha256);
    expect(baseline.abi).toMatchObject({ probeCalls: 0, generationCalls: 0, refusedCalls: 0 });
    expect(baseline.abi.reports.every(report => report.status === "off")).toBe(true);
  } finally { await rm(cpuArtifact, { recursive: true, force: true }); }
}, 100_000);

const warmFailureRecord = (value: unknown): Record<string, unknown> | undefined =>
  value !== null && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : undefined;
const warmRamByteFields = ["estimatedRamBytes", "availableMemoryBytes", "availableSafeRamBytes", "ramReserveBytes", "safeRamPoolBytes",
  "systemRamBudgetBytes", "ownerRamCeilingBytes", "globalRamCeilingBytes", "ownerRamHeadroomBytes", "globalRamHeadroomBytes",
  "admissionResidentMemoryBytes", "globalAdmissionResidentMemoryBytes", "projectedProcessMemoryBytes", "projectedGlobalMemoryBytes",
  "ownerRamEscrowBytes", "ramEscrowBytes"] as const;
const warmRamFlagFields = ["ramAdmissionVerified", "memoryAccountingVerified", "globalMemoryAccountingVerified", "separateOwnerMemoryAccounting",
  "memoryPressure", "waitForMemory", "resourcePaused", "frameRejected", "recoverable", "inputTruncated", "workerRestartRequired"] as const;
function warmRamFields(value: unknown) {
  const row = warmFailureRecord(value), result: Record<string, string | number | boolean | null> = {};
  for (const name of warmRamByteFields) {
    const field = row?.[name];
    if (field === null || (typeof field === "number" && Number.isSafeInteger(field) && field >= 0)) result[name] = field;
  }
  for (const name of warmRamFlagFields) {
    const field = row?.[name];
    if (typeof field === "boolean") result[name] = field;
  }
  if (row?.userAction === "RAM residency measurement is unavailable; retry under the selected ceiling.") result.userAction = "retry-residency-measurement";
  if (row?.userAction === "Close memory-heavy applications, then retry; saved context capacity will not be reduced.") result.userAction = "close-memory-heavy-apps";
  return result;
}

function warmFailureEvidence(error: unknown, acceleration: boolean, phase: string, registry: SharedResourceRegistry, lifecycleCode?: string) {
  let source = error;
  for (let depth = 0; depth < 3 && source instanceof Error && !(source instanceof EngineRequestError); depth++) source = source.cause;
  const rpc = source instanceof EngineRequestError ? source : undefined;
  const data = warmFailureRecord(rpc?.data), status = warmFailureRecord(data?.status), pause = warmFailureRecord(data?.resourcePause);
  const readings: Record<string, ReturnType<typeof warmRamFields>> = {};
  for (const [path, row] of [["rpc", data], ["status", status], ["statusQuota", status?.sharedQuota], ["resourcePause", pause],
    ["resourcePauseStatus", pause?.status], ["resourcePauseQuota", pause?.sharedQuota],
    ["resourcePauseStatusQuota", warmFailureRecord(pause?.status)?.sharedQuota]] as const) {
    const projected = warmRamFields(row);
    if (Object.keys(projected).length) readings[path] = projected;
  }
  let selected: { epoch: number; budgetBytes: number; mode: "auto" | "manual" } | null = null;
  let globalRamCeilingBytes: number | null | undefined, selectionRead = "available";
  try {
    const epoch = registry.activeRuntimeEpoch(brainId), snapshot = registry.status();
    const grant = snapshot.activeRuntimeBudgets.find(candidate => candidate.brainId === brainId);
    if (epoch !== undefined && epoch === registry.activeRuntimeEpoch(brainId) && grant)
      selected = { epoch, budgetBytes: grant.budgetBytes, mode: grant.mode };
    globalRamCeilingBytes = snapshot.globalRamCeilingBytes;
  } catch { selectionRead = "unavailable"; }
  const cause = data?.causeClass;
  const knownCauses = ["NeuralStateResourcePause", "SharedQuotaPause", "RequestMemoryPressure", "MemoryError", "OSError", "ValueError",
    "TypeError", "OverflowError", "RuntimeError", "Exception"];
  const causeClass = typeof cause === "string" ? (knownCauses.includes(cause) ? cause : "other") : undefined;
  const code = typeof rpc?.code === "number" && Number.isSafeInteger(rpc.code) ? rpc.code : undefined;
  const preserve = lifecycleCode === "RESOURCE_FIT" || (code === -32010 && data?.frameRejected === true)
    || Object.values(readings).some(row => row.ramAdmissionVerified === false || row.memoryPressure === true || row.waitForMemory === true);
  console.info("Mini warm managed failure (bounded evidence)", JSON.stringify({ acceleration: acceleration ? "on" : "off", phase,
    errorClass: rpc ? "EngineRequestError" : lifecycleCode ? "InstanceLifecycleError" : "FixtureError", code, causeClass, lifecycleCode,
    readings, selected, globalRamCeilingBytes, selectionRead, preserve }));
  const message = `Mini warm ${acceleration ? "On" : "Off"} ${phase} failed; see bounded evidence.`;
  return { preserve, error: rpc ? new EngineRequestError(message, code) : new Error(message) };
}

it.skipIf(!python || process.env.OMNI_MINI_CPU_OBSERVE !== "warm")
("times matched warm Mini replies through actual managed Desktop output consumption", async () => {
  const cpuArtifact = await realpath(await mkdtemp(join(tmpdir(), "mini-cpu-warm-abi-")));
  const prompt = "hi";
  type Learned = { checksum: string; trainingSteps: number };
  type Turn = { before: Learned; after: Learned; reply: string; abi: AbiWitness;
    timings?: { inputAcceptedMs: number; firstVisibleTokenMs?: number; consumedReplyMs: number } };
  try {
    await promisify(execFile)(python!, ["-B", "scripts/build-mini-native-kernels.py", "--output-directory", cpuArtifact], { timeout: 45_000 });
    async function observeArm(acceleration: boolean) {
      const turns: Turn[] = [];
      let phase = "setup", lifecycleCode: string | undefined;
      function recordLifecycleError(error: { code: string } | undefined) {
        if (error) lifecycleCode = ["RESOURCE_FIT", "LOAD_FAILED", "SUSPEND_FAILED", "WORKER_CLOSED", "NATIVE_OWNER_RELEASED"]
          .includes(error.code) ? error.code : "other";
      }
      await withSoloDesktopFixture(async ({ storage, nativeRoot, engine, service }) => {
        phase = "load";
        const loaded = await service.loadInstance(brainId);
        recordLifecycleError(loaded.error);
        expect(loaded.phase === "loaded" && loaded.learnedRuntimeResident).toBe(true);
        const pid = engine.pidForBrain(brainId);
        expect(pid).toBeDefined();
        async function learned(): Promise<Learned> {
          const { parameterChecksum: checksum } = await readSavedMiniRuntimeShape(storage, brainId);
          const selected = JSON.parse(await readFile(nativeRoot, "utf8"));
          const trainingSteps = selected.counters.training_steps;
          expect(Number.isSafeInteger(trainingSteps) && trainingSteps >= 0).toBe(true);
          return { checksum, trainingSteps };
        }
        for (const [index, suffix] of ["prime", "first", "second"].entries()) {
          const turnPhase = index ? `measured-${suffix}` : "prime";
          phase = `${turnPhase}/before-state`;
          const before = await learned(), streamId = `mini-cpu-warm-${suffix}`, abiReady = deferred<AbiWitness>();
          const witness = (event: EngineEvent) => {
            if (event.type === "mini-fixture-cpu-abi" && event.brainId === brainId && event.streamId === streamId)
              abiReady.resolve(event.data as AbiWitness);
          };
          engine.on("event", witness);
          try {
            let accepted: Extract<NeuralChatStreamEvent, { type: "chat-input-accepted" }> | undefined;
            let acceptedAt: number | undefined, firstTokenAt: number | undefined, reply = "";
            phase = `${turnPhase}/chat`;
            const start = index ? performance.now() : undefined;
            const result = await service.chat(brainId, prompt, undefined, event => {
              if (event.type === "chat-input-accepted" && accepted === undefined) {
                accepted = event;
                if (start !== undefined) acceptedAt = performance.now();
              }
              if (event.type === "chat-token" && event.delta.length && firstTokenAt === undefined && start !== undefined)
                firstTokenAt = performance.now();
            }, streamId, 4, undefined, 1_000);
            const managed = chatOutputCustodyFor(result) !== undefined;
            phase = `${turnPhase}/output-consume`;
            await consumeInternalChatOutput("agent-parent-message", result, service, async actual => { reply = actual.brainMessage.content; });
            const end = start === undefined ? undefined : performance.now();
            phase = `${turnPhase}/verification`;
            const abi = await abiReady.value;
            expect(managed).toBe(true);
            expect(engine.pidForBrain(brainId)).toBe(pid);
            expect(accepted?.inputReceipt).toMatchObject({ turnId: streamId, inputSha256: sha(prompt), committed: true });
            expect(reply.length).toBeGreaterThan(0);
            const after = await learned();
            // Ordinary fast input/own-speech memory may change the checksum;
            // the matched arms must select precisely the same changes.
            expect(after.trainingSteps - before.trainingSteps).toBe(0);
            turns.push({ before, after, reply, abi, ...(start === undefined || end === undefined || acceptedAt === undefined ? {} : {
              timings: { inputAcceptedMs: acceptedAt - start,
                ...(firstTokenAt === undefined ? {} : { firstVisibleTokenMs: firstTokenAt - start }), consumedReplyMs: end - start }
            }) });
          } finally { engine.off("event", witness); }
        }
        phase = "unload";
        const unloaded = await service.unloadInstance(brainId);
        recordLifecycleError(unloaded.error);
        expect(unloaded.phase).toBe("unloaded");
      }, { cpuArtifact, acceleration, warm: true }, (error, registry) => warmFailureEvidence(error, acceleration, phase, registry, lifecycleCode));
      return turns;
    }
    // Each manages its own verified saved Start and releases the Worker
    // before the next arm; no concurrent family or carried-over chat state.
    const on = await observeArm(true), off = await observeArm(false);
    expect(on.length === off.length && on.every(({ before, after, reply }, index) => {
      const reference = off[index];
      return reference !== undefined && before.checksum === reference.before.checksum && before.trainingSteps === reference.before.trainingSteps
        && after.checksum === reference.after.checksum && after.trainingSteps === reference.after.trainingSteps && reply === reference.reply;
    }), "matched turns must have identical learned-state trajectories and consumed text").toBe(true);
    expect(on[0]?.abi.kernelSha256).toBe(off[0]?.abi.kernelSha256);
    expect(off.every(({ abi }) => abi.probeCalls === 0 && abi.generationCalls === 0 && abi.refusedCalls === 0
      && (abi.reports[0]?.status === "off" || abi.preparation?.migrationDeferred))).toBe(true);
    const measuredOn = on.slice(1), measuredOff = off.slice(1);
    expect([...measuredOn, ...measuredOff].every(turn => turn.timings !== undefined)).toBe(true);
    const requalified = measuredOn.some(({ abi }) => abi.probeCalls > 0 || abi.reports[0]?.qualificationReused === false);
    const promoted = !requalified && measuredOn.every(({ abi }) => abi.probeCalls === 0 && abi.generationCalls > 0
      && abi.refusedCalls === 0 && abi.reports[0]?.status === "verified-candidate" && abi.reports[0]?.exact === true
      && abi.reports[0]?.qualificationReused === true);
    const evidence = (turns: Turn[]) => turns.map(({ timings, abi }) => ({ timings, prepare: abi.preparation,
      status: abi.reports[0]?.status, reused: abi.reports[0]?.qualificationReused,
      probeCalls: abi.probeCalls, generationCalls: abi.generationCalls, refusedCalls: abi.refusedCalls }));
    console.info("Mini Desktop managed timing (count-only ABI observation; not a release/UI benchmark)", JSON.stringify({
      status: promoted ? "warm-managed-abi-pair" : requalified ? "qualification-repeated-not-warm" : "fallback-or-unverified-not-a-speed-result",
      warmup: { on: evidence(on.slice(0, 1)), off: evidence(off.slice(0, 1)) },
      timed: { on: evidence(measuredOn), off: evidence(measuredOff) }, replyBytes: measuredOn.map(turn => Buffer.byteLength(turn.reply))
    }));
  } finally { await rm(cpuArtifact, { recursive: true, force: true }); }
}, 240_000);

it.skipIf(!python)("applies reviewed Extended Mini context offline and reopens with unchanged learned geometry", async () => {
  await withSoloDesktopFixture(async ({ storage, nativeRoot, repository, engine, service, log }) => {
    const before = await readSavedMiniRuntimeShape(storage, brainId), originalBytes = await readFile(nativeRoot);
    const document = await repository.get(brainId), current = document.config;
    const requested = await service.planWorkingMemory({ brainId, mode: "extended", requestedContextTokens: "512" });
    expect(requested).toMatchObject({ allowed: true, mode: "extended", selectedItems: 128,
      nativeArchitecture: before.descriptor, context: { selectedTokens: 512, evidence: { contextOffloadBudgetBytes: 0 } } });
    const selected = reviewedResourceEnvelope(current, requested, current.systemRamMode, current.systemRamSharePercent);
    const updated = await service.updateConfig(brainId, selected);
    expect(updated.config).toMatchObject({ workingMemoryMode: "extended", extendedWorkingMemory: true,
      workingMemorySlots: 128, contextWindowTokens: 512, memoryOffloadBytes: 0, nativeArchitecture: before.descriptor });
    expect(engine.pidForBrain(brainId)).toBeUndefined();
    expect(await readFile(nativeRoot)).toEqual(originalBytes);
    const loaded = await service.loadInstance(brainId);
    expect(loaded, `${loaded.error?.message ?? ""} ${log.slice(-12)}`).toMatchObject({ phase: "loaded", learnedRuntimeResident: true });
    expect((await service.unloadInstance(brainId)).phase).toBe("unloaded");
    expect(engine.pidForBrain(brainId)).toBeUndefined();
    const after = await readSavedMiniRuntimeShape(storage, brainId);
    expect(after).toMatchObject({ currentContextTokens: 512, descriptor: before.descriptor, parameterChecksum: before.parameterChecksum });
    const raw = JSON.parse(await readFile(nativeRoot, "utf8"));
    expect(raw.config).toMatchObject({ working_memory_mode: "extended", extended_working_memory: true, working_memory_slots: 128, max_seq_len: 512 });
  });
}, 100_000);

async function selectPrimaryKv({ storage, nativeRoot, repository, service }: {
  storage: string; nativeRoot: string; repository: BrainRepository; service: BrainService;
}) {
    const before = await readSavedMiniRuntimeShape(storage, brainId), original = await readFile(nativeRoot);
    const brain = await repository.get(brainId), ramSelection = { systemRamMode: "manual" as const, systemRamSharePercent: 30 };
    const resident = await service.planWorkingMemory({ brainId, mode: "auto", ...ramSelection });
    // This is capacity, not a test prompt: only a few known fixture tokens
    // are resident. No full-size context, dataset or disk image is allocated.
    const tokens = resident.context.maximumTokens + 4096;
    const deviceResources = { version: 1 as const, allocations: [], storageDirectories: [],
      allowStorageSpill: true, autoIncreaseStorage: false };
    const proposed = await service.planWorkingMemory({ brainId, mode: "extended",
      requestedContextTokens: String(tokens), deviceResources, ...ramSelection });
    expect(proposed, proposed.blockers.join(" ")).toMatchObject({ allowed: true, context: { selectedTokens: tokens },
      offload: { required: true, modelSpillBytes: 0, pagedMemoryItems: 0 }, nativeArchitecture: before.descriptor });
    expect(proposed.context.evidence.contextOffloadBudgetBytes).toBeGreaterThan(0);
    const saved = await service.updateConfig(brainId, reviewedResourceEnvelope({ ...brain.config, deviceResources }, proposed, "manual", 30));
    expect(saved.config).toMatchObject({ contextWindowTokens: tokens, workingMemoryMode: "extended", extendedWorkingMemory: true,
      nativeArchitecture: before.descriptor, contextOffloadBudgetBytes: proposed.context.evidence.contextOffloadBudgetBytes });
    expect(await readFile(nativeRoot)).toEqual(original);
    return { before, tokens, saved };
}

it.skipIf(!python)("installs one measured primary KV Load grant on the actual Mini Worker", async () => {
  await withSoloDesktopFixture(async ({ storage, nativeRoot, registry, repository, engine, service, log }) => {
    const { before, tokens, saved } = await selectPrimaryKv({ storage, nativeRoot, repository, service });
    const loaded = await service.loadInstance(brainId);
    expect(loaded, `${loaded.error?.message ?? ""} ${log.slice(-16)}`).toMatchObject({ phase: "loaded", learnedRuntimeResident: true });
    const epoch = registry.activeRuntimeEpoch(brainId), pid = engine.pidForBrain(brainId);
    expect(epoch).toBeGreaterThan(0); expect(pid).toBeGreaterThan(0);
    await expect(service.preflightStart(brainId)).resolves.toMatchObject({ context: { selectedTokens: tokens,
      evidence: { contextOffloadBudgetBytes: saved.config.contextOffloadBudgetBytes } } });
    expect(registry.activeRuntimeEpoch(brainId)).toBe(epoch); expect(engine.pidForBrain(brainId)).toBe(pid);
    await expect(service.updateConfig(brainId, { ...saved.config, contextWindowTokens: tokens + 1 })).rejects.toThrow(/Unload Mini/);
    expect((await service.unloadInstance(brainId)).phase).toBe("unloaded");
    expect(engine.pidForBrain(brainId)).toBeUndefined();
    const after = await readSavedMiniRuntimeShape(storage, brainId);
    expect(after).toMatchObject({ currentContextTokens: tokens, descriptor: before.descriptor, parameterChecksum: before.parameterChecksum });
    const ledger = new DatabaseSync(sqliteFilename(registry.ledgerPath), { readOnly: true });
    try {
      expect(ledger.prepare("SELECT count(*) AS count FROM mini_primary_kv_load_handoffs WHERE owner=?").get(brainId)?.count).toBe(0);
    } finally { ledger.close(); }
  });
}, 100_000);

it.skipIf(!python)("resumes a Mini turn after physically evicting its retained KV to the primary disk", async () => {
  await withSoloDesktopFixture(async ({ storage, engineDirectory, nativeRoot, registry, repository, engine, service, log }) => {
    const { before, tokens } = await selectPrimaryKv({ storage, nativeRoot, repository, service });
    const streamId = "fixture-primary-kv-resume", observations: { spillBytes: number; bytesRead: number; bytesWritten: number }[] = [];
    engine.on("event", event => {
      if (event.type === "mini-fixture-cold-kv" && event.brainId === brainId && event.streamId === streamId)
        observations.push(event.data as typeof observations[number]);
    });
    const actualFiles = () => readdir(join(engineDirectory, "state", "live-substrate-cache"), { recursive: true })
      .then(files => files.filter(path => path.endsWith(".activity")), () => []);
    const load = await service.loadInstance(brainId);
    expect(load, `${load.error?.message ?? ""} ${log.slice(-16)}`).toMatchObject({ phase: "loaded", learnedRuntimeResident: true });
    const firstPid = engine.pidForBrain(brainId), initial = deferred<boolean>(), firstEvents: NeuralChatStreamEvent[] = [];
    let paused = false;
    const first = service.chat(brainId, input, undefined, event => {
      firstEvents.push(event);
      if (event.type === "chat-token" && !paused) {
        paused = true; initial.resolve(service.pauseInstanceTurn(brainId, streamId));
      }
    }, streamId, 12, undefined, 1_000).catch((error: unknown) => error);
    expect(await Promise.race([initial.value, first])).toBe(true);
    expect(observations.some(value => value.spillBytes > 0 && value.bytesWritten > 0)).toBe(true);
    const savedFrontier = (await service.instanceResumePresentation(brainId))!.frontier;
    expect(savedFrontier).toMatchObject({ turnId: streamId, inputSha256: sha(input), exactSupportedResume: true, phase: "native-text-token-boundary" });
    expect(await service.unloadInstance(brainId)).toMatchObject({ phase: "suspended", learnedRuntimeResident: false });
    await service.detachInstanceHostContinuations(brainId);
    expect(await first).toMatchObject({ code: "INSTANCE_CONTINUATION_DETACHED" });
    expect(await actualFiles()).toEqual([]);
    const recovered = await service.loadInstance(brainId, savedFrontier.checkpointId);
    expect(recovered, `${recovered.error?.message ?? ""} ${log.slice(-16)}`).toMatchObject({ phase: "loaded", resume: savedFrontier });
    expect(engine.pidForBrain(brainId)).not.toBe(firstPid);
    const epoch = registry.activeRuntimeEpoch(brainId), resumedEvents: NeuralChatStreamEvent[] = [];
    const afterReload = observations.length;
    const result = await service.chat(brainId, input, undefined, event => resumedEvents.push(event),
      streamId, undefined, undefined, undefined, savedFrontier);
    expect(observations.slice(afterReload).some(value => value.spillBytes > 0 && value.bytesRead > 0)).toBe(true);
    expect(firstEvents.filter(event => event.type === "chat-input-accepted")).toHaveLength(1);
    expect(resumedEvents.filter(event => event.type === "chat-input-accepted")).toHaveLength(0);
    expect(registry.activeRuntimeEpoch(brainId)).toBe(epoch);
    await consumeInternalChatOutput("agent-parent-message", result, service, async actual => { expect(actual).toBe(result); });
    expect((await service.unloadInstance(brainId)).phase).toBe("unloaded");
    expect(await actualFiles()).toEqual([]);
    expect(await readSavedMiniRuntimeShape(storage, brainId)).toMatchObject({ currentContextTokens: tokens, descriptor: before.descriptor });
  }, true);
}, 120_000);

it.skipIf(!python)("uses the managed Pause–Unload–Load–Resume path for one exact selected Mini live PNG", async () => {
  await withSoloDesktopFixture(async ({ engineDirectory, nativeRoot, when, registry, engine, service, log }) => {
    const jobs = new RuntimeJobManager(service, engine);
    const firstLoad = await service.loadInstance(brainId);
    expect(firstLoad, `${firstLoad.error?.message ?? ""} ${log.slice(-12)}`).toMatchObject({ phase: "loaded", learnedRuntimeResident: true });
    const firstPid = engine.pidForBrain(brainId);
    const firstEvents: NeuralChatStreamEvent[] = [];
    const paused = deferred<boolean>();
    let requested = false;
    const first = service.chat(brainId, input, undefined, event => {
      firstEvents.push(event);
      if (event.type === "chat-token" && !requested) { requested = true; paused.resolve(service.pauseInstanceTurn(brainId, turnId)); }
    }, turnId, 12, undefined, 1_000).catch((error: unknown) => error);
    expect(await Promise.race([paused.value, first])).toBe(true);
    const old = (await service.instanceResumePresentation(brainId))!;
    expect(old.frontier).toMatchObject({ turnId, inputSha256: sha(input), exactSupportedResume: true, phase: "native-text-token-boundary" });
    expect(await service.unloadInstance(brainId)).toMatchObject({ phase: "suspended", learnedRuntimeResident: false });
    expect(engine.pidForBrain(brainId)).toBeUndefined();
    await service.detachInstanceHostContinuations(brainId);
    expect(await first).toMatchObject({ code: "INSTANCE_CONTINUATION_DETACHED" });
    const cold = await service.loadInstance(brainId, old.frontier.checkpointId);
    expect(cold, `${cold.error?.message ?? ""} ${log.slice(-12)}`).toMatchObject({ phase: "loaded", resume: old.frontier });
    const resumedPid = engine.pidForBrain(brainId);
    expect(resumedPid).toBeGreaterThan(0); expect(resumedPid).not.toBe(firstPid);
    const resumedRamEpoch = registry.activeRuntimeEpoch(brainId);
    expect(resumedRamEpoch).toBeGreaterThan(0);
    const beforePacket = await readFile(nativeRoot);
    const freeBeforeRegistration = freemem();
    const session = await jobs.startObservation({ brainId, modalities: ["image"], retention: "neural", maxInFlight: 1,
      permission: { source: "camera", granted: true, scope: "session", grantedAt: when },
      capture: { mode: "auto", benchmarkClass: "fallback", sourceNativeWidth: 8, sourceNativeHeight: 8, sourceNativeFps: 1 } });
    expect(session.maxPacketBytes, `Stock PNG registration headroom: measured free bytes ${freeBeforeRegistration}→${freemem()}, stock packet cap ${session.maxPacketBytes}.`)
      .toBeGreaterThanOrEqual(png.length);
    expect(session).toMatchObject({ brainId, state: "active", capabilities: { imageNeural: true }, packetsAccepted: 0 });
    expect(await readFile(nativeRoot)).toEqual(beforePacket); // Registration must not consume any media.
    const packet: LiveObservationPacket = { modality: "image", mimeType: "image/png", sessionId: session.id,
      captureRevision: session.capture.revision, sequence: 0, timestampMs: 500, data: png, settings: { width: 8, height: 8 } };
    await expect(jobs.pushObservation(packet)).resolves.toMatchObject({ accepted: false });
    expect(await readFile(nativeRoot)).toEqual(beforePacket);

    let selected: Record<string, unknown> | undefined;
    const stockObservation = engine.requestLiveObservation.bind(engine);
    const wire = vi.spyOn(engine, "requestLiveObservation").mockImplementation(async (...args) => {
      const result = await stockObservation(...args);
      if (args[0] === "observe_packet") selected = JSON.parse(readFileSync(nativeRoot, "utf8"));
      return result;
    });
    const observed = deferred<LiveObservationPacketResult>(), resumedEvents: NeuralChatStreamEvent[] = [];
    let offered = false;
    const resumed = service.chat(brainId, input, undefined, event => {
      resumedEvents.push(event);
      if (event.type === "chat-context" && !offered) { offered = true; observed.resolve(jobs.pushObservation(packet)); }
    }, turnId, undefined, undefined, undefined, old.frontier);
    const frame = await Promise.race([observed.value, resumed.then(() => { throw new Error("Resume finished before the captured packet reached its boundary."); })]);
    expect(frame).toMatchObject({ accepted: true, session: { id: session.id, packetsAccepted: 1 }, observation: { packetSha256: sha(png), rawPacketStored: false } });
    expect(engine.pidForBrain(brainId)).toBe(resumedPid);
    expect(registry.activeRuntimeEpoch(brainId)).toBe(resumedRamEpoch);
    const cursor = selected?.native_execution as Record<string, unknown>;
    expect(cursor?.checkpointId).toMatch(/^[a-f0-9]{32}$/);
    expect(cursor.checkpointId).not.toBe(old.frontier.checkpointId);
    expect(cursor).toMatchObject({ frontier: { turnId, inputSha256: sha(input) },
      binding: { mutable: selected?.mutable_state, miniSource: selected?.mini_application_checkpoint } });
    const result = await resumed.catch((error: unknown) => {
      throw new Error(`The selected PNG and replacement cursor were acknowledged; terminal reply failed: ${String(error)}`, { cause: error });
    });
    expect(firstEvents.filter(event => event.type === "chat-input-accepted")).toHaveLength(1);
    expect(resumedEvents.filter(event => event.type === "chat-input-accepted")).toHaveLength(0);
    await consumeInternalChatOutput("agent-parent-message", result, service, async actual => { expect(actual).toBe(result); });
    const latest = await readFile(nativeRoot);
    await expect(jobs.pushObservation({ ...packet, timestampMs: 501, sequence: 1 })).resolves.toMatchObject({ accepted: false });
    expect(await readFile(nativeRoot)).toEqual(latest);
    expect(wire.mock.calls.filter(call => call[0] === "observe_packet")).toHaveLength(1);
    await jobs.stopObservation(session.id);
    expect((await service.unloadInstance(brainId)).phase).toBe("unloaded");
    const native = new DatabaseSync(sqliteFilename(join(engineDirectory, "conversation.sqlite3")), { readOnly: true });
    try {
      const stored = native.prepare(`SELECT count(*) AS count FROM entries WHERE kind='trace'
        AND json_extract(payload_json,'$.kind')='chat-live-sensory-observed' AND json_extract(payload_json,'$.liveSensory.packetSha256')=?`).get(sha(png));
      expect(stored?.count).toBe(1);
    } finally { native.close(); }
  });
}, 100_000);
