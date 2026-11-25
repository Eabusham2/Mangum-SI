/** ONE genuine native cold child → Main receive/storage/Core/terminal ACK.
 * The data-only result projection is fixture scaffolding, not Service/UI.
 * No public load/activation, source producer, sampler or positive-step train.
 */
import { createHash, randomUUID } from "node:crypto";
import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { createReadStream } from "node:fs";
import { mkdtemp, readFile, realpath, stat, statfs, writeFile } from "node:fs/promises";
import { freemem } from "node:os";
import { join, resolve } from "node:path";
import { createInterface } from "node:readline";
import { getHeapStatistics } from "node:v8";
import { DatabaseSync } from "node:sqlite";
import { describe, expect, it, vi } from "vitest";
// Explicitly chosen one-GiB TEST reserve for this native fixture. This changes
// no physical reading, storage pool/pending/drive/inode check or production
// zero-default-reserve policy; it is not a Source/receipt/body mock.
vi.mock("../src/main/diskSpace", async importActual => ({
  ...await importActual<typeof import("../src/main/diskSpace")>(),
  adaptiveDiskReserve: () => 1024 ** 3
}));
import { adaptiveDiskReserve as selectedTestDiskReserve } from "../src/main/diskSpace";
import { EngineSupervisor, ENGINE_REQUEST_NO_DEADLINE } from "../src/main/engineSupervisor";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { createRuntimeResidencyCollector, requireIssuedGlobalResidency } from "../src/main/runtimeResidencyCollector";
import { managedMemoryInventoryLaunch, readManagedMemoryInventory } from "../src/main/managedMemoryInventory";
import { issueChatOutputReceiveExpectation, issueMainChatResultCustody, type ChatOutputTurnOwner } from "../src/main/chatOutputCustody";
import { consumeInternalChatOutput } from "../src/main/chatOutputNonDesktop";
import { chatOutputReceiveForecast } from "../src/main/chatOutputReceive";
import { measuredSystemMemory, adaptiveRamReserve, systemTransferHeadroomBytes } from "../src/main/resourcePlanner";
import type { ChatResult } from "../src/shared/types";

const snapshotRoot = process.env.OMNI_NATIVE_COMPOSITION_FROZEN, sourceRoot = process.env.OMNI_NATIVE_COMPOSITION_SOURCE;
const evidenceRoot = process.env.OMNI_NATIVE_COMPOSITION_EVIDENCE, python = process.env.OMNI_NATIVE_COMPOSITION_PYTHON;
// Explicitly reviewed TEST selection; neither value alters production RCC.
// The inherited cold target independently retains its 768 MiB child guard.
const mib = 1024 ** 2, gib = 1024 ** 3, selectedRam = 2 * gib, rssLimit = gib;
const observerRam = 262144, observerSpill = 8 * mib;
const hash = (value: Buffer | string): string => createHash("sha256").update(value).digest("hex");
const mainSources = ["src/main/engineSupervisor.ts", "src/main/sharedResourceRegistry.ts", "src/main/chatOutputCustody.ts",
  "src/main/chatOutputSavedOrigin.ts", "src/main/runtimeResidencyCollector.ts", "src/main/managedMemoryInventory.ts",
  "src/main/chatOutputReceive.ts", "src/main/chatOutputNonDesktop.ts", "src/main/resourcePlanner.ts",
  "src/main/index.ts", "src/shared/chatOutputSavedOrigin.ts",
  "tests/chatOutputNativeMainComposition.test.ts"];

// Diagnostic data ONLY, never a Source/receipt/capacity or cleanup grant. The
// child pre-admitted this bounded journal before the first source allocation.
async function ramJournal(path: string): Promise<Record<string, unknown>> {
  let size: number;
  try { size = (await stat(path)).size; }
  catch (error) { return { path, available: false, error: String(error) }; }
  if (size > observerSpill) return { path, available: false, bytes: size, error: "Diagnostic journal exceeds its declared window" };
  const digest = createHash("sha256");
  const input = createReadStream(path, { highWaterMark: 65536 });
  input.on("data", value => { digest.update(value); });
  const lines = createInterface({ input, crlfDelay: Infinity });
  let records = 0, peakEscrowBytes = 0, peakProjectedGlobalBytes = 0, peakFamilyRssBytes = 0;
  let peakEncodingRequestBytes = 0, pressureStatuses = 0;
  let firstPressure: unknown = null, firstReservePressure: unknown = null;
  let finalAggregate: unknown = null;
  let finalAggregateObserved = false, familyGuardObservation: unknown = null;
  try {
    for await (const line of lines) {
      if (Buffer.byteLength(line) > 65536) throw new Error("Diagnostic record exceeds its declared framing window");
      const row = JSON.parse(line); records++;
      const status = row.status ?? row.actualAdmission;
      if (status && typeof status === "object") {
        peakEscrowBytes = Math.max(peakEscrowBytes, status.sharedQuota?.ramEscrowBytes ?? 0);
        peakProjectedGlobalBytes = Math.max(peakProjectedGlobalBytes, status.projectedGlobalMemoryBytes ?? 0);
        if (status.memoryPressure === true && row.event === "actual-policy-status-return") {
          pressureStatuses++; firstPressure ??= row;
          if (row.operation !== null) firstReservePressure ??= row;
        }
      }
      peakFamilyRssBytes = Math.max(peakFamilyRssBytes, row.actualReading?.managedFamilyRssBytes ?? 0);
      peakEncodingRequestBytes = Math.max(peakEncodingRequestBytes, row.encodingRequestBytes ?? 0);
      if (row.event === "actual-family-rss-limit-observed") {
        familyGuardObservation ??= row;
        peakFamilyRssBytes = Math.max(peakFamilyRssBytes, row.actualManagedFamilyRssBytes);
      }
      if (row.event === "measurement-aggregate" || row.event === "measurement-final-aggregate") {
        peakEscrowBytes = Math.max(peakEscrowBytes, row.quotaScalarMaxima.ramEscrowBytes);
        peakProjectedGlobalBytes = Math.max(peakProjectedGlobalBytes, row.statusScalarMaxima.projectedGlobalMemoryBytes);
        peakFamilyRssBytes = Math.max(peakFamilyRssBytes, row.actualReadingScalarMaxima.managed_process_memory_bytes);
        peakEncodingRequestBytes = Math.max(peakEncodingRequestBytes, row.maximumEncodingRequestBytes);
        finalAggregate = row;
        finalAggregateObserved ||= row.event === "measurement-final-aggregate";
      }
    }
    return { path, available: true, bytes: size, sha256: digest.digest("hex"), records,
      peakEscrowBytes, peakProjectedGlobalBytes, peakFamilyRssBytes, peakEncodingRequestBytes,
      pressureStatuses, firstPressure, firstReservePressure, finalAggregate, finalAggregateObserved, familyGuardObservation,
      coverage: "all authentic events counted/maximized; pressure/Store/large requests and aggregates serialized, not an all-event log" };
  } catch (error) {
    return { path, available: false, bytes: size, parsedRecords: records, error: String(error) };
  } finally { lines.close(); input.destroy(); }
}

describe("real native Main delivery and Core closure composition", () => {
  it("uses the explicit one-GiB fixture floor against actual statfs without issuing a Source", async () => {
    const actual = await vi.importActual<typeof import("../src/main/diskSpace")>("../src/main/diskSpace");
    const disk = await statfs(process.cwd());
    const physical = { diskTotalBytes: disk.blocks * disk.bsize, diskFreeBytes: disk.bavail * disk.bsize,
      operationWriteBytes: 4096 };
    expect(selectedTestDiskReserve(physical)).toBe(gib);
    expect(actual.MANDATORY_FREE_DISK_BYTES).toBe(0);
    expect(actual.adaptiveDiskReserve(physical)).toBe(0);
    expect(actual.calculateDiskSpaceReport({ ...physical,
      components: { operationWriteBytes: physical.diskFreeBytes + 1 } })).toMatchObject({
      mandatoryReserveBytes: 0, projectedRemainingBytes: 0, paused: true
    });
    expect(physical.diskFreeBytes).toBeGreaterThan(gib + 64 * mib);
    console.info(`Selected-floor control real statfs: ${JSON.stringify({ ...physical,
      selectedFixtureReserveBytes: selectedTestDiskReserve(physical), productionReserveBytes: actual.adaptiveDiskReserve(physical) })}`);
  });
  it.runIf(Boolean(snapshotRoot && sourceRoot && evidenceRoot && python))(
    "cold-restores the authentic source then retires actual Main/Core/native custody only after durable terminal consumption", async () => {
      expect(process.versions.node).toMatch(/^24\./);
      const repository = resolve(process.cwd()), snapshot = await realpath(snapshotRoot!), selected = await realpath(sourceRoot!);
      const root = await mkdtemp(join(await realpath(evidenceRoot!), "actual-native-main-"));
      const expected = JSON.parse(await readFile(join(selected, "..", "expected9.json"), "utf8"));
      const sourceFiles = JSON.parse(await readFile(join(selected, "..", "selected-files.json"), "utf8")) as Record<string, { bytes: number; sha256: string }>;
      const hashes = async () => Object.fromEntries(await Promise.all(mainSources.map(async name => [name, hash(await readFile(join(repository, name)))])));
      const before = await hashes(), cut = JSON.parse(await readFile(join(snapshot, "..", "cut.json"), "utf8"));
      expect(before).toEqual(cut.mainSourceFiles);
      const unchanged = async () => {
        for (const [name, value] of Object.entries(sourceFiles)) {
          const raw = await readFile(join(selected, "engine", name));
          expect(raw.length).toBe(value.bytes); expect(hash(raw)).toBe(value.sha256);
        }
      };
      await unchanged();
      const disk = await statfs(root), freeBeforeLaunch = freemem(), availableBeforeLaunch = await measuredSystemMemory();
      const reserveBeforeLaunch = adaptiveRamReserve(availableBeforeLaunch.totalMemoryBytes);
      const mainTransferBeforeLaunch = systemTransferHeadroomBytes(availableBeforeLaunch);
      expect(disk.bavail * disk.bsize).toBeGreaterThan(gib + 64 * mib);
      // Root-approved combined cooperative promise, NOT an RSS downgrade.
      expect(mainTransferBeforeLaunch).toBeGreaterThan(selectedRam);
      // Exact current production helper, retaining the same OS reserve and
      // all separate owner/global/pending/heap/RSS admission guards.
      expect(mainTransferBeforeLaunch, "actual Main body admission has no current physical transfer headroom").toBeGreaterThan(0);
      const registry = new SharedResourceRegistry(join(root, "quota.sqlite3"), () => undefined);
      const brainId = expected.publication9.brainId as string;
      registry.selectActiveRuntime(brainId, 64 * mib, selectedRam);
      const previousRoot = process.env.OMNI_NATIVE_COMPOSITION_ROOT;
      process.env.OMNI_NATIVE_COMPOSITION_ROOT = root;
      const engine = new EngineSupervisor({ appPath: snapshot, pythonCommand: python!, memoryOwnerMode: "app-family",
        sharedResourceLedgerPath: registry.ledgerPath,
        workerPath: join(snapshot, "tests/engine/fixtures/native_chat_main_composition_child.py") });
      let child: ChildProcessWithoutNullStreams | undefined, closed: Promise<void> | undefined, stopped = false;
      let stderr = "", finished = 0, admissions = 0, peakFamilyBytes = 0;
      let proof: Record<string, unknown> | undefined;
      let operationFailure: Record<string, unknown> | undefined;
      const frames: unknown[] = [], database = new DatabaseSync(registry.ledgerPath);
      try {
        expect(await engine.start()).toBe(true);
        child = (engine as unknown as { child: ChildProcessWithoutNullStreams }).child;
        expect(child.pid).toBe(engine.pid); expect(child.pid).not.toBe(process.pid);
        child.stderr.on("data", value => { stderr += String(value); });
        closed = new Promise<void>(done => child!.once("close", () => done()));
        const collect = createRuntimeResidencyCollector({ owners: () => [{ brainId, processIds: [child!.pid!] }],
          familyProcessIds: () => [process.pid, child!.pid!], revision: () => 1,
          read: ids => readManagedMemoryInventory(managedMemoryInventoryLaunch({ appPath: snapshot, pythonCommand: python! }), ids),
          publishOwnerProcessInventory: frame => registry.publishOwnerProcessInventory(frame) });
        registry.setRuntimeResidencyCollector(collect);
        const memory = async () => {
          const residency = await collect(), observed = requireIssuedGlobalResidency(residency), heap = getHeapStatistics();
          peakFamilyBytes = Math.max(peakFamilyBytes, residency.familyResidentBytes);
          expect(residency.familyResidentBytes).toBeLessThanOrEqual(rssLimit);
          expect(observed.rootPid).toBe(process.pid); expect(observed.familyBirths[String(child!.pid)]).toBeTruthy();
          const physical = await measuredSystemMemory(), reserve = adaptiveRamReserve(physical.totalMemoryBytes), rawFree = freemem();
          const transferHeadroom = systemTransferHeadroomBytes(physical);
          frames.push({ residency, observed, physical, rawFreeBytes: rawFree, ramReserveBytes: reserve,
            actualMainTransferHeadroomBytes: transferHeadroom });
          return { residency, ownerMaximumBytes: registry.status().activeRuntimeBudgets.find(value => value.brainId === brainId)!.budgetBytes,
            freeBytes: transferHeadroom, heapAvailableBytes: heap.heap_size_limit - heap.used_heap_size };
        };
        const initial = await memory();
        const heldBeforeBootstrap = Number(database.prepare("SELECT COALESCE(SUM(bytes),0) AS n FROM leases WHERE kind='ram'").get()!.n);
        const jointSnapshotEscrow = 8 * mib * 32 + 65536 * 8 + 32768;
        const nestedEncodingEscrow = 8 * mib * 32 + 65536 + 4096;
        const forecast = { selectedCooperativeRamBytes: selectedRam, measuredFamilyRssLimitBytes: rssLimit,
          observedBeforeBootstrapBytes: initial.residency.familyResidentBytes,
          observedCurrentLedgerRamPromisesBytes: heldBeforeBootstrap,
          nativeGrowthAllowanceBytes: 128 * mib,
          jointNeuralSnapshotEscrowBytes: jointSnapshotEscrow,
          simultaneousNestedStoreEncodingEscrowBytes: nestedEncodingEscrow,
          additionalHostTransferAllowanceBytes: 64 * mib,
          passiveObserverRamPromiseBytes: observerRam, passiveObserverSpillPromiseBytes: observerSpill,
          estimatedPromiseBytes: initial.residency.familyResidentBytes + heldBeforeBootstrap + 128 * mib
            + jointSnapshotEscrow + nestedEncodingEscrow + 64 * mib + observerRam,
          forecastBasis: "current measured family RSS + actual held ledger promises + both simultaneous large save escrows + declared growth/other-transfer allowances; actual policy footprint/status admission remains authoritative",
          actualRawFreeBeforeLaunchBytes: freeBeforeLaunch, verifiedAvailableBeforeLaunchBytes: availableBeforeLaunch.availableMemoryBytes,
          actualRamReserveBytes: reserveBeforeLaunch, actualMainTransferHeadroomBeforeLaunchBytes: mainTransferBeforeLaunch,
          actualStatfsFreeBytes: disk.bavail * disk.bsize };
        expect(forecast.estimatedPromiseBytes).toBeLessThanOrEqual(selectedRam);
        expect(forecast.estimatedPromiseBytes).toBeLessThan(mainTransferBeforeLaunch);
        expect(initial.residency.familyResidentBytes + 128 * mib).toBeLessThanOrEqual(rssLimit);
        await writeFile(join(root, "PREFLIGHT.json"), JSON.stringify(forecast, null, 2));
        console.info(`Native/Main actual preflight: ${JSON.stringify(forecast)}`);
        const bootstrap = await engine.request<Record<string, any>>("fixture_native_cold_bootstrap", {}, ENGINE_REQUEST_NO_DEADLINE);
        expect(bootstrap).toMatchObject({ brainId, freshRoots: 6, freshOwners: 148, acceptedWorking: null,
          sourceRootSha256: expected.rootMetadataSha256, originalPublication: expected.publication9 });
        const storagePath = join(root, "native", "restored");
        expect(bootstrap.storagePath).toBe(storagePath);
        const owner: ChatOutputTurnOwner = { brainId, turnId: expected.publication9.turnId, inputSha256: expected.publication9.inputSha256 };
        const owners = new Map([["actual-main-component-turn", owner]]);
        const expectation = issueChatOutputReceiveExpectation({ owners, ownerKey: "actual-main-component-turn", owner,
          originalMethod: "resume_chat", brainDirectory: storagePath, registry, memoryReading: memory });
        expectation.selectSavedOriginCheckpoint(expected.checkpointId);
        engine.setChatOutputReceiveAdmission(async (begin, pid, current) => {
          expect(pid).toBe(child!.pid); admissions++;
          return registry.reserveHostReceive(brainId, pid, begin.bodyBytes, chatOutputReceiveForecast(begin.bodyBytes), memory, current);
        });
        const operationContextId = randomUUID();
        const raw = await engine.request<Record<string, any>>("resume_chat", { brainId, storagePath,
          streamId: owner.turnId, checkpointId: expected.checkpointId, toolSchemas: [], pendingObservations: [] },
        ENGINE_REQUEST_NO_DEADLINE, undefined, "foreground", { requestId: operationContextId, brainId, turnId: owner.turnId,
          owner: "chat", label: "Controlled actual native saved-finalizer delivery", chatOutputReceive: expectation });
        expect(raw).toMatchObject({ text: "A", turnCommitted: true, actions: [] });
        expect(raw.chatDelivery).toMatchObject({ brainId, originalRequestId: expected.publication9.originalRequestId,
          originalMethod: expected.publication9.originalMethod, turnId: owner.turnId, inputSha256: owner.inputSha256, executionId: null });
        expect(admissions).toBe(1);
        const source = engine.chatOutputReceiveSource(brainId, raw);
        const storage = await registry.reserveHostResultStorage(source); storage.requirePublished(source);
        // Plain data projection ONLY: not a forged Service instance or its
        // active maps, and not a claim of actual Service/UI projection.
        const projection = { brain: { id: source.target.brainId }, humanMessage: raw.humanMessage,
          brainMessage: raw.message, trace: raw.trace, actionEvents: [] } as unknown as ChatResult;
        const core = issueMainChatResultCustody({ source, rawWorkerResult: raw, result: projection, storage,
          expectation, engine, registry, memoryReading: memory,
          finished: async (actual, permit) => {
            expect(actual).toBe(core); expect(finished).toBe(0);
            expectation.requireConfigurationApplication(source.target, permit);
            expectation.requireNoUnfinishedSavedOrigin(); finished++;
          } });
        expect(() => expectation.requireNoUnfinishedSavedOrigin()).toThrow(/still owns/);
        await core.acknowledgeWorker();
        expect(finished).toBe(0); // A host ACK alone is NOT Core retirement.
        const scalar = await consumeInternalChatOutput("learning-instructions", projection,
          { holdChatOutputForPresentation: () => { throw new Error("This positive component does not qualify pressure recovery"); } },
          async actual => {
            expect(actual).toBe(projection);
            return { turnId: raw.turnReceipt.turnId, committedAt: raw.turnReceipt.committedAt };
          });
        expect(scalar.turnId).toBe(owner.turnId); expect(finished).toBe(1);
        expectation.requireNoUnfinishedSavedOrigin();
        expect(database.prepare("SELECT COUNT(*) AS n FROM host_chat_results").get()!.n).toBe(1);
        expect(database.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram' AND pid=?").get(process.pid)!.n).toBe(0);
        await unchanged();
        await engine.request("shutdown", {}, 10_000); await closed; await engine.stop(); stopped = true;
        const line = stderr.split("\n").find(value => value.startsWith("NATIVE_CHAT_MAIN_COMPOSITION "));
        expect(line, stderr).toBeDefined();
        const native = JSON.parse(line!.slice("NATIVE_CHAT_MAIN_COMPOSITION ".length));
        expect(native).toMatchObject({ pid: child.pid, parentPid: process.pid,
          calls: { bootstrap: 1, resume: 1, receipt: 1, factory: 1, positiveSteps: 0 },
          originalPublication: expected.publication9, actualWorkerMainFunction: false, actualWorkerAndServeLoop: true,
          environment: { OMNI_MEMORY_OWNER_PID: String(process.pid), OMNI_SHARED_RESOURCE_LEDGER: registry.ledgerPath } });
        expect(native.observations).toEqual([{ steps: 0, source: "self", textSha256: hash("A") }]);
        expect(child.exitCode).toBe(0);
        expect(await hashes()).toEqual(before);
        proof = { passed: true, boundary: "actual native cold child/Main saved-origin nonce/body/storage/Core/terminal receipt; fixture data projection, not Service/UI",
          originalSource: selected, expectedSource: expected, forecast, native, frames, peakFamilyBytes,
          selectedCooperativeRamBytes: selectedRam, measuredFamilyRssLimitBytes: rssLimit, durableBodies: 1,
          coreFinished: finished, actualSavedSourceDispatched: true, actualWorkerHostReceipt: true,
          operationContextId,
          actualCoreOriginRetired: true, publicServiceActivated: false, newSourceProduced: false,
          sourceFilesUnchanged: Object.keys(sourceFiles).length, delivery: source.target, mainBefore: before, mainAfter: await hashes() };
      } catch (error) {
        const actual = error as Error & { data?: unknown };
        operationFailure = { name: actual.name, message: actual.message, stack: actual.stack,
          ...(actual.data === undefined ? {} : { data: actual.data }) };
        throw error;
      } finally {
        let stopFailure: unknown;
        try { if (!stopped) { await engine.stop(); await closed; } }
        catch (error) { stopFailure = { message: String(error), stack: (error as Error).stack }; }
        if (previousRoot === undefined) delete process.env.OMNI_NATIVE_COMPOSITION_ROOT;
        else process.env.OMNI_NATIVE_COMPOSITION_ROOT = previousRoot;
        const measurement = await ramJournal(join(root, "native", "RAM-MEASUREMENTS.jsonl"));
        const measurementFailure = proof && (measurement.available !== true || Number(measurement.peakFamilyRssBytes) > rssLimit)
          ? "Successful composition lacks a complete within-limit actual RAM measurement" : undefined;
        await writeFile(join(root, "proof.json"), JSON.stringify({ ...(proof ?? { passed: false, stderr, stopped }),
          ...(measurementFailure ? { passed: false, measurementFailure } : {}),
          ramMeasurement: measurement, ...(operationFailure ? { operationFailure } : {}),
          ...(stopFailure ? { stopFailure } : {}) }, null, 2));
        await writeFile(join(root, "stderr.log"), stderr);
        database.close(); registry.close();
        console.info(`Actual native/Main composition evidence: ${root}`);
        if (stopFailure && !operationFailure) throw new Error("Actual child shutdown failed: " + JSON.stringify(stopFailure));
        if (measurementFailure && !operationFailure) throw new Error(measurementFailure);
      }
    }, 600_000);
});
