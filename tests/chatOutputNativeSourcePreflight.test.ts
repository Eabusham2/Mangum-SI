/** ONE actual Supervisor/Worker/OS/prepared-only SourceCap composition.
 * No source is dispatched, decoded or restored; no model/finisher/delivery.
 */
import { createHash } from "node:crypto";
import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { mkdtemp, readFile, realpath, statfs, writeFile } from "node:fs/promises";
import { freemem } from "node:os";
import { join, resolve } from "node:path";
import { getHeapStatistics } from "node:v8";
import { DatabaseSync } from "node:sqlite";
import { describe, expect, it } from "vitest";
import { EngineSupervisor, EngineRequestError } from "../src/main/engineSupervisor";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { createRuntimeResidencyCollector, requireIssuedGlobalResidency } from "../src/main/runtimeResidencyCollector";
import { managedMemoryInventoryLaunch, readManagedMemoryInventory } from "../src/main/managedMemoryInventory";
import { issueChatOutputReceiveExpectation, type ChatOutputTurnOwner } from "../src/main/chatOutputCustody";
import { issueChatOutputSavedOrigin } from "../src/main/chatOutputSavedOrigin";

const frozen = process.env.OMNI_NATIVE_PREFLIGHT_FROZEN, source = process.env.OMNI_NATIVE_PREFLIGHT_SOURCE;
const evidence = process.env.OMNI_NATIVE_PREFLIGHT_EVIDENCE, python = process.env.OMNI_NATIVE_PREFLIGHT_PYTHON;
const mib = 1024 ** 2, gib = 1024 ** 3;
const hash = (value: Buffer | string): string => createHash("sha256").update(value).digest("hex");
const sourceNames = ["src/main/engineSupervisor.ts", "src/main/sharedResourceRegistry.ts", "src/main/chatOutputCustody.ts",
  "src/main/chatOutputSavedOrigin.ts", "src/main/runtimeResidencyCollector.ts", "src/main/managedMemoryInventory.ts",
  "src/main/chatOutputReceive.ts", "src/shared/chatOutputSavedOrigin.ts", "tests/chatOutputNativeSourcePreflight.test.ts"];

describe("real child health and prepared native SourceCap only", () => {
  it.runIf(Boolean(frozen && source && evidence && python))(
    "uses actual managed PID/birth/RAM/ledger and never dispatches the saved source", async () => {
      const repository = resolve(process.cwd()), snapshot = await realpath(frozen!), selected = await realpath(source!);
      const root = await mkdtemp(join(await realpath(evidence!), "actual-source-preflight-"));
      const expected = JSON.parse(await readFile(join(selected, "..", "expected9.json"), "utf8"));
      const originalFiles = JSON.parse(await readFile(join(selected, "..", "selected-files.json"), "utf8")) as Record<string, { bytes: number; sha256: string }>;
      const hashes = async () => Object.fromEntries(await Promise.all(sourceNames.map(async name => [name, hash(await readFile(join(repository, name)))])));
      const before = await hashes();
      const cut = JSON.parse(await readFile(join(snapshot, "..", "cut.json"), "utf8"));
      expect(before).toEqual(cut.mainSourceFiles);
      const selectedUnchanged = async () => {
        for (const [name, value] of Object.entries(originalFiles)) {
          const raw = await readFile(join(selected, "engine", name));
          expect(raw.length).toBe(value.bytes); expect(hash(raw)).toBe(value.sha256);
        }
      };
      await selectedUnchanged();
      const disk = await statfs(root); expect(disk.bavail * disk.bsize).toBeGreaterThan(gib);
      const registry = new SharedResourceRegistry(join(root, "quota.sqlite3"), () => undefined);
      const brainId = expected.publication9.brainId as string;
      registry.selectActiveRuntime(brainId, 64 * mib, 768 * mib);
      const engine = new EngineSupervisor({ appPath: snapshot,
        workerPath: join(snapshot, "tests/engine/fixtures/native_source_preflight_child.py"), pythonCommand: python!,
        sharedResourceLedgerPath: registry.ledgerPath, memoryOwnerMode: "app-family" });
      let cap: ReturnType<typeof issueChatOutputSavedOrigin> | undefined;
      let stderr = "", child: ChildProcessWithoutNullStreams | undefined, childClosed: Promise<void> | undefined;
      let report: Record<string, any> | undefined, stopped = false, peakObservedFamilyBytes = 0;
      const database = new DatabaseSync(registry.ledgerPath);
      try {
        expect(await engine.start()).toBe(true);
        // Observe the genuine Supervisor-owned object; no fake Pipe or map is installed.
        child = (engine as unknown as { child: ChildProcessWithoutNullStreams }).child;
        expect(child.pid).toBe(engine.pid); expect(child.pid).not.toBe(process.pid);
        child.stderr.on("data", value => { stderr += String(value); });
        childClosed = new Promise<void>(done => child!.once("close", () => done()));
        const health = await engine.request<Record<string, any>>("health", {}, 10_000);
        expect(health).toMatchObject({ worker: "python", loadedBrains: 0, ready: true });
        const collector = createRuntimeResidencyCollector({ owners: () => [{ brainId, processIds: [child!.pid!] }],
          familyProcessIds: () => [process.pid, child!.pid!], revision: () => 1,
          read: ids => readManagedMemoryInventory(managedMemoryInventoryLaunch({ appPath: snapshot, pythonCommand: python! }), ids),
          publishOwnerProcessInventory: frame => registry.publishOwnerProcessInventory(frame) });
        registry.setRuntimeResidencyCollector(collector);
        const frames: unknown[] = [];
        const memory = async () => {
          const residency = await collector(), heap = getHeapStatistics();
          peakObservedFamilyBytes = Math.max(peakObservedFamilyBytes, residency.familyResidentBytes);
          expect(residency.familyResidentBytes).toBeLessThanOrEqual(768 * mib);
          const observed = requireIssuedGlobalResidency(residency);
          expect(observed.rootPid).toBe(process.pid);
          expect(observed.mainResidentBytes).toBeGreaterThan(0);
          expect(observed.familyBirths[String(child!.pid)]).toBeTruthy();
          frames.push({ residency, observed });
          return { residency, ownerMaximumBytes: registry.status().activeRuntimeBudgets.find(value => value.brainId === brainId)!.budgetBytes,
            freeBytes: freemem(), heapAvailableBytes: heap.heap_size_limit - heap.used_heap_size };
        };
        await memory();
        // Actual flags-only control loop must refuse an unowned output grant.
        const refusal = await engine.request("chat_output_receive_control", {}, 10_000).then(
          () => { throw new Error("unowned receive control was unexpectedly granted"); }, error => error);
        expect(refusal).toBeInstanceOf(EngineRequestError);
        const owner: ChatOutputTurnOwner = { brainId, turnId: expected.publication9.turnId, inputSha256: expected.publication9.inputSha256 };
        const owners = new Map([["actual-prepared-only-main-owner", owner]]);
        const expectation = issueChatOutputReceiveExpectation({ owners, ownerKey: "actual-prepared-only-main-owner", owner,
          originalMethod: "resume_chat", brainDirectory: selected, registry, memoryReading: memory });
        expectation.bindRequest("prepared-only-never-dispatched", "resume_chat", child);
        cap = issueChatOutputSavedOrigin(expectation, child);
        await cap.prepare({ checkpointId: expected.checkpointId });
        expect(cap.publication()).toEqual(expected.publication9);
        expect(cap.sourceIdentity()).toEqual({ rootMetadataSha256: expected.rootMetadataSha256,
          hostManifestSha256: expected.hostManifestSha256, capsuleSha256: expected.capsuleSha256 });
        expect(() => cap!.requireBound(expectation, "prepared-only-never-dispatched", "resume_chat", child!))
          .toThrow(/privately dispatched/);
        cap.require(); await cap.close(); cap = undefined;
        await expectation.retryCleanup(); await registry.retryHostReceiveRetirements();
        expect(database.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram' AND pid=?").get(process.pid)!.n).toBe(0);
        await selectedUnchanged();
        await engine.request("shutdown", {}, 10_000);
        await childClosed; await engine.stop(); stopped = true;
        const line = stderr.split("\n").find(value => value.startsWith("NATIVE_SOURCE_PREFLIGHT "));
        expect(line, stderr).toBeDefined();
        const native = JSON.parse(line!.slice("NATIVE_SOURCE_PREFLIGHT ".length));
        expect(native).toMatchObject({ pid: child.pid, parentPid: process.pid,
          environment: { OMNI_MEMORY_OWNER_PID: String(process.pid), OMNI_SHARED_RESOURCE_LEDGER: registry.ledgerPath,
            OMNI_MEMORY_OWNER_SCOPE: null, OMNI_MEMORY_BRAIN_OWNER_ID: null },
          calls: { worker_main: 1, worker_ctor: 1, health: 2, native_factory: 0 },
          fullBrainCtorCalls: 0, fullDecoderCtorCalls: 0, allWorkerImportsFrozen: true,
          sourceFilesOpenedByChild: false, modelOrResumeExecuted: false, workerMainExit: 0 });
        expect(native.calls.dispatch_control).toBeGreaterThan(0); expect(native.calls.send).toBeGreaterThan(0);
        expect(child.exitCode).toBe(0);
        const after = await hashes(); expect(after).toEqual(before);
        report = { passed: true, boundary: "actual Supervisor/Worker/OS/prepared-only saved-origin metadata; no native source consumption or model",
          source: selected, expectedSource: expected, childPid: child.pid, mainPid: process.pid, native, frames,
          peakObservedFamilyBytes, actualStatfsFreeBytes: disk.bavail * disk.bsize,
          selectedFilesUnchanged: Object.keys(originalFiles).length, MainRamRowsAtEnd: 0,
          savedSourceDispatched: false, resumeRpcSent: false, custodyOrNonceMocked: false,
          sourceBefore: before, sourceAfter: after };
      } finally {
        await cap?.close();
        if (!stopped) { await engine.stop(); await childClosed; }
        await writeFile(join(root, "proof.json"), JSON.stringify(report ?? { passed: false, stderr, stopped }, null, 2));
        await writeFile(join(root, "stderr.log"), stderr);
        database.close(); registry.close();
        console.info(`Native prepared-only source preflight evidence: ${root}`);
      }
    }, 60_000);
});
