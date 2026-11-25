/** Opt-in actual controlled-Python → Main transport/repository composition.
 * Never creates/loads/trains a model; no visible UI or user instance is used.
 * Set OMNI_IDLE_COMPOSITION_PYTHON/PYTHONPATH and an outside-repo evidence root.
 */
import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtemp, readFile, mkdir, writeFile } from "node:fs/promises";
import { freemem, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { getHeapStatistics } from "node:v8";
import { describe, expect, it, vi } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { BrainService } from "../src/main/brainService";
import { EngineSupervisor } from "../src/main/engineSupervisor";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { createRuntimeResidencyCollector } from "../src/main/runtimeResidencyCollector";
import { managedMemoryInventoryLaunch, readManagedMemoryInventory } from "../src/main/managedMemoryInventory";
import { idleOutputReceiveForecast } from "../src/main/idleOutputReceive";
import { DEFAULT_CONFIG, type BrainDocument } from "../src/shared/types";
import type { IdleSpeechStreamEvent } from "../src/shared/idleSpeechStream";

const python = process.env.OMNI_IDLE_COMPOSITION_PYTHON, pythonPath = process.env.OMNI_IDLE_COMPOSITION_PYTHONPATH;
const gib = 1024 ** 3, brainId = "idle-fixture", jobId = "c".repeat(32), content = " \nExact composed output 𐐀€\t";
const sources = ["engine/worker.py", "engine/omni_core/idle_speech.py", "engine/omni_core/idle_output_custody.py",
  "src/main/brainService.ts", "src/main/brainRepository.ts", "src/main/engineSupervisor.ts", "src/main/idleOutputReceive.ts",
  "src/main/sharedResourceRegistry.ts", "tests/fixtures/idle-output-custody-worker.py"];
async function hashes(root: string) {
  return Object.fromEntries(await Promise.all(sources.map(async name => [name,
    createHash("sha256").update(await readFile(join(root, name))).digest("hex")])));
}
interface Status { forwardCalls: number; saves: number; cycles: number; messages: number; pending: boolean;
  delivery: unknown; lastReceipt: unknown }
const privateIdle = (BrainService.prototype as unknown as { idleCycleUnlocked: (...args: unknown[]) => Promise<unknown> }).idleCycleUnlocked;

describe("actual controlled idle output composition", () => {
  it.runIf(Boolean(python && pythonPath))("preserves one issued result across an uncertain actual Main save, then acknowledges and retires only the exact original output", async () => {
    const repoRoot = resolve(process.cwd()), before = await hashes(repoRoot);
    const root = await mkdtemp(join(process.env.OMNI_IDLE_COMPOSITION_EVIDENCE ?? tmpdir(), "omni-idle-composition-"));
    const directory = join(root, "outer-documents"), registry = new SharedResourceRegistry(join(root, "quota.sqlite3"), () => undefined);
    const repo = new BrainRepository(directory, undefined, { bootstrapToolPermissions: false });
    await repo.initialize();
    const storage = repo.brainDirectory(brainId);
    await mkdir(storage, { recursive: true });
    // This plain synthetic outer document is saved, never created as a brain.
    await repo.save({ releaseFormat: "stable-1.0", id: brainId, name: "Synthetic idle composition",
      config: { ...DEFAULT_CONFIG, name: "Synthetic idle composition" }, readiness: { state: "ready" },
      messages: [], journal: [], counters: { plasticityEvents: 0 } } as unknown as BrainDocument);
    registry.selectActiveRuntime(brainId, gib, 8 * gib);
    const child = spawn(python!, ["-B", "-u", join(repoRoot, "tests/fixtures/idle-output-custody-worker.py"), repoRoot,
      storage, registry.ledgerPath], { cwd: repoRoot, stdio: ["pipe", "pipe", "pipe"],
      env: { ...process.env, PYTHONPATH: `${join(repoRoot, "tests/engine")}:${pythonPath}` } });
    let diagnostics = "", terminal = false;
    child.stderr.on("data", value => { diagnostics = (diagnostics + String(value)).slice(-16000); });
    const closed = new Promise<void>(resolveClose => child.once("close", () => { terminal = true; resolveClose(); }));
    const supervisor = new EngineSupervisor({ appPath: repoRoot });
    (supervisor as unknown as { superviseChild(child: ChildProcessWithoutNullStreams): void }).superviseChild(child);
    const noReplacement = vi.spyOn(child, "kill");
    const registryDb = new DatabaseSync(registry.ledgerPath);
    let projectionSaves = 0, receiptRequests = 0, admissionCount = 0;
    const events: IdleSpeechStreamEvent[] = [];
    const owner = Object.assign(Object.create(BrainService.prototype), {
      repository: repo, engine: supervisor, idleFlights: new Map(), pendingIdleDeliveries: new Map(),
      instanceLifecycle: { canRun: () => true }, neuralToolSchemas: () => [], preflightStart: vi.fn(),
      idleCycleUnlocked: privateIdle,
    }) as { idleCycle: BrainService["idleCycle"]; pendingIdleDeliveries: Map<string, unknown>;
      preflightStart: ReturnType<typeof vi.fn> };
    try {
      const initial = await supervisor.request<Status>("fixture_status", {}, 20_000);
      expect(initial).toMatchObject({ forwardCalls: 0, saves: 0, cycles: 0, messages: 0, pending: false });
      expect(child.pid).toBeGreaterThan(0);
      const collect = createRuntimeResidencyCollector({ owners: () => [{ brainId, processIds: [child.pid!] }],
        familyProcessIds: () => [process.pid, child.pid!], revision: () => 1,
        read: ids => readManagedMemoryInventory(managedMemoryInventoryLaunch({ appPath: repoRoot, pythonCommand: python }), ids),
        publishOwnerProcessInventory: frame => registry.publishOwnerProcessInventory(frame) });
      registry.setRuntimeResidencyCollector(collect);
      supervisor.setIdleOutputReceiveAdmission(async (source, pid, current) => {
        admissionCount++;
        expect(source.delivery.brainId).toBe(brainId); expect(pid).toBe(child.pid);
        return registry.reserveHostReceive(brainId, pid, source.bodyBytes, idleOutputReceiveForecast(source.bodyBytes), async () => {
          const heap = getHeapStatistics();
          return { residency: await collect(), ownerMaximumBytes: 8 * gib, freeBytes: freemem(),
            heapAvailableBytes: heap.heap_size_limit - heap.used_heap_size };
        }, current);
      });
      const save = repo.save.bind(repo);
      vi.spyOn(repo, "save").mockImplementation(async (doc, touch) => {
        const saved = await save(doc, touch);
        projectionSaves++;
        if (projectionSaves === 1) throw new Error("lost Main save ACK after actual durable commit");
        return saved;
      });
      const receipt = supervisor.acknowledgeIdleOutputDelivery.bind(supervisor);
      vi.spyOn(supervisor, "acknowledgeIdleOutputDelivery").mockImplementation(async (...args) => {
        receiptRequests++;
        const saved = await repo.conversationMessage(brainId, jobId);
        expect(saved?.content).toBe(content);
        expect(projectionSaves).toBe(2);
        await receipt(...args);
      });
      await expect(owner.idleCycle(brainId, 0, event => events.push(event)), diagnostics).rejects.toThrow(/lost Main save ACK/);
      expect(receiptRequests).toBe(0);
      expect(registryDb.prepare("SELECT COUNT(*) AS n FROM leases WHERE pid=?").get(process.pid)!.n).toBe(0);
      const pending = await supervisor.request<Status>("fixture_status", {}, 10_000);
      expect(pending).toMatchObject({ forwardCalls: Buffer.byteLength(content) + 1, saves: 1, cycles: 1, messages: 1, pending: true });
      expect((await repo.conversationMessage(brainId, jobId))?.content).toBe(content);
      const sampled = events.filter(value => value.type === "idle-speech-token").length;
      await expect(owner.idleCycle(brainId, 0, event => events.push(event)), diagnostics).resolves.toEqual({ brainId, ran: true, actions: [] });
      const final = await supervisor.request<Status>("fixture_status", {}, 10_000);
      expect(final).toMatchObject({ forwardCalls: pending.forwardCalls, saves: 1, cycles: 1, messages: 1, pending: false,
        lastReceipt: pending.delivery });
      expect(events.filter(value => value.type === "idle-speech-token")).toHaveLength(sampled);
      expect(events.at(-1)).toMatchObject({ type: "idle-speech-state", state: "complete", jobId, durable: true });
      expect((await repo.get(brainId)).conversation?.messageCount).toBe(1);
      expect(owner.preflightStart).toHaveBeenCalledOnce();
      expect(owner.pendingIdleDeliveries.size).toBe(0);
      expect(receiptRequests).toBe(1); expect(admissionCount).toBe(2);
      expect(registryDb.prepare("SELECT COUNT(*) AS n FROM leases WHERE pid=?").get(process.pid)!.n).toBe(0);
      expect(noReplacement).not.toHaveBeenCalled();
      expect(await hashes(repoRoot)).toEqual(before);
      await writeFile(join(root, "proof.json"), JSON.stringify({ format: "omni-idle-composition-proof", version: 1,
        sourceHashes: before, pending, final, projectionSaves, receiptRequests, admissionCount,
        sampledTokenEvents: sampled, finalEvent: events.at(-1), scope: "constructor-forbidden controlled logits; actual OS/SQLite/transport/Main save; no learned brain or UI" }, null, 2));
    } catch (error) {
      await writeFile(join(root, "failure.json"), JSON.stringify({ error: String(error), diagnostics, sourceHashes: before,
        projectionSaves, receiptRequests, admissionCount }, null, 2));
      throw error;
    } finally {
      vi.restoreAllMocks(); child.stdin.end();
      await Promise.race([closed, new Promise(resolveWait => setTimeout(resolveWait, 5000))]);
      if (!terminal) { child.kill(); await closed; }
      registryDb.close(); registry.close();
      // Keep this narrowly owned evidence root, including failed attempts.
    }
  }, 60_000);
});
