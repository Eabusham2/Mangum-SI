/** Opt-in actual Python/RCC/stdout→Main OS/admission/durable-body composition.
 * Synthetic committed turn/tiny Tensor and inert numeric WORKER reading;
 * real Main+child OS collector. No learned model, full finisher or UI claim.
 */
import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtemp, mkdir, readFile, writeFile } from "node:fs/promises";
import { freemem, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { getHeapStatistics } from "node:v8";
import { DatabaseSync } from "node:sqlite";
import { describe, expect, it, vi } from "vitest";
import { EngineSupervisor, ENGINE_REQUEST_NO_DEADLINE, EngineRequestError } from "../src/main/engineSupervisor";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { issueChatOutputReceiveExpectation, type ChatOutputTurnOwner } from "../src/main/chatOutputCustody";
import { createRuntimeResidencyCollector } from "../src/main/runtimeResidencyCollector";
import { managedMemoryInventoryLaunch, readManagedMemoryInventory } from "../src/main/managedMemoryInventory";
import { chatOutputReceiveForecast } from "../src/main/chatOutputReceive";
import { BrainRepository } from "../src/main/brainRepository";
import { DEFAULT_CONFIG, type BrainDocument } from "../src/shared/types";

const python = process.env.OMNI_CHAT_RAM_COMPOSITION_PYTHON, pythonPath = process.env.OMNI_CHAT_RAM_COMPOSITION_PYTHONPATH;
const gib = 1024 ** 3, mib = 1024 ** 2, brainId = "chat-fixture", content = " \nOriginal reviewed output 𐐀€\t";
const sourceNames = ["engine/worker.py", "engine/omni_core/chat_output_custody.py", "engine/omni_core/chat_output_ram.py",
  "engine/omni_core/chat_output_wire.py", "engine/omni_core/chat_finalization_tensor_reader.py", "src/main/engineSupervisor.ts",
  "src/main/sharedResourceRegistry.ts", "src/main/chatOutputCustody.ts", "src/main/chatOutputReceive.ts",
  "src/main/brainRepository.ts", "src/shared/chatOutputRam.ts", "tests/fixtures/chat-output-ram-worker.py"];
const sha = (value: string | Buffer) => createHash("sha256").update(value).digest("hex");
async function hashes(root: string) { return Object.fromEntries(await Promise.all(sourceNames.map(async name => [name, sha(await readFile(join(root, name)))]))); }
interface Status { syntheticTurnsBuilt: number; tensorIdentity: number; sameTensor: boolean; originalResultIdentity: number | null;
  currentResultIdentity: number | null; pending: boolean; bodyRetained: boolean; policyShare: number; policyIdentity: number }

describe("actual reviewed same-policy output composition", () => {
  it.runIf(Boolean(python && pythonPath))("keeps one original result through real policy denial, signed review, same-body resume and durable Main receipt", async () => {
    const repoRoot = resolve(process.cwd()), before = await hashes(repoRoot);
    const root = await mkdtemp(join(process.env.OMNI_CHAT_RAM_COMPOSITION_EVIDENCE ?? tmpdir(), "omni-chat-ram-composition-"));
    const repository = new BrainRepository(join(root, "outer-documents"), undefined, { bootstrapToolPermissions: false });
    await repository.initialize();
    const initial = await repository.save({ releaseFormat: "stable-1.0", id: brainId, name: "Synthetic reviewed output",
      config: { ...DEFAULT_CONFIG, name: "Synthetic reviewed output" }, readiness: { state: "ready" }, messages: [], journal: [], counters: {} } as unknown as BrainDocument);
    const storage = repository.brainDirectory(brainId); await mkdir(storage, { recursive: true });
    const registry = new SharedResourceRegistry(join(root, "quota.sqlite3"), () => undefined);
    registry.selectActiveRuntime(brainId, gib, 3 * mib);
    const child = spawn(python!, ["-B", "-u", join(repoRoot, "tests/fixtures/chat-output-ram-worker.py"), repoRoot, storage, registry.ledgerPath],
      { cwd: repoRoot, stdio: ["pipe", "pipe", "pipe"], env: { ...process.env, PYTHONPATH: `${join(repoRoot, "tests/engine")}:${pythonPath}` } });
    let stderr = "", terminal = false;
    child.stderr.on("data", value => { stderr = (stderr + String(value)).slice(-12000); });
    const closed = new Promise<void>(done => child.once("close", () => { terminal = true; done(); }));
    const supervisor = new EngineSupervisor({ appPath: repoRoot });
    (supervisor as unknown as { superviseChild(value: ChildProcessWithoutNullStreams): void }).superviseChild(child);
    const noReplacement = vi.spyOn(child, "kill"), database = new DatabaseSync(registry.ledgerPath);
    try {
      const initialStatus = await supervisor.request<Status>("fixture_status", {}, 20_000);
      const collect = createRuntimeResidencyCollector({ owners: () => [{ brainId, processIds: [child.pid!] }],
        familyProcessIds: () => [process.pid, child.pid!], revision: () => 1,
        read: ids => readManagedMemoryInventory(managedMemoryInventoryLaunch({ appPath: repoRoot, pythonCommand: python }), ids),
        publishOwnerProcessInventory: frame => registry.publishOwnerProcessInventory(frame) });
      registry.setRuntimeResidencyCollector(collect); await collect();
      const memory = async () => { const heap = getHeapStatistics(); return { residency: await collect(),
        ownerMaximumBytes: registry.status().activeRuntimeBudgets.find(row => row.brainId === brainId)!.budgetBytes,
        freeBytes: freemem(), heapAvailableBytes: heap.heap_size_limit - heap.used_heap_size }; };
      const owner: ChatOutputTurnOwner = { brainId, turnId: "logical-turn", inputSha256: sha("human input") };
      const owners = new Map([["actual-main-source", owner]]);
      const expectation = issueChatOutputReceiveExpectation({ owners, ownerKey: "actual-main-source", owner, originalMethod: "chat",
        brainDirectory: storage, registry, memoryReading: memory });
      let admissions = 0;
      supervisor.setChatOutputReceiveAdmission(async (begin, pid, current) => {
        admissions++; expect(pid).toBe(child.pid);
        return registry.reserveHostReceive(brainId, pid, begin.bodyBytes, chatOutputReceiveForecast(begin.bodyBytes), memory, current);
      });
      const failed = await supervisor.request("chat", { brainId, storagePath: storage, streamId: owner.turnId }, ENGINE_REQUEST_NO_DEADLINE,
        undefined, "foreground", { brainId, turnId: owner.turnId, requestId: "not-wire-id", owner: "chat", label: "Synthetic retained output", chatOutputReceive: expectation })
        .then(() => { throw new Error("expected genuine configured-ledger body admission refusal"); }, error => error);
      expect(failed, stderr).toBeInstanceOf(EngineRequestError);
      expect(failed.data).toMatchObject({ chatOutputSourcePending: true, stage: "result-materialization", neuralWorkRepeated: false });
      expect(admissions).toBe(0);
      const pending = await supervisor.request<Status>("fixture_status", {}, 10_000);
      expect(pending).toMatchObject({ syntheticTurnsBuilt: 1, sameTensor: true, pending: true, bodyRetained: false });
      const authority = await supervisor.queryChatOutputRamSource(expectation, new AbortController().signal);
      const old = await expectation.prepareReviewedBudgetIncrease(), selection = registry.selectActiveRuntime(brainId, gib, 8 * gib);
      const reviewed = await repository.save({ ...initial, config: { ...initial.config, systemRamMode: "manual", systemRamSharePercent: 60 } });
      expect(reviewed.config.systemRamSharePercent).toBe(60);
      const review = registry.createOutputRamReview(authority, selection, "increase", 60);
      registry.publishOutputRamReview(review);
      await supervisor.applyChatOutputRamReview(expectation, review, new AbortController().signal);
      expectation.acceptReviewedBudgetEpoch(old, selection.epoch); registry.retireOutputRamReview(review);
      const increased = await supervisor.request<Status>("fixture_status", {}, 10_000);
      expect(increased).toMatchObject({ policyShare: 60, policyIdentity: initialStatus.policyIdentity,
        syntheticTurnsBuilt: 1, sameTensor: true, originalResultIdentity: pending.originalResultIdentity,
        currentResultIdentity: pending.originalResultIdentity });
      const raw = await supervisor.requestChatOutputResume(expectation, new AbortController().signal) as Record<string, any>;
      expect(admissions).toBe(1); expect(raw.message.content).toBe(content);
      expect(raw.actions[0].arguments.operand).toBe("do not lose unexecuted original intent");
      const source = supervisor.chatOutputReceiveSource(brainId, raw), stored = await registry.reserveHostResultStorage(source);
      stored.requirePublished(source);
      await repository.save({ ...reviewed, messages: [{ id: raw.message.id, role: "brain", content,
        createdAt: "2026-10-29T00:00:00Z", turnId: owner.turnId }] } as unknown as BrainDocument);
      expect((await repository.conversationMessage(brainId, raw.message.id))?.content).toBe(content);
      await supervisor.acknowledgeChatOutputDelivery(source.target, storage, new AbortController().signal);
      await stored.releaseOpenBacking(); await supervisor.endChatOutputReceive(source.target);
      const final = await supervisor.request<Status>("fixture_status", {}, 10_000);
      expect(final).toMatchObject({ syntheticTurnsBuilt: 1, sameTensor: true, pending: false, bodyRetained: false,
        policyShare: 60, policyIdentity: initialStatus.policyIdentity });
      expect(database.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram' AND pid=?").get(process.pid)!.n).toBe(0);
      expect(database.prepare("SELECT COUNT(*) AS n FROM host_chat_results").get()!.n).toBe(1);
      expect(database.prepare("SELECT COUNT(*) AS n FROM chat_output_ram_reviews").get()!.n).toBe(0);
      expect(noReplacement).not.toHaveBeenCalled();
      const after = await hashes(repoRoot); expect(after).toEqual(before);
      await writeFile(join(root, "proof.json"), JSON.stringify({ boundary: "synthetic committed turn, tiny retained Tensor, inert numeric Worker memory; actual Main+child OS, private policy/row/protocol and durable Main storage",
        initialStatus, pending, increased, final, admissions, originalDelivery: source.target, sourceBefore: before, sourceAfter: after }, null, 2));
    } finally {
      if (!terminal) await supervisor.request("shutdown", {}, 10_000).catch(() => undefined);
      if (!terminal) await Promise.race([closed, new Promise<void>(done => setTimeout(done, 1000))]);
      database.close(); registry.close();
      if (!terminal) throw new Error("Composition test child did not exit; no forced replacement was requested.");
    }
  }, 30_000);
});
