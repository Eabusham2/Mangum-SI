import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { once } from "node:events";
import { access, cp, mkdtemp, open, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join, resolve } from "node:path";
import { createInterface } from "node:readline";
import { getHeapStatistics } from "node:v8";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { BrainService } from "../src/main/brainService";
import { canonicalObjectFieldRange } from "../src/main/canonicalJsonRanges";
import * as outputCustody from "../src/main/chatOutputCustody";
import { AdmittedChatOutputReceive, chatOutputReceiveForecast, checkedChatOutputReceiveBegin } from "../src/main/chatOutputReceive";
import { EngineSupervisorPool } from "../src/main/engineSupervisorPool";
import { managedMemoryInventoryLaunch, readManagedMemoryInventory } from "../src/main/managedMemoryInventory";
import { readSavedMiniConnectedSource } from "../src/main/miniConnectedRuntimePlan";
import { measuredSystemMemory } from "../src/main/resourcePlanner";
import { createRuntimeResidencyCollector } from "../src/main/runtimeResidencyCollector";
import { SharedResourceRegistry, type HostReceiveMemoryReading, type HostReceiveRamLease } from "../src/main/sharedResourceRegistry";
import { DEFAULT_CONFIG } from "../src/shared/types";
import { chatHash, transferChatFrames } from "./fixtures/chatOutputReceive";

const python = process.env.OMNI_MINI_RCC_PYTHON;
const GiB = 1024 ** 3;

describe.skipIf(!python)("actual selected Connected Mini output custody", () => {
  let root: string, storage: string, registry: SharedResourceRegistry, child: ChildProcessWithoutNullStreams;
  let closed: Promise<unknown[]>, reading: () => Promise<HostReceiveMemoryReading>, body: Buffer<ArrayBuffer>;
  let begin: ReturnType<typeof checkedChatOutputReceiveBegin>;
  let recoveryReceipt: { humanMessage: { id: string; content: string }; brainMessage: { id: string; content: string; traceId: string };
    connectedMini: { selectedRootSha256: string } };
  let metadata: { format: string; architectureSha256: string; applicationState: { conversation: { path: string; sha256: string } } };
  const originalRoot = () => join(storage, "engine", "brain.json");
  beforeAll(async () => {
    root = await realpath(await mkdtemp(join(tmpdir(), "mini-connected-chat-custody-")));
    registry = new SharedResourceRegistry(join(root, "private-main", "quotas.sqlite3"));
    const env: NodeJS.ProcessEnv = { ...process.env, OMNI_HOME: root, OMNI_UNLEARNING_SOURCE_FENCE_ROOT: join(root, "private-fences"),
      OMNI_WORKER_ROLE: "neural", OMNI_SHARED_RESOURCE_LEDGER: registry.ledgerPath, OMP_NUM_THREADS: "1", OPENBLAS_NUM_THREADS: "1",
      PYTHONPATH: [process.cwd(), join(process.cwd(), "engine"), ...(process.env.PYTHONPATH ?? "").split(delimiter).filter(Boolean).map(path => resolve(path))].join(delimiter) };
    for (const key of ["OMNI_MEMORY_OWNER_SCOPE", "OMNI_MEMORY_BRAIN_OWNER_ID", "OMNI_MEMORY_BRAIN_WORKER_PID", "OMNI_MEMORY_OWNER_SESSION", "OMNI_MEMORY_OWNER_PID"]) delete env[key];
    child = spawn(python!, ["-B", "tests/fixtures/miniConnectedChatOutputBridge.py", root], { env, stdio: "pipe" });
    closed = once(child, "close");
    let diagnostics = "";
    child.stderr.on("data", chunk => { diagnostics = (diagnostics + String(chunk)).slice(-16000); });
    const stream = createInterface({ input: child.stdout }), lines = stream[Symbol.asyncIterator]();
    const receive = async () => {
      const next = await lines.next();
      if (next.done) throw new Error(`Native selected Chat fixture closed: ${diagnostics}`);
      return JSON.parse(next.value);
    };
    const initial = await receive(), owner = initial.brainId, pid = child.pid!;
    expect(initial.workerPid).toBe(pid);
    storage = initial.storage;
    registry.selectActiveRuntime(owner, 128 * 1024 ** 2, 6 * GiB);
    const launch = managedMemoryInventoryLaunch({ appPath: process.cwd(), pythonCommand: python });
    const collect = createRuntimeResidencyCollector({ owners: () => [{ brainId: owner, processIds: [pid] }],
      familyProcessIds: () => [process.pid, pid], revision: () => 1, read: ids => readManagedMemoryInventory(launch, ids),
      publishOwnerProcessInventory: inventory => registry.publishOwnerProcessInventory(inventory) });
    registry.setRuntimeResidencyCollector(collect);
    reading = async () => ({ residency: await collect(), ownerMaximumBytes: 6 * GiB, freeBytes: (await measuredSystemMemory()).availableMemoryBytes,
      heapAvailableBytes: getHeapStatistics().heap_size_limit - process.memoryUsage().heapUsed });
    await collect();
    child.stdin.write("chat\n");
    const output = await receive(); stream.close();
    body = Buffer.from(output.body, "base64");
    begin = checkedChatOutputReceiveBegin(output.begin);
    recoveryReceipt = output.recoveryReceipt;
    metadata = JSON.parse(await readFile(originalRoot(), "utf8"));
  }, 65_000);
  afterAll(async () => {
    try {
      if (child && closed) { child.stdin.end(); expect((await closed)[0]).toBe(0); }
    } finally { registry?.close(); if (root) await rm(root, { recursive: true, force: true }); }
  });

  const expectation = (brainDirectory = storage) => {
    const { brainId, turnId, inputSha256 } = begin.delivery;
    const owner = { brainId, turnId, inputSha256 }, owners = new Map([[turnId, owner]]);
    const expected = outputCustody.issueChatOutputReceiveExpectation({ owners, ownerKey: turnId, owner, originalMethod: "chat", brainDirectory, registry,
      memoryReading: reading });
    expected.bindRequest(begin.requestId, "chat", child);
    return expected;
  };

  it("authenticates and receives the genuine reply without a legacy or writable ledger", async () => {
    const rootBytes = await readFile(originalRoot());
    expect(metadata.format).toBe("omni-mini-connected-engine");
    expect(begin.delivery.parentSha256).toBe(chatHash(rootBytes));
    await expect(access(join(storage, "engine", "conversation.sqlite3"))).rejects.toMatchObject({ code: "ENOENT" });
    const expected = expectation();
    const proof = await expected.require(begin.delivery, begin.requestId, "chat", child);
    let lease: HostReceiveRamLease | undefined, receiver: AdmittedChatOutputReceive | undefined;
    try {
      lease = await registry.reserveHostReceive(begin.delivery.brainId, child.pid!, body.length, chatOutputReceiveForecast(body.length),
        reading, () => proof.require(begin.delivery, begin.requestId));
      const receiving = receiver = new AdmittedChatOutputReceive(begin, "8".repeat(32), lease, proof, () => undefined);
      const complete = transferChatFrames({ begin, delivery: begin.delivery, body }, receiving.receiveId, frame => receiving.consume(frame));
      if (!complete || typeof complete !== "object" || !("source" in complete)) throw new Error("Missing actual admitted native output source.");
      const source = (complete as ReturnType<AdmittedChatOutputReceive["consume"]> & { complete: true }).source;
      expect(source.connectedMini).toEqual({ architectureSha256: metadata.architectureSha256 });
      expect(Object.isFrozen(source.connectedMini)).toBe(true);
      const actual = JSON.parse(body.toString("utf8"));
      source.requireReplyProjection(actual.message.id, actual.message.content, actual.trace.id);
      expect(source.target.turnReceiptSha256).toBe(begin.delivery.turnReceiptSha256);
      const message = canonicalObjectFieldRange(body, "message")!;
      const changed = Buffer.concat([body.subarray(0, message.start), Buffer.from(JSON.stringify({ ...actual.message, content: "not the selected reply" })),
        body.subarray(message.end)]);
      expect(() => proof.verifyResult(changed, JSON.parse(changed.toString("utf8")))).toThrow(/ledger payload/i);
      expect(await readFile(originalRoot())).toEqual(rootBytes);
    } finally {
      if (receiver) { receiver.fail(); await receiver.endAllocationPhase(); }
      else { await proof.close(); await lease?.endAllocationPhase(); }
    }
  });

  it("rejects a changed or sidecar-bearing selected SQLite even beside a byte-identical legacy decoy", async () => {
    const copy = join(root, "altered", begin.delivery.brainId);
    await cp(storage, copy, { recursive: true });
    const database = join(copy, "engine", metadata.applicationState.conversation.path);
    await cp(database, join(copy, "engine", "conversation.sqlite3"));
    const requireProof = (target = begin.delivery) => expectation(copy).require(target, begin.requestId, "chat", child);
    const valid = await requireProof();
    try {
      await writeFile(`${database}-journal`, "not a selected image");
      expect(() => valid.require(begin.delivery, begin.requestId)).toThrow(/sidecar/i);
    } finally { await valid.close(); await rm(`${database}-journal`, { force: true }); }
    await writeFile(`${database}-wal`, "not a selected image");
    await expect(requireProof()).rejects.toThrow(/standalone|sidecar|sealed/i);
    await rm(`${database}-wal`);
    await expect(requireProof({ ...begin.delivery, turnReceiptSha256: "0".repeat(64) })).rejects.toThrow(/receipt/i);
    const held = await open(database, "r+");
    try {
      const position = (await held.stat()).size - 1, changed = Buffer.alloc(1);
      await held.read(changed, 0, 1, position); changed[0] = changed[0]! ^ 1;
      await held.write(changed, 0, 1, position);
    } finally { await held.close(); }
    await expect(requireProof()).rejects.toThrow(/checksum.*(?:SQLite|conversation)|(?:SQLite|conversation).*checksum/i);
  });

  it("recovers a native Worker receipt only while its selected Root and exact saved reply are held", async () => {
    const original = await readFile(originalRoot());
    const { brainId, inputSha256, turnId } = begin.delivery;
    const source = await readSavedMiniConnectedSource(storage, brainId);
    const request = { turnId, input: "hi", inputSha256, minimumInferenceCount: 0 };
    const recover = outputCustody.withConnectedMiniCommittedChatReceipt;
    expect(recover, "Main must admit recovery from exact native evidence, not legacy generation fields").toBeTypeOf("function");
    const invoke = async (value: unknown) => recover(storage, source, request, value, async proof => {
      proof.require();
      expect(proof.selectedRootSha256).toBe(chatHash(original));
      expect(proof.inferenceCount).toBe(1);
      return proof;
    });
    const projected = await invoke(recoveryReceipt);
    expect(projected?.receipt.brainMessage).toMatchObject(recoveryReceipt.brainMessage);
    expect(projected?.receipt).not.toHaveProperty("mutableStateGeneration");
    expect(() => projected?.require()).toThrow(/retired/i);
    await expect(invoke({ ...recoveryReceipt, brainMessage: { ...recoveryReceipt.brainMessage, content: "not the saved reply" } }))
      .rejects.toThrow(/saved|payload/i);
    await expect(invoke({ ...recoveryReceipt, connectedMini: { ...recoveryReceipt.connectedMini, selectedRootSha256: "f".repeat(64) } }))
      .rejects.toThrow(/Root/i);
    expect(await readFile(originalRoot())).toEqual(original);
  });

  it("discovers the one unprojected selected native turn without a legacy counter or new Worker", async () => {
    const { brainId, inputSha256, turnId } = begin.delivery;
    const source = await readSavedMiniConnectedSource(storage, brainId);
    const latest = outputCustody.latestConnectedMiniCommittedChat;
    expect(latest, "Main must discover format-9 completion from its selected controller and ledger").toBeTypeOf("function");
    await expect(latest(storage, source)).resolves.toEqual({ turnId, input: "hi", inputSha256, minimumInferenceCount: 0,
      humanMessageId: recoveryReceipt.humanMessage.id, brainMessageId: recoveryReceipt.brainMessage.id, traceId: recoveryReceipt.brainMessage.traceId });
    await expect(latest(storage, source, 1)).resolves.toBeUndefined();
    await expect(outputCustody.readSelectedMiniInferenceCount(storage, source)).resolves.toBe(1);
  });

  it("reconciles the authentic Worker quote into the real host ledger without rewriting either Root", async () => {
    const { brainId, inputSha256, turnId } = begin.delivery;
    const source = await readSavedMiniConnectedSource(storage, brainId), repository = new BrainRepository(root);
    const metadataPath = join(storage, "brain.json"), when = "2026-01-01T00:00:00.000Z", name = "Retained reply fixture";
    await writeFile(metadataPath, JSON.stringify({ schemaVersion: 1, releaseFormat: "stable-1.0", id: brainId, name,
      createdAt: when, updatedAt: when, readiness: { state: "ready", startedAt: when, completedAt: when }, lineage: { rootId: brainId, generation: 0 },
      config: { ...DEFAULT_CONFIG, name, architectureChoice: "mini", nativeArchitecture: source.descriptor,
        workingMemorySlots: source.workingMemorySlots, contextWindowTokens: source.contextWindowTokens } }), { flag: "wx" });
    await repository.get(brainId); // Capture the normal existing document after the fixture's passive initial migration.
    const [outer, native] = await Promise.all([readFile(metadataPath), readFile(originalRoot())]);
    const quota = new SharedResourceRegistry(join(root, "cold-recovery-main", "quotas.sqlite3"));
    const engine = new EngineSupervisorPool({ appPath: process.cwd(), workerPath: join(process.cwd(), "engine", "worker.py"),
      pythonCommand: python, sharedResourceLedgerPath: quota.ledgerPath, memoryOwnerSession: quota.inventorySession,
      unlearningSourceFenceRoot: join(root, "private-fences"), readAccelerationEnabled: async () => false });
    const transport = vi.spyOn(engine, "request");
    vi.stubEnv("OMNI_HOME", root);
    vi.stubEnv("OMP_NUM_THREADS", "1"); vi.stubEnv("OPENBLAS_NUM_THREADS", "1");
    vi.stubEnv("PYTHONPATH", [process.cwd(), join(process.cwd(), "engine"),
      ...(process.env.PYTHONPATH ?? "").split(delimiter).filter(Boolean).map(path => resolve(path))].join(delimiter));
    for (const name of ["OMNI_PACKAGED_ENGINE_REQUIRED", "OMNI_ACCELERATOR_SDK_BACKEND", "OMNI_TORCH_ACCELERATOR_BACKEND"]) vi.stubEnv(name, undefined);
    try {
      expect(quota.activeRuntimeEpoch(brainId)).toBeUndefined();
      const service = new BrainService(repository, engine);
      expect((await service.getReconciledBrain(brainId)).counters.inferenceCount).toBe(1);
      // A second cold UI getter must use the durable host IDs, not an
      // in-memory latch or a rewritten format-9 outer counter.
      expect((await new BrainService(new BrainRepository(root), engine).getReconciledBrain(brainId)).counters.inferenceCount).toBe(1);
      const traceId = recoveryReceipt.brainMessage.traceId;
      const host = await repository.conversationPage(brainId), trace = await repository.searchConversation(brainId, traceId);
      expect(host.entries.filter(entry => entry.message).map(entry => entry.message)).toEqual(expect.arrayContaining([
        expect.objectContaining({ role: "human", id: recoveryReceipt.humanMessage.id, content: "hi", turnId }),
        expect.objectContaining({ role: "brain", id: recoveryReceipt.brainMessage.id, content: recoveryReceipt.brainMessage.content, turnId, traceId })
      ]));
      expect(host.entries.filter(entry => entry.message)).toHaveLength(2);
      expect(trace.entries.filter(entry => entry.trace?.id === traceId)).toHaveLength(1);
      expect(transport.mock.calls.map(([method, params]) => [method, params])).toEqual([
        ["chat_receipt", { brainId, storagePath: storage, turnId, inputSha256, minimumInferenceCount: 0 }]
      ]);
      expect(engine.pid).toBeGreaterThan(0);
      expect(engine.ownedBrainIds()).toEqual([]);
      expect(quota.activeRuntimeEpoch(brainId)).toBeUndefined();
      expect(await readFile(metadataPath)).toEqual(outer);
      expect(await readFile(originalRoot())).toEqual(native);
    } finally {
      transport.mockRestore();
      try { await engine.stop(); }
      finally { quota.close(); vi.unstubAllEnvs(); }
    }
  }, 50_000);
});
