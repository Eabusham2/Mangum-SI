import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { cp, lstat, mkdir, mkdtemp, readFile, readdir, realpath, rename, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, delimiter, dirname, join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { ArtifactIndexStore, type CommittedArtifactRow, type PersistedGeneratedArtifact } from "../src/main/artifactIndexStore";
import { BrainActivityLedger } from "../src/main/brainActivityLedger";
import { BrainRepository, type MiniConnectedIdentityStageInput } from "../src/main/brainRepository";
import { BrainService } from "../src/main/brainService";
import { ConversationLedger } from "../src/main/conversationLedger";
import { requireDiskWrite } from "../src/main/diskSpace";
import { EngineSupervisorPool } from "../src/main/engineSupervisorPool";
import { managedMemoryInventoryLaunch, readManagedMemoryInventory } from "../src/main/managedMemoryInventory";
import { McpTaskStore, MCP_TASK_DIRECTORY } from "../src/main/mcpTaskStore";
import { mcpTaskCustodyFiles } from "../src/main/mcpTaskCustody";
import { MediaArtifactRegistry } from "../src/main/mediaArtifactRegistry";
import { captureMiniConnectedBirthHost, readMiniConnectedBirthHost } from "../src/main/miniConnectedBirthHost";
import { writeMiniConnectedOmniArchive } from "../src/main/miniConnectedOmniArchive";
import { readSavedMiniConnectedBirthCheckpoint, readSavedMiniConnectedSource, stageSavedMiniConnectedBirthCheckpoint,
  stageSavedMiniConnectedCheckpoint, verifySavedMiniConnectedReboundPair } from "../src/main/miniConnectedRuntimePlan";
import { ResourcePlanner } from "../src/main/resourcePlanner";
import { createRuntimeResidencyCollector } from "../src/main/runtimeResidencyCollector";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { sqliteFilename } from "../src/main/sqliteFilename";
import { initializeInstanceVoice } from "../src/main/voicePreferencesStore";
import { completedMcpTaskFixture } from "./fixtures/mcpTaskCustody";
import { DEFAULT_CONFIG, type BrainDocument, type ToolPermissionRecord } from "../src/shared/types";

const python = process.env.OMNI_MINI_RCC_PYTHON, oldId = "saved-connected-mini-birth";
const MiB = 1024 ** 2;
const bornAt = "2026-09-09T06:00:00.000Z", updatedAt = "2026-09-10T00:01:00.000Z";
const hash = (bytes: string | Buffer) => createHash("sha256").update(bytes).digest("hex");
const rootPath = (native: string, origin = false) => join(native, "engine", origin ? "mini-connected-origin.json" : "brain.json");
const birthEngine = (brain: string) => join(brain, "mini-connected-origin-host", "engine");

function wav(sample: number) {
  const bytes = Buffer.alloc(46);
  bytes.write("RIFF", 0); bytes.writeUInt32LE(38, 4); bytes.write("WAVEfmt ", 8); bytes.writeUInt32LE(16, 16);
  bytes.writeUInt16LE(1, 20); bytes.writeUInt16LE(1, 22); bytes.writeUInt32LE(8000, 24); bytes.writeUInt32LE(16000, 28);
  bytes.writeUInt16LE(2, 32); bytes.writeUInt16LE(16, 34); bytes.write("data", 36); bytes.writeUInt32LE(2, 40); bytes.writeInt16LE(sample, 44);
  return bytes;
}

function artifact(sample: number, job: string, createdAt: string) {
  const bytes = wav(sample), sha256 = hash(bytes);
  const row: PersistedGeneratedArtifact = { id: hash(`${oldId}:${job}`), modality: "audio", mimeType: "audio/wav", sha256,
    bytes: bytes.length, relativePath: `artifacts/${sha256}.wav`, createdAt, qualityNote: `exact PCM ${sample}` };
  return { row, bytes };
}
const birthArtifact = artifact(1234, "fixture-birth-audio", bornAt), laterArtifact = artifact(-2468, "fixture-current-audio", updatedAt);

function sealOrigin({ readiness: _readiness, provenance: _provenance, originChecksum: _old, ...data }: BrainDocument): string {
  return hash(JSON.stringify(data));
}

const stageScript = `
from dataclasses import asdict
from pathlib import Path
import json, sys
from omni_core.mini_connected_pair_rebind import stage_mini_connected_pair_rebind
from omni_core.offload import ResourcePolicy
a,b,c,x,y,t=sys.argv[1:]
target=Path(c)
payer=ResourcePolicy(target.parent, shared_resource_owner_id=target.name, shared_storage_pool_bytes=128*1024**2, hardware_tier=t,
    execution_device="cpu", include_accelerator_memory=False)
result=stage_mini_connected_pair_rebind(Path(a),Path(b),target,expected_current_root_sha256=x,expected_origin_root_sha256=y,policy=payer)
print(json.dumps(asdict(result)))
`;

async function runPython(args: string[]) {
  return promisify(execFile)(python!, ["-B", ...args], { cwd: process.cwd(), timeout: 50_000,
    env: { ...process.env, PYTHONPATH: [process.cwd(), join(process.cwd(), "engine"), process.env.PYTHONPATH].filter(Boolean).join(delimiter),
      OMP_NUM_THREADS: "1", OPENBLAS_NUM_THREADS: "1" } });
}

describe.skipIf(!python)("ordinary repository routes for a fresh connected Mini identity", () => {
  let root: string, repo: BrainRepository, source: string, current: BrainDocument, born: BrainDocument, archive: string;
  let original: Array<{ path: string; sha256: string }>;
  let originalArtifactRows: CommittedArtifactRow[], birthArtifactRow: CommittedArtifactRow;
  let originalTask: Awaited<ReturnType<typeof completedMcpTaskFixture>>, workingTaskRef: string;
  const actorCalls: MiniConnectedIdentityStageInput[] = [];
  let keepStage: string | undefined, nextMode: "normal" | "managed" | "retained" = "normal";

  async function withManagedWorker<T>(brainId: string, use: (workers: EngineSupervisorPool, registry: SharedResourceRegistry) => Promise<T>,
    forLoad = false) {
    const registry = new SharedResourceRegistry(join(root, "managed-actor", "registry.sqlite3"));
    let pool: EngineSupervisorPool | undefined;
    try {
      for (const key of ["OMNI_SHARED_RESOURCE_LEDGER", "OMNI_MEMORY_OWNER_SCOPE", "OMNI_MEMORY_BRAIN_OWNER_ID", "OMNI_MEMORY_BRAIN_WORKER_PID",
        "OMNI_MEMORY_OWNER_SESSION", "OMNI_MEMORY_OWNER_PID", "OMNI_ACCELERATOR_SDK_BACKEND", "OMNI_TORCH_ACCELERATOR_BACKEND",
        "OMNI_PACKAGED_ENGINE_REQUIRED"]) vi.stubEnv(key, undefined);
      vi.stubEnv("OMNI_HOME", root);
      vi.stubEnv("OMNI_UNLEARNING_SOURCE_FENCE_ROOT", join(root, "managed-source-fences"));
      const deps = (process.env.PYTHONPATH ?? "").split(delimiter).filter(Boolean).map(value => resolve(value));
      vi.stubEnv("PYTHONPATH", [process.cwd(), join(process.cwd(), "engine"), ...deps].join(delimiter));
      vi.stubEnv("OMP_NUM_THREADS", "1"); vi.stubEnv("OPENBLAS_NUM_THREADS", "1");
      const workers = pool = new EngineSupervisorPool({ appPath: process.cwd(), workerPath: join(process.cwd(), "engine", "worker.py"),
        pythonCommand: python, sharedResourceLedgerPath: registry.ledgerPath, memoryOwnerSession: registry.inventorySession });
      let revision = 0;
      workers.on("worker-started", () => revision++); workers.on("worker-closed", () => revision++);
      const launch = managedMemoryInventoryLaunch({ appPath: process.cwd(), pythonCommand: python });
      const collect = createRuntimeResidencyCollector({
        owners: () => [{ brainId, processIds: workers.ownedManagedProcessIds(brainId) }],
        familyProcessIds: () => [process.pid, ...workers.managedProcessIds], revision: () => revision,
        read: ids => readManagedMemoryInventory(launch, ids), publishOwnerProcessInventory: inventory => registry.publishOwnerProcessInventory(inventory)
      });
      registry.setRuntimeResidencyCollector(forLoad
        ? () => registry.withProcessInventoryMeasurement(collect, workers.ownedBrainIds()) : collect);
      return await use(workers, registry);
    } finally {
      try { await pool?.stop(); } finally { registry.close(); vi.unstubAllEnvs(); }
    }
  }

  async function managed(input: MiniConnectedIdentityStageInput) {
    return withManagedWorker(input.brainId, async (workers, registry) => {
      const volumeId = String((await lstat(dirname(input.storageDirectory), { bigint: true })).dev);
      const planner = new ResourcePlanner(input.repositoryRoot, { readResources: async () => ({ totalMemoryBytes: 8192 * MiB, availableMemoryBytes: 6144 * MiB,
        diskTotalBytes: 128 * 1024 * MiB, diskFreeBytes: 80 * 1024 * MiB }), benchmark: async () => ({ measuredAt: new Date(0).toISOString(),
        sampleBytes: 16 * MiB, memoryBytesPerSecond: 8192 * MiB, storageBytesPerSecond: 512 * MiB, cacheHit: true, volumeId }) });
      const result = await new BrainService(repo, workers, planner, undefined, registry).stageMiniConnectedIdentity(input);
      expect(workers.managedProcessIds).toEqual([]);
      expect(registry.activeRuntimeEpoch(input.brainId)).toBeUndefined();
      return result;
    });
  }

  async function requireColdLoad(result: BrainDocument) {
    const target = repo.brainDirectory(result.id), before = await readSavedMiniConnectedSource(target, result.id);
    await withManagedWorker(result.id, async (workers, registry) => {
      registry.observeSaved(result.id, result.config.storagePoolBytes);
      const service = new BrainService(repo, workers, new ResourcePlanner(dirname(target)), undefined, registry, async () => false);
      const loaded = await service.loadInstance(result.id);
      expect(loaded, loaded.error?.message).toMatchObject({ phase: "loaded", learnedRuntimeResident: true });
      expect(workers.pidForBrain(result.id)).toBeGreaterThan(0);
      const unloaded = await service.unloadInstance(result.id);
      expect(unloaded, unloaded.error?.message).toMatchObject({ phase: "unloaded", learnedRuntimeResident: false });
      expect(workers.pidForBrain(result.id)).toBeUndefined();
      expect(registry.activeRuntimeEpoch(result.id)).toBeUndefined();
    }, true);
    expect((await readSavedMiniConnectedSource(target, result.id)).selectedRootSha256).toBe(before.selectedRootSha256);
  }

  async function stage(input: MiniConnectedIdentityStageInput) {
    actorCalls.push(input);
    const area = dirname(dirname(input.storageDirectory));
    expect(input.repositoryRoot).toBe(repo.brainDirectory(oldId).slice(0, -oldId.length - 1));
    expect(basename(area)).toMatch(/^\.connected-mini-import-/);
    expect(input.currentDirectory).toBe(join(area, "current", input.sourceBrainId));
    expect(input.originDirectory).toBe(join(area, "origin", input.sourceBrainId));
    expect(input.storageDirectory).toBe(join(area, "rebound", input.brainId));
    await expect(lstat(input.storageDirectory)).rejects.toMatchObject({ code: "ENOENT" });
    expect(await readdir(input.currentDirectory)).toEqual(["engine"]);
    expect(await readdir(input.originDirectory)).toEqual(["engine"]);
    for (const directory of [input.currentDirectory, input.originDirectory]) {
      const names = await readdir(join(directory, "engine"));
      expect(names).not.toContain("artifacts"); expect(names).not.toContain(MCP_TASK_DIRECTORY);
    }
    expect(hash(await readFile(rootPath(input.currentDirectory)))).toBe(input.sourceCurrentRootSha256);
    expect(hash(await readFile(rootPath(input.originDirectory)))).toBe(input.sourceOriginRootSha256);
    await expect(repo.get(input.brainId)).rejects.toThrow(/still being completed/i);
    if (nextMode === "retained") {
      keepStage = area;
      await writeFile(join(area, "rebound", "unfinished-owned-stage"), "fixture late-stop witness", { flag: "wx" });
      const error = new Error("Dedicated pair Worker did not acknowledge stop"); error.name = "MiniConnectedRebindRetainedError"; throw error;
    }
    if (nextMode === "managed") return managed(input);
    const { stdout } = await runPython(["-c", stageScript, input.currentDirectory, input.originDirectory, input.storageDirectory,
      input.sourceCurrentRootSha256, input.sourceOriginRootSha256, input.originalDescriptor.hardwareTier]);
    const receipt = JSON.parse(stdout.trim());
    return verifySavedMiniConnectedReboundPair(input.storageDirectory, { brainId: input.brainId, originalDescriptor: input.originalDescriptor,
      currentRootSha256: receipt.current_root_sha256, originRootSha256: receipt.origin_root_sha256, architectureSha256: receipt.architecture_sha256 });
  }

  async function sourceWitness() {
    const result: Array<{ path: string; sha256: string }> = [];
    async function visit(directory: string) {
      for (const entry of await readdir(directory, { withFileTypes: true })) {
        const path = join(directory, entry.name);
        if (entry.isDirectory()) await visit(path);
        else { expect(entry.isFile()).toBe(true); result.push({ path, sha256: hash(await readFile(path)) }); }
      }
    }
    await visit(source);
    return result.sort((a, b) => a.path.localeCompare(b.path));
  }

  async function publishedIds() {
    const repository = dirname(repo.brainDirectory(oldId));
    const candidates = (await readdir(repository, { withFileTypes: true })).filter(entry => entry.isDirectory() && !entry.name.startsWith("."));
    const visible = await Promise.all(candidates.map(async entry => await lstat(join(repository, entry.name, "brain.json")).then(() => entry.name,
      (error: NodeJS.ErrnoException) => { if (error.code !== "ENOENT") throw error; })));
    return visible.filter(Boolean).sort();
  }

  beforeAll(async () => {
    root = await realpath(await mkdtemp(join(tmpdir(), "mini-connected-repository-rekey-")));
    const native = join(root, "engine-fixture"), repositoryDirectory = join(root, "brains");
    await mkdir(native); await runPython(["tests/fixtures/miniConnectedBirthBridge.py", native]);
    repo = new BrainRepository(repositoryDirectory); await repo.initialize();
    const nativeOwner = join(native, oldId), currentDir = join(root, "archive-current"), originDir = join(root, "archive-origin");
    await Promise.all([currentDir, originDir].map(path => mkdir(path)));
    source = nativeOwner;
    const selected = await readSavedMiniConnectedSource(source, oldId), parents = selected.descriptor.regions.map(region => region.sourceId);
    const conversation = await ConversationLedger.open(source, oldId), activity = await BrainActivityLedger.open(source, oldId);
    try {
      conversation.append([{ kind: "message", value: { id: "born-host-note", role: "human", content: "Original host message", createdAt: bornAt } }]);
      activity.appendJournals([{ id: "birth-journal", createdAt: bornAt, kind: "system", summary: "Original connected host evidence" }]);
      born = { schemaVersion: 1, releaseFormat: "stable-1.0", id: oldId, name: "Original miniature", createdAt: bornAt, updatedAt: bornAt,
        readiness: { state: "ready", startedAt: bornAt, completedAt: bornAt, attempt: 1 },
        lineage: { rootId: oldId, parentIds: parents, generation: 0 }, provenance: { originKind: "merged-native", merge: {
          descriptorSha256: selected.descriptor.sha256, parentIds: parents, initialCurriculumRerun: false } },
        config: { ...structuredClone(DEFAULT_CONFIG), name: "Original miniature", architectureChoice: "mini", nativeArchitecture: selected.descriptor,
          workingMemorySlots: selected.workingMemorySlots, contextWindowTokens: selected.contextWindowTokens, idleCognition: true,
          systemRamMode: "manual", systemRamSharePercent: 100, storagePoolMode: "manual", storagePoolBytes: 256 * MiB },
        concepts: {}, synapses: {}, ideas: [], workingMemory: [], liquidState: { values: [], timeConstants: [], lastUpdatedAt: bornAt },
        messages: [], traces: [], conversation: conversation.integrity(), activity: activity.integrity(), trainingSources: [],
        counters: { plasticityEvents: 0, inferenceCount: 0, consolidationCycles: 0 },
        toolPermissions: [{ toolId: "studio.artifact", label: "Original grant", level: "full", updatedAt: bornAt }], journal: [] };
    } finally { conversation.close(); activity.close(); }
    born.originChecksum = sealOrigin(born);
    await writeFile(join(source, "origin.json"), JSON.stringify(born));
    const originalHost = await captureMiniConnectedBirthHost(source, born);
    const liveArtifacts = join(source, "engine", "artifacts");
    const artifactBook = await ArtifactIndexStore.open(liveArtifacts, oldId);
    try {
      await writeFile(join(source, "engine", birthArtifact.row.relativePath), birthArtifact.bytes, { flag: "wx" });
      artifactBook.append([birthArtifact.row]);
    } finally { artifactBook.close(); }
    originalTask = await completedMcpTaskFixture(source, oldId, "actual archived completed result");
    await mkdir(birthEngine(source), { mode: 0o700 });
    for (const role of ["artifacts", MCP_TASK_DIRECTORY]) await cp(join(source, "engine", role), join(birthEngine(source), role), { recursive: true });
    birthArtifactRow = (await ArtifactIndexStore.readCommitted(join(birthEngine(source), "artifacts"), oldId, birthArtifact.row.id))!;
    const latestArtifactBook = await ArtifactIndexStore.open(liveArtifacts, oldId);
    try {
      await writeFile(join(source, "engine", laterArtifact.row.relativePath), laterArtifact.bytes, { flag: "wx" });
      latestArtifactBook.append([laterArtifact.row]);
    } finally { latestArtifactBook.close(); }
    originalArtifactRows = await Promise.all([birthArtifact, laterArtifact].map(async entry => (await ArtifactIndexStore.readCommitted(liveArtifacts, oldId, entry.row.id))!));
    const working = await originalTask.store.prepare({ source: originalTask.row.source, requestId: "another-still-working-fixture", argumentsSha256: "e".repeat(64) });
    workingTaskRef = working.taskRef;
    await originalTask.store.update(oldId, workingTaskRef, { creation: "accepted", remote: { taskId: "external-working-receipt", status: "working",
      createdAt: updatedAt, lastUpdatedAt: updatedAt, ttl: null } });
    const liveConversation = await ConversationLedger.open(source, oldId), liveActivity = await BrainActivityLedger.open(source, oldId);
    try {
      liveConversation.append([{ kind: "message", value: { id: "current-host-note", role: "brain", content: "Only in the current host book", createdAt: updatedAt } },
        { kind: "action", value: { id: "done-tool", brainId: oldId, state: "complete", createdAt: updatedAt, updatedAt,
          action: { kind: "tool", source: "human", toolId: "fixture.reader", action: "read", arguments: { historicalOwner: oldId } } } }]);
      liveActivity.appendJournals([{ id: "current-journal", createdAt: updatedAt, kind: "learning", summary: "Retained learned activity" }]);
    } finally { liveConversation.close(); liveActivity.close(); }
    // The current compact projection can lag its real host ledgers, as it
    // can after an ordinary connected Mini host action or reply append.
    current = { ...structuredClone(born), name: "Current miniature", updatedAt, config: { ...born.config, name: "Current miniature" },
      counters: { plasticityEvents: 3, inferenceCount: 19, consolidationCycles: 1 } };
    const sourceNative = join(currentDir, oldId), bornNative = join(originDir, oldId);
    const first = await stageSavedMiniConnectedBirthCheckpoint(source, oldId, bornNative);
    const live = await stageSavedMiniConnectedCheckpoint(source, oldId, sourceNative);
    for (const role of ["artifacts", MCP_TASK_DIRECTORY]) {
      await cp(join(source, "engine", role), join(sourceNative, "engine", role), { recursive: true });
      await cp(join(birthEngine(source), role), join(bornNative, "engine", role), { recursive: true });
    }
    const currentDocument = join(currentDir, "brain.json"), bornDocument = join(originDir, "brain.json");
    await writeFile(currentDocument, JSON.stringify(current)); await writeFile(bornDocument, JSON.stringify(born));
    archive = join(root, "fixture.omni");
    await writeMiniConnectedOmniArchive(archive, { brain: { id: oldId, name: current.name, lineage: current.lineage },
      connectedMini: { version: 1, architectureSha256: selected.descriptor.sha256, currentRootSha256: live.metadataSha256, originRootSha256: first.metadataSha256 },
      current: { storageDirectory: sourceNative, documentPath: currentDocument }, origin: { storageDirectory: bornNative, documentPath: bornDocument },
      conversationLedgerPath: join(source, "conversation", "ledger.sqlite3"), activityLedgerPath: BrainActivityLedger.databasePath(source),
      originConversationLedgerPath: originalHost.conversationLedgerPath, originActivityLedgerPath: originalHost.activityLedgerPath });
    const installed = repo.brainDirectory(oldId);
    await rename(source, installed); source = installed;
    await writeFile(join(source, "brain.json"), JSON.stringify(current));
    original = await sourceWitness();
    repo.attachMiniConnectedIdentityStager?.(stage);
  }, 90_000);

  afterAll(async () => { if (root) await rm(root, { force: true, recursive: true }); });

  async function verifyPublished(result: BrainDocument, label: string, installedForkPolicy?: readonly ToolPermissionRecord[]) {
    expect(result.id).not.toBe(oldId); expect(result.name).toBe(label);
    expect(result.lineage).toMatchObject({ rootId: oldId, parentId: oldId, generation: 1, parentIds: born.lineage.parentIds });
    expect(result.config.idleCognition).toBe(false);
    if (installedForkPolicy) expect(result.toolPermissions).toEqual(installedForkPolicy.map(record => ({ ...record, revision: 1 })));
    else expect(result.toolPermissions?.every(rule => rule.level === "off")).toBe(true);
    expect(result.counters).toEqual(current.counters);
    const target = repo.brainDirectory(result.id), saved = JSON.parse(await readFile(join(target, "brain.json"), "utf8"));
    const origin = JSON.parse(await readFile(join(target, "origin.json"), "utf8")) as BrainDocument;
    expect(saved.originChecksum).toBe(sealOrigin(origin)); expect(origin.originChecksum).toBe(saved.originChecksum);
    expect(origin).toMatchObject({ id: result.id, name: born.name, config: { idleCognition: false }, createdAt: bornAt, counters: born.counters });
    const fresh = await readSavedMiniConnectedSource(target, result.id), first = await readSavedMiniConnectedBirthCheckpoint(target, result.id);
    expect(first.connectedMini.architectureSha256).toBe(fresh.descriptor.sha256);
    expect(fresh.descriptor).toMatchObject({ graphId: result.id, regions: (born.config.nativeArchitecture as typeof fresh.descriptor).regions });
    const host = await repo.conversationPage(result.id);
    expect(host.entries.map(row => row.message?.content).filter(Boolean)).toEqual(["Original host message", "Only in the current host book"]);
    expect(host.entries.find(row => row.action)?.action).toMatchObject({ brainId: result.id, action: { arguments: { historicalOwner: oldId } } });
    const birthHost = await readMiniConnectedBirthHost(target, origin);
    expect(birthHost.conversationLedgerPath).toBe(join(target, "mini-connected-origin-host", "conversation", "ledger.sqlite3"));
    const liveEngine = join(target, "engine");
    for (const [index, entry] of [birthArtifact, laterArtifact].entries()) {
      expect(await ArtifactIndexStore.readCommitted(join(liveEngine, "artifacts"), result.id, entry.row.id)).toEqual({ ...originalArtifactRows[index], brainId: result.id });
      expect(await readFile(join(liveEngine, entry.row.relativePath))).toEqual(entry.bytes);
    }
    expect(await ArtifactIndexStore.readCommitted(join(birthEngine(target), "artifacts"), result.id, birthArtifact.row.id)).toEqual({ ...birthArtifactRow, brainId: result.id });
    expect(await ArtifactIndexStore.readCommitted(join(birthEngine(target), "artifacts"), result.id, laterArtifact.row.id)).toBeUndefined();
    expect(await readFile(join(birthEngine(target), birthArtifact.row.relativePath))).toEqual(birthArtifact.bytes);
    const library = new MediaArtifactRegistry(id => repo.brainDirectory(id));
    try {
      const viewed = await library.listArtifacts(result.id);
      expect(viewed.artifacts.map(({ id, brainId, available }) => ({ id, brainId, available }))).toEqual([laterArtifact, birthArtifact]
        .map(entry => ({ id: entry.row.id, brainId: result.id, available: true })));
    } finally { library.dispose(); }
    const taskHistory = new McpTaskStore({ brainDirectory: async () => target });
    const page = await taskHistory.localPage(result.id);
    expect(page.records).toHaveLength(2);
    expect(page.records.every(entry => entry.custodyPath.includes("/lineage/") && entry.record.source.brainId === oldId && entry.record.authority === "historical-not-live")).toBe(true);
    expect(page.records.find(entry => entry.record.taskRef === originalTask.row.taskRef)?.record).toEqual(originalTask.row);
    expect(page.records.find(entry => entry.record.taskRef === workingTaskRef)?.record.remote?.status).toBe("working");
    await expect(taskHistory.get(result.id, workingTaskRef)).rejects.toMatchObject({ code: "ENOENT" });
    await expect(taskHistory.get(result.id, originalTask.row.taskRef)).rejects.toMatchObject({ code: "ENOENT" });
    const bornTasks = await mcpTaskCustodyFiles(birthEngine(target));
    expect([...bornTasks.keys()].some(path => path.endsWith(`/${originalTask.row.taskRef}.json`))).toBe(true);
    expect([...bornTasks.keys()].some(path => path.endsWith(`/${workingTaskRef}.json`))).toBe(false);
    expect(await sourceWitness()).toEqual(original);
  }

  it("imports a colliding connected archive to a fresh dormant owner without replacing the original", async () => {
    const before = actorCalls.length;
    nextMode = "managed";
    let result: BrainDocument;
    try { result = await repo.importBundle(archive); } finally { nextMode = "normal"; }
    await verifyPublished(result, "Current miniature");
    expect(actorCalls).toHaveLength(before + 1);
    expect(await publishedIds()).toEqual(expect.arrayContaining([oldId, result.id]));
    expect(result.journal?.at(-1)?.summary).toMatch(/^Imported from /);
  }, 55_000);

  it("publishes explicit Duplicate via the same exact native bridge with dormant local policy", async () => {
    const before = actorCalls.length;
    const result = await repo.duplicate(oldId, "Chosen duplicate label");
    await verifyPublished(result, "Chosen duplicate label");
    expect(actorCalls).toHaveLength(before + 1);
    expect(JSON.parse(result.journal?.at(-1)?.detail ?? "{}")).toMatchObject({ operation: "duplicate", sourceBrainId: oldId });
    expect(await sourceWitness()).toEqual(original);
  }, 55_000);

  it("publishes a quiescent Connected Mini Fork with only the parent's current installed tool policy", async () => {
    await repo.toolPermissionStore.replaceIdentity(oldId, [
      { toolId: "agent.fork", label: "Fork tools", level: "ask", updatedAt: bornAt },
      { toolId: "plugin.fixture.action", label: "Fixture plugin", level: "off", updatedAt: bornAt },
    ]);
    const parentRequest = "fixture-existing-parent-only-request";
    const parent = await repo.toolPermissionStore.update(oldId, "mcp.fixture.echo", "Fixture MCP", "auto", [], { requestId: parentRequest });
    const before = actorCalls.length;
    nextMode = "managed";
    let fork: BrainDocument;
    try { fork = await repo.fork(oldId, "Issued local fork"); } finally { nextMode = "normal"; }
    await verifyPublished(fork, "Issued local fork", parent.records);
    expect(actorCalls).toHaveLength(before + 1);
    expect((await repo.list()).find(row => row.id === fork.id)).toMatchObject({ instanceKind: "fork", parentId: oldId });
    const db = new DatabaseSync(sqliteFilename(repo.toolPermissionStore.chatOutputReadPath()), { readOnly: true });
    try {
      expect(db.prepare("SELECT brain_id FROM permission_requests WHERE request_id=?").all(parentRequest)).toEqual([{ brain_id: oldId }]);
      expect(db.prepare("SELECT COUNT(*) AS count FROM permission_requests WHERE brain_id=?").get(fork.id)?.count).toBe(0);
    } finally { db.close(); }
    expect(await repo.toolPermissionStore.read(oldId, [])).toEqual(parent);
    expect(await repo.toolPermissionStore.read(fork.id, [])).toMatchObject({ revision: 1 });
    await requireColdLoad(fork);
  }, 75_000);

  it("publishes a managed Connected Mini Start using the selected saved child and the genuine controller's lineage", async () => {
    await repo.toolPermissionStore.replaceIdentity(oldId, [
      { toolId: "mcp.fixture.shared", label: "Shared", level: "full", updatedAt: bornAt },
      { toolId: "mcp.fixture.controller-only", label: "Controller only", level: "auto", updatedAt: bornAt },
    ]);
    nextMode = "managed";
    try {
      const selectedChild = await repo.fork(oldId, "Selected saved Start context"), storage = repo.brainDirectory(selectedChild.id);
      const selectedPolicy = await repo.toolPermissionStore.replaceIdentity(selectedChild.id, [
        { toolId: "mcp.fixture.shared", label: "Shared", level: "ask", updatedAt: bornAt },
      ]);
      const before = await readSavedMiniConnectedSource(storage, selectedChild.id), birth = await readSavedMiniConnectedBirthCheckpoint(storage, selectedChild.id);
      const count = actorCalls.length;
      const started = await repo.forkAgentContext(oldId, selectedChild.id, "Controller's Start sibling", {
        signal: new AbortController().signal, checkpoint: async () => undefined,
        checkDisk: (directory, bytes) => requireDiskWrite(directory, { operationWriteBytes: bytes }),
      });
      expect(actorCalls).toHaveLength(count + 1);
      expect(actorCalls.at(-1)).toMatchObject({ sourceBrainId: selectedChild.id, brainId: started.id,
        sourceCurrentRootSha256: before.selectedRootSha256, sourceOriginRootSha256: birth.metadataSha256 });
      const lineage = { rootId: oldId, parentId: oldId, generation: 1, parentIds: selectedChild.lineage.parentIds };
      expect(started.lineage).toEqual(lineage);
      const target = repo.brainDirectory(started.id);
      expect(JSON.parse(await readFile(join(target, "origin.json"), "utf8")).lineage).toEqual(lineage);
      expect((await readSavedMiniConnectedSource(target, started.id)).descriptor.regions).toEqual(before.descriptor.regions);
      expect((await readSavedMiniConnectedBirthCheckpoint(target, started.id)).connectedMini.architectureSha256).toBe(started.config.nativeArchitecture?.sha256);
      expect(await repo.toolPermissionStore.read(started.id, [])).toEqual(selectedPolicy);
      expect((await readSavedMiniConnectedSource(storage, selectedChild.id)).selectedRootSha256).toBe(before.selectedRootSha256);
      expect((await readSavedMiniConnectedBirthCheckpoint(storage, selectedChild.id)).metadataSha256).toBe(birth.metadataSha256);
      expect(await sourceWitness()).toEqual(original);
      await requireColdLoad(started);
    } finally { nextMode = "normal"; }
  }, 90_000);

  it("preserves only the private staged scope when the actor cannot prove stop, with no published target", async () => {
    const visible = await publishedIds(), before = actorCalls.length;
    nextMode = "retained";
    try { await expect(repo.duplicate(oldId)).rejects.toMatchObject({ name: "MiniConnectedRebindRetainedError" }); }
    finally { nextMode = "normal"; }
    expect(actorCalls).toHaveLength(before + 1);
    expect(await readFile(join(keepStage!, "rebound", "unfinished-owned-stage"), "utf8")).toBe("fixture late-stop witness");
    expect(await publishedIds()).toEqual(visible);
    expect(await sourceWitness()).toEqual(original);
  }, 55_000);

  it.each(["changed indexed media", "unindexed media"])("refuses %s without entering the private worker or publishing a target", async reason => {
    const visible = await publishedIds(), before = actorCalls.length;
    // Equal-size valid media is still not the committed artifact.
    const indexed = reason === "changed indexed media", path = join(source, "engine", indexed ? laterArtifact.row.relativePath : "artifacts/unindexed-output.wav");
    await writeFile(path, wav(1111), { flag: indexed ? "w" : "wx" });
    try { await expect(repo.duplicate(oldId)).rejects.toThrow(/artifact|media/i); }
    finally { if (indexed) await writeFile(path, laterArtifact.bytes); else await rm(path); }
    expect(actorCalls).toHaveLength(before); expect(await publishedIds()).toEqual(visible);
    expect(await sourceWitness()).toEqual(original);
  });

  it("transfers a private collision Recovery Point and restores the new owner's exact earlier state", async () => {
    // Two actual stock Roots, with a saved point in the earlier selection and
    // a later host row that must never be mistaken for part of that point.
    const currentRoot = await readFile(rootPath(source)), firstRoot = await readFile(rootPath(source, true));
    expect(hash(currentRoot)).not.toBe(hash(firstRoot));
    await initializeInstanceVoice(source, oldId, "merged-auto");
    await writeFile(rootPath(source), firstRoot);
    const point = await repo.snapshot(oldId, "Earlier exact owner state");
    const originalPoint = join(source, "snapshots", point.id);
    const pointWorkspace = hash(await readFile(join(originalPoint, "learning-workspace", "inventory.sqlite3")));
    await writeFile(rootPath(source), currentRoot);
    const host = await ConversationLedger.open(source, oldId);
    try { host.append([{ kind: "message", value: { id: "after-point", role: "human", content: "Later than the Recovery Point", createdAt: updatedAt } }]); }
    finally { host.close(); }
    const privateArchive = join(root, "collision-recovery.omni");
    await repo.exportBundle(oldId, privateArchive, "private-archive");
    const unchanged = await sourceWitness(), archiveSha256 = hash(await readFile(privateArchive)), calls = actorCalls.length;
    nextMode = "managed";
    let adopted: BrainDocument;
    try { adopted = await repo.importBundle(privateArchive); } finally { nextMode = "normal"; }
    const [liveCall, pointCall] = actorCalls.slice(calls);
    expect(actorCalls).toHaveLength(calls + 2);
    expect(liveCall).toMatchObject({ brainId: adopted.id, sourceCurrentRootSha256: hash(currentRoot) });
    expect(pointCall).toMatchObject({ brainId: adopted.id, sourceCurrentRootSha256: hash(firstRoot), sourceOriginRootSha256: hash(firstRoot) });
    expect(liveCall?.storageDirectory).not.toBe(pointCall?.storageDirectory);
    expect(await repo.listSnapshots(adopted.id)).toMatchObject([{ id: point.id, brainId: adopted.id, label: point.label, createdAt: point.createdAt }]);
    const target = repo.brainDirectory(adopted.id), pointBase = join(target, "snapshots", point.id);
    const pointOwner = join(pointBase, "mini-connected", adopted.id), installedBirth = await readFile(rootPath(target, true));
    const selectedPoint = await readSavedMiniConnectedSource(pointOwner, adopted.id);
    const pointOuter = JSON.parse(await readFile(`${pointBase}.json`, "utf8"));
    expect(pointOuter).toMatchObject({ id: adopted.id, originChecksum: adopted.originChecksum, config: { idleCognition: false },
      lineage: { parentId: oldId, generation: 1 } });
    expect(await readFile(join(pointBase, "learning-workspace", "blobs", `${pointWorkspace}.data`))).toEqual(
      await readFile(join(originalPoint, "learning-workspace", "inventory.sqlite3")));
    expect((await repo.conversationPage(adopted.id)).entries.some(row => row.message?.id === "after-point")).toBe(true);
    await repo.restoreSnapshot(adopted.id, point.id);
    expect(hash(await readFile(rootPath(target)))).toBe(selectedPoint.selectedRootSha256);
    expect(await readFile(rootPath(target, true))).toEqual(installedBirth);
    expect((await repo.conversationPage(adopted.id)).entries.some(row => row.message?.id === "after-point")).toBe(false);
    expect(await sourceWitness()).toEqual(unchanged);
    expect(hash(await readFile(privateArchive))).toBe(archiveSha256);
  }, 85_000);
});
