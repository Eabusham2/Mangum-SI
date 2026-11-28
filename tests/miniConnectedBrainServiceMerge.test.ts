import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readFileSync, readdirSync, statSync } from "node:fs";
import { mkdir, mkdtemp, readFile, readdir, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, dirname, join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { promisify } from "node:util";
import { expect, it, vi } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { BrainService } from "../src/main/brainService";
import type { EngineActivityTransition, EngineEvent } from "../src/main/engineSupervisor";
import { EngineSupervisorPool } from "../src/main/engineSupervisorPool";
import { FullBrainMergeCoordinator } from "../src/main/fullBrainMerge";
import { sealFullMergeParent } from "../src/main/fullMergeHost";
import { managedMemoryInventoryLaunch, readManagedMemoryInventory } from "../src/main/managedMemoryInventory";
import { McpClientService } from "../src/main/mcpClient";
import { makeMiniNativeArchitecture } from "../src/main/miniNativeArchitecture";
import { MIB, ResourcePlanner } from "../src/main/resourcePlanner";
import { createRuntimeResidencyCollector } from "../src/main/runtimeResidencyCollector";
import { SecureSecretStore } from "../src/main/secureSecretStore";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { DEFAULT_CONFIG, type BrainDocument } from "../src/shared/types";

const python = process.env.OMNI_MINI_RCC_PYTHON;
const digest = (value: Uint8Array) => createHash("sha256").update(value).digest("hex");
const fixtureMiniDescriptor = (second: boolean) => makeMiniNativeArchitecture({ dModel: second ? 48 : 32, layers: 1,
  feedForward: second ? 96 : 64, nHeads: 4, vsaDimensions: 64, routerNeurons: 24, modalityChannels: 8,
  imageSize: second ? 12 : 8, audioSamples: 64, videoFrames: 2, workingMemoryItems: 128, workspaceLatents: 32,
  vocabSize: 261, maxSequenceLength: 256, liquidSteps: 4, liquidMode: "cfc" }, "micro", second ? 14 : 13);

it("preserves exact named Mini catalog indexes while still backing up mutable SQLite", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "mini-merge-catalog-index-")));
  const liveWalOwners: DatabaseSync[] = [];
  try {
    const repository = new BrainRepository(root), nativeArchitecture = fixtureMiniDescriptor(false), name = "Mini catalog test";
    const config = { ...DEFAULT_CONFIG, name, architectureChoice: "mini" as const, idleCognition: false,
      workingMemorySlots: 128, contextWindowTokens: 256 };
    const parents = new Map<string, { brain: BrainDocument; directory: string; engine: string; original: Buffer; index: string }>();
    const standaloneRoles = ["state/replay.sqlite3", "state/working-memory.sqlite3"];
    const untouchedWal = new Map<string, Buffer>();
    const closedWal = new Map<string, Buffer>();
    for (const side of ["left", "right"]) {
      const brain = await repository.create({ ...config, name: `${name} ${side}`, nativeArchitecture });
      const directory = repository.brainDirectory(brain.id), engine = join(directory, "engine");
      await mkdir(engine);
      const mutable = join(engine, "conversation.sqlite3");
      const db = new DatabaseSync(mutable);
      try { db.exec("PRAGMA journal_mode=DELETE; CREATE TABLE records (id TEXT); INSERT INTO records VALUES ('exact-row');"); }
      finally { db.close(); }
      await mkdir(join(engine, "state"));
      for (const relative of [...standaloneRoles, "events.sqlite3"]) {
        const path = join(engine, relative), source = new DatabaseSync(path);
        liveWalOwners.push(source);
        source.exec("PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=0; CREATE TABLE items(body TEXT); INSERT INTO items VALUES ('retained-WAL-row');");
        untouchedWal.set(path, await readFile(`${path}-wal`));
      }
      const quiet = join(engine, "closed-wal.sqlite3"), quietDb = new DatabaseSync(quiet);
      try { quietDb.exec("PRAGMA journal_mode=WAL; CREATE TABLE quiet(body TEXT); INSERT INTO quiet VALUES ('cold');"); }
      finally { quietDb.close(); }
      for (const path of [quiet, join(directory, "voice", "workspace.sqlite3")]) {
        expect(existsSync(`${path}-wal`) || existsSync(`${path}-shm`)).toBe(false);
        closedWal.set(path, await readFile(path));
      }
      // Model the actual Python-vs-Node writer header difference with a prior
      // valid SQLite version on this disposable image, independent of host binaries.
      const original = await readFile(mutable); original.writeUInt32BE(3_038_000, 96);
      await writeFile(mutable, original);
      const index = `whole-brain-catalog/index/${digest(original)}.sqlite3`;
      const selected = { path: index, sha256: digest(original), bytes: original.byteLength };
      const metadata = JSON.stringify({ brain_id: brain.id, config: { native_architecture: nativeArchitecture, hardware_tier: "micro", d_model: 32, d_ff: 64 },
        whole_brain_catalog: { index: selected } });
      for (const nativeRoot of [engine, join(engine, "origin")]) {
        await mkdir(dirname(join(nativeRoot, index)), { recursive: true });
        await writeFile(join(nativeRoot, index), original);
        await writeFile(join(nativeRoot, "brain.json"), metadata);
      }
      parents.set(brain.id, { brain, directory, engine, original, index } as const);
    }
    const observed: Array<{ staged: string; indexes: Buffer[]; mutable: Buffer; original: Buffer }> = [];
    const stop = new Error("Catalog snapshot only; no neural runtime in this focused case.");
    const sealParent = (id: string, signal?: AbortSignal) => {
      const { directory, brain } = parents.get(id)!;
      return sealFullMergeParent(directory, brain, signal);
    };
    const coordinator = new FullBrainMergeCoordinator(root, { withParentsFrozen: async (_ids, action) => action(),
      sealParent, validateSettings: async () => {}, reserve: async () => {}, verify: async () => { throw new Error("Unexpected verify"); },
      assemble: async input => {
        for (const id of parents.keys()) {
          const staged = join(await input.materializeParent(id), "engine"), { index, original } = parents.get(id)!;
          observed.push({ staged, indexes: await Promise.all([readFile(join(staged, index)), readFile(join(staged, "origin", index))]),
            mutable: await readFile(join(staged, "conversation.sqlite3")), original });
        }
        throw stop;
      } });
    await expect(coordinator.start({ operationId: "catalog-index-fixture", parentIds: [...parents.keys()], hardwareTier: "micro", name, config })).rejects.toBe(stop);
    expect(observed).toHaveLength(2);
    for (const row of observed) {
      expect(row.indexes.map(digest)).toEqual([digest(row.original), digest(row.original)]);
      expect(digest(row.mutable)).not.toBe(digest(row.original));
      for (const relative of standaloneRoles) {
        const path = join(row.staged, relative);
        expect([...((await readFile(path)).subarray(18, 20))]).toEqual([1, 1]);
        const reader = new DatabaseSync(path, { readOnly: true });
        try { expect(reader.prepare("SELECT body FROM items").get()?.body).toBe("retained-WAL-row"); }
        finally { reader.close(); }
        expect((await readdir(dirname(path))).some(name => /-(?:wal|shm|journal)$/.test(name))).toBe(false);
      }
      expect([...((await readFile(join(row.staged, "events.sqlite3"))).subarray(18, 20))]).toEqual([2, 2]);
    }
    for (const [path, bytes] of untouchedWal) expect(await readFile(`${path}-wal`)).toEqual(bytes);
    for (const [path, bytes] of closedWal) {
      expect(await readFile(path)).toEqual(bytes);
      expect(["-wal", "-shm", "-journal"].filter(suffix => existsSync(path + suffix))).toEqual([]);
    }
    const [id, { engine, index, original }] = parents.entries().next().value!;
    const source = join(engine, index);
    await writeFile(`${source}-shm`, Buffer.alloc(0), { flag: "wx" });
    await expect(sealParent(id)).rejects.toThrow(/index.*sidecar/i);
    await rm(`${source}-shm`);
    const changed = Buffer.from(original); changed.writeUInt32BE(3_039_000, 96);
    await writeFile(source, changed);
    await expect(sealParent(id)).rejects.toThrow(/index.*checksum/i);
  } finally {
    for (const db of liveWalOwners) db.close();
    await rm(root, { recursive: true, force: true });
  }
}, 30_000);

async function savedTree(directory: string, prefix = ""): Promise<Array<readonly [string, string]>> {
  const entries: Array<readonly [string, string]> = [];
  for (const row of (await readdir(directory, { withFileTypes: true })).sort((a, b) => a.name.localeCompare(b.name))) {
    const path = join(directory, row.name), relative = `${prefix}${row.name}`;
    if (row.isDirectory()) entries.push([`${relative}/`, ""], ...await savedTree(path, `${relative}/`));
    else if (row.isFile()) entries.push([relative, digest(await readFile(path))]);
    else throw new Error("The disposable parent fixture unexpectedly contains non-regular files.");
  }
  return entries;
}

it.skipIf(!python)("publishes only the verified native format-9 merge of two saved Mini parents, including Extended", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "mini-connected-desktop-merge-")));
  const traceEnabled = process.env.OMNI_MINI_DESKTOP_MERGE_TRACE === "1", started = performance.now();
  const trace = (message: string) => {
    if (traceEnabled) console.info(`[Mini merge ${((performance.now() - started) / 1_000).toFixed(2)}s] ${message}`);
  };
  trace(`fixture ${root} (Node ${process.versions.node}, SQLite ${process.versions.sqlite ?? "unknown"})`);
  const privateMain = join(root, ".private-main");
  const registry = new SharedResourceRegistry(join(privateMain, "quotas.sqlite3"));
  let pool: EngineSupervisorPool | undefined, mcp: McpClientService | undefined;
  let preserveFailure = false;
  try {
    for (const name of ["OMNI_SHARED_RESOURCE_LEDGER", "OMNI_MEMORY_OWNER_SCOPE", "OMNI_MEMORY_BRAIN_OWNER_ID",
      "OMNI_MEMORY_BRAIN_WORKER_PID", "OMNI_MEMORY_OWNER_SESSION", "OMNI_MEMORY_OWNER_PID", "OMNI_ACCELERATOR_SDK_BACKEND",
      "OMNI_TORCH_ACCELERATOR_BACKEND", "OMNI_PACKAGED_ENGINE_REQUIRED"]) vi.stubEnv(name, undefined);
    vi.stubEnv("OMNI_HOME", root);
    vi.stubEnv("OMNI_UNLEARNING_SOURCE_FENCE_ROOT", join(privateMain, "source-fences"));
    const appPath = process.cwd(), dependencies = (process.env.PYTHONPATH ?? "").split(delimiter).filter(Boolean).map(path => resolve(path));
    vi.stubEnv("PYTHONPATH", [appPath, join(appPath, "engine"), ...dependencies].join(delimiter));
    vi.stubEnv("OMP_NUM_THREADS", "1"); vi.stubEnv("OPENBLAS_NUM_THREADS", "1");

    const repository = new BrainRepository(root);
    const common = { ...DEFAULT_CONFIG, architectureChoice: "mini" as const, idleCognition: false, onlineLearning: false,
      contextWindowTokens: 256, workingMemoryMode: "auto" as const, extendedWorkingMemory: false,
      memoryOffloadBytes: 0, contextOffloadBudgetBytes: 0, storagePoolMode: "auto" as const };
    const parents = [];
    for (const [index, name] of ["Left native Mini", "Right native Mini"].entries()) {
      const nativeArchitecture = fixtureMiniDescriptor(index === 1);
      const brain = await repository.create({ ...common, name, nativeArchitecture,
        ...(index === 0 ? { workingMemoryMode: "extended" as const, extendedWorkingMemory: true } : {}),
        storagePoolBytes: 64 * MIB, workingMemorySlots: 128, memoryResidentItems: 128 });
      parents.push({ brain, nativeArchitecture, directory: repository.brainDirectory(brain.id) });
    }
    await promisify(execFile)(python!, ["-B", "tests/fixtures/miniConnectedDesktopMergeParents.py", ...parents.map(parent => parent.directory)], {
      timeout: 70_000, env: { ...process.env, OMNI_SHARED_RESOURCE_LEDGER: join(privateMain, "disposable-builder-quota.sqlite3") }
    });
    for (const { brain } of parents) {
      brain.messages = [{ id: `${brain.id}-experience`, role: "human", content: `${brain.name} preserved experience`, createdAt: brain.createdAt }];
      await repository.save(brain, false);
      expect(await repository.get(brain.id)).toMatchObject({ id: brain.id, readiness: { state: "ready" },
        config: { architectureChoice: "mini", nativeArchitecture: { formatVersion: 8 } } });
      registry.observeSaved(brain.id, brain.config.storagePoolBytes);
    }
    const originals = new Map(await Promise.all(parents.map(async ({ brain, directory, nativeArchitecture }) => [brain.id, {
      tree: await savedTree(directory), nativeArchitecture, root: await readFile(join(directory, "engine", "brain.json"))
    }] as const)));
    expect(JSON.parse(originals.get(parents[0]!.brain.id)!.root.toString("utf8")).config).toMatchObject({
      working_memory_mode: "extended", extended_working_memory: true, memory_offload_bytes: 0,
    });
    const parentIds = [...originals.keys()].sort();
    trace("both saved parents ready");

    const engine = pool = new EngineSupervisorPool({ appPath, workerPath: join(appPath, "engine", "worker.py"), pythonCommand: python,
      memoryOwnerSession: registry.inventorySession, sharedResourceLedgerPath: registry.ledgerPath, readAccelerationEnabled: async () => false });
    const launch = managedMemoryInventoryLaunch({ appPath, pythonCommand: python });
    let revision = 0;
    engine.on("worker-started", () => revision++);
    engine.on("worker-closed", () => revision++);
    const collect = createRuntimeResidencyCollector({ owners: () => engine.ownedBrainIds().map(brainId => ({ brainId, processIds: engine.ownedManagedProcessIds(brainId) })),
      familyProcessIds: () => [process.pid, ...engine.managedProcessIds], revision: () => revision,
      read: ids => readManagedMemoryInventory(launch, ids), publishOwnerProcessInventory: inventory => registry.publishOwnerProcessInventory(inventory) });
    registry.setRuntimeResidencyCollector(() => registry.withProcessInventoryMeasurement(collect, engine.ownedBrainIds()));
    const service = new BrainService(repository, engine, new ResourcePlanner(root), undefined, registry, async () => false);
    const unavailable = () => { throw new Error("No credential backend or external access exists in this fixture."); };
    const secrets = new SecureSecretStore(join(privateMain, "secrets.json"), { available: () => false, encrypt: unavailable, decrypt: unavailable });
    const access = mcp = new McpClientService(join(privateMain, "mcp.json"), secrets, service, async () => unavailable());
    await access.initialize();
    service.configureFullMergeAccess(id => access.initializeMergedIdentity(id));

    const operationId = "actual-mini-merge", name = "Native Mini pair";
    const nativePhases: string[] = [];
    const boundaries: Array<{ method: string; state: string; id: string; published: boolean; stageSha256?: string }> = [];
    let lastProgress = "";
    service.onFullMerge(progress => {
      const message = `${progress.state} ${progress.filesCopied}/${progress.filesDiscovered}`;
      if (message === lastProgress || progress.state === "copying" && progress.filesCopied % 12 && progress.filesCopied !== progress.filesDiscovered) return;
      lastProgress = message;
      trace(message);
    });
    engine.on("diagnostic", message => trace(`Worker diagnostic: ${String(message)}`));
    engine.on("event", (event: EngineEvent) => {
      if (event.type !== "full-merge-progress" || event.streamId !== operationId) return;
      const phase = (event.data as { phase?: unknown } | undefined)?.phase;
      if (typeof phase === "string") { nativePhases.push(phase); trace(`native ${phase}`); }
    });
    engine.on("activity", (event: EngineActivityTransition) => {
      if (event.method === "full_merge_assemble" || event.method === "full_merge_verify") trace(`${event.method} ${event.state}`);
      if (!["full_merge_assemble", "full_merge_verify"].includes(event.method) || !event.brainId ||
          !["running", "complete"].includes(event.state)) return;
      const id = event.brainId, stage = join(root, ".full-merges", operationId, "target", id, "engine", "brain.json");
      boundaries.push({ method: event.method, state: event.state, id, published: existsSync(repository.brainDirectory(id)),
        stageSha256: existsSync(stage) ? digest(readFileSync(stage)) : undefined });
      if (traceEnabled && event.method === "full_merge_assemble") for (const parent of parentIds) {
        const state = join(dirname(dirname(stage)), "merge", "parents", parent, "engine", "state");
        if (existsSync(state)) trace(`frozen ${parent}/state ctimeNs=${statSync(state, { bigint: true }).ctimeNs} sidecars=${
          readdirSync(state).filter(path => /-(?:wal|shm|journal)$/.test(path)).sort().join(",") || "none"}`);
      }
    });
    const result = await service.startFullMerge({ operationId, hardwareTier: "micro", parentIds: parentIds.slice().reverse(), name,
      config: repository.prepareConfig({ ...common, name, storagePoolBytes: 256 * MIB, workingMemorySlots: 256, memoryResidentItems: 256 }),
      accessPolicy: { credentials: "none", mcp: "disabled", toolPermissions: [] } });

    expect(result).toMatchObject({ operationId, state: "complete", parents: parentIds.map(brainId => ({ brainId })) });
    const id = result.targetBrainId, destination = repository.brainDirectory(id);
    expect(parentIds).not.toContain(id);
    // The merge itself must preserve both originals. A separate library.list()
    // can legitimately hydrate host ledgers for old library documents.
    for (const { brain, directory } of parents) expect(await savedTree(directory)).toEqual(originals.get(brain.id)!.tree);
    const selectedRoot = await readFile(join(destination, "engine", "brain.json"));
    expect(await readFile(join(destination, "engine", "mini-connected-origin.json"))).toEqual(selectedRoot);
    for (const ledger of ["conversation", "activity"])
      expect((await readFile(join(destination, "mini-connected-origin-host", ledger, "ledger.sqlite3"))).subarray(0, 16).toString()).toBe("SQLite format 3\0");
    const rootSha256 = digest(selectedRoot);
    expect(boundaries).toEqual([
      { method: "full_merge_assemble", state: "running", id, published: false, stageSha256: undefined },
      { method: "full_merge_assemble", state: "complete", id, published: false, stageSha256: rootSha256 },
      { method: "full_merge_verify", state: "running", id, published: false, stageSha256: rootSha256 },
      { method: "full_merge_verify", state: "complete", id, published: false, stageSha256: rootSha256 }
    ]);
    expect(nativePhases).toEqual(expect.arrayContaining(["retaining", "linking", "history-staged", "assembled"]));
    expect(JSON.parse(selectedRoot.toString("utf8"))).toMatchObject({ format: "omni-mini-connected-engine", formatVersion: 1, brain_id: id });
    expect(JSON.parse(await readFile(join(destination, "full-merge.json"), "utf8"))).toMatchObject({ operationId, targetBrainId: id, verified: true });
    const source = await repository.readMiniConnectedSource(id);
    const published = await repository.get(id);
    expect(source).toMatchObject({ selectedRootSha256: rootSha256, workingMemorySlots: 256, contextWindowTokens: 256,
      descriptor: { formatVersion: 9, graphId: id, shape: { regions: 2, dModel: 80 } } });
    expect(published).toMatchObject({ id, readiness: { state: "ready" }, config: { architectureChoice: "mini", nativeArchitecture: source.descriptor,
      workingMemoryMode: "auto", extendedWorkingMemory: false },
      provenance: { originKind: "merged-native", merge: { parentIds, descriptorSha256: source.descriptor.sha256, initialCurriculumRerun: false } } });
    expect((await repository.list()).find(brain => brain.id === id)).toMatchObject({ id, name, architectureChoice: "mini" });
    const conversation = await repository.conversationPage(id);
    expect(conversation.entries.flatMap(row => row.message?.role === "human" ? [row.message.content] : []).sort())
      .toEqual(parents.map(({ brain }) => `${brain.name} preserved experience`).sort());
    expect(await access.registry(id)).toMatchObject({ instanceEnabled: false });
    expect(source.descriptor.regions).toHaveLength(2);
    for (const [index, region] of source.descriptor.regions.entries()) {
      const original = originals.get(parentIds[index]!)!;
      expect(region).toMatchObject({ sourceId: parentIds[index], sourceFormatVersion: 8,
        nativeArchitectureSha256: original.nativeArchitecture.sha256, rootSha256: digest(original.root) });
      expect(await readFile(join(destination, "engine", "mini-connected-sources", region.path, "brain.json"))).toEqual(original.root);
    }
  } catch (error) {
    if (error instanceof Error && error.cause !== undefined) trace(`failure witness ${JSON.stringify(error.cause)}`);
    if (process.env.OMNI_MINI_DESKTOP_MERGE_KEEP_FAILURE === "1") { preserveFailure = true; trace(`retaining failed disposable fixture ${root}`); }
    throw error;
  } finally {
    try { await pool?.stop(); }
    finally { mcp?.dispose(); registry.close(); vi.unstubAllEnvs(); if (!preserveFailure) await rm(root, { recursive: true, force: true }); }
  }
}, 180_000);
