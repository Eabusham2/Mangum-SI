import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { createHash } from "node:crypto";
import { once } from "node:events";
import { copyFileSync, renameSync } from "node:fs";
import { mkdir, mkdtemp, readFile, realpath, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, expect, it } from "vitest";
import { canonicalBasicData } from "../src/main/basicNativeArchitecture";
import { BrainRepository } from "../src/main/brainRepository";
import { EngineSupervisor } from "../src/main/engineSupervisor";
import type { MiniConnectedLoadBoundWire, MiniConnectedLoadRequest } from "../src/main/miniConnectedLoadHandoff";
import { makeMiniNativeArchitecture } from "../src/main/miniNativeArchitecture";
import { publishMiniPrimaryKvLoadHandoff } from "../src/main/miniPrimaryKvLoadHandoff";
import { GIB, MIB, ResourcePlanner } from "../src/main/resourcePlanner";
import { runtimeRamAdmission } from "../src/main/runtimeRamAdmission";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { sqliteFilename } from "../src/main/sqliteFilename";
import { DEFAULT_CONFIG, type WorkingMemoryResourcePlan } from "../src/shared/types";

const brainId = "primary-mini-kv-owner", table = "mini_primary_kv_load_handoffs";
const digest = (value: string | Buffer) => createHash("sha256").update(value).digest("hex");
const cleanup: (() => Promise<unknown> | void)[] = [];
afterEach(async () => { for (const retire of cleanup.splice(0).reverse()) await retire(); });

function safeTensor(metadata: Record<string, string>, sizes: Record<string, number> = {}): Buffer {
  let offset = 0;
  const tensors = Object.fromEntries(Object.entries(sizes).map(([name, size]) => {
    const entry = { dtype: "U8", shape: [size], data_offsets: [offset, offset + size] };
    offset += size;
    return [name, entry];
  }));
  const json = JSON.stringify({ __metadata__: metadata, ...tensors });
  const header = Buffer.from(json.padEnd(Math.ceil(json.length / 8) * 8, " ")), prefix = Buffer.alloc(8);
  prefix.writeBigUInt64LE(BigInt(header.length));
  return Buffer.concat([prefix, header, Buffer.alloc(offset)]);
}

// A portable format-8 DATA fixture for the existing exact planner. No
// native model/Worker is started; tensor contents aren't execution fixtures.
async function fixture(selectedDrive = false) {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-main-primary-mini-kv-")));
  cleanup.push(() => rm(root, { recursive: true, force: true }));
  const repository = new BrainRepository(root), storageDirectory = repository.brainDirectory(brainId);
  const engine = join(storageDirectory, "engine"), folder = join(engine, "state"), rootFile = join(engine, "brain.json");
  await mkdir(join(folder, "blobs"), { recursive: true });
  const geometry = { dModel: 32, layers: 1, feedForward: 64, nHeads: 4, vsaDimensions: 64, routerNeurons: 24,
    modalityChannels: 8, imageSize: 8, audioSamples: 64, videoFrames: 2, workingMemoryItems: 128, workspaceLatents: 32,
    vocabSize: 261, maxSequenceLength: 2048, liquidSteps: 4, liquidMode: "cfc" };
  const architecture = makeMiniNativeArchitecture(geometry, "micro"), format = "omni-mini-application-checkpoint-1";
  const parts = { "forest.decoder.language_head.owner._mini_packed_weights": 34_392,
    "forest.decoder.language_head.owner._mini_fp32_masters": 366_720, memory_topology: 2 };
  const coreImage = safeTensor({ format: "omni-mini-native-host-1", plan: digest(canonicalBasicData(architecture.constructorPlan)),
    owners: JSON.stringify({ "decoder.language_head": [0, ["c".repeat(64), "d".repeat(64)]] }),
    controls: JSON.stringify({ memory_topology: "e".repeat(64) }) }, parts);
  const roleRecord = async (bytes: Buffer, tensorCount: number) => {
    const sha256 = digest(bytes), path = `blobs/${sha256}.safetensors`;
    await writeFile(join(folder, path), bytes);
    return { path, sha256, bytes: bytes.length, tensorCount };
  };
  const core = await roleRecord(coreImage, Object.keys(parts).length);
  const plasticity = await roleRecord(safeTensor({ format: "omni-mutable-state-blob", role: "plasticity", brain_id: brainId }), 0);
  const optimizer = await roleRecord(safeTensor({ format: "omni-mutable-state-blob", role: "optimizer", brain_id: brainId }), 0);
  const manifestBody = canonicalBasicData({ format: "omni-mutable-state", formatVersion: 1, brainId, createdAt: 1,
    roles: { core, plasticity, optimizer }, optimizerStructure: { type: "dict", items: [] }, replay: { count: 0 },
    metadata: { schemaVersion: 1, miniApplicationFormat: format, nativeArchitectureSha256: architecture.sha256,
      parameterChecksum: "1".repeat(64), trainingSteps: 2 }, activationState: [], safeTensorOnly: true,
    transactional: true }).replace('"createdAt":1', '"createdAt":1.0');
  const generation = digest(manifestBody), generationManifest = `generations/${generation}/manifest.json`;
  const manifest = `{"contentSha256":"${generation}",${manifestBody.slice(1)}`;
  await mkdir(join(folder, "generations", generation), { recursive: true });
  await writeFile(join(folder, generationManifest), manifest);
  const rootJson = { schema_version: 1, format: "omni-cortex-engine", release_format: "stable-1.0", brain_id: brainId,
    config: { native_architecture: architecture, hardware_tier: "micro", d_model: 32, idea_dim: 32, n_layers: 1, d_ff: 64,
      n_heads: 4, vsa_dim: 64, router_neurons: 24, modality_channels: 8, image_size: 8, audio_samples: 64, video_frames: 2,
      working_memory_slots: 128, max_seq_len: 2048, vocab_size: 261, liquid_steps: 4, liquid_mode: "cfc", seed: 7 },
    counters: { training_steps: 2 }, mutable_state: { format: "omni-mutable-state", formatVersion: 1,
      activeGeneration: generation, contentSha256: generation, generationManifest, generationManifestSha256: digest(manifest), replayCount: 0 },
    mini_application_checkpoint: { format, coreSha256: core.sha256, generationSha256: generation, nativeArchitectureSha256: architecture.sha256 },
    files: { core: `state/${core.path}`, substrate: `state/${core.path}`, plasticity: `state/${plasticity.path}` } };
  const raw = JSON.stringify(rootJson);
  await writeFile(rootFile, raw);
  const engineStat = await stat(engine, { bigint: true }), volumeId = String(engineStat.dev);
  const drive = join(root, "external-drive"), storageAllocation = { deviceId: `storage:${digest(drive).slice(0, 24)}`, enabled: true,
    mode: "manual" as const, percent: 37.5, autoIncrease: true };
  const planner = new ResourcePlanner(root, {
    readResources: async () => ({ totalMemoryBytes: 16 * GIB, availableMemoryBytes: 12 * GIB, diskTotalBytes: 256 * GIB, diskFreeBytes: 32 * GIB }),
    benchmark: async () => ({ measuredAt: new Date(0).toISOString(), sampleBytes: 4096, memoryBytesPerSecond: 10 * GIB,
      storageBytesPerSecond: 300 * MIB, cacheHit: true, volumeId }),
    deviceTopology: async () => ({ format: "omni-device-resource-topology", version: 1, measuredAt: new Date(0).toISOString(),
      platform: "fixture", architecture: "fixture", measurementRequested: false, neuralModelConstructed: false, devices: [], links: [], warnings: [] }),
    spillCapacity: async (_settings, _topology, scope) => {
      if (!selectedDrive || scope.brainId !== brainId) throw new Error("No configured test drive grant.");
      return { authorized: true, groups: [{ physicalGroup: "fixture:external", allocationUnitBytes: 4096, ceilingBytes: 8 * GIB,
        availableBytes: 8 * GIB, allocatedBytes: 0, pendingBytes: 0, unmaterializedPromiseBytes: 0, ownerBytes: 0, primaryVolume: false }],
        largestSharedPoolBytes: 0, sharedUsedBytes: 0, sharedPendingBytes: 0, ownerBytes: 0 };
    }
  });
  const options = { brainDirectory: storageDirectory, admissionScope: "existing-runtime" as const,
    config: { ...DEFAULT_CONFIG, architectureChoice: "mini" as const, nativeArchitecture: architecture, workingMemorySlots: 128,
      contextWindowTokens: 2048, storagePoolBytes: 64 * MIB, systemRamMode: "manual" as const, systemRamSharePercent: 30 } };
  const resident = await planner.plan({ brainId, mode: "auto" }, options);
  const tokens = resident.context.maximumTokens + 4096;
  const plan = await planner.planSavedMiniPrimaryKv({ brainId, mode: "extended", requestedContextTokens: String(tokens),
    deviceResources: { version: 1, allocations: selectedDrive ? [storageAllocation] : [], storageDirectories: selectedDrive ? [drive] : [],
      allowStorageSpill: true, autoIncreaseStorage: selectedDrive } }, options);
  expect(plan.allowed, plan.blockers.join(" ")).toBe(true);
  expect(plan.context.evidence.contextOffloadBudgetBytes).toBeGreaterThan(0);
  const registry = new SharedResourceRegistry(join(root, "installation", "resources.sqlite3"));
  cleanup.push(() => registry.close());
  registry.setRuntimeResidencyCollector(async () => ({ verified: true, sampledAtMs: Date.now(), familyResidentBytes: 0, ownerResidentBytes: {} }));

  function query<T>(read: (database: DatabaseSync) => T): T {
    const database = new DatabaseSync(sqliteFilename(registry.ledgerPath));
    try { return read(database); } finally { database.close(); }
  }
  function rows() {
    return query(database => database.prepare("SELECT 1 FROM sqlite_schema WHERE type='table' AND name=?").get(table)
      ? database.prepare(`SELECT * FROM ${table}`).all() : []);
  }
  const admission = runtimeRamAdmission(plan), pool = plan.resources.sharedStoragePoolBytes;
  const grant = (bytes = pool) => registry.admitRuntime(brainId, bytes, admission.maximumBytes, { mode: admission.mode,
    physicalCeilingBytes: plan.resources.safeRamPoolBytes, availableRamBytes: plan.resources.availableSafeRamBytes,
    minimumAdditionalBytes: admission.minimumBytes, minimumBudgetBytes: admission.minimumBytes, demandBytes: admission.demandBytes });

  const child = spawn(process.execPath, ["-e", "process.stdin.resume()"], { stdio: "pipe" });
  await once(child, "spawn");
  const supervisor = new EngineSupervisor({ appPath: root, sharedResourceLedgerPath: registry.ledgerPath,
    memoryOwnerMode: "brain-worker-family", memoryOwnerBrainId: brainId, memoryOwnerSession: registry.inventorySession });
  type Pending = { child: ChildProcessWithoutNullStreams; method: string; brainId: string; cleanup(): void; resolve(value: unknown): void };
  const transport = supervisor as unknown as { child: ChildProcessWithoutNullStreams; pending: Map<string, Pending>;
    rawRequest(method: string, params: Record<string, unknown>, timeout: number): Promise<unknown> };
  transport.child = child;
  const replies: Promise<unknown>[] = [];
  cleanup.push(async () => {
    for (const [id, pending] of transport.pending) { transport.pending.delete(id); pending.cleanup(); pending.resolve(null); }
    await Promise.all(replies);
    if (child.exitCode === null && child.signalCode === null) {
      const exited = once(child, "close"); child.stdin.end(); await exited;
    }
  });
  const workerPid = child.pid!;
  let collectionSequence = 0;
  function register() {
    registry.publishOwnerProcessInventory({ rootPid: process.pid, rootBirthToken: "darwin:1:0", sampledAtMs: Date.now(),
      collectionSequence: ++collectionSequence, owners: [{ brainId, processes: [{ pid: workerPid, birthToken: "darwin:2:0" }] }] });
  }
  function wire(directory = storageDirectory): MiniConnectedLoadBoundWire {
    const prior = new Set(transport.pending.keys());
    replies.push(transport.rawRequest("load", { brainId, storagePath: directory }, 0));
    const [requestId, pending] = [...transport.pending].find(([id]) => !prior.has(id))!;
    return { supervisor, workerPid, request: Object.freeze({ brainId, storageDirectory: directory, requestId }),
      requireCurrentBoundWire(pid: number, request: MiniConnectedLoadRequest) {
        if (pid !== child.pid || child.exitCode !== null || transport.child !== child || transport.pending.get(requestId) !== pending ||
            pending.child !== child || pending.method !== "load" || pending.brainId !== request.brainId ||
            request.requestId !== requestId || request.storageDirectory !== directory) throw new Error("Original bound worker wire was lost.");
      } };
  }
  return { storageDirectory, rootFile, rootJson, raw, architecture, engineStat, tokens, plan, registry, grant, register, pool, rows, query, wire,
    publish: (value: MiniConnectedLoadBoundWire, selected: WorkingMemoryResourcePlan = plan) =>
      publishMiniPrimaryKvLoadHandoff(repository, registry, planner, selected, value) };
}

it("issues one exact CPU Load row from the original Main review and only retires that row", async () => {
  const f = await fixture(), selection = await f.grant(); f.register();
  const bound = f.wire(), second = f.wire();
  const fields = { format: "omni-main-mini-primary-kv-load-handoff", version: 1, ...bound.request,
    filesystemDeviceId: String(f.engineStat.dev), engineDirectoryInode: String(f.engineStat.ino), selectedRootSha256: digest(f.raw),
    nativeArchitectureSha256: f.architecture.sha256, contextTokens: f.tokens, coldPageBudgetBytes: f.plan.diskSpace.maximumWorkingMemorySpillBytes,
    primaryStoragePoolBytes: f.pool, mainPid: process.pid, mainSession: f.registry.inventorySession, ramEpoch: selection.epoch,
    ramBudgetBytes: selection.selectedBytes };
  const retire = await f.publish(bound);
  expect(f.rows().map(({ descriptor_json, ...row }) => ({ ...row, descriptor: JSON.parse(String(descriptor_json)) }))).toEqual([{
    owner: brainId, main_pid: process.pid, main_session: f.registry.inventorySession, request_id: bound.request.requestId,
    ram_epoch: selection.epoch, worker_pid: bound.workerPid, descriptor: fields,
  }]);
  await expect(f.publish(second)).rejects.toThrow(/in use/i);
  f.query(database => database.prepare(`DELETE FROM ${table} WHERE request_id=?`).run(bound.request.requestId)); // Native consumed the first row.
  await expect(f.publish(bound)).rejects.toThrow(/already published/i);
  const retireSecond = await f.publish(second);
  retire(); retire();
  expect(f.rows()).toMatchObject([{ request_id: second.request.requestId }]);
  retireSecond();
  expect(f.rows()).toEqual([]);
  expect(f.registry.activeRuntimeEpoch(brainId)).toBe(selection.epoch);
  expect(await readFile(f.rootFile, "utf8")).toBe(f.raw);
});

it("seals a configured drive separately in the original CPU Load handoff", async () => {
  const f = await fixture(true), selection = await f.grant(); f.register();
  const bound = f.wire(), retire = await f.publish(bound);
  const payload = JSON.parse(String(f.rows()[0]?.descriptor_json));
  expect(payload).toMatchObject({ brainId, ramEpoch: selection.epoch, coldPageBudgetBytes: f.plan.context.evidence.contextOffloadBudgetBytes,
    selectedStoragePolicySha256: expect.stringMatching(/^[a-f0-9]{64}$/) });
  expect(f.plan.diskSpace.maximumWorkingMemorySpillBytes).toBe(0);
  expect(payload.storageDirectories).toBeUndefined(); // The grant names policy, not independent path authority.
  retire();
  expect(f.rows()).toEqual([]);
});

it("does not authorize copied renderer data, another PID, or another repository path", async () => {
  const f = await fixture(); await f.grant(); f.register();
  const bound = f.wire();
  await expect(f.publish(bound, JSON.parse(JSON.stringify(f.plan)))).rejects.toThrow(/original Main review/i);
  const augmented = { ...bound.request, config: { contextOffloadBudgetBytes: f.plan.diskSpace.maximumWorkingMemorySpillBytes } };
  await expect(f.publish({ ...bound, request: augmented })).rejects.toThrow(/exact bound Load request/i);
  await expect(f.publish({ ...bound, workerPid: process.pid })).rejects.toThrow(/original.*worker/i);
  await expect(f.publish(f.wire(join(f.storageDirectory, "other", brainId)))).rejects.toThrow(/repository.*owner/i);
  expect(f.rows()).toEqual([]);
});

it("does not issue a Load to a CPU owner with an accelerator declaration or a mismatched Primary pool", async () => {
  const f = await fixture(), short = await f.grant(f.pool - 4096); f.register();
  const bound = f.wire();
  await expect(f.publish(bound)).rejects.toThrow(/exact.*primary.*pool/i);
  const selected = await f.grant();
  expect(selected.epoch).not.toBe(short.epoch);
  f.registry.declareActiveRuntimeDevices(selected, [{ deviceId: "gpu:0", executionDevice: "cuda:0", memoryGroupId: "gpu:0",
    ceilingBytes: 4096, sharedWithRam: false }]);
  await expect(f.publish(bound)).rejects.toThrow(/CPU.only/i);
  expect(f.rows()).toEqual([]);
});

it("rechecks the saved Root and rejects RAM epoch drift during its review", async () => {
  const f = await fixture(); await f.grant(); f.register();
  const bound = f.wire();
  await writeFile(f.rootFile, JSON.stringify({ ...f.rootJson, name: "another selected Root" }));
  await expect(f.publish(bound)).rejects.toThrow(/root.*changed/i);
  await writeFile(f.rootFile, f.raw);
  let checks = 0;
  await expect(f.publish({ ...bound, requireCurrentBoundWire(pid, request) {
    bound.requireCurrentBoundWire(pid, request);
    if (++checks === 2) f.query(database => database.prepare("UPDATE active_runtime_ram SET epoch=epoch+1 WHERE owner=?").run(brainId));
  } })).rejects.toThrow(/grant changed/i);
  expect(f.rows()).toEqual([]);
});

it("does not create a handoff in a byte-identical but substituted installation ledger", async () => {
  const f = await fixture(); await f.grant(); f.register();
  const bound = f.wire(), path = f.registry.ledgerPath, original = `${path}.original`, raw = await readFile(path);
  let checks = 0;
  await expect(f.publish({ ...bound, requireCurrentBoundWire(pid, request) {
    bound.requireCurrentBoundWire(pid, request);
    if (++checks === 2) {
      renameSync(path, original);
      copyFileSync(original, path);
    }
  } })).rejects.toThrow(/installation ledger changed/i);
  expect(await readFile(path)).toEqual(raw);
  expect(await readFile(original)).toEqual(raw);
});
