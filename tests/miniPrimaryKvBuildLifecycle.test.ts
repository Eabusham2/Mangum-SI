/** Main Build lifecycle with real repository/RCC/registry and inert RPCs.
 * Saved bytes are a small DATA inspector fixture, not a neural model. */
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, realpath, rename, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import { canonicalBasicData } from "../src/main/basicNativeArchitecture";
import { BrainRepository } from "../src/main/brainRepository";
import { BrainService, RuntimeJobManager } from "../src/main/brainService";
import { BuildInitializationCoordinator } from "../src/main/buildInitializationCoordinator";
import { BuildInitializationPlanStore } from "../src/main/buildInitializationPlan";
import { BuildResourceSelectionStore } from "../src/main/buildResourceSelections";
import { EngineSupervisor } from "../src/main/engineSupervisor";
import { GIB, MIB, ResourcePlanner } from "../src/main/resourcePlanner";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { DEFAULT_CONFIG, type BrainConfig, type CreateBrainRequest } from "../src/shared/types";

const sha = (raw: Buffer | string) => createHash("sha256").update(raw).digest("hex");
const requested: CreateBrainRequest = { personalized: false, hardwareTier: "micro", config: { ...DEFAULT_CONFIG,
  name: "Owned Mini extension fixture", architectureChoice: "mini", workingMemoryMode: "extended", extendedWorkingMemory: true,
  systemRamMode: "manual", systemRamSharePercent: 30, deviceResources: { version: 1, allocations: [], storageDirectories: [],
    allowStorageSpill: true, autoIncreaseStorage: false } }, workingMemory: { mode: "extended" } };

class BuildWire extends EngineSupervisor {
  readonly calls: { method: string; params: Record<string, unknown> }[] = [];
  create?: (input: Record<string, unknown>) => Promise<void>;
  stopOwned?: (brainId: string) => Promise<void>;
  resident?: { brainId: string; pid: number };
  override get independentBrainWorkers() { return true; }
  override pidForBrain(brainId: string) { return this.resident?.brainId === brainId ? this.resident.pid : undefined; }
  override ownedManagedProcessIds(brainId: string) { const pid = this.pidForBrain(brainId); return pid === undefined ? [] : [pid]; }
  override async stopBrain(brainId: string) {
    const pid = this.pidForBrain(brainId);
    await this.stopOwned?.(brainId);
    if (pid !== undefined) { this.resident = undefined; this.emit("worker-closed", { brainId, pid }); }
  }
  override async request<T>(method: string, params: Record<string, unknown>): Promise<T> {
    this.calls.push({ method, params });
    if (method !== "create") throw new Error(`Unexpected fixture transport: ${method}`);
    const brainId = String(params.brainId);
    await this.create?.(params);
    if (!this.resident) {
      this.resident = { brainId, pid: process.pid + 20000 };
      this.emit("worker-started", this.resident);
    }
    return { brainId } as T;
  }
  override async requestStream<T>(method: string, params: Record<string, unknown>): Promise<T> {
    return this.request(method, params);
  }
}

const cleanup: (() => Promise<void> | void)[] = [];
afterEach(async () => { for (const close of cleanup.splice(0).reverse()) await close(); });

async function fixture() {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-primary-mini-build-main-")));
  cleanup.push(() => rm(root, { recursive: true, force: true }));
  const volumeId = String((await stat(root, { bigint: true })).dev);
  const repository = new BrainRepository(join(root, "brains"));
  const planner = new ResourcePlanner(repository.root, {
    readResources: async () => ({ totalMemoryBytes: 16 * GIB, availableMemoryBytes: 14 * GIB, diskTotalBytes: 256 * GIB, diskFreeBytes: 24 * GIB }),
    benchmark: async () => ({ measuredAt: new Date(0).toISOString(), sampleBytes: 4 * MIB, memoryBytesPerSecond: 12 * GIB,
      storageBytesPerSecond: 768 * MIB, cacheHit: true, volumeId }),
  });
  const registry = new SharedResourceRegistry(join(root, "resources.sqlite3"));
  cleanup.push(() => registry.close());
  registry.setRuntimeResidencyCollector(async () => ({ verified: true, sampledAtMs: Date.now(), familyResidentBytes: 0, ownerResidentBytes: {} }));
  const engine = new BuildWire({ appPath: root }), service = new BrainService(repository, engine, planner, undefined, registry);
  const jobs = new RuntimeJobManager(service, engine), plans = new BuildInitializationPlanStore(repository);
  const coordinator = new BuildInitializationCoordinator(repository, service, jobs, new BuildResourceSelectionStore(join(root, "build-selections.json")), plans);
  const draft = await planner.plan({ architectureChoice: "mini", mode: "extended", hardwareTier: "micro",
    deviceResources: requested.config.deviceResources, systemRamMode: "manual", systemRamSharePercent: 30 }, { enforceContextFloor: true });
  expect(draft.allowed, draft.blockers.join(" ")).toBe(true);
  expect(draft.context.selectedTokens).toBeGreaterThanOrEqual(draft.context.floorTokens);
  expect(planner.requireMiniTrainingSpillPlan(draft)).toBeDefined();
  expect(draft.offload.modelOffloadScratchBytes).toBeGreaterThan(0);
  return { repository, planner, registry, engine, service, plans, coordinator, draft };
}

function expectedSavedDraft(f: Awaited<ReturnType<typeof fixture>>) {
  return { nativeArchitecture: f.draft.nativeArchitecture, workingMemorySlots: f.draft.selectedItems,
    contextWindowTokens: f.draft.context.selectedTokens, workingMemoryMode: "extended", extendedWorkingMemory: true,
    storagePoolBytes: f.draft.resources.sharedStoragePoolBytes,
    memoryOffloadBytes: f.draft.resources.configuredMemorySpillBytes,
    contextOffloadBudgetBytes: f.draft.context.evidence.contextOffloadBudgetBytes };
}

it("persists the reviewed positive Mini context but sends only the resident Create on birth and no-Root retry", async () => {
  const f = await fixture(), boundary = new Error("fixture stopped at initial Create before any native Root");
  const expected = expectedSavedDraft(f);
  f.engine.create = async params => {
    const id = String(params.brainId), brain = await f.repository.get(id);
    expect(brain.readiness.state).toBe("initializing");
    expect(brain.config).toMatchObject(expected);
    throw boundary;
  };
  await expect(f.coordinator.create(requested)).rejects.toBe(boundary);
  const brainId = String(f.engine.calls[0]!.params.brainId);
  await expect(f.coordinator.retry(brainId)).rejects.toBe(boundary);
  expect(f.engine.calls.map(call => call.method)).toEqual(["create", "create"]);
  for (const { params } of f.engine.calls) {
    expect(params).toMatchObject({ brainId, nativeArchitecture: expected.nativeArchitecture,
      config: { ...expected, memoryOffloadBytes: 0, contextOffloadBudgetBytes: 0 } });
  }
  const durable = await f.repository.get(brainId);
  expect(durable.readiness).toMatchObject({ state: "failed", attempt: 2 });
  expect(durable.config).toMatchObject(expected);
  await expect(readFile(join(f.repository.brainDirectory(brainId), "engine", "brain.json"))).rejects.toMatchObject({ code: "ENOENT" });
  expect(f.registry.activeRuntimeEpoch(brainId)).toBeUndefined();
});

async function writeSelectedData(storage: string, brainId: string, config: BrainConfig) {
  const native = config.nativeArchitecture;
  if (native?.formatVersion !== 8) throw new Error("No format-8 fixture plan.");
  const engine = join(storage, "engine"), state = join(engine, "state"), shape = native.shape;
  await mkdir(join(state, "blobs"), { recursive: true });
  const format = "omni-mini-application-checkpoint-1";
  const pending = async (metadata: Record<string, string>, sizes: Record<string, number>) => {
    let offset = 0;
    const tensors = Object.fromEntries(Object.entries(sizes).map(([name, bytes]) => {
      const selected = { dtype: "U8", shape: [bytes], data_offsets: [offset, offset + bytes] };
      offset += bytes; return [name, selected];
    }));
    const json = JSON.stringify({ __metadata__: metadata, ...tensors });
    const header = Buffer.from(json.padEnd(Math.ceil(json.length / 8) * 8, " ")), prefix = Buffer.alloc(8);
    prefix.writeBigUInt64LE(BigInt(header.length));
    const raw = Buffer.concat([prefix, header, Buffer.alloc(offset)]), sha256 = sha(raw), path = `blobs/${sha256}.safetensors`;
    await writeFile(join(state, path), raw);
    return { path, sha256, bytes: raw.length, tensorCount: Object.keys(sizes).length };
  };
  const core = await pending({ format: "omni-mini-native-host-1", plan: sha(canonicalBasicData(native.constructorPlan)), owners: "{}", controls: "{}" }, {
    "forest.decoder.language_head.owner._mini_packed_weights": native.sizing.artifactPayloadBytes,
    "forest.decoder.language_head.owner._mini_fp32_masters": native.sizing.trainingMasterBytes, memory_topology: 2,
  });
  const plasticity = await pending({ role: "plasticity", brain_id: brainId, format: "omni-mutable-state-blob" }, {});
  const optimizer = await pending({ role: "optimizer", brain_id: brainId, format: "omni-mutable-state-blob" }, {});
  const generation = canonicalBasicData({ format: "omni-mutable-state", formatVersion: 1, brainId, createdAt: 1,
    roles: { core, plasticity, optimizer }, optimizerStructure: { type: "dict", items: [] }, replay: { count: 0 },
    metadata: { schemaVersion: 1, miniApplicationFormat: format, nativeArchitectureSha256: native.sha256,
      parameterChecksum: "1".repeat(64), trainingSteps: 2 }, activationState: [], safeTensorOnly: true,
    transactional: true }).replace('"createdAt":1', '"createdAt":1.0');
  const activeGeneration = sha(generation), generationManifest = `generations/${activeGeneration}/manifest.json`;
  const rawManifest = `{"contentSha256":"${activeGeneration}",${generation.slice(1)}`;
  await mkdir(join(state, "generations", activeGeneration), { recursive: true });
  await writeFile(join(state, generationManifest), rawManifest);
  const root = JSON.stringify({ schema_version: 1, format: "omni-cortex-engine", release_format: "stable-1.0", brain_id: brainId,
    config: { native_architecture: native, hardware_tier: native.hardwareTier, d_model: shape.dModel, idea_dim: shape.dModel,
      n_layers: shape.layers, d_ff: shape.feedForward, n_heads: shape.nHeads, vsa_dim: shape.vsaDimensions, router_neurons: shape.routerNeurons,
      modality_channels: shape.modalityChannels, image_size: shape.imageSize, audio_samples: shape.audioSamples, video_frames: shape.videoFrames,
      working_memory_slots: shape.workingMemoryItems, max_seq_len: shape.maxSequenceLength, vocab_size: shape.vocabSize, liquid_steps: shape.liquidSteps,
      liquid_mode: shape.liquidMode, seed: native.constructorPlan.nonModuleLearnedMemory.seed, origin_kind: "ground-up",
      working_attention_scratch_budget_bytes: 0, memory_offload_bytes: 0 }, counters: { training_steps: 2 },
    mutable_state: { format: "omni-mutable-state", formatVersion: 1, activeGeneration, contentSha256: activeGeneration, generationManifest,
      generationManifestSha256: sha(rawManifest), replayCount: 0 },
    mini_application_checkpoint: { format, coreSha256: core.sha256, generationSha256: activeGeneration, nativeArchitectureSha256: native.sha256 },
    files: { core: `state/${core.path}`, substrate: `state/${core.path}`, plasticity: `state/${plasticity.path}` } });
  await writeFile(join(engine, "brain.json"), root);
  return root;
}

it("reopens the selected resident Root before retried learning and refuses readiness until the Worker retires", async () => {
  const f = await fixture(), expected = expectedSavedDraft(f);
  let root: string | undefined, attempt = 0;
  f.engine.create = async params => {
    if (root === undefined) root = await writeSelectedData(String(params.storagePath), String(params.brainId), params.config as BrainConfig);
  };
  const coldReview = vi.spyOn(f.planner, "planSavedMiniPrimaryKv");
  const web = vi.spyOn(f.service, "crawlWeb").mockImplementation(async ({ brainId }) => {
    // Exercise the actual Build-only Main preflight, without network or a native learner.
    const plan = await f.service.preflightStart(brainId);
    expect(plan?.nativeArchitecture).toEqual(expected.nativeArchitecture);
    expect(f.engine.pidForBrain(brainId)).toBeDefined();
    if (++attempt === 1) throw new Error("fixture interrupted initial learning after the selected Root");
    return { stopped: false, coverage: { complete: true } } as Awaited<ReturnType<BrainService["crawlWeb"]>>;
  });
  vi.spyOn(f.service, "teachInitialDocumentation").mockImplementation(async brainId => {
    await f.service.resumeFoundation(brainId, (await f.plans.get(brainId))!.foundation);
    return { complete: true } as Awaited<ReturnType<BrainService["teachInitialDocumentation"]>>;
  });
  vi.spyOn(f.service, "teachInitialCapabilities").mockResolvedValue(undefined);
  await expect(f.coordinator.create({ ...requested, initialResources: [{ kind: "web", url: "https://example.invalid/lesson" }] }))
    .rejects.toThrow(/fixture interrupted initial learning/);
  const brainId = String(f.engine.calls[0]!.params.brainId), selectedPath = join(f.repository.brainDirectory(brainId), "engine", "brain.json");
  await f.engine.stopBrain(brainId); // Simulate a restart before retry; there is a real selected DATA Root, no live child.
  expect(f.engine.pidForBrain(brainId)).toBeUndefined();
  await expect(f.service.preflightStart(brainId)).rejects.toThrow(/initializ|Build/i);
  await rename(selectedPath, `${selectedPath}.selected`);
  try {
    await expect(f.coordinator.retry(brainId)).rejects.toThrow(/cannot reconstruct its missing committed Root/i);
    expect(f.engine.calls).toHaveLength(1);
  } finally { await rename(`${selectedPath}.selected`, selectedPath); }
  let blockedRetirement = true;
  f.engine.stopOwned = async id => {
    const document = await f.repository.get(id);
    expect(document.readiness.state).toBe("initializing");
    expect(document.config).toMatchObject(expected);
    if (blockedRetirement) throw new Error("fixture still owns the original resident Worker");
  };
  await expect(f.coordinator.retry(brainId)).rejects.toThrow(/fixture still owns the original resident Worker/);
  expect((await f.repository.get(brainId)).readiness.state).toBe("failed");
  expect(f.engine.pidForBrain(brainId)).toBeDefined();
  expect(f.registry.activeRuntimeEpoch(brainId)).toBeDefined();
  blockedRetirement = false;
  const complete = await f.coordinator.retry(brainId);
  expect(complete.readiness.state).toBe("ready");
  expect(complete.config).toMatchObject(expected);
  expect(f.engine.pidForBrain(brainId)).toBeUndefined();
  expect(f.registry.activeRuntimeEpoch(brainId)).toBeUndefined();
  expect(web).toHaveBeenCalledTimes(2);
  expect(coldReview).not.toHaveBeenCalled();
  expect(await readFile(selectedPath, "utf8")).toBe(root);
  for (const { method, params } of f.engine.calls)
    expect({ method, params }).toMatchObject({ method: "create", params: { brainId, config: { ...expected,
      memoryOffloadBytes: 0, contextOffloadBudgetBytes: 0 }, nativeArchitecture: expected.nativeArchitecture } });
  const readyPlan = await f.service.preflightStart(brainId, { selectActiveRuntime: false });
  await expect(f.planner.requireSavedMiniPrimaryKvReview(readyPlan!)).resolves.toMatchObject({ brainId,
    contextTokens: expected.contextWindowTokens, coldPageBudgetBytes: expected.contextOffloadBudgetBytes });
  expect(f.registry.activeRuntimeEpoch(brainId)).toBeUndefined();
});
