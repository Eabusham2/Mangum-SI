import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, expect, it, vi } from "vitest";
import { canonicalBasicData } from "../src/main/basicNativeArchitecture";
import type { BrainRepository } from "../src/main/brainRepository";
import { BrainService } from "../src/main/brainService";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import { makeMiniNativeArchitecture } from "../src/main/miniNativeArchitecture";
import { nativeExecutionFiles, snapshotNativeExecution } from "../src/main/executionCheckpointPortability";
import { sqliteFilename } from "../src/main/sqliteFilename";
import { GIB, MIB, ResourcePlanner, type ResourceSnapshot } from "../src/main/resourcePlanner";
import { readSavedMiniRuntimeShape, savedRuntimeShape } from "../src/main/savedRuntimeShape";
import { DEFAULT_CONFIG, type BrainConfig, type WorkingMemoryPlanRequest } from "../src/shared/types";
import type { DeviceResourceTopology } from "../src/shared/deviceResources";

const brainId = "saved-mini-geometry";
const shape = { dModel: 32, layers: 1, feedForward: 64, nHeads: 4, vsaDimensions: 64,
  routerNeurons: 24, modalityChannels: 8, imageSize: 8, audioSamples: 64, videoFrames: 2,
  workingMemoryItems: 128, workspaceLatents: 32, vocabSize: 261, maxSequenceLength: 256,
  liquidSteps: 4, liquidMode: "cfc" };
const descriptor = makeMiniNativeArchitecture(shape, "micro");
const digest = (value: string | Buffer) => createHash("sha256").update(value).digest("hex");
const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });

function safeTensor(metadata: Record<string, string>, fields: Record<string, number>): Buffer {
  const header: Record<string, unknown> = { __metadata__: metadata };
  let offset = 0;
  for (const [name, size] of Object.entries(fields)) {
    header[name] = { dtype: "U8", shape: [size], data_offsets: [offset, offset + size] };
    offset += size;
  }
  const text = JSON.stringify(header);
  const bytes = Buffer.from(text.padEnd(Math.ceil(Buffer.byteLength(text) / 8) * 8, " "));
  const prefix = Buffer.alloc(8);
  prefix.writeBigUInt64LE(BigInt(bytes.length));
  return Buffer.concat([prefix, bytes, Buffer.alloc(offset)]);
}

// Standalone journal-wire fixture: no app worker, real brain directory or learned tensor contents.
async function fixture(coreNative = true, learnedMemory = false, context: {
  born?: number; active?: number; generation?: number | string; generationDecimal?: boolean; retained?: number; ownedDirectory?: true; layers?: number;
} = {}) {
  const native = context.born === undefined && context.layers === undefined ? descriptor : makeMiniNativeArchitecture({ ...shape,
    maxSequenceLength: context.born ?? shape.maxSequenceLength, layers: context.layers ?? shape.layers }, "micro");
  const repositoryRoot = await mkdtemp(join(tmpdir(), "omni-saved-mini-shape-")); roots.push(repositoryRoot);
  const root = context.ownedDirectory ? join(repositoryRoot, brainId) : repositoryRoot;
  const engine = join(root, "engine"), state = join(engine, "state"), rootPath = join(engine, "brain.json");
  await mkdir(join(state, "blobs"), { recursive: true });
  const fields: Record<string, number> = { "forest.decoder.language_head.owner._mini_packed_weights": native.sizing.artifactPayloadBytes,
    "forest.decoder.language_head.owner._mini_fp32_masters": native.sizing.trainingMasterBytes, memory_topology: 2 };
  if (learnedMemory) {
    fields["memory.vectors.0._mini_fp16_values"] = 16;
    fields["memory.vectors.0._mini_fp32_masters"] = 32;
  }
  const coreFile = safeTensor({ format: coreNative ? "omni-mini-native-host-1" : "omni-mutable-state-blob",
    plan: digest(canonicalBasicData(native.constructorPlan)),
    owners: JSON.stringify({ "decoder.language_head": [0, ["c".repeat(64), "d".repeat(64)]] }),
    controls: JSON.stringify({ memory_topology: "e".repeat(64) }) }, fields);
  const mutableFiles = ["core", "plasticity", "optimizer"].map(role => role === "core" ? coreFile :
    safeTensor({ format: "omni-mutable-state-blob", role, brain_id: brainId }, {}));
  const records = await Promise.all(mutableFiles.map(async (contents, index) => {
    const sha256 = digest(contents), path = `blobs/${sha256}.safetensors`;
    await writeFile(join(state, path), contents);
    return { path, sha256, bytes: contents.length, tensorCount: index === 0 ? Object.keys(fields).length : 0 };
  }));
  const [core, plasticity, optimizer] = [records[0]!, records[1]!, records[2]!];
  const format = "omni-mini-application-checkpoint-1";
  // Preserve Python's float lexeme; JSON parse/stringify alone would change the content hash.
  let manifestBody = canonicalBasicData({ format: "omni-mutable-state", formatVersion: 1, brainId,
    createdAt: 1, roles: { core, plasticity, optimizer }, optimizerStructure: { type: "dict", items: [] },
    replay: { count: 0 }, metadata: { schemaVersion: 1, miniApplicationFormat: format, nativeArchitectureSha256: native.sha256,
      parameterChecksum: "1".repeat(64), trainingSteps: 2,
      ...(context.generation !== undefined ? { runtimeContextTokens: context.generation } : {}) },
    activationState: [], safeTensorOnly: true, transactional: true })
    .replace('"createdAt":1', '"createdAt":1.0');
  if (context.generationDecimal) manifestBody = manifestBody.replace(`"runtimeContextTokens":${context.generation}`, `"runtimeContextTokens":${context.generation}.0`);
  const generationId = digest(manifestBody);
  const generationManifest = `generations/${generationId}/manifest.json`;
  const manifestRaw = `{"contentSha256":"${generationId}",${manifestBody.slice(1)}`;
  const generationFile = join(state, generationManifest);
  await mkdir(join(state, "generations", generationId), { recursive: true });
  await writeFile(generationFile, manifestRaw);
  const content = { schema_version: 1, format: "omni-cortex-engine", release_format: "stable-1.0", brain_id: brainId,
    config: { native_architecture: native, hardware_tier: "micro", d_model: 32, idea_dim: 32, n_layers: native.shape.layers, d_ff: 64,
      n_heads: 4, vsa_dim: 64, router_neurons: 24, modality_channels: 8, image_size: 8, audio_samples: 64, video_frames: 2,
      working_memory_slots: 128, max_seq_len: context.active ?? native.shape.maxSequenceLength, vocab_size: 261,
      liquid_steps: 4, liquid_mode: "cfc", seed: 7 },
    counters: { training_steps: 2 },
    ...(context.retained === undefined ? {} : { current_context: { tokenCount: context.retained } }),
    mutable_state: { format: "omni-mutable-state", formatVersion: 1, activeGeneration: generationId, contentSha256: generationId,
      generationManifest, generationManifestSha256: digest(manifestRaw), replayCount: 0 },
    mini_application_checkpoint: { format, coreSha256: core.sha256, generationSha256: generationId, nativeArchitectureSha256: native.sha256 },
    files: { core: `state/${core.path}`, substrate: `state/${core.path}`, plasticity: `state/${plasticity.path}` } };
  await writeFile(rootPath, JSON.stringify(content));
  return { root, repositoryRoot, rootPath, content, native, generationFile, manifestRaw, coreFile, corePath: join(state, core.path),
    selectedRoleBytes: mutableFiles.reduce((sum, contents) => sum + contents.length, 0) };
}

// Closed data, not a runnable cursor: reuse the same checked Mini MSS wire
// fixture and attach a v2 manifest, diagnostic + activity sidecars.
async function selectedVisibleMiniCursor(badMiniSource = false) {
  const journal = await fixture(), engine = join(journal.root, "engine"), checkpointId = "b".repeat(32), turnId = "visible-mini";
  const directory = join(engine, ".execution", checkpointId), diagnostic = join(directory, "diagnostic");
  await mkdir(diagnostic, { recursive: true });
  const input = "continue the visible reply", publishedText = "The", actions: [] = [];
  const miniSource = { ...journal.content.mini_application_checkpoint, ...(badMiniSource ? { coreSha256: "0".repeat(64) } : {}) };
  const binding = { brainId, turnId, mutable: journal.content.mutable_state, attentionEpoch: 0, coreSha256: "1".repeat(64),
    miniSource, miniRuntimeSha256: "f".repeat(64) };
  const bindingId = digest(canonicalBasicData(binding));
  const activity = safeTensor({}, { activity: 4 });
  await writeFile(join(directory, "t-0.safetensors"), activity);
  await writeFile(join(diagnostic, "controls.safetensors"), activity);
  const database = new DatabaseSync(sqliteFilename(join(diagnostic, "changed.sqlite")));
  try { database.exec("CREATE TABLE original(owner TEXT, block INTEGER, positions BLOB, codes BLOB, PRIMARY KEY(owner,block)) WITHOUT ROWID"); }
  finally { database.close(); }
  const data = (raw: Buffer) => ({ bytes: raw.length, sha256: digest(raw) });
  const diagnosticRaw = canonicalBasicData({ format: "omni-core-delta-resume-1", bindingId, files: {
    "controls.safetensors": data(activity), "changed.sqlite": data(await readFile(join(diagnostic, "changed.sqlite"))) } });
  await writeFile(join(diagnostic, "manifest.json"), diagnosticRaw);
  const { core, plasticity } = JSON.parse(journal.manifestRaw).roles;
  const role = (value: { bytes: number; sha256: string }) => ({ bytes: value.bytes, sha256: value.sha256 });
  const clock = { format: "omni-native-activity-clock", version: 1, elapsed: 0, paused: true };
  const compatibility = { format: "omni-exact-runtime-compatibility", version: 1, backend: "cpu" };
  const value = { format: "omni-native-execution-checkpoint", version: 2, brainId, checkpointId, status: "suspended", backend: "cpu",
    phase: "selected-replay", binding, bindingId, minimumContextTokens: 8,
    runtimeCompatibility: { declaration: compatibility, sha256: digest(canonicalBasicData(compatibility)) },
    frontier: { checkpointId, turnId, inputSha256: digest(input), lastStreamSequence: 3, sampledTokens: 3, publishedTokens: 3,
      phase: "native-text-token-boundary", exactSupportedResume: true },
    worker: { brainId, turnId, lastStreamSequence: 3, publishedText, actions }, presentation: { input, publishedText, actions },
    files: { "t-0.safetensors": { ...data(activity), dtype: "torch.uint8", shape: [4], device: "cpu" } },
    payload: { kind: "map", entries: [["cursor", { kind: "generation", fields: { kind: "map", entries: [] } }],
      ["activityClock", { kind: "map", entries: Object.entries(clock) }], ["globalRng", { kind: "map", entries: [
        ["device", "cpu"], ["cpu", { kind: "tensor", file: "t-0.safetensors" }], ["accelerator", null]
      ] }]] },
    neuralFiles: { "core.safetensors": role(core), "plasticity.safetensors": role(plasticity) },
    journal: { bindingId, manifestSha256: digest(diagnosticRaw) } };
  // Python's nested decimal must survive Root inspection and manifest lookup.
  const writeManifest = async (entry: unknown) => {
    const text = canonicalBasicData(entry).replace('["elapsed",0]', '["elapsed",0.0]'), manifestSha256 = digest(text);
    await writeFile(join(directory, `m-${manifestSha256}.json`), text);
    return { text, selector: { brainId, checkpointId, manifestSha256 } };
  };
  const source = await writeManifest(value);
  const outer = JSON.stringify({ ...journal.content, activity_clock: clock });
  const rootText = `${outer.slice(0, -1)},"native_execution":${source.text}}`;
  await writeFile(journal.rootPath, rootText);
  return { ...journal, engine, checkpointId, rootText, value, selector: source.selector, writeManifest };
}

it("recovers the Root-selected visible Mini cursor from disk and archive data without repairing active.json", async () => {
  const { engine, root, rootPath, rootText, selector } = await selectedVisibleMiniCursor();
  const active = join(engine, ".execution", "active.json");
  const saved = await nativeExecutionFiles(engine, brainId);
  expect(saved.active).toEqual(selector);
  expect(saved.ordinaryRoot).toEqual(selector);
  await expect(readFile(active)).rejects.toMatchObject({ code: "ENOENT" });
  const stale = JSON.stringify({ brainId, checkpointId: "c".repeat(32), manifestSha256: "d".repeat(64) });
  await writeFile(active, stale);
  const current = await nativeExecutionFiles(engine, brainId);
  expect(current.active).toEqual(selector);
  expect((await nativeExecutionFiles(engine, brainId, { executionFiles: current.files,
    miniJournal: { boundaryDirectory: root, metadataPath: rootPath, stateDirectory: join(engine, "state") }, metadataPath: rootPath })).active).toEqual(selector);
  expect(await readFile(active, "utf8")).toBe(stale);
  expect(await readFile(rootPath, "utf8")).toBe(rootText);
  await expect(snapshotNativeExecution(engine, join(root, "refused-rekey"), { sourceBrainId: brainId, targetBrainId: "other-brain" }))
    .rejects.toThrow(/Mini.*active continuation/i);
});

it("does not let terminal derived DATA skip proof of the suspended Root-selected visible Mini cursor", async () => {
  const { engine, value, writeManifest } = await selectedVisibleMiniCursor(true);
  const stopped = await writeManifest({ ...value, status: "stopped" });
  await writeFile(join(engine, ".execution", "active.json"), JSON.stringify(stopped.selector));
  await expect(nativeExecutionFiles(engine, brainId)).rejects.toThrow(/Mini.*native MSS source/i);
});

it("keeps only same-source derived DATA and never revives a stopped Root-selected visible Mini cursor", async () => {
  const { engine, rootPath, rootText, value, selector, writeManifest } = await selectedVisibleMiniCursor();
  const active = join(engine, ".execution", "active.json");
  const stopped = await writeManifest({ ...value, status: "stopped" });
  await writeFile(active, JSON.stringify(stopped.selector));
  await expect(nativeExecutionFiles(engine, brainId)).resolves.toMatchObject({ ordinaryRoot: selector, active: stopped.selector });

  const different = await writeManifest({ ...value, status: "stopped", phase: "single-pass" });
  await writeFile(active, JSON.stringify(different.selector));
  await expect(nativeExecutionFiles(engine, brainId)).resolves.toMatchObject({ ordinaryRoot: selector, active: selector });

  await writeFile(rootPath, rootText.replace('"status":"suspended"', '"status":"stopped"'));
  await writeFile(active, JSON.stringify(selector));
  await expect(nativeExecutionFiles(engine, brainId)).resolves.toMatchObject({ ordinaryRoot: stopped.selector, active: stopped.selector });
});

it("does not recover a Root-selected visible Mini cursor against a non-Mini architecture", async () => {
  const { engine, rootPath, rootText } = await selectedVisibleMiniCursor();
  await writeFile(rootPath, rootText.replace('"formatVersion":8', '"formatVersion":6'));
  await expect(nativeExecutionFiles(engine, brainId)).rejects.toThrow(/Mini format-8 token frontier/i);
});

it("reads only the authoritative saved Mini geometry, not stale application sizing", async () => {
  const { root } = await fixture();
  await expect(savedRuntimeShape(root, brainId, { ...DEFAULT_CONFIG, architectureChoice: "mini", workingMemorySlots: 256 }))
    .resolves.toEqual({ workingMemorySlots: 128, nativeArchitecture: descriptor });
});

it.each([false, true])("verifies the actual Mini Recovery Point source with resident worker %s", async resident => {
  const { root, rootPath, corePath, coreFile, content } = await fixture();
  const operationId = "mini-local-recovery";
  const workerReceipt = { format: "omni-neural-checkpoint", formatVersion: 4, brainId, operationId,
    committed: true, createdAt: new Date(0).toISOString(), snapshotCreated: false,
    parameterChecksum: "1".repeat(64), metadataSha256: digest(await readFile(rootPath)),
    miniState: content.mini_application_checkpoint };
  const request = vi.fn(async () => { if (!resident) throw new Error("unloaded Mini must stay unloaded"); return workerReceipt; });
  const instanceStatus = vi.fn(async () => ({ brainId, learnedRuntimeResident: resident }));
  const repository = { root, configureUltraPortability: vi.fn(), brainDirectory: () => root,
    get: async () => ({ config: { ...DEFAULT_CONFIG, architectureChoice: "mini", nativeArchitecture: descriptor } }),
    admitMetadataTransfer: async () => undefined } as unknown as BrainRepository;
  const service = new BrainService(repository, { request, instanceStatus } as unknown as EngineSupervisor);
  const result = await service.flushNeuralCheckpoint(brainId, operationId);
  expect(result).toMatchObject({ ...workerReceipt, createdAt: expect.any(String) });
  expect(request).toHaveBeenCalledTimes(resident ? 1 : 0);
  // With or without a Worker reply, Main must authenticate the saved role.
  const corrupt = Buffer.from(coreFile);
  corrupt[corrupt.length - 1] = 1;
  await writeFile(corePath, corrupt);
  await expect(service.flushNeuralCheckpoint(brainId, operationId)).rejects.toThrow(/checksum/i);
  expect(request).toHaveBeenCalledTimes(resident ? 2 : 0);
});

it("reports actual saved Mini factors, including learned memory, separately from masters and role-file bytes", async () => {
  const { root, rootPath, content, selectedRoleBytes } = await fixture(true, true);
  await writeFile(rootPath, JSON.stringify({ ...content, current_context: { tokenCount: 14 }, recent_token_context: [1, 2, 3],
    runtime_card: { parameterAccounting: { packedLearnedStateBytes: 1, miniTrainingMasterBytes: 2 } } }));
  await expect(readSavedMiniRuntimeShape(root, brainId)).resolves.toMatchObject({ brainId, descriptor,
    packedLearnedStateBytes: 34_408, trainingMasterBytes: 366_752, hostNonweightPayloadBytes: 2,
    selectedRoleBytes, currentContextTokens: 256, minimumContextTokens: 14 });
});

it("reads the authenticated resized Mini context separately from the unchanged born architecture", async () => {
  const { root } = await fixture(true, false, { active: 768, generation: 768, retained: 600 });
  await expect(readSavedMiniRuntimeShape(root, brainId)).resolves.toMatchObject({
    currentContextTokens: 768, minimumContextTokens: 600, descriptor: { sha256: descriptor.sha256, shape: { maxSequenceLength: 256 } }
  });
  await expect(savedRuntimeShape(root, brainId, DEFAULT_CONFIG)).resolves.toEqual({ workingMemorySlots: 128, nativeArchitecture: descriptor });
});

it.each([{}, { generation: 769 }, { generation: "768" }, { generation: 768, generationDecimal: true }])(
  "refuses a resized Mini root without an equal exact journal context %j", async context => {
    const { root } = await fixture(true, false, { active: 768, ...context });
    await expect(readSavedMiniRuntimeShape(root, brainId)).rejects.toThrow(/authenticated.*context|context.*receipt/i);
  });

it("does not normalize a float-encoded active root capacity into an exact Mini context", async () => {
  const { root, rootPath, content } = await fixture(true, false, { active: 768, generation: 768 });
  await writeFile(rootPath, JSON.stringify(content).replace('"max_seq_len":768', '"max_seq_len":768.0'));
  await expect(readSavedMiniRuntimeShape(root, brainId)).rejects.toThrow(/active context.*exact integer/i);
});

it("refuses retained activity beyond the saved active window even when it fits the born context", async () => {
  const { root } = await fixture(true, false, { born: 2048, active: 512, generation: 512, retained: 513 });
  await expect(readSavedMiniRuntimeShape(root, brainId)).rejects.toThrow(/retained context.*active/i);
});

it("does not admit a Mini preview fallback with no selected root", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-unsaved-mini-shape-")); roots.push(root);
  await expect(savedRuntimeShape(root, brainId, { ...DEFAULT_CONFIG, architectureChoice: "mini", nativeArchitecture: descriptor }))
    .rejects.toThrow(/Mini.*runtime/);
});

it.each(["wrong owner", "missing owner", "wrong receipt", "missing receipt", "wrong geometry", "wrong plan bytes", "legacy alias"]) (
  "rejects a selected Mini root with %s instead of adopting fallback geometry", async change => {
    const { root, rootPath, content } = await fixture();
    const altered = structuredClone(content) as Record<string, unknown> & typeof content;
    let expected: RegExp;
    switch (change) {
      case "wrong owner": altered.brain_id = "another-brain"; expected = /different brain/; break;
      case "missing owner": Reflect.deleteProperty(altered, "brain_id"); expected = /brain identity/; break;
      case "wrong receipt": altered.mini_application_checkpoint.coreSha256 = "0".repeat(64); expected = /receipt/; break;
      case "missing receipt": Reflect.deleteProperty(altered, "mini_application_checkpoint"); expected = /receipt/; break;
      case "wrong geometry": altered.config.working_memory_slots += 1; expected = /geometry/; break;
      case "wrong plan bytes": altered.config.native_architecture.sizing.trainingMasterBytes -= 4; expected = /Mini native descriptor8/; break;
      default: altered.files.core = "core.safetensors"; expected = /role paths/;
    }
    await writeFile(rootPath, JSON.stringify(altered));
    await expect(savedRuntimeShape(root, brainId, DEFAULT_CONFIG)).rejects.toThrow(expected);
  });

it("rejects a forged manifest or altered selected Mini payload before reading geometry", async () => {
  const established = await fixture();
  await writeFile(established.generationFile, established.manifestRaw.replace('"createdAt":1.0', '"createdAt":1.1'));
  await expect(savedRuntimeShape(established.root, brainId, DEFAULT_CONFIG)).rejects.toThrow(/checksum/);
  const changed = await fixture();
  changed.coreFile[changed.coreFile.length - 1] = 1;
  await writeFile(changed.corePath, changed.coreFile);
  await expect(savedRuntimeShape(changed.root, brainId, DEFAULT_CONFIG)).rejects.toThrow(/checksum/);
});

it("rejects a digest-valid legacy core in a Mini journal", async () => {
  const { root } = await fixture(false);
  await expect(savedRuntimeShape(root, brainId, DEFAULT_CONFIG)).rejects.toThrow(/Mini host format/);
});

it("rejects a root that changes while admitting the selected Mini host header", async () => {
  const { root, rootPath, content } = await fixture();
  await expect(savedRuntimeShape(root, brainId, DEFAULT_CONFIG, { admit: async (_bytes, purpose) => {
    if (purpose === "Mini checkpoint header") await writeFile(rootPath, JSON.stringify({ ...content, name: "changed during admission" }));
  } })).rejects.toThrow(/changed/);
});

const savedConfig: BrainConfig = { ...DEFAULT_CONFIG, architectureChoice: "mini", nativeArchitecture: descriptor,
  workingMemorySlots: 128, contextWindowTokens: 256, memoryResidentItems: 128, storagePoolBytes: 64 * MIB };
const savedPlanner = (root: string, override: Partial<ResourceSnapshot> = {}) => new ResourcePlanner(root, {
  readResources: async () => ({ totalMemoryBytes: 16 * GIB, availableMemoryBytes: 12 * GIB,
    diskTotalBytes: 256 * GIB, diskFreeBytes: 32 * GIB, ...override }),
  benchmark: async () => ({ measuredAt: "2026-11-26T00:00:00.000Z", sampleBytes: 4096,
    memoryBytesPerSecond: 10 * GIB, storageBytesPerSecond: 300 * MIB, cacheHit: true })
});
const savedOptions = (brainDirectory: string, config = savedConfig) => ({ brainDirectory, config, admissionScope: "existing-runtime" as const });

it("plans the actual selected Mini without fresh writes or claiming engine verification", async () => {
  const { root, selectedRoleBytes } = await fixture(true, true);
  const plan = await savedPlanner(root).plan({ brainId, mode: "auto", acceleratorAvailable: true, hardwareTier: "workstation" }, savedOptions(root));
  expect(plan).toMatchObject({ allowed: true, nativeArchitecture: descriptor, hardwareTier: "micro", selectedItems: 128,
    sliderMaximumItems: 128, mode: "auto", offload: { required: false, modelSpillBytes: 0, pagedMemoryItems: 0 },
    resources: { modelBytes: 34_410, checkpointHeadroomBytes: Math.ceil(selectedRoleBytes * .2),
      estimatedResidentModelBytes: 512 * MIB + 366_752 },
    context: { selectedTokens: 256, autoTokens: 256, extendedTokens: 256,
      evidence: { source: "measured-device-theoretical-allocation", modelHiddenSize: 32, modelLayers: 1,
        acceleratorAvailable: false, nonpackedControlBytes: 2 } },
    savedMini: { packedLearnedStateBytes: 34_408, trainingMasterBytes: 366_752, hostNonweightPayloadBytes: 2,
      selectedRoleBytes, currentContextTokens: 256, payloadChecksumsVerified: true, neuralEngineVerified: false, contextResizable: true } });
  expect(plan.context.maximumTokens).toBeGreaterThan(256);
  expect(plan.diskSpace.modelBytes).toBe(0);
  expect(plan.diskSpace.checkpointBytes).toBe(selectedRoleBytes + Math.ceil(selectedRoleBytes * .2) + plan.context.evidence.contextCheckpointReserveBytes!);
  expect(plan.buildHeadroom).toBeUndefined();
  expect(plan.deviceResources).toBeUndefined();
});

it("permits exact current-geometry recheck and independent manual CPU RAM and primary storage choices", async () => {
  const { root } = await fixture();
  const plan = await savedPlanner(root).plan({ brainId, mode: "manual", requestedItems: "128", requestedContextTokens: "256",
    systemRamMode: "manual", systemRamSharePercent: 50, storagePoolMode: "manual", storagePoolBytes: String(96 * MIB) }, savedOptions(root));
  expect(plan).toMatchObject({ allowed: true, mode: "auto", selectedItems: 128, context: { selectedTokens: 256 },
    resources: { systemRamMode: "manual", systemRamSharePercent: 50, storagePoolMode: "manual", sharedStoragePoolBytes: 96 * MIB } });
});

it.each<readonly [Partial<WorkingMemoryPlanRequest>, RegExp]>([
  [{ mode: "manual", requestedItems: "128", requestedContextTokens: "7" }, /context.*exact/i],
  [{ mode: "manual", requestedItems: "127", requestedContextTokens: "256" }, /fixed.*geometry/i],
  [{ mode: "manual" }, /context.*exact/i],
  [{ spillPoolSelectionId: "foreign-pool" }, /Mini.*spill/i],
  [{ deviceResources: { version: 1, allocations: [{ deviceId: "gpu:unqualified", enabled: true, mode: "auto", percent: 60,
    autoIncrease: false }], allowStorageSpill: false, autoIncreaseStorage: false, storageDirectories: [] } }, /Mini.*accelerator/i]
])("does not grant unsupported Mini runtime changes for %j", async (override, message) => {
  const { root } = await fixture();
  await expect(savedPlanner(root).plan({ brainId, mode: "auto", ...override }, savedOptions(root))).rejects.toThrow(message);
});

it("requires the actual Mini brain identity and matching application format-8 descriptor", async () => {
  const { root, rootPath, content } = await fixture();
  const planner = savedPlanner(root);
  await expect(planner.plan({ brainId: "wrong-brain", mode: "auto" }, savedOptions(root))).rejects.toThrow(/brain identity/);
  await expect(planner.plan({ brainId, mode: "auto" }, savedOptions(root, { ...savedConfig,
    nativeArchitecture: makeMiniNativeArchitecture(shape, "micro", 8) }))).rejects.toThrow(/Mini.*descriptor/);
  await expect(planner.plan({ brainId, mode: "auto" }, savedOptions(root, DEFAULT_CONFIG))).rejects.toThrow(/Mini.*format-8/);
  const { mini_application_checkpoint: _absentReceipt, ...noReceipt } = content;
  await writeFile(rootPath, JSON.stringify(noReceipt));
  await expect(planner.plan({ brainId, mode: "auto" }, savedOptions(root))).rejects.toThrow(/receipt/);
});

it("keeps saved Mini geometry when physical RAM or checkpoint disk cannot fit, without authorizing spill", async () => {
  const { root, selectedRoleBytes } = await fixture();
  for (const capacity of [{ totalMemoryBytes: 512 * MIB, availableMemoryBytes: 512 * MIB }, { diskFreeBytes: selectedRoleBytes - 1 }]) {
    const plan = await savedPlanner(root, capacity).plan({ brainId, mode: "auto" }, savedOptions(root));
    expect(plan).toMatchObject({ allowed: false, nativeArchitecture: descriptor, selectedItems: 128, context: { selectedTokens: 256,
      maximumTokens: 0, evidence: { contextOffloadBudgetBytes: 0 } }, savedMini: { contextResizable: false } });
    expect(plan.blockers.join(" ")).toMatch(/RAM|checkpoint/);
  }
});

it("plans an exact Manual context above Mini's birth without resizing learned workspace items", async () => {
  const { root, native } = await fixture(true, false, { born: 2048, active: 2048, generation: 2048 });
  const config = { ...savedConfig, nativeArchitecture: native, contextWindowTokens: 2048 };
  const plan = await savedPlanner(root).plan({ brainId, mode: "manual", requestedContextTokens: "4096" }, savedOptions(root, config));
  expect(plan).toMatchObject({ allowed: true, mode: "manual", nativeArchitecture: native, selectedItems: 128, sliderMaximumItems: 128,
    context: { selectedTokens: 4096, autoTokens: 2048, floorTokens: 2048 }, offload: { required: false },
    savedMini: { currentContextTokens: 2048, contextResizable: true, neuralEngineVerified: false } });
});

it("preserves the saved active Mini context on Auto and the stored mode on an exact status/Load recheck", async () => {
  const { root } = await fixture(true, false, { active: 768, generation: 768 });
  const opts = savedOptions(root, { ...savedConfig, workingMemoryMode: "manual", contextWindowTokens: 768 });
  const planner = savedPlanner(root);
  await expect(planner.plan({ brainId, mode: "auto" }, opts)).resolves.toMatchObject({ allowed: true, mode: "auto",
    context: { selectedTokens: 768 }, savedMini: { currentContextTokens: 768 }, nativeArchitecture: descriptor });
  await expect(planner.plan({ brainId, mode: "manual", requestedItems: "128", requestedContextTokens: "768" }, opts))
    .resolves.toMatchObject({ allowed: true, mode: "manual", context: { selectedTokens: 768 } });
});

it("reopens an Extended Mini at the exact authenticated resident geometry", async () => {
  const { root, rootPath } = await fixture(true, true, { born: 2048, active: 3072, generation: 3072 });
  const options = savedOptions(root, { ...savedConfig, nativeArchitecture: makeMiniNativeArchitecture({ ...shape, maxSequenceLength: 2048 }, "micro"),
    workingMemoryMode: "extended", extendedWorkingMemory: true, contextWindowTokens: 3072 });
  const before = await readFile(rootPath);
  const planner = savedPlanner(root);
  await expect(planner.plan({ brainId, mode: "manual", requestedItems: "128", requestedContextTokens: "3072" }, options))
    .resolves.toMatchObject({ allowed: true, mode: "extended", selectedItems: 128, nativeArchitecture: options.config.nativeArchitecture,
      context: { selectedTokens: 3072, evidence: { contextOffloadBudgetBytes: 0 } } });
  await expect(planner.plan({ brainId, mode: "auto" }, { ...options, config: { ...options.config, extendedWorkingMemory: false } }))
    .rejects.toThrow(/Extended|policy/i);
  expect(await readFile(rootPath)).toEqual(before);
});

it("proposes more resident context for a saved Auto Mini without resizing learned items", async () => {
  const { root, rootPath, native } = await fixture(true, true, { born: 2048 });
  const options = savedOptions(root, { ...savedConfig, nativeArchitecture: native, contextWindowTokens: 2048 });
  const before = await readFile(rootPath), planner = savedPlanner(root);
  const proposal = await planner.plan({ brainId, mode: "extended" }, options);
  expect(proposal).toMatchObject({ allowed: true, mode: "extended", selectedItems: 128, nativeArchitecture: native,
    offload: { required: false }, context: { evidence: { contextOffloadBudgetBytes: 0 } },
    savedMini: { currentContextTokens: 2048 } });
  expect(proposal.context.selectedTokens).toBeGreaterThan(2048);
  expect(proposal.context.selectedTokens).toBe(proposal.context.extendedTokens);
  await expect(planner.plan({ brainId, mode: "extended", requestedItems: "129" }, options)).rejects.toThrow(/fixed.*geometry/i);
  expect(await readFile(rootPath)).toEqual(before);
});

it("keeps the offline Extended preference separate from the older selected Mini journal", async () => {
  const { root, rootPath, native } = await fixture(true, true, { born: 2048 });
  const options = savedOptions(root, { ...savedConfig, nativeArchitecture: native, contextWindowTokens: 3072,
    workingMemoryMode: "extended", extendedWorkingMemory: true });
  const before = await readFile(rootPath);
  await expect(savedPlanner(root).plan({ brainId, mode: "extended" }, options)).resolves.toMatchObject({
    allowed: true, mode: "extended", selectedItems: 128, nativeArchitecture: native,
    context: { selectedTokens: 3072, extendedTokens: 3072 }, savedMini: { currentContextTokens: 2048 },
  });
  expect(await readFile(rootPath)).toEqual(before);
});

it("prices explicitly enabled primary KV spill without paging Mini weights or learned working items", async () => {
  // Twelve attention layers make KV, not one live QAT operator, the limiting
  // resident cost. This is a positive cold-KV case, not an underpriced graph.
  const { root, repositoryRoot, rootPath, native } = await fixture(true, true, { born: 2048, ownedDirectory: true, layers: 12 });
  const deviceResources = { version: 1 as const, allocations: [], storageDirectories: [], allowStorageSpill: true, autoIncreaseStorage: false };
  const config = { ...savedConfig, nativeArchitecture: native, contextWindowTokens: 2048,
    systemRamMode: "manual" as const, systemRamSharePercent: 30, deviceResources };
  const options = savedOptions(root, config), volumeId = (await stat(join(root, "engine"), { bigint: true })).dev.toString();
  const planner = new ResourcePlanner(repositoryRoot, {
    readResources: async () => ({ totalMemoryBytes: 16 * GIB, availableMemoryBytes: 12 * GIB, diskTotalBytes: 256 * GIB, diskFreeBytes: 32 * GIB }),
    benchmark: async () => ({ measuredAt: new Date(0).toISOString(), sampleBytes: 4096, memoryBytesPerSecond: 10 * GIB,
      storageBytesPerSecond: 300 * MIB, cacheHit: true, volumeId }),
  });
  const resident = await planner.plan({ brainId, mode: "auto", deviceResources: { ...deviceResources, allowStorageSpill: false } }, options);
  const tokens = resident.context.maximumTokens + 4096;
  const request = { brainId, mode: "extended" as const, requestedContextTokens: String(tokens),
    deviceResources };
  await expect(planner.plan({ ...request, deviceResources: { ...deviceResources, allowStorageSpill: false } }, options))
    .resolves.toMatchObject({ allowed: false, context: { evidence: { contextOffloadBudgetBytes: 0 } } });
  await expect(planner.planSavedMiniPrimaryKv({ ...request, deviceResources: { ...request.deviceResources, allowStorageSpill: false } }, options))
    .rejects.toThrow(/checked local storage preference/i);
  const proposal = await planner.planSavedMiniPrimaryKv(request, options);
  expect(proposal, proposal.blockers.join(" ")).toMatchObject({ allowed: true, mode: "extended", selectedItems: 128, nativeArchitecture: native,
    context: { selectedTokens: tokens, evidence: { acceleratorAvailable: false } },
    offload: { required: true, modelSpillBytes: 0, pagedMemoryItems: 0, residentMemoryItems: 128 } });
  const rawBytes = proposal.resources.configuredMemorySpillBytes, budget = proposal.context.evidence.contextOffloadBudgetBytes!;
  expect(rawBytes).toBeGreaterThan(0);
  expect(budget).toBeGreaterThanOrEqual(rawBytes);
  expect(budget % 4096).toBe(0);
  expect(proposal.diskSpace.maximumWorkingMemorySpillBytes).toBe(budget);
  expect(proposal.diskSpace.checkpointBytes).toBeGreaterThan(budget);
  const proof = await planner.requireSavedMiniPrimaryKvReview(proposal);
  expect(proof).toMatchObject({ brainId, nativeArchitectureSha256: native.sha256, filesystemDeviceId: volumeId,
    contextTokens: tokens, coldPageBudgetBytes: budget });
  await expect(planner.requireSavedMiniPrimaryKvReview({ ...proposal })).rejects.toThrow(/original.*review/i);
  const coldCapOnly = await planner.planSavedMiniPrimaryKv({ ...request,
    storagePoolMode: "manual", storagePoolBytes: String(proposal.diskSpace.checkpointBytes + budget - 1) }, options);
  expect(coldCapOnly.allowed).toBe(false);
  expect(coldCapOnly.context.selectedTokens).toBe(tokens);
  const before = await readFile(rootPath);
  const reviewed = { ...config, workingMemoryMode: "extended" as const, extendedWorkingMemory: true,
    deviceResources: request.deviceResources, contextWindowTokens: tokens, memoryOffloadBytes: rawBytes, contextOffloadBudgetBytes: budget,
    storagePoolBytes: proposal.resources.sharedStoragePoolBytes };
  const exact = { brainId, mode: "manual" as const, requestedItems: "128", requestedContextTokens: String(tokens) };
  await expect(planner.plan(exact, savedOptions(root, reviewed))).resolves.toMatchObject({ allowed: true,
    context: { selectedTokens: tokens, evidence: { contextOffloadBudgetBytes: budget } } });
  await expect(planner.planSavedMiniPrimaryKv(exact, savedOptions(root, reviewed))).resolves.toMatchObject({ allowed: true, mode: "extended",
    context: { selectedTokens: tokens, evidence: { contextOffloadBudgetBytes: budget } } });
  await expect(planner.planSavedMiniPrimaryKv(exact, savedOptions(root,
    { ...reviewed, memoryOffloadBytes: Math.min(rawBytes, budget - 4096), contextOffloadBudgetBytes: budget - 4096 })))
    .resolves.toMatchObject({ allowed: false });
  expect(await readFile(rootPath)).toEqual(before);
  // Same numeric sizes, different observed Root. That review is not usable.
  await writeFile(rootPath, JSON.stringify({ ...JSON.parse(before.toString("utf8")), name: "replaced during review" }));
  await expect(planner.requireSavedMiniPrimaryKvReview(proposal)).rejects.toThrow(/root.*changed/i);
});

it("reviews an owner's configured volume for retained KV separately from the primary snapshot", async () => {
  const { root, repositoryRoot, native } = await fixture(true, true, { born: 2048, ownedDirectory: true, layers: 12 });
  const volumeId = (await stat(join(root, "engine"), { bigint: true })).dev.toString();
  const topology: DeviceResourceTopology = { format: "omni-device-resource-topology", version: 1, measuredAt: new Date(0).toISOString(),
    platform: "fixture", architecture: "fixture", measurementRequested: false, neuralModelConstructed: false, devices: [], links: [], warnings: [] };
  const path = join(repositoryRoot, "configured-drive"), group = { physicalGroup: "test:external", ceilingBytes: 8 * GIB, availableBytes: 8 * GIB,
    allocatedBytes: 0, pendingBytes: 0, unmaterializedPromiseBytes: 0, ownerBytes: 0, primaryVolume: false, allocationUnitBytes: 4096 };
  let present = true;
  const readSpill = vi.fn(async (_settings, _topology, context) => {
    if (context.brainId !== brainId) throw new Error("No local authorization for another owner.");
    return { authorized: true as const, groups: [group], sharedUsedBytes: 0, sharedPendingBytes: 0,
      largestSharedPoolBytes: 0, ownerBytes: 0 };
  });
  const planner = new ResourcePlanner(repositoryRoot, {
    readResources: async () => ({ totalMemoryBytes: 16 * GIB, availableMemoryBytes: 12 * GIB, diskTotalBytes: 256 * GIB, diskFreeBytes: 32 * GIB }),
    benchmark: async () => ({ measuredAt: new Date(0).toISOString(), sampleBytes: 4096, memoryBytesPerSecond: 10 * GIB,
      storageBytesPerSecond: 300 * MIB, cacheHit: true, volumeId }),
    deviceTopology: async () => { if (!present) throw new Error("The configured drive disappeared."); return topology; }, spillCapacity: readSpill
  });
  const deviceResources = { version: 1 as const, allocations: [], storageDirectories: [path], allowStorageSpill: true, autoIncreaseStorage: true };
  const config = { ...savedConfig, nativeArchitecture: native, contextWindowTokens: 2048, systemRamMode: "manual" as const,
    systemRamSharePercent: 30, deviceResources };
  const options = savedOptions(root, config), resident = await planner.plan({ brainId, mode: "auto",
    deviceResources: { ...deviceResources, storageDirectories: [], allowStorageSpill: false } }, options);
  const request = { brainId, mode: "extended" as const, requestedContextTokens: String(resident.context.maximumTokens + 4096),
    deviceResources };
  const selected = await planner.planSavedMiniPrimaryKv(request, options);
  expect(selected.blockers).toEqual([]);
  expect(selected).toMatchObject({ allowed: true, offload: { modelSpillBytes: 0, pagedMemoryItems: 0 },
    diskSpace: { maximumWorkingMemorySpillBytes: 0 }, deviceResources: { appliedStorage: { groups: [{ memoryGroupId: "test:external" }] } } });
  expect(selected.context.evidence.contextOffloadBudgetBytes).toBeGreaterThan(0);
  expect((await planner.requireSavedMiniPrimaryKvReview(selected)).selectedStoragePolicySha256).toMatch(/^[a-f0-9]{64}$/);
  expect(readSpill).toHaveBeenCalledWith(request.deviceResources, topology, { brainId });
  present = false;
  await expect(planner.requireSavedMiniPrimaryKvReview(selected)).rejects.toThrow(/drive disappeared/i);
});

it("blocks exact Mini edits below retained input or the normal desktop context floor", async () => {
  const retained = await fixture(true, false, { active: 768, generation: 768, retained: 700 });
  const modern = await fixture(true, false, { born: 2048, active: 4096, generation: 4096 });
  for (const [value, selected, message] of [[retained, 512, /retained/i], [modern, 1024, /2,048-token device baseline/i]] as const) {
    const config = { ...savedConfig, nativeArchitecture: value.native, contextWindowTokens: value.content.config.max_seq_len };
    const plan = await savedPlanner(value.root).plan({ brainId, mode: "manual", requestedContextTokens: String(selected) }, savedOptions(value.root, config));
    expect(plan).toMatchObject({ allowed: false, selectedItems: 128, context: { selectedTokens: selected } });
    expect(plan.blockers.join(" ")).toMatch(message);
  }
});

it("does not authorize a new Mini context that needs RAM unavailable right now", async () => {
  const { root } = await fixture();
  const planner = savedPlanner(root, { availableMemoryBytes: 512 * MIB });
  await expect(planner.plan({ brainId, mode: "auto" }, savedOptions(root)))
    .resolves.toMatchObject({ allowed: true, context: { selectedTokens: 256 }, savedMini: { contextResizable: false } });
  const resized = await planner.plan({ brainId, mode: "manual", requestedContextTokens: "512" }, savedOptions(root));
  expect(resized).toMatchObject({ allowed: false, context: { selectedTokens: 512, evidence: { contextOffloadBudgetBytes: 0 } },
    savedMini: { contextResizable: false } });
  expect(resized.blockers.join(" ")).toMatch(/currently.*RAM/i);
});

it("checks the selected primary pool for the resized Mini snapshot even when it fits CPU RAM", async () => {
  const { root } = await fixture();
  const planner = savedPlanner(root);
  const primary = { storagePoolMode: "manual" as const, storagePoolBytes: String(MIB) };
  await expect(planner.plan({ brainId, mode: "auto", ...primary }, savedOptions(root)))
    .resolves.toMatchObject({ allowed: true, context: { selectedTokens: 256 } });
  const resized = await planner.plan({ brainId, mode: "manual", requestedContextTokens: "4096", ...primary }, savedOptions(root));
  expect(resized).toMatchObject({ allowed: false, context: { selectedTokens: 4096, evidence: { contextOffloadBudgetBytes: 0 } } });
  expect(resized.blockers.join(" ")).toMatch(/storage/i);
});

it("rechecks an explicitly staged offline Mini preference without reporting it as the selected journal", async () => {
  const { root, native } = await fixture(true, false, { born: 2048 });
  const config = { ...savedConfig, nativeArchitecture: native, contextWindowTokens: 4096, workingMemoryMode: "manual" as const };
  await expect(savedPlanner(root).plan({ brainId, mode: "manual", requestedItems: "128", requestedContextTokens: "4096" }, savedOptions(root, config)))
    .resolves.toMatchObject({ allowed: true, mode: "manual", context: { selectedTokens: 4096 },
      savedMini: { currentContextTokens: 2048, neuralEngineVerified: false }, nativeArchitecture: native });
});
