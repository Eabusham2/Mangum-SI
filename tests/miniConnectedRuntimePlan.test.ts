import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { cp, mkdir, mkdtemp, readFile, readdir, realpath, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, dirname, join } from "node:path";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { assertSavedMiniConnectedRuntimePlanCurrent, checkedMiniConnectedRouterGrowth, miniRouterPackedPopulationPlanSha256,
  planSavedMiniConnectedRuntime, readSavedMiniConnectedCheckpoint, readSavedMiniConnectedSource, selectMiniConnectedLearnedRouterGrowth,
  graftMiniConnectedRouterHeaderControls, requireMiniConnectedLearnedRouterTemporalPrefix, stageSavedMiniConnectedCheckpoint,
  type MiniConnectedRccMeasurementTarget } from "../src/main/miniConnectedRuntimePlan";
import { canonicalBasicData } from "../src/main/basicNativeArchitecture";
import { canonicalNativeJsonMember, omitNativeJsonObjectMember, rewriteNativeJsonValues } from "../src/main/nativeJsonValues";
import type { ResourceSnapshot, StorageBenchmark } from "../src/main/resourcePlanner";
import { BrainService } from "../src/main/brainService";
import type { BrainRepository } from "../src/main/brainRepository";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import { DEFAULT_CONFIG } from "../src/shared/types";

const python = process.env.OMNI_MINI_RCC_PYTHON;
const brainId = "saved-connected-mini";
const GiB = 1024 ** 3;
const resources: ResourceSnapshot = { totalMemoryBytes: 16 * GiB, availableMemoryBytes: 14 * GiB,
  diskTotalBytes: 128 * GiB, diskFreeBytes: 80 * GiB, diskBlockSizeBytes: 4096 };
const benchmark: StorageBenchmark = { measuredAt: new Date(0).toISOString(), sampleBytes: 16 * 1024 ** 2,
  storageBytesPerSecond: 512 * 1024 ** 2, memoryBytesPerSecond: 16 * GiB, cacheHit: true };
const measured = async ({ filesystemDeviceId }: MiniConnectedRccMeasurementTarget) => ({ filesystemDeviceId, resources,
  benchmark: { ...benchmark, volumeId: filesystemDeviceId } });
const sha = (bytes: Buffer | string) => createHash("sha256").update(bytes).digest("hex");
const edit = (raw: string, entries: Array<readonly [string[], unknown]>) =>
  rewriteNativeJsonValues(raw, new Map(entries.map(([path, value]) => [JSON.stringify(path), JSON.stringify(value)])));

it("checks the native router growth wire against the independent packed plan signature", () => {
  // Python build_basic_brain_plan(OmniConfig.micro() with five router neurons), append three.
  const original = "3030db816568a8b95e44757083534b2aa919e90c443b4e6f55fd73bdc6b94310";
  const planSha256 = "2feb5315a042d48901637fdedff16503b4a460bda2056652178957a1efe62a68";
  expect(miniRouterPackedPopulationPlanSha256(original, 32, 0, 3)).toBe(planSha256);
  expect(miniRouterPackedPopulationPlanSha256(original, 32, 1, 3)).not.toBe(planSha256);
  const parents = [sha("region one"), sha("region two")];
  const regions = [{ parentRootSha256: parents[0], populations: [{ neurons: 3, planSha256 }] },
    { parentRootSha256: parents[1], populations: [] }];
  const root = { format: "omni-mini-connected-router-growth", version: 1, regions };
  expect(checkedMiniConnectedRouterGrowth(root, parents)).toEqual(root);
  expect(() => checkedMiniConnectedRouterGrowth(root, [...parents].reverse())).toThrow(/ordered original/);
  expect(() => checkedMiniConnectedRouterGrowth({ ...root, regions: regions.map(region => ({ ...region, populations: [] })) }, parents)).toThrow(/empty frontier/);
  const selected = checkedMiniConnectedRouterGrowth(root, parents);
  expect(selectMiniConnectedLearnedRouterGrowth(parents, undefined, selected, [0])).toEqual(selected);
  expect(selectMiniConnectedLearnedRouterGrowth(parents, undefined, selected, [1])).toBeUndefined();
  expect(() => selectMiniConnectedLearnedRouterGrowth(parents, selected, undefined, [0])).toThrow(/cannot replace or remove/);
});

it("refuses Fresh Attention from the fork when a returned router core would replace parent activity", () => {
  const fields = ["population.membrane", "population.spike_count", "synapses.pre_trace", "synapses.post_trace",
    "synapses.plasticity_events", "synapses.decay_cycles", "active_prefix_neurons", "region_ends"];
  const evidence = (prefix: string) => fields.map(name => [`forest.${prefix}.${name}`, sha(`${prefix} original ${name}`)] as const);
  const parent = new Map<string, string>([...evidence("router"), ...evidence("router.growth.0")]);
  const returned = new Map([...parent, ...evidence("router.growth.1")]);
  expect(() => requireMiniConnectedLearnedRouterTemporalPrefix(parent, returned, 1)).not.toThrow();
  for (const field of ["forest.router.population.membrane", "forest.router.growth.0.synapses.post_trace"]) {
    const cleared = new Map(returned).set(field, sha("cleared by the child"));
    expect(() => requireMiniConnectedLearnedRouterTemporalPrefix(parent, cleared, 1)).toThrow(/parent.*router activity/i);
  }
  returned.delete("forest.router.growth.0.region_ends");
  expect(() => requireMiniConnectedLearnedRouterTemporalPrefix(parent, returned, 1)).toThrow(/parent.*router activity/i);
});

it("grafts the selected parent router controls without touching child learned/archive geometry or other seal values", () => {
  const before = sha("fork reset old membrane"), after = sha("retained parent activity"), fresh = sha("appended child activity");
  const original = "forest.router.population.membrane", added = "forest.router.growth.0.population.membrane";
  const control = canonicalBasicData({ [original]: before, [added]: fresh, "forest.decoder.some_tensor": before });
  const entries = { [original]: { dtype: "F32", shape: [2], data_offsets: [0, 8] },
    [added]: { dtype: "F32", shape: [1], data_offsets: [8, 12] }, ["forest.router.output_projection.owner._mini_packed_weights"]:
      { dtype: "U8", shape: [2], data_offsets: [12, 14] } };
  const raw = canonicalBasicData({ ...entries, __metadata__: { format: "omni-mini-native-host-1", plan: sha("true plan"),
    owners: canonicalBasicData({ ["router.output_projection"]: [1, [before]] }), controls: control } }) + "  ";
  const result = graftMiniConnectedRouterHeaderControls(raw, [{ name: original, beforeSha256: before, sha256: after }]);
  expect(Buffer.byteLength(result)).toBe(Buffer.byteLength(raw));
  const { __metadata__: meta, ...actual } = JSON.parse(result), sourceMeta = JSON.parse(raw).__metadata__;
  expect(actual).toEqual(entries);
  expect(meta.plan).toBe(sourceMeta.plan);
  expect(meta.owners).toBe(sourceMeta.owners);
  expect(JSON.parse(meta.controls)).toEqual({ [original]: after, [added]: fresh, "forest.decoder.some_tensor": before });
  expect(() => graftMiniConnectedRouterHeaderControls(raw, [{ name: original, beforeSha256: fresh, sha256: after }])).toThrow(/changed or foreign/);
  expect(() => graftMiniConnectedRouterHeaderControls(raw, [{ name: "forest.decoder.some_tensor", beforeSha256: before, sha256: after }])).toThrow(/changed or foreign/);
});

async function resealRegion(storage: string, index: number, patch?: Record<string, unknown>) {
  const engine = join(storage, "engine"), stage = join(engine, "mini-connected-sources"), manifest = join(stage, "mini-connected-sources.json");
  const descriptor = JSON.parse(await readFile(manifest, "utf8")), original = descriptor.sha256;
  const source = join(stage, "regions", String(index), "engine"), rows: unknown[] = [];
  const walk = async (relative = "") => {
    for (const name of (await readdir(join(source, relative))).sort()) {
      const path = relative ? `${relative}/${name}` : name;
      const info = await readFile(join(source, path)).catch(error => { if (error.code === "EISDIR") return undefined; throw error; });
      if (info) rows.push([path, info.length, sha(info)]);
      else await walk(path);
    }
  };
  await walk();
  Object.assign(descriptor.regions[index], patch, { fileCount: rows.length,
    closureSha256: sha("omni-mini-connected-source-tree-1\0" + rows.map(value => JSON.stringify(value) + "\n").join("")) });
  delete descriptor.sha256;
  descriptor.sha256 = sha(canonicalBasicData(descriptor));
  await writeFile(manifest, JSON.stringify(descriptor));
  const rootPath = join(engine, "brain.json"), selected = JSON.parse(await readFile(rootPath, "utf8"));
  const bank = join(engine, selected.selectedLinkBank.path), bankBytes = await readFile(bank), headerBytes = Number(bankBytes.readBigUInt64LE());
  const header = bankBytes.subarray(8, 8 + headerBytes).toString("utf8");
  expect(header).toContain(original);
  Buffer.from(header.replace(original, descriptor.sha256)).copy(bankBytes, 8);
  await writeFile(bank, bankBytes);
  selected.architectureSha256 = selected.selectedLinkBank.descriptorSha256 = descriptor.sha256;
  selected.selectedLinkBank.sha256 = sha(bankBytes);
  await writeFile(rootPath, JSON.stringify(selected));
}

async function nonfiniteRetainedActivity(storage: string) {
  const source = join(storage, "engine", "mini-connected-sources", "regions", "0", "engine");
  const brain = join(source, "brain.json"), state = join(source, "state");
  const raw = await readFile(brain, "utf8"), root = JSON.parse(raw), pointer = root.mutable_state;
  const previousManifest = await readFile(join(state, pointer.generationManifest), "utf8"), roles = JSON.parse(previousManifest).roles;
  const plasticity = roles.plasticity, bytes = await readFile(join(state, plasticity.path));
  const headerEnd = 8 + Number(bytes.readBigUInt64LE());
  const liquid = JSON.parse(bytes.subarray(8, headerEnd).toString("utf8"))["state.liquid"];
  bytes.writeFloatLE(Number.NaN, headerEnd + liquid.data_offsets[0]);
  const next = { ...plasticity, sha256: sha(bytes), path: `blobs/${sha(bytes)}.safetensors` };
  await writeFile(join(state, next.path), bytes);
  const changed = edit(previousManifest, [[['roles', 'plasticity', 'sha256'], next.sha256], [['roles', 'plasticity', 'path'], next.path]]);
  const generationSha = sha(canonicalNativeJsonMember(`{"body":${omitNativeJsonObjectMember(changed, "contentSha256")}}`, "body"));
  const generation = edit(changed, [[["contentSha256"], generationSha]]), generationManifestSha256 = sha(generation);
  const generationManifest = `generations/${generationSha}/manifest.json`;
  await mkdir(dirname(join(state, generationManifest)));
  await writeFile(join(state, generationManifest), generation);
  const rewritten = edit(raw, [[['mutable_state'], { ...pointer, activeGeneration: generationSha,
    contentSha256: generationSha, generationManifest, generationManifestSha256 }],
    [['mini_application_checkpoint', 'generationSha256'], generationSha], [['files', 'plasticity'], `state/${next.path}`]]);
  await writeFile(brain, rewritten);
  await resealRegion(storage, 0, { rootSha256: sha(rewritten), stateGeneration: generationSha, generationManifestSha256,
    roles: { ...roles, plasticity: next } });
}

describe.skipIf(!python)("private saved Mini format-9 RCC", () => {
  let root: string, native: string, facts: { initial: unknown; current: unknown; retainedBytes: number };
  beforeAll(async () => {
    root = await mkdtemp(join(tmpdir(), "mini-connected-main-rcc-"));
    native = join(root, brainId);
    const run = await promisify(execFile)(python!, ["-B", "tests/fixtures/miniConnectedRuntimePlanBridge.py", root], {
      cwd: process.cwd(), env: { ...process.env, PYTHONPATH: [process.cwd(), join(process.cwd(), "engine"), process.env.PYTHONPATH].filter(Boolean).join(delimiter),
        OMP_NUM_THREADS: "1", OPENBLAS_NUM_THREADS: "1" }, timeout: 50_000
    });
    facts = JSON.parse(run.stdout.trim());
  }, 60_000);
  afterAll(async () => { if (root) await rm(root, { recursive: true, force: true }); });
  const clone = async (name: string) => {
    const target = join(root, name, brainId);
    await mkdir(dirname(target));
    await cp(native, target, { recursive: true });
    return target;
  };

  it("stages only the actual selected Mini checkpoint and preserves its original Root", async () => {
    const source = await clone("recovery-source"), unrelated = join(source, "engine", "not-selected.txt");
    await writeFile(unrelated, "not part of the native checkpoint");
    const parent = join(root, "recovery-stage"); await mkdir(parent);
    const destination = join(parent, brainId), checkDisk = vi.fn(async (_bytes: number) => undefined);
    const sourceRoot = await readFile(join(source, "engine", "brain.json"));
    const expected = await readSavedMiniConnectedCheckpoint(source, brainId);
    await expect(stageSavedMiniConnectedCheckpoint(source, brainId, destination, { checkDisk })).resolves.toEqual(expected);
    expect(await readSavedMiniConnectedCheckpoint(destination, brainId)).toEqual(expected);
    await expect(readFile(join(destination, "engine", "not-selected.txt"))).rejects.toMatchObject({ code: "ENOENT" });
    expect(await readFile(join(source, "engine", "brain.json"))).toEqual(sourceRoot);
    expect(await readFile(unrelated, "utf8")).toBe("not part of the native checkpoint");
    expect(checkDisk).toHaveBeenCalled();
    await expect(stageSavedMiniConnectedCheckpoint(source, brainId, destination)).rejects.toMatchObject({ code: "EEXIST" });
    expect(await readSavedMiniConnectedCheckpoint(destination, brainId)).toEqual(expected);
    const refused = join(root, "refused-stage"); await mkdir(refused);
    let writes = 0;
    await expect(stageSavedMiniConnectedCheckpoint(source, brainId, join(refused, brainId), {
      checkDisk: async () => { if (++writes === 4) throw new Error("Fixture disk refusal"); }
    })).rejects.toThrow("Fixture disk refusal");
    expect(await readdir(refused)).toEqual([]);
    expect(await readSavedMiniConnectedCheckpoint(source, brainId)).toEqual(expected);
  });

  it.each([false, true])("recognizes the selected Connected Mini checkpoint without a legacy tensor manifest (resident: %s)", async resident => {
    const storage = await clone(`checkpoint-${resident}`), path = join(storage, "engine", "brain.json");
    const actual = await readFile(path), { architectureSha256, selectedLinkBank, selectedRegions, applicationState } = JSON.parse(actual.toString("utf8"));
    const operationId = "connected-mini-checkpoint";
    const native = await readSavedMiniConnectedSource(storage, brainId);
    const wire = { format: "omni-neural-checkpoint", formatVersion: 5, brainId, operationId, snapshotCreated: false, committed: true,
      createdAt: new Date(0).toISOString(), metadataSha256: sha(actual), connectedMini: { architectureSha256, selectedLinkBank, selectedRegions, applicationState } };
    const request = vi.fn(async () => { if (!resident) throw new Error("A cold checkpoint must not load a Worker"); return wire; });
    const instanceStatus = vi.fn(async () => ({ brainId, learnedRuntimeResident: resident }));
    const repository = { root, configureUltraPortability: vi.fn(), brainDirectory: () => storage,
      get: async () => ({ config: { ...DEFAULT_CONFIG, architectureChoice: "mini", nativeArchitecture: native.descriptor } }),
      admitMetadataTransfer: async () => undefined } as unknown as BrainRepository;
    const service = new BrainService(repository, { request, instanceStatus } as unknown as EngineSupervisor);
    await expect(service.flushNeuralCheckpoint(brainId, operationId)).resolves.toEqual({ ...wire, createdAt: expect.any(String) });
    expect(request).toHaveBeenCalledTimes(resident ? 1 : 0);
    expect(await readFile(path)).toEqual(actual);
    if (resident) wire.connectedMini.selectedLinkBank = { ...selectedLinkBank, sha256: "f".repeat(64) };
    else instanceStatus.mockResolvedValueOnce({ brainId, learnedRuntimeResident: false }).mockResolvedValueOnce({ brainId, learnedRuntimeResident: true });
    await expect(service.flushNeuralCheckpoint(brainId, operationId)).rejects.toThrow(resident ? /differs.*selected/i : /became resident/i);
  });

  it("prices the real selected LittleBit graph and exactly retained files without staging or a Worker grant", async () => {
    const engine = join(native, "engine"), saved = await readFile(join(engine, "brain.json"));
    const names = (await readdir(engine)).sort();
    const result = await planSavedMiniConnectedRuntime(native, brainId, {}, measured);
    expect(result).toMatchObject({ eligible: true, workerAdmissionIssued: false, readOnly: true, executionDevice: "cpu",
      eligibilityScope: "cpu-rcc-only", installationSourceFencesVerified: false,
      selectedRootSha256: sha(saved), contextTokens: 256, workingMemoryItems: 256, retainedRegionBytes: facts.retainedBytes,
      linkBank: { packedLearnedStateBytes: 2385, trainingMasterBytes: 26024 },
      geometry: { attentionLayers: 2, kvBytesPerToken: 640 },
      regions: [{ width: 32, source: "overlay" }, { width: 48, source: "overlay" }] });
    expect(result.rcc.allowed).toBe(true);
    expect(result.rcc.sliderMaximumItems).toBe(256);
    expect(result.rcc.suitableRange).toEqual({ minimumItems: 256, autoItems: 256, maximumItems: 256, extendedItems: 256 });
    expect(result.rcc.offload).toMatchObject({ required: false, pagedMemoryItems: 0, modelSpillBytes: 0, memorySpillBytes: 0, contextSpillBytes: 0 });
    expect(result.packedLearnedStateBytes).toBe(result.regions.reduce((n, region) => n + region.packedLearnedStateBytes, 2385));
    expect(result.trainingMasterBytes).toBe(result.regions.reduce((n, region) => n + region.trainingMasterBytes, 26024));
    await expect(assertSavedMiniConnectedRuntimePlanCurrent(result)).resolves.toBeUndefined();
    await expect(assertSavedMiniConnectedRuntimePlanCurrent({ ...result })).rejects.toThrow(/original Main review/i);
    expect(Object.isFrozen(result.rcc.resources)).toBe(true);
    expect(Object.isFrozen(result.geometry.leaves[0])).toBe(true);
    expect(await readFile(join(engine, "brain.json"))).toEqual(saved);
    expect((await readdir(engine)).sort()).toEqual(names);
  });

  it("preserves the original mounts without overlays and accounts for a later learned owner only when selected", async () => {
    const target = await clone("without-overlays");
    await writeFile(join(target, "engine", "brain.json"), JSON.stringify(facts.initial));
    const older = await planSavedMiniConnectedRuntime(target, brainId, {}, measured);
    const selected = await planSavedMiniConnectedRuntime(native, brainId, {}, measured);
    expect(older.regions.map(item => item.source)).toEqual(["retained", "retained"]);
    expect(selected.regions[0]!.packedLearnedStateBytes).toBeGreaterThan(older.regions[0]!.packedLearnedStateBytes);
    expect(selected.regions[0]!.trainingMasterBytes).toBeGreaterThan(older.regions[0]!.trainingMasterBytes);
    expect(selected.regions[1]!.packedLearnedStateBytes).toBe(older.regions[1]!.packedLearnedStateBytes);
    expect(selected.retainedRegionBytes).toBe(older.retainedRegionBytes);
  });

  it("witnesses engine-written application state and budgets a separate simultaneous writable SQLite restore", async () => {
    const engine = join(native, "engine"), metadata = await readFile(join(engine, "brain.json"), "utf8");
    const state = JSON.parse(metadata).applicationState as Record<string, { path: string; bytes: number; sha256: string }>;
    const actual = await Promise.all(Object.values(state).map(record => readFile(join(engine, record.path))));
    const bytes = actual.reduce((total, file) => total + file.length, 0);
    expect(bytes).toBeGreaterThan(0);
    const oldRoot = await clone("without-application-state");
    await writeFile(join(oldRoot, "engine", "brain.json"), omitNativeJsonObjectMember(metadata, "applicationState"));
    const retained = await planSavedMiniConnectedRuntime(oldRoot, brainId, {}, measured);
    const reviewed = await planSavedMiniConnectedRuntime(native, brainId, {}, measured);
    expect(reviewed.eligible).toBe(true);
    expect(reviewed.applicationState).toEqual(state);
    expect(reviewed.applicationStateRestoreBytes).toBe(bytes);
    expect(reviewed.selectedRoleBytes).toBe(retained.selectedRoleBytes);
    expect(reviewed.trainingMasterBytes).toBe(retained.trainingMasterBytes);
    expect(reviewed.rcc.diskSpace.operationWriteBytes).toBe(retained.rcc.diskSpace.operationWriteBytes + bytes);
    expect(reviewed.rcc.diskSpace.projectedRemainingBytes).toBe(retained.rcc.diskSpace.projectedRemainingBytes - bytes);
    const available = reviewed.rcc.diskSpace.checkpointBytes + bytes - 1;
    const lowDisk = async (target: MiniConnectedRccMeasurementTarget) => ({ ...await measured(target), resources: { ...resources, diskFreeBytes: available } });
    expect((await planSavedMiniConnectedRuntime(oldRoot, brainId, {}, lowDisk)).eligible).toBe(true);
    const constrained = await planSavedMiniConnectedRuntime(native, brainId, {}, lowDisk);
    expect(constrained.eligible).toBe(false);
    expect(constrained.rcc.diskSpace.paused).toBe(true);
    expect(constrained.blockers.join(" ")).toMatch(/writable.*SQLite/i);
    expect(await readFile(join(engine, "brain.json"), "utf8")).toBe(metadata);
  });

  it.each(["mixed cohort", "sidecar", "corrupt payload"])("refuses selected application SQLite with a %s", async change => {
    const storage = await clone(`application-${change}`), engine = join(storage, "engine"), root = join(engine, "brain.json");
    const selected = JSON.parse(await readFile(root, "utf8")), record = selected.applicationState.working;
    const path = join(engine, record.path);
    if (change === "mixed cohort") {
      record.path = `mini-connected-state/${"f".repeat(32)}/working.sqlite3`;
      await mkdir(dirname(join(engine, record.path)), { recursive: true });
      await cp(path, join(engine, record.path));
      await writeFile(root, JSON.stringify(selected));
    } else if (change === "sidecar") await writeFile(path + "-wal", Buffer.alloc(0));
    else {
      const changed = await readFile(path); changed[changed.length - 1] = changed[changed.length - 1]! ^ 1;
      await writeFile(path, changed);
    }
    const expected = change === "mixed cohort" ? /application SQLite.*cohort/i : change === "sidecar" ? /application SQLite.*sidecar/i : /application SQLite.*checksum/i;
    await expect(planSavedMiniConnectedRuntime(storage, brainId, {}, measured)).rejects.toThrow(expected);
  });

  it("invalidates an original plan when only a selected application SQLite file changes", async () => {
    const storage = await clone("application-changed"), engine = join(storage, "engine");
    const selected = JSON.parse(await readFile(join(engine, "brain.json"), "utf8"));
    const plan = await planSavedMiniConnectedRuntime(storage, brainId, {}, measured);
    const path = join(engine, selected.applicationState.replay.path), changed = await readFile(path);
    changed[changed.length - 1] = changed[changed.length - 1]! ^ 1;
    await writeFile(path, changed);
    await expect(assertSavedMiniConnectedRuntimePlanCurrent(plan)).rejects.toThrow(/changed/i);
  });

  it("leaves fixed geometry locked under temporary measured CPU RAM pressure", async () => {
    const pressure = await planSavedMiniConnectedRuntime(native, brainId, {}, async target => ({ ...await measured(target),
      resources: { ...resources, availableMemoryBytes: 128 * 1024 ** 2 } }));
    expect(pressure.eligible).toBe(false);
    expect(pressure.rcc.allowed).toBe(false);
    expect(pressure.blockers.join(" ")).toMatch(/currently available.*RAM|RAM.*currently available/i);
    expect(pressure.contextTokens).toBe(256);
    expect(pressure.workingMemoryItems).toBe(256);
    expect(pressure.workerAdmissionIssued).toBe(false);
  });

  it("accounts for equal-share regional paging without shrinking the wider original host", async () => {
    const result = await planSavedMiniConnectedRuntime(native, brainId, {}, measured);
    const largerHost = result.regions[1]!;
    const roleBytes = largerHost.packedLearnedStateBytes + largerHost.trainingMasterBytes;
    // Two equally provisioned regional pagers and the matching root envelope
    // cannot be budgeted lower than four times the wider host's core payload.
    expect(result.minimumSplitPagerReservationBytes).toBeGreaterThanOrEqual(4 * roleBytes);
    expect(result.requiredCurrentRamBytes).toBeGreaterThanOrEqual(result.minimumSplitPagerReservationBytes);
  });

  it("admits the stocked full-prompt routing tensors across both real regions", async () => {
    const result = await planSavedMiniConnectedRuntime(native, brainId, {}, measured);
    // Native fixture widths 32/48, FF 64/96, 32 live workspace slots in
    // each, and 261 logits. The checked stock full-output CPU shapes use
    // 41,000 + 60,456 regional bytes and 3,840 joined bytes per position.
    expect(result.contextTokens).toBe(256);
    expect(result.pagerFloor.tileBytes).toBeGreaterThanOrEqual(26_955_776);
    expect(result.eligible).toBe(true);
  });

  it("does not use a foreign device or external spill as additional capacity", async () => {
    await expect(planSavedMiniConnectedRuntime(native, brainId, { executionDevice: "cuda:0" }, measured)).rejects.toThrow(/CPU/i);
    await expect(planSavedMiniConnectedRuntime(native, brainId, { deviceResources: { version: 1, allocations: [],
      storageDirectories: ["unowned"], allowStorageSpill: true, autoIncreaseStorage: false } }, measured)).rejects.toThrow(/spill|CPU/i);
    await expect(planSavedMiniConnectedRuntime(native, brainId, { cpuHotBytes: 1 } as never, measured)).rejects.toThrow(/caller.*worker numbers/i);
  });

  it("locks a reviewed manual primary-storage ceiling rather than drawing from unrelated free disk", async () => {
    const constrained = await planSavedMiniConnectedRuntime(native, brainId, { storagePoolMode: "manual", storagePoolBytes: 32 * 1024 }, measured);
    expect(constrained.eligible).toBe(false);
    expect(constrained.contextTokens).toBe(256);
    expect(constrained.rcc.resources.storagePoolMode).toBe("manual");
    expect(constrained.rcc.resources.sharedStoragePoolBytes).toBe(32 * 1024);
  });

  it("requires the filesystem measurement and benchmark to bind the canonical engine volume", async () => {
    await expect(planSavedMiniConnectedRuntime(native, brainId, {}, async target => {
      expect(target.engineDirectory).toBe(await realpath(join(native, "engine")));
      return { ...await measured(target), filesystemDeviceId: "different-volume" };
    })).rejects.toThrow(/selected primary engine volume/i);
    await expect(planSavedMiniConnectedRuntime(native, brainId, {}, async target => ({ ...await measured(target),
      benchmark: { ...benchmark, volumeId: "other-benchmark-volume" } }))).rejects.toThrow(/selected primary engine volume/i);
  });

  it("refuses a valid but mixed-cohort regional activity file", async () => {
    const storage = await clone("mixed-overlays"), engine = join(storage, "engine"), path = join(engine, "brain.json");
    const selected = JSON.parse(await readFile(path, "utf8"));
    const activity = selected.selectedRegions[1].activity, original = join(engine, activity.path);
    activity.path = `mini-connected-live/${"f".repeat(32)}/1-activity.safetensors`;
    await mkdir(dirname(join(engine, activity.path)), { recursive: true });
    await cp(original, join(engine, activity.path));
    await writeFile(path, JSON.stringify(selected));
    await expect(planSavedMiniConnectedRuntime(storage, brainId, {}, measured)).rejects.toThrow(/save cohort/i);
  });

  it("checks the retained tree beyond native factors and refuses an altered SQLite image", async () => {
    const storage = await clone("corrupt-retained"), engine = join(storage, "engine");
    const replay = join(engine, "mini-connected-sources", "regions", "1", "engine", "state", "replay.sqlite3");
    const changed = await readFile(replay); changed[changed.length - 1] = changed[changed.length - 1]! ^ 1;
    await writeFile(replay, changed);
    await expect(planSavedMiniConnectedRuntime(storage, brainId, {}, measured)).rejects.toThrow(/retained.*seal|closure.*checksum/i);
  });

  it.each(["missing replay", "live WAL"])("refuses a self-consistently resealed native source with %s", async change => {
    const storage = await clone(change), engine = join(storage, "engine");
    const path = join(engine, "mini-connected-sources", "regions", "1", "engine", "state", "replay.sqlite3");
    if (change === "missing replay") await rm(path);
    else await writeFile(path + "-wal", Buffer.alloc(0));
    await resealRegion(storage, 1);
    await expect(planSavedMiniConnectedRuntime(storage, brainId, {}, measured)).rejects.toThrow(/retained.*SQLite|retained.*sidecar/i);
  });

  it("refuses resealed non-finite original liquid activity when there is no live overlay", async () => {
    const storage = await clone("nonfinite-original"), path = join(storage, "engine", "brain.json");
    await writeFile(path, JSON.stringify(facts.initial));
    await nonfiniteRetainedActivity(storage);
    await expect(planSavedMiniConnectedRuntime(storage, brainId, {}, measured)).rejects.toThrow(/liquid.*not finite/i);
  });

  it("refuses an owned link bank whose enclosing file hash was refreshed after corrupting a LittleBit stream", async () => {
    const storage = await clone("foreign-bank"), engine = join(storage, "engine"), path = join(engine, "brain.json");
    const selected = JSON.parse(await readFile(path, "utf8")), bank = join(engine, selected.selectedLinkBank.path);
    const changed = await readFile(bank); changed[changed.length - 1] = changed[changed.length - 1]! ^ 1;
    selected.selectedLinkBank.sha256 = sha(changed);
    await writeFile(bank, changed);
    await writeFile(path, JSON.stringify(selected));
    await expect(planSavedMiniConnectedRuntime(storage, brainId, {}, measured)).rejects.toThrow(/link.*owner.*checksum/i);
  });

  it.skipIf(process.platform === "win32")("refuses linked scope even when it points to the same valid bank bytes", async () => {
    const storage = await clone("linked-bank"), engine = join(storage, "engine");
    const real = join(engine, "mini-connected-banks");
    await rm(real, { recursive: true });
    await symlink(join(native, "engine", "mini-connected-banks"), real, "dir");
    await expect(planSavedMiniConnectedRuntime(storage, brainId, {}, measured)).rejects.toThrow(/linked|symbolic/i);
  });

  it("does not issue a plan for a Root that changed while measuring and rejects a stale original plan", async () => {
    const storage = await clone("changing-root"), path = join(storage, "engine", "brain.json");
    const old = await planSavedMiniConnectedRuntime(storage, brainId, {}, measured);
    await expect(planSavedMiniConnectedRuntime(storage, brainId, {}, async target => {
      await writeFile(path, JSON.stringify(facts.initial));
      return measured(target);
    })).rejects.toThrow(/changed/i);
    await expect(assertSavedMiniConnectedRuntimePlanCurrent(old)).rejects.toThrow(/changed/i);
  });

  it.skipIf(process.platform === "win32")("fences a retargeted ancestor alias while retaining the exact canonical storage identity", async () => {
    const first = await clone("first-alias"), second = await clone("second-alias"), alias = join(root, "ancestor-alias");
    await symlink(dirname(first), alias, "dir");
    const requested = join(alias, brainId);
    const result = await planSavedMiniConnectedRuntime(requested, brainId, {}, measured);
    await expect(planSavedMiniConnectedRuntime(requested, brainId, {}, async target => {
      await rm(alias);
      await symlink(dirname(second), alias, "dir");
      return measured(target);
    })).rejects.toThrow(/changed/i);
    expect(result.storageDirectory).toBe(await realpath(first));
    await expect(assertSavedMiniConnectedRuntimePlanCurrent(result)).rejects.toThrow(/changed/i);
  });
});
