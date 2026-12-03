import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { expect, it } from "vitest";
import { architectureChoiceLabel, brainArchitectureChoice, requireSameMergeArchitecture } from "../src/shared/brainArchitecture";
import { requireWorkingMemoryPlanRequest } from "../src/main/resourcePlanRequest";
import { GIB, MIB, ResourcePlanner } from "../src/main/resourcePlanner";
import { makeMiniNativeArchitecture, miniFactorLayout, validateMiniNativeArchitectureDescriptor } from "../src/main/miniNativeArchitecture";
import { validateFullMergeReview } from "../src/main/fullMergeHost";
import { FullBrainMergeCoordinator } from "../src/main/fullBrainMerge";
import { DEFAULT_CONFIG } from "../src/shared/types";
import { currentBuilderResourcePlan } from "../src/renderer/src/builderArchitecture";

const miniPlanner = () => new ResourcePlanner("/unused-mini-planner", {
  readResources: async () => ({ totalMemoryBytes: 16 * GIB, availableMemoryBytes: 14 * GIB,
    diskTotalBytes: 256 * GIB, diskFreeBytes: 24 * GIB }),
  benchmark: async () => ({ measuredAt: "2026-11-07T00:00:00.000Z", sampleBytes: 4 * MIB,
    memoryBytesPerSecond: 12 * GIB, storageBytesPerSecond: 300 * MIB, cacheHit: true })
});

it("classifies the Mini descriptor independently of obsolete choices and hardware", () => {
  const fresh = { architectureChoice: "basic", nativeArchitecture: { formatVersion: 8 } };
  const connected = { config: { architecture_choice: "standard", native_architecture: { formatVersion: 9 } } };
  expect(brainArchitectureChoice(fresh)).toBe("mini");
  expect(brainArchitectureChoice(connected)).toBe("mini");
  expect(architectureChoiceLabel(brainArchitectureChoice(connected))).toBe("Mini");
  expect(requireSameMergeArchitecture([fresh, connected], { architectureChoice: "mini", hardwareTier: "micro" })).toBe("mini");
  expect(() => requireSameMergeArchitecture([fresh, { nativeArchitecture: { formatVersion: 6 } }])).toThrow("Mini with Mini");
  expect(() => requireSameMergeArchitecture([fresh, connected], { architectureChoice: "basic" })).toThrow("parents’ Mini architecture");
});

it("preserves explicit Mini in the Main resource-request parser", () => {
  expect(requireWorkingMemoryPlanRequest({ mode: "auto", architectureChoice: "mini" }).architectureChoice).toBe("mini");
});

it.each(["micro", "personal", "gpu", "workstation", undefined] as const)(
"uses the same pooled Mini birth for detected hardware %s", async hardwareTier => {
  const plan = await miniPlanner().plan({ mode: "manual", architectureChoice: "mini", hardwareTier,
    requestedItems: "32", requestedContextTokens: "2048", systemRamMode: "manual", systemRamSharePercent: 30,
    storagePoolMode: "manual", storagePoolBytes: String(3 * GIB), acceleratorAvailable: true }, { enforceContextFloor: true });
  expect({ allowed: plan.allowed, blockers: plan.blockers }).toEqual({ allowed: true, blockers: [] });
  expect(plan.nativeArchitecture).toMatchObject({ hardwareTier: "workstation",
    runtimeProfile: "native-mini-littlebit-f16-pooled-v1", shape: { dModel: 192, layers: 6 },
    sizing: { artifactPayloadBytes: 238_213 } });
  expect(plan.context.selectedTokens).toBe(2048);
  expect(plan.context.evidence.acceleratorAvailable).toBe(false);
  expect(plan.buildHeadroom?.allowed).toBe(true);
});

it("refuses an undersized Mini allocation instead of offering a smaller preset", async () => {
  const plan = await miniPlanner().plan({ mode: "manual", architectureChoice: "mini", hardwareTier: "micro",
    requestedItems: "32", requestedContextTokens: "2048", storagePoolMode: "manual", storagePoolBytes: "1" },
  { enforceContextFloor: true });
  expect(plan.allowed).toBe(false);
  expect(plan.nativeArchitecture).toMatchObject({ hardwareTier: "workstation",
    runtimeProfile: "native-mini-littlebit-f16-pooled-v1", shape: { dModel: 192, layers: 6 } });
});

it("keeps Mini Build on CPU when a compatible chat GPU is explicitly selected", async () => {
  const planner = miniPlanner();
  const request = { mode: "manual", architectureChoice: "mini", requestedItems: "32", requestedContextTokens: "2048",
    systemRamMode: "manual", systemRamSharePercent: 30, storagePoolMode: "manual", storagePoolBytes: String(3 * GIB) } as const;
  const settings = (deviceId: string, autoIncrease = false) => ({
    version: 1 as const, allocations: [{ deviceId, enabled: true, mode: "manual" as const, percent: 50, autoIncrease }],
    allowStorageSpill: false, autoIncreaseStorage: false, storageDirectories: []
  });
  for (const id of ["mps:0", "cuda:GPU-12345678-1234-abcd-7890-123456789abc", "tpu:0"]) {
    const actual = await planner.plan({ ...request, deviceResources: settings(id) });
    expect({ allowed: actual.allowed, blockers: actual.blockers }).toEqual({ allowed: true, blockers: [] });
    expect(actual.context.evidence.acceleratorAvailable).toBe(false);
  }
  for (const value of [settings("cuda:0"), settings("tpu:0", true), settings("mps:0", true)]) {
    expect((await planner.plan({ ...request, deviceResources: value })).allowed).toBe(false);
  }
});

it("builds a larger resident Mini selection on Extended and rechecks the same born geometry", async () => {
  const planner = miniPlanner();
  const selection = { architectureChoice: "mini", hardwareTier: "micro",
    systemRamMode: "manual", systemRamSharePercent: 30 } as const;
  const options = { enforceContextFloor: true };
  const auto = await planner.plan({ ...selection, mode: "auto" }, options);
  const extended = await planner.plan({ ...selection, mode: "extended" }, options);
  expect(extended).toMatchObject({ allowed: true, mode: "extended", blockers: [],
    offload: { required: false }, resources: { configuredMemorySpillBytes: 0 },
    context: { evidence: { contextOffloadBudgetBytes: 0, acceleratorAvailable: false } } });
  expect(extended.selectedItems).toBeGreaterThan(auto.selectedItems);
  expect(extended.context.selectedTokens).toBeGreaterThan(auto.context.selectedTokens);
  expect(extended.nativeArchitecture).toMatchObject({ formatVersion: 8, architectureChoice: "mini",
    shape: { workingMemoryItems: extended.selectedItems, maxSequenceLength: extended.context.selectedTokens } });
  expect(extended.nativeArchitecture?.sha256).not.toBe(auto.nativeArchitecture?.sha256);
  const config = { ...DEFAULT_CONFIG, ...selection, workingMemoryMode: "extended" as const, extendedWorkingMemory: true,
    nativeArchitecture: extended.nativeArchitecture, workingMemorySlots: extended.selectedItems,
    contextWindowTokens: extended.context.selectedTokens, memoryOffloadBytes: 0, contextOffloadBudgetBytes: 0,
    storagePoolBytes: extended.resources.sharedStoragePoolBytes };
  await expect(planner.planPendingMiniBuild(config, 0)).resolves.toMatchObject({ allowed: true,
    nativeArchitecture: extended.nativeArchitecture, selectedItems: extended.selectedItems,
    context: { selectedTokens: extended.context.selectedTokens } });
  await expect(planner.planPendingMiniBuild({ ...config, extendedWorkingMemory: false }, 0)).rejects.toThrow(/exact.*geometry|policy/i);
});

it("jointly admits Extended Mini context and its exact training spill without changing the retry shape", async () => {
  let measuredGiB = 16;
  const planner = new ResourcePlanner("/unused-mini-primary-build", {
    readResources: async () => ({ totalMemoryBytes: measuredGiB * GIB, availableMemoryBytes: (measuredGiB - 2) * GIB,
      diskTotalBytes: 256 * GIB, diskFreeBytes: 24 * GIB }),
    benchmark: async () => ({ measuredAt: new Date(0).toISOString(), sampleBytes: 4 * MIB,
      memoryBytesPerSecond: 12 * GIB, storageBytesPerSecond: 768 * MIB, cacheHit: true }),
  });
  const request = { mode: "extended", architectureChoice: "mini", hardwareTier: "micro",
    systemRamMode: "manual", systemRamSharePercent: 30 } as const;
  const planningOptions = { enforceContextFloor: true };
  const deviceResources = { version: 1 as const, allocations: [], storageDirectories: [],
    allowStorageSpill: true, autoIncreaseStorage: false };
  const resident = await planner.plan(request, planningOptions);
  const proposed = await planner.plan({ ...request, deviceResources }, planningOptions);
  expect(proposed, proposed.blockers.join(" ")).toMatchObject({
    allowed: true, mode: "extended", offload: { modelSpillBytes: 0, pagedMemoryItems: 0 },
    context: { evidence: { acceleratorAvailable: false } }, buildHeadroom: { allowed: true },
  });
  expect(proposed.context.selectedTokens).toBeGreaterThanOrEqual(proposed.context.floorTokens);
  expect(proposed.context.selectedTokens).toBeLessThan(resident.context.selectedTokens);
  expect(proposed.nativeArchitecture).toMatchObject({ formatVersion: 8, shape: {
    workingMemoryItems: proposed.selectedItems, maxSequenceLength: proposed.context.selectedTokens,
  } });
  const coldBytes = proposed.context.evidence.contextOffloadBudgetBytes!, training = planner.requireMiniTrainingSpillPlan(proposed)!;
  expect(training).toBeDefined();
  const native = proposed.nativeArchitecture!;
  if (native.formatVersion !== 8) throw new Error("Expected the exact solo Mini birth.");
  const shape = native.shape;
  const graphBytes = proposed.context.selectedTokens * (48 * shape.dModel + 4 * (32 * shape.dModel + 8 * shape.feedForward +
    2 * shape.vocabSize + 8 * Math.min(256, shape.workspaceLatents) * shape.dModel));
  expect(training.activationStorageBytes).toBe(Math.ceil((16 * native.sizing.trainingMasterBytes + 2 * graphBytes) / 65536) * 65536);
  expect(training.maximumOperatorRamBytes + training.workingRamBytes).toBeLessThan(proposed.resources.systemRamBudgetBytes);
  const spillBytes = coldBytes + training.modelStorageBytes + training.privateStorageBytes + training.activationStorageBytes;
  expect(proposed.diskSpace.maximumWorkingMemorySpillBytes).toBe(spillBytes);
  for (const pool of proposed.buildHeadroom!.pools) {
    expect(pool.requiredCapacityBytes).toBe(Math.ceil(pool.estimatedBytes * 11 / 10));
    expect(pool.requiredCapacityBytes).toBeLessThanOrEqual(pool.selectedCapacityBytes);
  }
  const config = { ...DEFAULT_CONFIG, ...request, deviceResources, workingMemoryMode: "extended" as const,
    extendedWorkingMemory: true, nativeArchitecture: proposed.nativeArchitecture,
    workingMemorySlots: proposed.selectedItems, contextWindowTokens: proposed.context.selectedTokens,
    memoryOffloadBytes: proposed.resources.configuredMemorySpillBytes, contextOffloadBudgetBytes: coldBytes,
    storagePoolBytes: proposed.resources.sharedStoragePoolBytes };
  const retry = await planner.planPendingMiniBuild(config, 0);
  expect(retry, retry.blockers.join(" ")).toMatchObject({ allowed: true, nativeArchitecture: proposed.nativeArchitecture,
    selectedItems: proposed.selectedItems, context: { selectedTokens: proposed.context.selectedTokens,
      evidence: { contextOffloadBudgetBytes: coldBytes } }, diskSpace: { maximumWorkingMemorySpillBytes: spillBytes } });
  await expect(planner.planPendingMiniBuild({ ...config, deviceResources: { ...deviceResources, allowStorageSpill: false } }, 0))
    .rejects.toThrow(/primary|spill|storage/i);
  measuredGiB = 20;
  await expect(planner.planPendingMiniBuild(config, 0)).resolves.toMatchObject({
    allowed: true, nativeArchitecture: proposed.nativeArchitecture, context: { selectedTokens: proposed.context.selectedTokens,
      evidence: { contextOffloadBudgetBytes: coldBytes } },
  });
  measuredGiB = 12;
  const tighter = await planner.planPendingMiniBuild(config, 0);
  expect(tighter.allowed).toBe(false);
  expect(tighter.nativeArchitecture).toEqual(proposed.nativeArchitecture);
  expect(tighter.blockers.join(" ")).toMatch(/RAM|original.*without resizing/i);
});

it.each(["auto", "extended"] as const)("seals a jointly feasible %s context for every Mini BPW without a feedback oscillation", async mode => {
  const planner = miniPlanner();
  for (const miniBpw of ["0.10", "0.30", "0.55"] as const) {
    const plan = await planner.plan({ architectureChoice: "mini", mode, miniBpw,
      systemRamMode: "manual", systemRamSharePercent: 30,
      deviceResources: { version: 1, allocations: [], storageDirectories: [], allowStorageSpill: true, autoIncreaseStorage: false } });
    expect(plan.allowed, plan.blockers.join(" ")).toBe(true);
    expect(plan.context.selectedTokens).toBeGreaterThanOrEqual(plan.context.floorTokens);
    expect(plan.nativeArchitecture?.shape).toMatchObject({ dModel: 192, layers: 6,
      workingMemoryItems: plan.selectedItems, maxSequenceLength: plan.context.selectedTokens });
    expect(plan.buildHeadroom?.pools.every(pool => pool.fits && pool.requiredCapacityBytes <= pool.selectedCapacityBytes)).toBe(true);
  }
});

it("rejects an explicit Mini context whose full QAT operator cannot fit instead of sealing a smaller request", async () => {
  const plan = await miniPlanner().plan({ architectureChoice: "mini", mode: "manual", requestedItems: "524288",
    requestedContextTokens: "8192", systemRamMode: "manual", systemRamSharePercent: 30,
    deviceResources: { version: 1, allocations: [], storageDirectories: [], allowStorageSpill: true, autoIncreaseStorage: false } });
  expect(plan.allowed).toBe(false);
  expect(plan.nativeArchitecture?.shape).toMatchObject({ dModel: 192, layers: 6, workingMemoryItems: 524288, maxSequenceLength: 8192 });
  expect(plan.blockers.join(" ")).toMatch(/RAM|live neural tile/i);
});

it("keeps an explicit Manual context while admitting its resource-derived learned workspace", async () => {
  const plan = await miniPlanner().plan({ architectureChoice: "mini", mode: "manual", requestedContextTokens: "2048",
    systemRamMode: "manual", systemRamSharePercent: 30,
    deviceResources: { version: 1, allocations: [], storageDirectories: [], allowStorageSpill: true, autoIncreaseStorage: false } });
  expect(plan.allowed, plan.blockers.join(" ")).toBe(true);
  expect(plan.context.selectedTokens).toBe(2048);
  expect(plan.nativeArchitecture?.shape).toMatchObject({ dModel: 192, layers: 6,
    workingMemoryItems: plan.selectedItems, maxSequenceLength: 2048 });
});

it("makes new Workstation Mini plans fit the pooled 0.30 BPW weight target without changing existing layouts", async () => {
  const plan = await miniPlanner().plan({ mode: "manual", architectureChoice: "mini", hardwareTier: "workstation",
    requestedItems: "32", requestedContextTokens: "2048", systemRamMode: "manual", systemRamSharePercent: 30,
    storagePoolMode: "manual", storagePoolBytes: String(3 * GIB) }, { enforceContextFloor: true });
  expect({ allowed: plan.allowed, blockers: plan.blockers }).toEqual({ allowed: true, blockers: [] });
  const selected = plan.nativeArchitecture;
  expect(selected).toMatchObject({
    formatVersion: 8, architectureChoice: "mini", runtimeProfile: "native-mini-littlebit-f16-pooled-v1",
    shape: { dModel: 192, layers: 6, workingMemoryItems: 32, maxSequenceLength: 2048 },
    sizing: { logicalWeightCount: 6_353_599, referenceBudgetBytes: 238_259 }
  });
  if (selected?.formatVersion !== 8) throw new Error("The current Build did not select Mini.");
  const legacy = makeMiniNativeArchitecture(selected.shape, "workstation");
  expect(legacy.runtimeProfile).toBe("native-mini-littlebit-f16-v1");
  expect(legacy.sizing.artifactPayloadBytes).toBe(289_057);
  // Independent integer reconstruction of FP16 scales, independent byte
  // padding for U/V, and FP32 masters for the two admitted layouts.
  expect(selected.sizing).toMatchObject({ artifactPayloadBytes: 238_213, packedCodeBytes: 75_751,
    scaleBytes: 162_462, trainingMasterBytes: 2_748_824 });
  expect(selected.constructorPlan).toEqual(legacy.constructorPlan);
  expect(selected.sha256).not.toBe(legacy.sha256);
  expect(validateMiniNativeArchitectureDescriptor(selected)).toEqual(selected);
  expect(validateMiniNativeArchitectureDescriptor(legacy)).toEqual(legacy);
  expect(() => validateMiniNativeArchitectureDescriptor({ ...selected, sizing: legacy.sizing })).toThrow(/accounting/);
});

it("does not silently allocate unqualified Mini accelerators or selected spill", async () => {
  const planner = miniPlanner();
  const request = { mode: "auto", architectureChoice: "mini", hardwareTier: "micro" } as const;
  const gpu = await planner.plan({ ...request,
    deviceResources: { version: 1, allocations: [{ deviceId: "gpu:fixture", enabled: true, mode: "auto", percent: 60, autoIncrease: false }],
      storageDirectories: [], allowStorageSpill: false, autoIncreaseStorage: false } });
  expect(gpu.allowed).toBe(false);
  expect(gpu.blockers.join(" ")).toMatch(/CPU RAM.*accelerator|accelerator.*unavailable/i);
  const spill = await planner.plan({ ...request, spillPoolSelectionId: "mini-foreign-storage" });
  expect(spill.allowed).toBe(false);
  expect(spill.blockers.join(" ")).toMatch(/Mini.*spill/i);
});

it("prices CPU Mini without substituting Basic bytes or exposing an unqualified device", async () => {
  const planner = miniPlanner();
  const plan = await planner.plan({ mode: "auto", hardwareTier: "personal", architectureChoice: "mini", acceleratorAvailable: true });
  expect(plan.nativeArchitecture).toMatchObject({
    formatVersion: 8, architectureChoice: "mini", runtimeProfile: "native-mini-littlebit-f16-pooled-v1",
    shape: { workingMemoryItems: plan.selectedItems, maxSequenceLength: plan.context.selectedTokens },
    sizing: { referenceBitsPerWeightNumerator: 3, referenceBitsPerWeightDenominator: 10, codebookBytes: 0 }
  });
  const { sizing } = validateMiniNativeArchitectureDescriptor(plan.nativeArchitecture);
  expect(sizing.artifactPayloadBytes).toBeGreaterThan(0);
  expect(sizing.trainingMasterBytes).toBeGreaterThan(sizing.artifactPayloadBytes);
  expect(plan.resources.modelBytes).toBeGreaterThan(sizing.artifactPayloadBytes);
  const ram = plan.buildHeadroom?.pools.find(pool => pool.kind === "ram");
  expect(ram?.estimatedBytes).toBe(plan.resources.residentFoundationBytes + plan.context.evidence.selectedContextResidentBytes +
    plan.offload.residentMemoryItems * plan.context.evidence.estimatedResidentMemoryItemBytes + plan.context.evidence.reservedTrainingTransferBytes +
    sizing.trainingMasterBytes);
  expect(plan.context.evidence.acceleratorAvailable).toBe(false);
  expect(plan.allowed).toBe(true);
  expect(plan.blockers).toEqual([]);
  expect(currentBuilderResourcePlan("mini", "current", { requestKey: "current", plan, pending: false, error: "" }).plan).toBe(plan);
  await expect(planner.plan({ mode: "auto", hardwareTier: "ultra-workstation", architectureChoice: "mini" })).rejects.toThrow(/conflicts/);
  await expect(planner.plan({ mode: "auto", brainId: "saved-mini", architectureChoice: "mini" },
    { config: { ...DEFAULT_CONFIG, nativeArchitecture: plan.nativeArchitecture, architectureChoice: "mini" }, brainDirectory: "/unused" }))
    .rejects.toThrow(/Mini.*runtime/);
});

it("accepts a dedicated Mini merge review but refuses a substituted native descriptor", () => {
  const request = {
    operationId: "mini-merge", parentIds: ["first-parent", "second-parent"], name: "Merged Mini",
    config: { ...DEFAULT_CONFIG, architectureChoice: "mini" as const, name: "Merged Mini", idleCognition: false },
    hardwareTier: "micro" as const,
    accessPolicy: { credentials: "none" as const, mcp: "disabled" as const, toolPermissions: [] }
  };
  expect(() => validateFullMergeReview(request)).not.toThrow();
  expect(() => validateFullMergeReview({ ...request, config: { ...request.config, ...{ native_architecture: { formatVersion: 6 } } } }))
    .toThrow(/Mini destination without alternate native descriptors/);
  expect(() => validateFullMergeReview({ ...request, config: { ...request.config, architectureChoice: "basic" } })).not.toThrow();
});

it.each([false, true])("denies hidden Mini evidence before any full-merge work (sealed snapshot: %s)", async sealed => {
  const root = await mkdtemp(join(tmpdir(), "omni-mini-merge-guard-"));
  const hash = (text: string) => createHash("sha256").update(text).digest("hex");
  const parents = ["first-parent", "second-parent"];
  const nominalBasicConfig = { native_architecture: { formatVersion: 6 }, nativeArchitecture: { format_version: 9 } };
  const liveMetadata = JSON.stringify({ config: sealed ? { native_architecture: { formatVersion: 6 } } : nominalBasicConfig });
  const request = { operationId: "mini-hidden", parentIds: parents, name: "Mixed alias", config: { ...DEFAULT_CONFIG, name: "Mixed alias" } };
  const reached = (): never => { throw new Error("Mini reached a side-effecting full merge hook"); };
  const coordinator = new FullBrainMergeCoordinator(root, { validateSettings: reached, withParentsFrozen: reached,
    sealParent: reached, reserve: reached, assemble: reached, verify: reached });
  try {
    for (const parent of parents) {
      await mkdir(join(root, parent, "engine"), { recursive: true });
      await writeFile(join(root, parent, "engine", "brain.json"), liveMetadata);
    }
    if (sealed) {
      const operation = join(root, ".full-merges", request.operationId), blobs = join(operation, "target", "merge", "blobs");
      await mkdir(blobs, { recursive: true });
      const sortedRequest = JSON.stringify(request, [...new Set([...Object.keys(request), ...Object.keys(request.config)])].sort((a, b) => a.localeCompare(b)));
      await writeFile(join(operation, "job.json"), JSON.stringify({ format: "omni-full-brain-merge", formatVersion: 1,
        request, requestSha256: hash(sortedRequest), targetBrainId: "hidden-mini-target", state: "paused", snapshotComplete: true, parents: [] }));
      const raw = JSON.stringify({ config: nominalBasicConfig }), sha = hash(raw);
      await writeFile(join(blobs, sha), raw);
      const index = new DatabaseSync(join(operation, "files.sqlite3"));
      try {
        index.exec("CREATE TABLE files (parent_id TEXT, path TEXT, sha256 TEXT, bytes INTEGER)");
        for (const parent of parents) index.prepare("INSERT INTO files VALUES (?, 'engine/brain.json', ?, ?)").run(parent, sha, Buffer.byteLength(raw));
      } finally { index.close(); }
      await expect(coordinator.resume(request.operationId)).rejects.toThrow(/Mini.*runtime/);
      expect((await readdir(operation)).sort()).toEqual(["files.sqlite3", "job.json", "target"]);
    } else {
      await expect(coordinator.start(request)).rejects.toThrow(/Mini.*runtime/);
      expect((await readdir(root)).sort()).toEqual(parents);
    }
  } finally { await rm(root, { recursive: true, force: true }); }
});

it("prices the Mini master in resumable disk writes and peak training weights, not inference residency", async () => {
  const plan = await miniPlanner().plan({ mode: "manual", hardwareTier: "micro", architectureChoice: "mini",
    requestedItems: "32", requestedContextTokens: "2048" });
  const { sizing, constructorPlan: { counts } } = validateMiniNativeArchitectureDescriptor(plan.nativeArchitecture);
  const inferencePayload = 238_213 + counts.rootNonweightTensorBytes + counts.externalLiquidStateBytes;
  const resumablePayload = inferencePayload + 2_748_824;
  expect(plan.resources.modelWorkingSetBytes).toBe(Math.ceil(inferencePayload * 1.2));
  expect(plan.diskSpace.modelBytes).toBe(resumablePayload);
  expect(plan.diskSpace.checkpointBytes).toBe(resumablePayload + Math.ceil(resumablePayload * 0.2) +
    (plan.context.evidence.contextCheckpointReserveBytes ?? 0));
  expect(sizing.minimumPeakTrainingWeightBytes).toBe(2_987_037);
  expect(plan.allowed).toBe(true);
});

it("rejects an altered or Basic-substituted Mini descriptor even when its shape is valid", async () => {
  const plan = await miniPlanner().plan({ mode: "auto", hardwareTier: "micro", architectureChoice: "mini" });
  const descriptor = validateMiniNativeArchitectureDescriptor(plan.nativeArchitecture);
  expect(validateMiniNativeArchitectureDescriptor(JSON.parse(JSON.stringify(descriptor)))).toEqual(descriptor);
  expect(() => validateMiniNativeArchitectureDescriptor({ ...descriptor, sizing: { ...descriptor.sizing,
    trainingMasterBytes: descriptor.sizing.trainingMasterBytes - 1 } })).toThrow(/Mini native descriptor8/);
  expect(() => validateMiniNativeArchitectureDescriptor({ ...descriptor, formatVersion: 6, architectureChoice: "basic" })).toThrow(/Mini native descriptor8/);
});

it("prices two factor paths only when they fit and retains rank for a small over-budget owner", () => {
  expect(miniFactorLayout(512, 512)).toEqual({
    rank: 22, parts: 2, referenceBudgetBytes: 9830, packedCodeBytes: 5632, scaleBytes: 4184, trainingMasterBytes: 188592
  });
  expect(miniFactorLayout(64, 64)).toEqual({
    rank: 8, parts: 1, referenceBudgetBytes: 153, packedCodeBytes: 128, scaleBytes: 272, trainingMasterBytes: 4640
  });
});

it("has stable arithmetic and descriptor identity for the fixed Mini micro topology", () => {
  const descriptor = makeMiniNativeArchitecture({
    dModel: 64, layers: 2, feedForward: 192, nHeads: 4, vsaDimensions: 256, routerNeurons: 64,
    modalityChannels: 8, imageSize: 8, audioSamples: 128, videoFrames: 2, workingMemoryItems: 32,
    workspaceLatents: 8, vocabSize: 261, maxSequenceLength: 2048, liquidSteps: 3, liquidMode: "cfc"
  }, "micro", 7);
  expect(descriptor.sizing).toEqual({
    referenceBitsPerWeightNumerator: 3, referenceBitsPerWeightDenominator: 10, logicalWeightCount: 622367,
    referenceBudgetBytes: 23338, packedCodeBytes: 14258, scaleBytes: 35626, codebookBytes: 0,
    artifactPayloadBytes: 49884, trainingMasterBytes: 527424, minimumPeakTrainingWeightBytes: 577308
  });
  expect(descriptor.sha256).toBe("fd11cdadc91e95e23c52f6e9b9d727d8aae983c69811c805f23c38a14a1ee2f1");
});
