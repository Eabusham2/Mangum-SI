import { spawnSync } from "node:child_process";
import { describe, expect, it } from "vitest";
import { nativeCoreInventory, sealNativeArchitecture, validateNativeArchitectureDescriptor,
  type NativeArchitectureShape } from "../src/main/nativeCoreInventory";
import { makeStandardNativeArchitecture, standardFreshInventory, standardNativeArchitectureSha256,
  validateStandardNativeArchitectureDescriptor } from "../src/main/standardNativeArchitecture";
import { standardRegionalInventory } from "../src/main/standardRegionalInventory";
import { standardSensoryInventory } from "../src/main/standardSensoryInventory";
import { ramFirstNativeArchitectureProfile, standardRamFirstNativeArchitectureProfile } from "../src/main/omniArchitectureProfile";
import { ResourcePlanner, GIB } from "../src/main/resourcePlanner";
import { standardRegionalActivityEnvelope } from "../src/main/standardRegionalInventory";

const shape: NativeArchitectureShape = { dModel: 32, layers: 2, feedForward: 96, nHeads: 4,
  vsaDimensions: 128, routerNeurons: 24, modalityChannels: 8, imageSize: 8, audioSamples: 64,
  videoFrames: 2, workingMemoryItems: 32, workspaceLatents: 8, vocabSize: 261, liquidMode: "cfc" };

describe("explicit new Standard birth layout; not lifecycle or quality proof", () => {
  it("adds every actual regional owner without reinterpreting the original descriptor2", () => {
    const base = nativeCoreInventory(shape, "block-sparse-v1", 2);
    const old = sealNativeArchitecture({ format: "omni-main-selected-native-architecture", formatVersion: 2,
      architecture: "OmniCortex", externalPretrainedWeights: false, hardwareTier: "personal", shape,
      inventory: base, sizing: { routerStorageLayout: "block-sparse-v1" }, qualityEvidence: "unmeasured-native-quality-deferred" });
    const oldBytes = JSON.stringify(old), added = standardRegionalInventory(shape.dModel);
    const sensory = standardSensoryInventory(shape.dModel, shape.modalityChannels);
    const descriptor = makeStandardNativeArchitecture(shape, "personal", { routerStorageLayout: "block-sparse-v1" });
    expect(descriptor.formatVersion).toBe(5);
    expect(descriptor.regional).toEqual({ format: "omni-standard-regional-revisiting", version: 2, width: 32, regions: 2, revisits: 2 });
    expect(descriptor.inventory).toMatchObject({ packedOwners: base.packedOwners + added.owners + sensory.owners,
      logicalParameters: base.logicalParameters + added.logicalContacts + sensory.logicalContacts,
      projectionParameters: base.projectionParameters + added.logicalContacts + sensory.logicalContacts,
      tableParameters: base.tableParameters,
      packedWeightBytes: base.packedWeightBytes + added.packedSignBytes + sensory.packedSignBytes,
      connectionStateBytes: base.connectionStateBytes! + added.connectionStateBytes + sensory.connectionStateBytes,
      packedLearnedStateBytes: base.packedLearnedStateBytes! + added.packedLearnedStateBytes + sensory.packedLearnedStateBytes,
      staticNonweightTensorBytes: base.staticNonweightTensorBytes + added.rowResistanceBytes
        + added.gainAndRateBytes + added.parallelTopologyControlBytes + sensory.rowResistanceBytes
        + sensory.gainAndRateBytes + sensory.parallelTopologyControlBytes,
      sensoryProjectionOwners: sensory.owners, sensoryLogicalParameters: sensory.logicalContacts,
      regionalMinimumStateBytes: added.regionalStateBytes, regionalRetainedPredecessorBytes: added.retainedPredecessorBytes });
    expect(JSON.stringify(old)).toBe(oldBytes);
    expect(validateNativeArchitectureDescriptor(old)).toEqual(old);
    expect(() => validateNativeArchitectureDescriptor(descriptor)).toThrow();
    expect(() => validateStandardNativeArchitectureDescriptor(old)).toThrow();
    expect(Object.isFrozen(descriptor)).toBe(true);
    expect(Object.isFrozen(descriptor.regional)).toBe(true);
    expect(descriptor).not.toHaveProperty("runtimeAvailable");
    expect(descriptor).not.toHaveProperty("trainedQuality");
  });

  it("hashes exact Unicode and integer canonical JSON identically to Python without neural imports", () => {
    const descriptor = makeStandardNativeArchitecture(shape, "gpu", { "\u{10000}": "café 🧠", "\uE000": 7,
      routerStorageLayout: "block-sparse-v1", count: Number.MAX_SAFE_INTEGER });
    const script = "import sys,json,hashlib;v=json.loads(sys.argv[1]);v.pop('sha256');assert 'torch' not in sys.modules;print(hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest())";
    const executable = process.env.OMNI_TEST_PYTHON || (process.platform === "win32" ? "python" : "python3");
    const result = spawnSync(executable, ["-c", script, JSON.stringify(descriptor)], { encoding: "utf8", timeout: 10000 });
    expect(result.error).toBeUndefined(); expect(result.status, result.stderr).toBe(0);
    expect(result.stdout.trim()).toBe(descriptor.sha256);
    expect(standardNativeArchitectureSha256(descriptor)).toBe(descriptor.sha256);
  });

  it("matches the actual Python descriptor5 inventory, constructor-free factory and strict validator", () => {
    const inputs = [makeStandardNativeArchitecture(shape, "micro", { routerStorageLayout: "block-sparse-v1" }),
      makeStandardNativeArchitecture({ ...shape, dModel: 64, nHeads: 8, liquidMode: "ltc" }, "workstation", { "\u{10000}": "🧠", "\uE000": 19 }, 3, 4)];
    const script = ["import json,sys,types", "p=types.ModuleType('standard_descriptor_fixture');p.__path__=['engine/omni_core'];sys.modules[p.__name__]=p",
      "from standard_descriptor_fixture.standard_native_architecture import make_standard_native_architecture,validate_standard_native_architecture",
      "from standard_descriptor_fixture.native_architecture import validate_native_architecture", "rows=json.loads(sys.argv[1])",
      "made=[make_standard_native_architecture(x['shape'],x['hardwareTier'],x['sizing'],x['regional']['regions'],x['regional']['revisits']) for x in rows]",
      "assert all(validate_standard_native_architecture(x)==x and validate_native_architecture(x)==x for x in made)",
      "assert 'torch' not in sys.modules", "print(json.dumps(made,ensure_ascii=False))"].join(";");
    const executable = process.env.OMNI_TEST_PYTHON || (process.platform === "win32" ? "python" : "python3");
    const result = spawnSync(executable, ["-B", "-c", script, JSON.stringify(inputs)], { encoding: "utf8", timeout: 10000 });
    expect(result.error).toBeUndefined(); expect(result.status, result.stderr).toBe(0);
    expect(JSON.parse(result.stdout)).toEqual(inputs);
  });

  it("refuses unknown, forged, mismatched, unsafe or executable descriptor fields", () => {
    const descriptor = makeStandardNativeArchitecture(shape, "personal", {});
    const rehash = (change: object) => {
      const changed = { ...structuredClone(descriptor), ...change };
      return { ...changed, sha256: standardNativeArchitectureSha256(changed) };
    };
    expect(() => validateStandardNativeArchitectureDescriptor({ ...descriptor, extra: true })).toThrow();
    expect(() => validateStandardNativeArchitectureDescriptor(rehash({ inventory: { ...descriptor.inventory, logicalParameters: descriptor.inventory.logicalParameters + 1 } }))).toThrow(/inventory/);
    expect(() => validateStandardNativeArchitectureDescriptor(rehash({ regional: { ...descriptor.regional, width: 64 } }))).toThrow(/geometry/);
    expect(() => validateStandardNativeArchitectureDescriptor(rehash({ regional: { ...descriptor.regional, regions: 1 } }))).toThrow();
    expect(() => validateStandardNativeArchitectureDescriptor(rehash({ runtimeProfile: "native-ultra26-overlapping-cortex-v1" }))).toThrow();
    expect(() => validateStandardNativeArchitectureDescriptor({ ...descriptor, sha256: "0".repeat(64) })).toThrow(/hash/);
    expect(() => makeStandardNativeArchitecture({ ...shape, dModel: Number.MAX_SAFE_INTEGER }, "personal", {})).toThrow();
    expect(() => makeStandardNativeArchitecture(shape, "personal", { unsafe: 1.5 })).toThrow();
    expect(() => makeStandardNativeArchitecture(shape, "personal", { bad: "\ud800" })).toThrow(/Unicode/);
    let reads = 0;
    const executableSizing = Object.defineProperty({}, "secret", { enumerable: true, get: () => { reads++; return "hidden"; } });
    expect(() => validateStandardNativeArchitectureDescriptor({ ...descriptor, sizing: executableSizing })).toThrow();
    expect(reads).toBe(0);
    expect(() => standardFreshInventory({ ...shape, workspaceLatents: 9 })).toThrow();
  });

  it("uses the existing RAM-first search with regional weights, retained history, fork and scratch admission", () => {
    const input = { hardwareTier: "personal" as const, workingMemoryItems: 128,
      selectedSystemRamBudgetBytes: 4 * 1024 ** 3, runtimeBaselineReserveBytes: 256 * 1024 ** 2,
      selectedStoragePoolBytes: 32 * 1024 ** 3, measuredStorageBytesPerSecond: 40 * 1024 ** 2,
      estimatedTrainingSourceBytes: 0, acceleratorAvailable: false, baselineContextTokens: 2048 };
    const old = ramFirstNativeArchitectureProfile(input);
    const profile = standardRamFirstNativeArchitectureProfile(input);
    const descriptor = profile.nativeArchitecture;
    expect(descriptor.formatVersion).toBe(5);
    expect(descriptor.inventory).toEqual(standardFreshInventory(descriptor.shape));
    expect(profile.dModel).toBeLessThanOrEqual(old.dModel);
    expect(profile.exactLogicalParameterCount).toBe(descriptor.inventory.logicalParameters);
    expect(profile.packedLearnedStateBytes).toBe(descriptor.inventory.packedLearnedStateBytes);
    expect(descriptor.sizing).toMatchObject({ selectedArchitecture: "standard", fitsPolicyTarget: true,
      baselineModelNormallySpills: false, baselineActivityNormallySpills: false,
      fullSharedLifecycleQualified: false, isAutomaticDefault: true,
      regionalResourceReservesAreExactRuntimePeak: false });
    const regional = standardRegionalInventory(profile.dModel, 2, 2, { sequenceTokens: 2048, bestPick: true });
    expect(descriptor.sizing.regionalActivityReserveBytes).toBe(regional.regionalStateBytes + regional.regionalCandidateBytes
      + regional.retainedPredecessorBytes + regional.retainedReadoutBytes + regional.prefixMetadataReserveBytes
      + regional.sourceIdentityReserveBytes + regional.historyRootReserveBytes + regional.generationForkReserveBytes
      + regional.sourceValidationScratchReserveBytes);
    expect(profile.minimumTrainingStateBytes).toBe(profile.residentInferenceStateBytes + profile.packedUpdateScratchBytes
      + profile.packedForwardTensorReserveBytes! + regional.transitionScratchReserveBytes);
    expect(descriptor.sizing.ramFirstBaselineEstimatedWorkingSetBytes).toBeLessThanOrEqual(input.selectedSystemRamBudgetBytes);
    expect(old.nativeArchitecture!.formatVersion).toBe(2);
    expect(old.nativeArchitecture).not.toHaveProperty("regional");
  });

  it("prices context-owned source identity rather than only parameters and never downgrades regions to fit", () => {
    const input = { hardwareTier: "personal" as const, workingMemoryItems: 128,
      selectedSystemRamBudgetBytes: 8 * 1024 ** 3, runtimeBaselineReserveBytes: 256 * 1024 ** 2,
      selectedStoragePoolBytes: 32 * 1024 ** 3, measuredStorageBytesPerSecond: 40 * 1024 ** 2,
      estimatedTrainingSourceBytes: 0, acceleratorAvailable: true, baselineContextTokens: 2048 };
    const normal = standardRamFirstNativeArchitectureProfile(input);
    const extended = standardRamFirstNativeArchitectureProfile({ ...input, baselineContextTokens: 16384 });
    expect(extended.nativeArchitecture.sizing.regionalActivityReserveBytes).toBeGreaterThan(Number(normal.nativeArchitecture.sizing.regionalActivityReserveBytes));
    expect(extended.nativeArchitecture.regional).toMatchObject({ regions: 2, revisits: 2 });
    expect(extended.nativeArchitecture.sizing.selectedArchitecture).toBe("standard");
    const blocked = standardRamFirstNativeArchitectureProfile({ ...input,
      selectedSystemRamBudgetBytes: 8 * 1024 ** 2, runtimeBaselineReserveBytes: 0 });
    expect(blocked.nativeArchitecture.sizing.fitsPolicyTarget).toBe(false);
    expect(blocked.nativeArchitecture.regional).toMatchObject({ regions: 2, revisits: 2 });
    expect(blocked.nativeArchitecture.runtimeProfile).toBe(normal.nativeArchitecture.runtimeProfile);
  });

  it("joins the existing planner with normal availability without Auto changing architecture", async () => {
    const planner = new ResourcePlanner("/fixture-new-standard-no-probe", {
      readResources: async () => ({ totalMemoryBytes: 8 * GIB, availableMemoryBytes: 8 * GIB,
        diskTotalBytes: 500 * GIB, diskFreeBytes: 300 * GIB }),
      benchmark: async () => ({ measuredAt: "2026-10-29T00:00:00Z", sampleBytes: 16 * 1024 ** 2,
        memoryBytesPerSecond: 12 * GIB, storageBytesPerSecond: 40 * 1024 ** 2, cacheHit: true }),
      measurementCollector: async () => { throw new Error("Auto must not require a new primitive probe"); },
    });
    const plan = await planner.planNewStandard({ mode: "auto" }, { hardwareTier: "personal" });
    expect(plan.nativeArchitecture?.formatVersion).toBe(5);
    const descriptor = validateStandardNativeArchitectureDescriptor(plan.nativeArchitecture);
    expect(descriptor.sizing.fitsPolicyTarget).toBe(true);
    expect(plan.context.selectedTokens).toBeGreaterThanOrEqual(2048);
    expect(plan.offload.required).toBe(false);
    expect(plan.resources.modelParameterCount).toBe(descriptor.inventory.logicalParameters);
    expect(plan.resources.modelBytes).toBe(plan.architecture!.checkpointTensorBytes);
    expect(plan.allowed).toBe(true);
    expect(plan.blockers).toEqual([]);
    expect(descriptor.sizing.fullSharedLifecycleQualified).toBe(false);
    const ordinary = await planner.plan({ mode: "auto" }, { hardwareTier: "personal" });
    expect(ordinary.nativeArchitecture?.formatVersion).toBe(2);
    await expect(planner.planNewStandard({ mode: "auto", brainId: "existing" })).rejects.toThrow(/saved\/runtime/);
  });

  it("charges retained source/history per token at the context capacity boundary", () => {
    const envelope = standardRegionalActivityEnvelope(32);
    expect(envelope.perTokenBytes).toBe(6176); // Existing source/history plus two independent completed-source metadata holders.
    for (const tokens of [1, 2, 2048, 131072]) {
      const value = standardRegionalInventory(32, 2, 2, { sequenceTokens: tokens, bestPick: true });
      const total = value.regionalStateBytes + value.regionalCandidateBytes + value.retainedPredecessorBytes
        + value.retainedReadoutBytes + value.prefixMetadataReserveBytes + value.sourceIdentityReserveBytes
        + value.historyRootReserveBytes + value.generationForkReserveBytes + value.sourceValidationScratchReserveBytes;
      expect(envelope.fixedBytes + tokens * envelope.perTokenBytes).toBe(total);
    }
  });

  it("still validates saved Standard descriptors before normal resource discovery", async () => {
    const planner = new ResourcePlanner("/fixture-unqualified-standard-no-discovery", {
      readResources: async () => { throw new Error("actual saved-resource discovery is required"); },
      benchmark: async () => { throw new Error("unqualified saved architecture must refuse before a benchmark"); },
    });
    const descriptor = makeStandardNativeArchitecture(shape, "personal", {});
    await expect(planner.plan({ mode: "auto", brainId: "saved-standard" }, {
      config: { ...({} as import("../src/shared/types").BrainConfig), nativeArchitecture: descriptor },
    })).rejects.toThrow(/actual saved-resource discovery is required/);
    await expect(planner.plan({ mode: "auto", brainId: "saved-standard" }, {
      config: { ...({} as import("../src/shared/types").BrainConfig), nativeArchitecture: { ...descriptor, sha256: "0".repeat(64) } },
    })).rejects.toThrow(/hash/);
  });
});
