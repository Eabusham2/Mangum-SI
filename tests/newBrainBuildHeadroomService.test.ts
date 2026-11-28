/** Main Build boundary control flow; no native Worker is launched. */
import { describe, expect, it, vi } from "vitest";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { BrainService } from "../src/main/brainService";
import { BrainRepository } from "../src/main/brainRepository";
import { ENGINE_REQUEST_NO_DEADLINE, type EngineSupervisor } from "../src/main/engineSupervisor";
import { makeMiniNativeArchitecture } from "../src/main/miniNativeArchitecture";
import { GIB, MIB, ResourcePlanner } from "../src/main/resourcePlanner";
import { DEFAULT_CONFIG, type CreateBrainRequest, type WorkingMemoryResourcePlan } from "../src/shared/types";

describe("new-build backend headroom before persistence", () => {
  it("refuses a superficially allowed plan with insufficient margin before any create/write/worker action", async () => {
    const create = vi.fn(async () => { throw new Error("Inert persistence boundary must never be reached"); });
    const repository = { root: "/inert/no-brain", configureUltraPortability: vi.fn(), create } as unknown as BrainRepository;
    const request = vi.fn(async () => { throw new Error("No worker is permitted"); });
    const engine = { request } as unknown as EngineSupervisor;
    const plan = {
      allowed: true, blockers: [], resources: { residentFoundationBytes: 100, systemRamBudgetBytes: 109, currentOmniAvailableBytes: 109,
        requiredStoragePoolBytes: 100, sharedStoragePoolBytes: 200, maximumStoragePoolBytes: 1000, storagePoolMode: "manual" },
      context: { evidence: { selectedContextResidentBytes: 0, estimatedResidentMemoryItemBytes: 1, reservedTrainingTransferBytes: 0 } },
      offload: { residentMemoryItems: 0 },
      diskSpace: { diskFreeBytes: 1000, mandatoryReserveBytes: 0, modelBytes: 100, checkpointBytes: 0,
        maximumWorkingMemorySpillBytes: 0, futureGrowthBytes: 0, operationWriteBytes: 0 }
    } as unknown as WorkingMemoryResourcePlan;
    const planner = { plan: vi.fn(async () => plan) } as unknown as ResourcePlanner;
    const service = new BrainService(repository, engine, planner);
    await expect(service.create({ hardwareTier: "personal", personalized: false,
      config: { ...DEFAULT_CONFIG, name: "Inert no-brain headroom check" } })).rejects.toThrow("10% headroom");
    expect(create).not.toHaveBeenCalled();
    expect(request).not.toHaveBeenCalled();
  });
});

function miniBuildFixture(planner?: ResourcePlanner) {
  const create = vi.fn(async () => { throw new Error("Mini Build must not reach persistence"); });
  const request = vi.fn(async () => { throw new Error("Mini Build must not reach a Worker"); });
  const repository = { root: "/inert/no-brain", configureUltraPortability: vi.fn(), create } as unknown as BrainRepository;
  const engine = { request } as unknown as EngineSupervisor;
  const actualPlanner = planner ?? new ResourcePlanner("/inert/no-brain", {
    readResources: async () => ({ totalMemoryBytes: 16 * GIB, availableMemoryBytes: 14 * GIB,
      diskTotalBytes: 256 * GIB, diskFreeBytes: 24 * GIB }),
    benchmark: async () => ({ measuredAt: "2026-11-07T00:00:00.000Z", sampleBytes: 4 * MIB,
      memoryBytesPerSecond: 12 * GIB, storageBytesPerSecond: 300 * MIB, cacheHit: true })
  });
  return { service: new BrainService(repository, engine, actualPlanner), create, request, planner: actualPlanner };
}

const freshMini: CreateBrainRequest = { hardwareTier: "micro", personalized: false,
  config: { ...DEFAULT_CONFIG, name: "Inert Mini Build", architectureChoice: "mini" }, workingMemory: { mode: "auto" } };

it("refuses an explicitly chosen Mini before persistence if its primary storage is too small", async () => {
  const { service, create, request, planner } = miniBuildFixture();
  const plan = vi.spyOn(planner, "plan");
  await expect(service.create({ ...freshMini,
    workingMemory: { mode: "auto", storagePoolMode: "manual", storagePoolBytes: String(64 * MIB) } }))
    .rejects.toThrow(/cannot be built safely:.*storage pool/i);
  expect(plan).toHaveBeenCalledOnce();
  expect(create).not.toHaveBeenCalled();
  expect(request).not.toHaveBeenCalled();
});

it.each(["config", "workingMemory", "outer"] as const)(
  "rejects renderer Mini constructor data in the %s Build request before planning", async placement => {
    const { service, create, request, planner } = miniBuildFixture();
    const plan = vi.spyOn(planner, "plan");
    const selected = { nativeArchitecture: { formatVersion: 8 } };
    const supplied = { ...freshMini,
      ...(placement === "config" ? { config: { ...freshMini.config, ...selected } } : {}),
      ...(placement === "workingMemory" ? { workingMemory: { ...freshMini.workingMemory, mode: "auto", ...selected } } : {}),
      ...(placement === "outer" ? selected : {})
    } as unknown as CreateBrainRequest;
    await expect(service.create(supplied)).rejects.toThrow(/Mini Build.*Main-selected descriptor/);
    expect(plan).not.toHaveBeenCalled();
    expect(create).not.toHaveBeenCalled();
    expect(request).not.toHaveBeenCalled();
  });

it("never lets an apparently allowed Mini Build substitute a missing native descriptor", async () => {
  const planner = { plan: async () => ({ allowed: true, blockers: [] }) } as unknown as ResourcePlanner;
  const { service, create, request } = miniBuildFixture(planner);
  await expect(service.create(freshMini)).rejects.toThrow(/Mini Build.*Main-selected descriptor/);
  expect(create).not.toHaveBeenCalled();
  expect(request).not.toHaveBeenCalled();
});

it.each(["auto", "manual"] as const)("binds an admitted %s Mini Build to Main's issued geometry at persistence", async mode => {
  const { service, create, request, planner } = miniBuildFixture();
  const selection = { mode, architectureChoice: "mini" as const,
    ...(mode === "manual" ? { requestedContextTokens: "2048", requestedItems: "32" } : {}) };
  const reviewed = await planner.plan(selection, { hardwareTier: "micro", enforceContextFloor: true });
  expect(reviewed.allowed).toBe(true);
  const issued = reviewed.nativeArchitecture;
  expect(issued?.formatVersion).toBe(8);
  await expect(service.create({ ...freshMini, config: { ...DEFAULT_CONFIG },
    workingMemory: selection })).rejects.toThrow("Mini Build must not reach persistence");
  expect(create).toHaveBeenCalledWith(expect.objectContaining({ architectureChoice: "mini", nativeArchitecture: issued,
    workingMemoryMode: mode,
    workingMemorySlots: reviewed.selectedItems, contextWindowTokens: reviewed.context.selectedTokens }), expect.anything());
  expect(request).not.toHaveBeenCalled();
});

it("records the pooled Workstation birth and sends that same tier to the Worker when Build detects Micro", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-mini-fixed-birth-main-"));
  try {
    const { planner } = miniBuildFixture();
    const repository = new BrainRepository(root);
    const boundary = new Error("Stop at native Worker dispatch");
    const request = vi.fn(async (_method: string, _params: Record<string, unknown>, _timeout: number) => { throw boundary; });
    const service = new BrainService(repository, { request } as unknown as EngineSupervisor, planner);
    await expect(service.create({ ...freshMini, workingMemory: { mode: "manual", requestedItems: "32", requestedContextTokens: "2048",
      storagePoolMode: "manual", storagePoolBytes: String(3 * GIB) } })).rejects.toBe(boundary);

    expect(request).toHaveBeenCalledOnce();
    const [method, wire, timeout] = request.mock.calls[0]!;
    expect([method, timeout]).toEqual(["create", ENGINE_REQUEST_NO_DEADLINE]);
    expect(wire).toMatchObject({ hardwareTier: "workstation", nativeArchitecture: { formatVersion: 8,
      hardwareTier: "workstation", runtimeProfile: "native-mini-littlebit-f16-pooled-v1",
      shape: { dModel: 192, layers: 6, workingMemoryItems: 32, maxSequenceLength: 2048 },
      sizing: { artifactPayloadBytes: 238_213 } } });
    const saved = await repository.get(String(wire.brainId));
    expect(saved.config.nativeArchitecture).toEqual(wire.nativeArchitecture);
    expect(saved.readiness.recovery?.foundation.hardwareTier).toBe("workstation");
    expect(saved.journal?.some(entry => entry.summary.startsWith("Build profile: workstation;"))).toBe(true);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

it.each([["invalid", /Invalid hardware tier/], ["ultra-workstation", /Ultra/i]] as const)(
  "does not normalize a %s hardware tier into a valid Mini Build", async (hardwareTier, error) => {
    const { service, create, request } = miniBuildFixture();
    await expect(service.create({ ...freshMini, hardwareTier: hardwareTier as CreateBrainRequest["hardwareTier"] })).rejects.toThrow(error);
    expect(create).not.toHaveBeenCalled();
    expect(request).not.toHaveBeenCalled();
  });

it("refuses an allowed plan that contradicts the sealed Mini context", async () => {
  const { service, create, request, planner } = miniBuildFixture();
  const reviewed = await planner.plan({ mode: "auto", architectureChoice: "mini" }, { hardwareTier: "micro", enforceContextFloor: true });
  vi.spyOn(planner, "plan").mockResolvedValue({ ...reviewed, allowed: true, blockers: [],
    context: { ...reviewed.context, selectedTokens: reviewed.context.selectedTokens + 1 } });
  await expect(service.create(freshMini)).rejects.toThrow(/Mini Build.*measured context/);
  expect(create).not.toHaveBeenCalled();
  expect(request).not.toHaveBeenCalled();
});

it.each(["auto", "manual"] as const)("rechecks and retries a durable pending %s Mini Build without treating an absent engine as a Load", async mode => {
  const { planner } = miniBuildFixture();
  // This is a historical born Micro, not a new Build preview.
  const historical = makeMiniNativeArchitecture({ dModel: 64, layers: 2, feedForward: 192, nHeads: 4,
    vsaDimensions: 256, routerNeurons: 64, modalityChannels: 8, imageSize: 8, audioSamples: 128, videoFrames: 2,
    workingMemoryItems: 32, workspaceLatents: 8, vocabSize: 261, maxSequenceLength: 2048, liquidMode: "cfc", liquidSteps: 3 }, "micro");
  const root = await mkdtemp(join(tmpdir(), "omni-mini-pending-main-"));
  const foundation = { hardwareTier: "micro", origin: "ground-up", modalities: ["audio"] } as const;
  const config = { ...DEFAULT_CONFIG, architectureChoice: "mini", nativeArchitecture: historical,
    workingMemoryMode: mode, contextWindowTokens: historical.shape.maxSequenceLength, workingMemorySlots: historical.shape.workingMemoryItems,
    storagePoolBytes: 3 * GIB } as const;
  const document = { id: "mini-pending-main", config, readiness: { state: "initializing",
    recovery: { foundation, resources: [] } } };
  const repository = { root, configureUltraPortability: vi.fn(),
    get: async () => document, brainDirectory: () => root } as unknown as BrainRepository;
  const terminal = new Error("inert Worker dispatch boundary");
  const request = vi.fn(async (_method: string, _params: Record<string, unknown>, _timeout: number) => { throw terminal; });
  const service = new BrainService(repository, { request } as unknown as EngineSupervisor, planner);
  try {
    const selected = { ...foundation, modalities: [...foundation.modalities] };
    await expect(service.resumeFoundation(document.id, selected)).rejects.toBe(terminal);
    expect(request).toHaveBeenCalledOnce();
    const [method, params, timeout] = request.mock.calls[0]!;
    expect([method, timeout]).toEqual(["create", ENGINE_REQUEST_NO_DEADLINE]);
    expect(params).toMatchObject({ brainId: document.id, storagePath: root, hardwareTier: "micro",
      config: { workingMemoryMode: mode, contextWindowTokens: config.contextWindowTokens },
      nativeArchitecture: { sha256: config.nativeArchitecture?.sha256 } });

    request.mockClear();
    document.readiness.state = "ready";
    await expect(service.resumeFoundation(document.id, selected)).rejects.toThrow(/Mini.*journal/);
    expect(request).not.toHaveBeenCalled();

    document.readiness.state = "initializing";
    await expect(service.resumeFoundation(document.id, { ...selected, modalities: ["image"] }))
      .rejects.toThrow(/originally selected initialization plan/);
    await mkdir(join(root, "engine"));
    await writeFile(join(root, "engine", "brain.json"), "not an authenticated journal");
    await expect(service.resumeFoundation(document.id, selected)).rejects.toThrow();
    expect(request).not.toHaveBeenCalled();
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});
