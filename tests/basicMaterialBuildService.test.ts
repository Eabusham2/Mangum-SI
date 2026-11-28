/** Real Main planner/repository; stop at the private Worker dispatch boundary. */
import { mkdtemp, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import { makeBasicNativeArchitecture } from "../src/main/basicNativeArchitecture";
import { BrainRepository } from "../src/main/brainRepository";
import { BrainService } from "../src/main/brainService";
import { BuildInitializationPlanStore, type InitialFoundationPlan } from "../src/main/buildInitializationPlan";
import { BuildResourceSelectionStore } from "../src/main/buildResourceSelections";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import { PersonalizedBuildMaterialService } from "../src/main/personalizedBuildMaterial";
import { GIB, MIB, ResourcePlanner } from "../src/main/resourcePlanner";
import { UserProfileService } from "../src/main/userProfileService";
import { DEFAULT_CONFIG, type BrainDocument, type CreateBrainRequest } from "../src/shared/types";

const directories: string[] = [];
afterEach(async () => { for (const root of directories.splice(0)) await rm(root, { recursive: true, force: true }); });

async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-basic-material-build-"));
  directories.push(root);
  const repository = new BrainRepository(root);
  let available = 14 * GIB;
  const planner = new ResourcePlanner(root, {
    readResources: async () => ({ totalMemoryBytes: 16 * GIB, availableMemoryBytes: available,
      diskTotalBytes: 256 * GIB, diskFreeBytes: 24 * GIB }),
    benchmark: async () => ({ measuredAt: "2026-11-07T00:00:00Z", sampleBytes: 4 * MIB,
      memoryBytesPerSecond: 12 * GIB, storageBytesPerSecond: 300 * MIB, cacheHit: true })
  });
  const boundary = new Error("Stop at Basic Worker dispatch");
  const wire = vi.fn(async (_method: string, _params: Record<string, unknown>, _timeout: number) => { throw boundary; });
  const service = new BrainService(repository, { request: wire } as unknown as EngineSupervisor, planner);
  return { root, repository, planner, service, wire, boundary, setAvailableBytes: (bytes: number) => { available = bytes; } };
}

const requested: CreateBrainRequest = { hardwareTier: "workstation", personalized: false,
  config: { ...DEFAULT_CONFIG, architectureChoice: "basic", name: "Material-defined Basic boundary" },
  workingMemory: { mode: "manual", requestedItems: "32", requestedContextTokens: "2048", trainingSourceBytes: 8 * MIB } };

it("uses the baked-only Basic seed when no initial material is selected, regardless of detected tier and preview bytes", async () => {
  const f = await fixture();
  const persisted = vi.fn(async (_brain: BrainDocument, _foundation: InitialFoundationPlan) => {});
  await expect(f.service.create(requested, undefined, persisted)).rejects.toBe(f.boundary);
  const [method, params] = f.wire.mock.calls[0]!;
  expect(method).toBe("create");
  expect(params).toMatchObject({ hardwareTier: "personal", nativeArchitecture: { formatVersion: 6, hardwareTier: "personal",
    shape: { dModel: 64, layers: 2 }, sizing: { policy: "basic-initial-material-seed-rcc-admission-v1", initialLearningSelectedBytes: 0 } } });
  const saved = await f.repository.get(String(params.brainId));
  expect(saved.config.nativeArchitecture).toEqual(params.nativeArchitecture);
  expect(saved.readiness.recovery?.foundation.hardwareTier).toBe("personal");
  expect(persisted.mock.calls[0]?.[1]).toMatchObject({ hardwareTier: "personal", diskBudget: { selectedDatasetBytes: 0 } });
});

it("uses a real Main selection and re-admits its exact durable Basic descriptor before a no-Root retry", async () => {
  const f = await fixture(), file = join(f.root, "lesson.txt");
  const sourceBytes = 2 * MIB;
  await writeFile(file, Buffer.alloc(sourceBytes, "a"));
  const selections = new BuildResourceSelectionStore(join(f.root, "selections.json"));
  const now = new Date(0).toISOString();
  await selections.put({ id: "owned-lesson", label: "Owned Lesson", kind: "files", paths: [file], bytes: sourceBytes,
    state: "selected", itemCount: 1, fileCount: 1, createdAt: now, updatedAt: now });
  f.service.setPersonalizedBuildMaterials(new PersonalizedBuildMaterialService({ selections,
    profile: new UserProfileService(join(f.root, "profile")), directory: join(f.root, "private-build-materials") }));
  const persisted = vi.fn(async (_brain: BrainDocument, _foundation: InitialFoundationPlan) => {});
  await expect(f.service.create({ ...requested, hardwareTier: "micro", initialResources: [{ kind: "selection", selectionId: "owned-lesson" }] },
    undefined, persisted))
    .rejects.toBe(f.boundary);
  const [, initial] = f.wire.mock.calls[0]!;
  expect(initial).toMatchObject({ hardwareTier: "personal", nativeArchitecture: { formatVersion: 6, hardwareTier: "personal",
    shape: { dModel: 96, layers: 2 }, sizing: { initialLearningSelectedBytes: sourceBytes } } });
  const saved = await f.repository.get(String(initial.brainId)), [, foundation] = persisted.mock.calls[0]!;
  expect(foundation.diskBudget?.selectedDatasetBytes).toBe(sourceBytes);
  expect(saved.config.nativeArchitecture).toEqual(initial.nativeArchitecture);
  await expect(f.service.resumeFoundation(saved.id, { ...foundation, basicBirthArchitectureSha256: "0".repeat(64) }))
    .rejects.toThrow(/original.*birth descriptor/i);
  expect(f.wire).toHaveBeenCalledOnce();

  const newSourceBytes = 6 * MIB; // Crosses another birth band, but only reprices this retry's scratch.
  await writeFile(file, Buffer.alloc(newSourceBytes, "a"));
  await selections.put({ ...(await selections.get("owned-lesson"))!, bytes: newSourceBytes });
  f.setAvailableBytes(10 * GIB);
  await expect(f.service.resumeFoundation(saved.id, foundation)).rejects.toBe(f.boundary);
  expect(f.wire).toHaveBeenCalledTimes(2);
  const [method, retry] = f.wire.mock.calls[1]!;
  expect(method).toBe("create");
  expect(retry).toMatchObject({ brainId: saved.id, hardwareTier: "personal", nativeArchitecture: initial.nativeArchitecture });
  expect((await f.repository.get(saved.id)).config.nativeArchitecture).toEqual(initial.nativeArchitecture);

  await expect(f.service.resumeFoundation(saved.id, { ...foundation, hardwareTier: "micro" })).rejects.toThrow(/original.*initialization plan/i);
  expect(f.wire).toHaveBeenCalledTimes(2);

  f.setAvailableBytes(MIB);
  await expect(f.service.resumeFoundation(saved.id, foundation)).rejects.toThrow(/cannot retry safely/i);
  expect(f.wire).toHaveBeenCalledTimes(2);
});

it("refuses another valid material descriptor for the same original Basic foundation before retry dispatch", async () => {
  const f = await fixture(), plans = new BuildInitializationPlanStore(f.repository);
  const storagePool = { storagePoolMode: "manual" as const, storagePoolBytes: String(3 * GIB) };
  await expect(f.service.create({ ...requested, workingMemory: { ...requested.workingMemory!, ...storagePool } }, undefined,
    async (brain, foundation) => { await plans.create(brain.id, foundation, []); })).rejects.toBe(f.boundary);
  const initial = await f.repository.get(String(f.wire.mock.calls[0]![1].brainId));
  const plan = await new BuildInitializationPlanStore(f.repository).get(initial.id);
  const alternate = await f.planner.plan({ mode: "manual", architectureChoice: "basic", hardwareTier: "personal",
    requestedContextTokens: "2048", trainingSourceBytes: 6 * MIB, ...storagePool });
  const replacement = alternate.nativeArchitecture;
  if (!alternate.allowed || replacement?.formatVersion !== 6) throw new Error(alternate.blockers.join(" "));
  expect(replacement.shape.dModel).toBe(128);
  expect(replacement.sha256).not.toBe(initial.config.nativeArchitecture?.sha256);
  await f.repository.save({ ...initial, config: { ...initial.config, nativeArchitecture: replacement,
    workingMemorySlots: replacement.shape.workingMemoryItems, contextWindowTokens: replacement.shape.maxSequenceLength } });
  const changed = await f.repository.get(initial.id);
  expect(changed.config.nativeArchitecture).toEqual(replacement);
  expect(changed.readiness.recovery?.foundation).toEqual(initial.readiness.recovery?.foundation);

  await expect(f.service.resumeFoundation(initial.id, plan!.foundation)).rejects.toThrow(/original.*birth descriptor/i);
  const originalSha = initial.config.nativeArchitecture?.sha256;
  expect(originalSha).toMatch(/^[a-f0-9]{64}$/);
  expect(changed.readiness.recovery?.foundation.basicBirthArchitectureSha256).toBe(originalSha);
  expect(plan!.foundation.basicBirthArchitectureSha256).toBe(originalSha);
  await expect(f.service.resumeFoundation(initial.id, { ...plan!.foundation, basicBirthArchitectureSha256: replacement.sha256 }))
    .rejects.toThrow(/original.*birth descriptor/i);
  expect(f.wire).toHaveBeenCalledOnce();
});

it("does not turn a legacy Micro Basic with a missing Root into a new material birth", async () => {
  const f = await fixture();
  const legacy = makeBasicNativeArchitecture({ dModel: 64, layers: 2, feedForward: 192, nHeads: 4,
    vsaDimensions: 256, routerNeurons: 64, modalityChannels: 8, imageSize: 8, audioSamples: 64, videoFrames: 2,
    workingMemoryItems: 32, workspaceLatents: 8, vocabSize: 261, maxSequenceLength: 2048, liquidMode: "cfc", liquidSteps: 3 },
    "micro", { policy: "total-envelope-ram-first-resident-baseline-headroom-v1" });
  const foundation: InitialFoundationPlan = { hardwareTier: "micro", origin: "ground-up", modalities: [] };
  const saved = await f.repository.create({ ...requested.config, nativeArchitecture: legacy,
    workingMemorySlots: 32, contextWindowTokens: 2048, storagePoolBytes: 3 * GIB },
    { initializing: true, recovery: { foundation, resources: [] } });
  await expect(f.service.resumeFoundation(saved.id, foundation)).rejects.toMatchObject({ code: "ENOENT" });
  expect(f.wire).not.toHaveBeenCalled();
  expect((await f.repository.get(saved.id)).config.nativeArchitecture).toEqual(legacy);
});

it("refuses nonempty Basic material selections without the Main inventory owner", async () => {
  const f = await fixture();
  await expect(f.service.create({ ...requested, initialResources: [{ kind: "selection", selectionId: "unissued-lesson" }] }))
    .rejects.toThrow(/Main-owned.*inventory/i);
  expect(f.wire).not.toHaveBeenCalled();
  expect(await readdir(f.root)).toEqual([]);
});

it.each([["invalid", /Invalid hardware tier/], ["ultra-workstation", /Ultra/i]] as const)(
  "does not normalize an unsupported %s Basic tier into a valid birth", async (hardwareTier, error) => {
    const f = await fixture();
    const tier = hardwareTier as CreateBrainRequest["hardwareTier"];
    await expect(f.service.create({ ...requested, hardwareTier: tier })).rejects.toThrow(error);
    await expect(f.service.create({ ...requested, workingMemory: { ...requested.workingMemory!, hardwareTier: tier } })).rejects.toThrow(error);
    expect(f.wire).not.toHaveBeenCalled();
  });

it("refuses contradictory Basic and Standard choices before Create", async () => {
  const f = await fixture();
  await expect(f.service.create({ ...requested, workingMemory: { mode: "manual", architectureChoice: "standard" } }))
    .rejects.toThrow(/architecture choices conflict/i);
  expect(f.wire).not.toHaveBeenCalled();
});
