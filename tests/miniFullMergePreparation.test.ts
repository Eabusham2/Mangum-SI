import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { appendFile, cp, copyFile, mkdir, mkdtemp, readFile, readdir, realpath, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, dirname, join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { fullMergeTargetDirectory, type FullMergeAssemblyInput, type FullMergeRequest, type FullMergeStoredFile } from "../src/main/fullBrainMerge";
import { validateFullMergeReview } from "../src/main/fullMergeHost";
import { prepareMiniFullMerge, requirePreparedMiniFullMerge } from "../src/main/miniFullMergePreparation";
import * as miniOmniArchive from "../src/main/miniOmniArchive";
import { GIB, MIB, ResourcePlanner } from "../src/main/resourcePlanner";
import { connectedMiniRuntimeRamAdmission } from "../src/main/runtimeRamAdmission";
import type { FullMergeStartRequest } from "../src/shared/fullMerge";
import { DEFAULT_CONFIG } from "../src/shared/types";

const python = process.env.OMNI_MINI_RCC_PYTHON;
const targetBrainId = "joined-from-frozen";
const sha = (value: string | Buffer) => createHash("sha256").update(value).digest("hex");

it("prices padded solo replay and working pages without charging unrelated indexed SQLite as projection input", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "mini-projection-envelope-")));
  const parentIds = ["smaller", "larger"];
  const nativeRoot = (id: string) => JSON.stringify({ brain_id: id, release_format: "stable-1.0",
    config: { origin_kind: "ground-up", native_architecture: { formatVersion: 8, architectureChoice: "mini" } } });
  // Only the neural journal parser is substituted; the indexed files,
  // standalone SQLite headers, and Main's complete storage review are real.
  const journal = vi.spyOn(miniOmniArchive, "readSavedMiniArchiveJournal").mockImplementation(async (_paths, id) => ({
    metadataSha256: sha(nativeRoot(id)), currentContextTokens: 256, minimumContextTokens: 0, selectedRoleBytes: 1,
    hostNonweightPayloadBytes: 1, packedLearnedStateBytes: 1, trainingMasterBytes: 1,
    descriptor: { hardwareTier: "micro", shape: { dModel: id === "smaller" ? 32 : 48, vsaDimensions: 64, feedForward: 128,
      layers: 1, workingMemoryItems: 128, workspaceLatents: 32, vocabSize: 261 } }
  } as Awaited<ReturnType<typeof miniOmniArchive.readSavedMiniArchiveJournal>>));
  const book = async (name: string, sql: string) => {
    const path = join(root, name), db = new DatabaseSync(path);
    try { db.exec(sql); } finally { db.close(); }
    return readFile(path);
  };
  try {
    const small = await book("small.sqlite3", "CREATE TABLE padding(bytes BLOB)");
    const large = await book("large.sqlite3", "CREATE TABLE padding(bytes BLOB); INSERT INTO padding VALUES(zeroblob(32768))");
    const volumes = String((await stat(root, { bigint: true })).dev);
    const measured = (totalMemoryBytes: number, availableMemoryBytes: number) => new ResourcePlanner(root, {
      readResources: async () => ({ totalMemoryBytes, availableMemoryBytes, diskTotalBytes: 128 * GIB, diskFreeBytes: 80 * GIB }),
      benchmark: async () => ({ measuredAt: new Date(0).toISOString(), sampleBytes: 16 * MIB, storageBytesPerSecond: 512 * MIB,
        memoryBytesPerSecond: 16 * GIB, cacheHit: true, volumeId: volumes })
    });
    const review = async (projectsLarge: boolean, options?: { id: string; autoIncrease: boolean; totalBytes?: number; availableBytes?: number;
      spill?: { selectionId?: string; directories: string[] } }) => {
      const planner = measured(options?.totalBytes ?? (options ? 2 * GIB : 16 * GIB),
        options?.availableBytes ?? (options ? 2 * GIB : 14 * GIB));
      const request: FullMergeStartRequest = { operationId: options?.id ?? (projectsLarge ? "review-projection" : "review-noise"), parentIds,
        ...(options?.spill?.selectionId ? { spillPoolSelectionId: options.spill.selectionId } : {}),
        hardwareTier: "micro", name: "Projection fixture", config: { ...DEFAULT_CONFIG, architectureChoice: "mini",
          name: "Projection fixture", idleCognition: false,
          workingMemorySlots: 256, contextWindowTokens: 256, memoryResidentItems: 256, storagePoolBytes: 128 * MIB,
          storagePoolMode: "auto", workingMemoryMode: "auto", memoryOffloadBytes: 0, extendedWorkingMemory: false,
          ...(options ? { systemRamMode: "manual", systemRamSharePercent: 30, deviceResources: { version: 1,
            allocations: [{ deviceId: "ram:system", enabled: true, mode: "manual", percent: 30, autoIncrease: options.autoIncrease }],
            allowStorageSpill: Boolean(options.spill?.directories.length), autoIncreaseStorage: false,
            storageDirectories: options.spill?.directories ?? [] } } : {}) },
        accessPolicy: { credentials: "none", mcp: "disabled", toolPermissions: [] } };
      validateFullMergeReview(request);
      const targetDirectory = fullMergeTargetDirectory(root, request, targetBrainId), blobs = join(targetDirectory, "merge", "blobs");
      await mkdir(blobs, { recursive: true });
      const rows: FullMergeStoredFile[] = [];
      for (const id of parentIds) {
        const conversation = await book(id + "-" + request.operationId + ".sqlite3",
          "CREATE TABLE meta(key TEXT,value TEXT); CREATE TABLE entries(payload_json TEXT); " +
          `INSERT INTO meta VALUES('brain_id','${id}'),('format','omni-neural-conversation-ledger')`);
        const engine = join(targetDirectory, "merge", "parents", id, "engine");
        const state = projectsLarge ? large : small, noise = projectsLarge ? small : large;
        for (const [name, raw] of [["brain.json", Buffer.from(nativeRoot(id))], ["conversation.sqlite3", conversation],
          ["state/replay.sqlite3", id === "smaller" ? state : small], ["state/working-memory.sqlite3", id === "larger" ? state : small],
          ["artifacts/noise.sqlite3", noise]] as const) {
          const path = join(engine, name);
          await mkdir(dirname(path), { recursive: true }); await writeFile(path, raw);
          rows.push({ parentId: id, path: "engine/" + name, sha256: sha(raw), bytes: raw.length, mode: 0o600 });
          if (name === "brain.json") await writeFile(join(blobs, sha(raw)), raw);
        }
      }
      const input: FullMergeAssemblyInput = { targetBrainId, targetDirectory, request,
        parents: parentIds.map(brainId => ({ brainId, name: brainId, generationSha256: sha(brainId), ancestry: [] })),
        files: id => rows.filter(row => !id || row.parentId === id), blobPath: digest => join(blobs, digest),
        reserve: async () => {}, checkpoint: async () => {}, materializeParent: async id => join(targetDirectory, "merge", "parents", id) };
      return prepareMiniFullMerge(input, planner);
    };
    const noise = await review(false), opaque = await review(true);
    expect(opaque.retainedParentBytes).toBe(noise.retainedParentBytes);
    // 80 joined features: 32→80 occupies three source widths, 48→80
    // occupies two; each conservative staging envelope is three copies.
    expect(opaque.requiredStorageBytes - noise.requiredStorageBytes).toBe(15 * (large.length - small.length));
    expect(opaque.plan.diskSpace.operationWriteBytes).toBe(opaque.requiredStorageBytes);
    const ampleResources = { totalBytes: 16 * GIB, availableBytes: 14 * GIB, autoIncrease: true };
    const direct = await review(false, { id: "no-spill-destination", ...ampleResources });
    const drives = [join(root, "approved-cold-pages")];
    const picked = await review(false, { id: "with-spill-destination", ...ampleResources,
      spill: { directories: drives, selectionId: "approved-for-new-owner" } });
    expect(picked.config.deviceResources).toMatchObject({ storageDirectories: drives, allowStorageSpill: true });
    expect(picked).toMatchObject({ spillPoolSelectionId: "approved-for-new-owner", pager: { scratchBytes: 0 } });
    expect(picked.requiredStorageBytes).toBe(direct.requiredStorageBytes);
    expect(picked.requiredRamBytes).toBe(direct.requiredRamBytes);
    await expect(review(false, { id: "unapproved-spill-destination", ...ampleResources,
      spill: { directories: drives } })).rejects.toThrow(/choose.*spill/i);
    await expect(review(false, { id: "selection-without-drives", ...ampleResources,
      spill: { directories: [], selectionId: "unused-selection" } })).rejects.toThrow(/spill/i);

    await expect(review(false, { id: "fixed-low", autoIncrease: false })).rejects.toThrow(/CPU allocation/i);
    const grown = await review(false, { id: "opted-in", autoIncrease: true });
    expect(grown.config).toMatchObject({ systemRamSharePercent: 30, contextWindowTokens: 256, workingMemorySlots: 256 });
    expect(grown.plan.resources.systemRamBaselineBudgetBytes).toBe(Math.floor(1856 * MIB * .30));
    expect(grown.plan.resources.systemRamBudgetBytes).toBeGreaterThan(grown.requiredRamBytes / .90);
    const admission = connectedMiniRuntimeRamAdmission({ rcc: grown.plan, ramPreference: grown.ramPreference,
      requiredCurrentRamBytes: grown.minimumRamGrantBytes });
    expect(admission).toMatchObject({ mode: "auto", maximumBytes: 1856 * MIB, minimumBytes: grown.plan.resources.systemRamBudgetBytes });
    expect(grown.workerAdmissionIssued).toBe(false);
    await expect(review(false, { id: "no-real-headroom", autoIncrease: true, availableBytes: 200 * MIB })).rejects.toThrow(/CPU allocation/i);
    const ample = await review(false, { id: "ample-ram-opted-in", autoIncrease: true, totalBytes: 16 * GIB, availableBytes: 14 * GIB });
    expect(ample.plan.resources.systemRamBaselineBudgetBytes).toBeUndefined();
    const fairShare = connectedMiniRuntimeRamAdmission({ rcc: ample.plan, ramPreference: ample.ramPreference,
      requiredCurrentRamBytes: ample.minimumRamGrantBytes });
    expect(fairShare.minimumBytes).toBeGreaterThan(ample.requiredRamBytes / .90);
  } finally {
    journal.mockRestore();
    await rm(root, { recursive: true, force: true });
  }
});

describe.skipIf(!python)("frozen native Mini merge preparation", () => {
  let root: string;
  let planner: ResourcePlanner;
  let volumeId: string;
  const measured = (availableMemoryBytes = 14 * GIB) => new ResourcePlanner(root, { readResources: async () => ({ totalMemoryBytes: 16 * GIB, availableMemoryBytes,
    diskTotalBytes: 128 * GIB, diskFreeBytes: 80 * GIB }), benchmark: async () => ({ measuredAt: new Date(0).toISOString(),
    sampleBytes: 16 * MIB, storageBytesPerSecond: 512 * MIB, memoryBytesPerSecond: 16 * GIB, cacheHit: true, volumeId }) });
  beforeAll(async () => {
    root = await realpath(await mkdtemp(join(tmpdir(), "mini-full-merge-main-rcc-")));
    await promisify(execFile)(python!, ["-B", "tests/fixtures/miniConnectedRuntimePlanBridge.py", root], {
      env: { ...process.env, OMNI_HOME: root, OMNI_UNLEARNING_SOURCE_FENCE_ROOT: join(root, "private-fences"), OMP_NUM_THREADS: "1", OPENBLAS_NUM_THREADS: "1",
        PYTHONPATH: [process.cwd(), join(process.cwd(), "engine"), ...(process.env.PYTHONPATH ?? "").split(delimiter).filter(Boolean).map(path => resolve(path))].join(delimiter) },
      timeout: 50_000
    });
    volumeId = String((await stat(root, { bigint: true })).dev); planner = measured();
  }, 60_000);
  afterAll(async () => { if (root) await rm(root, { recursive: true, force: true }); });

  async function frozen(operationId: string, overrides: Partial<FullMergeRequest["config"]> = {}, nested = false) {
    const parentIds = ["right-mini", nested ? "saved-connected-mini" : "left-mini"];
    const request: FullMergeRequest = { operationId, parentIds, name: "Joined fixture", hardwareTier: "micro",
      config: { ...DEFAULT_CONFIG, architectureChoice: "mini", name: "Joined fixture", idleCognition: false,
        workingMemorySlots: 256, contextWindowTokens: 256, memoryResidentItems: 256, workingMemoryMode: "auto",
        extendedWorkingMemory: false, memoryOffloadBytes: 0, contextOffloadBudgetBytes: 0, storagePoolMode: "auto", storagePoolBytes: 128 * MIB,
        ...overrides }, accessPolicy: { credentials: "none", mcp: "disabled", toolPermissions: [] } };
    const targetDirectory = fullMergeTargetDirectory(root, request, targetBrainId);
    const blobs = join(targetDirectory, "merge", "blobs"), rows: FullMergeStoredFile[] = [];
    await mkdir(blobs, { recursive: true });
    const original = join(root, "saved-connected-mini", "engine"), stage = join(original, "mini-connected-sources", "regions");
    const source = (id: string) => id === "saved-connected-mini" ? original : join(stage, id === "left-mini" ? "0" : "1", "engine");
    for (const parentId of parentIds) {
      const engine = source(parentId);
      const walk = async (relative: string): Promise<void> => {
        for (const entry of await readdir(join(engine, relative), { withFileTypes: true })) {
          const child = [relative, entry.name].filter(Boolean).join("/"), path = join(engine, child);
          if (entry.isDirectory()) { await walk(child); continue; }
          const bytes = await readFile(path), checksum = sha(bytes);
          rows.push({ parentId, path: "engine/" + child, bytes: bytes.length, sha256: checksum, mode: 0o600 });
          if (child === "brain.json") await copyFile(path, join(blobs, checksum));
        }
      };
      await walk("");
    }
    const input: FullMergeAssemblyInput = { targetBrainId, targetDirectory, request,
      parents: parentIds.map(brainId => ({ brainId, name: brainId, generationSha256: sha(JSON.stringify(rows.filter(row => row.parentId === brainId))), ancestry: [] })),
      files: id => rows.filter(row => !id || row.parentId === id), blobPath: digest => join(blobs, digest), reserve: async () => {}, checkpoint: async () => {},
      materializeParent: async id => {
        const parent = join(targetDirectory, "merge", "parents", id);
        await cp(source(id), join(parent, "engine"), { recursive: true });
        return parent;
      } };
    return { input, rows };
  }

  it("binds the exact ordered retained parents and prices their unchanged real geometry and remaining writes", async () => {
    const { input, rows } = await frozen("first-merge");
    const proof = await prepareMiniFullMerge(input, planner);
    expect(proof).toMatchObject({ workerAdmissionIssued: false, selectedRootSha256: null, hardwareTier: "micro",
      config: { workingMemorySlots: 256, contextWindowTokens: 256, storagePoolBytes: 128 * MIB },
      regions: [{ brainId: "right-mini", width: 48, workingMemoryItems: 128 }, { brainId: "left-mini", width: 32, workingMemoryItems: 128 }],
      retainedParentBytes: rows.reduce((sum, row) => sum + row.bytes, 0),
      links: { packedLearnedStateBytes: 2385, trainingMasterBytes: 26024 }, pager: { scratchBytes: 0 } });
    expect(proof.parents).toEqual(input.parents.map(({ brainId, generationSha256 }) => ({ brainId, generationSha256,
      enginePath: `merge/parents/${brainId}/engine`, rootSha256: rows.find(row => row.parentId === brainId && row.path === "engine/brain.json")!.sha256 })));
    expect(proof.requiredStorageBytes).toBeGreaterThan(proof.retainedParentBytes);
    expect(proof.plan.diskSpace.operationWriteBytes).toBe(proof.requiredStorageBytes);
    expect(proof.plan.allowed).toBe(true);
    expect(proof.pager.tileBytes).toBeGreaterThan(1 * MIB);
    expect(proof.requiredRamBytes).toBeGreaterThan(2 * (proof.pager.cpuHotBytes + proof.pager.residentBytes) + proof.pager.tileBytes);
    await expect(requirePreparedMiniFullMerge(input, proof)).resolves.toBeUndefined();
    await expect(requirePreparedMiniFullMerge(input, { ...proof })).rejects.toThrow(/original.*Main|Main.*issu/i);
    const firstRoot = join(input.targetDirectory, proof.parents[0]!.enginePath, "brain.json"), raw = await readFile(firstRoot);
    expect(sha(raw)).toBe(proof.parents[0]!.rootSha256);
    await appendFile(firstRoot, "\n");
    await expect(requirePreparedMiniFullMerge(input, proof)).rejects.toThrow(/changed.*parent|parent.*changed/i);
    expect(sha(await readFile(join(root, "saved-connected-mini", "engine", "mini-connected-sources", "regions", "1", "engine", "brain.json"))))
      .toBe(proof.parents[0]!.rootSha256);
  });

  it("does not resize reviewed context, raise the pool, or duplicate a nested retained region", async () => {
    const disk = await frozen("small-disk", { storagePoolBytes: 1 });
    await expect(prepareMiniFullMerge(disk.input, planner)).rejects.toThrow(/reviewed.*storage pool|storage pool.*reviewed/i);
    const context = await frozen("changed-context", { contextWindowTokens: 255 });
    await expect(prepareMiniFullMerge(context.input, planner)).rejects.toThrow(/context.*original|original.*context/i);
    const nested = await frozen("foreign-nested", {}, true);
    await expect(prepareMiniFullMerge(nested.input, planner)).rejects.toThrow(/overlapping retained regional/i);
  });

  it("does not grant a tiny currently available CPU envelope under a large configured ceiling", async () => {
    const { input } = await frozen("waiting-memory");
    await expect(prepareMiniFullMerge(input, measured(128 * MIB))).rejects.toThrow(/reviewed.*CPU allocation/i);
  });
});
