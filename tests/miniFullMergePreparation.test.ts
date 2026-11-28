import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { appendFile, cp, copyFile, mkdir, mkdtemp, readFile, readdir, realpath, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join, resolve } from "node:path";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { fullMergeTargetDirectory, type FullMergeAssemblyInput, type FullMergeRequest, type FullMergeStoredFile } from "../src/main/fullBrainMerge";
import { prepareMiniFullMerge, requirePreparedMiniFullMerge } from "../src/main/miniFullMergePreparation";
import { GIB, MIB, ResourcePlanner } from "../src/main/resourcePlanner";
import { DEFAULT_CONFIG } from "../src/shared/types";

const python = process.env.OMNI_MINI_RCC_PYTHON;
const targetBrainId = "joined-from-frozen";
const sha = (value: string | Buffer) => createHash("sha256").update(value).digest("hex");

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
