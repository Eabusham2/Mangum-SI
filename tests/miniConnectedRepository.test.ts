import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { requireFullMergeSnapshotArchitecture } from "../src/main/fullMergeArchitecture";
import { DEFAULT_CONFIG } from "../src/shared/types";

const python = process.env.OMNI_MINI_RCC_PYTHON;
const id = "saved-connected-mini";
const when = "2026-01-01T00:00:00.000Z";
const sha = (bytes: Buffer) => createHash("sha256").update(bytes).digest("hex");

describe.skipIf(!python)("desktop repository reads an actual saved Mini format-9 graph", () => {
  let root: string, engine: string, outer: string, repository: BrainRepository, descriptor: unknown, originalRoot: unknown;
  beforeAll(async () => {
    root = await mkdtemp(join(tmpdir(), "mini-connected-repository-"));
    const storage = join(root, id);
    engine = join(storage, "engine");
    outer = join(storage, "brain.json");
    const fixture = await promisify(execFile)(python!, ["-B", "tests/fixtures/miniConnectedRuntimePlanBridge.py", root], {
      cwd: process.cwd(), env: { ...process.env, PYTHONPATH: [process.cwd(), join(process.cwd(), "engine"), process.env.PYTHONPATH].filter(Boolean).join(delimiter),
        OMP_NUM_THREADS: "1", OPENBLAS_NUM_THREADS: "1" }, timeout: 50_000
    });
    originalRoot = JSON.parse(fixture.stdout.trim()).initial;
    descriptor = JSON.parse(await readFile(join(engine, "mini-connected-sources", "mini-connected-sources.json"), "utf8"));
    repository = new BrainRepository(root);
  }, 60_000);
  afterAll(async () => { if (root) await rm(root, { recursive: true, force: true }); });

  async function document(config: Record<string, unknown> = {}) {
    await writeFile(outer, JSON.stringify({ schemaVersion: 1, releaseFormat: "stable-1.0", id, name: "Joined fixture",
      createdAt: when, updatedAt: when, readiness: { state: "ready", startedAt: when, completedAt: when },
      lineage: { rootId: id, generation: 0 }, config: { ...DEFAULT_CONFIG, name: "Joined fixture",
        architectureChoice: "mini", nativeArchitecture: descriptor, workingMemorySlots: 256, contextWindowTokens: 256, ...config } }));
  }

  it("restores the selected connected Mini generation and rolls back an unacknowledged promotion", async () => {
    await document();
    const rootFile = join(engine, "brain.json"), selected = await readFile(rootFile);
    const recovery = await repository.snapshot(id, "Selected connected fixture");
    const current = JSON.stringify(originalRoot);
    await writeFile(rootFile, current);
    await document({ name: "Changed after the checkpoint" });
    const laterEvidence = join(engine, "later-evidence.txt");
    await writeFile(laterEvidence, "A later host record must survive recovery.");
    await repository.get(id); // Perform any ordinary display migration before sealing the rollback baseline.
    const currentOuter = await readFile(outer), promoted = async () => {
      expect(await readFile(rootFile)).toEqual(selected);
      expect((await repository.get(id)).name).toBe("Joined fixture");
    };
    await expect(repository.restoreSnapshot(id, recovery.id, undefined, async () => {
      await promoted(); throw new Error("Fixture promotion refused");
    })).rejects.toThrow("Fixture promotion refused");
    expect(await readFile(rootFile, "utf8")).toBe(current);
    expect(await readFile(outer)).toEqual(currentOuter);
    const restored = await repository.restoreSnapshot(id, recovery.id, undefined, promoted);
    expect(restored).toMatchObject({ id, name: "Joined fixture", config: { architectureChoice: "mini", nativeArchitecture: descriptor },
      provenance: { originKind: "merged-native" } });
    expect(await readFile(rootFile)).toEqual(selected);
    expect(await readFile(laterEvidence, "utf8")).toBe("A later host record must survive recovery.");
    expect((await repository.conversationPage(id)).brainId).toBe(id);
  }, 60_000);

  it("recognizes two exact original Mini8 configurations as same-family merge input, not an admission grant", async () => {
    const configs = await Promise.all([0, 1].map(async index => JSON.parse(await readFile(
      join(engine, "mini-connected-sources", "regions", String(index), "engine", "brain.json"), "utf8")).config));
    const destination = { architectureChoice: "mini", hardwareTier: "micro" };
    expect(requireFullMergeSnapshotArchitecture(configs, destination)).toBe("mini");
    expect(() => requireFullMergeSnapshotArchitecture([
      configs[0], { ...configs[1], native_architecture: { ...configs[1].native_architecture, sha256: "0".repeat(64) } }
    ], destination)).toThrow();
    expect(() => requireFullMergeSnapshotArchitecture(configs, { ...destination, nativeArchitecture: descriptor })).toThrow(/destination.*descriptor/i);
    expect(() => requireFullMergeSnapshotArchitecture([configs[0], { architectureChoice: "basic" }], destination)).toThrow(/Merge only/i);
  });

  it("keeps exact format 9 and supplies actual native merged provenance on get and list only", async () => {
    await document();
    const metadata = await readFile(join(engine, "brain.json")), before = (await readdir(engine)).sort();
    const brain = await repository.get(id, false);
    expect(brain.config.nativeArchitecture).toEqual(descriptor);
    expect(brain.readiness.state).toBe("ready");
    expect(brain.provenance).toMatchObject({ originKind: "merged-native", merge: { parentIds: ["left-mini", "right-mini"], initialCurriculumRerun: false } });
    expect(await repository.list()).toContainEqual(expect.objectContaining({ id, architectureChoice: "mini", provenance: brain.provenance }));
    expect(await repository.readMiniConnectedSource(id)).toMatchObject({ selectedRootSha256: sha(metadata),
      brainId: id, descriptor, contextWindowTokens: 256, workingMemorySlots: 256, neuralEngineVerified: false });
    await expect(repository.create(brain.config)).rejects.toThrow(/Mini native runtime is not available/i);
    await expect(repository.save(brain)).rejects.toThrow(/Mini native runtime is not available/i);
    await expect(repository.updateConfig(id, { ...DEFAULT_CONFIG, name: "not a solo rewrite" })).rejects.toThrow(/Mini native runtime is not available/i);
    await expect(repository.duplicate(id)).rejects.toThrow(/Mini native runtime is not available/i);
    await expect(repository.exportBundle(id, join(root, "no-archive.omni"))).rejects.toThrow(/birth|origin|ENOENT/i);
    expect(await readFile(join(engine, "brain.json"))).toEqual(metadata);
    expect((await readdir(engine)).sort()).toEqual(before);
  }, 60_000);

  it("rejects an actual format-9 Root presented as Mini8 and refuses altered selected bytes or saved workspace", async () => {
    const retained = JSON.parse(await readFile(join(engine, "mini-connected-sources", "regions", "0", "engine", "brain.json"), "utf8"));
    await document({ nativeArchitecture: retained.config.native_architecture, workingMemorySlots: 128 });
    await expect(repository.get(id, false)).rejects.toThrow(/Connected Mini.*descriptor/i);
    await document({ workingMemorySlots: 128 });
    await expect(repository.get(id, false)).rejects.toThrow(/Connected Mini.*workspace/i);
    await document();
    const selected = JSON.parse(await readFile(join(engine, "brain.json"), "utf8"));
    const bank = join(engine, selected.selectedLinkBank.path), bytes = await readFile(bank), changed = Buffer.from(bytes);
    changed[changed.length - 1] = (changed.at(-1) ?? 0) ^ 1;
    await writeFile(bank, changed);
    try { await expect(repository.get(id, false)).rejects.toThrow(/Connected Mini.*checksum/i); }
    finally { await writeFile(bank, bytes); }
  }, 60_000);

  it("does not let legacy Active Mode migration write the readonly connected document or block existing instances", async () => {
    await document({ idleCognition: true });
    await rm(join(root, ".active-mode-policy.json"), { force: true });
    const ordinary = join(root, "ordinary-fixture");
    await mkdir(ordinary);
    await writeFile(join(ordinary, "brain.json"), JSON.stringify({ schemaVersion: 1, releaseFormat: "stable-1.0",
      id: "ordinary-fixture", name: "Ordinary fixture", updatedAt: "2026-01-02T00:00:00.000Z",
      config: { ...DEFAULT_CONFIG, idleCognition: true } }));
    const fresh = new BrainRepository(root);
    await expect(fresh.migrateIndependentActiveMode()).resolves.toBeUndefined();
    expect((await fresh.get(id, false)).config.idleCognition).toBe(true);
  }, 60_000);
});
