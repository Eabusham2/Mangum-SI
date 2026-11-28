import { execFile } from "node:child_process";
import { mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join, resolve } from "node:path";
import { promisify } from "node:util";
import { expect, it } from "vitest";
import { readSavedMiniArchiveJournal } from "../src/main/miniOmniArchive";
import { GIB, MIB, ResourcePlanner } from "../src/main/resourcePlanner";

const python = process.env.OMNI_MINI_RCC_PYTHON;
const brainId = "pooled-workstation-fixture";

it.skipIf(!python)("verifies and cold reopens the real Workstation pooled Mini owner streams", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "mini-pooled-native-")));
  const storage = join(root, brainId), engine = join(storage, "engine");
  let passed = false;
  try {
    // Fixture measurements only: the descriptor, constructor and saved
    // checkpoints are production ones; no curriculum or live source is used.
    const planner = new ResourcePlanner(root, {
      readResources: async () => ({ totalMemoryBytes: 16 * GIB, availableMemoryBytes: 14 * GIB,
        diskTotalBytes: 256 * GIB, diskFreeBytes: 24 * GIB }),
      benchmark: async () => ({ measuredAt: new Date(0).toISOString(), sampleBytes: 4 * MIB,
        memoryBytesPerSecond: 12 * GIB, storageBytesPerSecond: 300 * MIB, cacheHit: true })
    });
    const { nativeArchitecture: descriptor, allowed } = await planner.plan({ mode: "manual", architectureChoice: "mini",
      hardwareTier: "workstation", requestedItems: "32", requestedContextTokens: "2048", systemRamMode: "manual",
      systemRamSharePercent: 30, storagePoolMode: "manual", storagePoolBytes: String(3 * GIB) }, { enforceContextFloor: true });
    expect(allowed).toBe(true);
    if (descriptor?.formatVersion !== 8) throw new Error("Expected a genuine Mini Workstation selection.");
    const input = join(root, "selected-native.json");
    await writeFile(input, JSON.stringify(descriptor), { flag: "wx", mode: 0o600 });
    const env = { ...process.env };
    for (const key of ["OMNI_SHARED_RESOURCE_LEDGER", "OMNI_MEMORY_OWNER_SCOPE", "OMNI_MEMORY_BRAIN_OWNER_ID",
      "OMNI_MEMORY_BRAIN_WORKER_PID", "OMNI_MEMORY_OWNER_SESSION", "OMNI_MEMORY_OWNER_PID", "OMNI_PACKAGED_ENGINE_REQUIRED"]) delete env[key];
    Object.assign(env, { OMNI_HOME: root, OMNI_UNLEARNING_SOURCE_FENCE_ROOT: join(root, "private-fences"),
      OMNI_SHARED_RESOURCE_LEDGER: join(root, "fixture-quotas.sqlite3"), OMP_NUM_THREADS: "1", OPENBLAS_NUM_THREADS: "1",
      PYTHONDONTWRITEBYTECODE: "1", PYTHONPATH: [process.cwd(), join(process.cwd(), "engine"),
        ...(process.env.PYTHONPATH ?? "").split(delimiter).filter(Boolean).map(path => resolve(path))].join(delimiter) });
    await promisify(execFile)(python!, ["-B", "tests/fixtures/miniPooledWorkstationBridge.py", storage, input], {
      env, timeout: 55_000, maxBuffer: 64 * 1024
    });
    const metadataPath = join(engine, "brain.json");
    const proof = await readSavedMiniArchiveJournal({ boundaryDirectory: storage, metadataPath, stateDirectory: join(engine, "state") }, brainId, {});
    expect(proof.descriptor).toEqual(descriptor);
    expect(proof.descriptor.runtimeProfile).toBe("native-mini-littlebit-f16-pooled-v1");
    expect(proof.descriptor.sizing.artifactPayloadBytes).toBe(238_213);
    expect(proof.parameterChecksum).toMatch(/^[0-9a-f]{64}$/);
    const selected = await readFile(metadataPath);
    const { stdout } = await promisify(execFile)(python!, ["-B", "-c", `
from pathlib import Path
import sys
from omni_core.brain import AdaptiveBrain
storage, owner = Path(sys.argv[1]), sys.argv[2]
brain = AdaptiveBrain.load(storage, expected_brain_id=owner)
try:
    assert brain.config.d_model == 192 and brain.config.n_layers == 6
    print(brain.parameter_checksum())
finally:
    brain.close()
`, storage, brainId], { env, timeout: 35_000, maxBuffer: 64 * 1024 });
    expect(stdout.trim().split(/\r?\n/).at(-1)).toBe(proof.parameterChecksum);
    expect(await readFile(metadataPath)).toEqual(selected);
    passed = true;
  } finally {
    if (passed) await rm(root, { recursive: true, force: true });
  }
}, 75_000);
