import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { cp, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join, resolve } from "node:path";
import { promisify } from "node:util";
import { expect, it } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { requireDiskWrite } from "../src/main/diskSpace";
import { nativeExecutionFiles, snapshotNativeExecution } from "../src/main/executionCheckpointPortability";
import { makeMiniNativeArchitecture } from "../src/main/miniNativeArchitecture";
import { readSavedMiniRuntimeShape } from "../src/main/savedRuntimeShape";
import { DEFAULT_CONFIG } from "../src/shared/types";

const python = promisify(execFile);
async function savedWorkerFrontier(storage: string): Promise<void> {
  await python(process.env.OMNI_PYTHON ?? "python3", ["-B", "tests/engine/mini_execution_main_fixture.py", storage], {
    cwd: process.cwd(), timeout: 35_000,
    env: { ...process.env, PYTHONPATH: [resolve("."), resolve("engine"), process.env.PYTHONPATH].filter(Boolean).join(delimiter),
      OMP_NUM_THREADS: "1", OPENBLAS_NUM_THREADS: "1" },
  });
}

it.skipIf(process.env.OMNI_MINI_MAIN_INTEROP_TEST !== "1")(
  "verifies a Worker-saved Mini frontier and the exact selected LittleBit files before any copy",
  async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-mini-native-execution-main-"));
    const id = "mini-main-pause";
    const engine = join(root, id, "engine"), other = join(root, "copy", "engine");
    try {
      await savedWorkerFrontier(join(root, id));
      const active = await nativeExecutionFiles(engine, id);
      expect(active.active?.brainId).toBe(id);
      const selected = active.manifests.find(item => item.name.endsWith(`m-${active.active?.manifestSha256}.json`));
      expect(selected?.value).toMatchObject({ status: "suspended", frontier: { phase: "native-private-search-boundary" } });

      await cp(engine, other, { recursive: true });
      const verified = await nativeExecutionFiles(other, id);
      expect(verified.active).toEqual(active.active);
      await expect(snapshotNativeExecution(engine, join(root, "another"), { sourceBrainId: id, targetBrainId: "another" }))
        .rejects.toThrow(/Mini.*identity.*continuation/i);

      const journal = JSON.parse(await readFile(join(other, "brain.json"), "utf8"));
      const core = join(other, `state/blobs/${journal.mini_application_checkpoint.coreSha256}.safetensors`);
      const original = await readFile(core);
      original[original.length - 1] = original[original.length - 1]! ^ 1;
      await writeFile(core, original);
      await expect(nativeExecutionFiles(other, id)).rejects.toThrow(/checksum/i);
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  }, 45_000,
);

it.skipIf(process.env.OMNI_MINI_MAIN_INTEROP_TEST !== "1")(
  "forks the exact selected Mini agent handoff without moving the parent cursor",
  async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-mini-agent-fork-"));
    const descriptor = makeMiniNativeArchitecture({ dModel: 32, layers: 1, feedForward: 64, nHeads: 4,
      vsaDimensions: 64, routerNeurons: 24, modalityChannels: 8, imageSize: 8, audioSamples: 64, videoFrames: 2,
      workingMemoryItems: 128, workspaceLatents: 32, vocabSize: 261, maxSequenceLength: 256,
      liquidSteps: 4, liquidMode: "cfc" }, "micro");
    try {
      const repository = new BrainRepository(join(root, "library"));
      const parent = await repository.create({ ...DEFAULT_CONFIG, name: "Mini agent handoff fixture",
        architectureChoice: "mini", nativeArchitecture: descriptor, contextWindowTokens: 256,
        workingMemorySlots: 128, idleCognition: false });
      const storage = repository.brainDirectory(parent.id), fixture = join(root, "worker", parent.id);
      await savedWorkerFrontier(fixture);
      const engine = join(storage, "engine");
      await cp(join(fixture, "engine"), engine, { recursive: true });

      // The Worker supplied the actual neural, RNG and private activity files.
      // Supply one inert selected action at the Main handoff boundary; this
      // fixture does not ask the toy brain to learn or autonomously call Spawn.
      const witness = await nativeExecutionFiles(engine, parent.id);
      const active = witness.active!;
      const activePath = join(engine, ".execution", "active.json");
      const envelope = JSON.parse(await readFile(join(engine, ".execution", active.checkpointId, `m-${active.manifestSha256}.json`), "utf8"));
      const actionId = "a".repeat(32), turnId = envelope.frontier.turnId;
      const action = { actionId, kind: "agent", toolId: "agent.fork", action: "spawn",
        bestWorkDeferredResult: true, arguments: { objective: "Read the fixture" } };
      envelope.phase = "selected-replay";
      envelope.frontier.phase = "native-text-token-boundary";
      envelope.worker.actions = envelope.presentation.actions = [action];
      envelope.worker.inbox.awaiting = [actionId];
      envelope.worker.inbox.expected[actionId] = ["agent.fork", "spawn"];
      const raw = JSON.stringify(envelope), digest = createHash("sha256").update(raw).digest("hex");
      await writeFile(join(engine, ".execution", active.checkpointId, `m-${digest}.json`), raw);
      await writeFile(activePath, JSON.stringify({ ...active, manifestSha256: digest }));
      const committed = await readFile(activePath), before = await readSavedMiniRuntimeShape(storage, parent.id);
      const operation = { signal: new AbortController().signal, checkpoint: async () => {},
        checkDisk: (path: string, operationWriteBytes: number) => requireDiskWrite(path, { operationWriteBytes }) };
      await expect(repository.forkCommittedForAgent(parent.id, "Wrong Mini handoff",
        { checkpointId: active.checkpointId, turnId, actionId: "b".repeat(32) }, operation)).rejects.toThrow(/selected pending Spawn/);
      const child = await repository.forkCommittedForAgent(parent.id, "Exact Mini child",
        { checkpointId: active.checkpointId, turnId, actionId }, operation);
      const childStorage = repository.brainDirectory(child.id), childEngine = join(childStorage, "engine");
      const actual = await readSavedMiniRuntimeShape(childStorage, child.id);
      expect(actual.parameterChecksum).toBe(before.parameterChecksum);
      expect(actual.miniState.coreSha256).toBe(before.miniState.coreSha256);
      expect(actual.stateGeneration).not.toBe(before.stateGeneration);
      expect((await nativeExecutionFiles(childEngine, child.id)).active).toBeUndefined();
      expect(await readFile(activePath)).toEqual(committed);
      expect((await nativeExecutionFiles(engine, parent.id)).active?.manifestSha256).toBe(digest);
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  }, 60_000,
);
