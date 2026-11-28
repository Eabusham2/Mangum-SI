import { execFile } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join, resolve } from "node:path";
import { promisify } from "node:util";
import { expect, it } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { requireDiskWrite } from "../src/main/diskSpace";
import { makeMiniNativeArchitecture } from "../src/main/miniNativeArchitecture";
import { DEFAULT_CONFIG } from "../src/shared/types";

it.skipIf(process.env.OMNI_MINI_MAIN_INTEROP_TEST !== "1")(
  "forks a real Mini without recompressing the parent or sharing its future writes",
  async () => {
    const temp = await mkdtemp(join(tmpdir(), "omni-mini-local-fork-"));
    const run = async (...args: string[]) => (await promisify(execFile)(process.env.OMNI_PYTHON ?? "python3", ["-B", ...args], {
      cwd: process.cwd(), timeout: 35_000,
      env: { ...process.env, PYTHONPATH: [resolve("."), resolve("engine"), process.env.PYTHONPATH].filter(Boolean).join(delimiter),
        OMP_NUM_THREADS: "1", OPENBLAS_NUM_THREADS: "1" },
    })).stdout.trim();
    const fixture = "tests/fixtures/miniOmniArchiveBridge.py";
    try {
      const repository = new BrainRepository(temp);
      const descriptor = makeMiniNativeArchitecture({ dModel: 32, layers: 1, feedForward: 64, nHeads: 4,
        vsaDimensions: 64, routerNeurons: 24, modalityChannels: 8, imageSize: 8, audioSamples: 64, videoFrames: 2,
        workingMemoryItems: 128, workspaceLatents: 32, vocabSize: 261, maxSequenceLength: 256,
        liquidSteps: 4, liquidMode: "cfc" }, "micro");
      const parent = await repository.create({ ...DEFAULT_CONFIG, name: "Local Mini parent fixture",
        architectureChoice: "mini", nativeArchitecture: descriptor, contextWindowTokens: 256,
        workingMemorySlots: 128, idleCognition: false });
      const source = repository.brainDirectory(parent.id), parentRoot = join(source, "engine", "brain.json");
      await run(fixture, "create", source, parent.name);
      const expected = JSON.parse(await run(fixture, "reopen", source));
      const original = await readFile(parentRoot);
      const child = await repository.fork(parent.id, "Local Mini child fixture");
      const target = repository.brainDirectory(child.id), childEngine = join(target, "engine");
      expect(child.id).not.toBe(parent.id);
      expect(child.lineage.parentId).toBe(parent.id);
      expect(child.config.nativeArchitecture?.sha256).toBe(descriptor.sha256);
      expect(JSON.parse(await run(fixture, "reopen", target))).toEqual(expected);
      const root = JSON.parse(await readFile(join(childEngine, "brain.json"), "utf8"));
      const parentState = JSON.parse(original.toString("utf8"));
      expect(root.mini_application_checkpoint.coreSha256).toBe(parentState.mini_application_checkpoint.coreSha256);
      expect(root.mutable_state.activeGeneration).not.toBe(parentState.mutable_state.activeGeneration);
      await expect(readFile(join(childEngine, "core.safetensors"))).rejects.toMatchObject({ code: "ENOENT" });

      await run("-c", "from pathlib import Path\nimport sys\nfrom omni_core.brain import AdaptiveBrain\np = Path(sys.argv[1])\nb = AdaptiveBrain.load(p, expected_brain_id=p.name)\ntry:\n b._apply_supervised_dialogue('child fixture cue', 'new')\n b.save()\nfinally:\n b.close()", target);
      expect(JSON.parse(await run(fixture, "reopen", target)).checksum).not.toBe(expected.checksum);
      expect(await readFile(parentRoot)).toEqual(original);
      expect(JSON.parse(await run(fixture, "reopen", source))).toEqual(expected);

      const before = (await repository.list()).length;
      let sourceMoved = false;
      await expect(repository.fork(parent.id, "Fixture moving Mini parent", {
        signal: new AbortController().signal, checkDisk: (path, operationWriteBytes) => requireDiskWrite(path, { operationWriteBytes }),
        checkpoint: async event => {
          if (event?.phase === "promoting" && !sourceMoved) {
            sourceMoved = true;
            await writeFile(parentRoot, Buffer.concat([original, Buffer.from("\n")]));
          }
        },
      })).rejects.toThrow(/Mini fork source changed/);
      expect(sourceMoved).toBe(true);
      expect((await repository.list()).length).toBe(before);
    } finally {
      await rm(temp, { recursive: true, force: true });
    }
  }, 60_000,
);
