import { createHash } from "node:crypto";
import { mkdtemp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";
import { nativeExecutionFiles, snapshotNativeExecution } from "../src/main/executionCheckpointPortability";

// FILE-DATA only: deliberately invalid tensor bytes remain opaque evidence.
// No brain.json, MSS, model, Source, cursor or execution authority is forged.
it("preserves exact known-unselected files without making a continuation, and rejects contradictory active DATA", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-unselected-execution-data-"));
  let passed = false;
  try {
    const source = join(root, "source"), target = join(root, "target");
    const checkpointId = "a".repeat(32), relative = `.execution/${checkpointId}`;
    const bytes = Buffer.from("incomplete original tensor\0not a model");
    await mkdir(join(source, relative), { recursive: true });
    await mkdir(target);
    await writeFile(join(source, relative, "t-0.safetensors"), bytes);
    const marker = {
      format: "omni-native-unselected-execution-evidence", version: 1, brainId: "original", checkpointId,
      origin: { brainId: "original", rootBrainId: "original", turnId: "turn-1", originalRequestId: "request-1", inputSha256: "b".repeat(64) },
      files: { "t-0.safetensors": { bytes: bytes.length, sha256: createHash("sha256").update(bytes).digest("hex") } },
    };
    const markerBytes = Buffer.from(JSON.stringify(marker));
    await writeFile(join(source, relative, "UNSELECTED.json"), markerBytes);
    const original = await nativeExecutionFiles(source, "original");
    expect(original.manifests).toEqual([]);
    expect(original.active).toBeUndefined();
    expect(original.unselected).toHaveLength(1);
    expect([...original.files.keys()].sort()).toEqual([`${relative}/UNSELECTED.json`, `${relative}/t-0.safetensors`]);
    await snapshotNativeExecution(source, target, { sourceBrainId: "original", targetBrainId: "copy" });
    const copied = await nativeExecutionFiles(target, "copy");
    expect(copied.manifests).toEqual([]);
    expect(copied.active).toBeUndefined();
    expect(await readFile(join(target, relative, "t-0.safetensors"))).toEqual(bytes);
    expect(JSON.parse(await readFile(join(target, relative, "UNSELECTED.json"), "utf8"))).toEqual({ ...marker, brainId: "copy" });
    expect(await readFile(join(source, relative, "UNSELECTED.json"))).toEqual(markerBytes);
    await writeFile(join(source, ".execution", "active.json"), JSON.stringify({ brainId: "original", checkpointId, manifestSha256: "c".repeat(64) }));
    await expect(nativeExecutionFiles(source, "original")).rejects.toThrow("contradicts known-unselected evidence");
    expect(await readFile(join(source, relative, "t-0.safetensors"))).toEqual(bytes);
    passed = true;
  } finally {
    if (passed) await rm(root, { recursive: true, force: true });
    else process.stderr.write(`Retained unselected FILE-DATA evidence: ${root}\n`);
  }
});
