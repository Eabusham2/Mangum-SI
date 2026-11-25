import { createHash } from "node:crypto";
import { mkdtemp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";
import { hasPassiveNativeExecutionHistory, nativeExecutionFiles, snapshotNativeExecution } from "../src/main/executionCheckpointPortability";
import { assertOmniBundleFeatures, OMNI_BUNDLE_REQUIRED_FEATURES, PASSIVE_EXECUTION_HISTORY_REQUIRED_FEATURE } from "../src/main/wholeBrainCatalogArchive";

// FILE-DATA ONLY. These deliberately incomplete records/invalid tensor bytes
// cannot be a model, learned Root/MSS, cursor or execution Source fixture.
const sha = (bytes: Uint8Array | string) => createHash("sha256").update(bytes).digest("hex");
async function evidence(base: string, disposition: "completed" | "historical-not-selected") {
  const id = "a".repeat(32), directory = join(base, ".execution", id);
  await mkdir(directory, { recursive: true });
  const terminal = Buffer.from(JSON.stringify({ brainId: "author", checkpointId: id, version: 2,
    frontier: { phase: "native-chat-finalization-boundary" }, status: "completed", originalRequestId: "request-original" }));
  const old = Buffer.from(JSON.stringify({ originalRequestId: "request-original", status: "suspended", opaque: "not an executable manifest" }));
  const root = Buffer.from(JSON.stringify({ brain_id: "author", ...(disposition === "completed" ? {
    native_execution: { checkpointId: id, status: "completed" } } : {}) }));
  const active = Buffer.from(JSON.stringify({ brainId: "author", checkpointId: disposition === "completed" ? id : "b".repeat(32),
    manifestSha256: disposition === "completed" ? sha(terminal) : "c".repeat(64) }));
  const entries: Record<string, Buffer> = { "SOURCE-ROOT.json": root, "SOURCE-ACTIVE.json": active,
    "t-0.safetensors": Buffer.from("original incomplete bytes\0not a learned model"), [`m-${sha(old)}.json`]: old,
    ...(disposition === "completed" ? { [`m-${sha(terminal)}.json`]: terminal } : {}) };
  for (const [name, bytes] of Object.entries(entries)) await writeFile(join(directory, name), bytes);
  const marker = { format: "omni-native-passive-execution-history", version: 1, brainId: "storage-b", checkpointId: id,
    origin: { brainId: "author", disposition, sourceRootSha256: sha(root), sourceActiveSha256: sha(active),
      terminalManifestSha256: disposition === "completed" ? sha(terminal) : null },
    files: Object.fromEntries(Object.entries(entries).map(([name, bytes]) => [name, { bytes: bytes.length, sha256: sha(bytes) }])) };
  await writeFile(join(directory, "PASSIVE.json"), JSON.stringify(marker));
  return { id, directory, entries, marker };
}

it("preserves all passive terminal aliases, original authors/Root/selectors and invalid opaque bytes across a storage-ID copy", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-passive-history-data-")); let passed = false;
  try {
    const source = join(root, "source"), target = join(root, "target"), original = await evidence(source, "completed");
    await mkdir(target);
    const before = await nativeExecutionFiles(source, "storage-b");
    expect(before.manifests).toEqual([]); expect(before.active).toBeUndefined(); expect(before.passive).toHaveLength(1);
    await snapshotNativeExecution(source, target, { sourceBrainId: "storage-b", targetBrainId: "storage-c" });
    const copied = await nativeExecutionFiles(target, "storage-c");
    expect(copied.manifests).toEqual([]); expect(copied.active).toBeUndefined(); expect(copied.passive).toHaveLength(1);
    for (const [name, bytes] of Object.entries(original.entries)) {
      expect(await readFile(join(target, ".execution", original.id, name))).toEqual(bytes);
      expect(await readFile(join(original.directory, name))).toEqual(bytes);
    }
    expect(JSON.parse(await readFile(join(target, ".execution", original.id, "PASSIVE.json"), "utf8"))).toEqual({ ...original.marker, brainId: "storage-c" });
    passed = true;
  } finally {
    if (passed) await rm(root, { recursive: true, force: true });
    else process.stderr.write(`Retained passive FILE-DATA evidence: ${root}\n`);
  }
});

it("retains nonselected historical suspended DATA without inventing a completed or pre-Root-unselected outcome", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-passive-historical-data-")); let passed = false;
  try {
    const original = await evidence(root, "historical-not-selected"), read = await nativeExecutionFiles(root, "storage-b");
    expect(read.passive[0]!.value.origin.disposition).toBe("historical-not-selected");
    expect(read.unselected).toEqual([]); expect(read.manifests).toEqual([]); expect(read.active).toBeUndefined();
    const raw = Object.entries(original.entries).find(([name]) => name.startsWith("m-"))!;
    expect(await readFile(join(original.directory, raw[0]))).toEqual(raw[1]); passed = true;
  } finally {
    if (passed) await rm(root, { recursive: true, force: true });
    else process.stderr.write(`Retained passive historical FILE-DATA: ${root}\n`);
  }
});

it("refuses active selection of passive DATA and requires the explicit supported format2 feature", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-passive-selector-data-")); let passed = false;
  try {
    const original = await evidence(root, "completed");
    await writeFile(join(root, ".execution", "active.json"), JSON.stringify({ brainId: "storage-b", checkpointId: original.id,
      manifestSha256: original.marker.origin.terminalManifestSha256 }));
    await expect(nativeExecutionFiles(root, "storage-b")).rejects.toThrow("contradicts passive history DATA");
    expect(hasPassiveNativeExecutionHistory([`execution/current/.execution/${original.id}/PASSIVE.json`])).toBe(true);
    expect(assertOmniBundleFeatures({ format: "omni-brain", formatVersion: 2,
      requiredFeatures: [...OMNI_BUNDLE_REQUIRED_FEATURES, PASSIVE_EXECUTION_HISTORY_REQUIRED_FEATURE] })).toBe(2);
    expect(() => assertOmniBundleFeatures({ format: "omni-brain", formatVersion: 1,
      requiredFeatures: [PASSIVE_EXECUTION_HISTORY_REQUIRED_FEATURE] })).toThrow(); passed = true;
  } finally {
    if (passed) await rm(root, { recursive: true, force: true });
    else process.stderr.write(`Retained passive selector FILE-DATA: ${root}\n`);
  }
});
