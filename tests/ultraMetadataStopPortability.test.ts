/** File-only qualification over a real stopped Complete2 from the Python case.
 * No source regeneration, model/brain construction, cursor execution or ZIP
 * workflow is implied by the collector + isolated staging proof here.
 */
import { createHash } from "node:crypto";
import { lstat, mkdir, mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { expect, it, vi } from "vitest";
import { collectUltraStateFiles, stageUltraStateFiles } from "../src/main/ultraStatePortability";
import { validateNeuralConversationLedger } from "../src/main/neuralConversationIntegrity";
import { copyMutableFileIsolated } from "../src/main/mutableFileIsolation";
import { streamFileSha256 } from "../src/main/streamingZip";
import { checkedMetadataIdentityProofs } from "../src/main/ultraMetadataIdentityProvenance";

const hash = (value: Uint8Array) => createHash("sha256").update(value).digest("hex");

it.skipIf(!process.env.OMNI_ULTRA_STOPPED_ENGINE)("collects and stages exact stopped native host ancestry without a model", async () => {
  const engine = await realpath(process.env.OMNI_ULTRA_STOPPED_ENGINE!);
  const raw = await readFile(join(engine, "brain.json")), metadata = JSON.parse(raw.toString("utf8"));
  const receipt = metadata.ultraMetadataPublication;
  expect(receipt.operation).toBe("inherited-stop");
  const prior = receipt.sourceParent.pointer, selected = metadata.ultra_state.pointer;
  expect(prior.owner).toBe(selected.owner); expect(prior.revision).toBeLessThan(selected.revision);
  const admit = vi.fn((bytes: number) => {
    // This is a tiny fixture envelope, not an application grant override.
    expect(Number.isSafeInteger(bytes) && bytes >= 0 && bytes <= 128 * 1024 ** 2).toBe(true);
  });
  const options = { admit, signal: new AbortController().signal };
  const captured = await collectUltraStateFiles(engine, metadata.brain_id, options);
  const previousManifest = `ultra-state/host/${prior.generation}/manifest.json`;
  expect(captured.files.has(previousManifest)).toBe(true);
  expect(captured.files.has(receipt.resultPath.slice(7))).toBe(true);
  expect(await streamFileSha256(captured.files.get(previousManifest)!)).toBe(prior.manifestSha256);
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-ultra-stop-portability-")));
  try {
    const target = join(root, "engine"); await mkdir(target);
    const installed = await stageUltraStateFiles(captured, target, { ...options,
      checkDisk: async bytes => { expect(Number.isSafeInteger(bytes) && bytes > 0).toBe(true); } });
    expect(installed.parent).toEqual(captured.parent);
    expect([...installed.files.keys()].sort()).toEqual([...captured.files.keys()].sort());
    for (const [name, source] of captured.files) {
      const destination = join(target, name);
      expect(await streamFileSha256(destination)).toBe(await streamFileSha256(source));
      const [before, after] = await Promise.all([lstat(source, { bigint: true }), lstat(destination, { bigint: true })]);
      expect(before.dev === after.dev && before.ino === after.ino).toBe(false);
    }
    const conversation = join(engine, "conversation.sqlite3"), ledgerSha = await streamFileSha256(conversation);
    validateNeuralConversationLedger(conversation, metadata.brain_id, metadata);
    await copyMutableFileIsolated(conversation, join(target, "conversation.sqlite3"), { expectedSha256: ledgerSha });
    validateNeuralConversationLedger(join(target, "conversation.sqlite3"), metadata.brain_id, metadata);
    expect(await readFile(join(engine, "brain.json"))).toEqual(raw);
    expect(hash(await readFile(join(target, "brain.json")))).toBe(hash(raw));
    expect(admit).toHaveBeenCalled();
    // A same-shaped old host is not enough: exact previous manifest hash and
    // typed metadata remain mandatory. Mutate ONLY the disposable copy.
    const priorCopy = join(target, previousManifest);
    await writeFile(priorCopy, Buffer.concat([await readFile(priorCopy), Buffer.from(" ")]));
    await expect(collectUltraStateFiles(target, metadata.brain_id, options)).rejects.toThrow();
  } finally { await rm(root, { recursive: true, force: true }); }
}, 120_000);

it.skipIf(!process.env.OMNI_ULTRA_STOP_REBOUND_ENGINE)("retains original Stop proofs across actual native identity staging without counting them as current components", async () => {
  const engine = await realpath(process.env.OMNI_ULTRA_STOP_REBOUND_ENGINE!);
  const raw = await readFile(join(engine, "brain.json")), metadata = JSON.parse(raw.toString("utf8"));
  expect(metadata.ultraMetadataPublication).toBeUndefined();
  const proofs = checkedMetadataIdentityProofs(metadata, raw.toString("utf8"));
  expect(proofs).toHaveLength(1);
  const proof = proofs[0]!, originalPath = join(engine, proof.enginePath, "brain.json"), original = await readFile(originalPath);
  const old = JSON.parse(original.toString("utf8"));
  expect(hash(original)).toBe(proof.sourceMetadataSha256);
  expect(old.ultraMetadataPublication.operation).toBe("inherited-stop");
  expect(old.brain_id).toBe(proof.sourceBrainId);
  expect(old.mutable_state).toEqual(metadata.mutable_state);
  expect(old.substrate.persistence).toEqual(metadata.substrate.persistence);
  const options = { signal: new AbortController().signal, admit: (bytes: number) => {
    expect(Number.isSafeInteger(bytes) && bytes >= 0 && bytes <= 192 * 1024 ** 2).toBe(true);
  } };
  const captured = await collectUltraStateFiles(engine, metadata.brain_id, options);
  expect(captured.files.has(`${proof.enginePath}/brain.json`)).toBe(true);
  expect(captured.files.has(`${proof.enginePath}/ultra-state/host/${old.ultra_state.pointer.generation}/manifest.json`)).toBe(true);
  const earlier = old.ultraMetadataPublication.sourceParent.pointer.generation;
  expect(captured.files.has(`${proof.enginePath}/ultra-state/host/${earlier}/manifest.json`)).toBe(true);
  expect(captured.files.has(`${proof.enginePath}/${old.ultraMetadataPublication.resultPath.slice(7)}`)).toBe(true);
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-ultra-stop-proof-stage-")));
  try {
    const target = join(root, "engine"); await mkdir(target);
    const installed = await stageUltraStateFiles(captured, target, { ...options, checkDisk: async bytes => {
      expect(Number.isSafeInteger(bytes) && bytes > 0).toBe(true);
    } });
    expect(installed.metadataSha256).toBe(captured.metadataSha256);
    expect([...installed.files.keys()].sort()).toEqual([...captured.files.keys()].sort());
    expect(await readFile(join(target, proof.enginePath, "brain.json"))).toEqual(original);
    expect(await readFile(join(engine, "brain.json"))).toEqual(raw);
    const [a, b] = await Promise.all([lstat(originalPath, { bigint: true }), lstat(join(target, proof.enginePath, "brain.json"), { bigint: true })]);
    expect(a.dev === b.dev && a.ino === b.ino).toBe(false);
    // Current learned headers are untouched; historical proofs never appear
    // in the actual CURRENT parent region list or native learned pointers.
    const current = JSON.parse((await readFile(join(target, "brain.json"))).toString("utf8"));
    expect(current.ultra_connected).toEqual(metadata.ultra_connected);
    expect(current.mutable_state).toEqual(metadata.mutable_state);
    // Corrupt only disposable provenance, not the genuine retained artifact.
    await writeFile(join(target, proof.enginePath, "brain.json"), Buffer.concat([original, Buffer.from(" ")]));
    await expect(collectUltraStateFiles(target, metadata.brain_id, options)).rejects.toThrow();
  } finally { await rm(root, { recursive: true, force: true }); }
}, 120_000);
