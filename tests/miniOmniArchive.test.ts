import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { cp, mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { promisify } from "node:util";
import { unzipSync, zipSync } from "fflate";
import { afterEach, expect, it } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import * as miniArchive from "../src/main/miniOmniArchive";
import { assertMiniArchiveBirth } from "../src/main/miniOmniArchiveBirth";
import { makeMiniNativeArchitecture } from "../src/main/miniNativeArchitecture";
import { canonicalNativeJsonMember, omitNativeJsonObjectMember, rewriteNativeJsonValues } from "../src/main/nativeJsonValues";
import { readSavedMiniRuntimeShapeFromPaths } from "../src/main/savedRuntimeShape";
import { DEFAULT_CONFIG } from "../src/shared/types";

const python = process.env.OMNI_MINI_ARCHIVE_PYTHON;
const builtOrigin = process.env.OMNI_MINI_ARCHIVE_BUILT_ORIGIN_FIXTURE;
const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });

const descriptor = makeMiniNativeArchitecture({ dModel: 32, layers: 1, feedForward: 64, nHeads: 4,
  vsaDimensions: 64, routerNeurons: 24, modalityChannels: 8, imageSize: 8, audioSamples: 64, videoFrames: 2,
  workingMemoryItems: 128, workspaceLatents: 32, vocabSize: 261, maxSequenceLength: 256,
  liquidSteps: 4, liquidMode: "cfc" }, "micro");
const digest = (value: string | Uint8Array) => createHash("sha256").update(value).digest("hex");
const wire = (value: Uint8Array) => Buffer.from(value).toString("utf8");

function archiveWithFalseOwnerSeal(entries: Record<string, Uint8Array>): Buffer {
  const rootWire = wire(entries["state/engine.json"]!), root = JSON.parse(rootWire);
  const oldGenerationPath = `mutable/current/${root.mutable_state.generationManifest}`;
  const oldGeneration = wire(entries[oldGenerationPath]!), generation = JSON.parse(oldGeneration);
  const role = generation.roles.core, oldCorePath = `mutable/current/${role.path}`;
  const core = Buffer.from(entries[oldCorePath]!), headerEnd = 8 + Number(core.readBigUInt64LE());
  const tensors = JSON.parse(core.subarray(8, headerEnd).toString("utf8"));
  const name = Object.keys(tensors).find(key => key.endsWith("._mini_packed_weights"))!;
  const offset = headerEnd + tensors[name].data_offsets[0];
  core[offset] = core[offset]! ^ 1; // Keep original per-owner digest, re-seal the enclosing archive.
  const coreSha = digest(core), corePath = `blobs/${coreSha}.safetensors`;
  const changed = rewriteNativeJsonValues(oldGeneration, new Map([
    [JSON.stringify(["roles", "core", "sha256"]), JSON.stringify(coreSha)],
    [JSON.stringify(["roles", "core", "path"]), JSON.stringify(corePath)]
  ]));
  const generationSha = digest(canonicalNativeJsonMember(`{"body":${omitNativeJsonObjectMember(changed, "contentSha256")}}`, "body"));
  const generationText = rewriteNativeJsonValues(changed, new Map([[JSON.stringify(["contentSha256"]), JSON.stringify(generationSha)]]));
  const newPointer = { ...root.mutable_state, activeGeneration: generationSha, contentSha256: generationSha,
    generationManifest: `generations/${generationSha}/manifest.json`, generationManifestSha256: digest(generationText) };
  entries["state/engine.json"] = Buffer.from(rewriteNativeJsonValues(rootWire, new Map([
    [JSON.stringify(["mutable_state"]), JSON.stringify(newPointer)],
    [JSON.stringify(["mini_application_checkpoint", "coreSha256"]), JSON.stringify(coreSha)],
    [JSON.stringify(["mini_application_checkpoint", "generationSha256"]), JSON.stringify(generationSha)],
    ...["core", "substrate"].map(key => [JSON.stringify(["files", key]), JSON.stringify(`state/${corePath}`)] as const)
  ])));
  entries["mutable/current/manifest.json"] = Buffer.from(JSON.stringify(newPointer));
  delete entries[oldCorePath];
  delete entries[oldGenerationPath];
  entries[`mutable/current/${corePath}`] = core;
  entries[`mutable/current/${newPointer.generationManifest}`] = Buffer.from(generationText);
  return resealZip(entries);
}

function resealZip(entries: Record<string, Uint8Array>, manifest = JSON.parse(wire(entries["manifest.json"]!))): Buffer {
  manifest.files = Object.fromEntries(Object.entries(entries).filter(([path]) => path !== "manifest.json" && path !== "checksums.sha256")
    .map(([path, value]) => [path, { sha256: digest(value), bytes: value.length }]));
  entries["manifest.json"] = Buffer.from(JSON.stringify(manifest));
  entries["checksums.sha256"] = Buffer.from(Object.entries(entries).filter(([path]) => path !== "checksums.sha256")
    .map(([path, value]) => `${digest(value)}  ${path}`).sort().join("\n") + "\n");
  return Buffer.from(zipSync(entries));
}

async function runNative<T>(phase: string, storage: string, ...args: string[]): Promise<T> {
  const result = await promisify(execFile)(python!, ["-B", "tests/fixtures/miniOmniArchiveBridge.py", phase, storage, ...args], {
    cwd: process.cwd(), env: { ...process.env, PYTHONPATH: [process.cwd(), join(process.cwd(), "engine"), process.env.PYTHONPATH].filter(Boolean).join(delimiter),
      OMP_NUM_THREADS: "1", OPENBLAS_NUM_THREADS: "1" }, timeout: 35000
  });
  return JSON.parse(result.stdout.trim()) as T;
}
const nativeFacts = (phase: "create" | "reopen" | "mutate", storage: string, ...args: string[]) => runNative<{
  checksum: string; replayCount: number; conversation: unknown; replay: number[] | null; coldPages: number[][];
  assemblies: string[]; logitsSha256: string; originChecksum?: string
}>(phase, storage, ...args);

async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-mini-desktop-archive-"));
  roots.push(root);
  const source = new BrainRepository(join(root, "source"));
  const brain = await source.create({ ...DEFAULT_CONFIG, name: "Disposable Mini archive fixture",
    architectureChoice: "mini", nativeArchitecture: descriptor, contextWindowTokens: 256, workingMemorySlots: 128, idleCognition: false });
  const { originChecksum, ...learned } = await nativeFacts("create", source.brainDirectory(brain.id), brain.name);
  expect(learned.replayCount).toBe(1);
  expect(learned.replay).toEqual(Array.from({ length: 32 }, (_, index) => index));
  expect(learned.coldPages).toEqual([Array.from({ length: 64 }, (_, index) => index / 64)]);
  expect(learned.assemblies.length).toBeGreaterThan(0);
  expect(learned.conversation).toEqual({ id: "mini-archive-message", content: "fixture only" });
  expect(learned.checksum).not.toBe(originChecksum);
  return { root, source, brain, learned, originChecksum };
}

it.skipIf(!python)("reopens learned Mini factors and replay from a real desktop .omni roundtrip", async () => {
  const { root, source, brain, learned } = await fixture();
  const destination = join(root, "mini.omni");
  await source.exportBundle(brain.id, destination);
  const entries = unzipSync(await readFile(destination));
  expect(Object.keys(entries).filter(name => /^(?:origin\/)?(?:tensors|packed)\//.test(name))).toEqual([]);
  expect(entries["mutable/current/replay.sqlite3"]).toBeDefined();
  expect(entries["mutable/origin/replay.sqlite3"]).toBeDefined();
  const target = new BrainRepository(join(root, "target"));
  const imported = await target.importBundle(destination);
  expect(imported.id).toBe(brain.id);
  expect(await nativeFacts("reopen", target.brainDirectory(imported.id))).toEqual(learned);
}, 60_000);

it.skipIf(!python)("exports the unchanged Mini origin rather than the later learned state", async () => {
  const { root, source, brain, originChecksum, learned } = await fixture();
  const destination = join(root, "mini-origin.omni");
  await source.exportBundle(brain.id, destination, "origin");
  const target = new BrainRepository(join(root, "origin-target"));
  const imported = await target.importBundle(destination);
  const restarted = await nativeFacts("reopen", target.brainDirectory(imported.id));
  expect(restarted.checksum).toBe(originChecksum);
  expect(restarted.checksum).not.toBe(learned.checksum);
  expect(restarted.replayCount).toBe(0);
  expect(restarted.coldPages).toEqual([]);
  expect(restarted.conversation).toBeNull();
}, 60_000);

it.skipIf(!python)("does not export a completed ground-up Mini document without its built-in startup receipt", async () => {
  const { root, source, brain } = await fixture();
  const origin = join(source.brainDirectory(brain.id), "origin.json");
  const document = JSON.parse(await readFile(origin, "utf8"));
  document.provenance = { originKind: "ground-up" };
  await writeFile(origin, JSON.stringify(document));
  const destination = join(root, "no-startup.omni");
  await expect(source.exportBundle(brain.id, destination)).rejects.toThrow(/Mini.*startup.*receipt/i);
  await expect(readFile(destination)).rejects.toMatchObject({ code: "ENOENT" });
}, 60_000);

it.skipIf(!builtOrigin)("authenticates a retained real startup receipt against the born Mini owner checksum", async () => {
  const boundaryDirectory = builtOrigin!, engine = join(boundaryDirectory, "engine"), originEngine = join(engine, "origin");
  const metadataPath = join(engine, "brain.json"), originPath = join(originEngine, "brain.json");
  const [currentRaw, originRaw] = await Promise.all([readFile(metadataPath), readFile(originPath)]);
  const brainId = JSON.parse(currentRaw.toString("utf8")).brain_id;
  const current = await readSavedMiniRuntimeShapeFromPaths({ boundaryDirectory, metadataPath, stateDirectory: join(engine, "state") }, brainId);
  const origin = await readSavedMiniRuntimeShapeFromPaths({ boundaryDirectory, metadataPath: originPath, stateDirectory: join(originEngine, "state") }, brainId);
  expect(() => assertMiniArchiveBirth(currentRaw, originRaw, current, origin, true)).not.toThrow();
  expect(() => assertMiniArchiveBirth(currentRaw, originRaw, current, { ...origin, parameterChecksum: "0".repeat(64) }, true))
    .toThrow(/startup receipt/);
}, 60_000);

it.skipIf(!python)("keeps an actual Mini Recovery Point recoverable across .omni identity collision", async () => {
  const { root, source, brain, learned } = await fixture();
  const originalEngine = join(source.brainDirectory(brain.id), "engine");
  const origin = await readFile(join(originalEngine, "origin", "brain.json"));
  const point = await source.snapshot(brain.id, "Portable learned Mini point");
  const destination = join(root, "mini-recovery.omni");
  await source.exportBundle(brain.id, destination);
  const imported = await source.importBundle(destination);
  expect(imported.id).not.toBe(brain.id);
  const target = source.brainDirectory(imported.id), targetEngine = join(target, "engine");
  expect(await readFile(join(targetEngine, "origin", "brain.json"))).toEqual(origin);
  expect(await nativeFacts("reopen", target)).toEqual(learned);
  const changed = await nativeFacts("mutate", target);
  expect(changed.checksum).not.toBe(learned.checksum);
  expect(changed.replayCount).toBe(2);
  expect(changed.coldPages).toEqual([]);
  await source.restoreSnapshot(imported.id, point.id);
  expect(await nativeFacts("reopen", target)).toEqual(learned);
}, 60_000);

it.skipIf(!python)("refuses another brain's independently valid Mini Recovery Point before installing an archive", async () => {
  const current = await fixture(), foreign = await fixture();
  await foreign.source.snapshot(foreign.brain.id, "Foreign learned point");
  const currentBundle = join(current.root, "local.omni"), foreignBundle = join(foreign.root, "foreign.omni");
  await current.source.exportBundle(current.brain.id, currentBundle);
  await foreign.source.exportBundle(foreign.brain.id, foreignBundle);
  const targetFiles = unzipSync(await readFile(currentBundle)), other = unzipSync(await readFile(foreignBundle));
  for (const path of Object.keys(other).filter(path => path.startsWith("snapshots/"))) targetFiles[path] = other[path]!;
  const manifest = JSON.parse(wire(targetFiles["manifest.json"]!));
  manifest.recoveryPoints = JSON.parse(wire(other["manifest.json"]!)).recoveryPoints;
  const receiver = new BrainRepository(join(current.root, "foreign-point-refusal"));
  await expect(receiver.importBundleBuffer(resealZip(targetFiles, manifest))).rejects.toThrow(/Mini.*Recovery Point.*owner/i);
  expect(await receiver.list()).toEqual([]);
}, 80_000);

it.skipIf(!python)("rejects a forged Mini owner even when all enclosing archive and MSS hashes have been refreshed", async () => {
  const { root, source, brain } = await fixture();
  const destination = join(root, "mini-owner.omni");
  await source.exportBundle(brain.id, destination);
  const forged = archiveWithFalseOwnerSeal(unzipSync(await readFile(destination)));
  const receiver = new BrainRepository(join(root, "refusal"));
  await expect(receiver.importBundleBuffer(forged)).rejects.toThrow(/Mini archive owner stream checksum/);
  expect(await receiver.list()).toEqual([]);
}, 60_000);

it.skipIf(!python)("re-exports a Mini collision using its exact retained catalog lineage without opening the Worker", async () => {
  const { root, source, brain } = await fixture();
  const original = join(root, "mini-original.omni");
  await source.exportBundle(brain.id, original);
  const child = await source.importBundle(original);
  const copied = join(root, "mini-reexport.omni");
  await source.exportBundle(child.id, copied);
  const archive = unzipSync(await readFile(copied));
  expect(archive["catalog/current/projection.json"]).toBeDefined();
  expect(Object.keys(archive).filter(path => path.startsWith("catalog/current/whole-brain-catalog/index/"))).toEqual([]);
  const receiver = new BrainRepository(join(root, "copy-of-child"));
  expect((await receiver.importBundle(copied)).id).toBe(child.id);
}, 60_000);

it.skipIf(!python)("archives a real Mini private-search pause for the same owner and refuses an active collision", async () => {
  const { root, source, brain } = await fixture();
  const paused = await runNative<{ checkpointId: string; phase: string }>("pause", source.brainDirectory(brain.id));
  expect(paused.phase).toBe("native-private-search-boundary");
  const destination = join(root, "mini-suspended.omni");
  await source.exportBundle(brain.id, destination);
  const target = new BrainRepository(join(root, "pause-target"));
  const imported = await target.importBundle(destination);
  expect(imported.id).toBe(brain.id);
  await expect(target.importBundle(destination)).rejects.toThrow(/Mini.*identity.*active continuation/i);
  const result = await runNative<{ resume: unknown; text: string }>("resume", target.brainDirectory(imported.id));
  expect(result.resume).toEqual(paused);
  expect(result.text.length).toBeGreaterThan(0);
}, 80_000);

it.skipIf(!python)("rekeys only a private Mini copy and preserves its actual learned core and replay bytes", async () => {
  const { root, source, brain, learned } = await fixture();
  const sourceRoot = source.brainDirectory(brain.id), sourceEngine = join(sourceRoot, "engine");
  const targetRoot = join(root, "new-mini-owner"), targetEngine = join(targetRoot, "engine");
  const metadataPath = join(sourceEngine, "brain.json"), stateDirectory = join(sourceEngine, "state");
  const original = await readFile(metadataPath);
  await mkdir(targetEngine, { recursive: true });
  await cp(stateDirectory, join(targetEngine, "state"), { recursive: true });
  const copied = await miniArchive.rebindMiniCopiedIdentity({ boundaryDirectory: sourceRoot, metadataPath, stateDirectory },
    targetEngine, brain.id, "new-mini-owner", "Rekeyed fixture");
  await expect(readFile(join(targetEngine, "brain.json"))).rejects.toMatchObject({ code: "ENOENT" });
  expect(await readFile(metadataPath)).toEqual(original);
  expect(await readFile(join(targetEngine, "state", "replay.sqlite3"))).toEqual(await readFile(join(stateDirectory, "replay.sqlite3")));
  await writeFile(join(targetEngine, "brain.json"), copied);
  const verified = await miniArchive.readSavedMiniArchiveJournal({ boundaryDirectory: targetRoot,
    metadataPath: join(targetEngine, "brain.json"), stateDirectory: join(targetEngine, "state") }, "new-mini-owner", {});
  expect(verified.parameterChecksum).toBe(learned.checksum);
  expect(verified.miniState.coreSha256).toBe(JSON.parse(original.toString("utf8")).mini_application_checkpoint.coreSha256);
  expect(verified.stateGeneration).not.toBe(JSON.parse(original.toString("utf8")).mutable_state.activeGeneration);
}, 60_000);

it.skipIf(!python)("rejects a fully resealed Mini generation that requires an unavailable dense optimizer tensor", async () => {
  const { source, brain } = await fixture();
  const boundaryDirectory = source.brainDirectory(brain.id), metadataPath = join(boundaryDirectory, "engine", "brain.json");
  const stateDirectory = join(boundaryDirectory, "engine", "state");
  const raw = await readFile(metadataPath, "utf8"), root = JSON.parse(raw);
  const old = await readFile(join(stateDirectory, root.mutable_state.generationManifest), "utf8");
  const changed = rewriteNativeJsonValues(old, new Map([[JSON.stringify(["optimizerStructure"]), '{"name":"tensor.missing","type":"tensor"}']]));
  const generationSha = digest(canonicalNativeJsonMember(`{"body":${omitNativeJsonObjectMember(changed, "contentSha256")}}`, "body"));
  const generation = rewriteNativeJsonValues(changed, new Map([[JSON.stringify(["contentSha256"]), JSON.stringify(generationSha)]]));
  const replacement = { ...root.mutable_state, activeGeneration: generationSha, contentSha256: generationSha,
    generationManifest: `generations/${generationSha}/manifest.json`, generationManifestSha256: digest(generation) };
  await mkdir(join(stateDirectory, "generations", generationSha));
  await writeFile(join(stateDirectory, replacement.generationManifest), generation);
  await writeFile(metadataPath, rewriteNativeJsonValues(raw, new Map([
    [JSON.stringify(["mutable_state"]), JSON.stringify(replacement)],
    [JSON.stringify(["mini_application_checkpoint", "generationSha256"]), JSON.stringify(generationSha)]
  ])));
  await expect(miniArchive.readSavedMiniArchiveJournal({ boundaryDirectory, metadataPath, stateDirectory }, brain.id, {}))
    .rejects.toThrow(/Mini archive.*optimizer/);
}, 60_000);
