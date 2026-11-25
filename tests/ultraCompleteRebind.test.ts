/** Structural file/host orchestration fixtures, not executable neural brains.
 * Python's separate tiny native-owner cases verify the actual rebind payload.
 */
import { createHash, randomUUID } from "node:crypto";
import { cp, lstat, mkdir, mkdtemp, readFile, readdir, realpath, rename, rm, statfs, writeFile } from "node:fs/promises";
import { delimiter, join } from "node:path";
import { tmpdir } from "node:os";
import { DatabaseSync } from "node:sqlite";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { pendingUltraStageRetirement, stageUltraCompleteRebind, verifiedUltraRebindFiles, type UltraCompleteRebindTransport } from "../src/main/ultraCompleteRebind";
import { collectUltraStateFiles, safeUltraStatePath, stageUltraStateFiles } from "../src/main/ultraStatePortability";
import { checkedUltraRefinementHead, ultraRefinementStoreRoot } from "../src/main/ultraRefinementPortability";
import { checkedUltraStore } from "../src/main/executionCheckpointPortability";
import { collectWholeBrainCatalog, collectWholeBrainCatalogLineage } from "../src/main/wholeBrainCatalogPortability";
import { copyMutableFileIsolated } from "../src/main/mutableFileIsolation";
import { validateNeuralConversationLedger } from "../src/main/neuralConversationIntegrity";
import { streamFileSha256 } from "../src/main/streamingZip";
import { refinementReceipt } from "./fixtures/ultraRefinementReceipt";
import { DEFAULT_CONFIG } from "../src/shared/types";
import { ENGINE_REQUEST_NO_DEADLINE } from "../src/main/engineSupervisor";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const canonical = (value: any): string => Array.isArray(value) ? `[${value.map(canonical).join(",")}]` : value && typeof value === "object"
  ? `{${Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, item]) => `${JSON.stringify(key)}:${canonical(item)}`).join(",")}}` : JSON.stringify(value);
const hash = (value: string | Uint8Array) => createHash("sha256").update(value).digest("hex");
const tree = (value: any): any => value === null ? ["n"] : Array.isArray(value) ? ["l", value.map(tree)] : typeof value === "object"
  ? ["d", Object.entries(value).map(([key, item]) => [key, tree(item)])] : typeof value === "string" ? ["s", value] :
    typeof value === "boolean" ? ["b", value] : ["i", String(value)];
const nodes = (value: any): number => 1 + (value[0] === "d" ? value[1].reduce((n: number, pair: any) => n + nodes(pair[1]), 0) :
  value[0] === "l" ? value[1].reduce((n: number, item: any) => n + nodes(item), 0) : 0);

async function store(engine: string, role: string, owner: string, state: any, revision = 1) {
  const generation = `gen-${randomUUID().replaceAll("-", "")}`, root = join(engine, "ultra-state", role), folder = join(root, generation);
  await mkdir(join(folder, "blobs"), { recursive: true });
  await writeFile(join(root, "OWNER.json"), canonical({ format: "omni-ultra-state-owner", version: 1, owner }));
  await writeFile(join(folder, "generation.json"), canonical({ format: "omni-ultra-state-generation", version: 1, owner, generation, revision }));
  const stateTree = tree(state), manifest = canonical({ format: "omni-ultra-state", version: 1, owner, generation, revision,
    payloadBytes: 0, nodeCount: nodes(stateTree), blobs: [], tree: stateTree });
  await writeFile(join(folder, "manifest.json"), manifest);
  return { format: "omni-ultra-state-pointer", version: 1, owner, generation, revision, manifestSha256: hash(manifest) };
}
async function parent(engine: string, metadata: any, revision = 1) {
  const pointer = await store(engine, "host", `complete:${metadata.brain_id}`, { metadata,
    neural: metadata.mutable_state.pointer, memory: metadata.substrate.persistence.pointer }, revision);
  const result = { ...metadata, ultra_state: { format: "omni-ultra-complete-brain-state", version: 1, pointer, metadataSha256: hash(canonical(metadata)) } };
  await writeFile(join(engine, "brain.json"), canonical(result));
  return result;
}
async function source(root: string, id = "source") {
  const engine = join(root, id, "engine"); await mkdir(engine, { recursive: true });
  const neural = { format: "omni-ultra-native-neural-component", version: 1, pointer: await store(engine, "neural", "original-learned-owner", { fixtureOnly: true }) };
  const memory = { format: "omni-ultra-native-memory-component", version: 1, pointer: await store(engine, "memory", "original-memory-owner", { fixtureOnly: true }),
    counts: { neurons: 0, assemblies: 0, synapses: 0 } };
  const metadata = await parent(engine, { format: "omni-cortex-engine", release_format: "stable-1.0", brain_id: id, name: "Original",
    config: { name: "Original", hardware_tier: "ultra-workstation", origin_kind: "ground-up" },
    runtime_card: { origin_kind: "ground-up", pretrained: false, baseFrozen: false },
    nativeIdentity: { format: "omni-ultra-native-construction-identity", version: 1, constructionOwner: "original-learned-owner" },
    mutable_state: neural, substrate: { persistence: memory } });
  return { engine, metadata };
}
async function inventory(root: string, prefix = ""): Promise<Array<{ path: string; bytes: number; sha256: string }>> {
  const files: Array<{ path: string; bytes: number; sha256: string }> = [];
  for (const entry of await readdir(join(root, prefix), { withFileTypes: true })) {
    const path = prefix ? `${prefix}/${entry.name}` : entry.name;
    if (entry.isDirectory()) files.push(...await inventory(root, path));
    else { const bytes = await readFile(join(root, path)); files.push({ path, bytes: bytes.length, sha256: hash(bytes) }); }
  }
  return files;
}
function inertTransport(mutate?: (receipt: any, destination: string) => Promise<void>): UltraCompleteRebindTransport {
  return { request: vi.fn(async (method, params) => {
    expect(method).toBe("stage_ultra_complete_rebind");
    const { source_engine: origin, destination_engine: destination, new_brain_id: id, new_brain_name: name } = params;
    const original = JSON.parse(await readFile(join(origin, "brain.json"), "utf8"));
    await mkdir(destination);
    for (const role of ["neural", "memory"]) await cp(join(origin, "ultra-state", role), join(destination, "ultra-state", role), { recursive: true });
    const { ultra_state: oldParent, ...body } = original;
    body.brain_id = id;
    if (name !== undefined) { body.name = name; body.config.name = name; }
    const updated = await parent(destination, body, oldParent.pointer.revision + 1);
    const receipt = { format: "omni-ultra-complete-rebind-result", version: 1, sourceBrainId: original.brain_id, brainId: id,
      sourceParent: oldParent.pointer, parent: updated.ultra_state.pointer, files: await inventory(destination),
      learnedOwnerIdsPreserved: true, modelConstructed: false };
    await mutate?.(receipt, destination);
    return receipt;
  }) };
}
async function temporary() { const root = await realpath(await mkdtemp(join(tmpdir(), "omni-ultra-copy-host-"))); roots.push(root); return root; }
const checkDisk = async (_bytes: number) => undefined;

describe("main-owned complete native identity staging", () => {
  it.skipIf(!process.env.OMNI_ULTRA_PYTHON)("snapshots and restores actual tiny native parent bytes through existing recovery workflow", async () => {
    const root = await temporary(), repository = new BrainRepository(root); await repository.initialize();
    // UI/history metadata only. No worker is connected and public Ultra
    // creation remains guarded; actual native bytes are the tiny fixture.
    const document = await repository.create({ ...DEFAULT_CONFIG, name: "Recovery metadata fixture" });
    const engine = join(root, document.id, "engine"), python = process.env.OMNI_ULTRA_PYTHON!;
    await promisify(execFile)(python, ["-B", "tests/fixtures/ultra_complete_rebind_bridge.py", "source", engine, document.id], {
      cwd: process.cwd(), env: { ...process.env, PYTHONPATH: [process.cwd(), join(process.cwd(), "tests/engine"), process.env.PYTHONPATH].filter(Boolean).join(delimiter) },
      timeout: 180_000, maxBuffer: 4 * 1024 * 1024
    });
    const before = await readFile(join(engine, "brain.json"));
    const operation = { signal: new AbortController().signal, checkpoint: async () => undefined, checkDisk: vi.fn(async () => ({} as any)) };
    const point = await repository.snapshot(document.id, "Complete native point", operation);
    const snapshot = join(root, document.id, "snapshots", point.id, "engine");
    const captured = await collectUltraStateFiles(snapshot, document.id);
    expect(captured.files.size).toBeGreaterThan(9);
    const orphan = join(engine, "ultra-state/neural", `gen-${"f".repeat(32)}`);
    await mkdir(orphan); await writeFile(join(orphan, "uncommitted-fixture"), "not a selected generation");
    await repository.restoreSnapshot(document.id, point.id, operation);
    expect(await readFile(join(engine, "brain.json"))).toEqual(before);
    expect((await collectUltraStateFiles(engine, document.id)).files.size).toBe(captured.files.size);
    expect(await readdir(join(engine, "ultra-state/neural"))).not.toContain(`gen-${"f".repeat(32)}`);
    expect(await readFile(join(snapshot, "brain.json"))).toEqual(before);
  }, 240_000);

  it.skipIf(!process.env.OMNI_ULTRA_PYTHON)("checks actual tiny Python owner bytes across the repository native copy boundary", async () => {
    const root = await temporary(), engine = join(root, "brain-fixture", "engine"); await mkdir(join(root, "target"));
    const python = process.env.OMNI_ULTRA_PYTHON!;
    const environment = { ...process.env, PYTHONPATH: [process.cwd(), join(process.cwd(), "tests/engine"), process.env.PYTHONPATH].filter(Boolean).join(delimiter) };
    const invoke = async (...args: string[]) => {
      const result = await promisify(execFile)(python, ["-B", "tests/fixtures/ultra_complete_rebind_bridge.py", ...args], {
        cwd: process.cwd(), env: environment, timeout: 180_000, maxBuffer: 4 * 1024 * 1024
      });
      return JSON.parse(result.stdout);
    };
    await mkdir(join(root, "brain-fixture"));
    await invoke("source", engine);
    const before = await readFile(join(engine, "brain.json"));
    const repository = new BrainRepository(root);
    repository.configureUltraPortability({ request: async (_method, params) => invoke("rebind", params.source_engine,
      params.destination_engine, params.new_brain_id, params.new_brain_name!) });
    const operation = { signal: new AbortController().signal, checkpoint: async () => undefined, checkDisk: vi.fn(async () => ({} as any)) };
    await (repository as unknown as { cloneEngineState(a: string, b: string, name: string, operation: any): Promise<boolean> })
      .cloneEngineState("brain-fixture", "target", "Actual native copy", operation);
    const copied = await collectUltraStateFiles(join(root, "target/engine"), "target");
    const origin = await collectUltraStateFiles(join(root, "target/engine/origin"), "brain-fixture");
    expect(copied.files.size).toBeGreaterThan(9); expect(origin.files.size).toBeGreaterThan(9);
    expect(await readFile(join(root, "target/engine/origin/brain.json"))).toEqual(before);
    expect(await readFile(join(engine, "brain.json"))).toEqual(before);
    expect(JSON.parse(await readFile(copied.metadataSourcePath, "utf8")).nativeIdentity)
      .toEqual(JSON.parse(before.toString("utf8")).nativeIdentity);
  }, 240_000);

  it("accepts an independently checked parent/name with unchanged learned owners and source", async () => {
    const root = await temporary(), original = await source(root), target = join(root, "target");
    const before = await readFile(join(original.engine, "brain.json"));
    const transport = inertTransport(), controller = new AbortController();
    await stageUltraCompleteRebind(transport, original.engine, target, "source", "target", { checkDisk, targetName: "My copy", signal: controller.signal });
    expect(transport.request).toHaveBeenCalledWith("stage_ultra_complete_rebind", expect.any(Object), ENGINE_REQUEST_NO_DEADLINE, controller.signal);
    const metadata = JSON.parse(await readFile(join(target, "brain.json"), "utf8"));
    expect(metadata.name).toBe("My copy"); expect(metadata.mutable_state).toEqual(original.metadata.mutable_state);
    expect(metadata.nativeIdentity).toEqual(original.metadata.nativeIdentity);
    expect(await readFile(join(original.engine, "brain.json"))).toEqual(before);
    const inventory = await collectUltraStateFiles(target, "target");
    expect((await lstat(inventory.files.get("ultra-state/neural/OWNER.json")!)).nlink).toBe(1);
  });

  it("verifies a streamed v2 inventory and issues immutable copy hashes after retiring its transport", async () => {
    const root = await temporary(), original = await source(root), target = join(root, "target");
    const transport = inertTransport(async (receipt, destination) => {
      const rows = receipt.files.sort((a: any, b: any) => a.path < b.path ? -1 : a.path > b.path ? 1 : 0);
      const raw = Buffer.from(rows.map((row: any) => canonical(row)).join("\n") + "\n");
      await writeFile(join(destination, ".ultra-stage-receipt.jsonl"), raw);
      receipt.fileManifest = { path: ".ultra-stage-receipt.jsonl", bytes: raw.length, sha256: hash(raw), entries: rows.length };
      receipt.version = 2; delete receipt.files;
    });
    const receipt = await stageUltraCompleteRebind(transport, original.engine, target, "source", "target", { checkDisk });
    expect(receipt.version).toBe(2); expect(Object.isFrozen(receipt)).toBe(true);
    const files = [...verifiedUltraRebindFiles(receipt)];
    expect(files.some(file => file.relativePath === "brain.json")).toBe(true);
    for (const file of files) expect(hash(await readFile(file.sourcePath))).toBe(file.sha256);
    expect(() => [...verifiedUltraRebindFiles({ ...receipt })]).toThrow("main-verified");
    await expect(readFile(join(target, ".ultra-stage-receipt.jsonl"))).rejects.toMatchObject({ code: "ENOENT" });
  });

  it("rejects receipt traversal and late file mutation without accepting the private stage", async () => {
    const root = await temporary(), original = await source(root);
    await expect(stageUltraCompleteRebind(inertTransport(async receipt => { receipt.files[0].path = "../escape"; }),
      original.engine, join(root, "escape-test"), "source", "escape-test", { checkDisk })).rejects.toThrow(/unsafe/);
    await expect(stageUltraCompleteRebind(inertTransport(async (_receipt, destination) => {
      await writeFile(join(destination, "ultra-state/neural/OWNER.json"), "changed");
    }), original.engine, join(root, "changed"), "source", "changed", { checkDisk })).rejects.toThrow(/receipt/);
  });

  it("refuses failed admission before the supervised staging request", async () => {
    const root = await temporary(), original = await source(root), transport = inertTransport();
    await expect(stageUltraCompleteRebind(transport, original.engine, join(root, "target"), "source", "target", {
      checkDisk: async () => { throw new Error("allocation held"); }
    })).rejects.toThrow("allocation held");
    expect(transport.request).not.toHaveBeenCalled();
  });

  it("copies all three exact refinement recovery generations, not an unrelated newest generation", async () => {
    const root = await temporary(), original = await source(root), target = join(root, "origin-copy");
    const pointers: Array<Awaited<ReturnType<typeof store>>> = [];
    for (let revision = 1; revision <= 4; revision += 1) pointers.push(await store(original.engine, "refinement", "refinement-owner", { retained: revision }, revision));
    await rename(join(original.engine, "ultra-state/refinement"), join(original.engine, "ultra-refinement"));
    const { ultra_state: _old, ...body } = original.metadata;
    body.ultra_refinement_head = { format: "omni-ultra-native-refinement-head", version: 1, brainId: "source", regionId: "original-region",
      ownerScope: "refinement-owner", operationId: randomUUID(), status: "promoted", evidence: pointers[0], before: pointers[1], after: pointers[2],
      beforeSha256: "a".repeat(64), afterSha256: "b".repeat(64), receipt: refinementReceipt("original-region") };
    await parent(original.engine, body, 2);
    const captured = await collectUltraStateFiles(original.engine, "source");
    expect([...captured.files.keys()].filter(name => name.startsWith("ultra-refinement/") && name.endsWith("manifest.json"))).toHaveLength(3);
    expect([...captured.files.keys()].some(name => name.includes(pointers[3]!.generation))).toBe(false);
    await mkdir(target); await stageUltraStateFiles(captured, target, { checkDisk });
    expect((await collectUltraStateFiles(target, "source")).files.size).toBe(captured.files.size);
    await writeFile(join(original.engine, "ultra-refinement", pointers[0]!.generation, "manifest.json"), "changed");
    await expect(collectUltraStateFiles(original.engine, "source")).rejects.toThrow();
  });

  it("copies only the selected qualified refinement namespace and refuses a different region address", async () => {
    const root = await temporary(), original = await source(root), target = join(root, "qualified-refinement-copy");
    const address = ["prior-é", "cortex-𐐀"] as const, selected = ultraRefinementStoreRoot(address);
    const pointers: Array<Awaited<ReturnType<typeof store>>> = [];
    for (let revision = 1; revision <= 4; revision += 1) pointers.push(await store(original.engine, "refinement", "original-pool-namespace", { retained: revision }, revision));
    await mkdir(join(original.engine, "ultra-refinement"));
    await rename(join(original.engine, "ultra-state/refinement"), join(original.engine, selected));
    // Another complete Store with the same original owner is not authority
    // for this qualified component. It must not leak into captured files.
    const other = ultraRefinementStoreRoot(["other", address[1]]);
    await cp(join(original.engine, selected), join(original.engine, other), { recursive: true });
    const { ultra_state: _old, ...body } = original.metadata;
    body.ultra_refinement_head = { format: "omni-ultra-native-refinement-head", version: 2, brainId: "source", regionId: address[1], regionAddress: address,
      ownerScope: "original-pool-namespace", operationId: randomUUID(), status: "promoted", evidence: pointers[0], before: pointers[1], after: pointers[2],
      beforeSha256: "a".repeat(64), afterSha256: "b".repeat(64), receipt: refinementReceipt(address[1]) };
    await parent(original.engine, body, 2);
    const captured = await collectUltraStateFiles(original.engine, "source");
    const recovery = [...captured.files.keys()].filter(path => path.startsWith("ultra-refinement/"));
    expect(recovery.filter(path => path.endsWith("manifest.json"))).toHaveLength(3);
    expect(recovery.every(path => path.startsWith(selected + "/") && safeUltraStatePath(path))).toBe(true);
    expect(recovery.some(path => path.includes(pointers[3]!.generation) || path.startsWith(other + "/"))).toBe(false);
    await mkdir(target); await stageUltraStateFiles(captured, target, { checkDisk });
    expect((await collectUltraStateFiles(target, "source")).files.size).toBe(captured.files.size);
    const changed = { ...body, ultra_refinement_head: { ...body.ultra_refinement_head, regionAddress: [address[0], "another-cortical-id"] } };
    await parent(original.engine, changed, 3);
    await expect(collectUltraStateFiles(original.engine, "source")).rejects.toThrow("original cortical region ID");
  });

  it.skipIf(!process.env.OMNI_ULTRA_CONNECTED_REFINEMENT_EVIDENCE)("stages retained actual Complete2 qualified refinement closure without Python", async () => {
    // Consume the successful selected copy from the earlier real constructor-
    // free producer. No subprocess, model, source rewrite or regeneration.
    const retained = await realpath(process.env.OMNI_ULTRA_CONNECTED_REFINEMENT_EVIDENCE!);
    const statusPath = join(retained, "STATUS.json"), statusBefore = await readFile(statusPath);
    const saved = JSON.parse(statusBefore.toString("utf8")), engine = join(retained, "promoted", "engine");
    expect(saved.status).toBe("retained-promoted-closure-verified");
    expect(saved.promotedEngine).toBe(engine); expect(saved.fullBrainOrPackageQualification).toBe(false);
    expect(saved.originalProducer.exitCode).toBe(1);
    expect(saved.failedOptionalCopy).toMatchObject({ complete: false, preserved: true });
    const raw = await readFile(join(engine, "brain.json")), metadata = JSON.parse(raw.toString("utf8"));
    expect(hash(raw)).toBe(saved.promotedMetadataSha256);
    expect(metadata.ultra_state).toEqual(saved.promotedParent);
    const head = checkedUltraRefinementHead(metadata.ultra_refinement_head);
    if (head.version !== 2) throw new Error("Retained Complete2 refinement requires its exact qualified region address.");
    expect(head.version).toBe(2); expect(head.status).toBe("promoted");
    expect(head.regionAddress).toEqual(saved.regionAddress);
    const selected = ultraRefinementStoreRoot(head.regionAddress);
    const root = await temporary(), target = join(root, "selected-engine"); await mkdir(target);
    const admit = vi.fn(async (bytes: number) => {
      // Explicit tiny test metadata envelope, not a production RCC override.
      expect(Number.isSafeInteger(bytes) && bytes >= 0 && bytes <= 64 * 1024 ** 2).toBe(true);
    });
    const signal = new AbortController().signal, options = { admit, signal };
    const captured = await collectUltraStateFiles(engine, saved.brainId, options);
    const recovery = [...captured.files.keys()].filter(name => name.startsWith("ultra-refinement/"));
    expect(recovery.every(name => name.startsWith(selected + "/"))).toBe(true);
    expect(recovery.filter(name => name.endsWith("/manifest.json"))).toHaveLength(3);
    expect(recovery.filter(name => name.includes("/blobs/"))).toHaveLength(saved.refinementRecoveryBlobs);
    expect(saved.refinementRecoveryBlobs).toBe(62);
    for (const role of ["evidence", "before", "after"] as const) {
      const pointer = head[role], name = `${selected}/${pointer.generation}/manifest.json`;
      expect(await streamFileSha256(captured.files.get(name)!)).toBe(pointer.manifestSha256);
      await checkedUltraStore(engine, "refinement", pointer, { regionAddress: head.regionAddress });
    }
    // Root catalog/conversation are normal separate portability participants;
    // include them without pretending the native Store collector owns them.
    const catalog = await collectWholeBrainCatalog(engine, metadata, options);
    const lineage = await collectWholeBrainCatalogLineage(engine, metadata, options);
    expect(catalog).toBeDefined();
    validateNeuralConversationLedger(join(engine, "conversation.sqlite3"), saved.brainId, metadata);
    const auxiliary = new Map<string, string>();
    for (const file of [...catalog!.files.values(), ...lineage.files.values()]) auxiliary.set(file.relativePath, file.sourcePath!);
    auxiliary.set("conversation.sqlite3", join(engine, "conversation.sqlite3"));
    const closed = new Map([...captured.files, ...auxiliary, ["brain.json", join(engine, "brain.json")] as const]);
    expect(closed.size).toBe(saved.selectedFiles);
    const hashes = new Map<string, string>(); let totalBytes = 0;
    for (const [name, path] of closed) {
      hashes.set(name, await streamFileSha256(path)); totalBytes += (await lstat(path)).size;
    }
    const diskAdmission = vi.fn(async (bytes: number) => {
      expect(Number.isSafeInteger(bytes) && bytes > 0 && bytes <= 64 * 1024 ** 2).toBe(true);
      const disk = await statfs(root, { bigint: true });
      expect(disk.bavail * disk.bsize >= BigInt(bytes) + 1024n ** 3n).toBe(true);
    });
    const installed = await stageUltraStateFiles(captured, target, { ...options, checkDisk: diskAdmission });
    expect(installed.files.size).toBe(captured.files.size); expect(installed.parent).toEqual(captured.parent);
    for (const [name, path] of auxiliary) {
      await diskAdmission((await lstat(path)).size);
      await copyMutableFileIsolated(path, join(target, name), { expectedSha256: hashes.get(name)! });
    }
    expect((await collectWholeBrainCatalog(target, metadata, options))!.files.size).toBe(catalog!.files.size);
    expect((await collectWholeBrainCatalogLineage(target, metadata, options)).files.size).toBe(lineage.files.size);
    validateNeuralConversationLedger(join(target, "conversation.sqlite3"), saved.brainId, metadata);
    for (const [name, path] of closed) {
      const copied = join(target, name), [original, independent] = await Promise.all([lstat(path, { bigint: true }), lstat(copied, { bigint: true })]);
      expect(await streamFileSha256(copied)).toBe(hashes.get(name));
      expect(await streamFileSha256(path)).toBe(hashes.get(name));
      expect(original.dev === independent.dev && original.ino === independent.ino).toBe(false);
    }
    expect(await readFile(statusPath)).toEqual(statusBefore);
    expect(admit).toHaveBeenCalled(); expect(diskAdmission).toHaveBeenCalled();
    const report = { status: "passed", scope: "Node actual retained Complete2 collectors and isolated same-identity staging",
      sourceEngine: engine, brainId: saved.brainId, metadataSha256: hash(raw), nativeFiles: captured.files.size,
      rootAuxiliaryFiles: auxiliary.size, closedFiles: closed.size, totalBytes, refinementFiles: recovery.length,
      refinementGenerations: 3, refinementRecoveryBlobs: saved.refinementRecoveryBlobs,
      originalProducerExitCode: saved.originalProducer.exitCode, optionalCopyFailurePreserved: true,
      sourceFilesUnchanged: true, copiedFilesHaveIndependentInodes: true, temporaryStagedCopy: true,
      pythonInvoked: false, modelConstructedOrLoaded: false, fullBrainOrPackageQualification: false };
    await writeFile(join(retained, "NODE-PORTABILITY.json"), JSON.stringify(report, null, 2) + "\n", { flag: "wx" });
    console.info("Retained Complete2 Node closure proof", JSON.stringify(report));
  }, 120_000);

  it("joins the repository atomic copy with unchanged native origin and independent event history", async () => {
    const root = await temporary(), original = await source(root); await mkdir(join(root, "target"));
    const events = new DatabaseSync(join(original.engine, "events.sqlite3"));
    events.exec("CREATE TABLE retained(value TEXT); INSERT INTO retained VALUES('source user words')"); events.close();
    const repository = new BrainRepository(root); repository.configureUltraPortability(inertTransport());
    const operation = { signal: new AbortController().signal, checkpoint: async () => undefined, checkDisk: vi.fn(async () => ({} as any)) };
    const copied = await (repository as unknown as { cloneEngineState(a: string, b: string, name: string, operation: any): Promise<boolean> })
      .cloneEngineState("source", "target", "My native copy", operation);
    expect(copied).toBe(true);
    const engine = join(root, "target", "engine");
    expect(JSON.parse(await readFile(join(engine, "brain.json"), "utf8")).name).toBe("My native copy");
    expect(await readFile(join(engine, "origin/brain.json"))).toEqual(await readFile(join(original.engine, "brain.json")));
    await collectUltraStateFiles(engine, "target"); await collectUltraStateFiles(join(engine, "origin"), "source");
    const copiedEvents = new DatabaseSync(join(engine, "events.sqlite3"));
    try { expect(copiedEvents.prepare("SELECT value FROM retained").get()?.value).toBe("source user words"); } finally { copiedEvents.close(); }
    expect((await readdir(join(root, "target"))).filter(name => name.endsWith(".clone-next"))).toEqual([]);
  });

  it("publishes a native copy through the existing public duplicate/history/permission custody workflow", async () => {
    const root = await temporary(), repository = new BrainRepository(root); await repository.initialize();
    const document = await repository.create({ ...DEFAULT_CONFIG, name: "Original" });
    const original = await source(root, document.id);
    repository.configureUltraPortability(inertTransport());
    const operation = { signal: new AbortController().signal, checkpoint: async () => undefined, checkDisk: vi.fn(async () => ({} as any)) };
    const copy = await repository.duplicate(document.id, "Native copy", operation);
    expect(copy.id).not.toBe(document.id); expect(copy.name).toBe("Native copy");
    expect(copy.lineage.parentId).toBe(document.id); expect(copy.toolPermissions).toEqual(document.toolPermissions);
    const engine = join(root, copy.id, "engine");
    await collectUltraStateFiles(engine, copy.id);
    expect(await readFile(join(engine, "origin/brain.json"))).toEqual(await readFile(join(original.engine, "brain.json")));
    expect(await readdir(join(root, ".clone-operations"))).toEqual([]);
    expect((await repository.get(copy.id)).id).toBe(copy.id);
  });

  it("keeps an incomplete public copy hidden when its worker still owns retirement leases", async () => {
    const root = await temporary(), repository = new BrainRepository(root); await repository.initialize();
    const document = await repository.create({ ...DEFAULT_CONFIG, name: "Original" }); await source(root, document.id);
    let stage = "";
    const failure = Object.assign(new Error("retirement not acknowledged"), { data: {} as Record<string, unknown> });
    repository.configureUltraPortability({ request: async (_method, params) => {
      stage = params.destination_engine; await mkdir(stage); await writeFile(join(stage, "fixture"), "held");
      failure.data = { nativeStageRetirementPending: true, sourceUnaffected: true, stagePath: stage }; throw failure;
    } });
    const operation = { signal: new AbortController().signal, checkpoint: async () => undefined, checkDisk: vi.fn(async () => ({} as any)) };
    await expect(repository.duplicate(document.id, "Unpublished", operation)).rejects.toBe(failure);
    const target = stage.split(/[\\/]/).at(-2)!;
    expect(await readFile(join(stage, "fixture"), "utf8")).toBe("held");
    await expect(repository.get(target)).rejects.toThrow("still being completed");
    expect((await readdir(join(root, ".clone-operations"))).filter(name => name.endsWith(".json"))).toHaveLength(1);
  });

  it("retains an unpublished stage only on its exact supervised resource-retirement receipt", async () => {
    const root = await temporary(), original = await source(root); await mkdir(join(root, "target"));
    const repository = new BrainRepository(root);
    let staged = "";
    const failure = Object.assign(new Error("resource retirement pending"), { data: {} as Record<string, unknown> });
    repository.configureUltraPortability({ request: async (_method, params) => {
      staged = params.destination_engine;
      await mkdir(staged); await writeFile(join(staged, "retained-owned-fixture"), "retained lease evidence");
      failure.data = { nativeStageRetirementPending: true, sourceUnaffected: true, stagePath: staged };
      throw failure;
    } });
    const operation = { signal: new AbortController().signal, checkpoint: async () => undefined, checkDisk: vi.fn(async () => ({} as any)) };
    await expect((repository as unknown as { cloneEngineState(a: string, b: string, name: string, operation: any): Promise<boolean> })
      .cloneEngineState("source", "target", "My native copy", operation)).rejects.toBe(failure);
    expect(pendingUltraStageRetirement(failure)).toBe(staged);
    expect(pendingUltraStageRetirement({ data: failure.data })).toBeUndefined();
    expect(await readFile(join(staged, "retained-owned-fixture"), "utf8")).toBe("retained lease evidence");
    expect(await readFile(join(original.engine, "brain.json"), "utf8")).toContain("original-learned-owner");
  });
});
