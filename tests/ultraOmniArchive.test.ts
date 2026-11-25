/** Actual file-protocol coverage over tiny native owners, not full brain creation. */
import { createHash } from "node:crypto";
import { execFile } from "node:child_process";
import { cp, lstat, mkdir, mkdtemp, readFile, readdir, realpath, rename, rm, writeFile } from "node:fs/promises";
import { delimiter, join } from "node:path";
import { tmpdir } from "node:os";
import { promisify } from "node:util";
import { unzipSync, strFromU8, zipSync } from "fflate";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { collectUltraStateFiles } from "../src/main/ultraStatePortability";
import { DEFAULT_CONFIG } from "../src/shared/types";
import { ULTRA_COMPLETE_PARENT_REQUIRED_FEATURE } from "../src/main/wholeBrainCatalogArchive";
import { makeUltraNativeArchitecture } from "../src/main/ultraNativeArchitecture";
import { makeUltraConnectedNativeArchitecture, ultraConnectedArchitectureParents } from "../src/main/ultraConnectedArchitecture";
import { readUltraPersistedForestCensus } from "../src/main/ultraPersistedResourceCensus";
import { readUltraInspectionSource, readUltraSubstrateOverview } from "../src/main/ultraInspectionSource";
import { wholeBrainCatalogDigest } from "../src/main/wholeBrainCatalogPortability";
import { collectUltraConnectedOrigin, verifiedUltraConnectedOriginFiles, verifyUltraConnectedOrigin } from "../src/main/ultraConnectedOrigin";
import { collectNativeUltraArchive } from "../src/main/ultraOmniArchive";
import { checkedWholeBrainInspectionPage } from "../src/main/wholeBrainInspectionProtocol";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const sha = (value: Uint8Array) => createHash("sha256").update(value).digest("hex");
async function temporary() {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-ultra-archive-"))); roots.push(root); return root;
}
const operation = () => ({ signal: new AbortController().signal, checkpoint: async () => undefined,
  checkDisk: vi.fn(async () => ({} as any)) });
function refresh(entries: Record<string, Uint8Array>) {
  const manifest = JSON.parse(strFromU8(entries["manifest.json"]!));
  for (const name of Object.keys(manifest.files)) if (!(name in entries)) delete manifest.files[name];
  for (const [name, bytes] of Object.entries(entries)) if (name !== "manifest.json" && name !== "checksums.sha256") {
    manifest.files[name] = { bytes: bytes.byteLength, sha256: sha(bytes) };
  }
  entries["manifest.json"] = new TextEncoder().encode(JSON.stringify(manifest));
  entries["checksums.sha256"] = new TextEncoder().encode(Object.entries(entries)
    .filter(([name]) => name !== "checksums.sha256").map(([name, bytes]) => `${sha(bytes)}  ${name}`).join("\n") + "\n");
}

describe("native Ultra format2 archive workflow", () => {
  it("rejects serialized birth custody before inspecting or copying any native files", async () => {
    const metadata = { ultra_connected: {}, brain_id: "unopened", config: { hardware_tier: "ultra-workstation" } };
    await expect(collectNativeUltraArchive({ current: { engine: "/not-opened", metadata }, origin: { engine: "/not-opened", metadata } }, {},
      {} as Awaited<ReturnType<typeof collectUltraConnectedOrigin>>)).rejects.toThrow("exact main-verified archive");
    await expect(collectNativeUltraArchive({ current: { engine: "/not-opened", metadata }, origin: { engine: "/not-opened", metadata } }))
      .rejects.toThrow("verified immutable birth");
  });
  it.skipIf(!process.env.OMNI_ULTRA_PYTHON || !process.env.OMNI_ULTRA_ARCHIVE_FIXTURE_ROOT)("inspects retained actual CURRENT memory parameter fields without constructing tensors", async () => {
    const retained = await realpath(process.env.OMNI_ULTRA_ARCHIVE_FIXTURE_ROOT!);
    const saved = JSON.parse(await readFile(join(retained, "fixture.json"), "utf8"));
    if (saved.format !== "omni-tiny-complete2-file-fixture" || saved.version !== 1 || typeof saved.brainId !== "string" || !/^[A-Za-z0-9._-]+$/.test(saved.brainId)) throw new Error("Retained source fixture identity differs.");
    const engine = join(retained, "repository", saved.brainId, "engine");
    const source = await readUltraInspectionSource(engine, saved.brainId), native = source.binding.nativeSource as any;
    const result = await promisify(execFile)(process.env.OMNI_ULTRA_PYTHON!, ["-B", "tests/fixtures/ultra_connected_archive_bridge.py", "cortex", engine, saved.brainId], {
      cwd: process.cwd(), env: { ...process.env, PYTHONPATH: [process.cwd(), join(process.cwd(), "tests/engine"), process.env.PYTHONPATH].filter(Boolean).join(delimiter) },
      timeout: 120_000, maxBuffer: 16 * 1024 * 1024 });
    const inspected = JSON.parse(result.stdout); expect(inspected.modelConstructed).toBe(false);
    const modules: any[] = [], samples: any[] = [];
    for (const page of inspected.pages) {
      checkedWholeBrainInspectionPage(page, saved.brainId, { entity: "cortex", cortex: page.cortex.entity === "modules"
        ? { entity: "modules" } : { entity: "elements", moduleId: page.cortex.selectedModule.id } });
      if (page.cortex.entity === "modules") modules.push(...page.cortex.records);
      else samples.push(page.cortex);
    }
    const memory = modules.filter(row => row.sourceKind === "memory-vector");
    expect(memory).toHaveLength(7); expect(new Set(memory.map(row => row.nativeOwnerId)).size).toBe(7);
    expect(new Set(memory.map(row => row.memoryRegionId))).toEqual(new Set([native.rootMemoryRegionId, ...native.currentMemories.map((row: any) => row.regionId)]));
    expect(memory.filter(row => row.nativeVectorId === "same-idea")).toHaveLength(2);
    expect(memory.every(row => row.sourceComponent === "memory" && row.strengthLevels === 26)).toBe(true);
    expect(samples).toHaveLength(7);
    expect(samples.every(page => page.records.every((row: any) => row.value === 1 && row.strength >= 1 && row.strength <= 26))).toBe(true);
  }, 150_000);
  it.skipIf(!process.env.OMNI_ULTRA_PYTHON || !process.env.OMNI_ULTRA_ARCHIVE_FIXTURE_ROOT)("pages retained actual inherited assembly members without crossing matching source IDs", async () => {
    const retained = await realpath(process.env.OMNI_ULTRA_ARCHIVE_FIXTURE_ROOT!);
    const saved = JSON.parse(await readFile(join(retained, "fixture.json"), "utf8"));
    if (saved.format !== "omni-tiny-complete2-file-fixture" || saved.version !== 1 || typeof saved.brainId !== "string" || !/^[A-Za-z0-9._-]+$/.test(saved.brainId)) throw new Error("Retained source fixture identity differs.");
    const engine = join(retained, "repository", saved.brainId, "engine");
    const result = await promisify(execFile)(process.env.OMNI_ULTRA_PYTHON!, ["-B", "tests/fixtures/ultra_connected_archive_bridge.py", "members", engine, saved.brainId], {
      cwd: process.cwd(), env: { ...process.env, PYTHONPATH: [process.cwd(), join(process.cwd(), "tests/engine"), process.env.PYTHONPATH].filter(Boolean).join(delimiter) },
      timeout: 120_000, maxBuffer: 16 * 1024 * 1024 });
    const inspected = JSON.parse(result.stdout); expect(inspected.modelConstructed).toBe(false);
    const seen = new Map<string, Set<string>>();
    for (const page of inspected.pages) {
      const members = page.substrate.membershipPage;
      checkedWholeBrainInspectionPage(page, saved.brainId, { entity: "substrate", pageSize: 1,
        substrate: { entity: "assemblies", zoom: 1, membersOf: members.assemblyId } });
      expect(members.total).toBe(2); expect(members.members).toHaveLength(1);
      const assembly = page.substrate.assemblies.find((row: any) => row.id === members.assemblyId);
      expect(assembly.originalId).toBe("same-assembly");
      const member = members.members[0], neuron = page.substrate.neurons.find((row: any) => row.id === member.memberId);
      expect(neuron.memoryRegionId).toBe(assembly.memoryRegionId);
      const values = seen.get(assembly.memoryRegionId) ?? new Set<string>(); values.add(neuron.originalId); seen.set(assembly.memoryRegionId, values);
    }
    expect(seen.size).toBe(2);
    for (const values of seen.values()) expect(values).toEqual(new Set(["same-idea", "second-idea"]));
  }, 150_000);
  it.skipIf(!process.env.OMNI_ULTRA_PYTHON)("preserves actual Complete2 recursive parents, sibling birth and duplicate memory identities", async () => {
    // Optional explicit runner-owned evidence retains the actual component
    // fixture across a late integration failure. Every reuse is revalidated;
    // incomplete attempts are renamed, never overwritten or treated as proof.
    const retained = process.env.OMNI_ULTRA_ARCHIVE_FIXTURE_ROOT ? await realpath(process.env.OMNI_ULTRA_ARCHIVE_FIXTURE_ROOT) : undefined;
    const root = retained ? join(retained, "repository") : await temporary(), selections = retained ? join(retained, "selections") : await temporary();
    await mkdir(root, { recursive: true }); await mkdir(selections, { recursive: true });
    const present = async (path: string): Promise<boolean> => { try { await lstat(path); return true; } catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return false; throw error; } };
    const preserveIncomplete = async (path: string) => { if (await present(path)) await rename(path, path + ".failed-" + Date.now()); };
    const repository = new BrainRepository(root); await repository.initialize();
    // This initializes only a UI/history document, not an app brain/model.
    const retainedIndex = retained ? join(retained, "fixture.json") : undefined;
    let document: Awaited<ReturnType<BrainRepository["create"]>>;
    if (retainedIndex && await present(retainedIndex)) {
      const saved = JSON.parse(await readFile(retainedIndex, "utf8"));
      if (saved.format !== "omni-tiny-complete2-file-fixture" || saved.version !== 1 || typeof saved.brainId !== "string" || !/^[A-Za-z0-9._-]+$/.test(saved.brainId)) throw new Error("Retained test fixture has another exact source identity.");
      // A failed private engine may not yet have a birth marker. The inert
      // UI fixture is read directly until that partial attempt is retired.
      document = JSON.parse(await readFile(join(root, saved.brainId, "brain.json"), "utf8"));
      if (document.id !== saved.brainId) throw new Error("Retained UI fixture belongs to another identity.");
    } else document = await repository.create({ ...DEFAULT_CONFIG, name: "Merged file fixture" });
    if (retainedIndex) await writeFile(retainedIndex, JSON.stringify({ format: "omni-tiny-complete2-file-fixture", version: 1, brainId: document.id }));
    const invoke = async (...args: string[]) => {
      const result = await promisify(execFile)(process.env.OMNI_ULTRA_PYTHON!, ["-B", "tests/fixtures/ultra_connected_archive_bridge.py", ...args], {
        cwd: process.cwd(), env: { ...process.env, PYTHONPATH: [process.cwd(), join(process.cwd(), "tests/engine"), process.env.PYTHONPATH].filter(Boolean).join(delimiter) },
        timeout: 600_000, maxBuffer: 16 * 1024 * 1024 });
      return JSON.parse(result.stdout);
    };
    const shape = { dModel: 2, feedForward: 4, layers: 1, nHeads: 1, vsaDimensions: 32, routerNeurons: 4, modalityChannels: 1,
      imageSize: 8, audioSamples: 16, videoFrames: 2, workingMemoryItems: 8, workspaceLatents: 8, vocabSize: 261, liquidMode: "cfc" as const };
    const originalDescriptor = makeUltraNativeArchitecture(shape, {}), originalPath = join(selections, "source-descriptor.json");
    await writeFile(originalPath, JSON.stringify(originalDescriptor));
    const parents = [];
    for (const [index, parentId] of ["parent-a", "parent-b"].entries()) {
      const engine = join(selections, parentId, "engine");
      if (!await present(join(engine, "brain.json"))) {
        await preserveIncomplete(engine);
        expect((await invoke("source", join(selections, parentId), parentId, originalPath)).modelConstructed).toBe(false);
      }
      await collectUltraStateFiles(engine, parentId);
      const census = await readUltraPersistedForestCensus(engine, parentId);
      parents.push({ regionId: index ? "right" : "left", parentIds: [parentId], census });
    }
    const descriptor = makeUltraConnectedNativeArchitecture({ ...shape, dModel: 4, feedForward: 8, vsaDimensions: 64, routerNeurons: 8 },
      ultraConnectedArchitectureParents(parents), {});
    const selected = join(selections, "connected-descriptor.json"); await writeFile(selected, JSON.stringify(descriptor));
    const storage = join(root, document.id);
    if (!await present(join(storage, "engine", "ultra-connected-origin.json"))) {
      await preserveIncomplete(join(storage, "engine")); await preserveIncomplete(join(storage, "ultra-origin"));
      expect((await invoke("joined", storage, document.id, selected, document.name, selections)).modelConstructed).toBe(false);
    }
    console.info("Actual tiny Complete2 parent and immutable birth are available; brain/decoder constructors were forbidden.");
    const engine = join(root, document.id, "engine"), before = await readFile(join(engine, "brain.json"));
    const marker = await readFile(join(engine, "ultra-connected-origin.json"));
    const birth = await collectUltraConnectedOrigin(engine, document.id), birthFiles = [...verifiedUltraConnectedOriginFiles(birth)];
    const source = await readUltraInspectionSource(engine, document.id);
    expect(source.totals).toEqual({ neurons: 7, assemblies: 2, synapses: 2 });
    expect((source.binding.nativeSource as { version: number }).version).toBe(2);
    expect((await readUltraSubstrateOverview(engine, document.id)).revision).toBe(wholeBrainCatalogDigest(source.binding.nativeSource));
    expect(birthFiles.some(file => file.relativePath.includes("/current/") && file.relativePath.endsWith("/brain.json"))).toBe(true);
    const bundle = join(root, "connected.omni"); await repository.exportBundle(document.id, bundle, "current", operation());
    const entries = unzipSync(new Uint8Array(await readFile(bundle))), manifest = JSON.parse(strFromU8(entries["manifest.json"]!));
    expect(manifest.nativeUltra.version).toBe(2); expect(manifest.nativeUltra.immutableBirth.markerSha256).toBe(sha(marker));
    expect(Buffer.from(entries["native-birth/ultra-connected-origin.json"]!)).toEqual(marker);
    expect(Object.keys(entries).some(name => name.includes("core.safetensors") || name.includes("packed-ternary"))).toBe(false);
    const receivingRoot = await temporary(), receiving = new BrainRepository(receivingRoot); await receiving.initialize();
    const imported = await receiving.importBundle(bundle, {}, operation()), importedEngine = join(receivingRoot, imported.id, "engine");
    expect(await readFile(join(importedEngine, "brain.json"))).toEqual(before);
    expect(await readFile(join(importedEngine, "ultra-connected-origin.json"))).toEqual(marker);
    await expect(readFile(join(importedEngine, "origin", "brain.json"))).rejects.toMatchObject({ code: "ENOENT" });
    expect(await verifyUltraConnectedOrigin(importedEngine, imported.id)).toEqual(birth.marker);
    const inspected = await invoke("query", importedEngine, imported.id);
    expect(inspected.modelConstructed).toBe(false); expect(inspected.maxAdmittedBytes).toBeLessThanOrEqual(128 * 1024 * 1024);
    for (const page of inspected.pages) checkedWholeBrainInspectionPage(page, imported.id,
      { entity: "substrate", pageSize: 1, substrate: { entity: page.substrate.entity, zoom: 1 } });
    const neurons = inspected.pages.filter((page: any) => page.substrate.entity === "neurons").flatMap((page: any) => page.substrate.neurons),
      contacts = inspected.pages.filter((page: any) => page.substrate.entity === "synapses").flatMap((page: any) => page.substrate.synapses);
    expect(neurons).toHaveLength(7); expect(new Set(neurons.map((row: any) => row.id)).size).toBe(7);
    expect(neurons.filter((row: any) => row.originalId === "same-idea")).toHaveLength(2);
    expect(contacts).toHaveLength(2); expect(new Set(contacts.map((row: any) => row.memoryRegionId)).size).toBe(2);
    expect(contacts.every((row: any) => row.originalId === "same-contact" && row.connectionStrength === 26 && row.originalSourceId === "same-idea")).toBe(true);
    console.info("Actual Complete2 portable import and load-free qualified memory paging passed.");
    repository.configureUltraPortability({ request: async (_method, params) => invoke("rebind", params.source_engine,
      params.destination_engine, params.new_brain_id, params.new_brain_name!) });
    const referenced = join(root, "connected-referenced.omni"); await repository.exportBundle(document.id, referenced, "referenced", operation());
    const copy = await repository.importBundle(referenced, {}, operation()), copiedEngine = join(root, copy.id, "engine");
    expect(copy.id).not.toBe(document.id);
    expect(await readFile(join(copiedEngine, "ultra-connected-origin.json"))).toEqual(marker);
    const copied = await readUltraInspectionSource(copiedEngine, copy.id);
    expect(copied.metadata.nativeIdentity).toEqual(source.metadata.nativeIdentity); expect(copied.totals).toEqual(source.totals);
    expect(await verifyUltraConnectedOrigin(copiedEngine, copy.id, { allowAncestralIdentity: true })).toEqual(birth.marker);
    for (const mode of ["origin", "private-archive"] as const) {
      const saved = join(root, `connected-${mode}.omni`); await repository.exportBundle(document.id, saved, mode, operation());
      const captured = unzipSync(new Uint8Array(await readFile(saved)));
      expect(JSON.parse(strFromU8(captured["manifest.json"]!)).nativeUltra.immutableBirth.markerSha256).toBe(sha(marker));
      expect(Buffer.from(captured["native-birth/ultra-connected-origin.json"]!)).toEqual(marker);
    }
    const corrupt = { ...entries }; delete corrupt["native-birth/ultra-connected-origin.json"]; refresh(corrupt);
    const damaged = join(root, "missing-birth.omni"); await writeFile(damaged, zipSync(corrupt));
    await expect(receiving.importBundle(damaged, {}, operation())).rejects.toThrow(/birth marker/);
    expect(await readFile(join(engine, "brain.json"))).toEqual(before);
  }, 900_000);
  it.skipIf(!process.env.OMNI_ULTRA_PYTHON)("exports real native scopes and imports portable and referenced collisions without legacy tensor aliases", async () => {
    const root = await temporary(), repository = new BrainRepository(root); await repository.initialize();
    // Only the existing UI/history document is initialized here. The separate
    // Python fixture forbids AdaptiveBrain and OmniDecoder constructors.
    const document = await repository.create({ ...DEFAULT_CONFIG, name: "Recovery file fixture" });
    const engine = join(root, document.id, "engine"), python = process.env.OMNI_ULTRA_PYTHON!;
    const invoke = async (...args: string[]) => {
      const result = await promisify(execFile)(python, ["-B", "tests/fixtures/ultra_complete_rebind_bridge.py", ...args], {
        cwd: process.cwd(), env: { ...process.env, PYTHONPATH: [process.cwd(), join(process.cwd(), "tests/engine"), process.env.PYTHONPATH].filter(Boolean).join(delimiter) },
        timeout: 180_000, maxBuffer: 4 * 1024 * 1024
      });
      return JSON.parse(result.stdout);
    };
    await invoke("source", engine, document.id);
    const children = await readdir(engine), origin = join(engine, "origin"); await mkdir(origin);
    for (const child of children) await cp(join(engine, child), join(origin, child), { recursive: true });
    const before = await readFile(join(engine, "brain.json")), original = JSON.parse(before.toString("utf8"));
    const originBefore = await readFile(join(origin, "brain.json"));
    const native = await collectUltraStateFiles(engine, document.id);
    const portable = join(root, "portable.omni");
    await repository.exportBundle(document.id, portable, "current", operation());
    const portableEntries = unzipSync(new Uint8Array(await readFile(portable)));
    const manifest = JSON.parse(strFromU8(portableEntries["manifest.json"]!));
    expect(manifest.requiredFeatures).toContain(ULTRA_COMPLETE_PARENT_REQUIRED_FEATURE);
    expect(manifest.quantization).toBe("native-ultra26");
    expect(manifest.nativeUltra.currentParent).toEqual(original.ultra_state);
    expect(Object.keys(portableEntries).some(name => name.startsWith("tensors/") || name.startsWith("packed/") || name.startsWith("substrate/"))).toBe(false);
    expect(Object.keys(portableEntries).filter(name => name.startsWith("native/current/"))).toHaveLength(native.files.size);
    const receivingRoot = await temporary(), receiving = new BrainRepository(receivingRoot); await receiving.initialize();
    const imported = await receiving.importBundle(portable, {}, operation());
    expect(imported.id).toBe(document.id);
    const importedEngine = join(receivingRoot, imported.id, "engine");
    expect(await readFile(join(importedEngine, "brain.json"))).toEqual(before);
    expect(await readFile(join(importedEngine, "origin/brain.json"))).toEqual(originBefore);
    expect((await collectUltraStateFiles(importedEngine, imported.id)).files.size).toBe(native.files.size);

    repository.configureUltraPortability({ request: async (_method, params) => invoke("rebind", params.source_engine,
      params.destination_engine, params.new_brain_id, params.new_brain_name!) });
    const referenced = join(root, "referenced.omni");
    await repository.exportBundle(document.id, referenced, "referenced", operation());
    const references = unzipSync(new Uint8Array(await readFile(referenced)));
    const referencedManifest = JSON.parse(strFromU8(references["manifest.json"]!));
    expect(referencedManifest.nativeUltra.references.current).toHaveProperty("ultra-state/host/OWNER.json");
    const referencedImport = await repository.importBundle(referenced, {}, operation());
    expect(referencedImport.id).not.toBe(document.id);
    const collisionEngine = join(root, referencedImport.id, "engine"), collided = JSON.parse(await readFile(join(collisionEngine, "brain.json"), "utf8"));
    expect(collided.brain_id).toBe(referencedImport.id); expect(collided.nativeIdentity).toEqual(original.nativeIdentity);
    expect(collided.mutable_state).toEqual(original.mutable_state); expect(collided.substrate.persistence).toEqual(original.substrate.persistence);
    expect(await readFile(join(collisionEngine, "origin/brain.json"))).toEqual(originBefore);
    await collectUltraStateFiles(collisionEngine, referencedImport.id);
    expect(await readFile(join(engine, "brain.json"))).toEqual(before);
    expect(await readFile(join(origin, "brain.json"))).toEqual(originBefore);

    for (const mode of ["origin", "private-archive"] as const) {
      const bundle = join(root, `${mode}.omni`); await repository.exportBundle(document.id, bundle, mode, operation());
      const entries = unzipSync(new Uint8Array(await readFile(bundle)));
      expect(JSON.parse(strFromU8(entries["manifest.json"]!)).quantization).toBe("native-ultra26");
      expect(Object.keys(entries).some(name => name.includes("core.safetensors") || name.includes("plastic.safetensors"))).toBe(false);
    }

    const missing = { ...portableEntries }, required = Object.keys(missing).find(name => name.startsWith("native/current/") && name.endsWith("/manifest.json"))!;
    delete missing[required]; refresh(missing); const damaged = join(root, "missing-native.omni"); await writeFile(damaged, zipSync(missing));
    await expect(receiving.importBundle(damaged, {}, operation())).rejects.toThrow(/ENOENT|missing|incomplete|native|Ultra/i);
  }, 240_000);
});
