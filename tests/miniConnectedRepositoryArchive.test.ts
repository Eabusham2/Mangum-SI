import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { cp, mkdir, mkdtemp, readFile, readdir, realpath, rename, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { promisify } from "node:util";
import { expect, it } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { ConversationLedger } from "../src/main/conversationLedger";
import { readSavedMiniConnectedBirthCheckpoint } from "../src/main/miniConnectedRuntimePlan";
import { captureMiniConnectedBirthHost } from "../src/main/miniConnectedBirthHost";
import { extractStreamingZip } from "../src/main/streamingZip";
import { DEFAULT_CONFIG } from "../src/shared/types";

const python = process.env.OMNI_MINI_RCC_PYTHON;
const id = "saved-connected-mini-birth";

async function nativeArchiveFixture(root: string, isolateFixtureParents = false) {
    const from = join(root, "outgoing");
    await mkdir(from);
    const nativeRoot = isolateFixtureParents ? join(root, "native-inputs") : from;
    if (isolateFixtureParents) await mkdir(nativeRoot);
    await promisify(execFile)(python!, ["-B", "tests/fixtures/miniConnectedBirthBridge.py", nativeRoot], {
      cwd: process.cwd(), env: { ...process.env, PYTHONPATH: [process.cwd(), join(process.cwd(), "engine"), process.env.PYTHONPATH].filter(Boolean).join(delimiter),
        OMP_NUM_THREADS: "1", OPENBLAS_NUM_THREADS: "1" }, timeout: 50_000
    });
    // The GC regression must see only real library entries, not the Python
    // fixture's engine-only original parents and independent scratch folders.
    if (isolateFixtureParents) await rename(join(nativeRoot, id), join(from, id));
    const engine = join(from, id, "engine"), now = "2026-11-26T00:00:00.000Z";
    const current = await readFile(join(engine, "brain.json")), origin = await readFile(join(engine, "mini-connected-origin.json"));
    expect(current.equals(origin)).toBe(false);
    const native = JSON.parse(await readFile(join(engine, "mini-connected-sources", "mini-connected-sources.json"), "utf8"));
    const name = "Connected between devices";
    const outer = JSON.stringify({ schemaVersion: 1, releaseFormat: "stable-1.0", id, name, createdAt: now, updatedAt: now,
      readiness: { state: "ready", startedAt: now, completedAt: now },
      lineage: { rootId: id, generation: 0, parentIds: native.regions.map((region: { sourceId: string }) => region.sourceId) },
      config: { ...DEFAULT_CONFIG, architectureChoice: "mini", nativeArchitecture: native, name, workingMemorySlots: 256,
        contextWindowTokens: 256, storagePoolBytes: 128 * 1024 * 1024 } });
    await writeFile(join(from, id, "brain.json"), outer);
    const source = new BrainRepository(from);
    const hostInput = async (messageId: string, content: string) => {
      const conversation = await ConversationLedger.open(join(from, id), id);
      try { conversation.append([{ kind: "message", value: { id: messageId, role: "human", content, createdAt: now } }]); }
      finally { conversation.close(); }
    };
    await hostInput("archive-born-input", "Original host input");
    const born = await source.get(id);
    await writeFile(join(from, id, "origin.json"), JSON.stringify(born));
    await captureMiniConnectedBirthHost(join(from, id), born);
    await hostInput("archive-later-input", "Later host input");
    return { from, source, engine, origin, current, native, name };
}

it.skipIf(!python)("round-trips current and origin-only connected Mini selections without leaking later history into birth", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "mini-connected-archive-roundtrip-")));
  try {
    const { source, engine, origin, current, native, name } = await nativeArchiveFixture(root);
    const to = join(root, "incoming"), bornTarget = join(root, "born-repo"), zip = join(root, "connected.omni");
    await mkdir(to); await mkdir(bornTarget);
    const destination = new BrainRepository(to);
    await source.exportBundle(id, zip);
    const adopted = await destination.importBundle(zip);
    expect(adopted).toMatchObject({ id, name, config: { architectureChoice: "mini", nativeArchitecture: native, idleCognition: false } });
    expect(adopted.toolPermissions?.every(permission => permission.level === "off")).toBe(true);
    expect((await destination.conversationPage(id)).entries.map(row => row.message?.content)).toEqual(expect.arrayContaining(["Original host input", "Later host input"]));
    expect(await readFile(join(to, id, "engine", "brain.json"))).toEqual(current);
    expect(await readFile(join(to, id, "engine", "mini-connected-origin.json"))).toEqual(origin);
    expect(await readFile(join(engine, "brain.json"))).toEqual(current);
    await expect(destination.importBundle(zip)).rejects.toThrow("already exists");
    expect(await readFile(join(to, id, "engine", "brain.json"))).toEqual(current);
    const recovery = await destination.snapshot(id, "Imported connected checkpoint");
    await destination.restoreSnapshot(id, recovery.id);
    expect(await readFile(join(to, id, "engine", "brain.json"))).toEqual(current);
    expect((await readSavedMiniConnectedBirthCheckpoint(join(to, id), id)).metadataSha256).toBe(createHash("sha256").update(origin).digest("hex"));

    const originZip = join(root, "born.omni"), bornRepository = new BrainRepository(bornTarget);
    await destination.exportBundle(id, originZip, "origin");
    await bornRepository.importBundle(originZip);
    expect(await readFile(join(bornTarget, id, "engine", "brain.json"))).toEqual(origin);
    expect(await readFile(join(bornTarget, id, "engine", "mini-connected-origin.json"))).toEqual(origin);
    expect((await bornRepository.conversationPage(id)).entries.map(row => row.message?.content)).toEqual(["Original host input"]);
    expect(await readFile(join(to, id, "engine", "brain.json"))).toEqual(current);
  } finally { await rm(root, { recursive: true, force: true }); }
}, 65_000);

it.skipIf(!python)("restores a local-reference connected Mini only with its exact leased native blobs", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "mini-connected-local-reference-")));
  try {
    const { source, from, current, origin } = await nativeArchiveFixture(root, true);
    const to = join(root, "restored"), zip = join(root, "local.omni");
    await mkdir(to);
    await source.exportBundle(id, zip, "referenced");
    const unpacked = await extractStreamingZip(zip, join(root, "inspect"));
    const manifest = JSON.parse(await readFile(unpacked.entries.get("manifest.json")!.path, "utf8"));
    expect(manifest.mode).toBe("referenced-local");
    const references = Object.entries(manifest.references as Record<string, string>);
    expect(references.length).toBeGreaterThan(0);
    expect((await stat(zip)).size).toBeLessThan(Object.values(manifest.files as Record<string, { bytes: number }>)
      .reduce((bytes, entry) => bytes + entry.bytes, 0));
    for (const [name, hash] of references) {
      expect(name.endsWith(".safetensors") && !unpacked.entries.has(name)).toBe(true);
      expect(manifest.files[name].sha256).toBe(hash);
    }
    expect(unpacked.entries.has("conversation/ledger.sqlite3")).toBe(true);
    const leaseDirectory = join(from, ".blob-leases");
    const leases = await readdir(leaseDirectory);
    expect(leases).toHaveLength(1);
    expect(JSON.parse(await readFile(join(leaseDirectory, leases[0]!), "utf8"))).toMatchObject({ bundlePath: zip,
      hashes: [...new Set(references.map(([, hash]) => hash))].sort() });
    const unused = join(root, "unreferenced-fixture-blob");
    await writeFile(unused, "No saved root or archive references this fixture.");
    const unusedHash = await source.storeFileAsBlob(unused);
    const collector = source as unknown as { collectUnreferencedBlobs(): Promise<{ removedSharedBlobs: number }> };
    expect((await collector.collectUnreferencedBlobs()).removedSharedBlobs).toBeGreaterThan(0);
    await expect(readFile(join(from, ".blobs", unusedHash))).rejects.toMatchObject({ code: "ENOENT" });
    for (const [, hash] of references) expect(createHash("sha256").update(await readFile(join(from, ".blobs", hash))).digest("hex")).toBe(hash);
    const restored = new BrainRepository(to);
    await expect(restored.importBundle(zip)).rejects.toThrow(/local.*blob|blob.*unavailable/i);
    await expect(readFile(join(to, id, "brain.json"))).rejects.toMatchObject({ code: "ENOENT" });
    await cp(join(from, ".blobs"), join(to, ".blobs"), { recursive: true });
    expect(await restored.importBundle(zip)).toMatchObject({ id, config: { architectureChoice: "mini" } });
    expect(await readFile(join(to, id, "engine", "brain.json"))).toEqual(current);
    expect(await readFile(join(to, id, "engine", "mini-connected-origin.json"))).toEqual(origin);
    expect((await restored.conversationPage(id)).entries.map(row => row.message?.content)).toEqual(expect.arrayContaining(["Original host input", "Later host input"]));
  } finally { await rm(root, { recursive: true, force: true }); }
}, 55_000);

it.skipIf(!python)("transfers private connected Mini Recovery Points and refuses a corrupted point without replacing the archive", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "mini-connected-private-archive-")));
  try {
    const { source, from, engine, current, origin } = await nativeArchiveFixture(root);
    const privateRoot = join(root, "private-repo"), privateZip = join(root, "private.omni");
    await mkdir(privateRoot);
    const recovery = await source.snapshot(id, "Current connected checkpoint");
    const installedRoot = join(engine, "brain.json");
    await writeFile(installedRoot, origin);  // Select the other genuine native Root in the private fixture.
    const earlier = await source.snapshot(id, "Earlier native selection");
    await writeFile(installedRoot, current);
    await source.exportBundle(id, privateZip, "private-archive");
    const privateRepository = new BrainRepository(privateRoot);
    await privateRepository.importBundle(privateZip);
    const points = await privateRepository.listSnapshots(id);
    expect(points).toHaveLength(2);
    expect(points).toEqual(expect.arrayContaining([expect.objectContaining({ id: recovery.id, checksum: recovery.checksum }),
      expect.objectContaining({ id: earlier.id, checksum: earlier.checksum })]));
    await privateRepository.restoreSnapshot(id, earlier.id);
    expect(await readFile(join(privateRoot, id, "engine", "brain.json"))).toEqual(origin);
    await privateRepository.restoreSnapshot(id, recovery.id);
    expect(await readFile(join(privateRoot, id, "engine", "brain.json"))).toEqual(current);
    expect(await readFile(join(privateRoot, id, "engine", "mini-connected-origin.json"))).toEqual(origin);
    const validZip = await readFile(privateZip), metadataPath = join(from, id, "snapshots", `${recovery.id}.meta.json`);
    const metadata = JSON.parse(await readFile(metadataPath, "utf8"));
    await writeFile(metadataPath, JSON.stringify({ ...metadata, engineChecksum: "0".repeat(64) }));
    await expect(source.exportBundle(id, privateZip, "private-archive")).rejects.toThrow(/Recovery Point.*checksum/i);
    expect(await readFile(privateZip)).toEqual(validZip);
  } finally { await rm(root, { recursive: true, force: true }); }
}, 65_000);
