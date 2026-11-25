import { createHash } from "node:crypto";
import { mkdtemp, readFile, readdir, rm, statfs } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { zstdCompressSync } from "node:zlib";
import { zipSync } from "fflate";
import { afterEach, describe, expect, it, vi } from "vitest";
import { StarterMaterialsService, type StarterMaterialsDependencies } from "../src/main/starterMaterials";
import { BuildResourceSelectionStore } from "../src/main/buildResourceSelections";
import { TRAINING_MATERIAL_BASE, TRAINING_MATERIAL_CATALOG_URL, validateStarterBundleCatalog } from "../src/main/starterMaterialArchives";
import { calculateDiskSpaceReport, DiskReservePauseError } from "../src/main/diskSpace";
import type { StarterMaterial, StarterMaterialProgress } from "../src/shared/starterMaterials";

const sha = (value: Uint8Array) => createHash("sha256").update(value).digest("hex");
const roots: string[] = [];
afterEach(async () => { await Promise.all(roots.splice(0).map(root => rm(root, { recursive: true, force: true }))); });
const source = Buffer.from('{"text":"A short local fixture."}\n');
function collection() {
  const archive = Buffer.from(zipSync({ "dataset/train.jsonl": source }, { level: 9 }));
  const middle = Math.floor(archive.length / 2), parts = [archive.subarray(0, middle), archive.subarray(middle)];
  const material: StarterMaterial = { id: "example-training", title: "Example training", description: "Fixture text", modalities: ["text"],
    license: "Fixture", sourceUrl: "https://github.com/Eabusham2/Omni-AGI", tiers: [{ id: "small", label: "Small", detail: "One complete record",
      sourceIds: [], downloadBytes: archive.length, maxDownloadBytes: archive.length, archiveBytes: archive.length,
      expandedBytes: source.length, fileCount: 1, archive: { filename: "example-small.zip", bytes: archive.length, expandedBytes: source.length,
        fileCount: 1, sha256: sha(archive), parts: parts.map((bytes, i) => ({ url: `${TRAINING_MATERIAL_BASE}example-small.zip.part${i + 1}`,
          bytes: bytes.length, sha256: sha(bytes) })) } }] };
  const manifest = { format: "omni-starter-material-catalog", version: 1, repository: "Eabusham2/Omni-AGI",
    releaseTag: "training-materials-2026-10-25", materials: [material] };
  return { archive, parts, material, manifest };
}
async function fixture(overrides: Partial<StarterMaterialsDependencies> = {}) {
  const root = await mkdtemp(join(tmpdir(), "omni-collection-fixture-")); roots.push(root);
  const data = collection(), selections = new BuildResourceSelectionStore(join(root, "pending.json"));
  const fetch = vi.fn<StarterMaterialsDependencies["fetch"]>(async (url, _init, beforeRequest) => {
    await beforeRequest(url);
    if (url.href === TRAINING_MATERIAL_CATALOG_URL) return new Response(JSON.stringify(data.manifest));
    const index = data.material.tiers[0]!.archive!.parts.findIndex(part => part.url === url.href);
    if (index < 0) throw new Error("Unexpected fixture network request");
    return new Response(new Uint8Array(data.parts[index]!), { headers: { "content-length": String(data.parts[index]!.length) } });
  });
  const checkDisk = vi.fn<NonNullable<StarterMaterialsDependencies["checkDisk"]>>(async (_path, _bytes) => undefined);
  const service = new StarterMaterialsService({ root: join(root, "prepared"), selections, fetch, checkDisk,
    catalog: [data.material], ...overrides });
  return { root, selections, service, fetch, checkDisk, ...data };
}
const request = { requestId: "collection-request", materialId: "example-training", tier: "small" as const };

describe("downloadable collection preparation without a brain", () => {
  it.runIf(process.env.OMNI_STARTER_ARCHIVE_NETWORK_SMOKE === "1")("published GitHub prefix -> checked ZIP64 -> selected files -> detach (no brain)", async () => {
    const { safeFetch } = await import("../src/main/brainService");
    const f = await fixture({ catalog: [], githubCollections: true,
      fetch: (url, init, beforeRequest) => safeFetch(url, init, 3, { beforeRequest }),
      // Isolated file-only probe: retain 2 GiB locally. Production retains its
      // separate brain reserve; this check never changes that policy or loads one.
      checkDisk: async (path, bytes) => {
        const disk = await statfs(path, { bigint: true });
        if (disk.bavail * disk.bsize < BigInt(bytes) + 2n * 1024n ** 3n) throw new Error("Insufficient space for bounded archive check.");
      }
    });
    const catalog = await f.service.catalog();
    const material = catalog.find(item => item.id === "tinystories")!;
    const tier = material.tiers.find(item => item.id === "small")!;
    expect(tier.archive!.bytes).toBeLessThan(1024 ** 2);
    expect(tier.archive!.expandedBytes).toBeLessThan(8 * 1024 ** 2);
    const selected = await f.service.attach(1, { ...request, materialId: material.id });
    const stored = (await f.selections.get(selected.id))!;
    expect(selected).toMatchObject({ bytes: tier.expandedBytes, fileCount: tier.fileCount, kind: "folder" });
    const lines = (await readFile(join(stored.paths[0]!, "tinystories/samples/small.jsonl"), "utf8")).trim().split("\n");
    expect(lines).toHaveLength(1000);
    expect(JSON.parse(lines[0]!)).toHaveProperty("text");
    expect(await f.service.discard(selected.id)).toBe(true);
    expect(await readdir(join(f.root, "prepared"))).toEqual([]);
  }, 60_000);

  it("verifies all parts, unpacks real ZIP data, and detaches only its owned selection", async () => {
    const f = await fixture(), events: StarterMaterialProgress[] = [];
    const selected = await f.service.attach(1, request, event => events.push(event));
    const stored = (await f.selections.get(selected.id))!;
    expect(selected).toMatchObject({ kind: "folder", fileCount: 1, bytes: source.length, itemCount: 1 });
    expect(selected).not.toHaveProperty("paths");
    expect(await readFile(join(stored.paths[0]!, "dataset/train.jsonl"))).toEqual(source);
    expect(events.some(event => event.phase === "unpacking")).toBe(true);
    expect(events.at(-1)?.phase).toBe("ready");
    expect(f.checkDisk.mock.calls[0]![1]).toBe(f.archive.length + source.length + 1024 ** 2);
    expect(await readdir(join(f.root, "prepared", selected.id))).not.toContain("collection.zip");
    expect(await f.service.discard(selected.id)).toBe(true);
    expect(await f.selections.list()).toEqual([]);
    await expect(readFile(join(stored.paths[0]!, "dataset/train.jsonl"))).rejects.toMatchObject({ code: "ENOENT" });
  });

  it("refuses insufficient combined download/unpack space before any download and explains it", async () => {
    const f = await fixture({ checkDisk: async (_path, bytes) => { throw new DiskReservePauseError(calculateDiskSpaceReport({
      diskTotalBytes: 100 * 1024 ** 3, diskFreeBytes: 10 * 1024 ** 3, components: { operationWriteBytes: bytes }
    })); } });
    await expect(f.service.attach(1, request)).rejects.toThrow(/Not enough disk space.*download or unpack.*GiB.*available/);
    expect(f.fetch).not.toHaveBeenCalled(); expect(await f.selections.list()).toEqual([]);
  });

  it("rejects wrong part hashes and keeps failed partial downloads out of selections", async () => {
    const data = collection(); data.material.tiers[0]!.archive!.parts[0]!.sha256 = "a".repeat(64);
    const f = await fixture({ catalog: [data.material] });
    await expect(f.service.attach(1, request)).rejects.toThrow(/checksum/);
    expect(await f.selections.list()).toEqual([]); expect(await readdir(join(f.root, "prepared"))).toEqual([]);
  });

  it("rejects mismatched expansion receipts instead of marking a source ready", async () => {
    const data = collection(); data.material.tiers[0]!.archive!.expandedBytes = source.length + 1;
    const f = await fixture({ catalog: [data.material] });
    await expect(f.service.attach(1, request)).rejects.toThrow(/differs from its catalog/);
    expect(await f.selections.list()).toEqual([]); expect(await readdir(join(f.root, "prepared"))).toEqual([]);
  });

  it("cancels at an unpack boundary without publishing a ready source", async () => {
    const f = await fixture();
    await expect(f.service.attach(1, request, event => {
      if (event.phase === "unpacking") f.service.cancel(1, request.requestId);
    })).rejects.toThrow(/cancel/);
    expect(await f.selections.list()).toEqual([]); expect(await readdir(join(f.root, "prepared"))).toEqual([]);
  });

  it("adds a validated GitHub catalog without replacing built-in material identities", async () => {
    const f = await fixture({ catalog: [], githubCollections: true });
    const [first, second] = await Promise.all([f.service.catalog(), f.service.catalog()]);
    expect(first).toEqual(second); expect(first[0]!.id).toBe("example-training");
    expect(f.fetch).toHaveBeenCalledTimes(1);
    await f.service.attach(1, request);
    expect(await f.selections.list()).toHaveLength(1);
  });

  it("rejects archive URLs outside the exact release and inconsistent part totals", () => {
    const { manifest } = collection();
    const badUrl = structuredClone(manifest); badUrl.materials[0]!.tiers[0]!.archive!.parts[0]!.url = "https://example.org/data.zip";
    expect(() => validateStarterBundleCatalog(badUrl)).toThrow(/part is invalid/);
    const badSize = structuredClone(manifest); badSize.materials[0]!.tiers[0]!.archive!.parts[0]!.bytes++;
    expect(() => validateStarterBundleCatalog(badSize)).toThrow(/sizes disagree/);
    expect(validateStarterBundleCatalog(manifest)).toHaveLength(1);
  });

  it("uses verified HF redirects and streams Zstandard into an ordinary JSONL selection", async () => {
    const compressed = zstdCompressSync(source), url = `https://huggingface.co/datasets/example/data/resolve/${"a".repeat(40)}/data.jsonl.zst`;
    const material: StarterMaterial = { id: "zstd-fixture", title: "Zstd fixture", description: "Fixture", modalities: ["text"], license: "Fixture", sourceUrl: url,
      tiers: [{ id: "large", label: "Large", detail: "Complete fixture", sourceIds: ["zstd"], downloadBytes: compressed.length,
        maxDownloadBytes: compressed.length, expandedBytes: source.length, fileCount: 1 }] };
    const f = await fixture({ catalog: [material], sources: { zstd: { filename: "data.jsonl.zst", url, kind: "zstd", huggingFace: true,
      observedBytes: compressed.length, maximumBytes: compressed.length, expandedBytes: source.length, sha256: sha(compressed),
      license: "Fixture", attribution: "Fixture", licenseUrl: url } }, fetch: async (target, _init, check) => {
        await check(target); await check(new URL("https://us.aws.cdn.hf.co/fixture"));
        return new Response(new Uint8Array(compressed), { headers: { "content-type": "application/octet-stream" } });
      } });
    const selected = await f.service.attach(1, { ...request, materialId: material.id, tier: "large" });
    const stored = (await f.selections.get(selected.id))!;
    expect(await readFile(stored.paths[0]!)).toEqual(source);
    expect(stored.paths[0]).toMatch(/data\.jsonl$/);
    await expect(readFile(join(f.root, "prepared", selected.id, "data.jsonl.zst"))).rejects.toMatchObject({ code: "ENOENT" });
  });
});
