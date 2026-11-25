import { createHash } from "node:crypto";
import { createReadStream, createWriteStream } from "node:fs";
import { open, rename, rm } from "node:fs/promises";
import { join } from "node:path";
import { Transform } from "node:stream";
import { pipeline } from "node:stream/promises";
import { createZstdDecompress } from "node:zlib";
import type { StarterMaterial, StarterMaterialArchive, StarterMaterialProgress } from "../shared/starterMaterials";
import { extractStreamingZip } from "./streamingZip";

export const TRAINING_MATERIAL_REPOSITORY = "Eabusham2/Omni-AGI";
export const TRAINING_MATERIAL_TAG = "training-materials-2026-10-25";
export const TRAINING_MATERIAL_BASE = `https://github.com/${TRAINING_MATERIAL_REPOSITORY}/releases/download/${TRAINING_MATERIAL_TAG}/`;
export const TRAINING_MATERIAL_CATALOG_URL = `${TRAINING_MATERIAL_BASE}catalog.json`;
const MIB = 1024 * 1024;
const SHA = /^[a-f0-9]{64}$/;
const ID = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/;
type Fetch = (url: URL, init: RequestInit, beforeRequest: (url: URL) => Promise<void>) => Promise<Response>;
const object = (value: unknown): value is Record<string, unknown> => Boolean(value) && typeof value === "object" && !Array.isArray(value);
const positive = (value: unknown): value is number => Number.isSafeInteger(value) && Number(value) > 0;
const text = (value: unknown, max = 4096): value is string => typeof value === "string" && value.length > 0 && value.length <= max;

/** Only this project's release paths can introduce a collection download. */
function releaseUrl(value: unknown): value is string {
  if (!text(value)) return false;
  try {
    const url = new URL(value), filename = url.pathname.slice(new URL(TRAINING_MATERIAL_BASE).pathname.length);
    return value.startsWith(TRAINING_MATERIAL_BASE) && url.origin === "https://github.com" &&
      !url.username && !url.password && !url.search && !url.hash && /^[a-zA-Z0-9][a-zA-Z0-9._-]*$/.test(filename);
  } catch { return false; }
}

export function validateStarterBundleCatalog(value: unknown): StarterMaterial[] {
  if (!object(value) || value.format !== "omni-starter-material-catalog" || value.version !== 1 ||
      value.repository !== TRAINING_MATERIAL_REPOSITORY || value.releaseTag !== TRAINING_MATERIAL_TAG || !Array.isArray(value.materials))
    throw new Error("The training collection catalog is invalid.");
  const ids = new Set<string>();
  return value.materials.map(raw => {
    if (!object(raw) || !text(raw.id, 128) || !ID.test(raw.id) || ids.has(raw.id) ||
        !text(raw.title, 256) || !text(raw.description) || !text(raw.license) || !text(raw.sourceUrl) ||
        !Array.isArray(raw.modalities) || !raw.modalities.length || raw.modalities.some(kind => !["text", "image", "audio", "video"].includes(String(kind))) ||
        !Array.isArray(raw.tiers) || !raw.tiers.length || raw.bundled || raw.included)
      throw new Error("A training collection has invalid or repeated metadata.");
    const source = new URL(raw.sourceUrl);
    if (source.protocol !== "https:" || source.username || source.password) throw new Error("Invalid training collection source link.");
    ids.add(raw.id);
    const tiers = new Set<string>();
    for (const tier of raw.tiers) {
      if (!object(tier) || !["small", "medium", "large"].includes(String(tier.id)) || tiers.has(String(tier.id)) ||
          !text(tier.label, 64) || !text(tier.detail) || !Array.isArray(tier.sourceIds) || tier.sourceIds.length || !object(tier.archive))
        throw new Error("A training collection size is invalid.");
      tiers.add(String(tier.id));
      const a = tier.archive;
      if (!text(a.filename, 128) || !ID.test(a.filename) || !a.filename.endsWith(".zip") || !text(a.sha256) || !SHA.test(a.sha256) ||
          !positive(a.bytes) || !positive(a.expandedBytes) || !positive(a.fileCount) ||
          !Array.isArray(a.parts) || !a.parts.length || tier.downloadBytes !== a.bytes || tier.maxDownloadBytes !== a.bytes ||
          tier.archiveBytes !== a.bytes || tier.expandedBytes !== a.expandedBytes || tier.fileCount !== a.fileCount)
        throw new Error("A training archive has invalid sizes or identity.");
      const urls = new Set<string>(); let total = 0;
      for (const part of a.parts) {
        if (!object(part) || !releaseUrl(part.url) || urls.has(part.url) || !positive(part.bytes) || part.bytes >= 2 * 1024 ** 3 ||
            !text(part.sha256) || !SHA.test(part.sha256)) throw new Error("A training archive part is invalid.");
        urls.add(part.url); total += part.bytes;
        if (!Number.isSafeInteger(total)) throw new Error("Training archive size exceeds the supported range.");
      }
      if (total !== a.bytes || !Number.isSafeInteger(a.bytes + a.expandedBytes + MIB)) throw new Error("Training archive sizes disagree.");
    }
    // Copy only presentation and archive fields; remote data cannot set access or included defaults.
    return { id: raw.id, title: raw.title, description: raw.description, modalities: raw.modalities,
      license: raw.license, sourceUrl: raw.sourceUrl, tiers: structuredClone(raw.tiers),
      ...(text(raw.storageNote) ? { storageNote: raw.storageNote } : {}) } as StarterMaterial;
  });
}

async function githubResponse(fetch: Fetch, url: string, signal: AbortSignal): Promise<Response> {
  if (!releaseUrl(url)) throw new Error("The training download is outside its configured GitHub release.");
  const check = async (target: URL): Promise<void> => {
    signal.throwIfAborted();
    const release = target.origin === "https://github.com" && target.href.startsWith(TRAINING_MATERIAL_BASE);
    const asset = ["release-assets.githubusercontent.com", "objects.githubusercontent.com"].includes(target.hostname);
    if (target.protocol !== "https:" || target.username || target.password || target.port && target.port !== "443" || !(release || asset))
      throw new Error("GitHub redirected the training download outside its release asset hosts.");
  };
  const response = await fetch(new URL(url), { signal, credentials: "omit", headers: { "Accept-Encoding": "identity" } }, check);
  if (response.url) await check(new URL(response.url));
  if (!response.ok || !response.body) {
    await response.body?.cancel().catch(() => undefined);
    throw new Error(`GitHub training material is unavailable (HTTP ${response.status}). Try again later.`);
  }
  return response;
}

export async function fetchStarterBundleCatalog(fetch: Fetch): Promise<StarterMaterial[]> {
  const controller = new AbortController(), timer = setTimeout(() => controller.abort(new Error("GitHub training catalog timed out.")), 30_000);
  timer.unref?.();
  let reader: ReadableStreamDefaultReader<Uint8Array> | undefined;
  const cancel = (): void => { void reader?.cancel(controller.signal.reason).catch(() => undefined); };
  controller.signal.addEventListener("abort", cancel);
  try {
    const response = await githubResponse(fetch, TRAINING_MATERIAL_CATALOG_URL, controller.signal);
    reader = response.body!.getReader(); const chunks: Buffer[] = []; let bytes = 0;
    while (true) {
      const item = await reader.read(); controller.signal.throwIfAborted(); if (item.done) break;
      bytes += item.value.byteLength;
      if (bytes > MIB) throw new Error("The training collection catalog exceeds its size limit.");
      chunks.push(Buffer.from(item.value));
    }
    return validateStarterBundleCatalog(JSON.parse(Buffer.concat(chunks).toString("utf8")));
  } finally { clearTimeout(timer); controller.signal.removeEventListener("abort", cancel); await reader?.cancel().catch(() => undefined); reader?.releaseLock(); }
}

export async function prepareStarterArchive(options: {
  archive: StarterMaterialArchive; directory: string; fetch: Fetch; signal: AbortSignal;
  checkDisk(bytes: number): Promise<void>;
  progress(event: Omit<StarterMaterialProgress, "requestId" | "materialId" | "tier">): void;
}): Promise<{ root: string; bytes: number; fileCount: number }> {
  const { archive, directory, signal, progress } = options;
  await options.checkDisk(archive.bytes + archive.expandedBytes + MIB);
  signal.throwIfAborted();
  const pending = join(directory, "collection.zip.part"), ready = join(directory, "collection.zip");
  const output = await open(pending, "wx", 0o600), wholeHash = createHash("sha256");
  let received = 0, admittedAt = -4 * MIB;
  try {
    for (const [index, part] of archive.parts.entries()) {
      signal.throwIfAborted();
      const controller = new AbortController(), abort = (): void => controller.abort(signal.reason);
      signal.addEventListener("abort", abort, { once: true }); if (signal.aborted) abort();
      let idle: ReturnType<typeof setTimeout> | undefined, reader: ReadableStreamDefaultReader<Uint8Array> | undefined;
      const cancelReader = (): void => { void reader?.cancel(controller.signal.reason).catch(() => undefined); };
      controller.signal.addEventListener("abort", cancelReader);
      const resetIdle = (): void => { if (idle) clearTimeout(idle); idle = setTimeout(() => controller.abort(new Error("Training material download stalled.")), 60_000); idle.unref?.(); };
      try {
        resetIdle(); const response = await githubResponse(options.fetch, part.url, controller.signal);
        const declared = Number(response.headers.get("content-length") ?? 0);
        if (declared && declared !== part.bytes) { await response.body!.cancel(); throw new Error("GitHub archive part size differs from its catalog."); }
        reader = response.body!.getReader(); const hash = createHash("sha256"); let bytes = 0;
        while (true) {
          resetIdle(); const item = await reader.read(); controller.signal.throwIfAborted();
          if (item.done) break; const chunk = item.value;
          if (bytes + chunk.byteLength > part.bytes) throw new Error("Training archive part exceeded its declared size.");
          if (received - admittedAt >= 4 * MIB) {
            await options.checkDisk(archive.bytes - received + archive.expandedBytes + MIB); admittedAt = received;
          }
          let written = 0;
          while (written < chunk.byteLength) {
            signal.throwIfAborted(); const result = await output.write(chunk, written, chunk.byteLength - written, received + written);
            if (!result.bytesWritten) throw new Error("Training download write made no progress."); written += result.bytesWritten;
          }
          hash.update(chunk); wholeHash.update(chunk); bytes += chunk.byteLength; received += chunk.byteLength;
          progress({ phase: "downloading", receivedBytes: received, totalBytes: archive.bytes, fileIndex: index + 1, fileCount: archive.parts.length });
        }
        if (bytes !== part.bytes || hash.digest("hex") !== part.sha256) throw new Error("Training archive part failed its size or checksum check.");
      } finally {
        if (idle) clearTimeout(idle); signal.removeEventListener("abort", abort); controller.signal.removeEventListener("abort", cancelReader);
        await reader?.cancel().catch(() => undefined); reader?.releaseLock();
      }
    }
    if (received !== archive.bytes || wholeHash.digest("hex") !== archive.sha256) throw new Error("Training archive failed its complete checksum check.");
    progress({ phase: "verifying", receivedBytes: received, totalBytes: archive.bytes, fileIndex: archive.parts.length, fileCount: archive.parts.length });
    await output.sync();
  } finally { await output.close(); }
  signal.throwIfAborted(); await rename(pending, ready);
  const extracted = await extractStreamingZip(ready, directory, {
    signal, checkDisk: (_path, bytes) => options.checkDisk(bytes + MIB),
    checkpoint: item => {
      progress({ phase: "unpacking", receivedBytes: item.bytesCompleted, totalBytes: item.bytesTotal,
        fileIndex: item.filesCompleted, fileCount: item.filesTotal });
      return Promise.resolve();
    }
  });
  const bytes = [...extracted.entries.values()].reduce((n, entry) => n + entry.uncompressedBytes, 0);
  if (bytes !== archive.expandedBytes || extracted.entries.size !== archive.fileCount) throw new Error("Unpacked training material differs from its catalog.");
  signal.throwIfAborted(); await rm(ready);
  return { root: extracted.root, bytes, fileCount: extracted.entries.size };
}

/** Decode the publisher's compressed JSONL with bounded buffers and exact expansion accounting. */
export async function unpackStarterZstd(options: {
  sourcePath: string; outputPath: string; expandedBytes: number; signal: AbortSignal;
  checkDisk(bytes: number): Promise<void>; progress(bytes: number): void;
}): Promise<{ bytes: number; sha256: string }> {
  if (!positive(options.expandedBytes)) throw new Error("The source has no valid unpacked-size declaration.");
  await options.checkDisk(options.expandedBytes + MIB);
  const hash = createHash("sha256"); let bytes = 0, checkedAt = -4 * MIB;
  const meter = new Transform({ transform(chunk: Buffer, _encoding, callback) {
    bytes += chunk.byteLength;
    if (bytes > options.expandedBytes) { callback(new Error("The training source expands beyond its declared size.")); return; }
    hash.update(chunk); options.progress(bytes);
    const check = bytes - checkedAt >= 4 * MIB;
    if (check) checkedAt = bytes;
    void (check ? options.checkDisk(options.expandedBytes - bytes + chunk.byteLength + MIB) : Promise.resolve())
      .then(() => callback(null, chunk), error => callback(error));
  } });
  const pending = `${options.outputPath}.part`;
  await pipeline(createReadStream(options.sourcePath), createZstdDecompress(), meter,
    createWriteStream(pending, { flags: "wx", mode: 0o600 }), { signal: options.signal });
  if (bytes !== options.expandedBytes) throw new Error("The unpacked training source has an unexpected size.");
  options.signal.throwIfAborted(); await rename(pending, options.outputPath); await rm(options.sourcePath);
  return { bytes, sha256: hash.digest("hex") };
}
