import { createHash, randomUUID } from "node:crypto";
import { constants, fstatSync, lstatSync, realpathSync, renameSync, type BigIntStats } from "node:fs";
import { lstat, mkdir, open, readFile, rename, rm, writeFile, type FileHandle } from "node:fs/promises";
import { basename, dirname, isAbsolute, join } from "node:path";
import { isDeepStrictEqual } from "node:util";
import { hashFile } from "./dataIngestion";
import type { WebDateEvidence } from "../shared/learning";

export interface CrawlSourceLease {
  schemaVersion: 1;
  url: string;
  kind: "text" | "image" | "audio" | "video";
  contentHash: string;
  contentType: string;
  file: string;
  bytes: number;
  path: string;
  metadataPath: string;
  publication?: WebDateEvidence;
  fetchedAt?: string;
  connectedMiniDataset?: Readonly<{ brainId: string; manifestId: string }>;
}

type StoredCrawlSourceLease = Omit<CrawlSourceLease, "path" | "metadataPath">;
const metadataLimit = 16_384;
const ownedId = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/u;

function checkedConnectedMiniDataset(value: unknown): NonNullable<CrawlSourceLease["connectedMiniDataset"]> {
  if (!value || typeof value !== "object" || Array.isArray(value) || Object.keys(value).length !== 2 ||
      !Object.hasOwn(value, "brainId") || !Object.hasOwn(value, "manifestId"))
    throw new Error("Connected Mini crawl lease dataset binding is invalid.");
  const { brainId, manifestId } = value as Record<string, unknown>;
  if (typeof brainId !== "string" || !ownedId.test(brainId) || typeof manifestId !== "string" || !ownedId.test(manifestId))
    throw new Error("Connected Mini crawl lease dataset identity is invalid.");
  return { brainId, manifestId };
}

function requireStoredLease(stored: StoredCrawlSourceLease, url: string, identity: string): void {
  if (
    !stored || stored.schemaVersion !== 1 || stored.url !== url ||
    !["text", "image", "audio", "video"].includes(stored.kind) ||
    !/^[a-f0-9]{64}$/u.test(stored.contentHash) ||
    typeof stored.file !== "string" || basename(stored.file) !== stored.file ||
    !stored.file.startsWith(`${identity}.`) ||
    typeof stored.contentType !== "string" || stored.contentType.length > 4_096 ||
    !Number.isSafeInteger(stored.bytes) || stored.bytes < 0
  ) throw new Error("Active crawl source lease contract is invalid.");
  if (Object.hasOwn(stored, "connectedMiniDataset")) checkedConnectedMiniDataset(stored.connectedMiniDataset);
}

/** Active source bytes are immutable until their neural/repository commit. */
export async function acquireCrawlSourceLease(input: {
  directory: string;
  url: string;
  kind: CrawlSourceLease["kind"];
  contentHash: string;
  contentType: string;
  extension: string;
  text?: string;
  sourcePath?: string;
  publication?: WebDateEvidence;
  fetchedAt?: string;
}): Promise<CrawlSourceLease> {
  const identity = createHash("sha256").update(input.url).digest("hex");
  const metadataPath = join(input.directory, `${identity}.lease.json`);
  await mkdir(input.directory, { recursive: true });
  let stored: StoredCrawlSourceLease;
  try {
    const metadataInfo = await lstat(metadataPath);
    if (!metadataInfo.isFile() || metadataInfo.size > metadataLimit) {
      throw new Error("Active crawl source lease metadata is not a safe bounded file.");
    }
    stored = JSON.parse(await readFile(metadataPath, "utf8"));
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    if (!/^[a-f0-9]{64}$/u.test(input.contentHash) || !/^\.[a-z0-9]{1,12}$/u.test(input.extension)) {
      throw new Error("Crawl source lease identity is invalid.");
    }
    const file = `${identity}${input.extension}`;
    const path = join(input.directory, file);
    try {
      await lstat(path);
    } catch (missing) {
      if ((missing as NodeJS.ErrnoException).code !== "ENOENT") throw missing;
      if (input.text !== undefined) {
        await writeFile(path, input.text, { encoding: "utf8", flag: "wx", mode: 0o600 });
      } else if (input.sourcePath) {
        // Both paths are brain-owned spools on the same filesystem. Moving
        // keeps the native source snapshot without doubling disk consumption.
        await rename(input.sourcePath, path);
      } else {
        throw new Error("Crawl source lease requires staged input bytes.");
      }
    }
    const sourceInfo = await lstat(path);
    if (!sourceInfo.isFile() || (await hashFile(path)) !== input.contentHash) {
      throw new Error("Crawl source lease bytes do not match their committed identity.");
    }
    stored = {
      schemaVersion: 1, url: input.url, kind: input.kind,
      contentHash: input.contentHash, contentType: input.contentType,
      file, bytes: sourceInfo.size,
      ...(input.publication ? { publication: input.publication } : {}),
      ...(input.fetchedAt ? { fetchedAt: input.fetchedAt } : {}),
    };
    const temporary = `${metadataPath}.tmp-${randomUUID()}`;
    await writeFile(temporary, `${JSON.stringify(stored)}\n`, { encoding: "utf8", flag: "wx", mode: 0o600 });
    await rename(temporary, metadataPath);
  }
  requireStoredLease(stored, input.url, identity);
  const path = join(input.directory, stored.file);
  const sourceInfo = await lstat(path);
  if (!sourceInfo.isFile() || sourceInfo.size !== stored.bytes || (await hashFile(path)) !== stored.contentHash) {
    throw new Error("Active crawl source lease changed before deterministic resume.");
  }
  return { ...stored, path, metadataPath };
}

function requireCurrentFile(path: string, expected: BigIntStats, handle?: FileHandle): void {
  const matches = (actual: BigIntStats) => actual.isFile() && actual.nlink === 1n && actual.dev === expected.dev &&
    actual.ino === expected.ino && actual.size === expected.size && actual.ctimeNs === expected.ctimeNs && actual.mtimeNs === expected.mtimeNs;
  if (!matches(lstatSync(path, { bigint: true })) || realpathSync(path) !== path ||
      handle !== undefined && !matches(fstatSync(handle.fd, { bigint: true })))
    throw new Error("Connected Mini crawl lease changed while verifying its owned files.");
}

async function openCurrentFile(path: string): Promise<{ handle: FileHandle; stamp: BigIntStats }> {
  const stamp = await lstat(path, { bigint: true });
  requireCurrentFile(path, stamp);
  const handle = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
  try { requireCurrentFile(path, stamp, handle); return { handle, stamp }; }
  catch (error) { await handle.close(); throw error; }
}

async function syncBindingDirectory(path: string): Promise<void> {
  if (process.platform === "win32") return; // Windows has no portable directory fsync.
  const directory = await open(path, "r");
  try { await directory.sync(); } finally { await directory.close(); }
}

/** Bind once under the original per-brain writer; the dataset is verified by its caller. */
export async function bindConnectedMiniCrawlDataset(lease: CrawlSourceLease, brainId: string, manifestId: string): Promise<CrawlSourceLease> {
  const binding = checkedConnectedMiniDataset({ brainId, manifestId });
  const { url, path, metadataPath, file, bytes, contentHash } = lease;
  if (typeof url !== "string" || !url || url.includes("\0") || typeof file !== "string" ||
      !Number.isSafeInteger(bytes) || bytes < 0 || typeof metadataPath !== "string" || typeof path !== "string" ||
      !isAbsolute(metadataPath) || !isAbsolute(path))
    throw new Error("Connected Mini crawl lease has no exact original file identity.");
  const identity = createHash("sha256").update(url).digest("hex"), directory = dirname(metadataPath);
  if (metadataPath !== join(directory, `${identity}.lease.json`) || path !== join(directory, file) ||
      !file.startsWith(identity) || !/^\.[a-z0-9]{1,12}$/u.test(file.slice(identity.length)))
    throw new Error("Connected Mini crawl binding cannot borrow another URL or source file.");
  const { handle: metadata, stamp } = await openCurrentFile(metadataPath);
  let stored: StoredCrawlSourceLease;
  try {
    if (stamp.size < 2n || stamp.size > BigInt(metadataLimit)) throw new Error("Connected Mini crawl lease metadata is not bounded.");
    const buffer = Buffer.alloc(Number(stamp.size));
    for (let offset = 0; offset < buffer.length;) {
      const { bytesRead } = await metadata.read(buffer, offset, buffer.length - offset, offset);
      if (!bytesRead) throw new Error("Connected Mini crawl lease metadata ended before its exact extent.");
      offset += bytesRead;
    }
    requireCurrentFile(metadataPath, stamp, metadata);
    stored = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(buffer));
    requireStoredLease(stored, url, identity);
  } finally { await metadata.close(); }
  const pinnedFields = ["schemaVersion", "url", "kind", "contentHash", "contentType", "file", "bytes", "fetchedAt"] as const;
  const durablePublication = lease.publication === undefined ? undefined : JSON.parse(JSON.stringify(lease.publication));
  if (pinnedFields.some(key => stored[key] !== lease[key]) || !isDeepStrictEqual(stored.publication, durablePublication) ||
      lease.connectedMiniDataset !== undefined && !isDeepStrictEqual(lease.connectedMiniDataset, stored.connectedMiniDataset) ||
      stored.connectedMiniDataset !== undefined && !isDeepStrictEqual(stored.connectedMiniDataset, binding))
    throw new Error("Connected Mini crawl lease data or its existing dataset binding conflicts with this request.");
  const { handle: source, stamp: sourceStamp } = await openCurrentFile(path);
  try {
    if (sourceStamp.size !== BigInt(bytes)) throw new Error("Connected Mini crawl lease lost its exact source extent.");
    const checksum = createHash("sha256");
    if (bytes) for await (const chunk of source.createReadStream({ autoClose: false, start: 0, end: bytes - 1, highWaterMark: 64 * 1024 })) checksum.update(chunk);
    if (checksum.digest("hex") !== contentHash) throw new Error("Connected Mini crawl lease source changed before dataset binding.");
    requireCurrentFile(path, sourceStamp, source);
    requireCurrentFile(metadataPath, stamp);
    if (stored.connectedMiniDataset !== undefined) {
      await syncBindingDirectory(directory);
      requireCurrentFile(metadataPath, stamp); requireCurrentFile(path, sourceStamp, source);
      return { ...stored, path, metadataPath };
    }
    const next = { ...stored, connectedMiniDataset: binding }, wire = `${JSON.stringify(next)}\n`;
    if (Buffer.byteLength(wire) > metadataLimit) throw new Error("Connected Mini crawl binding exceeds its bounded metadata extent.");
    const temporary = `${metadataPath}.tmp-${randomUUID()}`;
    const writer = await open(temporary, "wx", 0o600);
    let owned: BigIntStats | undefined;
    let published = false;
    try {
      let prepared: BigIntStats;
      try {
        owned = await writer.stat({ bigint: true });
        await writer.writeFile(wire, "utf8"); await writer.sync();
        prepared = await writer.stat({ bigint: true });
        requireCurrentFile(temporary, prepared, writer);
      } finally { await writer.close(); }
      // No yield between checking the originals and the same-directory CAS.
      requireCurrentFile(temporary, prepared);
      requireCurrentFile(path, sourceStamp, source);
      requireCurrentFile(metadataPath, stamp);
      renameSync(temporary, metadataPath); published = true;
      const selected = lstatSync(metadataPath, { bigint: true });
      if (selected.dev !== prepared.dev || selected.ino !== prepared.ino || selected.size !== prepared.size)
        throw new Error("Connected Mini crawl binding did not select its exact durable metadata.");
      await syncBindingDirectory(directory);
      requireCurrentFile(metadataPath, selected); requireCurrentFile(path, sourceStamp, source);
    } finally {
      if (!published && owned) {
        const current = lstatSync(temporary, { bigint: true, throwIfNoEntry: false });
        if (current?.isFile() && current.nlink === 1n && current.dev === owned.dev && current.ino === owned.ino)
          await rm(temporary, { force: true });
      }
    }
    return { ...next, path, metadataPath };
  } finally { await source.close(); }
}

export async function releaseCrawlSourceLease(lease: CrawlSourceLease): Promise<void> {
  await rm(lease.metadataPath, { force: true });
  await rm(lease.path, { force: true });
}
