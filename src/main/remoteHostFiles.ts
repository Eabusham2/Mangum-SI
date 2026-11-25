import { createHash, randomUUID } from "node:crypto";
import { constants } from "node:fs";
import { chmod, lstat, mkdir, open, realpath, rename, rm } from "node:fs/promises";
import { basename, dirname, join, relative, resolve, sep } from "node:path";
import type { IncomingMessage, ServerResponse } from "node:http";
import { requireDiskWrite } from "./diskSpace";

export interface RemoteHostFileReceipt {
  uploadId: string; path: string; name: string; bytes: number; sha256: string; kind: "file" | "directory";
}
interface StoredFile extends RemoteHostFileReceipt { clientId: string; finalized: boolean; dev?: number; ino?: number; modifiedMs?: number; }
interface Group { clientId: string; rootName: string; file: StoredFile; pending: Set<string>; files: Map<string, StoredFile>; finalized: boolean; }
export interface RemoteHostDownload { downloadId: string; path: string; name: string; bytes: number; sha256: string; clientId: string; dialogId: string; requestId: string; dev: number; ino: number; modifiedMs: number; }
export class RemoteHostFileError extends Error { constructor(readonly status: number, message: string) { super(message); } }
export function remoteHostIdentity(value: unknown): string {
  if (typeof value !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/.test(value)) throw new RemoteHostFileError(400, "Invalid remote request identity.");
  return value;
}
export function remoteHostFilename(value: unknown): string {
  if (typeof value !== "string" || !value.trim() || value.length > 240 || value === "." || value === ".." ||
      /[\\/<>:"|?*\u0000-\u001f\u007f]/u.test(value) || /[. ]$/.test(value) || basename(value) !== value ||
      Buffer.from(value).toString("utf8") !== value) throw new RemoteHostFileError(400, "Choose a plain file or folder name without paths.");
  return value;
}
function childPath(value: unknown): string[] {
  if (typeof value !== "string" || value.length > 4096) throw new RemoteHostFileError(400, "Invalid relative upload path.");
  const segments = value.split("/"); if (!segments.length || segments.length > 64) throw new RemoteHostFileError(400, "Upload path is too deep.");
  return segments.map(remoteHostFilename);
}
async function ownedDirectory(path: string): Promise<void> {
  await mkdir(path, { recursive: true, mode: 0o700 });
  const info = await lstat(path); if (!info.isDirectory() || info.isSymbolicLink()) throw new RemoteHostFileError(400, "Transfer storage is not an owned directory.");
  if (process.platform !== "win32") await chmod(path, 0o700);
}
function receipt(file: StoredFile): RemoteHostFileReceipt { const { uploadId, path, name, bytes, sha256, kind } = file; return { uploadId, path, name, bytes, sha256, kind }; }
async function writeBlock(response: ServerResponse, bytes: Uint8Array): Promise<void> {
  if (response.destroyed || response.writableEnded) throw new Error("Download receiver closed.");
  if (!response.write(bytes)) await new Promise<void>((resolve, reject) => {
    const cleanup = (): void => { response.off("drain", drain); response.off("close", closed); response.off("error", failed); };
    const drain = (): void => { cleanup(); resolve(); }, closed = (): void => { cleanup(); reject(new Error("Download receiver closed.")); }, failed = (error: Error): void => { cleanup(); reject(error); };
    response.once("drain", drain); response.once("close", closed); response.once("error", failed);
  });
}

/** Completed uploads are persistent server inputs, not temporary files deleted while learning may still reference them. */
export class RemoteHostFiles {
  private readonly files = new Map<string, StoredFile>();
  private readonly groups = new Map<string, Group>();
  private readonly downloads = new Map<string, RemoteHostDownload>();
  private readonly active = new Set<Promise<unknown>>();
  constructor(readonly root: string, private readonly options: { maxUploadBytes: number; maxTransfers: number; checkDisk?(path: string, bytes: number): Promise<void> }) {}
  private async disk(bytes: number): Promise<void> {
    if (this.options.checkDisk) await this.options.checkDisk(this.root, bytes);
    else await requireDiskWrite(this.root, { operationWriteBytes: bytes });
  }
  private capacity(): void { if (this.files.size + this.downloads.size >= this.options.maxTransfers) throw new RemoteHostFileError(429, "The bounded transfer catalog is full; reconnect after its current work finishes."); }
  async prepare(): Promise<void> { await ownedDirectory(this.root); }
  upload(request: IncomingMessage, query: URLSearchParams): Promise<RemoteHostFileReceipt> {
    const run = this.receive(request, query); this.active.add(run); void run.catch(() => undefined).finally(() => this.active.delete(run)); return run;
  }
  private async receive(request: IncomingMessage, query: URLSearchParams): Promise<RemoteHostFileReceipt> {
    request.setTimeout(5 * 60_000, () => request.destroy(new Error("Remote upload went idle.")));
    this.capacity(); const clientId = remoteHostIdentity(query.get("clientId")), name = remoteHostFilename(query.get("name"));
    const declared = Number(request.headers["content-length"]);
    if (!Number.isSafeInteger(declared) || declared < 0 || declared > this.options.maxUploadBytes) throw new RemoteHostFileError(413, "Upload requires a bounded Content-Length within the host transfer limit.");
    await this.disk(Math.min(declared, 1024 * 1024) + 65536);
    const groupId = query.get("groupId"), rootName = query.get("rootName"), relativePath = query.get("relativePath"), kind = query.get("kind");
    if (kind === "directory") {
      if (!groupId || rootName !== name || declared !== 0 || relativePath !== null) throw new RemoteHostFileError(400, "Folder upload needs one empty, named root declaration.");
      const key = `${clientId}/${remoteHostIdentity(groupId)}`;
      if (this.groups.has(key)) throw new RemoteHostFileError(409, "Folder upload identity already exists; it was not recreated.");
      const uploadId = randomUUID(), path = join(this.root, `upload-${uploadId}`); await ownedDirectory(path);
      const file: StoredFile = { clientId, uploadId, path, name, bytes: 0, sha256: createHash("sha256").update("").digest("hex"), kind: "directory", finalized: false };
      this.files.set(uploadId, file); this.groups.set(key, { clientId, rootName: name, file, pending: new Set(), files: new Map(), finalized: false });
      return receipt(file);
    }
    if (kind !== null && kind !== "file") throw new RemoteHostFileError(400, "Unsupported upload kind.");
    let group: Group | undefined, parts: string[] | undefined;
    if (groupId !== null) {
      group = this.groups.get(`${clientId}/${remoteHostIdentity(groupId)}`);
      if (!group || group.rootName !== rootName || group.finalized) throw new RemoteHostFileError(409, "Folder upload is missing, finalized, or belongs to another client.");
      parts = childPath(relativePath); if (parts.at(-1) !== name || group.files.has(relativePath!) || group.pending.has(relativePath!)) throw new RemoteHostFileError(409, "Duplicate or mismatched relative file upload.");
      group.pending.add(relativePath!);
    } else if (relativePath !== null || rootName !== null) throw new RemoteHostFileError(400, "Relative files require their exact folder upload identity.");
    const uploadId = randomUUID(), ownedRoot = group?.file.path ?? join(this.root, `upload-${uploadId}`);
    let temporary: string | undefined;
    try {
      if (!group) await ownedDirectory(ownedRoot);
      let directory = ownedRoot;
      for (const segment of parts?.slice(0, -1) ?? []) { directory = join(directory, segment); await ownedDirectory(directory); }
      const path = join(directory, name);
      if (await lstat(path).catch((error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return undefined; throw error; })) throw new RemoteHostFileError(409, "An upload cannot overwrite an existing server input.");
      temporary = join(directory, `.upload-${uploadId}.part`);
      const file = await open(temporary, constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL | (constants.O_NOFOLLOW ?? 0), 0o600), hash = createHash("sha256");
      let bytes = 0;
      try {
        for await (const chunk of request) {
          const block = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk); bytes += block.length;
          if (bytes > declared || bytes > this.options.maxUploadBytes) throw new RemoteHostFileError(413, "Upload exceeds its declared or configured limit.");
          await this.disk(block.length + 65536); hash.update(block);
          for (let offset = 0; offset < block.length;) { const result = await file.write(block, offset, block.length - offset); if (result.bytesWritten < 1) throw new Error("Upload write did not advance."); offset += result.bytesWritten; }
        }
        if (bytes !== declared || request.aborted) throw new RemoteHostFileError(400, "Upload ended before its complete declared byte count.");
        await file.sync();
      } finally { await file.close(); }
      await rename(temporary, path); temporary = undefined;
      const info = await lstat(path), stored: StoredFile = { clientId, uploadId, path, name, bytes, sha256: hash.digest("hex"), kind: "file", finalized: true,
        dev: info.dev, ino: info.ino, modifiedMs: info.mtimeMs };
      this.files.set(uploadId, stored); group?.files.set(relativePath!, stored); return receipt(stored);
    } catch (error) {
      if (temporary) await rm(temporary, { force: true });
      if (!group) await rm(ownedRoot, { recursive: true, force: true });
      throw error;
    } finally { group?.pending.delete(relativePath!); }
  }
  completeFolder(value: { clientId: string; groupId: string; files: number; bytes: number }): RemoteHostFileReceipt {
    const group = this.groups.get(`${remoteHostIdentity(value.clientId)}/${remoteHostIdentity(value.groupId)}`);
    if (!group || group.finalized || group.pending.size || !Number.isSafeInteger(value.files) || !Number.isSafeInteger(value.bytes) || value.files < 0 || value.bytes < 0)
      throw new RemoteHostFileError(409, "Complete the exact folder upload only after every child file has finished.");
    const bytes = [...group.files.values()].reduce((total, file) => total + file.bytes, 0);
    if (group.files.size !== value.files || bytes !== value.bytes) throw new RemoteHostFileError(409, "Folder upload count or bytes do not match the completed server inputs.");
    const hash = createHash("sha256");
    for (const [path, file] of [...group.files.entries()].sort(([left], [right]) => left.localeCompare(right, "en"))) hash.update(`${JSON.stringify([path, file.bytes, file.sha256])}\n`);
    group.finalized = true; group.file.finalized = true; group.file.bytes = bytes; group.file.sha256 = hash.digest("hex"); return receipt(group.file);
  }
  async resolveUploads(clientId: string, ids: unknown): Promise<string[]> {
    if (!Array.isArray(ids) || ids.length > this.options.maxTransfers) throw new RemoteHostFileError(400, "Select owned upload identities, not server paths.");
    const result: string[] = [], seen = new Set<string>();
    for (const id of ids) {
      const file = this.files.get(remoteHostIdentity(id));
      if (!file || file.clientId !== clientId || !file.finalized || seen.has(file.uploadId)) throw new RemoteHostFileError(403, "The selected upload is unfinished or belongs to another client.");
      seen.add(file.uploadId); await this.verifyFile(file); result.push(file.path);
    }
    return result;
  }
  private async verifyFile(file: StoredFile): Promise<void> {
    const info = await lstat(file.path);
    if (info.isSymbolicLink() || (file.kind === "directory" ? !info.isDirectory() : !info.isFile() || info.nlink !== 1 || info.size !== file.bytes || info.dev !== file.dev || info.ino !== file.ino || info.mtimeMs !== file.modifiedMs))
      throw new RemoteHostFileError(409, "Owned server input changed after upload.");
    const canonicalRoot = await realpath(this.root), canonical = await realpath(file.path), child = relative(canonicalRoot, canonical);
    if (!child || child === ".." || child.startsWith(`..${sep}`) || resolve(canonicalRoot, child) !== canonical) throw new RemoteHostFileError(403, "Upload is outside the owned transfer root.");
  }
  async savePath(clientId: string, name: string): Promise<string> {
    remoteHostIdentity(clientId); remoteHostFilename(name); await this.disk(65536);
    const directory = join(this.root, `save-${randomUUID()}`); await ownedDirectory(directory); return join(directory, name);
  }
  async prepareDownload(value: { clientId: string; dialogId: string; requestId: string; path: string; name: string }): Promise<RemoteHostDownload | undefined> {
    this.capacity();
    const info = await lstat(value.path).catch((error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return undefined; throw error; }); if (!info) return;
    if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1 || !Number.isSafeInteger(info.size)) throw new RemoteHostFileError(400, "Export did not produce one owned regular file.");
    const canonicalRoot = await realpath(this.root), canonical = await realpath(value.path), child = relative(canonicalRoot, canonical);
    if (!child || child === ".." || child.startsWith(`..${sep}`)) throw new RemoteHostFileError(403, "Export is outside the owned transfer root.");
    const handle = await open(value.path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0)), hash = createHash("sha256");
    try { for await (const block of handle.createReadStream({ autoClose: false })) hash.update(block); } finally { await handle.close(); }
    const after = await lstat(value.path);
    if (after.dev !== info.dev || after.ino !== info.ino || after.mtimeMs !== info.mtimeMs || after.size !== info.size) throw new RemoteHostFileError(409, "Export changed while preparing its transfer.");
    const download: RemoteHostDownload = { ...value, downloadId: randomUUID(), bytes: info.size, sha256: hash.digest("hex"), dev: info.dev, ino: info.ino, modifiedMs: info.mtimeMs };
    this.downloads.set(download.downloadId, download); return download;
  }
  async download(id: string, clientId: string, response: ServerResponse): Promise<void> {
    const file = this.downloads.get(remoteHostIdentity(id)); if (!file || file.clientId !== remoteHostIdentity(clientId)) throw new RemoteHostFileError(404, "Download is unavailable for this client.");
    const info = await lstat(file.path); if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1 || info.size !== file.bytes || info.dev !== file.dev || info.ino !== file.ino || info.mtimeMs !== file.modifiedMs) throw new RemoteHostFileError(409, "Export changed after its transfer receipt.");
    response.writeHead(200, { "Content-Type": "application/octet-stream", "Content-Length": file.bytes, "X-Omni-Sha256": file.sha256, "Cache-Control": "no-store", "Content-Disposition": `attachment; filename*=UTF-8''${encodeURIComponent(file.name)}` });
    const handle = await open(file.path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
    try { const opened = await handle.stat(); if (opened.dev !== info.dev || opened.ino !== info.ino || opened.size !== info.size || opened.mtimeMs !== info.mtimeMs) throw new RemoteHostFileError(409, "Export changed before its download opened.");
      for await (const block of handle.createReadStream({ autoClose: false })) { if (response.destroyed) break; await writeBlock(response, block); } if (!response.destroyed) response.end(); }
    finally { await handle.close(); }
  }
  async settleUploads(): Promise<void> { await Promise.allSettled([...this.active]); }
}
