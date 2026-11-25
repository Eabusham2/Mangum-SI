import { constants, type BigIntStats } from "node:fs";
import { createHash, randomUUID } from "node:crypto";
import { chmod, lstat, mkdir, open, opendir, realpath, rename, rm, rmdir } from "node:fs/promises";
import { performance } from "node:perf_hooks";
import { basename, isAbsolute, join, relative, resolve, sep } from "node:path";
import { normalizeProfileAttachments, profileAttachmentIds, profileRecord, type UserProfileAttachment } from "../shared/userProfile";
import type { UserProfileResourceAdmission } from "./userProfileService";

const CHUNK = 64 * 1024; // Streaming window, never a material-size limit.
const missing = (error: unknown) => (error as NodeJS.ErrnoException).code === "ENOENT";
const changed = () => new Error("The selected personal material changed while it was being copied. Retry the attachment; your profile is unchanged.");
const exact = (value: number): number => {
  if (!Number.isSafeInteger(value) || value < 0) throw new Error("Personal material needs more addressable resource headroom.");
  return value;
};
const sum = (left: number, right: number) => exact(exact(left) + exact(right));
const identity = (value: BigIntStats) => [value.dev, value.ino, value.mode, value.nlink, value.size, value.mtimeNs, value.ctimeNs].map(String);
const same = (left: BigIntStats, right: BigIntStats) => identity(left).every((part, index) => part === identity(right)[index]);
const sameDirectory = (left: BigIntStats, right: BigIntStats) => left.dev === right.dev && left.ino === right.ino && right.isDirectory() && !right.isSymbolicLink();
const within = (root: string, path: string) => { const suffix = relative(root, path); return suffix === "" || !isAbsolute(suffix) && suffix !== ".." && !suffix.startsWith(`..${sep}`); };
const units = (value: unknown): number => {
  if (typeof value === "string") return sum(value.length, 4);
  if (Array.isArray(value)) return value.reduce((total: number, part) => sum(total, sum(units(part), 16)), 8);
  if (value && typeof value === "object") return Object.entries(value).reduce((total, [key, part]) => sum(total, sum(key.length + 8, units(part))), 8);
  return 32;
};
interface Observed { path: string; stamp: BigIntStats; parent?: Observed }
interface StoredFile { relativePath: string; name: string; storagePath: string; bytes: number; sha256: string; identity: string[] }
interface Manifest { format: "omni-user-profile-attachment"; version: 1; metadata: UserProfileAttachment; files: StoredFile[] }
export interface UserProfileAttachmentFile { attachmentId: string; relativePath: string; name: string; path: string; bytes: number; sha256: string }
interface SourceClaim { attachmentId: string; path: string; directory: string; stamp: BigIntStats }
export class UserProfileAttachmentError extends Error {
  constructor(readonly code: "empty", message: string) { super(message); this.name = "UserProfileAttachmentError"; }
}

/** Main-only immutable byte snapshots. No parsers, providers or learning run here.
 * Portable identity/containment checks reject links and ordinary replacement
 * races; this is not a native openat sandbox against a hostile local process.
 */
export class UserProfileAttachmentStore {
  private readonly root: string;
  private readonly leases = new WeakMap<readonly UserProfileAttachmentFile[], SourceClaim[]>();
  private readonly pendingClaims = new Set<SourceClaim>();
  constructor(private readonly directory: string, private readonly resources: UserProfileResourceAdmission = {},
    private readonly monotonicNow: () => number = () => performance.now()) {
    this.root = join(directory, "profile.privateassets");
  }
  private run<T>(work: () => Promise<T>): Promise<T> { return this.resources.run ? this.resources.run(work) : work(); }
  private async memory(bytes: number, purpose: string, retained = 0): Promise<void> {
    await this.resources.admitMemory?.(exact(bytes), purpose, exact(retained));
  }
  private async privateRoot(create: boolean): Promise<string | undefined> {
    if (create) await mkdir(this.directory, { recursive: true, mode: 0o700 });
    const parent = await lstat(this.directory, { bigint: true }).catch(error => { if (missing(error)) return undefined; throw error; });
    if (!parent) return undefined;
    if (!parent.isDirectory() || parent.isSymbolicLink()) throw new Error("The private profile folder is not an owned directory.");
    if (create) await mkdir(this.root, { mode: 0o700 }).catch(error => { if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error; });
    const info = await lstat(this.root, { bigint: true }).catch(error => { if (missing(error)) return undefined; throw error; });
    if (!info) return undefined;
    if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("The private profile material folder is not an owned directory.");
    if (create && process.platform !== "win32") { await chmod(this.directory, 0o700); await chmod(this.root, 0o700); }
    return realpath(this.root);
  }
  private async observed(root: string, item: Observed): Promise<void> {
    const current = await lstat(item.path, { bigint: true });
    if (current.isSymbolicLink() || !same(current, item.stamp) || await realpath(item.path) !== item.path || !within(root, item.path)) throw changed();
  }
  private async chain(root: string, item?: Observed): Promise<void> {
    for (let current = item; current; current = current.parent) await this.observed(root, current);
  }
  private async writeJson(path: string, value: unknown, retained = 0): Promise<void> {
    const count = units(value);
    await this.memory(sum(retained, sum(exact(count * 14), CHUNK)), "encode private profile material metadata", retained);
    const contents = JSON.stringify(value), bytes = Buffer.byteLength(contents);
    await this.resources.checkWrite?.(sum(bytes, 4096));
    const handle = await open(path, constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL | (constants.O_NOFOLLOW ?? 0), 0o600);
    try { await handle.writeFile(contents, "utf8"); await handle.sync(); } finally { await handle.close(); }
  }
  private async json(path: string): Promise<unknown> {
    const info = await lstat(path, { bigint: true });
    if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1n) throw new Error("Private profile material metadata is not an owned file.");
    const bytes = exact(Number(info.size));
    if (BigInt(bytes) !== info.size) throw new Error("Private profile metadata cannot be measured safely.");
    await this.memory(sum(exact(bytes * 32), CHUNK), "read private profile material metadata");
    const file = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (constants.O_NONBLOCK ?? 0));
    try {
      if (!same(await file.stat({ bigint: true }), info)) throw changed();
      const buffer = Buffer.allocUnsafe(bytes); let position = 0;
      while (position < bytes) {
        const part = await file.read(buffer, position, Math.min(CHUNK, bytes - position), position);
        if (!part.bytesRead) throw changed();
        position += part.bytesRead;
      }
      if (!same(await file.stat({ bigint: true }), info) || !same(await lstat(path, { bigint: true }), info)) throw changed();
      return JSON.parse(buffer.toString("utf8"));
    } finally { await file.close(); }
  }
  private async manifest(id: string): Promise<{ root: string; directory: string; value: Manifest }> {
    profileAttachmentIds([id]);
    const root = await this.privateRoot(false);
    if (!root) throw new Error("That personal attachment is no longer available.");
    const directory = join(root, id), info = await lstat(directory, { bigint: true });
    if (!info.isDirectory() || info.isSymbolicLink() || await realpath(directory) !== directory) throw new Error("That personal attachment is not an owned snapshot.");
    const row = profileRecord(await this.json(join(directory, "manifest.json")), ["format", "version", "metadata", "files"], "Private attachment");
    if (row.format !== "omni-user-profile-attachment" || row.version !== 1 || !Array.isArray(row.files)) throw new Error("The private attachment format is invalid.");
    const metadata = normalizeProfileAttachments([row.metadata])[0]!;
    if (metadata.id !== id) throw new Error("The private attachment has another owner.");
    const names = new Set<string>(); let bytes = 0;
    const files = row.files.map((raw, index) => {
      const file = profileRecord(raw, ["relativePath", "name", "storagePath", "bytes", "sha256", "identity"], "Private attachment file");
      if (typeof file.name !== "string" || !file.name || basename(file.name) !== file.name || file.name === "." || file.name === ".."
          || typeof file.relativePath !== "string" || !file.relativePath || file.relativePath.includes("\0")
          || file.relativePath.startsWith("/") || file.relativePath.split("/").some(part => !part || part === "." || part === "..")
          || file.storagePath !== `data/${index}/${file.name}` || names.has(file.relativePath)
          || typeof file.bytes !== "number" || !Number.isSafeInteger(file.bytes) || file.bytes < 0
          || typeof file.sha256 !== "string" || !/^[a-f0-9]{64}$/.test(file.sha256)
          || !Array.isArray(file.identity) || file.identity.length !== 7 || file.identity.some(part => typeof part !== "string" || !/^\d+$/.test(part)))
        throw new Error("The private attachment file manifest is invalid.");
      names.add(file.relativePath); bytes = sum(bytes, file.bytes);
      return file as unknown as StoredFile;
    });
    if (files.length !== metadata.fileCount || bytes !== metadata.bytes) throw new Error("The private attachment totals do not match its files.");
    return { root, directory, value: { format: "omni-user-profile-attachment", version: 1, metadata, files } };
  }
  private async ownedFile(directory: string, file: StoredFile): Promise<string> {
    const path = join(directory, file.storagePath), parent = join(directory, "data", String(file.storagePath.split("/")[1]));
    for (const part of [directory, join(directory, "data"), parent]) {
      const info = await lstat(part);
      if (!info.isDirectory() || info.isSymbolicLink() || await realpath(part) !== part) throw new Error("A private attachment directory was redirected.");
    }
    const info = await lstat(path, { bigint: true });
    if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1n || !identity(info).every((part, index) => part === file.identity[index])
        || Number(info.size) !== file.bytes || await realpath(path) !== path || !within(directory, path))
      throw new Error("A private attachment file changed or was redirected.");
    return path;
  }
  stage(paths: string[], kind: "files" | "folders", options: { signal?: AbortSignal } = {}): Promise<{ attachments: UserProfileAttachment[]; skippedFileCount: number }> {
    return this.run(async () => {
      const check = () => options.signal?.throwIfAborted(); check();
      if (!Array.isArray(paths) || !["files", "folders"].includes(kind) || paths.some(path => typeof path !== "string" || !isAbsolute(path) || path.includes("\0")))
        throw new Error("Choose files or folders using the native picker.");
      let retained = paths.reduce((total, path) => sum(total, sum(path.length * 2, 1024)), 4096);
      await this.memory(sum(retained, CHUNK * 2), "stage selected personal material paths");
      check();
      const root = (await this.privateRoot(true))!, rootStamp = await lstat(root, { bigint: true });
      const attachments: UserProfileAttachment[] = [], created: { path: string; stamp: BigIntStats }[] = [];
      let skippedFileCount = 0;
      const retain = async (amount: number, purpose: string) => {
        check();
        await this.memory(sum(retained, amount), purpose, retained); retained = sum(retained, amount);
        check();
      };
      const cleanup = async () => {
        for (const entry of created.reverse()) {
          if (!sameDirectory(rootStamp, await lstat(root, { bigint: true }))) throw new Error("Private material cleanup lost its original directory owner.");
          const current = await lstat(entry.path, { bigint: true }).catch(error => { if (missing(error)) return undefined; throw error; });
          if (current && sameDirectory(entry.stamp, current)) await rm(entry.path, { recursive: true });
        }
      };
      try {
        for (const selected of paths) {
          check();
          const sourceInfo = await lstat(selected, { bigint: true });
          check();
          if (sourceInfo.isSymbolicLink() || !sourceInfo.isFile() && !sourceInfo.isDirectory()) { skippedFileCount++; continue; }
          if (kind === "files" && !sourceInfo.isFile() || kind === "folders" && !sourceInfo.isDirectory()) throw new Error("The picker selection changed kind before attachment.");
          const source = await realpath(resolve(selected));
          if (!same(sourceInfo, await lstat(source, { bigint: true }))) throw changed();
          if (sourceInfo.isDirectory() && within(root, source)) throw new Error("The app's private attachment storage cannot be attached to itself.");
          const id = randomUUID(), stage = join(root, `.stage-${id}`), destination = join(root, id);
          await this.resources.checkWrite?.(8192);
          check();
          await mkdir(stage, { mode: 0o700 });
          const tracked = { path: stage, stamp: await lstat(stage, { bigint: true }) }; created.push(tracked);
          await mkdir(join(stage, "data"), { mode: 0o700 });
          const files: StoredFile[] = [], observed: Observed[] = [];
          let totalBytes = 0;
          const copy = async (record: Observed, relativePath: string, sourceRoot: string) => {
            check();
            await this.chain(sourceRoot, record.parent); await this.observed(sourceRoot, record);
            check();
            const size = exact(Number(record.stamp.size));
            if (BigInt(size) !== record.stamp.size) throw new Error("The selected material size cannot be measured safely.");
            await this.memory(sum(retained, CHUNK * 2), "stream personal material bytes", retained);
            await this.resources.checkWrite?.(sum(size, 8192));
            check();
            const input = await open(record.path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (constants.O_NONBLOCK ?? 0));
            let output: Awaited<ReturnType<typeof open>> | undefined;
            try {
              check();
              if (!same(await input.stat({ bigint: true }), record.stamp)) throw changed();
              await this.chain(sourceRoot, record.parent); await this.observed(sourceRoot, record);
              const name = basename(record.path), storagePath = `data/${files.length}/${name}`, outputPath = join(stage, storagePath);
              await mkdir(join(stage, "data", String(files.length)), { mode: 0o700 });
              output = await open(outputPath, constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL | (constants.O_NOFOLLOW ?? 0), 0o600);
              const buffer = Buffer.allocUnsafe(CHUNK), hash = createHash("sha256"); let offset = 0, lastResourceCheck = -Infinity;
              while (offset < size) {
                check();
                const now = this.monotonicNow();
                if (!Number.isFinite(now)) throw new Error("Personal material resource timing is unavailable.");
                if (lastResourceCheck === -Infinity || now - lastResourceCheck >= 100) {
                  // Same bounded buffer/retained set: refresh live headroom,
                  // not OS-family measurements for every 64 KiB syscall.
                  await this.memory(sum(retained, CHUNK * 2), "continue streaming personal material", retained);
                  check();
                  await this.resources.checkWrite?.(sum(size - offset, 8192));
                  check(); lastResourceCheck = now;
                }
                const { bytesRead } = await input.read(buffer, 0, Math.min(CHUNK, size - offset), offset);
                check();
                if (!bytesRead) throw changed();
                let written = 0;
                while (written < bytesRead) {
                  check();
                  const part = await output.write(buffer, written, bytesRead - written, offset + written);
                  if (!part.bytesWritten) throw new Error("Private material copy made no progress.");
                  written += part.bytesWritten;
                }
                hash.update(buffer.subarray(0, bytesRead)); offset += bytesRead;
              }
              if (!same(await input.stat({ bigint: true }), record.stamp)) throw changed();
              check();
              await this.chain(sourceRoot, record.parent); await this.observed(sourceRoot, record);
              await output.sync();
              // Windows can finalize write timestamps on the last handle's
              // close. Seal the closed file, not the still-open writer stamp.
              await output.close(); output = undefined;
              const sealed = await lstat(outputPath, { bigint: true });
              if (!sealed.isFile() || sealed.isSymbolicLink() || sealed.nlink !== 1n || Number(sealed.size) !== size) throw changed();
              const file: StoredFile = { relativePath, name, storagePath, bytes: size, sha256: hash.digest("hex"), identity: identity(sealed) };
              await retain(sum(units(file) * 2, record.path.length * 2 + 1024), "retain private material file manifest");
              files.push(file); observed.push(record); totalBytes = sum(totalBytes, size);
            } finally { await output?.close(); await input.close(); }
          };
          if (sourceInfo.isFile()) await copy({ path: source, stamp: sourceInfo }, basename(source), source);
          else {
            const stack: Observed[] = [{ path: source, stamp: sourceInfo }];
            while (stack.length) {
              check();
              const directory = stack.pop()!;
              await this.chain(source, directory);
              const stream = await opendir(directory.path);
              try {
                for await (const entry of stream) {
                  check();
                  if (entry.name === "." || entry.name === ".." || basename(entry.name) !== entry.name) throw changed();
                  await this.chain(source, directory);
                  const path = join(directory.path, entry.name), info = await lstat(path, { bigint: true });
                  if (path === root || info.isSymbolicLink() || !info.isFile() && !info.isDirectory()) { skippedFileCount++; continue; }
                  const record: Observed = { path, stamp: info, parent: directory };
                  if (info.isDirectory()) { await retain(path.length * 2 + 1024, "retain personal folder traversal"); stack.push(record); }
                  else await copy(record, relative(source, path).split(sep).join("/"), source);
                }
              } finally { await stream.close().catch(error => { if ((error as NodeJS.ErrnoException).code !== "ERR_DIR_CLOSED") throw error; }); }
              await this.chain(source, directory); observed.push(directory);
            }
          }
          for (const item of observed) { check(); await this.observed(source, item); }
          if (!files.length && sourceInfo.isDirectory()) throw new UserProfileAttachmentError("empty", "This folder has no regular files to attach. Nothing was saved or learned.");
          const metadata: UserProfileAttachment = { id, name: basename(source) || "Folder", kind: sourceInfo.isFile() ? "file" : "folder", fileCount: files.length, bytes: totalBytes };
          await retain(units(metadata) * 2 + 1024, "retain staged personal material metadata");
          await this.writeJson(join(stage, "manifest.json"), { format: "omni-user-profile-attachment", version: 1, metadata, files }, retained);
          check();
          if (!sameDirectory(rootStamp, await lstat(root, { bigint: true })) || await realpath(root) !== root) throw changed();
          for (const item of observed) { check(); await this.observed(source, item); }
          check();
          // mkdir is the no-overwrite reservation. Even an unexpected UUID
          // collision cannot replace another saved/staged attachment group.
          await this.resources.checkWrite?.(4096); check();
          await mkdir(destination, { mode: 0o700 });
          const reservation = { path: destination, stamp: await lstat(destination, { bigint: true }) };
          created.push(reservation);
          check();
          if (!sameDirectory(reservation.stamp, await lstat(destination, { bigint: true }))) throw changed();
          await rename(join(stage, "data"), join(destination, "data"));
          check();
          // Manifest-last is the visible commit, portable to Windows where
          // renaming a directory over an existing reservation can fail.
          await rename(join(stage, "manifest.json"), join(destination, "manifest.json"));
          await rmdir(stage);
          attachments.push(metadata);
        }
        await this.memory(sum(retained, units(attachments) * 4 + 4096), "return staged personal material metadata", retained);
        check();
        return { attachments: structuredClone(attachments), skippedFileCount };
      } catch (error) { await cleanup(); throw error; }
    });
  }
  describe(ids: string[]): Promise<UserProfileAttachment[]> {
    return this.run(async () => {
      profileAttachmentIds(ids);
      const result: UserProfileAttachment[] = [];
      for (const id of ids) {
        const entry = await this.manifest(id);
        for (const file of entry.value.files) await this.ownedFile(entry.directory, file);
        await this.memory(units(result) * 4 + units(entry.value.metadata) * 4 + 4096, "return private material descriptions");
        result.push({ ...entry.value.metadata });
      }
      return result;
    });
  }
  files(ids: string[]): Promise<UserProfileAttachmentFile[]> {
    return this.run(async () => {
      profileAttachmentIds(ids);
      const result: UserProfileAttachmentFile[] = [], claims: SourceClaim[] = [];
      try { for (const id of ids) {
        const entry = await this.manifest(id), token = randomUUID(), claim = join(entry.directory, `.claim-${token}.json`);
        await this.writeJson(claim, { format: "omni-profile-material-source-claim", attachmentId: id, token, pid: process.pid });
        claims.push({ attachmentId: id, path: claim, directory: entry.directory, stamp: await lstat(claim, { bigint: true }) });
        for (const file of entry.value.files) {
          const path = await this.ownedFile(entry.directory, file);
          await this.memory(units(result) * 2 + CHUNK * 2 + 4096, "verify private material source bytes");
          const handle = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (constants.O_NONBLOCK ?? 0));
          try {
            const hash = createHash("sha256"), buffer = Buffer.allocUnsafe(CHUNK); let offset = 0;
            if (!identity(await handle.stat({ bigint: true })).every((part, index) => part === file.identity[index])) throw changed();
            while (offset < file.bytes) {
              const part = await handle.read(buffer, 0, Math.min(CHUNK, file.bytes - offset), offset);
              if (!part.bytesRead) throw changed();
              hash.update(buffer.subarray(0, part.bytesRead)); offset += part.bytesRead;
            }
            await this.ownedFile(entry.directory, file);
            if (!identity(await handle.stat({ bigint: true })).every((part, index) => part === file.identity[index]) || hash.digest("hex") !== file.sha256) throw changed();
          } finally { await handle.close(); }
          await this.memory(units(result) * 4 + path.length * 4 + units(file) * 4 + 4096, "retain Main personal material source records");
          result.push({ attachmentId: id, relativePath: file.relativePath, name: file.name, path, bytes: file.bytes, sha256: file.sha256 });
        }
      }
      this.leases.set(result, claims);
      return result;
      } catch (error) {
        for (const claim of claims) this.pendingClaims.add(claim);
        await this.releasePendingClaims().catch(() => undefined);
        throw error;
      }
    });
  }
  private async releasePendingClaims(): Promise<void> {
    for (const claim of this.pendingClaims) {
      const info = await lstat(claim.path, { bigint: true }).catch(error => { if (missing(error)) return undefined; throw error; });
      if (info) {
        if (info.isSymbolicLink() || !same(info, claim.stamp) || await realpath(claim.directory) !== claim.directory)
          throw new Error("The original private material source claim changed before release.");
        await rm(claim.path);
      }
      this.pendingClaims.delete(claim);
    }
  }
  releaseFiles(files: readonly UserProfileAttachmentFile[]): Promise<string[]> {
    return this.run(async () => {
      const claims = this.leases.get(files);
      if (!claims) return [];
      for (const claim of claims) this.pendingClaims.add(claim);
      await this.releasePendingClaims();
      this.leases.delete(files);
      return [...new Set(claims.map(claim => claim.attachmentId))];
    });
  }
  discard(ids: string[], protectedIds: string[] = []): Promise<string[]> {
    return this.run(async () => {
      await this.releasePendingClaims();
      profileAttachmentIds(ids); const protectedSet = new Set(profileAttachmentIds(protectedIds));
      const removed: string[] = [];
      for (const id of ids) {
        if (protectedSet.has(id)) continue;
        let entry: Awaited<ReturnType<UserProfileAttachmentStore["manifest"]>>;
        try { entry = await this.manifest(id); } catch (error) { if (missing(error)) { removed.push(id); continue; } throw error; }
        let claimed = false;
        for await (const item of await opendir(entry.directory)) {
          if (item.name === ".claimed") { claimed = true; break; }
          if (!item.name.startsWith(".claim-")) continue;
          const path = join(entry.directory, item.name), stamp = await lstat(path, { bigint: true });
          const claim = profileRecord(await this.json(path), ["format", "attachmentId", "token", "pid"], "Private material claim");
          if (claim.format !== "omni-profile-material-source-claim" || claim.attachmentId !== id
              || typeof claim.token !== "string" || `.claim-${claim.token}.json` !== item.name
              || typeof claim.pid !== "number" || !Number.isSafeInteger(claim.pid) || claim.pid < 1) throw new Error("The private material claim is invalid.");
          let alive = true;
          try { process.kill(claim.pid, 0); } catch (error) { if ((error as NodeJS.ErrnoException).code === "ESRCH") alive = false; }
          if (alive) { claimed = true; break; }
          // A dead Main cannot still be copying these originals; Build
          // material uses independent copies before release/engine handoff.
          this.pendingClaims.add({ attachmentId: id, path, stamp, directory: entry.directory });
          await this.releasePendingClaims();
        }
        if (claimed) continue;
        for (const file of entry.value.files) await this.ownedFile(entry.directory, file);
        await rm(entry.directory, { recursive: true });
        removed.push(id);
      }
      return removed;
    });
  }
}
