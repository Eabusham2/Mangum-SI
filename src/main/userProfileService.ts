import { constants } from "node:fs";
import { randomUUID } from "node:crypto";
import { chmod, lstat, mkdir, open, rename, rm } from "node:fs/promises";
import { join } from "node:path";
import { localProfileDate, normalizeProfileAttachments, normalizeUserProfile, profileAttachmentIds, profileRecord, profileRevision, USER_PROFILE_FIELDS,
  type UserProfileSnapshot, type UserProfileToolResult } from "../shared/userProfile";
import type { UserProfileAttachmentFile, UserProfileAttachmentStore } from "./userProfileAttachments";

/** Production supplies the existing RCC/heap and free-disk admission checks.
 * Byte forecasts describe the prospective operation working set, not a text
 * allowance. Refusal must happen before allocating or committing that work.
 */
export interface UserProfileResourceAdmission {
  admitMemory?(prospectivePeakBytes: number, purpose: string, retainedBytes?: number): Promise<void>;
  checkWrite?(bytes: number): Promise<void>;
  run?<T>(work: () => Promise<T>): Promise<T>;
}
const READ_CHUNK_BYTES = 64 * 1024; // I/O window only, never a content limit.
const absent = (error: unknown) => (error as NodeJS.ErrnoException).code === "ENOENT";
const fieldUnits = (fields: UserProfileSnapshot["fields"]) => USER_PROFILE_FIELDS.reduce((sum, key) => sum + (fields[key]?.length ?? 0), 0);
const sameSnapshot = (left: UserProfileSnapshot, right: UserProfileSnapshot) => left.revision === right.revision
  && left.updatedAt === right.updatedAt && USER_PROFILE_FIELDS.every(key => left.fields[key] === right.fields[key])
  && JSON.stringify(left.attachments ?? []) === JSON.stringify(right.attachments ?? []);
const attachmentUnits = (value: UserProfileSnapshot["attachments"]) => (value ?? []).reduce((total, item) => total + item.id.length + item.name.length + 128, 0);
/** Installation-local only. No repository, provider, scanner or neural dependency. */
export class UserProfileService {
  private queue: Promise<unknown> = Promise.resolve();
  private readonly path: string;
  private readonly pendingCleanup = new Set<string>();
  constructor(private readonly directory: string, private readonly now = () => new Date(),
    private readonly resources: UserProfileResourceAdmission = {}, private readonly attachments?: UserProfileAttachmentStore) {
    this.path = join(directory, "profile.json");
  }
  private async directoryExists(create: boolean): Promise<boolean> {
    if (create) await mkdir(this.directory, { recursive: true, mode: 0o700 });
    const info = await lstat(this.directory).catch(error => { if (absent(error)) return undefined; throw error; });
    if (!info) return false;
    if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("The local profile directory is not a real private directory.");
    if (create && process.platform !== "win32") await chmod(this.directory, 0o700);
    return true;
  }
  private run<T>(work: () => Promise<T>): Promise<T> {
    return this.resources.run ? this.resources.run(work) : work();
  }
  private async describeAttachments(ids: string[]) {
    if (!this.attachments) throw new Error("Private profile material storage is unavailable. Your profile is unchanged.");
    try { return await this.attachments.describe(ids); }
    catch { throw new Error("Your saved personal material is missing, changed or cannot be checked with current RAM/storage. Your draft and profile are unchanged."); }
  }
  get(): Promise<UserProfileSnapshot> { return this.run(async () => {
    const snapshot = await this.read(), ids = (snapshot.attachments ?? []).map(item => item.id);
    if (ids.length && JSON.stringify(await this.describeAttachments(ids)) !== JSON.stringify(snapshot.attachments))
      throw new Error("Your saved personal material is missing or changed. Your profile has not been modified.");
    await this.cleanup(snapshot); return snapshot;
  }); }
  private serialized<T>(work: () => Promise<T>): Promise<T> {
    const operation = this.queue.then(() => this.run(work));
    this.queue = operation.catch(() => undefined);
    return operation;
  }
  private async cleanup(snapshot: UserProfileSnapshot): Promise<void> {
    if (!this.attachments || !this.pendingCleanup.size) return;
    try {
      const removed = await this.attachments.discard([...this.pendingCleanup], (snapshot.attachments ?? []).map(item => item.id));
      for (const id of removed) this.pendingCleanup.delete(id);
    } catch { /* Saved references already committed. Retain cleanup for retry; never report that successful Save failed. */ }
  }
  /** Main-only cache invalidation; never reads or returns the user's facts. */
  cacheIdentity(): Promise<string> {
    return this.run(async () => {
      if (!await this.directoryExists(false)) return "missing";
      const info = await lstat(this.path, { bigint: true }).catch(error => { if (absent(error)) return undefined; throw error; });
      if (!info) return "missing";
      if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1n) throw new Error("The local profile file is not an owned file.");
      return [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs].join(":");
    });
  }
  private async read(): Promise<UserProfileSnapshot> {
    if (!await this.directoryExists(false)) return { revision: 0, fields: {} };
    const info = await lstat(this.path).catch(error => { if (absent(error)) return undefined; throw error; });
    if (!info) return { revision: 0, fields: {} };
    if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1)
      throw new Error("The local profile file is not an owned file.");
    const handle = await open(this.path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (constants.O_NONBLOCK ?? 0));
    try {
      const before = await handle.stat();
      if (!before.isFile() || before.nlink !== 1 || before.dev !== info.dev || before.ino !== info.ino
          || before.size !== info.size || before.mtimeMs !== info.mtimeMs || before.ctimeMs !== info.ctimeMs)
        throw new Error("The local profile changed before it could be read.");
      if (!Number.isSafeInteger(before.size) || before.size < 0) throw new Error("The local profile size cannot be measured safely for resource admission.");
      await this.resources.admitMemory?.(before.size * 4 + READ_CHUNK_BYTES, "read and decode local profile metadata", 0);
      // Read only the measured snapshot. readFile() could grow its allocation
      // without another admission if an external writer expands the file.
      const buffer = Buffer.allocUnsafe(before.size);
      let offset = 0;
      while (offset < buffer.length) {
        const { bytesRead } = await handle.read(buffer, offset, Math.min(READ_CHUNK_BYTES, buffer.length - offset), offset);
        if (!bytesRead) break;
        offset += bytesRead;
      }
      const after = await handle.stat();
      if (offset !== before.size || before.size !== after.size || before.mtimeMs !== after.mtimeMs || before.ctimeMs !== after.ctimeMs
          || after.nlink !== 1)
        throw new Error("The local profile changed while being read.");
      const text = buffer.toString("utf8");
      // Include decoded strings and conservative parser/object overhead even
      // for malformed files; only resource availability limits metadata size.
      const retainedReadBytes = buffer.length + text.length * 2;
      await this.resources.admitMemory?.(retainedReadBytes + text.length * 24 + 1024, "parse local profile metadata", retainedReadBytes);
      let value: unknown;
      try { value = JSON.parse(text); } catch { throw new Error("The saved local profile is not valid JSON."); }
      const row = profileRecord(value, ["format", "version", "revision", "fields", "updatedAt", "attachments"], "Saved profile");
      if (row.format !== "omni-user-profile" || row.version !== 1 || typeof row.updatedAt !== "string" ||
          !Number.isFinite(Date.parse(row.updatedAt))) throw new Error("The saved local profile has an unsupported format.");
      const attachments = row.attachments === undefined ? undefined : normalizeProfileAttachments(row.attachments);
      return { revision: profileRevision(row.revision), fields: normalizeUserProfile(row.fields, localProfileDate(this.now())), updatedAt: row.updatedAt,
        ...(attachments?.length ? { attachments } : {}) };
    } finally { await handle.close(); }
  }
  async getUserInfo(): Promise<UserProfileToolResult> {
    return { ...await this.get(), source: "explicit-user-profile", scope: "this-installation" };
  }
  save(value: unknown): Promise<UserProfileSnapshot> {
    const input = profileRecord(value, ["expectedRevision", "fields", "attachmentIds"], "Profile save"), revision = profileRevision(input.expectedRevision);
    const fields = normalizeUserProfile(input.fields, localProfileDate(this.now()));
    const ids = input.attachmentIds === undefined ? undefined : profileAttachmentIds(input.attachmentIds);
    return this.write(revision, fields, ids);
  }
  clear(value: unknown): Promise<UserProfileSnapshot> {
    const input = profileRecord(value, ["expectedRevision"], "Profile clear");
    return this.write(profileRevision(input.expectedRevision), {}, []);
  }
  /** Main-only owned source lease. The exact returned array must be released
   * after the material consumer finishes its independent private copies. */
  attachmentFiles(snapshot: UserProfileSnapshot): Promise<UserProfileAttachmentFile[]> {
    // The material consumer can already own UserProfileResources.run. Never
    // wait for a Save queue entry that is itself awaiting that same resource.
    return this.run(async () => {
      const current = await this.read();
      if (!sameSnapshot(current, snapshot)) throw new Error("Your profile changed before its material could be prepared. Retry personalization.");
      const ids = (current.attachments ?? []).map(item => item.id);
      if (!ids.length) return [];
      if (!this.attachments) throw new Error("Private profile material storage is unavailable.");
      const files = await this.attachments.files(ids);
      try {
        if (!sameSnapshot(current, await this.read())) throw new Error("Your profile changed while its material was being prepared. Retry personalization.");
        return files;
      } catch (error) { await this.attachments.releaseFiles(files); throw error; }
    });
  }
  releaseAttachmentFiles(files: readonly UserProfileAttachmentFile[]): Promise<void> {
    return this.run(async () => {
      if (!this.attachments) return;
      let ids: string[];
      try { ids = await this.attachments.releaseFiles(files); } catch { return; }
      let current: UserProfileSnapshot;
      try { current = await this.read(); } catch { return; } // No reference authority: retain copies rather than guess.
      const saved = new Set((current.attachments ?? []).map(item => item.id));
      for (const id of ids) if (!saved.has(id)) this.pendingCleanup.add(id);
      await this.cleanup(current);
    });
  }
  discardAttachments(value: unknown): Promise<void> {
    const row = profileRecord(value, ["ids"], "Discard personal material"), ids = profileAttachmentIds(row.ids);
    return this.serialized(async () => {
      if (!this.attachments) return;
      const current = await this.read();
      for (const id of ids) this.pendingCleanup.add(id);
      await this.cleanup(current);
    });
  }
  private write(expectedRevision: number, fields: UserProfileSnapshot["fields"], attachmentIds?: string[]): Promise<UserProfileSnapshot> {
    return this.serialized(async () => {
      const current = await this.read();
      if (current.revision !== expectedRevision) throw new Error("Your profile changed elsewhere. Reload it before saving.");
      if (current.revision >= Number.MAX_SAFE_INTEGER) throw new Error("The profile revision cannot advance safely.");
      const ids = attachmentIds ?? (current.attachments ?? []).map(item => item.id);
      if (ids.length && !this.attachments) throw new Error("Private profile material storage is unavailable. Your profile is unchanged.");
      const attachments = ids.length ? await this.describeAttachments(ids) : [];
      const snapshot: UserProfileSnapshot = { revision: current.revision + 1, fields, updatedAt: this.now().toISOString(),
        ...(attachments.length ? { attachments } : {}) };
      const cleanupIds = (current.attachments ?? []).filter(item => !ids.includes(item.id)).map(item => item.id);
      const units = fieldUnits(fields) + attachmentUnits(attachments) + attachmentUnits(current.attachments);
      // JSON can escape one UTF-16 unit as six ASCII characters. These are
      // forecasts checked by RCC, not replacement notes-length limits.
      await this.resources.admitMemory?.(units * 14 + 4096, "serialize local profile metadata", units * 2);
      const contents = JSON.stringify({ format: "omni-user-profile", version: 1, ...snapshot });
      await this.resources.admitMemory?.(contents.length * 2 + units * 4 + 4096, "clone local profile response", contents.length * 2 + units * 2);
      // Prepare the response before any commit: a memory refusal/clone failure
      // must not change the saved file and then report an unsuccessful save.
      const response = structuredClone(snapshot);
      const writeBytes = Buffer.byteLength(contents, "utf8");
      await this.resources.admitMemory?.(contents.length * 2 + writeBytes + units * 4 + 4096, "encode local profile metadata for disk", contents.length * 2 + units * 4);
      await this.resources.checkWrite?.(writeBytes);
      await this.directoryExists(true);
      const temporary = join(this.directory, `.profile-${randomUUID()}.tmp`);
      try {
        const file = await open(temporary, constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL, 0o600);
        try { await file.writeFile(contents, "utf8"); await file.sync(); } finally { await file.close(); }
        // Re-read at commit: an external edit is not silently overwritten.
        const latest = await this.read();
        if (!sameSnapshot(latest, current)) throw new Error("Your profile changed elsewhere. Reload it before saving.");
        if (ids.length && JSON.stringify(await this.describeAttachments(ids)) !== JSON.stringify(attachments))
          throw new Error("Your selected personal material changed before saving. Retry the attachment; your profile is unchanged.");
        await rename(temporary, this.path);
      } finally { await rm(temporary, { force: true }); }
      for (const id of cleanupIds) this.pendingCleanup.add(id);
      await this.cleanup(snapshot);
      return response;
    });
  }
}
