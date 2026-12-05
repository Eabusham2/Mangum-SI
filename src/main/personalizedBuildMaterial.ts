import { constants, type Stats } from "node:fs";
import { chmod, lstat, mkdir, open, rm } from "node:fs/promises";
import { createHash, randomUUID } from "node:crypto";
import { isAbsolute, join } from "node:path";
import { USER_PROFILE_FIELDS, normalizeUserProfile, profileRecord, profileRevision, type UserProfileSnapshot } from "../shared/userProfile";
import type { BuildResourceSelectionStore } from "./buildResourceSelections";
import type { UserProfileResourceAdmission } from "./userProfileService";

const PREFIX = "personalized-";
const MANAGED_ID = /^personalized-[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/;
const HASH = /^[a-f0-9]{64}$/;
const CHUNK = 64 * 1024;
const missing = (error: unknown) => (error as NodeJS.ErrnoException).code === "ENOENT";
const digest = (text: string) => createHash("sha256").update(text, "utf8").digest("hex");
const EMPTY_HASH = digest("");
const changed = () => new Error("The private personalized Build snapshot changed or is unavailable. Prepare the Build again.");

export interface PersonalizedBuildEstimate { bytes: number; revision: number; sha256: string }
export interface PersonalizedBuildMaterial extends PersonalizedBuildEstimate { selectionId: string }
/** Main-owned immutable profile assets; no path is accepted from renderer fields. */
export interface PersonalizedProfileAttachmentFile {
  attachmentId: string; relativePath: string; name: string; path: string; bytes: number; sha256: string;
}
type AttachmentFileReceipt = Omit<PersonalizedProfileAttachmentFile, "path">;
export type PersonalizedInitialResource = { kind: "selection"; selectionId: string } | { kind: "web"; url: string };
export interface PersonalizedBuildRequest {
  personalized?: boolean;
  initialResources?: readonly PersonalizedInitialResource[];
}
export interface PersonalizedBuildMaterialOptions {
  profile: { get(): Promise<UserProfileSnapshot>; cacheIdentity?(): Promise<string>;
    attachmentFiles?(snapshot: UserProfileSnapshot): Promise<PersonalizedProfileAttachmentFile[]>;
    releaseAttachmentFiles?(files: readonly PersonalizedProfileAttachmentFile[]): Promise<void> };
  selections: Pick<BuildResourceSelectionStore, "get" | "put" | "claim" | "delete" | "deleteSelected"
    | "attachRuntimeJob" | "commitManifest" | "complete" | "releaseForRetry">;
  directory: string;
  resources?: UserProfileResourceAdmission;
}
interface ReceiptV1 extends PersonalizedBuildMaterial {
  format: "omni-personalized-build-material";
  version: 1;
}
interface ReceiptV2 extends PersonalizedBuildMaterial {
  format: "omni-personalized-build-material";
  version: 2;
  textBytes: number;
  textSha256: string;
  files: AttachmentFileReceipt[];
}
type Receipt = ReceiptV1 | ReceiptV2;
const ATTACHMENT_ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
function attachmentReceipt(value: unknown): AttachmentFileReceipt {
  const file = profileRecord(value, ["attachmentId", "relativePath", "name", "bytes", "sha256"], "Personalized attachment identity");
  if (typeof file.attachmentId !== "string" || !ATTACHMENT_ID.test(file.attachmentId) ||
      typeof file.relativePath !== "string" || !file.relativePath || isAbsolute(file.relativePath) || /[\\\0]/.test(file.relativePath) ||
      file.relativePath.split("/").some(part => !part || part === "." || part === "..") ||
      typeof file.name !== "string" || !file.name || file.name.includes("\0") ||
      typeof file.bytes !== "number" || !Number.isSafeInteger(file.bytes) || file.bytes < 0 ||
      typeof file.sha256 !== "string" || !HASH.test(file.sha256)) throw changed();
  return { attachmentId: file.attachmentId, relativePath: file.relativePath, name: file.name, bytes: file.bytes, sha256: file.sha256 };
}
function sourceIdentity(textBytes: number, textSha256: string, files: readonly AttachmentFileReceipt[]): { bytes: number; sha256: string } {
  let bytes = textBytes;
  const keys = new Set<string>();
  for (const file of files) {
    const key = `${file.attachmentId}/${file.relativePath}`;
    if (keys.has(key) || !Number.isSafeInteger(bytes + file.bytes)) throw changed();
    keys.add(key); bytes += file.bytes;
  }
  return { bytes, sha256: files.length ? digest(JSON.stringify({ format: "omni-personalized-source-set", version: 1,
    textBytes, textSha256, files })) : textSha256 };
}

/** Per-Build ordinary learning material, never a global curriculum or Config
 * payload. Only opaque selection IDs and byte/hash/revision evidence leave
 * this Main-owned service. Existing initial-learning tasks own retry/resume.
 */
export class PersonalizedBuildMaterialService {
  private cache?: { identity: string; value: PersonalizedBuildEstimate };
  private readonly resources: UserProfileResourceAdmission;
  constructor(private readonly options: PersonalizedBuildMaterialOptions) { this.resources = options.resources ?? {}; }
  isManagedSelection(id: string): boolean { return typeof id === "string" && id.startsWith(PREFIX); }
  private run<T>(work: () => Promise<T>): Promise<T> {
    const guarded = async () => {
      try { return await work(); }
      catch (error) {
        if (/^E[A-Z0-9]+$/.test(String((error as NodeJS.ErrnoException)?.code))) throw changed();
        throw error;
      }
    };
    return this.resources.run ? this.resources.run(guarded) : guarded();
  }
  private paths(id: string) {
    if (!MANAGED_ID.test(id)) throw changed();
    return { text: join(this.options.directory, `${id}.txt`), receipt: join(this.options.directory, `${id}.json`),
      assets: join(this.options.directory, `${id}-files`) };
  }
  private async directory(create: boolean): Promise<boolean> {
    if (create) await mkdir(this.options.directory, { recursive: true, mode: 0o700 });
    const info = await lstat(this.options.directory).catch(error => { if (missing(error)) return undefined; throw error; });
    if (!info) return false;
    if (!info.isDirectory() || info.isSymbolicLink()) throw changed();
    if (create && process.platform !== "win32") await chmod(this.options.directory, 0o700);
    return true;
  }
  private async assetPath(id: string, file: AttachmentFileReceipt, createParents = false): Promise<string> {
    attachmentReceipt({ attachmentId: file.attachmentId, relativePath: file.relativePath, name: file.name, bytes: file.bytes, sha256: file.sha256 });
    if (!await this.directory(false)) throw changed();
    const segments = [file.attachmentId, ...file.relativePath.split("/")];
    let current = this.paths(id).assets;
    for (let index = -1; index < segments.length - 1; index++) {
      if (index >= 0) {
        current = join(current, segments[index]!);
        if (createParents) await mkdir(current, { mode: 0o700 }).catch(error => { if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error; });
      }
      const info = await lstat(current);
      if (!info.isDirectory() || info.isSymbolicLink()) throw changed();
    }
    return join(current, segments.at(-1)!);
  }
  private async removeAssets(id: string): Promise<void> {
    const path = this.paths(id).assets;
    if (!await this.directory(false)) throw changed();
    const info = await lstat(path).catch(error => { if (missing(error)) return undefined; throw error; });
    if (!info) return;
    if (!info.isDirectory() || info.isSymbolicLink()) throw changed();
    // This exact UUID directory holds only this Build's generated copies,
    // never saved profile assets or the original user-selected files.
    await rm(path, { recursive: true, force: true });
  }
  private async copyAttachment(file: PersonalizedProfileAttachmentFile, target: string): Promise<void> {
    const info = await lstat(file.path);
    if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1 || info.size !== file.bytes) throw changed();
    const input = await open(file.path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (constants.O_NONBLOCK ?? 0));
    let created = false;
    try {
      const before = await input.stat();
      if (!before.isFile() || before.nlink !== 1 || before.dev !== info.dev || before.ino !== info.ino || before.size !== file.bytes ||
          before.mtimeMs !== info.mtimeMs || before.ctimeMs !== info.ctimeMs) throw changed();
      await this.resources.admitMemory?.(CHUNK * 2 + 4096, "copy private personalized media in bounded windows");
      await this.resources.checkWrite?.(file.bytes);
      const output = await open(target, constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL | (constants.O_NOFOLLOW ?? 0), 0o600);
      created = true;
      try {
        const buffer = Buffer.allocUnsafe(Math.min(CHUNK, Math.max(1, file.bytes))), hash = createHash("sha256");
        let offset = 0;
        while (offset < file.bytes) {
          const { bytesRead } = await input.read(buffer, 0, Math.min(buffer.length, file.bytes - offset), offset);
          if (!bytesRead) break;
          hash.update(buffer.subarray(0, bytesRead));
          let written = 0;
          while (written < bytesRead) {
            const result = await output.write(buffer, written, bytesRead - written, offset + written);
            if (!result.bytesWritten) throw changed();
            written += result.bytesWritten;
          }
          offset += bytesRead;
        }
        const after = await input.stat();
        if (offset !== file.bytes || hash.digest("hex") !== file.sha256 || after.size !== before.size ||
            after.mtimeMs !== before.mtimeMs || after.ctimeMs !== before.ctimeMs || after.nlink !== 1) throw changed();
        await this.requirePathIdentity(file.path, before);
        await output.sync();
      } finally { await output.close(); }
    } catch (error) {
      if (created) await rm(target, { force: true });
      throw error;
    } finally { await input.close(); }
  }
  private async withContent<T>(consume: (content: PersonalizedBuildEstimate & {
    text: string; files: PersonalizedProfileAttachmentFile[];
  }) => Promise<T>): Promise<T> {
    const snapshot = await this.options.profile.get();
    const revision = profileRevision(snapshot.revision), fields = normalizeUserProfile(snapshot.fields);
    if (snapshot.attachments?.length && !this.options.profile.attachmentFiles) throw new Error("Saved personalized attachments are unavailable in this runtime.");
    const leasedFiles = await this.options.profile.attachmentFiles?.(snapshot);
    try {
      const files = (leasedFiles ?? []).map(file => {
        const { path, ...metadata } = file, verified = attachmentReceipt(metadata);
        if (typeof path !== "string" || !isAbsolute(path) || path.includes("\0")) throw changed();
        return { ...verified, path };
      });
      if (!Object.keys(fields).length && !files.length) return await consume({ text: "", files: [], bytes: 0, revision, sha256: EMPTY_HASH });
      const units = USER_PROFILE_FIELDS.reduce((sum, key) => sum + (fields[key]?.length ?? 0), 0);
      const metadataUnits = files.reduce((sum, file) => sum + file.attachmentId.length + file.relativePath.length + file.name.length + file.path.length + 256, 0);
      await this.resources.admitMemory?.(units * 8 + metadataUnits * 8 + 4096, "format explicit personalized Build facts", units * 2);
      const labels = { fullName: "Full name", preferredHandle: "Preferred handle", preferredName: "Preferred name",
        birthday: "Birthday", gender: "Gender" } as const;
      const parts = Object.keys(fields).length ? ["# Information explicitly provided by the user\n\n"] : [];
      for (const key of ["fullName", "preferredHandle", "preferredName", "birthday", "gender"] as const) {
        if (fields[key] !== undefined) parts.push(`${labels[key]}: ${fields[key]}\n`);
      }
      if (fields.notes !== undefined) parts.push("\n## Notes explicitly provided by the user\n\n", fields.notes);
      const text = parts.join("");
      const textBytes = Buffer.byteLength(text, "utf8");
      await this.resources.admitMemory?.(units * 2 + text.length * 2 + textBytes + metadataUnits * 8 + CHUNK,
        "hash explicit personalized Build facts", units * 2 + text.length * 2);
      const identity = sourceIdentity(textBytes, digest(text), files.map(({ path: _path, ...file }) => file));
      return await consume({ text, files, ...identity, revision });
    } finally {
      // This exact Main-issued array is the source lease. Normalized copies
      // above are not authority to release another operation's profile files.
      if (leasedFiles !== undefined) await this.options.profile.releaseAttachmentFiles?.(leasedFiles);
    }
  }
  async estimate(enabled = false): Promise<PersonalizedBuildEstimate> {
    if (enabled !== true) return { bytes: 0, revision: 0, sha256: EMPTY_HASH };
    return this.run(async () => {
      const identity = await this.options.profile.cacheIdentity?.();
      if (identity !== undefined && this.cache?.identity === identity) return { ...this.cache.value };
      return this.withContent(async ({ bytes, revision, sha256 }) => {
        const value = { bytes, revision, sha256 };
        if (identity !== undefined) {
          if (identity !== await this.options.profile.cacheIdentity?.()) throw new Error("About you changed while planning this Build. Check the new plan and retry.");
          this.cache = { identity, value };
        }
        return { ...value };
      });
    });
  }
  async stage(enabled = false): Promise<PersonalizedBuildMaterial | null> {
    if (enabled !== true) return null;
    return this.run(() => this.withContent(async ({ text, files, ...estimate }) => {
      if (!estimate.bytes) return null;
      const selectionId = PREFIX + randomUUID(), paths = this.paths(selectionId);
      const textBytes = Buffer.byteLength(text, "utf8");
      const receipt: Receipt = files.length
        ? { format: "omni-personalized-build-material", version: 2, selectionId, ...estimate, textBytes, textSha256: digest(text),
          files: files.map(({ path: _path, ...file }) => file) }
        : { format: "omni-personalized-build-material", version: 1, selectionId, ...estimate };
      const metadata = JSON.stringify(receipt), metadataBytes = Buffer.byteLength(metadata, "utf8");
      await this.resources.admitMemory?.(text.length * 2 + textBytes + metadata.length * 2 + metadataBytes + CHUNK * 2,
        "write private personalized Build source", text.length * 2);
      await this.resources.checkWrite?.(estimate.bytes + metadataBytes);
      await this.directory(true);
      const created: string[] = [];
      let assetsCreated = false;
      try {
        if (files.length) { await mkdir(paths.assets, { mode: 0o700 }); assetsCreated = true; }
        const sourcePaths: string[] = [];
        if (textBytes) sourcePaths.push(paths.text);
        for (const file of files) {
          const target = await this.assetPath(selectionId, file, true);
          await this.copyAttachment(file, target);
          created.push(target);
          sourcePaths.push(target);
        }
        const documents: Array<readonly [string, string]> = [...(textBytes ? [[paths.text, text] as const] : []), [paths.receipt, metadata]];
        for (const [path, content] of documents) {
          const handle = await open(path, constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL | (constants.O_NOFOLLOW ?? 0), 0o600);
          created.push(path);
          try { await handle.writeFile(content, "utf8"); await handle.sync(); } finally { await handle.close(); }
        }
        const now = new Date().toISOString();
        await this.options.selections.put({ id: selectionId, kind: "files", label: "Personalized user information", itemCount: sourcePaths.length,
          fileCount: sourcePaths.length, bytes: estimate.bytes, paths: sourcePaths, state: "selected", createdAt: now, updatedAt: now });
        await this.validate(selectionId);
        return { selectionId, ...estimate };
      } catch (error) {
        // Never discard a source already claimed by an initializing brain.
        const selected = await this.options.selections.get(selectionId).catch(() => undefined);
        if (selected && selected.state !== "selected") throw error;
        if (selected) await this.options.selections.deleteSelected(selectionId);
        for (const path of created) await rm(path, { force: true });
        if (assetsCreated) await this.removeAssets(selectionId);
        throw error;
      }
    }));
  }
  private async owned(path: string) {
    if (!await this.directory(false)) throw changed();
    const info = await lstat(path);
    if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1 || !Number.isSafeInteger(info.size)) throw changed();
    const handle = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (constants.O_NONBLOCK ?? 0));
    try {
      const before = await handle.stat();
      if (before.dev !== info.dev || before.ino !== info.ino || before.size !== info.size || before.nlink !== 1
          || before.mtimeMs !== info.mtimeMs || before.ctimeMs !== info.ctimeMs || !before.isFile()) throw changed();
      return { handle, before };
    } catch (error) { await handle.close(); throw error; }
  }
  private async readReceipt(path: string): Promise<Receipt> {
    const { handle, before } = await this.owned(path);
    try {
      await this.resources.admitMemory?.(before.size * 28 + CHUNK, "read personalized Build identity receipt");
      const buffer = Buffer.allocUnsafe(before.size);
      let offset = 0;
      while (offset < buffer.length) {
        const result = await handle.read(buffer, offset, Math.min(CHUNK, buffer.length - offset), offset);
        if (!result.bytesRead) break;
        offset += result.bytesRead;
      }
      const after = await handle.stat();
      if (offset !== before.size || after.size !== before.size || after.mtimeMs !== before.mtimeMs || after.ctimeMs !== before.ctimeMs) throw changed();
      await this.requirePathIdentity(path, before);
      let parsed: unknown;
      try { parsed = JSON.parse(buffer.toString("utf8")); } catch { throw changed(); }
      const common = ["format", "version", "selectionId", "bytes", "revision", "sha256"];
      const value = profileRecord(parsed, [...common, "textBytes", "textSha256", "files"], "Personalized Build identity");
      if (value.format !== "omni-personalized-build-material" || ![1, 2].includes(value.version as number) || typeof value.selectionId !== "string"
          || !MANAGED_ID.test(value.selectionId) || typeof value.bytes !== "number" || !Number.isSafeInteger(value.bytes) || value.bytes < 1
          || typeof value.sha256 !== "string" || !HASH.test(value.sha256)) throw changed();
      profileRevision(value.revision);
      if (value.version === 1) { profileRecord(value, common, "Personalized Build identity"); return value as unknown as ReceiptV1; }
      if (typeof value.textBytes !== "number" || !Number.isSafeInteger(value.textBytes) || value.textBytes < 0 ||
          typeof value.textSha256 !== "string" || !HASH.test(value.textSha256) ||
          value.textBytes === 0 && value.textSha256 !== EMPTY_HASH || !Array.isArray(value.files) || !value.files.length) throw changed();
      const files = value.files.map(attachmentReceipt), identity = sourceIdentity(value.textBytes, value.textSha256, files);
      if (identity.bytes !== value.bytes || identity.sha256 !== value.sha256) throw changed();
      return { ...value, files } as unknown as ReceiptV2;
    } finally { await handle.close(); }
  }
  private async requirePathIdentity(path: string, before: Stats): Promise<void> {
    const current = await lstat(path);
    if (!await this.directory(false) || !current.isFile() || current.isSymbolicLink() || current.nlink !== 1
        || current.dev !== before.dev || current.ino !== before.ino || current.size !== before.size
        || current.mtimeMs !== before.mtimeMs || current.ctimeMs !== before.ctimeMs) throw changed();
  }
  private async validate(id: string, brainId?: string): Promise<PersonalizedBuildMaterial> {
    const paths = this.paths(id), selection = await this.options.selections.get(id);
    if (!selection || selection.kind !== "files"
        || (brainId ? selection.brainId !== undefined && selection.brainId !== brainId : selection.state !== "selected")) throw changed();
    const receipt = await this.readReceipt(paths.receipt);
    if (receipt.selectionId !== id || selection.bytes !== receipt.bytes) throw changed();
    const expectedPaths = receipt.version === 1 || receipt.textBytes ? [paths.text] : [];
    if (receipt.version === 2) for (const file of receipt.files) expectedPaths.push(await this.assetPath(id, file));
    if (selection.paths.length !== expectedPaths.length || selection.paths.some((path, index) => path !== expectedPaths[index])) throw changed();
    if (receipt.version === 1) await this.verifyFile(paths.text, receipt.bytes, receipt.sha256);
    else {
      if (receipt.textBytes) await this.verifyFile(paths.text, receipt.textBytes, receipt.textSha256);
      for (const file of receipt.files) await this.verifyFile(await this.assetPath(id, file), file.bytes, file.sha256);
    }
    return { selectionId: id, bytes: receipt.bytes, revision: receipt.revision, sha256: receipt.sha256 };
  }
  private async verifyFile(path: string, bytes: number, sha256: string): Promise<void> {
    const { handle, before } = await this.owned(path);
    try {
      if (before.size !== bytes) throw changed();
      await this.resources.admitMemory?.(CHUNK + 4096, "verify private personalized Build source");
      const buffer = Buffer.allocUnsafe(Math.min(CHUNK, before.size)), hash = createHash("sha256");
      let offset = 0;
      while (offset < before.size) {
        const { bytesRead } = await handle.read(buffer, 0, Math.min(buffer.length, before.size - offset), offset);
        if (!bytesRead) break;
        hash.update(buffer.subarray(0, bytesRead)); offset += bytesRead;
      }
      const after = await handle.stat();
      if (offset !== bytes || after.size !== before.size || after.mtimeMs !== before.mtimeMs || after.ctimeMs !== before.ctimeMs
          || hash.digest("hex") !== sha256) throw changed();
      await this.requirePathIdentity(path, before);
    } finally { await handle.close(); }
  }
  async validatePrepared(request: PersonalizedBuildRequest): Promise<PersonalizedBuildMaterial | null> {
    const managed = (request.initialResources ?? []).filter((resource): resource is { kind: "selection"; selectionId: string } =>
      resource.kind === "selection" && this.isManagedSelection(resource.selectionId));
    if (request.personalized !== true) {
      if (managed.length) throw new Error("Personalized initial learning is off. Remove its staged selection before building.");
      return null;
    }
    return this.run(async () => {
      if (!managed.length) {
        if ((await this.estimate(true)).bytes === 0) return null;
        throw new Error("Personalized Build requires its current Main-prepared user-information selection.");
      }
      if (managed.length !== 1) throw new Error("Include the personalized user information exactly once.");
      return this.validate(managed[0]!.selectionId);
    });
  }
  async selectedSourceBytes(resources: readonly PersonalizedInitialResource[] = [], brainId?: string): Promise<number> {
    return this.run(async () => {
      let total = 0;
      for (const id of new Set(resources.filter((item): item is { kind: "selection"; selectionId: string } => item.kind === "selection").map(item => item.selectionId))) {
        const bytes = this.isManagedSelection(id) ? (await this.validate(id, brainId)).bytes : (await this.options.selections.get(id))?.bytes;
        if (bytes === undefined || !Number.isSafeInteger(bytes) || bytes < 0 || !Number.isSafeInteger(total + bytes))
          throw new Error("A selected initial-learning material has no current Main-owned byte inventory.");
        total += bytes;
      }
      return total; // Web reserve/unknown remote bytes remain the caller's policy.
    });
  }
  async claim(id: string, brainId: string): Promise<PersonalizedBuildMaterial | null> {
    if (!this.isManagedSelection(id)) return null;
    return this.run(async () => { const value = await this.validate(id, brainId); await this.options.selections.claim(id, brainId); return value; });
  }
  /** Main-only verified source for the existing ordinary ingestion route. */
  async verifiedSource(id: string, brainId?: string) {
    return this.run(async () => {
      const material = await this.validate(id, brainId), selection = await this.options.selections.get(id);
      if (!selection || brainId !== undefined && selection.brainId !== brainId) throw changed();
      return { material, paths: [...selection.paths], state: selection.state, manifestId: selection.manifestId, runtimeJobId: selection.runtimeJobId };
    });
  }
  async attachJob(id: string, jobId: string): Promise<void> {
    const selected = await this.options.selections.get(id);
    if (selected?.state === "complete") return;
    try { await this.options.selections.attachRuntimeJob(id, jobId); }
    catch (error) { if ((await this.options.selections.get(id))?.state !== "complete") throw error; }
  }
  async commitManifest(id: string, manifestId: string): Promise<void> { await this.options.selections.commitManifest(id, manifestId); }
  async completeSelection(id: string): Promise<void> {
    if ((await this.options.selections.get(id))?.state !== "complete") await this.options.selections.complete(id);
  }
  async prepareRetry(id: string, brainId: string): Promise<void> { await this.options.selections.releaseForRetry(id, brainId); }
  /** Explicit supersession after Main has established that no old job is live. */
  async abandonRetry(id: string, brainId: string): Promise<void> {
    await this.run(async () => {
      const source = await this.verifiedSource(id, brainId);
      if (!["retryable", "complete"].includes(source.state)) throw new Error("A running personalized source cannot be superseded.");
      const paths = this.paths(id);
      const receipt = await this.readReceipt(paths.receipt);
      await this.options.selections.delete(id);
      if (receipt.version === 2) await this.removeAssets(id);
      await rm(paths.text, { force: true }); await rm(paths.receipt, { force: true });
    });
  }
  async retire(id: string): Promise<void> {
    if (!this.isManagedSelection(id)) return;
    await this.run(async () => {
      const paths = this.paths(id), selection = await this.options.selections.get(id);
      if (selection && !["selected", "complete"].includes(selection.state)) throw new Error("Initial learning still owns this personalized snapshot for retry.");
      if (!selection && !await lstat(paths.receipt).catch(error => { if (missing(error)) return undefined; throw error; })
          && !await lstat(paths.text).catch(error => { if (missing(error)) return undefined; throw error; })
          && !await lstat(paths.assets).catch(error => { if (missing(error)) return undefined; throw error; })) return;
      const receipt = await this.readReceipt(paths.receipt);
      if (receipt.selectionId !== id) throw changed();
      if (selection?.state === "selected") await this.options.selections.deleteSelected(id);
      else if (selection) await this.options.selections.delete(id);
      if (receipt.version === 2) await this.removeAssets(id);
      await rm(paths.text, { force: true }); await rm(paths.receipt, { force: true });
    });
  }
}
