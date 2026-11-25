import { constants } from "node:fs";
import { randomUUID } from "node:crypto";
import { chmod, lstat, mkdir, open, rename, unlink } from "node:fs/promises";
import { join, resolve } from "node:path";
import type { RemoteHostProfile, RemoteHostSaveRequest } from "../shared/remoteHosting";
import { normalizeRemoteHostEndpoint, validateRemoteHostToken } from "./remoteHostClient";

export interface RemoteHostSecretProtector {
  /** Must exclude insecure OS backends such as Electron's Linux basic_text. */
  available(): boolean;
  encrypt(value: string): Buffer | Promise<Buffer>;
  decrypt(value: Buffer): string | Promise<string>;
}
export interface RemoteHostProfilesOptions { directory: string; crypto: RemoteHostSecretProtector }
interface StoredProfile extends Omit<RemoteHostProfile, "hasCredential"> { credential: string }
interface ProfileDocument { format: "omni-private-remote-hosts"; version: 1; revision: number; profiles: StoredProfile[] }
interface ReadDocument { document: ProfileDocument; text?: string }
const MAX_BYTES = 2 * 1024 * 1024;
const UUID = /^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/i;
const queues = new Map<string, Promise<unknown>>();
const absent = (error: unknown) => (error as NodeJS.ErrnoException).code === "ENOENT";
const revision = (value: unknown): number => {
  if (!Number.isSafeInteger(value) || Number(value) < 0) throw new Error("Remote host revision is invalid.");
  return Number(value);
};
function exact(value: unknown, keys: string[]): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value) || Object.keys(value).some(key => !keys.includes(key)))
    throw new Error("Remote host profile fields are invalid.");
  return value as Record<string, unknown>;
}
function label(value: unknown): string {
  if (typeof value !== "string" || !value.trim() || value.length > 256 || /[\x00-\x1f\x7f]/.test(value))
    throw new Error("Enter a short remote host name.");
  return value.trim();
}
function id(value: unknown): string {
  if (typeof value !== "string" || !UUID.test(value)) throw new Error("Remote host profile identifier is invalid.");
  return value;
}
const visible = ({ credential: _private, ...profile }: StoredProfile): RemoteHostProfile => ({ ...profile, hasCredential: true });

/** Installation-private encrypted credentials: never brain state or renderer-readable tokens. */
export class RemoteHostProfiles {
  private readonly directory: string;
  private readonly path: string;
  constructor(private readonly options: RemoteHostProfilesOptions) {
    this.directory = resolve(options.directory);
    this.path = join(this.directory, "profiles.json");
  }
  private async directoryExists(create: boolean): Promise<boolean> {
    if (create) await mkdir(this.directory, { recursive: true, mode: 0o700 });
    const info = await lstat(this.directory).catch(error => { if (absent(error)) return undefined; throw error; });
    if (!info) return false;
    if (!info.isDirectory() || info.isSymbolicLink() || typeof process.getuid === "function" && info.uid !== process.getuid())
      throw new Error("Remote host profile storage must be a private real directory owned by this OS account.");
    if (create && process.platform !== "win32") await chmod(this.directory, 0o700);
    return true;
  }
  private async read(): Promise<ReadDocument> {
    const empty: ProfileDocument = { format: "omni-private-remote-hosts", version: 1, revision: 0, profiles: [] };
    if (!await this.directoryExists(false)) return { document: empty };
    const info = await lstat(this.path).catch(error => { if (absent(error)) return undefined; throw error; });
    if (!info) return { document: empty };
    if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1 || info.size > MAX_BYTES
        || typeof process.getuid === "function" && info.uid !== process.getuid())
      throw new Error("Remote host profiles are not a bounded private regular file.");
    const file = await open(this.path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
    let text: string;
    try {
      const before = await file.stat();
      if (!before.isFile() || before.nlink !== 1 || before.dev !== info.dev || before.ino !== info.ino || before.size > MAX_BYTES)
        throw new Error("Remote host profiles changed before reading.");
      text = await file.readFile("utf8");
      const after = await file.stat();
      if (Buffer.byteLength(text) > MAX_BYTES || before.size !== after.size || before.mtimeMs !== after.mtimeMs)
        throw new Error("Remote host profiles changed while reading.");
    } finally { await file.close(); }
    let parsed: unknown;
    try { parsed = JSON.parse(text); } catch { throw new Error("Remote host profiles contain invalid JSON."); }
    const row = exact(parsed, ["format", "version", "revision", "profiles"]);
    if (row.format !== empty.format || row.version !== 1 || !Array.isArray(row.profiles) || row.profiles.length > 256)
      throw new Error("Remote host profile storage has an unsupported format.");
    const seen = new Set<string>();
    const profiles = row.profiles.map(raw => {
      const item = exact(raw, ["id", "name", "endpoint", "revision", "credential"]);
      const identifier = id(item.id);
      if (seen.has(identifier)) throw new Error("Remote host profile identifier is duplicated.");
      seen.add(identifier);
      const token = item.credential;
      if (typeof token !== "string" || !token || token.length > 64 * 1024 || !/^[A-Za-z0-9+/]+={0,2}$/.test(token)
          || Buffer.from(token, "base64").toString("base64") !== token)
        throw new Error("Remote host encrypted credential is invalid.");
      const value: StoredProfile = { id: identifier, name: label(item.name), endpoint: normalizeRemoteHostEndpoint(item.endpoint),
        revision: revision(item.revision), credential: token };
      if (!value.revision) throw new Error("Remote host profile revision is invalid.");
      return value;
    });
    return { document: { format: empty.format, version: 1, revision: revision(row.revision), profiles }, text };
  }
  async list(): Promise<RemoteHostProfile[]> { return (await this.read()).document.profiles.map(visible); }
  /** Main-process only. Do not expose this method through IPC, events or exports. */
  async getWithToken(identifier: string): Promise<RemoteHostProfile & { token: string }> {
    const profile = (await this.read()).document.profiles.find(item => item.id === id(identifier));
    if (!profile) throw new Error("Remote host profile no longer exists.");
    if (!this.options.crypto.available()) throw new Error("A secure OS credential backend is required for remote hosts.");
    let token: string;
    try { token = await this.options.crypto.decrypt(Buffer.from(profile.credential, "base64")); }
    catch { throw new Error("The remote host credential could not be unlocked by this OS account."); }
    if (!this.options.crypto.available()) throw new Error("The secure OS credential backend became unavailable.");
    return { ...visible(profile), token: validateRemoteHostToken(token) };
  }
  save(request: RemoteHostSaveRequest): Promise<RemoteHostProfile> {
    const input = exact(request, ["id", "expectedRevision", "name", "endpoint", "token"]);
    const name = label(input.name), endpoint = normalizeRemoteHostEndpoint(input.endpoint);
    const identifier = input.id === undefined ? randomUUID() : id(input.id);
    const expected = input.expectedRevision === undefined ? 0 : revision(input.expectedRevision);
    const token = input.token === undefined ? undefined : validateRemoteHostToken(input.token);
    return this.mutate(async current => {
      if (!this.options.crypto.available()) throw new Error("A secure OS credential backend is required; remote tokens are never saved as plain text.");
      const prior = current.document.profiles.find(item => item.id === identifier);
      if ((prior?.revision ?? 0) !== expected || input.id !== undefined && !prior)
        throw new Error("Remote host profile changed. Reload its current revision before saving.");
      if (prior?.endpoint !== endpoint && token === undefined) throw new Error("Enter a credential when adding or changing a remote host address.");
      let credential = prior?.credential;
      if (token !== undefined) {
        let encrypted: Buffer;
        try { encrypted = await this.options.crypto.encrypt(token); }
        catch { throw new Error("The remote host credential could not be encrypted by this OS account."); }
        if (!this.options.crypto.available()) throw new Error("The secure OS credential backend became unavailable; no token was saved.");
        if (!Buffer.isBuffer(encrypted) || !encrypted.length || encrypted.length > 48 * 1024)
          throw new Error("The OS credential backend returned an invalid encrypted value.");
        credential = encrypted.toString("base64");
      }
      if (!credential || expected >= Number.MAX_SAFE_INTEGER) throw new Error("A valid remote credential and revision are required.");
      const next: StoredProfile = { id: identifier, name, endpoint, revision: expected + 1, credential };
      const profiles = current.document.profiles.filter(item => item.id !== identifier).concat(next);
      if (profiles.length > 256) throw new Error("Remote host profile limit reached.");
      await this.write(current, profiles);
      return visible(next);
    });
  }
  remove(identifier: string, expectedRevision: number): Promise<void> {
    const selected = id(identifier), expected = revision(expectedRevision);
    return this.mutate(async current => {
      const prior = current.document.profiles.find(item => item.id === selected);
      if (!prior || prior.revision !== expected) throw new Error("Remote host profile changed. Reload before removing it.");
      await this.write(current, current.document.profiles.filter(item => item.id !== selected));
    });
  }
  private mutate<T>(operation: (current: ReadDocument) => Promise<T>): Promise<T> {
    const previous = queues.get(this.path) ?? Promise.resolve();
    const result = previous.catch(() => undefined).then(async () => {
      await this.directoryExists(true);
      const lockPath = join(this.directory, ".profiles.lock");
      // Cross-process collisions fail closed, never silently overwrite a CAS.
      let lock;
      try {
        try { lock = await open(lockPath, constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL | (constants.O_NOFOLLOW ?? 0), 0o600); }
        catch (error) {
          if ((error as NodeJS.ErrnoException).code !== "EEXIST" || !await this.retireDeadLock(lockPath)) throw error;
          lock = await open(lockPath, constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL | (constants.O_NOFOLLOW ?? 0), 0o600);
        }
      }
      catch { throw new Error("Remote host profile storage is busy or has an unresolved write lock. No profile was changed."); }
      const owned = await lock.stat();
      try {
        await lock.writeFile(JSON.stringify({ pid: process.pid, id: randomUUID() }), "utf8");
        await lock.sync();
        return await operation(await this.read());
      } finally {
        await lock.close();
        const latest = await lstat(lockPath).catch(error => { if (absent(error)) return undefined; throw error; });
        if (latest?.isFile() && !latest.isSymbolicLink() && latest.nlink === 1 && latest.dev === owned.dev && latest.ino === owned.ino)
          await unlink(lockPath);
      }
    });
    const tracked = result.then(() => undefined, () => undefined);
    queues.set(this.path, tracked);
    void tracked.then(() => { if (queues.get(this.path) === tracked) queues.delete(this.path); });
    return result;
  }
  private async retireDeadLock(path: string): Promise<boolean> {
    const before = await lstat(path);
    if (!before.isFile() || before.isSymbolicLink() || before.nlink !== 1 || before.size > 1024
        || typeof process.getuid === "function" && before.uid !== process.getuid()) return false;
    const file = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
    let text: string;
    try {
      const opened = await file.stat();
      if (opened.dev !== before.dev || opened.ino !== before.ino || opened.size !== before.size) return false;
      text = await file.readFile("utf8");
    } finally { await file.close(); }
    let owner: Record<string, unknown>;
    try { owner = exact(JSON.parse(text), ["pid", "id"]); } catch { return false; }
    if (!Number.isSafeInteger(owner.pid) || Number(owner.pid) <= 0 || typeof owner.id !== "string" || !UUID.test(owner.id)) return false;
    try { process.kill(Number(owner.pid), 0); return false; }
    catch (error) { if ((error as NodeJS.ErrnoException).code !== "ESRCH") return false; }
    const latest = await lstat(path);
    if (latest.dev !== before.dev || latest.ino !== before.ino || latest.size !== before.size || latest.mtimeMs !== before.mtimeMs) return false;
    await unlink(path);
    return true;
  }
  private async write(prior: ReadDocument, profiles: StoredProfile[]): Promise<void> {
    if (prior.document.revision >= Number.MAX_SAFE_INTEGER) throw new Error("Remote host store revision cannot advance.");
    const text = JSON.stringify({ format: prior.document.format, version: 1, revision: prior.document.revision + 1, profiles });
    if (Buffer.byteLength(text) > MAX_BYTES) throw new Error("Remote host profile metadata exceeds its allowance.");
    const temporary = join(this.directory, `.profiles-${randomUUID()}.tmp`);
    try {
      const file = await open(temporary, constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL | (constants.O_NOFOLLOW ?? 0), 0o600);
      try { await file.writeFile(text, "utf8"); await file.sync(); } finally { await file.close(); }
      if ((await this.read()).text !== prior.text) throw new Error("Remote host profiles changed outside this save. Nothing was overwritten.");
      await this.directoryExists(false);
      await rename(temporary, this.path);
    } finally { await unlink(temporary).catch(error => { if (!absent(error)) throw error; }); }
  }
}
