import { createHash, randomBytes, randomUUID } from "node:crypto";
import { constants } from "node:fs";
import { lstat, mkdir, open, rename, unlink } from "node:fs/promises";
import { dirname, isAbsolute, join, resolve } from "node:path";

const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const HEX = /^[a-f0-9]{64}$/;
const EPOCH = /^[a-f0-9]{32}$/;
const tails = new Map<string, Promise<unknown>>();

export interface PersistentCacheAuthBootstrap {
  format: "omni-private-cache-auth-bootstrap";
  version: 1;
  brainId: string;
  authorityPath: string;
  epochPath: string;
  keyId: string | null;
  secret: string | null;
}
interface AuthorityState {
  format: "omni-private-cache-auth-key";
  version: 1;
  brainId: string;
  keyId: string;
  secret: string;
}
interface EpochState { format: "omni-private-cache-auth-epoch"; version: 1; brainId: string; epoch: string }

function identifier(value: string): string {
  if (typeof value !== "string" || !ID.test(value)) throw new Error("Invalid private cache authority owner.");
  return value;
}
function state(value: unknown, brainId: string): AuthorityState {
  const row = value as AuthorityState;
  if (!row || Object.keys(row).sort().join(",") !== "brainId,format,keyId,secret,version" ||
      row.format !== "omni-private-cache-auth-key" || row.version !== 1 || row.brainId !== brainId ||
      typeof row.secret !== "string" || !/^[A-Za-z0-9+/]{43}=$/.test(row.secret) ||
      typeof row.keyId !== "string" || !HEX.test(row.keyId))
    throw new Error("Private cache authority is unavailable.");
  const secret = Buffer.from(row.secret, "base64");
  if (secret.length !== 32 || secret.toString("base64") !== row.secret || createHash("sha256").update(secret).digest("hex") !== row.keyId)
    throw new Error("Private cache authority is unavailable.");
  return row;
}
function epochState(value: unknown, brainId: string): EpochState {
  const row = value as EpochState;
  if (!row || Object.keys(row).sort().join(",") !== "brainId,epoch,format,version" ||
      row.format !== "omni-private-cache-auth-epoch" || row.version !== 1 || row.brainId !== brainId ||
      typeof row.epoch !== "string" || !EPOCH.test(row.epoch)) throw new Error("Private cache epoch is unavailable.");
  return row;
}
async function directory(path: string): Promise<void> {
  if (!isAbsolute(path)) throw new Error("Private cache authority needs an absolute installation root.");
  const parent = dirname(path);
  if (parent !== path) await directory(parent);
  await mkdir(path, { mode: 0o700 }).catch((error: NodeJS.ErrnoException) => { if (error.code !== "EEXIST") throw error; });
  const info = await lstat(path);
  if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Private cache authority root is unsafe.");
}
async function syncDirectory(path: string): Promise<void> {
  try {
    const handle = await open(path, "r");
    try { await handle.sync(); } finally { await handle.close(); }
  } catch (error) {
    if (process.platform !== "win32" || !["EPERM", "EISDIR", "EINVAL", "ENOTSUP"].includes((error as NodeJS.ErrnoException).code ?? "")) throw error;
  }
}

/** Installation control only. Never placed under a brain, export or cache.
 * Cache data can carry proofs, but cannot select this path or create keys. */
export class PersistentCacheAuthStore {
  readonly root: string;
  constructor(root: string, private readonly admit?: (brainId: string, bytes: number) => Promise<void>) { this.root = resolve(root); }
  private path(brainId: string): string { return join(this.root, `${identifier(brainId)}.key.json`); }
  private epochPath(brainId: string): string { return join(this.root, `${identifier(brainId)}.epoch.json`); }
  private async privateDirectory(): Promise<void> {
    await directory(this.root);
    const info = await lstat(this.root);
    if (process.platform !== "win32" && ((info.mode & 0o077) !== 0 || info.uid !== process.getuid?.()))
      throw new Error("Private cache authority directory is not device-private.");
  }
  private async locked<T>(brainId: string, operation: () => Promise<T>): Promise<T> {
    const path = this.path(brainId), previous = tails.get(path) ?? Promise.resolve();
    const current = previous.catch(() => undefined).then(operation); tails.set(path, current);
    try { return await current; } finally { if (tails.get(path) === current) tails.delete(path); }
  }
  private async read(path: string): Promise<unknown | undefined> {
    const info = await lstat(path).catch((error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return undefined; throw error; });
    if (!info) return undefined;
    if (!info.isFile() || info.isSymbolicLink() || info.size > 1024 || info.size < 1 ||
        process.platform !== "win32" && ((info.mode & 0o077) !== 0 || info.uid !== process.getuid?.()))
      throw new Error("Private cache authority is unsafe.");
    const handle = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
    try {
      const opened = await handle.stat();
      if (!opened.isFile() || opened.dev !== info.dev || opened.ino !== info.ino || opened.size !== info.size)
        throw new Error("Private cache authority changed while opening.");
      const buffer = Buffer.alloc(1025), { bytesRead } = await handle.read(buffer, 0, buffer.length, 0);
      const after = await lstat(path), final = await handle.stat();
      if (bytesRead !== info.size || after.isSymbolicLink() || after.dev !== info.dev || after.ino !== info.ino ||
          after.size !== info.size || after.mtimeMs !== info.mtimeMs || after.ctimeMs !== info.ctimeMs ||
          final.size !== info.size || final.mtimeMs !== info.mtimeMs || final.ctimeMs !== info.ctimeMs)
        throw new Error("Private cache authority changed while reading.");
      return JSON.parse(buffer.subarray(0, bytesRead).toString("utf8")) as unknown;
    } finally { await handle.close(); }
  }
  async bootstrap(brainId: string): Promise<PersistentCacheAuthBootstrap> {
    identifier(brainId);
    const unavailable: PersistentCacheAuthBootstrap = { format: "omni-private-cache-auth-bootstrap", version: 1,
      brainId, authorityPath: this.path(brainId), epochPath: this.epochPath(brainId), keyId: null, secret: null };
    try {
      return await this.locked(identifier(brainId), async () => {
        await this.admit?.(brainId, 32768);
        await this.privateDirectory();
        const saved = await this.read(this.path(brainId));
        let current = saved === undefined ? undefined : state(saved, brainId);
        if (!current) {
          const secret = randomBytes(32);
          current = { format: "omni-private-cache-auth-key", version: 1, brainId,
            keyId: createHash("sha256").update(secret).digest("hex"), secret: secret.toString("base64") };
          try {
            const handle = await open(this.path(brainId), "wx", 0o600);
            try { await handle.writeFile(JSON.stringify(current), "utf8"); await handle.sync(); }
            finally { await handle.close(); }
            await syncDirectory(this.root);
          } catch (error) {
            if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
            current = state(await this.read(this.path(brainId)), brainId);
          }
        }
        if (!current) return unavailable;
        let epoch = await this.read(this.epochPath(brainId));
        if (epoch === undefined) {
          const value: EpochState = { format: "omni-private-cache-auth-epoch", version: 1, brainId, epoch: randomBytes(16).toString("hex") };
          try {
            const file = await open(this.epochPath(brainId), "wx", 0o600);
            try { await file.writeFile(JSON.stringify(value), "utf8"); await file.sync(); } finally { await file.close(); }
            await syncDirectory(this.root); epoch = value;
          } catch (error) {
            if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
            epoch = await this.read(this.epochPath(brainId));
          }
        }
        epochState(epoch, brainId);
        return { ...unavailable, keyId: current.keyId, secret: current.secret };
      });
    } catch {
      // Optional cache authentication cannot make an otherwise valid worker
      // unavailable. No key/path/secret detail is reflected in diagnostics.
      // Even without a signing key, this actual owner must retain a private
      // revocation-only path. A later key recovery may not revive pre-clear data.
      return unavailable;
    }
  }
  async revoke(brainId: string): Promise<boolean> {
    return this.locked(identifier(brainId), async () => {
      await this.admit?.(brainId, 32768);
      await this.privateDirectory();
      const path = this.epochPath(brainId), temporary = join(this.root, `${brainId}.${randomUUID()}.epoch.tmp`);
      let published = false;
      try {
        const handle = await open(temporary, "wx", 0o600);
        const value: EpochState = { format: "omni-private-cache-auth-epoch", version: 1, brainId, epoch: randomBytes(16).toString("hex") };
        try { await handle.writeFile(JSON.stringify(value), "utf8"); await handle.sync(); }
        finally { await handle.close(); }
        await rename(temporary, path); published = true;
        await syncDirectory(this.root);
        return true;
      } finally { if (!published) await unlink(temporary).catch(() => undefined); }
    });
  }
}
