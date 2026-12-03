import { createHash } from "node:crypto";
import { constants, type BigIntStats } from "node:fs";
import { link, lstat, open, statfs, unlink, type FileHandle } from "node:fs/promises";
import { dirname } from "node:path";

const unsupportedLink = new Set(["ENOTSUP", "EOPNOTSUPP", "EPERM", "EXDEV", "ENOSYS", "EMLINK"]);
const sameFile = (a: BigIntStats, b: BigIntStats) => b.isFile() && a.dev === b.dev && a.ino === b.ino;

/** Link the complete staged inode when possible. On filesystems such as exFAT the
 * final name must instead be reserved before writing; never rename over a racer. */
export async function publishNewFile(staged: string, target: string, options: {
  bytes: number; sha256: string; assertCurrent(): Promise<void>;
  beforeCopy?(): Promise<void>; prepareCopy?(output: FileHandle): Promise<void>; signal?: AbortSignal;
}): Promise<void> {
  try { await link(staged, target); return; }
  catch (error) { if (!unsupportedLink.has((error as NodeJS.ErrnoException).code ?? "")) throw error; }

  const input = await open(staged, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (constants.O_NONBLOCK ?? 0));
  try {
    const source = await input.stat({ bigint: true });
    const changed = () => Object.assign(new Error("The file changed during publication."), { code: "ESTALE" });
    if (!source.isFile() || source.size !== BigInt(options.bytes)) throw changed();
    const disk = await statfs(dirname(target), { bigint: true });
    if (disk.bavail * disk.bsize < source.size) throw Object.assign(new Error("Not enough disk space for a second copy."), { code: "ENOSPC" });
    await options.beforeCopy?.();
    await options.assertCurrent();
    const output = await open(target, "wx+", 0o600);
    try {
      await options.prepareCopy?.(output);
      // Bound both passes even if another process appends to either file.
      const range = { start: 0, end: options.bytes - 1, autoClose: false, signal: options.signal };
      if (options.bytes) await output.writeFile(input.createReadStream(range), { signal: options.signal });
      await output.sync();
      const written = await output.stat({ bigint: true }), digest = createHash("sha256");
      if (written.size !== source.size) throw changed();
      if (options.bytes) for await (const chunk of output.createReadStream(range)) digest.update(chunk);
      if (digest.digest("hex") !== options.sha256) throw changed();
      await options.assertCurrent();
      const current = await lstat(target, { bigint: true });
      if (!sameFile(written, current) || written.size !== current.size ||
          written.ctimeNs !== current.ctimeNs || written.mtimeNs !== current.mtimeNs) throw changed();
    } catch (error) {
      // The name may have been moved or replaced during the copy. Keep the
      // descriptor open until after cleanup so its inode cannot be recycled.
      const owned = await output.stat({ bigint: true }).catch(() => undefined);
      const current = await lstat(target, { bigint: true }).catch(() => undefined);
      if (owned && owned.ino !== 0n && current && sameFile(owned, current)) await unlink(target).catch(() => undefined);
      throw error;
    } finally { await output.close(); }
  } finally { await input.close(); }
}
