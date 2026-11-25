import { constants } from "node:fs";
import { lstat, open } from "node:fs/promises";
import { isAbsolute } from "node:path";

export const remoteHostRequested = (environment: NodeJS.ProcessEnv = process.env): boolean => environment.OMNI_REMOTE_HOST === "1";

/** Full hosting is opt-in. An invalid requested host fails startup, never silently becomes a public/local fallback. */
export async function readRemoteHostBootstrap(environment: NodeJS.ProcessEnv = process.env): Promise<{ port: number; token: string } | undefined> {
  if (!remoteHostRequested(environment)) return undefined;
  const rawPort = environment.OMNI_REMOTE_HOST_PORT ?? "7820";
  if (!/^\d{1,5}$/.test(rawPort) || Number(rawPort) < 1 || Number(rawPort) > 65535) throw new Error("Remote host port must be 1–65535.");
  const path = environment.OMNI_REMOTE_HOST_TOKEN_FILE;
  if (!path || !isAbsolute(path) || path.includes("\0")) throw new Error("Remote hosting requires an absolute private token-file path.");
  const info = await lstat(path);
  if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1 || info.size < 32 || info.size > 1024 ||
      process.platform !== "win32" && ((info.mode & 0o077) !== 0 || typeof process.getuid === "function" && info.uid !== process.getuid()))
    throw new Error("Remote host token must be a private, owned, unlinked regular file (0600).");
  const input = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
  let token: string;
  try {
    const before = await input.stat();
    if (!before.isFile() || before.dev !== info.dev || before.ino !== info.ino || before.size !== info.size || before.mode !== info.mode)
      throw new Error("The remote host token file changed before reading.");
    token = (await input.readFile("utf8")).trim();
    const after = await input.stat();
    if (after.size !== before.size || after.mtimeMs !== before.mtimeMs || token.length > 1024) throw new Error("The remote host token file changed while reading.");
  } finally { await input.close(); }
  if (!/^[A-Za-z0-9_-]{32,256}$/.test(token)) throw new Error("Remote host token needs 32–256 random base64url characters.");
  return { port: Number(rawPort), token };
}
