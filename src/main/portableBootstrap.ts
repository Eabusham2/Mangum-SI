import { createHash } from "node:crypto";
import { closeSync, constants, fstatSync, lstatSync, openSync, readFileSync, realpathSync, type BigIntStats } from "node:fs";
import { basename, dirname, join } from "node:path";
import { PORTABLE_MARKER, PORTABLE_MANIFEST, type PortableRuntimePlatform } from "../shared/portableWorkspace";
import { isPortableRuntimeSlot, portableProductIdentity, PORTABLE_RUNTIME_CONTROL, portableLinuxLauncher } from "./portableRuntimeNative.mjs";
export interface PortableBootstrap {
  root: string; userDataRoot: string; brainRoot: string; deviceDataRoot: string;
  workspaceId: string; manifestSha256: string; locationSha256: string; platform: PortableRuntimePlatform;
  runtimeSlot?: string;
  runtimeExecutableIdentity?: string;
  productName?: string;
}

function optionalStat(path: string): BigIntStats | undefined {
  try { return lstatSync(path, { bigint: true }); }
  catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return; throw error; }
}
function smallPortableFile(path: string, owner?: bigint, maxLinks = 1n): string {
  const before = lstatSync(path, { bigint: true });
  if (!before.isFile() || before.nlink < 1n || before.nlink > maxLinks || before.size > 4096n || owner !== undefined &&
      (before.uid !== owner || (before.mode & 0o077n) !== 0n)) throw new Error("An unsafe portable update authority file was found.");
  const fd = openSync(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
  try {
    const identity = (info: BigIntStats) => [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs].join(":");
    if (identity(fstatSync(fd, { bigint: true })) !== identity(before)) throw new Error("Portable update authority changed.");
    const bytes = readFileSync(fd, "utf8");
    if (identity(lstatSync(path, { bigint: true })) !== identity(before) || identity(fstatSync(fd, { bigint: true })) !== identity(before)) {
      throw new Error("Portable update authority changed.");
    }
    return bytes;
  } finally { closeSync(fd); }
}
function assertStablePortableLaunch(root: string, workspaceId: string, slot?: string, productName?: string): void {
  const control = join(root, PORTABLE_RUNTIME_CONTROL), directory = optionalStat(control);
  if (!directory && !slot) return;
  if (!directory?.isDirectory() || (directory.mode & 0o077n) !== 0n ||
      process.getuid && directory.uid !== BigInt(process.getuid())) throw new Error("The portable runtime control folder is not private.");
  const writer = join(control, "writer.json");
  if (optionalStat(writer)) {
    const lock = JSON.parse(smallPortableFile(writer, directory.uid, 2n)) as { pid?: number; workspaceId?: string };
    if (lock.workspaceId !== workspaceId || !Number.isSafeInteger(lock.pid) || lock.pid! <= 1) throw new Error("Invalid portable update recovery lock.");
    let live = true;
    try { process.kill(lock.pid!, 0); }
    catch (error) { if ((error as NodeJS.ErrnoException).code === "ESRCH") live = false; else throw error; }
    if (live) throw new Error("The portable application is finishing an update. Open it again after the update closes.");
  }
  if (slot && smallPortableFile(join(root, portableProductIdentity(productName).linuxExe)) !== portableLinuxLauncher(slot, productName)) {
    throw new Error("This is not the currently selected portable runtime slot.");
  }
}
/** Before app.ready/session creation; no environment override, lookup scan or executable invocation. */
export function readPortableBootstrap(input: { platform: string; packaged: boolean; executablePath: string; installedUserDataRoot: string; productName?: string }): PortableBootstrap | undefined {
  const { platform, executablePath } = input;
  if (!input.packaged || (platform !== "win32" && platform !== "linux" && platform !== "darwin")) return undefined;
  const product = portableProductIdentity(input.productName);
  if (platform === "win32" && basename(executablePath) !== product.windowsExe) return undefined;
  let launcherDirectory = dirname(executablePath);
  let runtimeSlot: string | undefined;
  if (platform === "linux" && basename(executablePath) !== product.linuxExe) return undefined;
  if (platform === "linux" && basename(dirname(launcherDirectory)) === PORTABLE_RUNTIME_CONTROL) {
    const slot = basename(launcherDirectory);
    if (!isPortableRuntimeSlot(slot)) throw new Error("This portable runtime is not in an admitted slot.");
    if (realpathSync(launcherDirectory) !== join(realpathSync(dirname(dirname(launcherDirectory))), PORTABLE_RUNTIME_CONTROL, slot)) {
      throw new Error("The selected portable runtime slot must be a real directory.");
    }
    runtimeSlot = slot; launcherDirectory = dirname(dirname(launcherDirectory));
  }
  if (platform === "darwin") {
    const contents = dirname(launcherDirectory), bundle = dirname(contents);
    if (join(basename(contents), basename(launcherDirectory), basename(executablePath)) !== product.macExe || basename(bundle) !== product.macApp) return undefined;
    launcherDirectory = dirname(bundle);
  }
  const root = realpathSync(launcherDirectory), path = join(root, PORTABLE_MARKER);
  let info: BigIntStats; try { info = lstatSync(path, { bigint: true }); } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT" && !runtimeSlot) return undefined;
    throw error;
  }
  if (!info.isFile() || info.isSymbolicLink() || info.size > 4096n) throw new Error("The portable marker must be a small regular file.");
  const fd = openSync(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
  let marker: Record<string, unknown>;
  try { const opened = fstatSync(fd, { bigint: true }); if (opened.ino !== info.ino || opened.dev !== info.dev || opened.size !== info.size) throw new Error("Portable marker changed during opening.");
    marker = JSON.parse(readFileSync(fd, "utf8")) as Record<string, unknown>;
    const current = lstatSync(path, { bigint: true }), after = fstatSync(fd, { bigint: true }); if (after.ino !== info.ino || after.dev !== info.dev || after.size !== info.size || after.mtimeNs !== info.mtimeNs || after.ctimeNs !== info.ctimeNs || current.ino !== info.ino || current.dev !== info.dev) throw new Error("Portable marker changed during reading.");
  } finally { closeSync(fd); }
  if (!marker || Object.keys(marker).sort().join(",") !== "format,id,manifest,manifestSha256,version" || marker.format !== "omni-portable-launcher" || marker.version !== 1 || marker.manifest !== PORTABLE_MANIFEST || typeof marker.id !== "string" || /^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/.exec(marker.id)?.[0] !== marker.id || typeof marker.manifestSha256 !== "string" || /^[a-f0-9]{64}$/.exec(marker.manifestSha256)?.[0] !== marker.manifestSha256) throw new Error("The portable marker has an unsupported shape.");
  const userDataRoot = join(root, "data"), brainRoot = join(userDataRoot, "brains");
  if (platform !== "win32") {
    assertStablePortableLaunch(root, marker.id, runtimeSlot, product.productName);
    for (const directory of [userDataRoot, brainRoot, join(brainRoot, ".blobs")]) {
      try { if (!lstatSync(directory).isDirectory()) throw new Error("Portable data must use real directories, not symlinks."); }
      catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; }
    }
  }
  const locationSha256 = createHash("sha256").update(platform === "win32" ? root.toLocaleLowerCase() : root).digest("hex");
  const executable = platform === "win32" ? undefined : optionalStat(executablePath);
  return { root, userDataRoot, brainRoot, platform, productName: product.productName,
    deviceDataRoot: join(input.installedUserDataRoot, "portable-devices", marker.id, locationSha256),
    workspaceId: marker.id, manifestSha256: marker.manifestSha256, locationSha256, ...(runtimeSlot ? { runtimeSlot } : {}),
    ...(executable ? { runtimeExecutableIdentity: [executable.dev, executable.ino, executable.size, executable.mtimeNs, executable.ctimeNs].join(":") } : {}) };
}

/** A launch that waited across the atomic switch must not open saved data with the old code. */
export function assertPortableLaunchStillCurrent(expected: PortableBootstrap, input: Parameters<typeof readPortableBootstrap>[0]): void {
  if (expected.platform === "win32") return;
  const actual = readPortableBootstrap(input);
  if (!actual || actual.root !== expected.root || actual.workspaceId !== expected.workspaceId || actual.manifestSha256 !== expected.manifestSha256 ||
      actual.runtimeSlot !== expected.runtimeSlot || actual.runtimeExecutableIdentity !== expected.runtimeExecutableIdentity) {
    throw new Error("The portable runtime changed during launch. Open the current workspace again.");
  }
}
