import { execFile } from "node:child_process";
import { randomUUID } from "node:crypto";
import { cp, lstat, mkdir, readdir, realpath, rm } from "node:fs/promises";
import { createRequire } from "node:module";
import { isAbsolute, join } from "node:path";
import { promisify } from "node:util";
import type { DesktopUpdateCandidate } from "./desktopUpdates";
import type { PortableBootstrap } from "./portableBootstrap";
import { PORTABLE_RUNTIME_CONTROL, portableLinuxLauncher, portableProductIdentity } from "./portableRuntimeNative.mjs";
import type { PortableRuntimeTransition } from "./portableRuntimeTransition";
import { portableContains, portableDirectoryIdentity, portableOwnsDirectory } from "./portableWorkspaceFiles";
import type { PortableWorkspaceService } from "./portableWorkspaceService";

export interface PosixDesktopUpdateInput {
  productName?: string;
  mode: "mac" | "linux-appimage" | "linux-portable";
  archive: string;
  executable: string;
  appImage?: string;
  helperPath: string;
  version: string;
  arch: string;
  parentPid: number;
}

export interface PreparedPosixDesktopUpdate {
  launch(): Promise<void>;
  discard(): Promise<void>;
}

export interface PortableWorkspaceUpdateInput {
  productName?: string;
  mode: "mac" | "linux-portable";
  archive: string;
  archiveIdentity: string;
  executable: string;
  version: string;
  arch: string;
  signal?: AbortSignal;
}
type PortableRecoveryInput = Omit<PortableWorkspaceUpdateInput, "executable"> & { sourceCommit: string };
interface StagedPortableWorkspaceRuntime {
  directory: string;
  discard(): Promise<void>;
}
type PosixRun = (executable: string, args: string[], options?: { scratch?: string; signal?: AbortSignal }) => Promise<{ stdout: string; stderr: string }>;
interface PortableRuntimeExchangeInput {
  productName?: string;
  root: string; deviceDataRoot: string; locationSha256: string; nativeExchange?: string;
  transition: PortableRuntimeTransition; previousJournalSha256?: string; incoming?: string; launcher?: string;
  executable: string; parentPid: number; helperPath: string;
}

// The bundled helper is independent of app.asar so that it can finish after
// the running package is renamed. This type also describes the OS test seam.
interface PosixHelper {
  preparePosixUpdate(input: PosixDesktopUpdateInput, host?: {
    platform?: NodeJS.Platform; home?: string; appDir?: string; removableRoots?: string[];
    run?: PosixRun;
  }): Promise<PreparedPosixDesktopUpdate>;
  stagePortableWorkspaceRuntime(input: PortableWorkspaceUpdateInput, host?: {
    platform?: NodeJS.Platform; run?: PosixRun;
  }): Promise<StagedPortableWorkspaceRuntime>;
  inspectPortableRuntimeRecovery(input: PortableRecoveryInput, host?: { platform?: NodeJS.Platform }): Promise<boolean>;
  preparePortableRuntimeExchange(input: PortableRuntimeExchangeInput, host?: { platform?: NodeJS.Platform }): Promise<PreparedPosixDesktopUpdate>;
  runPortableRuntimeExchange(path: string, host?: { platform?: NodeJS.Platform; waitForExit?: (pid: number) => Promise<void>;
    relaunch?: (target: string, mode: PosixDesktopUpdateInput["mode"]) => Promise<void>;
    rename?: (source: string, destination: string) => Promise<void>; run?: PosixRun }): Promise<void>;
  runPosixUpdate(stage: string, host?: {
    platform?: NodeJS.Platform; home?: string; appDir?: string;
    waitForExit?: (pid: number) => Promise<void>;
    link?: (from: string, to: string) => Promise<void>;
    relaunch?: (executable: string, mode: PosixDesktopUpdateInput["mode"]) => Promise<void>;
    run?: PosixRun;
  }): Promise<void>;
  relaunchPosix(executable: string, mode: PosixDesktopUpdateInput["mode"], restored?: boolean, productName?: string): Promise<void>;
}

const requireHelper = createRequire(import.meta.url);

export async function preparePosixDesktopUpdate(input: PosixDesktopUpdateInput): Promise<PreparedPosixDesktopUpdate> {
  if (!isAbsolute(input.helperPath) || input.parentPid !== process.pid ||
      (process.resourcesPath && input.helperPath !== join(process.resourcesPath, "tools", "desktop-update-posix.cjs")) ||
      (input.mode === "linux-appimage" && input.appImage !== process.env.APPIMAGE)) {
    throw new Error("The desktop update does not belong to this running installation.");
  }
  const helper = requireHelper(input.helperPath) as PosixHelper;
  return helper.preparePosixUpdate(input);
}

export function stagePortableWorkspaceRuntime(input: PortableWorkspaceUpdateInput, resources: string): Promise<StagedPortableWorkspaceRuntime> {
  if (!isAbsolute(resources) || resources !== process.resourcesPath || input.executable !== process.execPath) {
    throw new Error("The portable update does not belong to this running desktop application.");
  }
  const helper = requireHelper(join(resources, "tools", "desktop-update-posix.cjs")) as PosixHelper;
  return helper.stagePortableWorkspaceRuntime(input);
}

export async function inspectSealedPortableRuntimeRecovery(input: {
  candidate: Readonly<DesktopUpdateCandidate>; archive: string; archiveIdentity: string; resources: string; signal: AbortSignal;
}): Promise<boolean> {
  const { candidate, resources, archive, archiveIdentity } = input;
  const mode = process.platform === "darwin" && candidate.mode === "mac-portable-workspace" ? "mac"
    : process.platform === "linux" && candidate.mode === "linux-portable-workspace" ? "linux-portable" : undefined;
  if (!mode || !isAbsolute(resources) || resources !== process.resourcesPath || candidate.arch !== process.arch) return false;
  const helper = requireHelper(join(resources, "tools", "desktop-update-posix.cjs")) as PosixHelper;
  const signal = AbortSignal.any([input.signal, AbortSignal.timeout(180_000)]);
  return helper.inspectPortableRuntimeRecovery({ mode, archive, archiveIdentity, version: candidate.version,
    arch: candidate.arch, sourceCommit: candidate.sourceCommit, signal, productName: candidate.productName });
}

export async function copyStagedPortableRuntime(source: string, target: string, platform: "darwin" | "linux"): Promise<void> {
  if ((await readdir(target)).length) throw new Error("The reserved portable runtime slot already exists with content.");
  if (platform === "darwin") {
    await promisify(execFile)("/usr/bin/ditto", ["--rsrc", "--extattr", "--qtn", "--noacl", "--nocache", "-X", source, target],
      { timeout: 180_000, maxBuffer: 256 * 1024 });
    return;
  }
  for (const name of await readdir(source)) await cp(join(source, name), join(target, name),
    { recursive: true, force: false, errorOnExist: true, verbatimSymlinks: true });
}

export async function prepareSealedPortableRuntimeUpdate(input: {
  candidate: DesktopUpdateCandidate; archive: string; archiveIdentity: string; resources: string;
  bootstrap: PortableBootstrap; protectedRoots: readonly string[];
  workspace: Pick<PortableWorkspaceService, "sealRuntimeUpdate">;
}): Promise<PreparedPosixDesktopUpdate> {
  const { bootstrap, candidate, resources } = input, mac = bootstrap.platform === "darwin";
  const product = portableProductIdentity(candidate.productName);
  if (bootstrap.platform === "win32" || candidate.mode !== (mac ? "mac-portable-workspace" : "linux-portable-workspace") ||
      bootstrap.platform !== process.platform || resources !== process.resourcesPath ||
      portableProductIdentity(bootstrap.productName).productName !== product.productName) throw new Error("The portable update belongs to a different application.");
  const root = await realpath(bootstrap.root), control = join(root, PORTABLE_RUNTIME_CONTROL);
  const active = mac ? join(root, product.macApp) : join(root, product.linuxExe);
  const fold = (path: string) => mac ? path.toLowerCase() : path;
  for (const protectedRoot of input.protectedRoots) {
    const protectedPath = await realpath(protectedRoot).catch(error => {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return protectedRoot;
      throw error;
    });
    if ([active, control].some(path => portableContains(fold(path), fold(protectedPath)) ||
        portableContains(fold(protectedPath), fold(path)))) throw new Error("Portable runtime replacement overlaps a saved data path.");
  }
  const owned = await lstat(root);
  if (!owned.isDirectory() || (owned.mode & 0o022) !== 0 || owned.uid !== process.getuid?.()) throw new Error("Choose an owned portable workspace on a writable local volume.");
  await mkdir(control, { mode: 0o700 }).catch(error => { if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error; });
  const state = await lstat(control);
  if (!state.isDirectory() || state.dev !== owned.dev || state.uid !== owned.uid || (state.mode & 0o777) !== 0o700) {
    throw new Error("The portable runtime recovery directory is not private and on the same volume.");
  }
  const token = randomUUID(), slot = mac ? null : `slot-${token}`, leaf = mac ? `.omni-next-${token}.app` : undefined;
  const destination = mac ? join(root, leaf!) : join(control, slot!);
  const staged = await stagePortableWorkspaceRuntime({ mode: mac ? "mac" : "linux-portable", archive: input.archive,
    archiveIdentity: input.archiveIdentity, executable: process.execPath, version: candidate.version, arch: candidate.arch,
    productName: product.productName }, resources);
  let owner: Awaited<ReturnType<typeof portableDirectoryIdentity>> | undefined;
  const clean = async () => { if (owner && await portableOwnsDirectory(destination, owner).catch(() => false)) await rm(destination, { recursive: true, force: true }); };
  try {
    await mkdir(destination, { mode: 0o700 }); owner = await portableDirectoryIdentity(destination);
    await copyStagedPortableRuntime(staged.directory, destination, bootstrap.platform);
    const plan = await input.workspace.sealRuntimeUpdate(destination, { platform: bootstrap.platform, architecture: candidate.arch,
      appVersion: candidate.version, sourceCommit: candidate.sourceCommit, archiveSha256: candidate.sha256 }, slot);
    const helperPath = join(resources, "tools", "desktop-update-posix.cjs");
    const helper = requireHelper(helperPath) as PosixHelper;
    const prepared = await helper.preparePortableRuntimeExchange({ ...plan, root, deviceDataRoot: bootstrap.deviceDataRoot,
      locationSha256: bootstrap.locationSha256, nativeExchange: mac ? join(resources, "tools", "omni-portable-exchange") : undefined,
      executable: process.execPath, parentPid: process.pid, helperPath, incoming: leaf, productName: product.productName,
      launcher: slot ? portableLinuxLauncher(slot, product.productName) : undefined });
    return { launch: prepared.launch, discard: async () => { try { await prepared.discard(); } finally { await clean(); } } };
  } catch (error) { await clean().catch(() => {}); throw error; }
  finally { await staged.discard().catch(() => {}); }
}

export type { PosixHelper };
