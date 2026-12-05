import { lstat, realpath } from "node:fs/promises";
import { join } from "node:path";
import type { PortableWorkspaceManifest } from "../shared/portableWorkspace";
import type { PortableBootstrap } from "./portableBootstrap";
import { portableContains, portableFile, portableReadJson, type PortableIoHooks } from "./portableWorkspaceFiles";
import { PORTABLE_RUNTIME_CONTROL, isPortableRuntimeSlot, portableProductIdentity } from "./portableRuntimeNative.mjs";

export const portableRuntimeTransitionFormat = "omni-portable-runtime-transition";
export const portableRuntimeAuthorityName = "portable-runtime-authority.json";
type NativeRuntime = PortableWorkspaceManifest["runtime"];
export interface PortableRuntimeRelease { appVersion: string; sourceCommit: string; archiveSha256: string }
export interface PortableRuntimeSeal {
  slot: string | null;
  receiptSha256: string;
  runtime: NativeRuntime;
  release?: PortableRuntimeRelease;
}
export interface PortableRuntimeTransition {
  format: typeof portableRuntimeTransitionFormat;
  version: 1;
  workspaceId: string;
  manifestSha256: string;
  platform: "linux" | "darwin";
  previous: PortableRuntimeSeal;
  replacement: PortableRuntimeSeal & { release: PortableRuntimeRelease };
}

const record = (value: unknown): value is Record<string, unknown> => Boolean(value && typeof value === "object" && !Array.isArray(value));
const exact = (value: Record<string, unknown>, keys: string) => Object.keys(value).sort().join(",") === keys;
const matches = (value: unknown, pattern: RegExp): value is string => typeof value === "string" && pattern.exec(value)?.[0] === value;
const sha = /^[a-f0-9]{64}$/;
const arch = (value: unknown) => value === "x64" || value === "arm64";

function seal(value: unknown, platform: "linux" | "darwin", replacement: boolean, productName?: string): PortableRuntimeSeal {
  if (!record(value) || !exact(value, value.release === undefined ? "receiptSha256,runtime,slot" : "receiptSha256,release,runtime,slot") ||
      (value.slot !== null && (platform !== "linux" || !isPortableRuntimeSlot(value.slot))) ||
      (replacement && platform === "linux" && value.slot === null) || !matches(value.receiptSha256, sha) ||
      !record(value.runtime) || !exact(value.runtime, "architecture,executable,files,platform,workerArchitecture") ||
      value.runtime.platform !== platform || !arch(value.runtime.architecture) || value.runtime.workerArchitecture !== value.runtime.architecture ||
      !Array.isArray(value.runtime.files) || !value.runtime.files.length || value.runtime.files.length > 100_000) {
    throw new Error("The portable runtime transition has an invalid seal.");
  }
  const product = portableProductIdentity(productName);
  const expectedExecutable = platform === "darwin" ? `${product.macApp}/${product.macExe}` : product.linuxExe;
  if (value.runtime.executable !== expectedExecutable) throw new Error("The portable runtime transition changes the launcher identity.");
  if (replacement || value.release !== undefined) {
    const release = value.release;
    if (!record(release) || !exact(release, "appVersion,archiveSha256,sourceCommit") ||
        !matches(release.appVersion, /^\d{1,6}\.\d{1,6}\.\d{1,6}$/) ||
        !matches(release.sourceCommit, /^[a-f0-9]{40}$/) || !matches(release.archiveSha256, sha)) {
      throw new Error("The portable runtime transition lacks an exact release identity.");
    }
  }
  return value as unknown as PortableRuntimeSeal;
}

export async function readPortableRuntimeTransition(boot: PortableBootstrap, io: PortableIoHooks):
  Promise<{ transition: PortableRuntimeTransition; sha256: string } | undefined> {
  if (boot.platform === "win32") return undefined;
  const control = join(boot.root, PORTABLE_RUNTIME_CONTROL);
  const inspect = async (path: string) => lstat(path).catch(error => {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
    throw error;
  });
  const directory = await inspect(control);
  if (!directory) return undefined;
  if (!directory.isDirectory() || directory.isSymbolicLink() || (directory.mode & 0o077) !== 0 ||
      (process.getuid && directory.uid !== process.getuid())) throw new Error("Portable runtime transition storage is not private.");
  const info = await inspect(join(control, "transition.json"));
  if (!info) return undefined;
  if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1 || info.size > 32 * 1024 * 1024 ||
      (info.mode & 0o077) !== 0 || info.uid !== directory.uid) throw new Error("Portable runtime transition storage is unsafe.");
  const device = await inspect(boot.deviceDataRoot), authorityInfo = await inspect(join(boot.deviceDataRoot, portableRuntimeAuthorityName));
  if (!authorityInfo) return undefined; // Only the exact immutable original seal can boot without local authority.
  if (!device?.isDirectory() || !authorityInfo.isFile() || authorityInfo.nlink !== 1 || authorityInfo.size > 4096 ||
      process.getuid && (device.uid !== process.getuid() || authorityInfo.uid !== process.getuid()) ||
      (device.mode & 0o022) !== 0 || (authorityInfo.mode & 0o077) !== 0) throw new Error("The portable runtime authority is unsafe.");
  const deviceRoot = await realpath(boot.deviceDataRoot), workspaceRoot = await realpath(boot.root);
  const fold = (path: string) => boot.platform === "darwin" ? path.toLowerCase() : path;
  if (portableContains(fold(workspaceRoot), fold(deviceRoot)) || portableContains(fold(deviceRoot), fold(workspaceRoot))) {
    throw new Error("The portable runtime authority is not independent of the workspace.");
  }
  const authority = await portableReadJson<unknown>(boot.deviceDataRoot, portableRuntimeAuthorityName, io);
  if (!record(authority) || !exact(authority, "format,locationSha256,manifestSha256,transitionSha256s,version,workspaceId") ||
      authority.format !== "omni-portable-runtime-authority" || authority.version !== 1 ||
      authority.workspaceId !== boot.workspaceId || authority.manifestSha256 !== boot.manifestSha256 ||
      authority.locationSha256 !== boot.locationSha256 || !Array.isArray(authority.transitionSha256s) ||
      !authority.transitionSha256s.length || authority.transitionSha256s.length > 2 ||
      authority.transitionSha256s.some(value => !matches(value, sha))) throw new Error("The portable runtime authority is not bound to this device and workspace.");
  const descriptor = await portableFile(control, "transition.json", io);
  if (!authority.transitionSha256s.includes(descriptor.sha256)) return undefined;
  const value = await portableReadJson<unknown>(control, "transition.json", io, descriptor);
  if (!record(value) || !exact(value, "format,manifestSha256,platform,previous,replacement,version,workspaceId") ||
      value.format !== portableRuntimeTransitionFormat || value.version !== 1 || value.workspaceId !== boot.workspaceId ||
      value.manifestSha256 !== boot.manifestSha256 || value.platform !== boot.platform) {
    throw new Error("The portable runtime transition belongs to another workspace or manifest.");
  }
  const previous = seal(value.previous, boot.platform, false, boot.productName);
  const replacement = seal(value.replacement, boot.platform, true, boot.productName) as PortableRuntimeTransition["replacement"];
  if (previous.receiptSha256 === replacement.receiptSha256 || previous.slot !== null && previous.slot === replacement.slot) {
    throw new Error("The portable runtime transition cannot distinguish its previous and replacement runtimes.");
  }
  return { sha256: descriptor.sha256, transition: { format: portableRuntimeTransitionFormat, version: 1, workspaceId: boot.workspaceId,
    manifestSha256: boot.manifestSha256, platform: boot.platform, previous, replacement } };
}

/** The executing runtime selects its own exact seal; a crash-state flag cannot admit another package. */
export function selectPortableRuntimeSeal(boot: PortableBootstrap, base: NativeRuntime, receiptSha256: string,
  transition?: PortableRuntimeTransition): PortableRuntimeSeal {
  const slot = boot.runtimeSlot ?? null;
  if (!transition && slot === null) return { slot, receiptSha256, runtime: base };
  const actual = transition && [transition.previous, transition.replacement]
    .find(candidate => candidate.slot === slot && candidate.receiptSha256 === receiptSha256);
  if (!actual) throw new Error("The running portable runtime has no matching transition seal.");
  if (actual.runtime.architecture !== base.architecture || actual.runtime.workerArchitecture !== base.workerArchitecture ||
      !actual.release && JSON.stringify(actual.runtime) !== JSON.stringify(base)) {
    throw new Error("The portable runtime transition does not preserve the sealed workspace architecture or original inventory.");
  }
  return actual;
}
