import { execFile } from "node:child_process";
import { lstatSync } from "node:fs";
import { realpath } from "node:fs/promises";
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { promisify } from "node:util";
import type { IpcMain, IpcMainInvokeEvent } from "electron";
import { IPC } from "../shared/ipc";
import { isPortableWorkspaceUpdateMode, type DesktopUpdateCandidate, type DesktopUpdateMode, type DesktopUpdateService, type PreparedDesktopUpdate } from "./desktopUpdates";
import { prepareWindowsPortableUpdate } from "./desktopUpdateWindowsPortable";
import { preparePosixDesktopUpdate } from "./desktopUpdatePosix";
import { portableProductIdentity } from "./portableRuntimeNative.mjs";

export function desktopUpdateMode(input: { packaged: boolean; platform: string; executable: string; portableWorkspace: boolean; appImage?: string; productName?: string }): DesktopUpdateMode | undefined {
  if (!input.packaged) return;
  const product = portableProductIdentity(input.productName);
  // Marked POSIX workspaces use a separate sealed-runtime transaction.
  if (input.platform === "darwin") return input.portableWorkspace ? "mac-portable-workspace" : "mac";
  if (input.platform === "win32") {
    if (input.portableWorkspace) return "windows-portable";
    // The same Electron binary ships in the ZIP and NSIS. Only the installer
    // adds the uninstaller; do not funnel a clean ZIP through a system install.
    try {
      const uninstaller = lstatSync(join(dirname(input.executable), `Uninstall ${product.windowsExe}`));
      if (uninstaller.isFile() && !uninstaller.isSymbolicLink()) return "windows-installed";
    } catch { /* Clean ZIP. */ }
    return "windows-portable";
  }
  if (input.platform === "linux") {
    if (input.portableWorkspace) return "linux-portable-workspace";
    if (input.appImage && isAbsolute(input.appImage)) return "linux-appimage";
    if (input.executable.startsWith(`${sep}opt${sep}${product.productName}${sep}`)) return "linux-managed";
    if (input.executable.startsWith(`${sep}run${sep}media${sep}`)) return "linux-portable";
    if (["bin", "usr", "opt", "snap", "var", "lib", "run", "nix"].some(name => input.executable.startsWith(`${sep}${name}${sep}`))) return;
    return "linux-portable";
  }
}

async function canonicalExistingParent(path: string): Promise<string> {
  try { return await realpath(path); }
  catch (error) {
    const parent = dirname(path);
    if ((error as NodeJS.ErrnoException).code !== "ENOENT" || parent === path) throw error;
    return join(await canonicalExistingParent(parent), basename(path));
  }
}

export async function assertDesktopUpdateKeepsSavedData(mode: DesktopUpdateMode, executable: string, protectedRoots: readonly string[]): Promise<void> {
  if (mode === "linux-appimage") return; // An AppImage swap replaces a single regular image file.
  const install = dirname(executable);
  const windows = mode === "windows-installed" || mode === "windows-portable";
  const changed = windows ? [join(install, "resources"), join(install, "locales")]
    : [mode === "mac" || mode === "mac-manual" ? dirname(dirname(install)) : install];
  const normalize = async (path: string) => {
    const canonical = await canonicalExistingParent(resolve(path));
    return process.platform === "win32" || process.platform === "darwin" ? canonical.toLowerCase() : canonical;
  };
  const includes = (root: string, child: string) => {
    const path = relative(root, child);
    return !path || (path !== ".." && !path.startsWith(`..${sep}`) && !isAbsolute(path));
  };
  const roots = await Promise.all(protectedRoots.map(normalize));
  for (const path of await Promise.all(changed.map(normalize))) {
    if (roots.some(root => includes(path, root) || includes(root, path))) {
      throw new Error("Omni’s saved data is inside the application runtime. The update will not touch those files. Back them up and use a separate application folder.");
    }
  }
}

export async function prepareDesktopUpdateInstall(candidate: DesktopUpdateCandidate, archive: string, host: {
  executable: string; resources: string; parentPid: number; appImage?: string;
  protectedRoots?: readonly string[];
  sealedPortableWorkspace?: boolean;
  prepareSealedRuntime?(candidate: DesktopUpdateCandidate, archive: string): Promise<PreparedDesktopUpdate>;
  openPackage(path: string): Promise<string>;
}): Promise<PreparedDesktopUpdate> {
  if (host.sealedPortableWorkspace && isPortableWorkspaceUpdateMode(candidate.mode) && host.prepareSealedRuntime) {
    return host.prepareSealedRuntime(candidate, archive);
  }
  if (host.sealedPortableWorkspace || isPortableWorkspaceUpdateMode(candidate.mode)) {
    throw new Error("A sealed portable workspace cannot use this update method.");
  }
  const helpers = join(host.resources, "tools");
  const product = portableProductIdentity(candidate.productName);
  const input = { archive, executable: host.executable, version: candidate.version, arch: candidate.arch, parentPid: host.parentPid, productName: product.productName };
  if (host.protectedRoots?.length) await assertDesktopUpdateKeepsSavedData(candidate.mode, host.executable, host.protectedRoots);
  switch (candidate.mode) {
    case "windows-installed":
    case "windows-portable":
      try {
        return await prepareWindowsPortableUpdate({ ...input, sourceCommit: candidate.sourceCommit,
          helperPath: join(helpers, "desktop-update-windows-portable.ps1") });
      } catch (error) {
        if (["EACCES", "EPERM", "EROFS"].includes((error as NodeJS.ErrnoException).code ?? "")) {
          throw new Error("This Windows installation is read-only to Studio. Use the official system installer for an administrator-managed copy.");
        }
        throw error;
      }
    case "mac":
    case "linux-appimage":
    case "linux-portable": return preparePosixDesktopUpdate({ ...input, mode: candidate.mode, appImage: host.appImage,
      helperPath: join(helpers, "desktop-update-posix.cjs") });
    case "mac-manual":
    case "linux-managed": return {
      discard: async () => undefined,
      launch: async () => {
        if (candidate.mode === "mac-manual") await promisify(execFile)("/usr/bin/xattr",
          ["-w", "com.apple.quarantine", `0081;${Math.floor(Date.now() / 1000).toString(16)};${product.productName};`, archive],
          { timeout: 10_000, maxBuffer: 8192 });
        const error = await host.openPackage(archive);
        if (error) throw new Error("No system installer could open this update. Use the official release page instead.");
      }
    };
  }
}

export function registerDesktopUpdatesIpc(input: { ipc: Pick<IpcMain, "handle" | "removeHandler">;
  requireTrustedSender(event: IpcMainInvokeEvent): void; service: DesktopUpdateService;
  confirmInstall(state: ReturnType<DesktopUpdateService["get"]>): Promise<boolean> }): () => void {
  const channels = IPC.desktopUpdates;
  const handlers = {
    [channels.get]: () => input.service.get(),
    [channels.check]: () => input.service.check(),
    [channels.download]: () => input.service.download(),
    [channels.savePackage]: () => input.service.savePackage(),
    [channels.install]: async () => {
      const state = input.service.get();
      if (state.phase !== "ready" || state.portablePackage && !state.portableInPlace || !await input.confirmInstall(state)) return input.service.get();
      return input.service.install();
    },
    [channels.setAutomatic]: (enabled: unknown) => {
      if (typeof enabled !== "boolean") throw new Error("Invalid automatic-check setting.");
      return input.service.setAutomatic(enabled);
    }
  };
  for (const [channel, handler] of Object.entries(handlers)) input.ipc.handle(channel, (event, ...args: unknown[]) => {
    input.requireTrustedSender(event);
    if (args.length !== (channel === channels.setAutomatic ? 1 : 0)) throw new Error("Unexpected desktop update request arguments.");
    return handler(args[0]);
  });
  return () => { for (const channel of Object.keys(handlers)) input.ipc.removeHandler(channel); };
}
