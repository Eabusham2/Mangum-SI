import { execFile } from "node:child_process";
import { lstatSync } from "node:fs";
import { realpath } from "node:fs/promises";
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { promisify } from "node:util";
import type { IpcMain, IpcMainInvokeEvent } from "electron";
import { IPC } from "../shared/ipc";
import type { DesktopUpdateCandidate, DesktopUpdateMode, DesktopUpdateService, PreparedDesktopUpdate } from "./desktopUpdates";
import { prepareWindowsPortableUpdate } from "./desktopUpdateWindowsPortable";
import { preparePosixDesktopUpdate } from "./desktopUpdatePosix";

export function desktopUpdateMode(input: { packaged: boolean; platform: string; executable: string; portableWorkspace: boolean; appImage?: string }): DesktopUpdateMode | undefined {
  if (!input.packaged) return;
  if (input.platform === "darwin") return "mac";
  if (input.platform === "win32") {
    if (input.portableWorkspace) return "windows-portable";
    // The same Electron binary ships in the ZIP and NSIS. Only the installer
    // adds the uninstaller; do not funnel a clean ZIP through a system install.
    try {
      const uninstaller = lstatSync(join(dirname(input.executable), "Uninstall Omni AGI Studio.exe"));
      if (uninstaller.isFile() && !uninstaller.isSymbolicLink()) return "windows-installed";
    } catch { /* Clean ZIP. */ }
    return "windows-portable";
  }
  if (input.platform === "linux") {
    if (input.appImage && isAbsolute(input.appImage)) return "linux-appimage";
    if (input.executable.startsWith(`${sep}opt${sep}Omni AGI Studio${sep}`)) return "linux-managed";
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
  openPackage(path: string): Promise<string>;
}): Promise<PreparedDesktopUpdate> {
  const helpers = join(host.resources, "tools");
  const input = { archive, executable: host.executable, version: candidate.version, arch: candidate.arch, parentPid: host.parentPid };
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
          ["-w", "com.apple.quarantine", `0081;${Math.floor(Date.now() / 1000).toString(16)};Omni AGI Studio;`, archive],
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
    [channels.install]: async () => {
      const state = input.service.get();
      if (state.phase !== "ready" || !await input.confirmInstall(state)) return input.service.get();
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
