import { createRequire } from "node:module";
import { isAbsolute, join } from "node:path";

export interface PosixDesktopUpdateInput {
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

// The bundled helper is independent of app.asar so that it can finish after
// the running package is renamed. This type also describes the OS test seam.
interface PosixHelper {
  preparePosixUpdate(input: PosixDesktopUpdateInput, host?: {
    platform?: NodeJS.Platform; home?: string; appDir?: string; removableRoots?: string[];
    run?: (executable: string, args: string[], options?: { scratch?: string }) => Promise<{ stdout: string; stderr: string }>;
  }): Promise<PreparedPosixDesktopUpdate>;
  runPosixUpdate(stage: string, host?: {
    platform?: NodeJS.Platform; home?: string; appDir?: string;
    waitForExit?: (pid: number) => Promise<void>;
    link?: (from: string, to: string) => Promise<void>;
    relaunch?: (executable: string, mode: PosixDesktopUpdateInput["mode"]) => Promise<void>;
    run?: (executable: string, args: string[], options?: { scratch?: string }) => Promise<{ stdout: string; stderr: string }>;
  }): Promise<void>;
  relaunchPosix(executable: string, mode: PosixDesktopUpdateInput["mode"]): Promise<void>;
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

export type { PosixHelper };
