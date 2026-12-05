import { lstatSync, type Stats } from "node:fs";
import { join, resolve } from "node:path";
import { LEGACY_PRODUCT_DATA_IDENTITY, PRODUCT_DATA_DIRECTORY, PRODUCT_DATA_ENVIRONMENT_VARIABLE } from "../shared/productBrand";

export function resolveProductDataOverride(
  environment: Readonly<Record<string, string | undefined>> = process.env
): string | undefined {
  return environment[PRODUCT_DATA_ENVIRONMENT_VARIABLE]?.trim() ||
    environment[LEGACY_PRODUCT_DATA_IDENTITY.environmentVariable]?.trim() || undefined;
}

function existingPath(path: string): Stats | undefined {
  try { return lstatSync(path); }
  catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
  }
}

/** Resolve before Electron captures userData, session data, or device-owned state. */
export function resolveProductUserDataRoot(
  appDataPath: string,
  platform: NodeJS.Platform = process.platform,
  environment: Readonly<Record<string, string | undefined>> = process.env
): string {
  const override = resolveProductDataOverride(environment);
  if (override) return resolve(override);
  const windowsLocal = environment.LOCALAPPDATA?.trim();
  const base = platform === "win32" && windowsLocal ? windowsLocal : appDataPath;
  const current = join(resolve(base), PRODUCT_DATA_DIRECTORY);
  if (existingPath(current)) return current;
  // Reuse only the exact old, account-owned directory. Never migrate, merge,
  // follow a legacy link, or overwrite either identity's saved data.
  const legacy = join(resolve(base), LEGACY_PRODUCT_DATA_IDENTITY.directory);
  const old = existingPath(legacy), uid = process.getuid?.();
  // Windows reports synthetic Unix modes; use the exact per-user application
  // data location there, retaining UID/permission checks on POSIX hosts.
  return old?.isDirectory() && !old.isSymbolicLink() &&
    (uid === undefined || old.uid === uid && (old.mode & 0o022) === 0) ? legacy : current;
}
