import { join, resolve } from "node:path";
import { PRODUCT_DATA_DIRECTORY, PRODUCT_DATA_ENVIRONMENT_VARIABLE } from "../shared/productBrand";

/** Resolve before Electron captures userData, session data, or device-owned state. */
export function resolveProductUserDataRoot(
  appDataPath: string,
  platform: NodeJS.Platform = process.platform,
  environment: Readonly<Record<string, string | undefined>> = process.env
): string {
  const override = environment[PRODUCT_DATA_ENVIRONMENT_VARIABLE]?.trim();
  if (override) return resolve(override);
  const windowsLocal = environment.LOCALAPPDATA?.trim();
  const base = platform === "win32" && windowsLocal ? windowsLocal : appDataPath;
  return join(resolve(base), PRODUCT_DATA_DIRECTORY);
}
