import { isAbsolute } from "node:path";
import type { BrainConfig } from "../shared/types";
import { validateDeviceResourceSettings } from "./deviceResourcePlan";

/** The merge uses CPU/primary only. A fresh picker selection is a separate
 * destination preference for the existing cold-context planner on Load. */
export function checkedMiniMergeDestinationResources(config: BrainConfig, selectionId: unknown) {
  const settings = config.deviceResources === undefined ? undefined : validateDeviceResourceSettings(config.deviceResources);
  const directories = settings?.storageDirectories ?? [];
  if (directories.length > 32 || directories.some(path => !isAbsolute(path) || path.length > 4096))
    throw new Error("Choose valid destination spill drives.");
  if (directories.length > 0) {
    if (settings?.allowStorageSpill !== true || typeof selectionId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$/.test(selectionId))
      throw new Error("Choose destination spill drives locally; parent drive permissions are not inherited.");
  } else if (settings?.allowStorageSpill || selectionId !== undefined) {
    throw new Error("A Mini destination spill selection requires its exact reviewed drives.");
  }
  if (settings?.autoIncreaseStorage) throw new Error("Mini merge keeps the reviewed storage ceiling.");
  return settings;
}
