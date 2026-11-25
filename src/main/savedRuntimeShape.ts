/** Read the saved geometry without loading a neural model or accepting a renderer shape. */
import { join } from "node:path";
import type { BrainConfig } from "../shared/types";
import { validateNativeArchitectureDescriptor } from "./nativeCoreInventory";
import { validateStandardNativeArchitectureDescriptor } from "./standardNativeArchitecture";
import { validateBasicNativeArchitectureDescriptor } from "./basicNativeArchitecture";
import { validateBasicConnectedArchitectureDescriptor } from "./basicConnectedArchitecture";
import { readWholeBrainCatalogMetadata, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";

export async function savedRuntimeShape(brainDirectory: string, brainId: string, fallback: BrainConfig,
  options: WholeBrainCatalogReadOptions = {}):
Promise<Pick<BrainConfig, "workingMemorySlots" | "nativeArchitecture">> {
  const path = join(brainDirectory, "engine", "brain.json");
  let value: unknown;
  try { ({ value } = await readWholeBrainCatalogMetadata(path, options)); } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") {
      return { workingMemorySlots: fallback.workingMemorySlots, nativeArchitecture: fallback.nativeArchitecture };
    }
    throw error;
  }
  const metadata = value as Record<string, unknown>;
  if (typeof metadata !== "object" || metadata === null || Array.isArray(metadata)) throw new Error("Saved neural geometry metadata is invalid.");
  if (metadata.brain_id !== undefined && metadata.brain_id !== brainId) throw new Error("Saved neural geometry belongs to a different brain.");
  if (metadata.format === "omni-engine-unmaterialized") {
    return { workingMemorySlots: fallback.workingMemorySlots, nativeArchitecture: fallback.nativeArchitecture };
  }
  const raw = metadata.config;
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
    if (metadata.format !== "omni-engine-unmaterialized") throw new Error("Saved neural geometry has no configuration.");
    return { workingMemorySlots: fallback.workingMemorySlots, nativeArchitecture: fallback.nativeArchitecture };
  }
  const config = raw as Record<string, unknown>;
  const slots = config.working_memory_slots ?? fallback.workingMemorySlots;
  if (typeof slots !== "number" || !Number.isSafeInteger(slots) || slots < 1) throw new Error("Saved neural workspace geometry is invalid.");
  const native = config.native_architecture as Record<string, unknown> | undefined;
  const descriptor = native === undefined ? undefined : native?.formatVersion === 7
    ? validateBasicConnectedArchitectureDescriptor(native) : native?.formatVersion === 6
    ? validateBasicNativeArchitectureDescriptor(native) : native?.formatVersion === 5
      ? validateStandardNativeArchitectureDescriptor(native) : validateNativeArchitectureDescriptor(native);
  if (descriptor && descriptor.formatVersion !== 6 && descriptor.formatVersion !== 7 && descriptor.shape.workingMemoryItems !== slots) throw new Error("Saved native descriptor and workspace geometry disagree.");
  // Basic's born latent-table geometry is immutable; current operational
  // working capacity may change. Actual Basic MSS census validates the saved
  // current owner inventory before any resource plan is issued.
  return { workingMemorySlots: slots, nativeArchitecture: descriptor };
}
