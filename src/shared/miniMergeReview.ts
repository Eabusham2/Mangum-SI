import type { BrainDocument, StandardHardwareTier } from "./types";

const tiers = ["micro", "personal", "gpu", "workstation"] as const;

export interface MiniMergeReview {
  hardwareTier: StandardHardwareTier;
  workingMemorySlots: number;
  contextWindowTokens: number;
  suggestedStoragePoolBytes: number;
  connectedParents?: true;
  mixedParents?: true;
}

/** Display-only. Main independently checks these values against the frozen native checkpoints. */
export function miniMergeReview(parents: readonly BrainDocument[]): MiniMergeReview {
  if (parents.length < 2 || new Set(parents.map(parent => parent.id)).size !== parents.length) {
    throw new Error("Select at least two distinct Mini parents.");
  }
  let tier = 0, workingMemorySlots = 0, contextWindowTokens = Infinity, suggestedStoragePoolBytes = 0;
  const versions = new Set<number>(), leaves = new Set<string>();
  const parentIds = new Set(parents.map(parent => parent.id.toUpperCase()));
  for (const parent of parents) {
    const { config } = parent, native = config.nativeArchitecture;
    if (parent.readiness.state !== "ready" || config.runtime !== "adaptive-core" || config.architectureChoice !== "mini" ||
      (native?.formatVersion !== 8 && native?.formatVersion !== 9) || native.architectureChoice !== "mini" ||
      native.formatVersion === 9 && (!Array.isArray(native.regions) || native.regions.length < 2 ||
        native.regions.some(region => !region || typeof region.sourceId !== "string"))) {
      throw new Error("Choose ready original Mini brains or connected Mini brains with exact saved LittleBit state.");
    }
    versions.add(native.formatVersion);
    if (native.formatVersion === 9) for (const region of native.regions) {
      const owner = region.sourceId.toUpperCase();
      if (leaves.has(owner) || parentIds.has(owner)) throw new Error("These connected Mini brains share a retained region owner.");
      leaves.add(owner);
    }
    const index = tiers.indexOf(native.hardwareTier), slots = native.formatVersion === 9 ? config.workingMemorySlots : native.shape.workingMemoryItems;
    const context = config.contextWindowTokens;
    if (index < 0 || !Number.isSafeInteger(slots) || slots < 1 || !Number.isSafeInteger(context) || context < 8 ||
      !Number.isSafeInteger(config.storagePoolBytes) || config.storagePoolBytes < 0) {
      throw new Error("The saved Mini settings could not be read for merge review.");
    }
    tier = Math.max(tier, index);
    workingMemorySlots += slots;
    contextWindowTokens = Math.min(contextWindowTokens, context);
    suggestedStoragePoolBytes += config.storagePoolBytes;
  }
  if (!Number.isSafeInteger(workingMemorySlots) || !Number.isSafeInteger(suggestedStoragePoolBytes)) {
    throw new Error("The selected Mini parents exceed the supported merge review totals.");
  }
  return { hardwareTier: tiers[tier]!, workingMemorySlots, contextWindowTokens, suggestedStoragePoolBytes,
    ...(versions.has(9) ? { connectedParents: true } : {}), ...(versions.size > 1 ? { mixedParents: true } : {}) };
}
