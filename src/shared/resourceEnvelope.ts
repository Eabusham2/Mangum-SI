import type { BrainConfig, SystemRamMode, WorkingMemoryResourcePlan } from "./types";

/** One mapping for both the existing settings panel and permissioned chat review. */
export function reviewedResourceEnvelope(config: BrainConfig, plan: WorkingMemoryResourcePlan,
  systemRamMode: SystemRamMode, systemRamSharePercent: number): BrainConfig {
  const ramShare = systemRamMode === "manual" ? Math.max(30, Math.min(100, Math.round(systemRamSharePercent))) : 0;
  if (config.nativeArchitecture?.formatVersion === 9) {
    // A retained graph owns its context and spill grant. Settings only
    // persists preferences; every cold Load reviews the exact region map.
    return { ...config, systemRamMode, systemRamSharePercent: ramShare,
      storagePoolMode: plan.resources.storagePoolMode, storagePoolBytes: plan.resources.sharedStoragePoolBytes };
  }
  return {
    ...config,
    workingMemorySlots: config.workingMemorySlots,
    contextWindowTokens: plan.context.selectedTokens,
    workingMemoryMode: plan.mode,
    extendedWorkingMemory: plan.mode === "extended",
    memoryOffloadBytes: plan.resources.configuredMemorySpillBytes,
    contextOffloadBudgetBytes: plan.context.evidence?.contextOffloadBudgetBytes ?? config.contextOffloadBudgetBytes ?? 0,
    memoryResidentItems: Math.max(1, Math.min(config.workingMemorySlots, plan.offload.residentMemoryItems)),
    memoryOffloadSlowdownPercent: plan.offload.estimatedSlowdownPercent,
    systemRamMode,
    systemRamSharePercent: ramShare,
    storagePoolMode: plan.resources.storagePoolMode,
    storagePoolBytes: plan.resources.sharedStoragePoolBytes,
    storageBytesPerSecond: plan.offload.benchmark.storageBytesPerSecond
  };
}
