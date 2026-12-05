import { createPresetConfig, type BrainConfig, type HardwareProfile, type WorkingMemoryPlanRequest,
  type WorkingMemoryResourcePlan } from "../../shared/types";

/** The consumer setup uses the existing small Basic birth, not a new model format. */
export function magnumSetupRequest(hardware: HardwareProfile, guidanceBytes = 0): WorkingMemoryPlanRequest {
  return { architectureChoice: "basic", hardwareTier: hardware.recommendedTier, personalized: false,
    mode: "auto", systemRamMode: "auto", storagePoolMode: "auto",
    acceleratorAvailable: hardware.gpu.available, trainingSourceBytes: guidanceBytes };
}

export function magnumSetupConfig(name: string, plan: WorkingMemoryResourcePlan): BrainConfig {
  if (!name.trim()) throw new Error("Give your AI a name.");
  if (!plan.allowed) throw new Error(plan.blockers.join(" ") || "Your device needs more available memory or storage.");
  if (plan.nativeArchitecture?.formatVersion !== 6) throw new Error("The device plan changed. Check the device again.");
  return { ...createPresetConfig("whole-brain", name.trim()), name: name.trim(), architectureChoice: "basic",
    runtime: "adaptive-core", personalized: false, onlineLearning: true, retainSourceText: false,
    recursiveImprovement: true, idleCognition: true, workingMemoryMode: "auto", systemRamMode: "auto",
    systemRamSharePercent: 0, storagePoolMode: "auto", extendedWorkingMemory: false,
    workingMemorySlots: plan.selectedItems, contextWindowTokens: plan.context.selectedTokens,
    memoryOffloadBytes: plan.resources.configuredMemorySpillBytes,
    memoryResidentItems: plan.offload.residentMemoryItems,
    memoryOffloadSlowdownPercent: plan.offload.estimatedSlowdownPercent,
    storagePoolBytes: plan.resources.sharedStoragePoolBytes,
    storageBytesPerSecond: plan.offload.benchmark.storageBytesPerSecond };
}
