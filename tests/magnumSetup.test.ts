import { describe, expect, it } from "vitest";
import { magnumSetupConfig, magnumSetupRequest } from "../src/renderer/src/magnumSetup";
import type { HardwareProfile, WorkingMemoryResourcePlan } from "../src/shared/types";

const hardware = { recommendedTier: "personal", gpu: { available: true } } as HardwareProfile;
const plan = {
  allowed: true, blockers: [], nativeArchitecture: { formatVersion: 6 }, selectedItems: 64,
  context: { selectedTokens: 2048 },
  resources: { configuredMemorySpillBytes: 200, sharedStoragePoolBytes: 300, storagePoolMode: "auto" },
  offload: { residentMemoryItems: 32, estimatedSlowdownPercent: 0, benchmark: { storageBytesPerSecond: 400 } }
} as unknown as WorkingMemoryResourcePlan;

describe("Magnum automatic setup", () => {
  it("sizes only the lightweight base and chosen guidance, without restoring optional datasets", () => {
    expect(magnumSetupRequest(hardware, 123)).toEqual({ architectureChoice: "basic", hardwareTier: "personal",
      personalized: false, mode: "auto", systemRamMode: "auto", storagePoolMode: "auto",
      acceleratorAvailable: true, trainingSourceBytes: 123 });
  });
  it("keeps continuous native learning and uses the current measured allocation", () => {
    const config = magnumSetupConfig("  Iris  ", plan);
    expect(config).toMatchObject({ name: "Iris", architectureChoice: "basic", personalized: false,
      onlineLearning: true, retainSourceText: false, idleCognition: true, recursiveImprovement: true,
      workingMemoryMode: "auto", systemRamMode: "auto", storagePoolMode: "auto",
      contextWindowTokens: 2048, workingMemorySlots: 64, storagePoolBytes: 300 });
  });
  it("does not build from a denied or wrong-architecture plan", () => {
    expect(() => magnumSetupConfig("Iris", { ...plan, allowed: false, blockers: ["More space needed"] })).toThrow("More space needed");
    expect(() => magnumSetupConfig("Iris", { ...plan, nativeArchitecture: { formatVersion: 3 } } as WorkingMemoryResourcePlan)).toThrow(/changed|match/i);
    expect(() => magnumSetupConfig("  ", plan)).toThrow(/name/i);
  });
});
