/** Product-policy/planner DATA only, not a model, fit or integration proof. */
import { describe, expect, it } from "vitest";
import { basicArchitectureReadiness, basicArchitecturePublicReady } from "../src/shared/basicReadiness";
import { standardArchitectureReadiness, standardArchitecturePublicReady, standardArchitectureLifecycleVerified } from "../src/shared/standardReadiness";
import { ULTRA_WORKSTATION_READINESS, requireUltraWorkstationReady } from "../src/shared/ultraReadiness";
import { basicRamFirstNativeArchitectureProfile, standardRamFirstNativeArchitectureProfile } from "../src/main/omniArchitectureProfile";
import { GIB, planWorkingMemory } from "../src/main/resourcePlanner";
import { requireWorkingMemoryPlanRequest } from "../src/main/resourcePlanRequest";

const sizing = { hardwareTier: "personal" as const, workingMemoryItems: 32, selectedSystemRamBudgetBytes: 4 * GIB,
  runtimeBaselineReserveBytes: 128 * 1024 ** 2, selectedStoragePoolBytes: 8 * GIB,
  measuredStorageBytesPerSecond: 40 * 1024 ** 2, estimatedTrainingSourceBytes: 0, acceleratorAvailable: false,
  baselineContextTokens: 2048 };

describe("NEW normal architecture availability without fabricated verification", () => {
  it("enables the three normal choices while retaining unverified acceptance records", () => {
    expect(basicArchitecturePublicReady()).toBe(true);
    expect(standardArchitecturePublicReady()).toBe(true);
    expect(() => requireUltraWorkstationReady()).not.toThrow();
    expect(basicArchitectureReadiness()).toMatchObject({ wholeLifecycleAccepted: false, acceptedSourceSha256: null });
    expect(standardArchitectureReadiness()).toMatchObject({ acceptedSharedMechanisms: 0, wholeLifecycleAccepted: false, acceptedSourceSha256: null });
    expect(standardArchitectureLifecycleVerified()).toBe(false);
    expect(ULTRA_WORKSTATION_READINESS).toMatchObject({ publicAvailability: "available", acceptedMechanisms: 0,
      crossCuttingAccepted: false, acceptedSourceSha256: null, automaticRecommendation: false });
    expect(requireWorkingMemoryPlanRequest({ mode: "auto", hardwareTier: "ultra-workstation", ready: true }))
      .not.toHaveProperty("ready");
    expect(() => requireWorkingMemoryPlanRequest({ mode: "invalid", hardwareTier: "ultra-workstation", ready: true })).toThrow();
  });

  it("does not turn enabled policy into Basic or Standard integration qualification", () => {
    const basic = basicRamFirstNativeArchitectureProfile({ ...sizing, architectureChoice: "basic" });
    const standard = standardRamFirstNativeArchitectureProfile(sizing);
    expect(basic.nativeArchitecture.sizing).toMatchObject({ publicArchitectureAvailable: true, deviceFitVerified: false, fullIntegrationVerified: false });
    expect(standard.nativeArchitecture.sizing.fullSharedLifecycleQualified).toBe(false);
  });

  it("removes only the Basic policy blocker and preserves actual resource refusals", () => {
    const profile = basicRamFirstNativeArchitectureProfile({ ...sizing, architectureChoice: "basic" });
    const plan = planWorkingMemory({ request: { mode: "manual", requestedContextTokens: "2048", requestedItems: "32",
      systemRamMode: "manual", systemRamSharePercent: 1 },
      resources: { totalMemoryBytes: 128 * 1024 ** 2, availableMemoryBytes: 32 * 1024 ** 2,
        diskTotalBytes: 64 * GIB, diskFreeBytes: 32 * GIB },
      benchmark: { measuredAt: "2026-11-02T00:00:00Z", sampleBytes: 1024,
        memoryBytesPerSecond: GIB, storageBytesPerSecond: 40 * 1024 ** 2, cacheHit: true },
      hardwareTier: "personal", modelBytes: profile.residentInferenceStateBytes, architectureProfile: profile,
      allowStorageSpill: false });
    expect(plan.allowed).toBe(false);
    expect(plan.blockers.length).toBeGreaterThan(0);
    expect(plan.blockers.some(value => /disabled|not available|integration|lifecycle acceptance/i.test(value))).toBe(false);
  });
});
