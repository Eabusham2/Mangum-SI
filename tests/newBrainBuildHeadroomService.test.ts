/** Inert Service control flow only. No directory, saved brain or worker exists. */
import { describe, expect, it, vi } from "vitest";
import { BrainService } from "../src/main/brainService";
import type { BrainRepository } from "../src/main/brainRepository";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import type { ResourcePlanner } from "../src/main/resourcePlanner";
import { DEFAULT_CONFIG, type WorkingMemoryResourcePlan } from "../src/shared/types";

describe("new-build backend headroom before persistence", () => {
  it("refuses a superficially allowed plan with insufficient margin before any create/write/worker action", async () => {
    const create = vi.fn(async () => { throw new Error("Inert persistence boundary must never be reached"); });
    const repository = { root: "/inert/no-brain", configureUltraPortability: vi.fn(), create } as unknown as BrainRepository;
    const request = vi.fn(async () => { throw new Error("No worker is permitted"); });
    const engine = { request } as unknown as EngineSupervisor;
    const plan = {
      allowed: true, blockers: [], resources: { residentFoundationBytes: 100, systemRamBudgetBytes: 109, currentOmniAvailableBytes: 109,
        requiredStoragePoolBytes: 100, sharedStoragePoolBytes: 200, maximumStoragePoolBytes: 1000, storagePoolMode: "manual" },
      context: { evidence: { selectedContextResidentBytes: 0, estimatedResidentMemoryItemBytes: 1, reservedTrainingTransferBytes: 0 } },
      offload: { residentMemoryItems: 0 },
      diskSpace: { diskFreeBytes: 1000, mandatoryReserveBytes: 0, modelBytes: 100, checkpointBytes: 0,
        maximumWorkingMemorySpillBytes: 0, futureGrowthBytes: 0, operationWriteBytes: 0 }
    } as unknown as WorkingMemoryResourcePlan;
    const planner = { plan: vi.fn(async () => plan) } as unknown as ResourcePlanner;
    const service = new BrainService(repository, engine, planner);
    await expect(service.create({ hardwareTier: "personal", personalized: false,
      config: { ...DEFAULT_CONFIG, name: "Inert no-brain headroom check" } })).rejects.toThrow("10% headroom");
    expect(create).not.toHaveBeenCalled();
    expect(request).not.toHaveBeenCalled();
  });
});
