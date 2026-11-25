import { describe, expect, it, vi } from "vitest";
import { agentResourceMeasurement } from "../src/main/agentResourceMeasurement";
import type { WorkingMemoryResourcePlan } from "../src/shared/types";
import { AgentForkService } from "../src/main/agentForkService";

function input() {
  return { rootBrainId: "main", childIds: ["child"], plan: {
    resources: { residentFoundationBytes: 400, runtimeOverheadBytes: 100, minimumLayerResidencyBytes: 200,
      systemRamBudgetBytes: 2000, safeRamPoolBytes: 4000, availableSafeRamBytes: 900, sharedStoragePoolBytes: 5000, requiredStoragePoolBytes: 1200 },
    context: { evidence: { selectedContextResidentBytes: 50 } },
    offload: { modelSpillBytes: 70, contextSpillBytes: 20, modelOffloadScratchBytes: 10 },
    diskSpace: { projectedAboveReserveBytes: 2000 }
  } as WorkingMemoryResourcePlan,
  residency: { verified: true, sampledAtMs: 1234, familyResidentBytes: 1200, ownerResidentBytes: { main: 300, child: 350, other: 400 } },
  registry: { pendingDeclarations: 0, globalRamCeilingBytes: 1800, sharedHostOverheadBytes: 150,
    activeRuntimeBudgets: [{ brainId: "main", budgetBytes: 1000, mode: "auto" }, { brainId: "child", budgetBytes: 350, mode: "auto" },
      { brainId: "other", budgetBytes: 300, mode: "manual" }] } as Parameters<typeof agentResourceMeasurement>[0]["registry"] };
}
describe("agent family host measurement (pure arithmetic, no runtime)", () => {
  it("includes only exact family owners while charging other brains to global room", () => {
    expect(agentResourceMeasurement(input())).toMatchObject({ rootBrainId: "main", familyResidentBytes: 650,
      childResidentBytes: { child: 350 }, globalHeadroomBytes: 600, physicalHeadroomBytes: 900, allocationBytes: 2000 });
  });
  it("does not double add overhead or count disk spill as RAM", () => {
    const result = agentResourceMeasurement(input());
    expect(result.runtimeDemandBytes).toBe(400); expect(result.contextBytes).toBe(50);
    expect(result.spillDemandBytes).toBe(100); expect(result.spillHeadroomBytes).toBe(2000);
  });
  it("uses only prepared zero ownership for absent, not overlapping, children", () => {
    const value = input(); value.childIds = ["cold"];
    expect(agentResourceMeasurement(value)).toMatchObject({ familyResidentBytes: 300, childResidentBytes: { cold: 0 } });
    value.childIds = ["main"]; expect(() => agentResourceMeasurement(value)).toThrow("repeats");
  });
  it("enforces actual applied spill quotas/pending promises instead of raw disk capacity", () => {
    const value = input(); value.plan.deviceResources = { appliedStorage: { largestSharedPoolBytes: 1000, chargedBytes: 400, pendingBytes: 100,
      groups: [{ memoryGroupId: "drive", ceilingBytes: 800, availableAfterReserveBytes: 350, chargedBytes: 200, pendingBytes: 50, unmaterializedPromiseBytes: 30 }] } } as NonNullable<WorkingMemoryResourcePlan["deviceResources"]>;
    expect(agentResourceMeasurement(value).spillHeadroomBytes).toBe(270);
  });
  it("fails verification on unsettled declarations and preserves the one census timestamp", () => {
    const value = input(); value.registry.pendingDeclarations = 1;
    expect(agentResourceMeasurement(value)).toMatchObject({ verified: false, sampledAtMs: 1234 });
  });
  it("never treats global headroom as negative or grants more than physical room", () => {
    const value = input(); value.registry.globalRamCeilingBytes = 900;
    expect(agentResourceMeasurement(value).globalHeadroomBytes).toBe(0);
    value.registry.globalRamCeilingBytes = null;
    value.registry.activeRuntimeBudgets = [];
    expect(agentResourceMeasurement(value).globalHeadroomBytes).toBe(900);
  });

  it("fails closed when current owner declarations or physical planning data are unavailable", () => {
    const value = input(); delete (value.registry as Partial<typeof value.registry>).activeRuntimeBudgets;
    expect(() => agentResourceMeasurement(value)).toThrow(/native RAM declarations/);
    const noPool = input(); delete (noPool.plan.resources as Partial<typeof noPool.plan.resources>).safeRamPoolBytes;
    expect(() => agentResourceMeasurement(noPool)).toThrow(/safe physical pool/);
  });
});

const GIB = 1024 ** 3;
function resumeInput() {
  const value = input(); value.childIds = [];
  Object.assign(value.plan.resources, { residentFoundationBytes: 2 * GIB, runtimeOverheadBytes: GIB / 2,
    minimumLayerResidencyBytes: GIB / 2, systemRamBudgetBytes: 4 * GIB, safeRamPoolBytes: 16 * GIB,
    availableSafeRamBytes: 8 * GIB, sharedStoragePoolBytes: 100 * GIB, requiredStoragePoolBytes: 0 });
  value.plan.context.evidence.selectedContextResidentBytes = 0;
  Object.assign(value.plan.offload, { modelSpillBytes: 0, contextSpillBytes: 0, modelOffloadScratchBytes: 0 });
  value.plan.diskSpace.projectedAboveReserveBytes = 100 * GIB;
  value.residency = { verified: true, sampledAtMs: 1000, familyResidentBytes: 8 * GIB,
    ownerResidentBytes: { main: 0, child: 0, other: 8 * GIB } };
  Object.assign(value.registry, { globalRamCeilingBytes: 8 * GIB, sharedHostOverheadBytes: 0,
    activeRuntimeBudgets: [{ brainId: "other", budgetBytes: 8 * GIB, mode: "manual" }] });
  return value;
}

describe("prospective family readmission without a model or resource mutation", () => {
  it("lets an unloaded root be considered beside a fully used sibling grant, without granting extra RAM", () => {
    const value = resumeInput(), before = JSON.stringify(value);
    expect(agentResourceMeasurement(value)).toMatchObject({ allocationBytes: 4 * GIB, globalHeadroomBytes: 4 * GIB,
      physicalHeadroomBytes: 8 * GIB, familyResidentBytes: 0 });
    expect(JSON.stringify(value)).toBe(before);
  });

  it("retains unrelated manual reservations, observed owner floors and shared host overhead once", () => {
    const value = resumeInput(); value.registry.activeRuntimeBudgets[0]!.budgetBytes = 15 * GIB;
    expect(agentResourceMeasurement(value).globalHeadroomBytes).toBe(GIB);
    value.registry.activeRuntimeBudgets[0]!.budgetBytes = 8 * GIB;
    value.residency.ownerResidentBytes.other = 14 * GIB; value.residency.familyResidentBytes = 14 * GIB;
    expect(agentResourceMeasurement(value).globalHeadroomBytes).toBe(2 * GIB);
    value.residency.ownerResidentBytes.other = 8 * GIB; value.residency.familyResidentBytes = 9 * GIB;
    value.registry.sharedHostOverheadBytes = 2 * GIB; value.plan.resources.safeRamPoolBytes = 12 * GIB;
    expect(agentResourceMeasurement(value).globalHeadroomBytes).toBe(2 * GIB); // reserve max(measured1,selected2), not3.
  });

  it("keeps surviving children inside one increased root limit, not an additional grant per child", () => {
    const value = resumeInput(); value.childIds = ["child"];
    value.plan.resources.systemRamBudgetBytes = 8 * GIB;
    value.residency.ownerResidentBytes.child = 2 * GIB; value.residency.familyResidentBytes = 10 * GIB;
    value.registry.activeRuntimeBudgets.push({ brainId: "child", budgetBytes: 4 * GIB, mode: "manual" });
    value.registry.globalRamCeilingBytes = 12 * GIB;
    expect(agentResourceMeasurement(value)).toMatchObject({ allocationBytes: 8 * GIB, familyResidentBytes: 2 * GIB,
      globalHeadroomBytes: 6 * GIB, childResidentBytes: { child: 2 * GIB } });
    value.plan.resources.systemRamBudgetBytes = 4 * GIB;
    expect(agentResourceMeasurement(value).globalHeadroomBytes).toBe(2 * GIB);
  });

  it("does not prospectively enlarge an already loaded unchanged family or borrow other reservations", () => {
    const value = resumeInput(); value.registry.activeRuntimeBudgets.push({ brainId: "main", budgetBytes: 2 * GIB, mode: "auto" });
    value.registry.globalRamCeilingBytes = 10 * GIB;
    value.residency.ownerResidentBytes.main = 2 * GIB; value.residency.familyResidentBytes = 10 * GIB;
    expect(agentResourceMeasurement(value).globalHeadroomBytes).toBe(0);
    value.residency.ownerResidentBytes.other = GIB; value.residency.familyResidentBytes = 3 * GIB;
    expect(agentResourceMeasurement(value).globalHeadroomBytes).toBe(0); // spare sibling reservation is not this family's grant.
  });

  it("always clamps prospective capacity to actually available safe physical RAM", () => {
    const value = resumeInput(); value.plan.resources.availableSafeRamBytes = GIB;
    expect(agentResourceMeasurement(value).globalHeadroomBytes).toBe(GIB);
    value.plan.resources.availableSafeRamBytes = 0;
    expect(agentResourceMeasurement(value).globalHeadroomBytes).toBe(0);
  });

  async function pausedController(value: ReturnType<typeof resumeInput>) {
    let pressure = true;
    const pause = vi.fn(async (_id: string): Promise<void> => undefined), load = vi.fn(async (_id: string): Promise<void> => undefined);
    const service = new AgentForkService({ readConfig: () => ({ agentForkEnabled: true, agentMaxConcurrent: 1 }),
      readResources: () => { const reading = agentResourceMeasurement(value); return pressure ? { ...reading, physicalHeadroomBytes: 0 } : reading; },
      pauseBrain: pause, resumeBrain: load, now: () => 1000 });
    service.trackRoot("main"); await service.check("main");
    for (let step = 0; step < 5; step++) await Promise.resolve();
    service.untrackRoot("main"); pressure = false;
    return { service, load, pause };
  }

  it("allows explicit Resume of a latched, untracked lone root beside a fully used sibling allocation", async () => {
    const f = await pausedController(resumeInput());
    expect(() => f.service.requireRunnable("main")).toThrow();
    expect(await f.service.resume("main")).toMatchObject({ paused: false, activeAgents: 0 });
    expect(f.load).toHaveBeenCalledExactlyOnceWith("main");
  });

  it("keeps explicit Resume paused if physical RAM or another owner's reservation prevents fit", async () => {
    for (const blockedBy of ["physical", "reservation"] as const) {
      const value = resumeInput();
      if (blockedBy === "physical") value.plan.resources.availableSafeRamBytes = GIB;
      else value.registry.activeRuntimeBudgets[0]!.budgetBytes = 15 * GIB;
      const f = await pausedController(value);
      expect((await f.service.resume("main")).paused).toBe(true); expect(f.load).not.toHaveBeenCalled();
    }
  });
});
