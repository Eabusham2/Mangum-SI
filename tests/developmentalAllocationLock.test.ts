import { describe, expect, it } from "vitest";
import { developmentalAllocationLock } from "../src/renderer/src/developmentalAllocationLock";

describe("developmental allocation-lock presentation", () => {
  const locked = { growth: { paused: true, pause: { rccAllocationLocked: true, allocationIncreaseRequired: true } } };
  it("presents the actual engine lock with an allocation action, not a knowledge reset", () => {
    expect(developmentalAllocationLock(locked)?.message).toMatch(/increase.*allocation/i);
    expect(developmentalAllocationLock(locked)?.message).toMatch(/draft.*state are retained/);
  });
  it("does not infer an allocation lock from a generic growth pause", () => {
    expect(developmentalAllocationLock({ growth: { paused: true, pause: { reason: "busy" } } })).toBeUndefined();
    expect(developmentalAllocationLock({ growth: { paused: true, pause: { rccAllocationLocked: true } } })).toBeUndefined();
  });
  it("clears the presentation when the engine reports unlocked after allocation review", () => {
    expect(developmentalAllocationLock({ growth: { paused: false, pause: locked.growth.pause } })).toBeUndefined();
    expect(developmentalAllocationLock({ growth: { paused: true, pause: null } })).toBeUndefined();
  });
  it("ignores malformed snapshots rather than creating execution authority", () => {
    for (const value of [null, undefined, [], "locked", { growth: [] }, { growth: { paused: "true", pause: locked.growth.pause } }]) {
      expect(developmentalAllocationLock(value)).toBeUndefined();
    }
  });
});
