import { describe, expect, it } from "vitest";
import { demandAllocationIncrease, type DemandAllocationInput } from "../src/main/demandAllocation";

const input: DemandAllocationInput = { currentCeilingBytes: 1000, capacityBytes: 2000,
  authorizedMaximumBytes: 2000, requiredBytes: 900, enabled: true, autoIncrease: true };
const rule = (changes: Partial<DemandAllocationInput> = {}) => demandAllocationIncrease({ ...input, ...changes });

describe("pure opt-in demand allocation", () => {
  it("grows at exactly 90 percent with whole-percent operating headroom", () => {
    expect(rule()).toMatchObject({ ceilingBytes: 1020, effectivePercent: 51, recommendedCeilingBytes: 1001,
      raised: true, fitsSelectedMargin: true, preferencesMutated: false });
    expect(rule({ requiredBytes: 899 }).ceilingBytes).toBe(1000);
  });
  it("never changes an unauthorized manual ceiling or activates a disabled device", () => {
    expect(rule({ autoIncrease: false })).toMatchObject({ ceilingBytes: 1000, raised: false, fitsSelectedMargin: false });
    expect(rule({ enabled: false })).toMatchObject({ ceilingBytes: 0, raised: false });
    expect(rule({ currentCeilingBytes: 0, requiredBytes: 0 }).ceilingBytes).toBe(0);
  });
  it("keeps Main grant and physical capacity separate, with no invented allocation", () => {
    expect(rule({ authorizedMaximumBytes: 1000 })).toMatchObject({ ceilingBytes: 1000,
      requiresReviewedGrant: true, fitsSelectedMargin: false });
    expect(rule({ capacityBytes: 1000, authorizedMaximumBytes: 3000, requiredBytes: 950 }))
      .toMatchObject({ ceilingBytes: 1000, capacityInsufficient: true, fitsSelectedMargin: false });
  });
  it("does not shrink a remembered drive ceiling when current free space falls", () => {
    expect(rule({ capacityBytes: 500, authorizedMaximumBytes: 1000, requiredBytes: 800 }))
      .toMatchObject({ ceilingBytes: 1000, effectivePercent: null, raised: false });
  });
  it("clamps operational bytes if the reviewed grant is below the remembered selection", () => {
    expect(rule({ authorizedMaximumBytes: 500, requiredBytes: 600 })).toMatchObject({
      ceilingBytes: 500, grantBelowRememberedSelection: true, fitsSelectedMargin: false, preferencesMutated: false });
  });
  it("keeps strict margin when byte capacity is not divisible by 100", () => {
    const actual = rule({ currentCeilingBytes: 40, capacityBytes: 103, authorizedMaximumBytes: 103, requiredBytes: 44 });
    expect(actual.ceilingBytes * 9).toBeGreaterThan(440);
    expect(actual.ceilingBytes).toBeLessThanOrEqual(103);
  });
  it("uses exact safe integer arithmetic and rejects fabricated byte counts", () => {
    expect(rule({ currentCeilingBytes: Number.MAX_SAFE_INTEGER, capacityBytes: Number.MAX_SAFE_INTEGER,
      authorizedMaximumBytes: Number.MAX_SAFE_INTEGER, requiredBytes: Number.MAX_SAFE_INTEGER }))
      .toMatchObject({ ceilingBytes: Number.MAX_SAFE_INTEGER, recommendedCeilingBytes: null,
        recommendedCeilingExceedsSafeInteger: true });
    for (const requiredBytes of [-1, 1.5, Infinity, NaN, Number.MAX_SAFE_INTEGER + 1]) expect(() => rule({ requiredBytes })).toThrow();
  });
});
