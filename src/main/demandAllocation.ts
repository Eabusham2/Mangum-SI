/** Pure opt-in RCC sizing. Returned data does not issue a grant, allocate a
 * tensor, authorize a path or mutate stored percentages. Keep integer rules
 * aligned with engine/omni_core/demand_allocation.py. */
export const DEMAND_ALLOCATION_POLICY = "rcc-demand-auto-increase-v1";

export interface DemandAllocationInput {
  currentCeilingBytes: number;
  capacityBytes: number;
  authorizedMaximumBytes: number;
  requiredBytes: number;
  enabled: boolean;
  autoIncrease: boolean;
}

function bytes(value: number, name: string): bigint {
  if (!Number.isSafeInteger(value) || value < 0) throw new Error(`${name} must be an exact nonnegative safe byte count.`);
  return BigInt(value);
}

export function demandAllocationIncrease(input: DemandAllocationInput) {
  const current = bytes(input.currentCeilingBytes, "Current ceiling"), capacity = bytes(input.capacityBytes, "Safe capacity");
  const authorized = bytes(input.authorizedMaximumBytes, "Reviewed maximum"), required = bytes(input.requiredBytes, "Measured demand");
  if (typeof input.enabled !== "boolean" || typeof input.autoIncrease !== "boolean") throw new Error("RCC demand switches must be explicit booleans.");
  const minimum = (a: bigint, b: bigint) => a < b ? a : b;
  const maximum = minimum(capacity, authorized);
  const recommended = required > 0n ? required * 10n / 9n + 1n : 0n;
  // Remembered preferences are not authority after a grant decreases.
  let chosen = input.enabled ? minimum(current, authorized) : 0n;
  if (input.enabled && input.autoIncrease && required > 0n && required * 10n >= current * 9n) {
    const target = minimum(maximum, recommended);
    const percent = capacity > 0n ? minimum(100n, (target * 100n + capacity - 1n) / capacity) : 0n;
    const candidate = minimum(maximum, capacity * percent / 100n);
    if (candidate > chosen) chosen = candidate;
  }
  const effectivePercent = capacity > 0n && chosen <= capacity
    ? Number((chosen * 10000n + capacity - 1n) / capacity) / 100 : null;
  const safe = BigInt(Number.MAX_SAFE_INTEGER);
  return {
    policy: DEMAND_ALLOCATION_POLICY,
    ceilingBytes: Number(chosen), baselineCeilingBytes: Number(current), requiredBytes: Number(required),
    authorizedMaximumBytes: Number(authorized), safeCapacityBytes: Number(capacity), effectivePercent,
    raised: chosen > current,
    grantBelowRememberedSelection: input.enabled && authorized < current,
    fitsSelectedMargin: input.enabled && (required === 0n || required * 10n < chosen * 9n),
    recommendedCeilingBytes: recommended <= safe ? Number(recommended) : null,
    recommendedCeilingExceedsSafeInteger: recommended > safe,
    requiresReviewedGrant: input.enabled && input.autoIncrease && authorized < recommended && recommended <= capacity,
    capacityInsufficient: recommended > capacity,
    preferencesMutated: false as const
  };
}
