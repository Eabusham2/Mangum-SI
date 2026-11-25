/** Remember display bounds, never an allocation or plan-approval grant. */
export interface CapacityMaximumSnapshot {
  scopeKey: string;
  maximum: number | undefined;
}

function capacityMaximum(value: number | undefined): number | undefined {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= Number.MAX_SAFE_INTEGER
    ? Math.floor(value) : undefined;
}

export function nextCapacityMaximum(previous: CapacityMaximumSnapshot | undefined,
  scopeKey: string, maximum: number | undefined, pending: boolean): CapacityMaximumSnapshot {
  const selected = pending
    ? previous?.scopeKey === scopeKey ? previous.maximum : undefined
    : capacityMaximum(maximum);
  return previous?.scopeKey === scopeKey && previous.maximum === selected
    ? previous : { scopeKey, maximum: selected };
}

export function capacitySliderBounds(minimum: number, maximum: number | undefined,
  value: string, frozenMaximum?: number): { minimum: number; maximum: number; value: number; disabled: boolean } {
  const lower = Number.isFinite(minimum) && minimum >= 1 && minimum <= Number.MAX_SAFE_INTEGER
    ? Math.ceil(minimum) : 1;
  const settled = capacityMaximum(maximum), frozen = capacityMaximum(frozenMaximum);
  // A genuine zero/missing/insufficient result overrides any live gesture.
  const disabled = settled === undefined || settled < lower;
  const upper = disabled ? lower : frozen !== undefined && frozen >= lower ? frozen : settled;
  const requested = Number.parseInt(value, 10);
  return { minimum: lower, maximum: upper, disabled,
    value: Number.isNaN(requested) ? lower : Math.max(lower, Math.min(upper, requested)) };
}
