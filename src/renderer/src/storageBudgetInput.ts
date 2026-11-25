/** Disk budgets use decimal gigabytes, independently of binary RAM units. */
export const GB_BYTES = 1_000_000_000;
const GB = BigInt(GB_BYTES);
const MAX_BYTES = BigInt(Number.MAX_SAFE_INTEGER);

function checkedBytes(value: number | string): bigint {
  if (typeof value === "number") {
    if (!Number.isSafeInteger(value) || value < 0) throw new RangeError("Storage bytes must be a non-negative safe integer.");
    return BigInt(value);
  }
  if (typeof value !== "string" || value.length > 40 || !/^\d+$/.test(value))
    throw new RangeError("Storage bytes must be a non-negative whole-number byte count.");
  const bytes = BigInt(value);
  if (bytes > MAX_BYTES) throw new RangeError("Storage bytes exceed the exact supported byte range.");
  return bytes;
}

/** Positive manual input, exact to one byte (nine decimal GB places).
 * Invalid/zero/oversized values are refused, never rounded or silently capped. */
export function storageGbTextToBytes(value: string): number | undefined {
  if (typeof value !== "string") return undefined;
  const text = value.trim();
  if (text.length > 40) return undefined;
  const match = /^(?:(\d+)(?:\.(\d{0,9}))?|\.(\d{1,9}))$/.exec(text);
  if (!match) return undefined;
  const whole = match[1] ?? "0", fraction = match[2] ?? match[3] ?? "";
  const bytes = BigInt(whole) * GB + BigInt(fraction.padEnd(9, "0"));
  return bytes > 0n && bytes <= MAX_BYTES ? Number(bytes) : undefined;
}

/** Editing an existing cap must preserve every byte, not round it up to a GB. */
export function bytesToStorageGbText(value: number | string): string {
  const bytes = checkedBytes(value), whole = bytes / GB, remainder = bytes % GB;
  if (!remainder) return String(whole);
  return `${whole}.${String(remainder).padStart(9, "0").replace(/0+$/, "")}`;
}

/** Compact display only. Never parse this rounded label back into a budget. */
export function formatStorageGb(value: number | string): string {
  return `${(Number(checkedBytes(value)) / GB_BYTES).toLocaleString(undefined, { maximumFractionDigits: 2 })} GB`;
}

export interface StorageBudgetRange {
  min: 0;
  max: number;
  step: 1;
  disabled: boolean;
  maximumBytes: number;
  requiredBytes: number;
  fitsRequired: boolean;
  bytesAt(position: number): number;
  /** Undefined leaves an out-of-range manual cap visible, rather than changing it. */
  positionForBytes(bytes: number | string): number | undefined;
}

/** A compact slider viewport, not quantization of the saved budget. Manual
 * entry remains byte-exact. The final position always selects all available
 * bytes, including the last fractional GB. Minimum demand is metadata, not an
 * implicit change to the user's selection; the real planner checks fit. */
export function storageBudgetRange(maxBytes: number | string, requiredBytes: number | string = 0): StorageBudgetRange {
  const maximum = checkedBytes(maxBytes), required = checkedBytes(requiredBytes);
  const steps = maximum < 1000n ? maximum : 1000n;
  return {
    min: 0, max: Number(steps), step: 1, disabled: maximum === 0n,
    maximumBytes: Number(maximum), requiredBytes: Number(required), fitsRequired: required <= maximum,
    bytesAt(position) {
      if (!Number.isSafeInteger(position) || position < 0 || position > Number(steps))
        throw new RangeError("Storage slider position is outside its measured range.");
      return steps === 0n ? 0 : Number(maximum * BigInt(position) / steps);
    },
    positionForBytes(value) {
      const bytes = checkedBytes(value);
      if (bytes > maximum) return undefined;
      // Largest p such that floor(maximum*p/steps) <= bytes. Unlike rounding a
      // displayed GB label, this cannot increase a previously stored cap and
      // maps bytesAt(p) back to p without a one-position leftward jump.
      return maximum === 0n ? 0 : Number(((bytes + 1n) * steps - 1n) / maximum);
    }
  };
}
