/** Display precision comes only from the latest producer sample, never a timer. */
export function measuredProgressPercent(fraction: number, complete = false): number {
  if (complete) return 100;
  if (!Number.isFinite(fraction)) return 0;
  // Keep a finite fractional sample without rounding unfinished work to 100%.
  return Math.min(99.99, Math.max(0, Number((fraction * 100).toFixed(2))));
}
