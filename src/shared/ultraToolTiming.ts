/** A physical tool-dispatch interval, never wall time or internal model cycles. */
export interface UltraToolTiming {
  format: "omni-ultra-monotonic-tool-interval";
  version: 1;
  brainId: string;
  executionId: string;
  clockId: string;
  dispatchMicros: number;
  completedMicros: number;
  elapsedMicros: number;
}

const fields = ["format", "version", "brainId", "executionId", "clockId", "dispatchMicros", "completedMicros", "elapsedMicros"].sort();
const uuid = /^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/i;
export function checkedUltraToolTiming(value: unknown, expected?: { brainId: string; executionId: string }): Readonly<UltraToolTiming> {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Ultra tool interval is not a closed receipt.");
  const row = value as Record<string, unknown>;
  if (Object.keys(row).sort().join(",") !== fields.join(",") || row.format !== "omni-ultra-monotonic-tool-interval" || row.version !== 1 ||
      typeof row.brainId !== "string" || !row.brainId || row.brainId.includes("\0") ||
      typeof row.executionId !== "string" || !uuid.test(row.executionId) || typeof row.clockId !== "string" || !uuid.test(row.clockId) ||
      ![row.dispatchMicros, row.completedMicros, row.elapsedMicros].every(part => typeof part === "number" && Number.isSafeInteger(part) && part >= 0) ||
      Number(row.completedMicros) < Number(row.dispatchMicros) || Number(row.completedMicros) - Number(row.dispatchMicros) !== row.elapsedMicros ||
      expected && (row.brainId !== expected.brainId || row.executionId !== expected.executionId)) {
    throw new Error("Ultra tool interval lost its exact monotonic execution binding.");
  }
  return Object.freeze({ ...row }) as unknown as Readonly<UltraToolTiming>;
}

export function ultraToolTimingCanonical(value: UltraToolTiming): string {
  const checked = checkedUltraToolTiming(value);
  return `{${fields.map(key => `${JSON.stringify(key)}:${JSON.stringify(checked[key as keyof UltraToolTiming])}`).join(",")}}`;
}
