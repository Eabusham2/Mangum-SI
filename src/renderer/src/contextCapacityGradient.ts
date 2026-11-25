import type { CSSProperties } from "react";

export type CapacityGradientBands = Readonly<Record<`--capacity-${string}`, string | number>>;
export interface CapacityGradientSnapshot {
  scopeKey: string;
  bands: CapacityGradientBands | undefined;
}

const isBand = (key: string) => key.startsWith("--capacity-");

function capturedBands(style: CSSProperties | undefined): CapacityGradientBands | undefined {
  const bands: Record<string, string | number> = {};
  for (const [key, value] of Object.entries(style ?? {})) {
    if (isBand(key) && (typeof value === "string" && value.trim() !== "" || typeof value === "number" && Number.isFinite(value))) {
      bands[key] = value;
    }
  }
  return Object.keys(bands).length ? Object.freeze(bands) : undefined;
}

/** One settled color baseline per resource envelope, not per context value.
 * Pending styles can belong to the previous envelope and must never seed it. */
export function nextCapacityGradient(previous: CapacityGradientSnapshot | undefined, scopeKey: string,
  style: CSSProperties | undefined, pending: boolean): CapacityGradientSnapshot {
  const current = previous?.scopeKey === scopeKey ? previous : { scopeKey, bands: undefined };
  if (current.bands !== undefined || pending) return current;
  const bands = capturedBands(style);
  return bands ? { scopeKey, bands } : current;
}

/** Keep only baseline bands; all unrelated styling remains current. */
export function capacityGradientStyle(style: CSSProperties | undefined,
  bands: CapacityGradientBands | undefined): CSSProperties | undefined {
  const current = Object.fromEntries(Object.entries(style ?? {}).filter(([key]) => !isBand(key)));
  if (!bands && Object.keys(current).length === 0) return undefined;
  return { ...current, ...bands } as CSSProperties;
}
