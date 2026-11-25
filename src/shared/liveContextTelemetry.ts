/** Scalar writer observations only. Never includes token IDs, tensors or Ponder text. */
export interface NativeContextMeasurement {
  source: "native-input-window";
  brainId: string;
  turnId: string;
  nativeSequence: number;
  tokenCount: number;
  capacityTokens: number;
  attentionEpoch: number;
  observedAt: string;
}
export interface NativeContextObservation {
  measurement: NativeContextMeasurement;
  state: "live" | "stale";
}
export const LIVE_CONTEXT_STALE_MS = 3_000;
const count = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
export function nativeContextMeasurement(raw: unknown, brainId: string, turnId: string, sequence: number): NativeContextMeasurement | undefined {
  if (!raw || typeof raw !== "object" || Array.isArray(raw) || !count(sequence) || !brainId || !turnId) return undefined;
  const value = raw as Record<string, unknown>;
  if (Object.keys(value).sort().join(",") !== "attentionEpoch,capacityTokens,format,observedAt,tokenCount" ||
      value.format !== "omni-live-context-v1" || !count(value.tokenCount) || !count(value.capacityTokens) || value.capacityTokens < 1 ||
      value.tokenCount > value.capacityTokens || !count(value.attentionEpoch) || typeof value.observedAt !== "string" ||
      value.observedAt.length > 40 || !/^\d{4}-\d{2}-\d{2}T/.test(value.observedAt) || !Number.isFinite(Date.parse(value.observedAt))) return undefined;
  return { source: "native-input-window", brainId, turnId, nativeSequence: sequence,
    tokenCount: value.tokenCount, capacityTokens: value.capacityTokens, attentionEpoch: value.attentionEpoch, observedAt: value.observedAt };
}
export function contextObservation(measurement: NativeContextMeasurement, now = Date.now()): NativeContextObservation {
  const age = now - Date.parse(measurement.observedAt);
  return { measurement, state: Number.isFinite(age) && age >= 0 && age <= LIVE_CONTEXT_STALE_MS ? "live" : "stale" };
}
/** A late old-turn/epoch reading must not overwrite a newer stream observation. */
export function latestContextObservation(brainId: string, turnId: string | null | undefined,
  incoming?: NativeContextObservation, current?: NativeContextObservation, now = Date.now()): NativeContextObservation | undefined {
  if (!turnId) return undefined;
  const owned = [incoming, current].filter((value): value is NativeContextObservation =>
    Boolean(value && value.measurement.brainId === brainId && value.measurement.turnId === turnId));
  owned.sort((a, b) => b.measurement.attentionEpoch - a.measurement.attentionEpoch || b.measurement.nativeSequence - a.measurement.nativeSequence);
  return owned[0] ? contextObservation(owned[0].measurement, now) : undefined;
}
