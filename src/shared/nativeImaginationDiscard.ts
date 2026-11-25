/** Correlation DATA only. A target, journal path or JSON reply cannot issue a
 * loaded-worker claim, an operator confirmation or a storage-discard fate.
 */
export interface NativeImaginationDiscardTarget {
  readonly format: "omni-ultra-native-media-discard-target";
  readonly version: 1;
  readonly brainId: string;
  readonly streamId: string;
  readonly neuralActionId: string;
  readonly ownerNonce: string;
  readonly operationId: string;
  readonly intentSha256: string;
  readonly authorizationExecutionId: string;
  readonly discardNonce: string;
  readonly temporaryFiles: number;
  readonly temporaryBytes: number;
  readonly preservedArtifactFiles: number;
  readonly preservedArtifactBytes: number;
  readonly targetSha256: string;
}

export interface NativeImaginationDiscardAck {
  readonly format: "omni-ultra-native-media-discarded";
  readonly version: 1;
  readonly brainId: string;
  readonly streamId: string;
  readonly neuralActionId: string;
  readonly ownerNonce: string;
  readonly operationId: string;
  readonly discardNonce: string;
  readonly targetSha256: string;
  readonly discardExecutionId: string;
  readonly retiredFiles: number;
  readonly retiredBytes: number;
}

export type NativeImaginationDiscardResult = { discarded: false } | {
  discarded: true; operationId: string; retiredFiles: number; retiredBytes: number;
};

const id = (value: unknown): value is string => typeof value === "string" && /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(value);
const hex = (value: unknown, length: number): value is string => typeof value === "string" && new RegExp(`^[a-f0-9]{${length}}$`).test(value);
const uuid = (value: unknown): value is string => typeof value === "string" && /^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/.test(value);
function closed(value: unknown, fields: readonly string[]): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value) ||
      Object.keys(value).sort().join(",") !== [...fields].sort().join(",")) throw new Error("Native discard lost its closed original correlation.");
  return value as Record<string, unknown>;
}

export function checkedNativeImaginationDiscardTarget(value: unknown): Readonly<NativeImaginationDiscardTarget> {
  const row = closed(value, ["format", "version", "brainId", "streamId", "neuralActionId", "ownerNonce", "operationId",
    "intentSha256", "authorizationExecutionId", "discardNonce", "temporaryFiles", "temporaryBytes",
    "preservedArtifactFiles", "preservedArtifactBytes", "targetSha256"]);
  if (row.format !== "omni-ultra-native-media-discard-target" || row.version !== 1 || !id(row.brainId) || !id(row.streamId) ||
      !hex(row.neuralActionId, 32) || !hex(row.ownerNonce, 32) || !hex(row.operationId, 64) || !hex(row.intentSha256, 64) ||
      !uuid(row.authorizationExecutionId) || !hex(row.discardNonce, 32) || !hex(row.targetSha256, 64) ||
      ["temporaryFiles", "temporaryBytes", "preservedArtifactFiles", "preservedArtifactBytes"].some(key =>
        !Number.isSafeInteger(row[key]) || Number(row[key]) < 0)) throw new Error("Native discard target is not its exact retained operation.");
  // Flat, ASCII-only correlation and exact integer counts: this makes the
  // real journal's JSON.stringify({target}) match the Worker's canonical JSON.
  return Object.freeze(Object.fromEntries(Object.entries(row).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0))) as unknown as Readonly<NativeImaginationDiscardTarget>;
}

export function nativeImaginationDiscardTargetJson(value: NativeImaginationDiscardTarget): string {
  const target = checkedNativeImaginationDiscardTarget(value);
  return JSON.stringify(Object.fromEntries(Object.entries(target).filter(([key]) => key !== "targetSha256")));
}

export function checkedNativeImaginationDiscardAck(value: unknown, target: NativeImaginationDiscardTarget,
  discardExecutionId: string): Readonly<NativeImaginationDiscardAck> {
  const original = checkedNativeImaginationDiscardTarget(target);
  const row = closed(value, ["format", "version", "brainId", "streamId", "neuralActionId", "ownerNonce", "operationId",
    "discardNonce", "targetSha256", "discardExecutionId", "retiredFiles", "retiredBytes"]);
  if (row.format !== "omni-ultra-native-media-discarded" || row.version !== 1 || !uuid(discardExecutionId) ||
      row.discardExecutionId !== discardExecutionId ||
      (["brainId", "streamId", "neuralActionId", "ownerNonce", "operationId", "discardNonce", "targetSha256"] as const).some(key => row[key] !== original[key]) ||
      !Number.isSafeInteger(row.retiredFiles) || Number(row.retiredFiles) < 0 ||
      !Number.isSafeInteger(row.retiredBytes) || Number(row.retiredBytes) < 0 ||
      row.retiredFiles !== original.temporaryFiles || row.retiredBytes !== original.temporaryBytes)
    throw new Error("Native discard acknowledgement changed its actual original operation.");
  return Object.freeze({ ...row }) as unknown as Readonly<NativeImaginationDiscardAck>;
}
