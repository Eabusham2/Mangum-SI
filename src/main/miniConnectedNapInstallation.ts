import { createHash } from "node:crypto";
import { isDeepStrictEqual } from "node:util";
import { canonicalBasicData } from "./basicNativeArchitecture";

type Lineage = { rootSha256: string; parameterSha256: string };
export interface MiniNapInstallExpectation {
  brainId: string; candidateId: string; operation: "promote" | "rollback"; candidateOperationId: string;
  manifestSha256: string; evaluationSha256: string; promotionOperationId: string | null;
  originalRootSha256: string; prospectiveRootSha256: string; learnedParameterSha256: string;
  originalParameterSha256?: string;
  practiceManifestSha256?: string;
  factor?: { originalParameterSha256: string; patchSha256: string };
}
export type MiniNapInstallSelection = Readonly<Pick<MiniNapInstallExpectation,
  "brainId" | "candidateId" | "operation" | "candidateOperationId" | "manifestSha256" | "evaluationSha256" | "promotionOperationId"> & {
  version: 1; operationId: string; architectureSha256: string; sharedStateSha256: string;
  selectionSha256: string; before: Readonly<Lineage>; after: Readonly<Lineage>;
} & (
  { format: "omni-mini-connected-nap-install-selection"; learnerSha256: string; practiceManifestSha256?: string } |
  { format: "omni-mini-connected-factor-install-selection"; patchSha256: string }
)>;
export interface MiniNapInstallAttempt { selection: MiniNapInstallSelection; intentSha256: string }
export type MiniNapRecovery = { status: "uncommitted" } | { status: "committed"; result: Record<string, unknown> };

const sha = (value: unknown): value is string => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
const uuid = (value: unknown): value is string => typeof value === "string" && /^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/.test(value);
const seal = (value: unknown) => createHash("sha256").update(canonicalBasicData(value)).digest("hex");
const exact = (row: Record<string, unknown>, keys: readonly string[]) => Object.keys(row).length === keys.length && keys.every(key => Object.hasOwn(row, key));
const refuse = (): never => { throw new Error("Connected Mini Nap receipt differs from its exact original candidate or installation."); };
const row = (value: unknown): Record<string, unknown> => value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : refuse();

export function checkedMiniNapInstallSelection(raw: unknown, expected: MiniNapInstallExpectation, operationId: string): MiniNapInstallSelection {
  const value = row(raw), { selectionSha256, ...body } = value, before = row(value.before), after = row(value.after);
  const factor = expected.factor;
  const commitments = ["manifestSha256", "architectureSha256", "evaluationSha256", factor ? "patchSha256" : "learnerSha256", "sharedStateSha256", "selectionSha256",
    ...(expected.practiceManifestSha256 === undefined ? [] : ["practiceManifestSha256"])];
  const promotes = expected.operation === "promote";
  if (!exact(value, ["format", "version", "brainId", "candidateId", "operationId", "operation", "candidateOperationId",
      "promotionOperationId", "before", "after", ...commitments]) ||
      value.format !== (factor ? "omni-mini-connected-factor-install-selection" : "omni-mini-connected-nap-install-selection") ||
      value.version !== 1 || !uuid(operationId) || value.operationId !== operationId ||
      !( ["brainId", "candidateId", "operation", "candidateOperationId", "manifestSha256", "evaluationSha256", "promotionOperationId"] as const )
        .every(key => value[key] === expected[key]) || !commitments.every(key => sha(value[key])) ||
      value.practiceManifestSha256 !== expected.practiceManifestSha256 ||
      ![before, after].every(side => exact(side, ["rootSha256", "parameterSha256"]) && Object.values(side).every(sha)) ||
      before.rootSha256 !== (promotes ? expected.originalRootSha256 : expected.prospectiveRootSha256) ||
      after.rootSha256 !== (promotes ? expected.prospectiveRootSha256 : expected.originalRootSha256) ||
      (promotes ? after : before).parameterSha256 !== expected.learnedParameterSha256 ||
      expected.originalParameterSha256 !== undefined && (promotes ? before : after).parameterSha256 !== expected.originalParameterSha256 ||
      factor && (value.patchSha256 !== factor.patchSha256 || (promotes ? before : after).parameterSha256 !== factor.originalParameterSha256) ||
      before.rootSha256 === after.rootSha256 || before.parameterSha256 === after.parameterSha256 || seal(body) !== selectionSha256) return refuse();
  return Object.freeze({ ...value, before: Object.freeze({ ...before }), after: Object.freeze({ ...after }) }) as MiniNapInstallSelection;
}

export function requireMiniNapSuspension(raw: unknown, selected: MiniNapInstallSelection, workerPid: number): void {
  const format = selected.format === "omni-mini-connected-factor-install-selection"
    ? "omni-mini-connected-factor-suspension-boundary" : "omni-mini-connected-nap-suspension-boundary";
  if (!isDeepStrictEqual(raw, { format, version: 1, brainId: selected.brainId,
    candidateId: selected.candidateId, operationId: selected.operationId, selectionSha256: selected.selectionSha256,
    beforeRootSha256: selected.before.rootSha256, beforeParameterSha256: selected.before.parameterSha256,
    workerPid, leaseReleased: true, learnedRuntimeResident: false })) refuse();
}

export function checkedMiniNapAttempt(raw: unknown, expected: MiniNapInstallExpectation): MiniNapInstallAttempt {
  const value = row(raw), operationId = row(value.selection).operationId;
  if (!exact(value, ["selection", "intentSha256"]) || !sha(value.intentSha256) || !uuid(operationId)) return refuse();
  return { selection: checkedMiniNapInstallSelection(value.selection, expected, operationId), intentSha256: value.intentSha256 };
}

export function checkedMiniNapInstalled(raw: unknown, { selection, intentSha256 }: MiniNapInstallAttempt): Record<string, unknown> {
  const result = row(raw), { receiptSha256, ...receipt } = row(result.nativeInstallation), promotes = selection.operation === "promote";
  const identity = { brainId: selection.brainId, candidateId: selection.candidateId, operationId: selection.operationId };
  const factor = selection.format === "omni-mini-connected-factor-install-selection";
  if (!isDeepStrictEqual(receipt, { format: factor ? "omni-mini-connected-factor-installation" : "omni-mini-connected-nap-installation", version: 1, committed: true, intentSha256,
      ...identity, operation: selection.operation, selectionSha256: selection.selectionSha256, manifestSha256: selection.manifestSha256,
      evaluationSha256: selection.evaluationSha256, ...(factor ? { patchSha256: selection.patchSha256 } : { learnerSha256: selection.learnerSha256 }),
      sharedStateSha256: selection.sharedStateSha256,
      before: selection.before, after: selection.after }) || seal(receipt) !== receiptSha256 ||
      !Object.entries(identity).every(([key, value]) => result[key] === value) || result[promotes ? "promoted" : "rolledBack"] !== true ||
      result.installed !== true || result.rollbackAvailable !== promotes || result.reloadRequired !== true || result.candidateType !== (factor ? "weights" : "neural")) return refuse();
  return result;
}

export function checkedMiniNapRecovery(raw: unknown, attempt: MiniNapInstallAttempt): MiniNapRecovery {
  const value = row(raw), { selection } = attempt;
  if (value.status !== "uncommitted" && value.status !== "committed" ||
      !exact(value, ["format", "version", "brainId", "candidateId", "operationId", "selectionSha256", "status", ...(value.status === "committed" ? ["result"] : [])]) ||
      value.format !== (selection.format === "omni-mini-connected-factor-install-selection"
        ? "omni-mini-connected-factor-install-recovery" : "omni-mini-connected-nap-install-recovery") || value.version !== 1 ||
      !( ["brainId", "candidateId", "operationId", "selectionSha256"] as const ).every(key => value[key] === selection[key])) return refuse();
  return value.status === "committed" ? { status: "committed", result: checkedMiniNapInstalled(value.result, attempt) } : { status: "uncommitted" };
}
