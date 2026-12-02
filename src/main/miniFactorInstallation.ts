import { createHash } from "node:crypto";
import { isDeepStrictEqual } from "node:util";
import { canonicalBasicData } from "./basicNativeArchitecture";

type Lineage = Readonly<{ rootSha256: string; stateChecksum: string; parameterChecksum: string }>;
export interface MiniFactorInstallExpectation {
  brainId: string;
  candidateId: string;
  operation: "promote" | "rollback";
  evaluationSha256: string;
  baselineSha256: string;
  practiceTrainingProofSha256?: string;
  before: Omit<Lineage, "rootSha256">;
  after: Omit<Lineage, "rootSha256">;
}
export interface MiniFactorInstallSelection extends Omit<MiniFactorInstallExpectation, "before" | "after"> {
  format: "omni-mini-factor-install-selection";
  version: 1;
  operationId: string;
  before: Lineage;
  after: Lineage;
  selectionSha256: string;
  recordSha256: string;
  evaluationFileSha256: string;
  factorJournalSha256?: string;
}
export interface MiniFactorInstallAttempt {
  selection: MiniFactorInstallSelection;
  intentSha256: string;
}
export type MiniFactorRecovery = { status: "uncommitted" } | { status: "committed"; result: Record<string, unknown> };

const sha = (value: unknown): value is string => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
const seal = (value: unknown) => createHash("sha256").update(canonicalBasicData(value)).digest("hex");
const row = (value: unknown): Record<string, unknown> => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid Mini factor installation receipt.");
  return value as Record<string, unknown>;
};
const exact = (value: Record<string, unknown>, fields: readonly string[]) =>
  Object.keys(value).length === fields.length && fields.every(field => Object.hasOwn(value, field));

export function checkedMiniFactorSelection(raw: unknown, expected: MiniFactorInstallExpectation, operationId: string): MiniFactorInstallSelection {
  const selected = row(raw), { selectionSha256, ...body } = selected;
  const evidence = expected.practiceTrainingProofSha256 === undefined ? "factorJournalSha256" : "practiceTrainingProofSha256";
  if (!exact(selected, ["format", "version", "brainId", "candidateId", "operationId", "operation", "before", "after", "baselineSha256",
    "recordSha256", "evaluationFileSha256", "evaluationSha256", evidence, "selectionSha256"]) ||
    selected.format !== "omni-mini-factor-install-selection" || selected.version !== 1 || selected.brainId !== expected.brainId ||
    selected.candidateId !== expected.candidateId || selected.operation !== expected.operation || selected.operationId !== operationId ||
    selected.evaluationSha256 !== expected.evaluationSha256 || selected.baselineSha256 !== expected.baselineSha256 ||
    selected.practiceTrainingProofSha256 !== expected.practiceTrainingProofSha256 ||
    ["baselineSha256", "recordSha256", "evaluationFileSha256", "evaluationSha256", evidence, "selectionSha256"].some(key => !sha(selected[key])))
    throw new Error("Mini selection differs from its original evaluated candidate or operation.");
  const sides = (["before", "after"] as const).map(key => {
    const side = row(selected[key]);
    if (!exact(side, ["rootSha256", "stateChecksum", "parameterChecksum"]) || !Object.values(side).every(sha) ||
        side.stateChecksum !== expected[key].stateChecksum || side.parameterChecksum !== expected[key].parameterChecksum)
      throw new Error("Mini selection differs from its exact state and parameter lineage.");
    return Object.freeze({ ...side }) as Lineage;
  });
  if (sides[0]!.rootSha256 === sides[1]!.rootSha256 || seal(body) !== selectionSha256)
    throw new Error("Mini selection has no verified immutable Root change.");
  return Object.freeze({ ...selected, before: sides[0]!, after: sides[1]! }) as unknown as MiniFactorInstallSelection;
}

export function requireMiniFactorSuspension(raw: unknown, selected: MiniFactorInstallSelection, workerPid: number): void {
  if (!isDeepStrictEqual(raw, { format: "omni-mini-factor-suspension-boundary", version: 1, brainId: selected.brainId,
    candidateId: selected.candidateId, operationId: selected.operationId, selectionSha256: selected.selectionSha256,
    beforeRootSha256: selected.before.rootSha256, beforeStateChecksum: selected.before.stateChecksum,
    beforeParameterChecksum: selected.before.parameterChecksum, workerPid, leaseReleased: true, learnedRuntimeResident: false }))
    throw new Error("Mini factor replacement did not retire the exact original Worker and saved state.");
}

export function checkedMiniFactorInstallation(raw: unknown, selected: MiniFactorInstallSelection, intentSha256: string): Record<string, unknown> {
  const result = row(raw), receipt = row(result.nativeInstallation), { receiptSha256, ...body } = receipt;
  const promote = selected.operation === "promote";
  if (!sha(receiptSha256) || !isDeepStrictEqual(body, { format: "omni-mini-factor-installation", version: 1, brainId: selected.brainId,
    candidateId: selected.candidateId, operationId: selected.operationId, operation: selected.operation,
    selectionSha256: selected.selectionSha256, evaluationSha256: selected.evaluationSha256, intentSha256, committed: true,
    before: selected.before, after: selected.after }) || seal(body) !== receiptSha256 ||
    result.brainId !== selected.brainId || result.operationId !== selected.operationId || result.candidateId !== selected.candidateId ||
    selected.practiceTrainingProofSha256 !== undefined && result.candidateType !== "neural" ||
    result[promote ? "promoted" : "rolledBack"] !== true || result.installed !== true || result.reloadRequired !== true ||
    result.rollbackAvailable !== promote || result.stateChecksumBefore !== selected.before.stateChecksum ||
    result.stateChecksumAfter !== selected.after.stateChecksum || result.parameterChecksumBefore !== selected.before.parameterChecksum)
    throw new Error("Mini factor installation did not return the exact committed selection.");
  return result;
}

export function checkedMiniFactorAttempt(raw: unknown, expected: MiniFactorInstallExpectation): MiniFactorInstallAttempt {
  const attempt = row(raw), selection = row(attempt.selection), operationId = selection.operationId;
  if (!exact(attempt, ["selection", "intentSha256"]) || !sha(attempt.intentSha256) ||
      typeof operationId !== "string" || !/^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/.test(operationId))
    throw new Error("Mini factor recovery needs its original sealed installation attempt.");
  return { selection: checkedMiniFactorSelection(selection, expected, operationId), intentSha256: attempt.intentSha256 };
}

export function checkedMiniFactorRecovery(raw: unknown, attempt: MiniFactorInstallAttempt): MiniFactorRecovery {
  const value = row(raw), { selection, intentSha256 } = attempt;
  if ((value.status !== "committed" && value.status !== "uncommitted") ||
      !exact(value, ["format", "version", "brainId", "candidateId", "operationId", "selectionSha256", "status",
        ...(value.status === "committed" ? ["result"] : [])]) || value.format !== "omni-mini-factor-install-recovery" || value.version !== 1 ||
      value.brainId !== selection.brainId || value.candidateId !== selection.candidateId || value.operationId !== selection.operationId ||
      value.selectionSha256 !== selection.selectionSha256)
    throw new Error("Mini factor recovery returned another operation's disposition.");
  return value.status === "committed" ? { status: "committed", result: checkedMiniFactorInstallation(value.result, selection, intentSha256) }
    : { status: "uncommitted" };
}
