import { createHash } from "node:crypto";
import type { EvolutionCandidateRecord, EvolutionRunRecord } from "./evolutionController";
import type { EvolutionRunState, EvolutionStartRequest } from "../shared/types";

export type MobileEvolutionAction = "stop" | "install" | "rollback";

export interface MobileEvolutionRun {
  runId: string;
  candidateId: string;
  activity: "nap" | "evolution";
  state: EvolutionRunState;
  createdAt: string;
  updatedAt: string;
  evaluationPassed: boolean | null;
  actions: MobileEvolutionAction[];
  revision: string;
}

type ConfirmedEvolutionRequest = { start: EvolutionStartRequest } | {
  command: MobileEvolutionAction;
  candidateId: string;
  revision: string;
};

const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/u;
const SHA256 = /^[a-f0-9]{64}$/u;

function text(value: unknown, maxBytes: number): string | undefined {
  if (typeof value !== "string" || !value.trim() || value.includes("\0") || Buffer.byteLength(value) > maxBytes) return;
  return value.trim();
}

/** Construct operands, never spread a network object into an Evolution request. */
export function checkedMobileEvolutionRequest(brainId: string, value: Record<string, unknown>): ConfirmedEvolutionRequest | undefined {
  if (value.confirmed !== true) return;
  const keys = Object.keys(value).sort().join(",");
  if (value.command === "nap" && keys === "command,confirmed") {
    return { start: { brainId, objective: "Nap", candidateKind: "neural", recursive: false, nap: true, latentReplay: false } };
  }
  if (value.command === "train" && keys === "command,confirmed,objective,text") {
    const objective = text(value.objective, 512), example = text(value.text, 16_384);
    if (objective && example) return { start: { brainId, objective, candidateKind: "data", recursive: false,
      texts: [example], latentReplay: false } };
  }
  if (value.command === "replay" && keys === "command,confirmed,objective") {
    const objective = text(value.objective, 512);
    if (objective) return { start: { brainId, objective, candidateKind: "substrate", recursive: false, latentReplay: true } };
  }
  if ((value.command === "stop" || value.command === "install" || value.command === "rollback") &&
      keys === "candidateId,command,confirmed,revision" && typeof value.candidateId === "string" && ID.test(value.candidateId) &&
      typeof value.revision === "string" && SHA256.test(value.revision)) {
    return { command: value.command, candidateId: value.candidateId, revision: value.revision };
  }
}

export function mobileEvolutionUsesMiniColdInstaller(candidate: EvolutionCandidateRecord): boolean {
  return candidate.workerSnapshot?.nativeFormat === "mini-connected-nap" || candidate.workerSnapshot?.nativeFormat === "mini-connected-evolution";
}

/** Only nonrecursive neural Evolution; no objectives, corpus, paths, or worker data leave Main. */
export function publicMobileEvolutionRun(brainId: string, run: EvolutionRunRecord, candidate: EvolutionCandidateRecord,
  miniInstaller: boolean, nativeInstaller: boolean): MobileEvolutionRun | undefined {
  if (run.brainId !== brainId || candidate.brainId !== brainId || run.id !== candidate.runId ||
      !ID.test(run.id) || !ID.test(candidate.id) || !run.candidateIds.includes(candidate.id) || run.recursive !== false ||
      run.candidateKind !== candidate.candidateKind || !["neural", "data", "substrate", "architecture"].includes(candidate.candidateKind) ||
      candidate.continuationRequest?.practice ||
      candidate.parentCandidateId || run.recursiveAssessmentOf) return;
  const stamp = (value: string): boolean => typeof value === "string" && /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$/u.test(value);
  if (!stamp(run.createdAt) || !stamp(run.updatedAt) || !stamp(candidate.updatedAt)) return;
  const latest = candidate.evaluations.at(-1), pairedMini = mobileEvolutionUsesMiniColdInstaller(candidate);
  const native = candidate.workerSnapshot?.nativeFormat === "ultra26";
  const evaluationPassed = latest ? latest.passed === true : null;
  const workerCandidate = /^[a-f0-9]{32}$/iu.test(candidate.workerCandidateId ?? "");
  const staged = candidate.state === "experimenting" && candidate.workerStatus === "ready" && workerCandidate;
  const state = run.state === "stopping" || run.state === "stopped" ? run.state
    : staged ? "awaiting-review" : candidate.state;
  if (!["experimenting", "stopping", "awaiting-review", "promoted", "rejected", "stopped", "failed", "rolled-back"].includes(state)) return;
  const actions: MobileEvolutionAction[] = [];
  if (!candidate.installationReceiptPending && !candidate.miniNapInstallAttempt && candidate.workerSnapshot?.nativeInstallationCommitted !== true) {
    const reviewable = run.state === "experimenting" || run.state === "awaiting-review";
    if ((reviewable || run.state === "stopping") && (state === "experimenting" || state === "stopping" || state === "awaiting-review")) actions.push("stop");
    if (reviewable && workerCandidate && state === "awaiting-review" && (pairedMini
      ? miniInstaller && candidate.workerStatus === "candidate-staged" && evaluationPassed === true
      : (!native || nativeInstaller) && candidate.promotionAvailable !== false && (staged || evaluationPassed === true))) actions.push("install");
    if (run.state === "promoted" && state === "promoted" && workerCandidate && (pairedMini ? miniInstaller && !!candidate.miniNapPromotionOperationId
      : (!native || nativeInstaller) && candidate.neuralPromotion?.rollbackAvailable === true)) actions.push("rollback");
  }
  const updatedAt = run.updatedAt > candidate.updatedAt ? run.updatedAt : candidate.updatedAt;
  const revision = createHash("sha256").update(JSON.stringify([brainId, run.id, candidate.id, run.state, candidate.state, updatedAt,
    candidate.workerCandidateId, candidate.workerStatus, candidate.workerCandidateStateChecksum, candidate.workerCandidateParameterChecksum,
    latest?.workerEvaluationSha256, latest?.id, evaluationPassed, candidate.miniNapPromotionOperationId,
    candidate.neuralPromotion?.id, actions])).digest("hex");
  return { runId: run.id, candidateId: candidate.id, activity: candidate.continuationRequest?.nap === true ? "nap" : "evolution",
    state, createdAt: run.createdAt, updatedAt, evaluationPassed, actions, revision };
}
