import type { EvolutionStartRequest } from "./types";

const method = "autonomous-whole-task-practice-v1";
const sha256 = (value: unknown): value is string => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
const record = (value: unknown): value is Record<string, unknown> => Boolean(value && typeof value === "object" && !Array.isArray(value));

export const AUTONOMOUS_PRACTICE_REQUIRED_CHECKS = [
  "integrity", "architectureCompatible", "resources", "ternaryCoverage", "objectiveNonRegression", "capabilityRetention", "neuralRetention", "changed",
  "practiceCompleted", "practiceUnchangedNonTargets", "practiceHeldOut", "practiceSourcesIndependent", "practicePolicyBound",
  "practicePreservedSuccesses", "practiceStrictImprovement"
] as const;
export const AUTONOMOUS_PRACTICE_BENCHMARK_DOMAINS = [
  "whole-task-strict-success", "independent-private-task-holdouts", "capability-retention", "neural-retention",
  "unchanged-nontarget-parameters", "ternary-integrity", "architecture-compatibility", "resource-compatibility"
] as const;

/** Reject mixed operations before acquiring a writer or creating an archive. */
export function validateAutonomousPracticeRequest(request: EvolutionStartRequest): void {
  if (request.practice !== undefined && typeof request.practice !== "boolean") throw new Error("Autonomous practice must be a boolean operation request.");
  if (request.practice !== true) return;
  if (request.candidateKind !== "neural") throw new Error("Autonomous practice requires a neural candidate on the existing brain.");
  if (request.nap === true || request.latentReplay === true || request.weightPatch !== undefined ||
      request.architectureChange !== undefined || request.sourceEdits !== undefined) {
    throw new Error("Autonomous practice cannot combine Nap, latent replay, a weight patch, source edit, or architecture change.");
  }
  if (request.texts?.length || request.sourceIds?.length || request.geometryHoldouts !== undefined || request.napDevelopment !== undefined) {
    throw new Error("Autonomous practice uses private generated tasks and independent checks, not selected training or evaluation files.");
  }
  if (request.epochs !== undefined && request.epochs !== 1) throw new Error("Autonomous practice uses one complete verified task cycle, not custom training epochs.");
}

function taskReceipt(value: unknown): boolean {
  return record(value) && value.format === "omni-verified-practice-outcome" && value.version === 1 &&
    typeof value.strictSuccess === "boolean" && value.policyBound === true &&
    ["actor-finish", "task-turn-budget"].includes(String(value.terminalReason)) &&
    (value.strictSuccess === false || value.terminalReason === "actor-finish") &&
    [value.contractSha256, value.fixtureSha256, value.verifierSha256, value.trajectorySha256, value.policySha256, value.outputSha256].every(sha256);
}
function verifiedTask(value: unknown): boolean {
  return taskReceipt(value) && record(value) && value.strictSuccess === true;
}

/** Old workers and ordinary training receipts cannot impersonate whole-task practice. */
export function requireAutonomousPracticeCompletionEvidence(value: unknown, rejected = false, proofSha256?: unknown): void {
  if (!record(value) || value.method !== method || value.sameBrain !== true || value.noCritic !== true || value.architectureChanged !== false) {
    throw new Error("The worker did not return an autonomous same-brain practice receipt.");
  }
  if (rejected && value.completed === false && typeof value.reason === "string" && value.reason.trim()) return;
  const update = value.nativeUpdate;
  const paths = value.targetPaths;
  const discoveries = value.discovery;
  const rewrites = value.rewrites;
  const updated = record(update) && update.applied === true && update.changed === true &&
    typeof update.loss === "number" && Number.isFinite(update.loss) &&
    typeof update.terms === "number" && Number.isSafeInteger(update.terms) && update.terms > 0 &&
    [update.sourceSha256, update.beforeSelectedSha256, update.afterSelectedSha256].every(sha256) &&
    update.beforeSelectedSha256 !== update.afterSelectedSha256;
  const rewriteRecords = Array.isArray(rewrites) && rewrites.every(row => record(row) &&
    typeof row.reviewAccepted === "boolean" && row.publicReplay === true && sha256(row.runbookSha256) && sha256(row.reviewSha256) &&
    (row.reviewAccepted === false || taskReceipt(row.freshExecution)));
  const verified = Array.isArray(discoveries) && discoveries.every(taskReceipt) && rewriteRecords &&
    (discoveries.some(verifiedTask) || rewrites.some(row => record(row) && row.reviewAccepted === true && verifiedTask(row.freshExecution)));
  if (value.completed !== true || !sha256(proofSha256) || !sha256(value.manifestSha256) ||
      !sha256(value.sourceParameterSha256) || !sha256(value.finalParameterSha256) || value.sourceParameterSha256 === value.finalParameterSha256 ||
      !Array.isArray(paths) || !paths.length || new Set(paths).size !== paths.length ||
      paths.some(path => typeof path !== "string" || !path.startsWith("decoder.") || path.includes("\0") || path.includes(".nap_levels.")) ||
      value.creditMethod !== "turn-boundary-monte-carlo-reinforce" || !updated || !verified) {
    throw new Error("The worker did not complete verified whole-task practice on existing native parameters.");
  }
}
