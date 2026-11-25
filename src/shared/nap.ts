import type { EvolutionStartRequest } from "./types";

/** Validate before either the GUI or a neural action can create a candidate. */
export function validateNapRequest(request: EvolutionStartRequest): void {
  if (request.nap !== undefined && typeof request.nap !== "boolean") {
    throw new Error("Nap must be a boolean operation request.");
  }
  if (request.nap !== true) {
    if (request.napDevelopment !== undefined) throw new Error("Nap practice data requires an explicit Nap operation.");
    return;
  }
  if (request.candidateKind !== "neural") {
    throw new Error("Nap requires a neural candidate on the existing brain.");
  }
  if (request.weightPatch !== undefined || request.architectureChange !== undefined || request.sourceEdits !== undefined) {
    throw new Error("Nap cannot be combined with a separate weight patch, source edit, or architecture mutation.");
  }
  if (request.latentReplay === true) {
    throw new Error("Nap is not the latent-replay recipe; select one operation.");
  }
  if (request.napDevelopment !== undefined && (!Array.isArray(request.napDevelopment) || !request.napDevelopment.length ||
      request.napDevelopment.some(row => !row || typeof row !== "object" || Array.isArray(row) ||
        Object.keys(row).some(key => key !== "path" && key !== "records") ||
        typeof row.path !== "string" || !row.path.trim() || row.path.includes("\0") ||
        !Number.isSafeInteger(row.records) || row.records < 1))) {
    throw new Error("Nap practice checks need selected file paths and positive exact record counts.");
  }
}

function hasNapOnlySchedule(value: unknown, targetCount: number): boolean {
  const schedule = value as Record<string, unknown> | null;
  if (!schedule || typeof schedule !== "object" || Array.isArray(schedule) || schedule.completed !== true ||
      schedule.scope !== "nap-only" || schedule.mechanism !== "accumulated-native-gradients" ||
      schedule.ordinaryLearningChanged !== false || schedule.recyclingPerformed !== false ||
      !Array.isArray(schedule.groups) || schedule.groups.length < 2 || schedule.groups.length > targetCount) return false;
  const covered = new Set<number>(), names = new Set<string>();
  let previous = 0;
  for (const value of schedule.groups) {
    if (!value || typeof value !== "object" || Array.isArray(value)) return false;
    const group = value as Record<string, unknown>, period = group.period;
    if (typeof group.groupId !== "string" || !group.groupId.trim() || names.has(group.groupId) ||
        typeof period !== "number" || !Number.isSafeInteger(period) || period < 1 ||
        (previous === 0 ? period !== 1 : period <= previous || period % previous !== 0) ||
        !Array.isArray(group.targetIndices) || !group.targetIndices.length || group.targetIndices.length > targetCount) return false;
    for (const index of group.targetIndices) {
      if (typeof index !== "number" || !Number.isSafeInteger(index) || index < 0 || index >= targetCount || covered.has(index)) return false;
      covered.add(index);
    }
    names.add(group.groupId); previous = period;
  }
  return covered.size === targetCount;
}

/** A worker that ignored the new operand must never return ordinary replay as Nap. */
export function requireNapCompletionEvidence(value: unknown, rejected = false): void {
  const evidence = value as Record<string, unknown> | null;
  const directCore = evidence && typeof evidence === "object" && !Array.isArray(evidence) &&
    evidence.placement === "existing-native-core" && evidence.modelTopologyPreserved === true && evidence.addedMemoryLayerCount === 0;
  // A recognized no-op/rejected attempt is not a completed improvement. Keep
  // its reason without accepting a partial pipeline as a ready candidate.
  if (rejected && directCore && evidence &&
      evidence.method === "google-sleep-v2" && evidence.sameBrain === true && evidence.finalHoldoutsUntouched === true &&
      evidence.completed === false && typeof evidence.reason === "string" && evidence.reason.trim()) return;
  const completed = (stage: unknown): boolean => Boolean(stage && typeof stage === "object" &&
    !Array.isArray(stage) && (stage as Record<string, unknown>).completed === true);
  const scheduled = hasNapOnlySchedule(evidence?.timescales, Array.isArray(evidence?.targetPaths) ? evidence.targetPaths.length : 0);
  if (!directCore || !evidence ||
      evidence.method !== "google-sleep-v2" || evidence.completed !== true || evidence.sameBrain !== true ||
      evidence.existingParametersUpdated !== true || !Array.isArray(evidence.targetPaths) || !evidence.targetPaths.length ||
      evidence.targetPaths.some(path => typeof path !== "string" || !path.startsWith("decoder.") || path.includes("\0") || path.includes(".nap_levels.")) ||
      new Set(evidence.targetPaths).size !== evidence.targetPaths.length ||
      evidence.finalHoldoutsUntouched !== true || !completed(evidence.consolidation) || !completed(evidence.dreaming) || !scheduled) {
    throw new Error("The worker did not complete the Nap methodology with Nap-only update schedules on existing brain parameters.");
  }
}
