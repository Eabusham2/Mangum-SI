import type {
  EvolutionCandidate,
  EvolutionRun,
  EvolutionRunState,
  EvolutionStartRequest
} from "../../shared/types";

export type EvolutionCandidateKind = NonNullable<
  EvolutionStartRequest["candidateKind"]
>;

export interface EvolutionRunView {
  id: string;
  objective: string;
  state: EvolutionRunState;
  recursive: boolean;
  generation: number;
  createdAt: string;
  updatedAt: string;
  candidates: EvolutionCandidate[];
}

export interface EvolutionStartOptions {
  brainId: string;
  objective: string;
  recursive: boolean;
  candidateKind: EvolutionCandidateKind;
  sourceIds: string[];
  architectureChange?: EvolutionStartRequest["architectureChange"];
  geometryHoldouts?: EvolutionStartRequest["geometryHoldouts"];
}

export function buildEvolutionStartRequest(
  options: EvolutionStartOptions
): EvolutionStartRequest {
  const request: EvolutionStartRequest = {
    brainId: options.brainId,
    objective: options.objective.trim(),
    recursive: options.recursive,
    candidateKind: options.candidateKind
  };

  if (options.candidateKind === "data") {
    if (options.sourceIds.length > 0) request.sourceIds = [...options.sourceIds];
    else request.latentReplay = true;
  } else if (
    options.candidateKind === "neural" ||
    options.candidateKind === "substrate"
  ) {
    request.latentReplay = true;
  } else if (options.candidateKind === "architecture") {
    request.architectureChange = options.architectureChange ?? {
      mutation: "grow-experts",
      addExperts: 1
    };
    const geometry = ["resize-width", "repartition-heads"].includes(request.architectureChange.mutation);
    if (geometry) {
      request.latentReplay = true;
    }
  }
  // Optional declarations replace the protected registration; omission reuses
  // that identity's existing real holdouts. The worker fails closed if absent.
  if (options.candidateKind !== "source" && options.geometryHoldouts) {
    request.geometryHoldouts = options.geometryHoldouts;
    request.objectives = ["language-prediction", "modality-reconstruction", "typed-tool-prediction", "retention"];
  }
  return request;
}

export function buildConnectedMiniEvolutionStartRequest(brainId: string, objective: string, sourceText: string,
  depthLayers = 0, expertCount = 0, routerNeurons = 0): EvolutionStartRequest {
  if (![depthLayers, expertCount, routerNeurons].every(value => Number.isSafeInteger(value) && value >= 0))
    throw new Error("Decoder layers, experts, and router neurons must be nonnegative whole numbers.");
  if (Number(depthLayers > 0) + Number(expertCount > 0) + Number(routerNeurons > 0) > 1)
    throw new Error("Choose one native growth option per proposal.");
  const text = sourceText.trim();
  if (depthLayers || expertCount || routerNeurons) return { brainId, objective: objective.trim(), recursive: false, candidateKind: "architecture",
    architectureChange: depthLayers ? { mutation: "grow-depth", addLayers: depthLayers }
      : expertCount ? { mutation: "grow-experts", addExperts: expertCount } : { mutation: "grow-router", addNeurons: routerNeurons },
    ...(text ? { texts: [text] } : { latentReplay: true }) };
  return text
    ? { brainId, objective: objective.trim(), recursive: false, candidateKind: "data", texts: [text] }
    : { brainId, objective: objective.trim(), recursive: false, candidateKind: "substrate", latentReplay: true };
}

export function groupEvolutionRuns(
  candidates: EvolutionCandidate[],
  knownRuns: EvolutionRun[] = []
): EvolutionRunView[] {
  const groups = new Map<string, EvolutionRunView>();
  for (const run of knownRuns) {
    groups.set(run.id, {
      id: run.id,
      objective: run.objective,
      state: run.state,
      recursive: run.recursive,
      generation: run.generation,
      createdAt: run.createdAt,
      updatedAt: run.updatedAt,
      candidates: []
    });
  }

  const orderedCandidates = [...candidates].sort((left, right) =>
    left.createdAt.localeCompare(right.createdAt)
  );
  for (const candidate of orderedCandidates) {
    const existing = groups.get(candidate.runId);
    const group: EvolutionRunView = existing ?? {
      id: candidate.runId,
      objective: candidate.objective,
      state: candidate.state,
      recursive: false,
      generation: candidate.generation,
      createdAt: candidate.createdAt,
      updatedAt: candidate.updatedAt,
      candidates: []
    };
    group.objective = candidate.objective || group.objective;
    group.generation = Math.max(group.generation, candidate.generation);
    group.createdAt =
      group.createdAt.localeCompare(candidate.createdAt) <= 0
        ? group.createdAt
        : candidate.createdAt;
    if (candidate.updatedAt.localeCompare(group.updatedAt) >= 0) {
      group.updatedAt = candidate.updatedAt;
      group.state = candidate.state;
    }
    group.candidates.push(candidate);
    groups.set(candidate.runId, group);
  }

  return [...groups.values()].sort((left, right) =>
    right.updatedAt.localeCompare(left.updatedAt)
  );
}

export function canStopEvolution(state: EvolutionRunState): boolean {
  return state === "experimenting" || state === "awaiting-review" || state === "stopping";
}

export function canApproveEvolution(state: EvolutionRunState): boolean {
  return state === "experimenting" || state === "awaiting-review";
}

export function canRollbackEvolution(state: EvolutionRunState): boolean {
  return state === "promoted";
}
