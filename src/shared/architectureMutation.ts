import type { EvolutionStartRequest } from "./types";

export function normalizeCompatibleArchitectureMutation(value: unknown): NonNullable<EvolutionStartRequest["architectureChange"]> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) throw new Error("Architecture change must be typed.");
  const input = value as Record<string, unknown>;
  const fields: Record<string, readonly string[]> = {
    "grow-experts": ["addExperts"], "grow-depth": ["addLayers"],
    "grow-router": ["addNeurons"], "grow-regions": ["addRegions", "neuronsPerRegion"],
    "resize-width": ["dModel", "feedForward", "nHeads"], "repartition-heads": ["nHeads"]
  };
  const mutation = typeof input.mutation === "string" ? input.mutation : "";
  const allowed = fields[mutation];
  const geometry = mutation === "resize-width" || mutation === "repartition-heads";
  if (!allowed || Object.keys(input).some((key) => key !== "mutation" && !(geometry && key === "regionPath") && !allowed.includes(key))) throw new Error("Unsupported typed architecture mutation.");
  const result: Record<string, unknown> = { mutation };
  for (const field of allowed) {
    if (mutation === "resize-width" && field !== "dModel" && input[field] === undefined) continue;
    const amount = input[field] ?? (geometry || field === "neuronsPerRegion" ? undefined : 1);
    if (typeof amount !== "number" || !Number.isSafeInteger(amount) || amount < 1) throw new Error("Architecture needs a positive " + mutation + " " + field + " count.");
    result[field] = amount;
  }
  if (input.regionPath !== undefined) {
    const path = input.regionPath;
    if (!Array.isArray(path) || path.length < 1 || path.length > 128 || path.some((part) =>
      typeof part !== "string" || !part || part.includes("\0") || new TextEncoder().encode(part).length > 4096 ||
      [...part].some((character) => { const point = character.codePointAt(0)!; return point >= 0xd800 && point <= 0xdfff; }))) {
      throw new Error("Qualified geometry needs a bounded exact nonempty regionPath.");
    }
    result.regionPath = [...path];
  }
  return result as NonNullable<EvolutionStartRequest["architectureChange"]>;
}

export function architectureMutationPolicy(value: unknown): {
  candidateOnly: true; geometryChanges: boolean; functionPreservingAtInsertion: boolean;
  requiresTrainingEvaluation: true; improvementVerified: false;
} {
  const mutation = normalizeCompatibleArchitectureMutation(value).mutation;
  const geometry = mutation === "resize-width" || mutation === "repartition-heads";
  return { candidateOnly: true, geometryChanges: geometry, functionPreservingAtInsertion: !geometry,
    requiresTrainingEvaluation: true, improvementVerified: false };
}
