import { createHash } from "node:crypto";

type Data = Record<string, unknown>;
export type ConnectedMiniEvolutionKind = "neural" | "data" | "substrate" | "architecture";
export const isConnectedMiniEvolutionKind = (value: unknown): value is ConnectedMiniEvolutionKind =>
  value === "neural" || value === "data" || value === "substrate" || value === "architecture";
export type ConnectedMiniRetainedEvolutionSource = Readonly<{ id: string; contentSha256: string; textSha256: string }>;

const digest = (text: string) => createHash("sha256").update(text, "utf8").digest("hex");
export const connectedMiniEvolutionSourceSha256 = (kind: ConnectedMiniEvolutionKind, epochs: number, texts: readonly string[],
  retained: readonly ConnectedMiniRetainedEvolutionSource[] = [], depthLayers?: number, expertCount?: number, routerNeurons?: number) =>
  digest(["omni-mini-connected-evolution-text-v1", kind, String(epochs), ...texts.map(digest),
    ...(retained.length ? ["retained-sources", ...retained.flatMap(source => [source.id, source.contentSha256, source.textSha256])] : []),
    ...(depthLayers !== undefined ? ["grow-depth", String(depthLayers)] : []),
    ...(expertCount !== undefined ? ["grow-experts", String(expertCount)] : []),
    ...(routerNeurons !== undefined ? ["grow-router", String(routerNeurons)] : [])].join("\0"));

export interface ConnectedMiniEvolutionOutcome {
  readonly format: "omni-mini-connected-evolution"; readonly version: 1;
  readonly brainId: string; readonly operationId: string; readonly candidateKind: ConnectedMiniEvolutionKind;
  readonly originalRootSha256: string; readonly architectureSha256: string;
  readonly originalParameterSha256: string; readonly candidateParameterSha256: string;
  readonly source: Readonly<{ sha256: string; examples: number; epochs: number; optimizerSteps: number;
    mode?: "retained-latent-replay" | "whole-task-practice"; depthLayers?: number; expertCount?: number; routerNeurons?: number }>;
  readonly evaluation: Readonly<{ sha256: string; benchmarkSha256: string; passed: boolean }>;
  readonly candidate: Readonly<{ candidateId: string; manifestSha256: string; prospectiveRootSha256: string }> | null;
  readonly status: "candidate-staged" | "holdouts-rejected"; readonly promotionAuthorized: false;
}

export function checkedConnectedMiniEvolution(value: unknown, brainId: string, operationId: string,
  candidateKind: ConnectedMiniEvolutionKind): ConnectedMiniEvolutionOutcome {
  const refuse = (): never => { throw new Error("Connected Mini Evolution needs its exact isolated source, evaluation and native cohort."); };
  const object = (input: unknown): Data => input && typeof input === "object" && !Array.isArray(input) ? input as Data : refuse();
  const exact = (input: Data, keys: string[]) => Object.keys(input).length === keys.length && keys.every(key => Object.hasOwn(input, key));
  const sha = (item: unknown) => typeof item === "string" && /^[a-f0-9]{64}$/.test(item);
  const count = (item: unknown): item is number => typeof item === "number" && Number.isSafeInteger(item) && item > 0;
  const row = object(value), source = object(row.source), evaluation = object(row.evaluation);
  const latent = source.mode === "retained-latent-replay";
  const practice = source.mode === "whole-task-practice";
  const depth = Object.hasOwn(source, "depthLayers"), experts = Object.hasOwn(source, "expertCount");
  const router = Object.hasOwn(source, "routerNeurons");
  if (!exact(row, ["format", "version", "brainId", "operationId", "candidateKind", "originalRootSha256", "architectureSha256",
      "originalParameterSha256", "candidateParameterSha256", "source", "evaluation", "candidate", "status", "promotionAuthorized"]) ||
      row.format !== "omni-mini-connected-evolution" || row.version !== 1 || row.brainId !== brainId || row.operationId !== operationId ||
      !isConnectedMiniEvolutionKind(candidateKind) || row.candidateKind !== candidateKind || row.promotionAuthorized !== false ||
      ![row.originalRootSha256, row.architectureSha256, row.originalParameterSha256, row.candidateParameterSha256].every(sha) ||
      !exact(source, ["sha256", "examples", "epochs", "optimizerSteps", ...(latent || practice ? ["mode"] : []),
        ...(depth ? ["depthLayers"] : []), ...(experts ? ["expertCount"] : []), ...(router ? ["routerNeurons"] : [])]) ||
      Number(depth) + Number(experts) + Number(router) !== Number(candidateKind === "architecture") ||
      depth && !count(source.depthLayers) || experts && !count(source.expertCount) || router && !count(source.routerNeurons) ||
      !sha(source.sha256) || !count(source.examples) ||
      !count(source.epochs) || (practice ? candidateKind !== "neural" || source.epochs !== 1 ||
        (source.optimizerSteps !== 0 && source.optimizerSteps !== 1) || (row.status === "candidate-staged" && source.optimizerSteps !== 1)
        : !count(source.optimizerSteps) || (latent ? source.optimizerSteps !== source.epochs
          : BigInt(source.optimizerSteps) < BigInt(source.examples) * BigInt(source.epochs))) ||
      !exact(evaluation, ["sha256", "benchmarkSha256", "passed"]) || !sha(evaluation.sha256) || !sha(evaluation.benchmarkSha256) ||
      (row.status !== "candidate-staged" && row.status !== "holdouts-rejected") || evaluation.passed !== (row.status === "candidate-staged"))
    return refuse();
  if (row.status === "candidate-staged") {
    const candidate = object(row.candidate);
    if (!exact(candidate, ["candidateId", "manifestSha256", "prospectiveRootSha256"]) ||
        typeof candidate.candidateId !== "string" || !/^[a-f0-9]{32}$/.test(candidate.candidateId) ||
        !sha(candidate.manifestSha256) || !sha(candidate.prospectiveRootSha256) || candidate.prospectiveRootSha256 === row.originalRootSha256 ||
        row.candidateParameterSha256 === row.originalParameterSha256) return refuse();
  } else if (row.candidate !== null) return refuse();
  return value as ConnectedMiniEvolutionOutcome;
}
