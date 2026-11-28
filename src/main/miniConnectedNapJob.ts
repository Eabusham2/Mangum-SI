type Row = Record<string, unknown>;
const exact = (value: Row, fields: readonly string[]) =>
  Object.keys(value).length === fields.length && fields.every(key => Object.hasOwn(value, key));
const sha = (value: unknown): value is string => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
const count = (value: unknown, minimum = 0): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= minimum;
const refuse = (): never => { throw new Error("The native Connected Mini Nap did not return its exact registered job outcome."); };
const row = (value: unknown): Row => value && typeof value === "object" && !Array.isArray(value) ? value as Row : refuse();

interface NapLearner {
  parameterSha256: string; measurementSha256: string; observations: number;
  dreamOutcome: "learned-positive-dreams" | "positive-dreams-no-native-change" | "no-positive-dreams";
  dreamImprovedTrials: number; dreamGeneratorObservations: number;
}
interface NapEvaluation { sha256: string; benchmarkSha256: string; developmentSha256: string; passed: boolean }
interface NapCandidate { candidateId: string; manifestSha256: string; prospectiveRootSha256: string }
interface NapJobBase {
  format: "omni-mini-connected-nap-job"; version: 1; brainId: string; operationId: string; originalRootSha256: string;
  source: { conversationSha256: string | null; attentionEpoch: number; examples: number; sha256: string };
  promotionAuthorized: false;
}
export type ConnectedMiniNapJob = NapJobBase & (
  { status: "no-eligible-context"; learner: null; evaluation: null; candidate: null } |
  { status: "holdouts-rejected"; learner: NapLearner; evaluation: NapEvaluation; candidate: null } |
  { status: "candidate-staged"; learner: NapLearner; evaluation: NapEvaluation; candidate: NapCandidate });

export function checkedConnectedMiniNapJob(value: unknown, brainId: string, operationId: string): ConnectedMiniNapJob {
  const job = row(value), source = row(job.source);
  if (!exact(job, ["format", "version", "brainId", "operationId", "originalRootSha256", "status", "source", "learner", "evaluation", "candidate", "promotionAuthorized"]) ||
      job.format !== "omni-mini-connected-nap-job" || job.version !== 1 || job.brainId !== brainId || job.operationId !== operationId ||
      !sha(job.originalRootSha256) || job.promotionAuthorized !== false ||
      !exact(source, ["conversationSha256", "attentionEpoch", "examples", "sha256"]) ||
      (source.conversationSha256 !== null && !sha(source.conversationSha256)) || !sha(source.sha256) || !count(source.attentionEpoch) || !count(source.examples)) return refuse();
  if (job.status === "no-eligible-context") {
    if (source.examples !== 0 || job.learner !== null || job.evaluation !== null || job.candidate !== null) return refuse();
    return job as unknown as ConnectedMiniNapJob;
  }
  if ((job.status !== "holdouts-rejected" && job.status !== "candidate-staged") || !count(source.examples, 1) || !sha(source.conversationSha256)) return refuse();
  const learner = row(job.learner), evaluation = row(job.evaluation);
  if (!exact(learner, ["parameterSha256", "measurementSha256", "observations", "dreamOutcome", "dreamImprovedTrials", "dreamGeneratorObservations"]) ||
      !sha(learner.parameterSha256) || !sha(learner.measurementSha256) || !count(learner.observations, 1) ||
      typeof learner.dreamOutcome !== "string" || !["learned-positive-dreams", "positive-dreams-no-native-change", "no-positive-dreams"].includes(learner.dreamOutcome) ||
      !count(learner.dreamImprovedTrials) || !count(learner.dreamGeneratorObservations) ||
      !exact(evaluation, ["sha256", "benchmarkSha256", "developmentSha256", "passed"]) ||
      ![evaluation.sha256, evaluation.benchmarkSha256, evaluation.developmentSha256].every(sha) ||
      evaluation.passed !== (job.status === "candidate-staged")) return refuse();
  if (job.status === "candidate-staged") {
    const candidate = row(job.candidate);
    if (!exact(candidate, ["candidateId", "manifestSha256", "prospectiveRootSha256"]) || typeof candidate.candidateId !== "string" ||
        !/^[a-f0-9]{32}$/.test(candidate.candidateId) || !sha(candidate.manifestSha256) || !sha(candidate.prospectiveRootSha256) ||
        candidate.prospectiveRootSha256 === job.originalRootSha256) return refuse();
  } else if (job.candidate !== null) return refuse();
  return job as unknown as ConnectedMiniNapJob;
}
