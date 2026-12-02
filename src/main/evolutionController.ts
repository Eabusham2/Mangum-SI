import { createHash, randomUUID } from "node:crypto";
import { checkedMiniFactorAttempt, type MiniFactorInstallAttempt, type MiniFactorInstallExpectation, type MiniFactorRecovery } from "./miniFactorInstallation";
import { checkedMiniNapAttempt, checkedMiniNapInstalled,
  type MiniNapInstallAttempt, type MiniNapInstallExpectation, type MiniNapRecovery } from "./miniConnectedNapInstallation";
import { mkdir, readFile, rename, writeFile } from "node:fs/promises";
import { dirname, isAbsolute, join } from "node:path";
import type {
  EvolutionApprovalRequest,
  EvolutionCandidate,
  EvolutionEvaluation,
  EvolutionRollbackRequest,
  EvolutionRun,
  EvolutionSourceEdit,
  EvolutionSourceEditLineage,
  EvolutionStartRequest,
  RecursiveEvolutionReassessment,
  PromotionRecord,
  RuntimeJob,
  ToolPermissionLevel,
  ToolExecutionResult,
  ToolInvocation
} from "../shared/types";
import type { BrainRepository } from "./brainRepository";
import { nativeEvolutionSelectionCustody, type VerifiedNativeEvolutionSelection } from "./ultraNativeEvolution";
import type {
  EngineCancellationAcknowledgement,
  EngineRequestContext,
  EngineSupervisor
} from "./engineSupervisor";
import {
  EVOLUTION_BENCHMARK_DOMAINS,
  EVOLUTION_EVALUATOR_VERSION,
  EVOLUTION_POLICY_SHA256,
  EVOLUTION_TEST_NAMES,
  sourceImprovementEvidence
} from "./evolutionPolicy";
import { persistAuthorizedToolIntent } from "./toolIntentJournal";
import { requireNapCompletionEvidence, validateNapRequest } from "../shared/nap";
import { checkedConnectedMiniNapJob, type ConnectedMiniNapJob } from "./miniConnectedNapJob";
import { checkedConnectedMiniEvolution, connectedMiniEvolutionSourceSha256, isConnectedMiniEvolutionKind,
  type ConnectedMiniEvolutionOutcome, type ConnectedMiniRetainedEvolutionSource } from "./miniConnectedEvolution";
import { AUTONOMOUS_PRACTICE_BENCHMARK_DOMAINS, AUTONOMOUS_PRACTICE_REQUIRED_CHECKS,
  requireAutonomousPracticeCompletionEvidence, validateAutonomousPracticeRequest } from "../shared/autonomousPractice";
import { withBrainWrite } from "./brainWriteCoordinator";
import { normalizeCompatibleArchitectureMutation } from "../shared/architectureMutation";
import type { HostActionOriginAuthority } from "../shared/hostActionAuthority";
import { isNativeCandidateKind, nativeCandidateToolRequest, validateNativeCandidateToolJob, type NativeCandidateToolJob } from "../shared/nativeCandidateTool";
import { nativeUnlearningVerifyPrompt } from "../shared/nativeUnlearning";
import type { ConnectedMiniRecallGrant, ConnectedMiniRecallOperand, UnlearningSourceAdmission } from "./unlearningSourceAdmission";
import { mobileEvolutionUsesMiniColdInstaller, publicMobileEvolutionRun, type MobileEvolutionAction, type MobileEvolutionRun } from "./mobileEvolution";

function explicitNativeLearning(request?: Pick<EvolutionStartRequest, "nap" | "practice">): boolean {
  return request?.nap === true || request?.practice === true;
}
function nativeLearningFlags(request?: Pick<EvolutionStartRequest, "nap" | "practice">): Record<string, true> {
  return { ...(request?.nap === true ? { nap: true as const } : {}), ...(request?.practice === true ? { practice: true as const } : {}) };
}
function soloMiniPracticeCandidate(candidate: EvolutionCandidateRecord): boolean {
  return candidate.candidateKind === "neural" && candidate.continuationRequest?.practice === true &&
    candidate.workerSnapshot?.nativeFormat === "mini-littlebit" && candidate.workerSnapshot?.practiceRequested === true &&
    isSha256(outputString(recordValue(candidate.workerSnapshot), "practiceTrainingProofSha256"));
}
function soloMiniColdCandidate(candidate: EvolutionCandidateRecord): boolean {
  return candidate.continuationRequest?.weightPatch?.format === "omni-mini-factor-patch" || soloMiniPracticeCandidate(candidate);
}
function connectedMiniPairedCandidate(format: unknown): boolean {
  return format === "mini-connected-nap" || format === "mini-connected-factor" || format === "mini-connected-evolution";
}

/** Main-only live operation scope. Never archived, imported or model-supplied. */
export interface AuthorizedNativeCandidateOperation {
  authority: HostActionOriginAuthority;
  privateMiniRecall?: ConnectedMiniRecallGrant;
  onRunCreated?(runId: string, candidateId: string): void | Promise<void>;
  /** Stages the genuine outcome; delivery must occur after the outer writer releases. */
  deferReassessment?(event: RecursiveEvolutionReassessment): void | Promise<void>;
  /** The exact native install must acquire its writer after the proposal's writer releases. */
  deferInstallation?(install: () => Promise<EvolutionCandidateRecord>): void | Promise<void>;
}
interface ReviewedTrainingStart {
  authority: HostActionOriginAuthority;
  onAccepted(run: EvolutionRunRecord): void;
}
/** Main-only delivery scope, never supplied in model data or archived as a grant. */
export interface AuthorizedReassessmentContext {
  signal: AbortSignal;
  assertCurrent(): Promise<void>;
  loadedOnly: true;
}

export type EvolutionLimitationKind =
  | "prediction-error"
  | "failed-action"
  | "regression"
  | "resource-pressure"
  | "held-out-evaluation";

export type EvolutionCandidateKind =
  | "source"
  | "neural"
  | "data"
  | "substrate"
  | "architecture"
  | "weights";

export interface EvolutionCandidateRoute {
  kind: EvolutionCandidateKind;
  available: boolean;
  protocol?: string;
  reason: string;
}

export interface EvolutionLimitationEvidence {
  id: string;
  kind: EvolutionLimitationKind;
  severity: number;
  observedAt: string;
  source: "brain-message" | "trace" | "journal" | "substrate" | "evolution-archive";
  summary: string;
}

export interface EvolutionResourceMeasurement {
  baselineDurationMs?: number;
  candidateDurationMs?: number;
  durationDeltaMs?: number;
  changedBytes?: number;
  changedPaths?: number;
  untrackedBytes?: number;
}

export interface NeuralEvolutionPromotionRecord {
  id: string;
  candidateId: string;
  createdAt: string;
  parameterChecksumBefore?: string;
  stateChecksumBefore: string;
  stateChecksumAfter: string;
  candidateDiffSha256: string;
  benchmarkSha256: string;
  approvalRequired: boolean;
  reason: string;
  rollbackAvailable: boolean;
  rolledBackAt?: string;
  restoredStateChecksum?: string;
}

export interface EvolutionEvaluationRecord extends EvolutionEvaluation {
  evaluatorVersion: number;
  evaluatorSha256?: string;
  parentCommit?: string;
  boundaryPassed: boolean;
  benchmarkDomains: string[];
  baselineChecks: Array<{
    name: string;
    passed: boolean;
    exitCode?: number;
    durationMs?: number;
  }>;
  regressions: string[];
  resources: EvolutionResourceMeasurement;
  workerResources?: Record<string, unknown>;
  workerMetrics?: Record<string, unknown>;
  workerEvaluationSha256?: string;
  improvementEvidence?: ReturnType<typeof sourceImprovementEvidence>;
  rejectionReason?: string;
}

export interface EvolutionPromotionRecord extends PromotionRecord {
  evaluatorSha256: string;
  reason: string;
  approvalRequired: boolean;
  resources: EvolutionResourceMeasurement;
  brainSnapshotId?: string;
  runtimeActivation?: {
    state: "scheduled" | "deferred";
    slotId: string;
    executablePath: string;
    manifestPath: string;
    manifestSha256: string;
    promotionCommit: string;
    delayMs: number;
    reason?: string;
  };
}

export interface EvolutionCandidateRecord extends EvolutionCandidate {
  candidateKind: EvolutionCandidateKind;
  hypothesis: string;
  limitations: EvolutionLimitationEvidence[];
  proposalParentCommit?: string;
  evaluatorVersion: number;
  evaluatorSha256?: string;
  benchmarkDomains: string[];
  evaluations: EvolutionEvaluationRecord[];
  promotion?: EvolutionPromotionRecord;
  neuralPromotion?: NeuralEvolutionPromotionRecord;
  workerProtocol?: "evolution.*";
  workerCandidateId?: string;
  workerStatus?: string;
  workerSyncError?: string;
  workerBenchmarkSha256?: string;
  workerBaselineManifestSha256?: string;
  workerParentParameterChecksum?: string;
  workerParentStateChecksum?: string;
  workerCandidateParameterChecksum?: string;
  workerCandidateStateChecksum?: string;
  workerCandidateDiffSha256?: string;
  workerSourceIds?: string[];
  workerObjectives?: string[];
  workerSnapshot?: Record<string, unknown>;
  miniFactorInstallAttempt?: MiniFactorInstallAttempt;
  miniNapInstallAttempt?: MiniNapInstallAttempt;
  miniNapPromotionOperationId?: string;
  promotionApprovalRequired?: boolean;
  promotionPolicy?: ToolPermissionLevel;
  recursiveNextRunId?: string;
  recursiveError?: string;
  /** Exact observed result awaiting normal ordinary-learning admission. */
  pendingReassessment?: RecursiveEvolutionReassessment;
}

export interface EvolutionRunRecord extends EvolutionRun {
  candidateKind?: EvolutionCandidateKind;
  hypothesis: string;
  limitations: EvolutionLimitationEvidence[];
  evaluatorVersion: number;
  evaluatorPolicySha256: string;
  recursiveAssessmentOf?: string;
}

interface EvolutionArchive {
  schemaVersion: 1;
  runs: EvolutionRunRecord[];
  candidates: EvolutionCandidateRecord[];
  /** Complete inert tool requests/results travel with the existing archive. */
  nativeToolJobs?: NativeCandidateToolJob[];
}

export interface EvolutionToolExecutor {
  execute(
    invocation: ToolInvocation,
    onProgress?: (job: RuntimeJob) => void,
    requestId?: string
  ): Promise<ToolExecutionResult>;
  cancel(brainId: string, requestId?: string): number;
  cancelAndWait?(brainId: string, requestId?: string): Promise<number>;
}

type EvolutionEngine = Pick<EngineSupervisor, "request"> & {
  requestLoadedNativeCandidate?<T>(method: string, params: Record<string, unknown>, timeoutMs: number,
    signal: AbortSignal, context: EngineRequestContext): Promise<T>;
  cancelRequest?(
    requestId: string
  ): Promise<EngineCancellationAcknowledgement>;
};

const WORKER_BENCHMARK_DOMAINS = [
  "neural-objective",
  "capability-retention",
  "neural-retention",
  "ternary-integrity",
  "architecture-compatibility",
  "resource-compatibility"
] as const;

const REQUIRED_WORKER_CHECKS = [
  "integrity",
  "architectureCompatible",
  "resources",
  "ternaryCoverage",
  "objectiveNonRegression",
  "capabilityRetention",
  "neuralRetention",
  "changed",
  "heldOutToken",
  "heldOutModality",
  "heldOutTool",
  "heldOutResources",
  "statisticallySupportedImprovement"
] as const;

function clone<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

function cleanObjective(value: string): string {
  const clean = value.replace(/\0/g, "").trim();
  if (!clean) throw new Error("An evolution objective is required.");
  if (clean.length > 20_000) throw new Error("The evolution objective is too long.");
  return clean;
}

function outputRecord(result: ToolExecutionResult): Record<string, unknown> {
  return typeof result.output === "object" && result.output !== null && !Array.isArray(result.output)
    ? (result.output as Record<string, unknown>)
    : {};
}

function outputString(output: Record<string, unknown>, key: string): string | undefined {
  const value = output[key];
  return typeof value === "string" && value.trim() ? value.trim() : undefined;
}

function executionError(result: ToolExecutionResult): string {
  return result.error ?? `${result.toolId}.${result.action} did not complete.`;
}

function boundedSeverity(value: number): number {
  return Math.max(0, Math.min(1, Number.isFinite(value) ? value : 0));
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function isSha256(value: string | undefined): value is string {
  return Boolean(value && /^[a-f0-9]{64}$/i.test(value));
}

interface ConnectedMiniFactorOutcome {
  passed: boolean;
  candidateId?: string;
  candidateManifestSha256?: string;
  evaluationSha256?: string;
  prospectiveRootSha256?: string;
  originalRootSha256: string;
  patchSha256: string;
  benchmarkSha256: string;
  candidateParameterChecksum: string;
  unlearningRecall?: Record<string, unknown>;
}

function checkedConnectedMiniFactorOutcome(job: Record<string, unknown>, expected: {
  brainId: string; operationId: string; rootSha256: string; architectureSha256: string; baseParameterChecksum: string;
}, recall?: ConnectedMiniRecallOperand): ConnectedMiniFactorOutcome {
  const object = (value: unknown): Record<string, unknown> | undefined =>
    value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : undefined;
  const evaluation = object(job.evaluation);
  const fail = () => new Error("The Connected Mini factor result does not match its inspected owner and registered evaluation.");
  const sha = (value: unknown): value is string => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
  if (job.format !== "omni-mini-connected-factor-proposal" || job.version !== 1 || job.brainId !== expected.brainId ||
      job.operationId !== expected.operationId || job.promotionAuthorized !== false || !evaluation ||
      evaluation.format !== "omni-mini-connected-registered-factor-evaluation" || evaluation.version !== 1 ||
      evaluation.promotionAuthorized !== false || !Object.entries(expected).every(([key, value]) => evaluation[key] === value) ||
      (evaluation.status !== "passed" && evaluation.status !== "not-improved") || !sha(evaluation.benchmarkSha256) ||
      !sha(evaluation.candidateParameterChecksum) || evaluation.candidateParameterChecksum === expected.baseParameterChecksum ||
      !sha(evaluation.patchSha256) || ![evaluation.developmentSha256, evaluation.originalPairedScoreSha256,
        evaluation.candidatePairedScoreSha256].every(sha)) throw fail();
  const result = { passed: evaluation.status === "passed", benchmarkSha256: evaluation.benchmarkSha256,
    candidateParameterChecksum: evaluation.candidateParameterChecksum, originalRootSha256: expected.rootSha256, patchSha256: evaluation.patchSha256 };
  if (!result.passed) {
    if (job.candidate !== null) throw fail();
    return result;
  }
  let recallProof: Record<string, unknown> | undefined;
  if (recall) {
    const evidence = object(evaluation.unlearningRecall);
    const digest = (value: string) => createHash("sha256").update(value).digest("hex");
    const identity = { format: "omni-mini-connected-factor-unlearning-recall", version: 1,
      operationId: recall.operationId, targetSha256: recall.targetSha256, topicSha256: digest(recall.topic),
      promptSha256: digest(nativeUnlearningVerifyPrompt(recall.topic)), baselineRecalled: true, candidateRecalled: false,
      learningPerformed: false, contextRetained: false, erasureProven: false };
    if (!evidence || Object.keys(evidence).length !== Object.keys(identity).length + 2 ||
        !Object.entries(identity).every(([key, value]) => evidence[key] === value) ||
        !sha(evidence.baselineResponseSha256) || !sha(evidence.candidateResponseSha256) ||
        evidence.baselineResponseSha256 === evidence.candidateResponseSha256) throw fail();
    recallProof = { ...identity, baselineResponseSha256: evidence.baselineResponseSha256, candidateResponseSha256: evidence.candidateResponseSha256 };
  } else if (evaluation.unlearningRecall !== undefined) throw fail();
  const candidate = object(job.candidate);
  if (!candidate || candidate.format !== "omni-mini-connected-factor-candidate-receipt" || candidate.version !== 1 ||
      candidate.brainId !== expected.brainId || candidate.operationId !== expected.operationId ||
      candidate.originalRootSha256 !== expected.rootSha256 || candidate.promotionAuthorized !== false ||
      candidate.candidateParameterChecksum !== result.candidateParameterChecksum ||
      typeof candidate.candidateId !== "string" || !/^[a-f0-9]{32}$/.test(candidate.candidateId) ||
      !sha(candidate.candidateManifestSha256) || !sha(candidate.evaluationSha256) || !sha(candidate.prospectiveRootSha256) ||
      candidate.prospectiveRootSha256 === expected.rootSha256) throw fail();
  return { ...result, candidateId: candidate.candidateId, candidateManifestSha256: candidate.candidateManifestSha256,
    evaluationSha256: candidate.evaluationSha256, prospectiveRootSha256: candidate.prospectiveRootSha256,
    ...(recallProof ? { unlearningRecall: recallProof } : {}) };
}

function isCommit(value: string | undefined): value is string {
  return Boolean(value && /^[a-f0-9]{40,64}$/i.test(value));
}

function outputBoolean(output: Record<string, unknown>, key: string): boolean {
  return output[key] === true;
}

function outputStringArray(output: Record<string, unknown>, key: string): string[] {
  const value = output[key];
  return Array.isArray(value)
    ? value.filter((entry): entry is string => typeof entry === "string")
    : [];
}

function outputChecks(
  output: Record<string, unknown>,
  key: string
): Array<{ name: string; passed: boolean; exitCode?: number; durationMs?: number }> {
  const value = output[key];
  if (!Array.isArray(value)) return [];
  return value
    .filter(
      (entry): entry is Record<string, unknown> =>
        typeof entry === "object" && entry !== null && !Array.isArray(entry)
    )
    .map((entry) => ({
      name: typeof entry.name === "string" ? entry.name : "unknown",
      passed: entry.passed === true,
      exitCode: typeof entry.exitCode === "number" ? entry.exitCode : undefined,
      durationMs: typeof entry.durationMs === "number" ? entry.durationMs : undefined
    }));
}

function outputResources(output: Record<string, unknown>): EvolutionResourceMeasurement {
  const value = output.resources;
  if (typeof value !== "object" || value === null || Array.isArray(value)) return {};
  const record = value as Record<string, unknown>;
  const number = (key: string): number | undefined =>
    typeof record[key] === "number" && Number.isFinite(record[key])
      ? (record[key] as number)
      : undefined;
  return {
    baselineDurationMs: number("baselineDurationMs"),
    candidateDurationMs: number("candidateDurationMs"),
    durationDeltaMs: number("durationDeltaMs"),
    changedBytes: number("changedBytes"),
    changedPaths: number("changedPaths"),
    untrackedBytes: number("untrackedBytes")
  };
}

function outputRuntimeActivation(
  output: Record<string, unknown>
): EvolutionPromotionRecord["runtimeActivation"] {
  const value = output.runtimeActivation;
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return undefined;
  }
  const record = value as Record<string, unknown>;
  if (
    !["scheduled", "deferred"].includes(String(record.state)) ||
    typeof record.slotId !== "string" ||
    typeof record.executablePath !== "string" ||
    typeof record.manifestPath !== "string" ||
    typeof record.manifestSha256 !== "string" ||
    !isSha256(record.manifestSha256) ||
    typeof record.promotionCommit !== "string" ||
    !isCommit(record.promotionCommit) ||
    typeof record.delayMs !== "number" ||
    !Number.isSafeInteger(record.delayMs) ||
    record.delayMs < 3_000
  ) {
    return undefined;
  }
  return {
    state: record.state as "scheduled" | "deferred",
    slotId: record.slotId,
    executablePath: record.executablePath,
    manifestPath: record.manifestPath,
    manifestSha256: record.manifestSha256.toLocaleLowerCase(),
    promotionCommit: record.promotionCommit.toLocaleLowerCase(),
    delayMs: record.delayMs,
    reason: typeof record.reason === "string" ? record.reason : undefined
  };
}

function recordValue(value: unknown): Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {};
}

function finiteNumber(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function workerChecks(output: Record<string, unknown>): Array<{
  name: string;
  passed: boolean;
}> {
  const checks = recordValue(output.checks);
  return Object.entries(checks)
    .filter((entry): entry is [string, boolean] => typeof entry[1] === "boolean")
    .sort(([left], [right]) => left.localeCompare(right))
    .map(([name, passed]) => ({ name, passed }));
}

function cleanStringArray(value: unknown, label: string): string[] | undefined {
  if (value === undefined) return undefined;
  if (!Array.isArray(value) || !value.every((entry) => typeof entry === "string")) {
    throw new Error(`${label} must be a string array.`);
  }
  return value
    .map((entry) => entry.replace(/\0/g, "").trim())
    .filter(Boolean);
}

export function cleanGeometryHoldouts(value: unknown): NonNullable<EvolutionStartRequest["geometryHoldouts"]> {
  const holdouts = recordValue(value);
  if (Object.keys(holdouts).sort().join(",") !== "modality,token,tool") {
    throw new Error("Geometry evaluation requires selected token, modality, and tool holdouts.");
  }
  const selectedPath = (value: unknown): string => {
    if (typeof value !== "string" || !isAbsolute(value) || value.includes("\0")) {
      throw new Error("Geometry holdouts require absolute selected source paths.");
    }
    return value;
  };
  const counted = (category: "token" | "tool") => {
    const entries = holdouts[category];
    if (!Array.isArray(entries) || !entries.length) {
      throw new Error(`Geometry ${category} holdouts must contain real selected files.`);
    }
    return entries.map((entry: unknown) => {
      const row = recordValue(entry);
      if (Object.keys(row).sort().join(",") !== "path,records" ||
          !Number.isSafeInteger(row.records) || Number(row.records) < 1) {
        throw new Error(`Geometry ${category} holdout declaration is invalid.`);
      }
      return { path: selectedPath(row.path), records: Number(row.records) };
    });
  };
  if (!Array.isArray(holdouts.modality) || !holdouts.modality.length) {
    throw new Error("Geometry modality holdouts must contain real selected media.");
  }
  const modality = holdouts.modality.map((entry: unknown) => {
    const row = recordValue(entry);
    if (Object.keys(row).sort().join(",") !== "conditionText,kind,path" ||
        !["image", "audio", "video"].includes(String(row.kind)) ||
        typeof row.conditionText !== "string" || !row.conditionText.trim()) {
      throw new Error("Geometry modality holdout declaration is invalid.");
    }
    return { path: selectedPath(row.path), kind: row.kind as "image" | "audio" | "video",
      conditionText: row.conditionText };
  });
  return { token: counted("token"), modality, tool: counted("tool") };
}

function cleanSourceEdits(value: unknown): EvolutionSourceEdit[] | undefined {
  if (value === undefined) return undefined;
  if (!Array.isArray(value)) {
    throw new Error("sourceEdits must be an array.");
  }
  return value.map((entry) => {
    if (typeof entry !== "object" || entry === null || Array.isArray(entry)) {
      throw new Error("Every source edit must be a typed object.");
    }
    const edit = entry as Record<string, unknown>;
    if (
      typeof edit.path !== "string" ||
      !edit.path.trim() ||
      edit.path.includes("\0")
    ) {
      throw new Error("Every source edit requires a non-empty relative path.");
    }
    if (typeof edit.content !== "string" || edit.content.includes("\0")) {
      throw new Error("Source edit content must be UTF-8 text without NUL bytes.");
    }
    if (
      edit.expectedSha256 !== null &&
      !(
        typeof edit.expectedSha256 === "string" &&
        /^[a-f0-9]{64}$/i.test(edit.expectedSha256)
      )
    ) {
      throw new Error(
        "Every source edit requires an expected SHA-256 or null when creating a file."
      );
    }
    return {
      path: edit.path.trim(),
      content: edit.content,
      expectedSha256:
        typeof edit.expectedSha256 === "string"
          ? edit.expectedSha256.toLocaleLowerCase()
          : null
    };
  });
}

function outputSourceEditLineage(
  output: Record<string, unknown>
): EvolutionSourceEditLineage[] {
  if (!Array.isArray(output.sourceEditLineage)) return [];
  return output.sourceEditLineage
    .filter(
      (entry): entry is Record<string, unknown> =>
        typeof entry === "object" && entry !== null && !Array.isArray(entry)
    )
    .flatMap((entry) => {
      const path = typeof entry.path === "string" ? entry.path : "";
      const expectedSha256 =
        entry.expectedSha256 === null
          ? null
          : typeof entry.expectedSha256 === "string" &&
              /^[a-f0-9]{64}$/i.test(entry.expectedSha256)
            ? entry.expectedSha256.toLocaleLowerCase()
            : undefined;
      const resultSha256 =
        typeof entry.resultSha256 === "string" &&
        /^[a-f0-9]{64}$/i.test(entry.resultSha256)
          ? entry.resultSha256.toLocaleLowerCase()
          : "";
      const bytes =
        typeof entry.bytes === "number" &&
        Number.isSafeInteger(entry.bytes) &&
        entry.bytes >= 0
          ? entry.bytes
          : -1;
      return path && expectedSha256 !== undefined && resultSha256 && bytes >= 0
        ? [{ path, expectedSha256, resultSha256, bytes }]
        : [];
    });
}

function workerState(status: string | undefined): EvolutionCandidateRecord["state"] | undefined {
  switch (status) {
    case "training":
    case "ready":
      return "experimenting";
    case "evaluated":
      return "awaiting-review";
    case "promoted":
      return "promoted";
    case "rolled-back":
      return "rolled-back";
    case "rejected":
    case "stale":
      return "rejected";
    case "interrupted":
      return "failed";
    default:
      return undefined;
  }
}

export class EvolutionController {
  private nativeEvolutionInstaller?: (selection: VerifiedNativeEvolutionSelection, operationId: string,
    context: { signal: AbortSignal; authority?: HostActionOriginAuthority; assertCurrent(): Promise<void> }) => Promise<Record<string, unknown>>;
  private miniFactorInstaller?: (selection: MiniFactorInstallExpectation,
    context: { signal: AbortSignal; authority?: HostActionOriginAuthority; assertCurrent(): Promise<void>;
      remember(attempt: MiniFactorInstallAttempt): Promise<void> }) => Promise<Record<string, unknown>>;
  private miniFactorRecovery?: (attempt: MiniFactorInstallAttempt) => Promise<MiniFactorRecovery | undefined>;
  private miniNapInstaller?: (selection: MiniNapInstallExpectation,
    context: { signal: AbortSignal; authority?: HostActionOriginAuthority; assertCurrent(): Promise<void>;
      remember(attempt: MiniNapInstallAttempt): Promise<void> }) => Promise<Record<string, unknown>>;
  private miniNapRecovery?: (attempt: MiniNapInstallAttempt) => Promise<MiniNapRecovery | undefined>;
  private readonly nativeInstallations = new Map<string, AbortController>();
  private readonly nativePromotions = new Map<string, Promise<EvolutionCandidateRecord>>();
  private readonly reviewedTrainingStarts = new Set<string>();
  private readonly reviewedTrainingActions = new Set<string>();
  setNativeEvolutionInstaller(installer: NonNullable<EvolutionController["nativeEvolutionInstaller"]>): void { this.nativeEvolutionInstaller = installer; }
  setMiniFactorInstaller(installer: NonNullable<EvolutionController["miniFactorInstaller"]>): void { this.miniFactorInstaller = installer; }
  setMiniFactorRecovery(recover: NonNullable<EvolutionController["miniFactorRecovery"]>): void { this.miniFactorRecovery = recover; }
  setMiniNapInstaller(installer: NonNullable<EvolutionController["miniNapInstaller"]>): void { this.miniNapInstaller = installer; }
  setMiniNapRecovery(recover: NonNullable<EvolutionController["miniNapRecovery"]>): void { this.miniNapRecovery = recover; }
  private recursiveReassessmentHandler?: (event: RecursiveEvolutionReassessment, context?: AuthorizedReassessmentContext) => Promise<void>;
  private readonly trustedReassessmentParents = new Map<string, string>();

  setRecursiveReassessmentHandler(handler: (event: RecursiveEvolutionReassessment, context?: AuthorizedReassessmentContext) => Promise<void>): void {
    this.recursiveReassessmentHandler = handler;
  }

  private async requestRecursiveReassessment(candidate: EvolutionCandidateRecord,
    defer?: AuthorizedNativeCandidateOperation["deferReassessment"]): Promise<void> {
    const configuration = candidate.continuationRequest;
    if (!configuration) throw new Error("Recursive candidate lost its exact authorized configuration.");
    const evaluation = candidate.evaluations[candidate.evaluations.length - 1];
    const event: RecursiveEvolutionReassessment = {
      format: "omni-observed-evolution-reassessment", formatVersion: 1,
      brainId: candidate.brainId, parentCandidateId: candidate.id,
      workerCandidateId: candidate.workerCandidateId, candidateKind: candidate.candidateKind,
      configuration: clone(configuration), evaluation: clone(evaluation ?? {}),
      promotion: clone(candidate.neuralPromotion ?? candidate.promotion ?? {}),
      ...(candidate.processMeasurement ? { processMeasurement: clone(candidate.processMeasurement) } : {})
    };
    this.trustedReassessmentParents.set(candidate.brainId, candidate.id);
    if (defer) {
      await this.mutateArchive(candidate.brainId, archive => {
        const current = archive.candidates.find(entry => entry.id === candidate.id);
        if (!current || current.state !== "promoted") throw new Error("The completed recursive candidate disappeared.");
        current.pendingReassessment = clone(event);
        current.recursiveError = "Observed reassessment is pending the normal loaded neural writer.";
        current.updatedAt = new Date().toISOString();
        return current;
      });
      await defer(clone(event));
      return;
    }
    if (!this.recursiveReassessmentHandler) {
      await this.mutateArchive(candidate.brainId, (archive) => {
        const current = archive.candidates.find((entry) => entry.id === candidate.id);
        if (current) current.recursiveError = "Observed reassessment is pending the normal idle neural scheduler.";
      });
      return;
    }
    await this.recursiveReassessmentHandler(event);
  }

  /** Called only after the outer candidate writer has released, never reentrantly. */
  async deliverNativeToolReassessment(brainId: string, candidateId: string,
    context: AuthorizedReassessmentContext): Promise<void> {
    const candidate = (await this.loadArchive(brainId)).candidates.find(entry => entry.id === candidateId);
    const event = candidate?.pendingReassessment;
    if (!candidate || candidate.brainId !== brainId || candidate.state !== "promoted" || !event ||
        event.brainId !== brainId || event.parentCandidateId !== candidate.id ||
        event.workerCandidateId !== candidate.workerCandidateId) throw new Error("No exact completed native reassessment is pending for this owner.");
    try {
      context.signal.throwIfAborted(); await context.assertCurrent(); context.signal.throwIfAborted();
      if (!this.recursiveReassessmentHandler) throw new Error("Observed reassessment is pending the normal idle neural scheduler.");
      await this.recursiveReassessmentHandler(clone(event), context);
      // Delivery's real ACK is authoritative even if the live scope expires afterward.
      await this.mutateArchive(brainId, archive => {
        const current = archive.candidates.find(entry => entry.id === candidateId);
        if (!current || JSON.stringify(current.pendingReassessment) !== JSON.stringify(event)) throw new Error("Pending native reassessment changed before its outcome receipt.");
        delete current.pendingReassessment; delete current.recursiveError;
        current.updatedAt = new Date().toISOString();
        return current;
      });
    } catch (error) {
      await this.mutateArchive(brainId, archive => {
        const current = archive.candidates.find(entry => entry.id === candidateId);
        if (current && current.pendingReassessment) {
          current.recursiveError = `Observed reassessment remains pending: ${errorMessage(error)}`;
          current.updatedAt = new Date().toISOString();
        }
        return current ?? null;
      });
      throw error;
    }
  }
  private readonly archiveLocks = new Map<string, Promise<void>>();
  private readonly activeRuns = new Map<string, string>();
  private readonly queuedNativeLearningRuns = new Map<string, AbortController>();
  private readonly stoppingRuns = new Set<string>();
  private readonly stopOperations = new Map<string, Promise<EvolutionRunRecord>>();

  constructor(
    private readonly repository: BrainRepository,
    private readonly tools: EvolutionToolExecutor,
    private readonly engine?: EvolutionEngine
  ) {}

  /**
   * Source evolution keeps its external immutable Git evaluator. Neural and
   * data learning use the worker's transactional safe-tensor overlay manager.
   * Architecture evolution is deliberately narrower than arbitrary tensor
   * reshaping: it may add resource-checked zero-residual depth/experts and
   * dormant router/region capacity while preserving the existing function.
   * Width/head geometry now uses isolated candidates, followed by training,
   * independent held-out evaluation and an exact promotion approval.
   */
  candidateRoutes(): EvolutionCandidateRoute[] {
    return [
      {
        kind: "source",
        available: true,
        protocol: "source.self-modify",
        reason: "Isolated Git worktree with an external immutable evaluator and exact rollback."
      },
      {
        kind: "neural",
        available: Boolean(this.engine),
        protocol: this.engine ? "evolution.*" : undefined,
        reason: this.engine
          ? "Worker-owned safe-tensor overlay with immutable capability, retention, integrity, and resource evaluation."
          : "The supervised neural worker is unavailable."
      },
      {
        kind: "data",
        available: Boolean(this.engine),
        protocol: this.engine ? "evolution.*" : undefined,
        reason: this.engine
          ? "Selected retained sources or explicit text train only an isolated neural overlay with provenance-preserving promotion."
          : "The supervised neural worker is unavailable."
      },
      {
        kind: "substrate",
        available: Boolean(this.engine),
        protocol: this.engine ? "evolution.*" : undefined,
        reason: this.engine
          ? "Isolated latent replay updates assemblies, fast synapses, and slow substrate tensors under the immutable neural evaluator."
          : "The supervised neural worker is unavailable."
      },
      {
        kind: "weights",
        available: Boolean(this.engine),
        protocol: this.engine ? "brain.weights" : undefined,
        reason: this.engine
          ? "Direct logical connection edits on an isolated same-architecture candidate, with immutable evaluation and exact rollback."
          : "The supervised neural worker is unavailable."
      },
      {
        kind: "architecture",
        available: Boolean(this.engine),
        protocol: this.engine ? "evolution.*" : undefined,
        reason: this.engine
          ? "Supports compatible depth/expert/router/region growth. Width/head changes prepare an isolated candidate; training, independent evaluation and exact approval are required before promotion."
          : "The supervised neural worker is unavailable."
      }
    ];
  }

  private async permission(brainId: string, kind?: EvolutionCandidateKind): Promise<ToolPermissionLevel> {
    const brain = await this.repository.get(brainId);
    return (
      brain.toolPermissions?.find((entry) => entry.toolId === (kind === "weights" ? "brain.weights" : "source.self-modify"))
        ?.level ?? (kind === "weights" ? "auto" : "off")
    );
  }

  private async assertWorkerPermission(
    brainId: string,
    action: "experiment" | "promote" | "reject" | "rollback",
    kind?: EvolutionCandidateKind
  ): Promise<ToolPermissionLevel> {
    const permission = await this.permission(brainId, kind);
    if (permission === "off") {
      throw new Error("Recursive improvement is disabled for the current brain.");
    }
    // Ask permits autonomous isolated experiments. Promotion and rollback enter
    // here only through the explicit approve/rollback IPC operations; Auto and
    // Full may invoke the same operations without an additional token.
    void action;
    return permission;
  }

  private async workerRequest<T extends Record<string, unknown>>(
    method:
      | "evolution.propose"
      | "connected_mini_nap"
      | "connected_mini_factor"
      | "connected_mini_evolution"
      | "evolution.evaluate"
      | "evolution.list"
      | "evolution.promote"
      | "evolution.reject"
      | "evolution.rollback"
      | "cancel",
    brainId: string,
    params: Record<string, unknown> = {},
    timeoutMs = 120_000,
    requestId?: string,
    authority?: HostActionOriginAuthority,
    candidateKind?: EvolutionCandidateKind,
    unlearningSourceAdmission?: UnlearningSourceAdmission,
    assertSourceCurrent?: () => Promise<void>
  ): Promise<T> {
    if (!this.engine) {
      throw new Error("The supervised neural evolution worker is unavailable.");
    }
    const requestParams = {
      brainId,
      storagePath: this.repository.brainDirectory(brainId),
      ...params
    };
    const napWork = params.nap === true || method === "connected_mini_nap";
    const connectedEvolution = method === "connected_mini_evolution";
    if (authority || candidateKind === "weights" || napWork || connectedEvolution || params.practice === true) {
      const signal = authority?.signal ?? new AbortController().signal;
      signal.throwIfAborted(); await authority?.assertCurrent(); signal.throwIfAborted();
      if (!this.engine.requestLoadedNativeCandidate) throw new Error("The loaded-only native candidate transport is unavailable; no worker will be started.");
      // Preserve the real committed reply even if revocation arrives afterward.
      // Every subsequent effect rechecks this same live, nonpersisted scope.
      return this.engine.requestLoadedNativeCandidate<T>(method, requestParams, timeoutMs, signal, {
        requestId: requestId ?? randomUUID(), owner: "evolution", label: params.practice === true ? "Autonomous practice" : napWork ? "Nap" : "Authorized native candidate", brainId,
        jobId: String(params.jobId ?? requestId ?? "native-candidate"),
        ...(unlearningSourceAdmission ? { unlearningSourceAdmission } : {}),
        beforeDispatch: async () => {
          signal.throwIfAborted(); await authority?.assertCurrent();
          if ((authority || candidateKind === "weights" || napWork || connectedEvolution || params.practice === true) &&
              !["cancel", "evolution.list"].includes(method)) await this.assertWorkerPermission(brainId,
            method === "evolution.promote" ? "promote" : method === "evolution.rollback" ? "rollback" : "experiment", candidateKind);
          await assertSourceCurrent?.();
          signal.throwIfAborted();
        }
      });
    }
    // Older embedded/test transports do not expose request-id cancellation.
    // Preserve their three-argument request surface while the production
    // supervisor receives explicit activity ownership.
    if (!requestId || !this.engine.cancelRequest) {
      return this.engine.request<T>(method, requestParams, timeoutMs);
    }
    return this.engine.request<T>(
      method,
      requestParams,
      timeoutMs,
      undefined,
      "foreground",
      {
        requestId,
        owner: "evolution",
        label:
          method === "cancel"
            ? "Acknowledging evolution cancellation"
            : "Neural evolution",
        brainId,
        jobId: String(params.jobId ?? requestId)
      }
    );
  }

  private archivePath(brainId: string): string {
    return join(this.repository.brainDirectory(brainId), "evolution", "archive.json");
  }

  private async loadArchive(brainId: string): Promise<EvolutionArchive> {
    await this.repository.get(brainId);
    try {
      const value = JSON.parse(await readFile(this.archivePath(brainId), "utf8")) as EvolutionArchive;
      if (
        value.schemaVersion !== 1 ||
        !Array.isArray(value.runs) ||
        !Array.isArray(value.candidates)
      ) {
        throw new Error("The evolution archive is invalid.");
      }
      for (const run of value.runs) {
        run.candidateKind ??= "source";
        run.hypothesis ??= run.objective;
        run.limitations ??= [];
        run.evaluatorVersion ??= EVOLUTION_EVALUATOR_VERSION;
        run.evaluatorPolicySha256 ??= EVOLUTION_POLICY_SHA256;
      }
      for (const candidate of value.candidates) {
        candidate.candidateKind ??= "source";
        candidate.hypothesis ??= candidate.objective;
        candidate.limitations ??= [];
        candidate.evaluatorVersion ??= EVOLUTION_EVALUATOR_VERSION;
        candidate.benchmarkDomains ??= [...EVOLUTION_BENCHMARK_DOMAINS];
        candidate.evaluations = candidate.evaluations.map((evaluation) => {
          const migrated = { ...evaluation } as EvolutionEvaluationRecord;
          migrated.evaluatorVersion ??= EVOLUTION_EVALUATOR_VERSION;
          migrated.boundaryPassed ??= false;
          migrated.benchmarkDomains ??= [...EVOLUTION_BENCHMARK_DOMAINS];
          migrated.baselineChecks ??= [];
          migrated.regressions ??= [];
          migrated.resources ??= {};
          return migrated;
        });
      }
      if (value.nativeToolJobs !== undefined) {
        if (!Array.isArray(value.nativeToolJobs)) throw new Error("Saved native tool job history is invalid.");
        value.nativeToolJobs.forEach(validateNativeCandidateToolJob);
      }
      return value;
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") {
        return { schemaVersion: 1, runs: [], candidates: [] };
      }
      throw error;
    }
  }

  private async saveArchive(brainId: string, archive: EvolutionArchive): Promise<void> {
    const path = this.archivePath(brainId);
    await mkdir(dirname(path), { recursive: true });
    const temporary = `${path}.${randomUUID()}.omni-next`;
    await writeFile(temporary, JSON.stringify(archive, null, 2), {
      encoding: "utf8",
      flag: "wx",
      mode: 0o600
    });
    await rename(temporary, path);
  }

  private async mutateArchive<T>(
    brainId: string,
    mutate: (archive: EvolutionArchive) => T | Promise<T>
  ): Promise<T> {
    const previous = this.archiveLocks.get(brainId) ?? Promise.resolve();
    let release = (): void => undefined;
    const current = new Promise<void>((resolve) => {
      release = resolve;
    });
    const queued = previous.then(() => current);
    this.archiveLocks.set(brainId, queued);
    await previous;
    try {
      const archive = await this.loadArchive(brainId);
      const result = await mutate(archive);
      await this.saveArchive(brainId, archive);
      return result === undefined ? result : clone(result);
    } finally {
      release();
      if (this.archiveLocks.get(brainId) === queued) this.archiveLocks.delete(brainId);
    }
  }

  async nativeToolJob(brainId: string, jobId: string): Promise<NativeCandidateToolJob> {
    const value = (await this.loadArchive(brainId)).nativeToolJobs?.find(job => job.id === jobId);
    if (!value) throw new Error("Native candidate tool job was not found.");
    return clone(validateNativeCandidateToolJob(value));
  }
  async nativeToolJobForRequest(brainId: string, requestId: string): Promise<NativeCandidateToolJob | undefined> {
    const value = (await this.loadArchive(brainId)).nativeToolJobs?.find(job => job.brainId === brainId && job.requestId === requestId);
    return value ? clone(validateNativeCandidateToolJob(value)) : undefined;
  }
  /** Archived operation evidence only: no worker synchronization or hidden Load. */
  async nativeToolRun(brainId: string, runId: string): Promise<EvolutionRunRecord | undefined> {
    const run = (await this.loadArchive(brainId)).runs.find(entry => entry.id === runId && entry.brainId === brainId);
    return run ? clone(run) : undefined;
  }

  /** A companion observes saved evidence, never a worker sync or receipt recovery. */
  async listSavedTraining(brainId: string): Promise<MobileEvolutionRun[]> {
    const archive = await this.loadArchive(brainId), runs = new Map(archive.runs.map(run => [run.id, run]));
    return archive.candidates.flatMap(candidate => {
      const run = runs.get(candidate.runId);
      const projected = run && this.publicTrainingRun(brainId, run, candidate);
      return projected ? [projected] : [];
    }).sort((left, right) => right.updatedAt.localeCompare(left.updatedAt)).slice(0, 100);
  }

  private publicTrainingRun(brainId: string, run: EvolutionRunRecord, candidate: EvolutionCandidateRecord): MobileEvolutionRun | undefined {
    return publicMobileEvolutionRun(brainId, run, candidate, this.miniNapInstaller !== undefined, this.nativeEvolutionInstaller !== undefined);
  }

  async controlSavedTraining(brainId: string, command: MobileEvolutionAction, candidateId: string, revision: string,
    authority: HostActionOriginAuthority, requireLoaded: () => Promise<void>): Promise<EvolutionRunRecord | EvolutionCandidateRecord> {
    if (this.reviewedTrainingActions.has(brainId)) throw new Error("A reviewed operation is already in progress.");
    this.reviewedTrainingActions.add(brainId);
    try {
      await authority.assertCurrent(); authority.signal.throwIfAborted();
      const archive = await this.loadArchive(brainId), candidate = archive.candidates.find(entry => entry.id === candidateId);
      const run = candidate && archive.runs.find(entry => entry.id === candidate.runId);
      const review = run && candidate && this.publicTrainingRun(brainId, run, candidate);
      if (!run || !candidate || !review?.actions.includes(command) || review.revision !== revision)
        throw new Error("The saved Evolution review changed. Refresh it before trying again.");
      if (command === "stop") return await this.stop(brainId, run.id, authority);
      const cold = mobileEvolutionUsesMiniColdInstaller(candidate) || candidate.workerSnapshot?.nativeFormat === "ultra26" &&
        (command === "rollback" || candidate.workerStatus === "evaluated" && candidate.evaluations.at(-1)?.passed === true);
      if (!cold) await requireLoaded();
      await authority.assertCurrent(); authority.signal.throwIfAborted();
      const request = { brainId, candidateId };
      if (command === "install") return await this.approveWorker(request, candidate, undefined, undefined, undefined, authority);
      return await this.rollbackWorker(request, candidate, authority);
    } finally { this.reviewedTrainingActions.delete(brainId); }
  }
  async putNativeToolJob(brainId: string, job: NativeCandidateToolJob): Promise<NativeCandidateToolJob> {
    validateNativeCandidateToolJob(job);
    if (job.brainId !== brainId) throw new Error("Native tool job belongs to another current owner.");
    return this.mutateArchive(brainId, archive => {
      archive.nativeToolJobs ??= [];
      const prior = archive.nativeToolJobs.find(item => item.brainId === brainId && item.requestId === job.requestId);
      if (prior) { if (prior.requestSha256 !== job.requestSha256) throw new Error("Native candidate request changed operands."); return prior; }
      archive.nativeToolJobs.push(clone(job)); return job;
    });
  }
  async updateNativeToolJob(brainId: string, jobId: string,
    patch: Partial<Pick<NativeCandidateToolJob, "state" | "runId" | "candidateId" | "run" | "error" | "reassessmentPending" | "reassessmentError">>): Promise<NativeCandidateToolJob> {
    return this.mutateArchive(brainId, archive => {
      const index = archive.nativeToolJobs?.findIndex(job => job.id === jobId) ?? -1;
      if (index < 0 || !archive.nativeToolJobs) throw new Error("Native candidate tool job was not found.");
      const previous = archive.nativeToolJobs[index]!;
      if (previous.brainId !== brainId) throw new Error("Historical imported native job is not executable current authority.");
      const next = validateNativeCandidateToolJob(clone({ ...previous, ...patch, revision: previous.revision + 1, updatedAt: new Date().toISOString() }));
      archive.nativeToolJobs[index] = next; return next;
    });
  }

  async detectLimitations(brainId: string): Promise<EvolutionLimitationEvidence[]> {
    const brain = await this.repository.get(brainId);
    const conversationEvidence = await this.repository.recentConversationEvidence(
      brainId,
      1_000
    );
    const evidence: EvolutionLimitationEvidence[] = [];
    const seen = new Set<string>();
    const add = (
      kind: EvolutionLimitationKind,
      severity: number,
      observedAt: string,
      source: EvolutionLimitationEvidence["source"],
      summary: string
    ): void => {
      const clean = summary.replace(/\s+/g, " ").trim().slice(0, 500);
      const identity = `${kind}\0${source}\0${clean.toLocaleLowerCase()}`;
      if (!clean || seen.has(identity)) return;
      seen.add(identity);
      evidence.push({
        id: randomUUID(),
        kind,
        severity: boundedSeverity(severity),
        observedAt,
        source,
        summary: clean
      });
    };
    const classify = (
      text: string,
      observedAt: string,
      source: EvolutionLimitationEvidence["source"]
    ): void => {
      const lower = text.toLocaleLowerCase();
      if (/(prediction error|uncertaint|loss\b|misunderst|incorrect)/.test(lower)) {
        add("prediction-error", 0.65, observedAt, source, text);
      }
      if (/(regress|retention loss|forgot|capability loss)/.test(lower)) {
        add("regression", 0.85, observedAt, source, text);
      }
      if (/(out of memory|disk|resource|latency|timeout|too slow|ram\b|vram\b)/.test(lower)) {
        add("resource-pressure", 0.75, observedAt, source, text);
      }
      if (/(held-out|benchmark|evaluation|test).*(fail|error|regress)/.test(lower)) {
        add("held-out-evaluation", 0.9, observedAt, source, text);
      }
      if (/(tool|action|command|process).*(fail|error|cancel|timeout)/.test(lower)) {
        add("failed-action", 0.8, observedAt, source, text);
      }
    };

    for (const message of conversationEvidence.flatMap((entry) =>
      entry.message ? [entry.message] : []
    ).slice(-500)) {
      if (message.status === "error") {
        add(
          "failed-action",
          0.8,
          message.createdAt,
          "brain-message",
          `Failed model turn: ${message.content}`
        );
      } else {
        classify(message.content, message.createdAt, "brain-message");
      }
    }
    for (const trace of conversationEvidence.flatMap((entry) =>
      entry.trace ? [entry.trace] : []
    ).slice(-500)) {
      for (const step of trace.steps) {
        classify(`${step.stage}: ${step.detail} ${step.value ?? ""}`, trace.createdAt, "trace");
      }
    }
    for (const journal of (brain.journal ?? []).slice(-500)) {
      classify(
        `${journal.summary} ${journal.detail ?? ""}`,
        journal.createdAt,
        "journal"
      );
    }
    const concepts = Object.values(brain.concepts);
    if (concepts.length) {
      const meanUncertainty =
        concepts.reduce((total, concept) => total + concept.uncertainty, 0) / concepts.length;
      if (meanUncertainty >= 0.65) {
        add(
          "prediction-error",
          meanUncertainty,
          brain.updatedAt,
          "substrate",
          `Mean learned-assembly uncertainty is ${meanUncertainty.toFixed(3)} across ${concepts.length} inspected assemblies.`
        );
      }
    }

    const archive = await this.loadArchive(brainId);
    for (const candidate of archive.candidates.slice(-100)) {
      const latest = candidate.evaluations.at(-1);
      if (latest && !latest.passed) {
        add(
          "held-out-evaluation",
          0.9,
          latest.createdAt,
          "evolution-archive",
          `Candidate ${candidate.id} failed immutable evaluation${
            latest.rejectionReason ? `: ${latest.rejectionReason}` : "."
          }`
        );
      }
      if (
        latest?.resources.durationDeltaMs !== undefined &&
        latest.resources.durationDeltaMs > 0
      ) {
        add(
          "resource-pressure",
          Math.min(1, 0.5 + latest.resources.durationDeltaMs / 60_000),
          latest.createdAt,
          "evolution-archive",
          `Candidate ${candidate.id} increased measured evaluation time by ${latest.resources.durationDeltaMs} ms.`
        );
      }
    }
    return clone(
      evidence.sort(
        (left, right) =>
          right.severity - left.severity || right.observedAt.localeCompare(left.observedAt)
      )
    );
  }

  private async explicitExecution(
    invocation: ToolInvocation
  ): Promise<{ result: ToolExecutionResult; approvalRequired: boolean }> {
    const first = await this.tools.execute(invocation);
    if (first.state !== "approval-required" || !first.approvalToken) {
      return { result: first, approvalRequired: false };
    }
    return {
      result: await this.tools.execute({ ...invocation, approvalToken: first.approvalToken }),
      approvalRequired: true
    };
  }

  async start(request: EvolutionStartRequest): Promise<EvolutionRunRecord> {
    if (request.candidateKind === "weights") {
      const { brainId, ...operands } = request;
      request = nativeCandidateToolRequest(brainId, operands);
    }
    if (request.provenance?.source === "same-native-cortex-action" && request.parentCandidateId === undefined) {
      let parent = this.trustedReassessmentParents.get(request.brainId);
      if (!parent) {
        const archive = await this.loadArchive(request.brainId);
        parent = [...archive.candidates].reverse().find((candidate) => candidate.state === "promoted" &&
          archive.runs.some((run) => run.id === candidate.runId && run.recursive))?.id;
      }
      if (parent) request = { ...request, parentCandidateId: parent };
    }
    return this.startWithPolicy(request, true);
  }

  /** Same controller/evaluator as normal evolution, with an exact module lease. */
  async startAuthorized(request: EvolutionStartRequest, operation: AuthorizedNativeCandidateOperation): Promise<EvolutionRunRecord> {
    if (request.candidateKind === "weights") {
      const { brainId, ...operands } = request;
      request = nativeCandidateToolRequest(brainId, operands);
    }
    if (!isNativeCandidateKind(request.candidateKind) || request.sourceEdits !== undefined) throw new Error("Authorized native proposals cannot enter the Git source route.");
    await operation.authority.assertCurrent(); operation.authority.signal.throwIfAborted();
    return this.startWithPolicy(request, true, operation);
  }

  /** A human transport starts a single isolated run. A separate review is
   * required for installation even when the brain normally auto-promotes. */
  async startReviewedTraining(request: EvolutionStartRequest, authority: HostActionOriginAuthority): Promise<EvolutionRunRecord> {
    const { brainId } = request;
    if (request.recursive !== false || !["neural", "data", "substrate"].includes(request.candidateKind ?? "") || request.sourceEdits !== undefined)
      throw new Error("Only explicit nonrecursive training is accepted here.");
    if (this.reviewedTrainingStarts.has(brainId) || this.reviewedTrainingActions.has(brainId) || [...this.activeRuns.values()].includes(brainId))
      throw new Error("Wait for this brain's current Evolution experiment.");
    this.reviewedTrainingStarts.add(brainId);
    return new Promise((resolve, reject) => {
      // The receipt is not a completion claim. The original controller owns
      // execution and archives the actual outcome after the HTTP response.
      void this.startWithPolicy(request, false, undefined, { authority, onAccepted: resolve })
        .finally(() => this.reviewedTrainingStarts.delete(brainId)).then(resolve, reject);
    });
  }

  private async startWithPolicy(
    request: EvolutionStartRequest,
    allowAutomaticPromotion: boolean,
    operation?: AuthorizedNativeCandidateOperation,
    review?: ReviewedTrainingStart
  ): Promise<EvolutionRunRecord> {
    validateNapRequest(request);
    validateAutonomousPracticeRequest(request);
    const sourceEdits = cleanSourceEdits(request.sourceEdits);
    const kind =
      request.candidateKind ??
      (sourceEdits?.length ? "source" : "substrate");
    if (kind === "source" && !sourceEdits?.length) {
      throw new Error(
        "A source evolution candidate requires one or more exact typed sourceEdits. Edit-free improvement uses a substrate candidate."
      );
    }
    if (kind !== "source" && request.sourceEdits !== undefined) {
      throw new Error("sourceEdits are valid only for isolated source candidates.");
    }
    // Reject a revoked/Off capability before creating even an experimental
    // archive. Per-operation checks remain in the existing source/worker
    // pipelines and promotion still uses the immutable evaluator policies.
    const authority = operation?.authority ?? review?.authority;
    await authority?.assertCurrent(); authority?.signal.throwIfAborted();
    await this.assertWorkerPermission(request.brainId, "experiment", kind);
    return kind === "source"
      ? this.startSource(
          { ...request, sourceEdits },
          allowAutomaticPromotion
        )
      : this.startWorker(request, kind, allowAutomaticPromotion, operation, review);
  }

  private async startSource(
    request: EvolutionStartRequest,
    allowAutomaticPromotion: boolean
  ): Promise<EvolutionRunRecord> {
    const objective = cleanObjective(request.objective);
    const sourceEdits = cleanSourceEdits(request.sourceEdits);
    const detectedLimitations = await this.detectLimitations(request.brainId);
    const ids = { run: randomUUID(), candidate: randomUUID() };
    const now = new Date().toISOString();
    const initial = await this.mutateArchive(request.brainId, (archive) => {
      const parent = request.parentCandidateId
        ? archive.candidates.find((candidate) => candidate.id === request.parentCandidateId)
        : undefined;
      if (request.parentCandidateId && !parent) {
        throw new Error("The parent evolution candidate was not found.");
      }
      if (
        parent &&
        !["promoted", "awaiting-review"].includes(parent.state)
      ) {
        throw new Error("Only a reviewed or promoted candidate may parent another generation.");
      }
      const generation = parent ? parent.generation + 1 : 0;
      const limitations = [...detectedLimitations];
      if (parent?.promotion) {
        limitations.push({
          id: randomUUID(),
          kind: "held-out-evaluation",
          severity: 0.6,
          observedAt: parent.promotion.createdAt,
          source: "evolution-archive",
          summary: `Reassess promoted candidate ${parent.id} against the immutable evaluator before extending its improvement process.`
        });
      }
      const strongest = limitations[0];
      const hypothesis = strongest
        ? `If an isolated source candidate addresses "${objective}" while preserving the immutable evaluator, it should reduce this measured limitation: ${strongest.summary}`
        : `If an isolated source candidate addresses "${objective}", it should pass the immutable baseline comparison without capability or integrity regressions.`;
      const run: EvolutionRunRecord = {
        id: ids.run,
        brainId: request.brainId,
        objective,
        hypothesis,
        limitations,
        state: "experimenting",
        recursive: request.recursive === true,
        generation,
        candidateIds: [ids.candidate],
        createdAt: now,
        updatedAt: now,
        evaluatorVersion: EVOLUTION_EVALUATOR_VERSION,
        evaluatorPolicySha256: EVOLUTION_POLICY_SHA256,
        candidateKind: "source",
        recursiveAssessmentOf: parent?.id
      };
      const candidate: EvolutionCandidateRecord = {
        id: ids.candidate,
        runId: ids.run,
        brainId: request.brainId,
        parentCandidateId: parent?.id,
        generation,
        objective,
        candidateKind: "source",
        hypothesis,
        limitations,
        state: "experimenting",
        createdAt: now,
        updatedAt: now,
        evaluations: [],
        evaluatorVersion: EVOLUTION_EVALUATOR_VERSION,
        benchmarkDomains: [...EVOLUTION_BENCHMARK_DOMAINS],
        continuationRequest: clone(request)
      };
      archive.runs.push(run);
      archive.candidates.push(candidate);
      return run;
    });

    let proposal: ToolExecutionResult;
    this.activeRuns.set(ids.run, request.brainId);
    try {
      proposal = await this.tools.execute({
        brainId: request.brainId,
        toolId: "source.self-modify",
        action: "propose",
        arguments: {
          objective,
          hypothesis: initial.hypothesis,
          limitationEvidence: initial.limitations,
          evaluatorPolicySha256: EVOLUTION_POLICY_SHA256,
          ...(sourceEdits === undefined ? {} : { sourceEdits }),
          ...(typeof request.provenance?.neuralActionId === "string"
            ? { neuralActionId: request.provenance.neuralActionId } : {}),
          ...(typeof request.provenance?.chatTurnId === "string"
            ? { chatTurnId: request.provenance.chatTurnId } : {})
        }
      }, undefined, ids.run);
    } catch (error) {
      const message = errorMessage(error);
      return this.mutateArchive(request.brainId, (archive) => {
        const run = archive.runs.find((entry) => entry.id === initial.id);
        const candidate = archive.candidates.find((entry) => entry.id === ids.candidate);
        if (!run || !candidate) throw new Error("The evolution archive changed unexpectedly.");
        if (["stopping", "stopped"].includes(run.state)) return run;
        const updatedAt = new Date().toISOString();
        run.state = "failed";
        run.error = message;
        run.updatedAt = updatedAt;
        candidate.state = "failed";
        candidate.error = message;
        candidate.updatedAt = updatedAt;
        return run;
      });
    } finally {
      if (this.activeRuns.get(ids.run) === request.brainId) {
        this.activeRuns.delete(ids.run);
      }
    }
    const sourcePolicy = await this.permission(request.brainId);
    const proposedRun = await this.mutateArchive(request.brainId, (archive) => {
      const run = archive.runs.find((entry) => entry.id === initial.id);
      const candidate = archive.candidates.find((entry) => entry.id === ids.candidate);
      if (!run || !candidate) throw new Error("The evolution archive changed unexpectedly.");
      if (["stopping", "stopped"].includes(run.state)) return run;
      const updatedAt = new Date().toISOString();
      run.updatedAt = updatedAt;
      candidate.updatedAt = updatedAt;
      if (proposal.state !== "complete") {
        const error =
          proposal.state === "approval-required"
            ? "Evolution experiments require permission before they can start."
            : executionError(proposal);
        run.state = "failed";
        run.error = error;
        candidate.state = "failed";
        candidate.error = error;
        return run;
      }
      const output = outputRecord(proposal);
      candidate.worktree = outputString(output, "worktree");
      candidate.branch = outputString(output, "branch");
      candidate.proposalParentCommit = outputString(output, "parentCommit");
      candidate.evaluatorSha256 = outputString(output, "evaluatorSha256");
      const evaluatorVersion = output.evaluatorVersion;
      if (typeof evaluatorVersion === "number" && Number.isInteger(evaluatorVersion)) {
        candidate.evaluatorVersion = evaluatorVersion;
      }
      candidate.benchmarkDomains = outputStringArray(output, "benchmarkDomains");
      candidate.sourceEditLineage = outputSourceEditLineage(output);
      candidate.authoredChangedPaths = outputStringArray(output, "authoredChangedPaths");
      candidate.authoredDiffSha256 = outputString(output, "authoredDiffSha256");
      candidate.authoredBytes = finiteNumber(output.authoredBytes);
      candidate.promotionPolicy = sourcePolicy;
      candidate.promotionApprovalRequired = sourcePolicy !== "full";
      const expectedEditPaths = [...new Set((sourceEdits ?? []).map((edit) => edit.path))].sort();
      const authoredLineagePaths = [
        ...new Set((candidate.sourceEditLineage ?? []).map((edit) => edit.path))
      ].sort();
      const typedAuthoringInvalid =
        expectedEditPaths.length > 0 &&
        (
          JSON.stringify(authoredLineagePaths) !== JSON.stringify(expectedEditPaths) ||
          JSON.stringify(candidate.authoredChangedPaths) !== JSON.stringify(expectedEditPaths) ||
          !isSha256(candidate.authoredDiffSha256) ||
          candidate.authoredBytes === undefined ||
          candidate.authoredBytes < 0
        );
      if (
        !candidate.worktree ||
        !candidate.branch ||
        !isCommit(candidate.proposalParentCommit) ||
        !isSha256(candidate.evaluatorSha256) ||
        candidate.evaluatorVersion !== EVOLUTION_EVALUATOR_VERSION ||
        candidate.benchmarkDomains.length === 0 ||
        typedAuthoringInvalid
      ) {
        const error =
          "The isolated evolution proposal did not return verifiable worktree, evaluator, and typed source-edit lineage.";
        run.state = "failed";
        run.error = error;
        candidate.state = "failed";
        candidate.error = error;
      }
      return run;
    });
    if (
      allowAutomaticPromotion &&
      proposedRun.state === "experimenting" &&
      sourcePolicy === "full"
    ) {
      await this.approve({
        brainId: request.brainId,
        candidateId: ids.candidate
      });
      const archive = await this.loadArchive(request.brainId);
      return archive.runs.find((entry) => entry.id === proposedRun.id) ?? proposedRun;
    }
    return proposedRun;
  }

  private async startWorker(
    request: EvolutionStartRequest,
    kind: "neural" | "data" | "substrate" | "architecture" | "weights",
    allowAutomaticPromotion: boolean,
    operation?: AuthorizedNativeCandidateOperation,
    review?: ReviewedTrainingStart
  ): Promise<EvolutionRunRecord> {
    const authority = operation?.authority ?? review?.authority;
    const factorPatch = kind === "weights" && request.weightPatch?.format === "omni-mini-factor-patch" ? request.weightPatch : undefined;
    const miniFactor = factorPatch !== undefined;
    const nativeFormat = (await this.repository.get(request.brainId, false)).config?.nativeArchitecture?.formatVersion;
    const connectedNap = request.nap === true && nativeFormat === 9;
    const connectedFactor = nativeFormat === 9 && factorPatch?.target.startsWith("mini.region.") === true;
    if (operation?.privateMiniRecall && !connectedFactor)
      throw new Error("An authorized private recall check requires a Connected Mini regional factor proposal.");
    if (factorPatch && !connectedFactor && !(nativeFormat === 8 && factorPatch.target.startsWith("mini.decoder.")))
      throw new Error("Use a solo Mini projection for standalone Mini, or a region-qualified projection for Connected Mini.");
    if (connectedFactor && (request.nap || request.practice || request.recursive || request.parentCandidateId || request.latentReplay ||
        request.texts?.length || request.sourceIds?.length || request.geometryHoldouts || request.napDevelopment ||
        request.learningRate !== undefined || (request.epochs ?? 1) !== 1))
      throw new Error("Connected Mini factor proposals use only an inspected patch and the already registered evaluation.");
    if (connectedNap && (request.texts?.length || request.sourceIds?.length || request.parentCandidateId !== undefined ||
        request.learningRate !== undefined || (request.epochs ?? 1) !== 1))
      throw new Error("Connected Mini Nap uses the current attention's saved human messages and the native Nap recipe, not a separate training source or candidate.");
    if (connectedNap && (request.geometryHoldouts === undefined) !== (request.napDevelopment === undefined))
      throw new Error("Select both protected final holdouts and Nap development data, or use the previously registered pair.");
    const objective = cleanObjective(request.objective);
    const texts = operation ? clone(request.texts ?? []) : cleanStringArray(request.texts, "texts") ?? [];
    const sourceIds = operation ? clone(request.sourceIds ?? []) : cleanStringArray(request.sourceIds, "sourceIds") ?? [];
    const objectives = operation ? request.objectives === undefined ? undefined : clone(request.objectives) : cleanStringArray(request.objectives, "objectives");
    const architectureChange =
      kind === "architecture"
        ? normalizeCompatibleArchitectureMutation(request.architectureChange ?? {
            mutation: "grow-experts" as const,
            addExperts: 1
          })
        : undefined;
    const geometryHoldouts = request.geometryHoldouts !== undefined
      ? cleanGeometryHoldouts(request.geometryHoldouts)
      : undefined;
    const epochs = request.epochs ?? 1;
    if (!Number.isSafeInteger(epochs) || epochs < 1) {
      throw new Error("Evolution epochs must be a positive integer.");
    }
    if (
      request.learningRate !== undefined &&
      (!Number.isFinite(request.learningRate) || request.learningRate <= 0)
    ) {
      throw new Error("Evolution learningRate must be positive and finite.");
    }
    const latentReplay =
      request.latentReplay ??
      (!explicitNativeLearning(request) && ["neural", "substrate"].includes(kind) &&
        texts.length === 0 &&
        sourceIds.length === 0);
    const depthLayers = architectureChange?.mutation === "grow-depth" ? architectureChange.addLayers : undefined;
    const expertCount = architectureChange?.mutation === "grow-experts" ? architectureChange.addExperts : undefined;
    const routerNeurons = architectureChange?.mutation === "grow-router" ? architectureChange.addNeurons : undefined;
    const compatibleGrowth = depthLayers !== undefined || expertCount !== undefined || routerNeurons !== undefined;
    const connectedEvolution = nativeFormat === 9 && !connectedNap && !connectedFactor && isConnectedMiniEvolutionKind(kind) &&
      (kind !== "architecture" || compatibleGrowth) ? kind : undefined;
    const explicitTexts = connectedEvolution ? [...new Set(texts)] : [];
    const connectedLatent = connectedEvolution !== undefined && latentReplay && explicitTexts.length === 0 && sourceIds.length === 0;
    const connectedPractice = connectedEvolution === "neural" && request.practice === true;
    if (nativeFormat === 9 && !connectedNap && !connectedFactor && (!connectedEvolution ||
        (!connectedPractice && (connectedLatent ? request.learningRate !== undefined : explicitTexts.length === 0 && sourceIds.length === 0 || latentReplay)) ||
        request.recursive || request.parentCandidateId || request.weightPatch || request.architectureChange && !compatibleGrowth ||
        request.napDevelopment || request.geometryHoldouts || objectives?.length))
      throw new Error("Connected Mini non-Nap Evolution needs explicit or retained text, whole-task practice, or exact latent replay; compatible layout changes can only append layers, experts, or one packed router population.");
    if (kind === "data" && texts.length === 0 && sourceIds.length === 0 && !latentReplay) {
      throw new Error(
        "A data evolution candidate requires texts, retained sourceIds, or latentReplay."
      );
    }
    let provenance: Record<string, unknown>;
    try {
      provenance = clone(request.provenance ?? {});
    } catch {
      throw new Error("Evolution provenance must contain JSON-safe values.");
    }

    const detectedLimitations = await this.detectLimitations(request.brainId);
    const ids = { run: randomUUID(), candidate: randomUUID() };
    const now = new Date().toISOString();
    const initial = await this.mutateArchive(request.brainId, async (archive) => {
      if (review) { await authority?.assertCurrent(); authority?.signal.throwIfAborted(); }
      const parent = request.parentCandidateId
        ? archive.candidates.find((candidate) => candidate.id === request.parentCandidateId)
        : undefined;
      if (request.parentCandidateId && !parent) {
        throw new Error("The parent evolution candidate was not found.");
      }
      if (parent && !["promoted", "awaiting-review"].includes(parent.state)) {
        throw new Error("Only a reviewed or promoted candidate may parent another generation.");
      }
      const sourceToSubstrateReassessment =
        parent?.candidateKind === "source" && kind === "substrate";
      const observedNativeReassessment = parent?.state === "promoted" &&
        request.provenance?.source === "same-native-cortex-action";
      if (
        parent &&
        parent.candidateKind !== kind &&
        !sourceToSubstrateReassessment && !observedNativeReassessment
      ) {
        throw new Error("A worker evolution lineage cannot change candidate kind.");
      }
      const generation = parent ? parent.generation + 1 : 0;
      const limitations = [...detectedLimitations];
      if (parent?.neuralPromotion) {
        limitations.push({
          id: randomUUID(),
          kind: "held-out-evaluation",
          severity: 0.6,
          observedAt: parent.neuralPromotion.createdAt,
          source: "evolution-archive",
          summary: `Reassess promoted ${kind} candidate ${parent.id} against its immutable neural benchmark before extending its improvement process.`
        });
      }
      const strongest = limitations[0];
      const hypothesis = strongest
        ? `If an isolated ${kind} overlay addresses "${objective}" while preserving neural retention and integrity, it should reduce this measured limitation: ${strongest.summary}`
        : `If an isolated ${kind} overlay addresses "${objective}", it should pass immutable capability, retention, integrity, ternary, and resource checks.`;
      const run: EvolutionRunRecord = {
        id: ids.run,
        brainId: request.brainId,
        objective,
        hypothesis,
        limitations,
        state: "experimenting",
        recursive: request.recursive === true,
        generation,
        candidateIds: [ids.candidate],
        createdAt: now,
        updatedAt: now,
        evaluatorVersion: EVOLUTION_EVALUATOR_VERSION,
        evaluatorPolicySha256: EVOLUTION_POLICY_SHA256,
        recursiveAssessmentOf: parent?.id,
        candidateKind: kind
      };
      const candidate: EvolutionCandidateRecord = {
        id: ids.candidate,
        runId: ids.run,
        brainId: request.brainId,
        parentCandidateId: parent?.id,
        generation,
        objective,
        candidateKind: kind,
        hypothesis,
        limitations,
        state: "experimenting",
        createdAt: now,
        updatedAt: now,
        evaluations: [],
        evaluatorVersion: EVOLUTION_EVALUATOR_VERSION,
        benchmarkDomains: connectedNap || connectedFactor || connectedEvolution ? ["held-out-token", "held-out-modality", "held-out-tool"] :
          [...(request.practice === true ? AUTONOMOUS_PRACTICE_BENCHMARK_DOMAINS : WORKER_BENCHMARK_DOMAINS)],
        ...(connectedNap ? { workerSnapshot: { nativeFormat: "mini-connected-nap" }, promotionAvailable: false } : {}),
        ...(connectedFactor ? { workerSnapshot: { nativeFormat: "mini-connected-factor" }, promotionAvailable: false } : {}),
        ...(connectedEvolution ? { workerSnapshot: { nativeFormat: "mini-connected-evolution" }, promotionAvailable: false } : {}),
        workerProtocol: "evolution.*",
        workerSourceIds: sourceIds,
        workerObjectives: objectives,
        continuationRequest: clone(kind === "weights" ? request : { ...request, architectureChange, geometryHoldouts, epochs, latentReplay })
      };
      archive.runs.push(run);
      archive.candidates.push(candidate);
      return run;
    });
    await operation?.onRunCreated?.(ids.run, ids.candidate);

    let proposal: Record<string, unknown>;
    let connectedNapOutcome: ConnectedMiniNapJob | undefined;
    let connectedFactorOutcome: ConnectedMiniFactorOutcome | undefined;
    let connectedEvolutionOutcome: ConnectedMiniEvolutionOutcome | undefined;
    let policy: ToolPermissionLevel;
    this.activeRuns.set(ids.run, request.brainId);
    const boundaryWait = (explicitNativeLearning(request) || connectedFactor || connectedEvolution || review) && !operation ? new AbortController() : undefined;
    if (boundaryWait) this.queuedNativeLearningRuns.set(ids.run, boundaryWait);
    review?.onAccepted(initial);
    try {
      await authority?.assertCurrent(); authority?.signal.throwIfAborted();
      policy = await this.assertWorkerPermission(request.brainId, "experiment", kind);
      const permissionToolId = kind === "weights" ? "brain.weights" : "source.self-modify";
      const permissionRecord = (await this.repository.get(request.brainId)).toolPermissions?.find((value) => value.toolId === permissionToolId);
      await persistAuthorizedToolIntent(this.repository.brainDirectory(request.brainId), {
        brainId: request.brainId, toolId: permissionToolId, action: "experiment",
        arguments: {
          candidateKind: kind, objective, texts, sourceIds, epochs,
          architectureChange, provenance,
          ...(request.nap !== undefined ? { nap: request.nap } : {}),
          ...(request.practice !== undefined ? { practice: request.practice } : {}),
          ...(connectedLatent ? { latentReplay: true } : {}),
          ...(request.napDevelopment !== undefined ? { napDevelopment: clone(request.napDevelopment) } : {}),
          ...(kind === "weights" ? { weightPatch: request.weightPatch } : {}),
          ...(geometryHoldouts ? { geometryHoldouts } : {}),
          neuralActionId: provenance.neuralActionId, chatTurnId: provenance.chatTurnId
        }
      }, { id: ids.run, requestId: ids.run, startedAt: now, permission: policy, permissionRevision: JSON.stringify(permissionRecord ?? { level: policy }) });
      await this.assertWorkerPermission(request.brainId, "experiment", kind);
      await authority?.assertCurrent(); authority?.signal.throwIfAborted();
      const recursiveParent = request.parentCandidateId
        ? (await this.loadArchive(request.brainId)).candidates.find((entry) => entry.id === request.parentCandidateId)
        : undefined;
      const propose = async () => {
        if (boundaryWait) {
          boundaryWait.signal.throwIfAborted();
          this.queuedNativeLearningRuns.delete(ids.run);
        }
        if (explicitNativeLearning(request) || connectedFactor || connectedEvolution || review) {
          const current = await this.nativeToolRun(request.brainId, ids.run);
          if (current?.state !== "experimenting") throw new Error("The native learning operation was stopped before the learning boundary.");
          await this.assertWorkerPermission(request.brainId, "experiment", kind);
        }
        if (connectedNap) {
          const saved = await this.repository.readConnectedMiniLifecycleSource(request.brainId, authority?.signal);
          if (!saved || saved.suspendedCheckpointId || (!geometryHoldouts && !saved.napEvaluationRegistered))
            throw new Error("Connected Mini Nap needs a quiet loaded brain and its registered final holdouts and development data.");
          const result = checkedConnectedMiniNapJob(await this.workerRequest("connected_mini_nap", request.brainId, {
            jobId: ids.run, ...(geometryHoldouts ? { geometryHoldouts, napDevelopment: clone(request.napDevelopment!) } : {})
          }, 30 * 60_000, ids.run, authority, kind), request.brainId, ids.run);
          const after = await this.repository.readConnectedMiniLifecycleSource(request.brainId);
          if (!after || after.descriptor.sha256 !== saved.descriptor.sha256 || after.suspendedCheckpointId ||
              after.selectedRootSha256 !== result.originalRootSha256 || !geometryHoldouts && saved.selectedRootSha256 !== result.originalRootSha256)
            throw new Error("The Connected Mini Nap outcome no longer matches its original saved Root.");
          connectedNapOutcome = result;
          return { ...result };
        }
        if (connectedFactor && factorPatch) {
          const saved = await this.repository.readConnectedMiniLifecycleSource(request.brainId, operation?.authority.signal);
          if (!saved || saved.suspendedCheckpointId || !saved.napEvaluationRegistered)
            throw new Error("Connected Mini factor edits need the quiet loaded original and its registered protected evaluation.");
          const recall = operation?.privateMiniRecall;
          const result = checkedConnectedMiniFactorOutcome(await this.workerRequest("connected_mini_factor", request.brainId, {
            jobId: ids.run, weightPatch: factorPatch, ...(recall ? { unlearningRecall: recall.operand } : {})
          }, 30 * 60_000, ids.run, authority, kind, recall?.admission), {
            brainId: request.brainId, operationId: ids.run, rootSha256: saved.selectedRootSha256,
            architectureSha256: saved.descriptor.sha256, baseParameterChecksum: factorPatch.baseParameterChecksum
          }, recall?.operand);
          const after = await this.repository.readConnectedMiniLifecycleSource(request.brainId);
          if (!after || after.suspendedCheckpointId || !after.napEvaluationRegistered ||
              after.selectedRootSha256 !== saved.selectedRootSha256 || after.descriptor.sha256 !== saved.descriptor.sha256)
            throw new Error("The Connected Mini factor evaluation lost its original selected Root.");
          connectedFactorOutcome = result;
          return {};
        }
        if (connectedEvolution) {
          const saved = await this.repository.readConnectedMiniLifecycleSource(request.brainId, authority?.signal);
          if (!saved || saved.suspendedCheckpointId || !saved.napEvaluationRegistered)
            throw new Error("Connected Mini Evolution needs its quiet loaded original and registered protected evaluation.");
          const retained = await this.connectedMiniEvolutionCorpus(request.brainId, explicitTexts, sourceIds, authority?.signal);
          const result = checkedConnectedMiniEvolution(await this.workerRequest("connected_mini_evolution", request.brainId,
            { jobId: ids.run, candidateKind: connectedEvolution, texts: retained.texts, epochs,
              ...(connectedLatent ? { latentReplay: true } : {}),
              ...(connectedPractice ? { practice: true } : {}),
              ...(depthLayers !== undefined ? { depthLayers } : {}),
              ...(expertCount !== undefined ? { expertCount } : {}),
              ...(routerNeurons !== undefined ? { routerNeurons } : {}),
              ...(retained.sources.length ? { retainedSources: retained.sources } : {}),
              ...(request.learningRate !== undefined ? { learningRate: request.learningRate } : {}) },
            30 * 60_000, ids.run, authority, kind, undefined, retained.sources.length ? async () => {
              const current = await this.connectedMiniEvolutionCorpus(request.brainId, explicitTexts, sourceIds, authority?.signal);
              if (JSON.stringify(current.sources) !== JSON.stringify(retained.sources))
                throw new Error("Connected Mini Evolution retained source changed before native dispatch.");
            } : undefined), request.brainId, ids.run, connectedEvolution);
          const after = await this.repository.readConnectedMiniLifecycleSource(request.brainId);
          if (result.originalRootSha256 !== saved.selectedRootSha256 || result.architectureSha256 !== saved.descriptor.sha256 ||
              (connectedPractice ? result.source.mode !== "whole-task-practice" :
                connectedLatent ? result.source.mode !== "retained-latent-replay" : result.source.mode !== undefined ||
                result.source.sha256 !== connectedMiniEvolutionSourceSha256(connectedEvolution, epochs, retained.texts, retained.sources,
                  depthLayers, expertCount, routerNeurons) ||
                result.source.examples !== retained.texts.length) || result.source.epochs !== epochs || result.source.depthLayers !== depthLayers ||
              result.source.expertCount !== expertCount || result.source.routerNeurons !== routerNeurons ||
              !after || after.selectedRootSha256 !== saved.selectedRootSha256 || after.descriptor.sha256 !== saved.descriptor.sha256 ||
              !after.napEvaluationRegistered || after.suspendedCheckpointId)
            throw new Error("Connected Mini Evolution changed its selected Root or exact authorized training source.");
          connectedEvolutionOutcome = result;
          return {};
        }
        return this.workerRequest<Record<string, unknown>>(
        "evolution.propose",
        request.brainId,
        {
          jobId: ids.run,
          texts,
          sourceIds,
          epochs,
          learningRate: request.learningRate,
          latentReplay,
          ...(request.nap !== undefined ? { nap: request.nap } : {}),
          ...(request.practice !== undefined ? { practice: request.practice } : {}),
          ...(request.napDevelopment !== undefined ? { napDevelopment: clone(request.napDevelopment) } : {}),
          objectives,
          architectureChange,
          ...(kind === "weights" ? { weightPatch: request.weightPatch } : {}),
          ...(geometryHoldouts ? { geometryHoldouts } : {}),
          provenance: {
            ...provenance,
            runtimeRequestId: ids.run,
            objective,
            hypothesis: initial.hypothesis,
            limitationEvidence: initial.limitations,
            route: kind
          },
          recursiveParentCandidateId: recursiveParent?.workerCandidateId
        },
        30 * 60_000,
        ids.run,
        authority,
        kind
        );
      };
      // Model-origin requests already own this writer through the native job
      // service. Only direct UI requests join it here; nesting would deadlock.
      const writeSignal = review && boundaryWait ? AbortSignal.any([review.authority.signal, boundaryWait.signal]) : boundaryWait?.signal;
      proposal = (explicitNativeLearning(request) || connectedFactor || connectedEvolution || review) && !operation
        ? await withBrainWrite(this.repository, request.brainId, propose, writeSignal)
        : await propose();
      if (request.nap === true && !connectedNapOutcome) requireNapCompletionEvidence(proposal.nap, proposal.status === "rejected");
      if (request.practice === true && !connectedEvolutionOutcome)
        requireAutonomousPracticeCompletionEvidence(proposal.practice, proposal.status === "rejected", proposal.practiceTrainingProofSha256);
    } catch (error) {
      const message = errorMessage(error);
      return this.mutateArchive(request.brainId, (archive) => {
        const run = archive.runs.find((entry) => entry.id === initial.id);
        const candidate = archive.candidates.find((entry) => entry.id === ids.candidate);
        if (!run || !candidate) throw new Error("The evolution archive changed unexpectedly.");
        if (["stopping", "stopped"].includes(run.state)) return run;
        const updatedAt = new Date().toISOString();
        run.state = "failed";
        run.error = message;
        run.updatedAt = updatedAt;
        candidate.state = "failed";
        candidate.error = message;
        candidate.updatedAt = updatedAt;
        return run;
      });
    } finally {
      if (boundaryWait) this.queuedNativeLearningRuns.delete(ids.run);
      if (this.activeRuns.get(ids.run) === request.brainId) {
        this.activeRuns.delete(ids.run);
      }
    }

    if (connectedNapOutcome) return this.recordConnectedMiniNapOutcome(request.brainId, ids.run, ids.candidate, connectedNapOutcome);
    if (connectedEvolutionOutcome) {
      const run = await this.recordConnectedMiniEvolutionOutcome(request.brainId, ids.run, ids.candidate, connectedEvolutionOutcome);
      if (connectedPractice && run.state === "awaiting-review" && this.miniNapInstaller && operation?.deferInstallation &&
          allowAutomaticPromotion && (policy === "auto" || policy === "full")) {
        const candidate = (await this.loadArchive(request.brainId)).candidates.find(value => value.id === ids.candidate);
        if (!candidate) throw new Error("The exact Connected Mini practice candidate disappeared.");
        const { authority } = operation;
        let consumed = false;
        await operation.deferInstallation(async () => {
          if (consumed) throw new Error("The authorized practice installation was already consumed.");
          consumed = true;
          await authority.assertCurrent();
          return this.installReviewedMiniNap(candidate, "promote", authority);
        });
      }
      return run;
    }
    if (connectedFactorOutcome) {
      const run = await this.recordConnectedMiniFactorOutcome(request.brainId, ids.run, ids.candidate, connectedFactorOutcome);
      if (run.state === "awaiting-review" && connectedFactorOutcome.unlearningRecall && operation?.privateMiniRecall &&
          operation.deferInstallation && allowAutomaticPromotion && (policy === "auto" || policy === "full")) {
        const current = (await this.loadArchive(request.brainId)).candidates.find(value => value.id === ids.candidate);
        if (!current) throw new Error("The exact Connected Mini forgetting candidate disappeared.");
        const { authority } = operation;
        let consumed = false;
        await operation.deferInstallation(async () => {
          if (consumed) throw new Error("The authorized forgetting installation was already consumed.");
          consumed = true;
          await authority.assertCurrent();
          return this.installReviewedMiniNap(current, "promote", authority);
        });
      }
      return run;
    }
    const proposedRun = await this.mutateArchive(request.brainId, (archive) => {
      const run = archive.runs.find((entry) => entry.id === initial.id);
      const candidate = archive.candidates.find((entry) => entry.id === ids.candidate);
      if (!run || !candidate) throw new Error("The evolution archive changed unexpectedly.");
      if (["stopping", "stopped"].includes(run.state)) return run;
      const updatedAt = new Date().toISOString();
      run.updatedAt = updatedAt;
      candidate.updatedAt = updatedAt;
      const workerCandidateId = outputString(proposal, "id");
      const workerStatus = outputString(proposal, "status");
      const benchmarkSha256 = outputString(proposal, "benchmarkSha256");
      const baselineManifestSha256 = outputString(proposal, "baselineManifestSha256");
      const parentParameterChecksum = outputString(proposal, "parentParameterChecksum");
      const parentStateChecksum = outputString(proposal, "parentStateChecksum");
      const candidateParameterChecksum = outputString(proposal, "candidateParameterChecksum");
      const candidateStateChecksum = outputString(proposal, "candidateStateChecksum");
      const candidateDiffSha256 = outputString(proposal, "candidateDiffSha256");
      const candidateType = outputString(proposal, "candidateType");
      const validIdentity =
        Boolean(workerCandidateId && /^[a-f0-9]{32}$/i.test(workerCandidateId)) &&
        isSha256(benchmarkSha256) &&
        isSha256(baselineManifestSha256) &&
        isSha256(parentParameterChecksum) &&
        isSha256(parentStateChecksum) &&
        isSha256(candidateParameterChecksum) &&
        isSha256(candidateStateChecksum) &&
        isSha256(candidateDiffSha256) &&
        (request.practice !== true || candidateType === "neural" &&
          recordValue(proposal.practice).sourceParameterSha256 === parentParameterChecksum &&
          recordValue(proposal.practice).finalParameterSha256 === candidateParameterChecksum) &&
        (kind !== "architecture" || candidateType === "architecture") &&
        (kind !== "weights" || candidateType === "weights" && proposal.directPatchCompleted === true) &&
        (!miniFactor || proposal.nativeFormat === "mini-littlebit" && proposal.promotionAvailable === false) &&
        (!(nativeFormat === 8 && request.practice === true) || proposal.nativeFormat === "mini-littlebit" &&
          proposal.practiceRequested === true && proposal.promotionAvailable === false);
      if (!validIdentity || !["ready", "rejected"].includes(workerStatus ?? "")) {
        const error =
          "The worker evolution proposal did not return a complete candidate, baseline, benchmark, and state-checksum identity.";
        run.state = "failed";
        run.error = error;
        candidate.state = "failed";
        candidate.error = error;
        return run;
      }
      candidate.workerCandidateId = workerCandidateId;
      candidate.workerStatus = workerStatus;
      candidate.workerBenchmarkSha256 = benchmarkSha256;
      candidate.workerBaselineManifestSha256 = baselineManifestSha256;
      candidate.workerParentParameterChecksum = parentParameterChecksum;
      candidate.workerParentStateChecksum = parentStateChecksum;
      candidate.workerCandidateParameterChecksum = candidateParameterChecksum;
      candidate.workerCandidateStateChecksum = candidateStateChecksum;
      candidate.workerCandidateDiffSha256 = candidateDiffSha256;
      candidate.workerSourceIds = outputStringArray(proposal, "sourceIds");
      candidate.workerObjectives = outputStringArray(proposal, "objectives");
      candidate.workerSnapshot = clone(proposal);
      if (miniFactor || (nativeFormat === 8 && request.practice === true)) {
        candidate.promotionAvailable = false;
        candidate.benchmarkDomains = (request.practice === true ? AUTONOMOUS_PRACTICE_BENCHMARK_DOMAINS : WORKER_BENCHMARK_DOMAINS)
          .map(domain => domain === "ternary-integrity" ? "littlebit-integrity" : domain);
      }
      candidate.evaluatorSha256 = benchmarkSha256;
      candidate.promotionPolicy = policy;
      candidate.promotionApprovalRequired =
        policy === "ask" || (policy === "auto" && kind === "architecture");
      if (workerStatus === "rejected") {
        const reason = outputString(proposal, "reason") ?? "The worker rejected the candidate.";
        candidate.state = "rejected";
        candidate.error = reason;
        run.state = "rejected";
        run.error = reason;
      }
      return run;
    });
    const automaticPromotion =
      allowAutomaticPromotion &&
      proposedRun.state === "experimenting" &&
      (
        (["neural", "data", "substrate", "weights"].includes(kind) &&
          ["auto", "full"].includes(policy)) ||
        (kind === "architecture" && policy === "full")
      );
    if (automaticPromotion) {
      await operation?.authority.assertCurrent(); operation?.authority.signal.throwIfAborted();
      await this.approve({
        brainId: request.brainId,
        candidateId: ids.candidate
      }, operation?.authority, operation?.deferReassessment, operation?.deferInstallation);
      const archive = await this.loadArchive(request.brainId);
      return (
        archive.runs.find((entry) => entry.id === proposedRun.id) ??
        proposedRun
      );
    }
    return proposedRun;
  }

  private async recordConnectedMiniNapOutcome(brainId: string, runId: string, id: string, outcome: ConnectedMiniNapJob): Promise<EvolutionRunRecord> {
    return this.mutateArchive(brainId, archive => {
      const run = archive.runs.find(value => value.id === runId), candidate = archive.candidates.find(value => value.id === id);
      if (!run || !candidate || candidate.workerSnapshot?.nativeFormat !== "mini-connected-nap")
        throw new Error("Connected Mini Nap lost its original app-owned run.");
      const now = new Date().toISOString();
      candidate.workerSnapshot = { nativeFormat: "mini-connected-nap", nap: clone(outcome), promotionAvailable: false };
      candidate.promotionAvailable = outcome.status === "candidate-staged" && this.miniNapInstaller !== undefined;
      candidate.workerStatus = outcome.status;
      candidate.workerCandidateId = outcome.candidate?.candidateId;
      candidate.workerCandidateParameterChecksum = outcome.learner?.parameterSha256;
      candidate.workerBenchmarkSha256 = outcome.evaluation?.benchmarkSha256;
      if (outcome.evaluation) candidate.evaluations.push({ id: randomUUID(), createdAt: now, passed: outcome.evaluation.passed,
        evaluatorVersion: candidate.evaluatorVersion, evaluatorSha256: outcome.evaluation.benchmarkSha256, boundaryPassed: outcome.evaluation.passed,
        benchmarkDomains: candidate.benchmarkDomains, checks: [{ name: "registeredTokenMediaTool", passed: outcome.evaluation.passed }],
        baselineChecks: [], regressions: [], resources: {}, workerEvaluationSha256: outcome.evaluation.sha256,
        workerMetrics: { ...outcome.learner, sourceExamples: outcome.source.examples },
        ...(outcome.evaluation.passed ? {} : { rejectionReason: "The full registered paired evaluation did not pass." }) });
      if (!["stopping", "stopped"].includes(run.state)) {
        candidate.state = run.state = outcome.status === "candidate-staged" ? "awaiting-review" : "rejected";
        candidate.error = run.error = outcome.status === "no-eligible-context" ? "No eligible retained human messages in the current attention." :
          outcome.status === "holdouts-rejected" ? "Nap candidate did not pass the registered evaluation; the original brain was not promoted." : undefined;
      }
      candidate.updatedAt = run.updatedAt = now;
      return run;
    });
  }

  private async recordConnectedMiniEvolutionOutcome(brainId: string, runId: string, id: string,
    outcome: ConnectedMiniEvolutionOutcome): Promise<EvolutionRunRecord> {
    return this.mutateArchive(brainId, archive => {
      const run = archive.runs.find(value => value.id === runId), candidate = archive.candidates.find(value => value.id === id);
      if (!run || !candidate || candidate.workerSnapshot?.nativeFormat !== "mini-connected-evolution" ||
          candidate.candidateKind !== outcome.candidateKind)
        throw new Error("Connected Mini Evolution lost its original app-owned candidate.");
      const now = new Date().toISOString(), passed = outcome.evaluation.passed;
      candidate.workerSnapshot = { nativeFormat: "mini-connected-evolution", evolution: clone(outcome), promotionAvailable: false };
      candidate.workerStatus = outcome.status;
      candidate.workerCandidateId = outcome.candidate?.candidateId;
      candidate.workerParentParameterChecksum = outcome.originalParameterSha256;
      candidate.workerCandidateParameterChecksum = outcome.candidateParameterSha256;
      candidate.workerBenchmarkSha256 = outcome.evaluation.benchmarkSha256;
      candidate.promotionAvailable = passed && this.miniNapInstaller !== undefined;
      candidate.promotionApprovalRequired = passed;
      candidate.evaluations.push({ id: randomUUID(), createdAt: now, passed, boundaryPassed: passed,
        evaluatorVersion: candidate.evaluatorVersion, evaluatorSha256: outcome.evaluation.benchmarkSha256,
        benchmarkDomains: candidate.benchmarkDomains, checks: [{ name: "registeredTokenMediaTool", passed },
          ...(outcome.source.mode === "whole-task-practice" ? [{ name: "independentWholeTaskPractice", passed }] : [])],
        baselineChecks: [], regressions: [], resources: {}, workerEvaluationSha256: outcome.evaluation.sha256,
        workerMetrics: { ...outcome.source },
        ...(passed ? {} : { rejectionReason: "The protected paired evaluation did not improve; nothing was installed." }) });
      if (!["stopping", "stopped"].includes(run.state)) {
        candidate.state = run.state = passed ? "awaiting-review" : "rejected";
        candidate.error = run.error = passed ? undefined : "Connected Mini Evolution did not pass protected paired evaluation.";
      }
      candidate.updatedAt = run.updatedAt = now;
      return run;
    });
  }

  private async connectedMiniEvolutionCorpus(brainId: string, provided: readonly string[], sourceIds: readonly string[],
    signal?: AbortSignal): Promise<{ texts: string[]; sources: ConnectedMiniRetainedEvolutionSource[] }> {
    const texts = new Set(provided), sources: ConnectedMiniRetainedEvolutionSource[] = [];
    for (const sourceId of new Set(sourceIds)) {
      signal?.throwIfAborted();
      if (!/^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$/.test(sourceId))
        throw new Error("Connected Mini Evolution requires the original retained source ID.");
      const source = await this.repository.trainingSourceById(brainId, sourceId);
      if (!source || source.id !== sourceId || !isSha256(source.contentHash) || source.rawTextRetained !== true ||
          typeof source.rawText !== "string" || !source.rawText.trim() || source.rawText.includes("\0"))
        throw new Error(`Connected Mini Evolution needs exact retained text for source ${sourceId}; it will not substitute another source or replay.`);
      const text = source.rawText;
      texts.add(text);
      sources.push({ id: sourceId, contentSha256: source.contentHash, textSha256: createHash("sha256").update(text, "utf8").digest("hex") });
    }
    signal?.throwIfAborted();
    return { texts: [...texts], sources };
  }

  private async recordConnectedMiniFactorOutcome(brainId: string, runId: string, id: string, outcome: ConnectedMiniFactorOutcome): Promise<EvolutionRunRecord> {
    return this.mutateArchive(brainId, archive => {
      const run = archive.runs.find(value => value.id === runId), candidate = archive.candidates.find(value => value.id === id);
      if (!run || !candidate || candidate.workerSnapshot?.nativeFormat !== "mini-connected-factor")
        throw new Error("Connected Mini factor evaluation lost its app-owned run.");
      const now = new Date().toISOString();
      candidate.workerSnapshot = { nativeFormat: "mini-connected-factor", ...outcome };
      candidate.promotionAvailable = outcome.passed && this.miniNapInstaller !== undefined;
      candidate.workerStatus = outcome.passed ? "candidate-staged" : "not-improved";
      candidate.workerCandidateId = outcome.candidateId;
      candidate.workerCandidateParameterChecksum = outcome.candidateParameterChecksum;
      candidate.workerBenchmarkSha256 = outcome.benchmarkSha256;
      candidate.evaluations.push({ id: randomUUID(), createdAt: now, passed: outcome.passed, boundaryPassed: outcome.passed,
        evaluatorVersion: candidate.evaluatorVersion, evaluatorSha256: outcome.benchmarkSha256,
        benchmarkDomains: candidate.benchmarkDomains, checks: [{ name: "registeredTokenMediaTool", passed: outcome.passed },
          ...(outcome.unlearningRecall ? [{ name: "limitedTargetRecallChanged", passed: true }] : [])],
        baselineChecks: [], regressions: [], resources: {}, workerEvaluationSha256: outcome.evaluationSha256,
        ...(outcome.passed ? {} : { rejectionReason: "The protected paired evaluation did not improve; nothing was installed." }) });
      if (!["stopping", "stopped"].includes(run.state)) {
        candidate.state = run.state = outcome.passed ? "awaiting-review" : "rejected";
        candidate.error = run.error = outcome.passed ? undefined : "The protected paired evaluation did not improve; nothing was installed.";
      }
      candidate.updatedAt = run.updatedAt = now;
      return run;
    });
  }

  private async syncWorkerArchive(brainId: string): Promise<void> {
    let archive = await this.loadArchive(brainId);
    if (this.miniFactorRecovery && archive.candidates.some(candidate => candidate.miniFactorInstallAttempt)) {
      await this.reconcileMiniFactorArchive(brainId, archive.candidates);
      archive = await this.loadArchive(brainId);
    }
    if (this.miniNapRecovery && archive.candidates.some(candidate => candidate.miniNapInstallAttempt)) {
      await this.reconcileMiniNapArchive(brainId, archive.candidates);
      archive = await this.loadArchive(brainId);
    }
    const workerCandidates = archive.candidates.filter(
      (candidate) => candidate.candidateKind !== "source" && candidate.workerCandidateId &&
        !soloMiniColdCandidate(candidate) && !connectedMiniPairedCandidate(candidate.workerSnapshot?.nativeFormat)
    );
    if (!this.engine || workerCandidates.length === 0) return;
    let listed: Record<string, unknown>;
    try {
      listed = await this.workerRequest<Record<string, unknown>>(
        "evolution.list",
        brainId,
        workerCandidates.reduce<Record<string, true>>((flags, candidate) => ({ ...flags, ...nativeLearningFlags(candidate.continuationRequest) }), {})
      );
    } catch (error) {
      await this.mutateArchive(brainId, (current) => {
        const message = errorMessage(error);
        for (const candidate of current.candidates) {
          if (candidate.candidateKind !== "source" && candidate.workerCandidateId &&
              !soloMiniColdCandidate(candidate) && !connectedMiniPairedCandidate(candidate.workerSnapshot?.nativeFormat)) {
            candidate.workerSyncError = message;
          }
        }
        return true;
      });
      return;
    }
    const values = Array.isArray(listed.candidates)
      ? listed.candidates
          .filter(
            (entry): entry is Record<string, unknown> =>
              typeof entry === "object" && entry !== null && !Array.isArray(entry)
          )
      : [];
    const byId = new Map(
      values
        .map((entry) => [outputString(entry, "id"), entry] as const)
        .filter((entry): entry is [string, Record<string, unknown>] => Boolean(entry[0]))
    );
    await this.mutateArchive(brainId, (current) => {
      for (const candidate of current.candidates) {
        if (candidate.candidateKind === "source" || !candidate.workerCandidateId || connectedMiniPairedCandidate(candidate.workerSnapshot?.nativeFormat) ||
            soloMiniColdCandidate(candidate)) continue;
        const snapshot = byId.get(candidate.workerCandidateId);
        if (!snapshot) {
          candidate.workerSyncError =
            "The worker candidate is absent from the authoritative candidate list.";
          continue;
        }
        candidate.workerSyncError = undefined;
        const awaitingInstallReceipt = candidate.workerSnapshot?.nativeInstallationCommitted === true;
        candidate.workerSnapshot = { ...clone(snapshot), ...(awaitingInstallReceipt ? { nativeInstallationCommitted: true } : {}) };
        const status = outputString(snapshot, "status");
        candidate.workerStatus = status;
        const synchronizedState = workerState(status);
        if (
          synchronizedState &&
          !["stopping", "stopped", "rolled-back"].includes(candidate.state)
        ) {
          candidate.state = synchronizedState;
        }
        const reason = outputString(snapshot, "reason");
        if (reason && ["rejected", "failed"].includes(candidate.state)) {
          candidate.error = reason;
        }
      }
      return true;
    });
  }

  async stop(brainId: string, runId: string, authority?: HostActionOriginAuthority): Promise<EvolutionRunRecord> {
    const key = `${brainId}\0${runId}`;
    const existing = this.stopOperations.get(key);
    if (existing) return existing;
    const operation = this.stopRun(brainId, runId, authority).finally(() => {
      if (this.stopOperations.get(key) === operation) {
        this.stopOperations.delete(key);
      }
    });
    this.stopOperations.set(key, operation);
    return operation;
  }

  private async stopRun(brainId: string, runId: string, authority?: HostActionOriginAuthority): Promise<EvolutionRunRecord> {
    await authority?.assertCurrent(); authority?.signal.throwIfAborted();
    const nativePromotion = this.nativePromotions.get(`${brainId}\0${runId}`);
    this.nativeInstallations.get(`${brainId}\0${runId}`)?.abort(new Error("Native evolution installation was stopped."));
    const stopping = await this.mutateArchive(brainId, (archive) => {
      const run = archive.runs.find((entry) => entry.id === runId);
      if (!run) throw new Error("The evolution run was not found.");
      if (["promoted", "rolled-back"].includes(run.state)) {
        throw new Error("A completed evolution run cannot be stopped.");
      }
      if (run.state === "stopped") return run;
      const now = new Date().toISOString();
      run.state = "stopping";
      run.error = undefined;
      run.updatedAt = now;
      for (const candidate of archive.candidates) {
        if (
          candidate.runId !== run.id ||
          ["promoted", "rolled-back"].includes(candidate.state)
        ) {
          continue;
        }
        candidate.state = "stopping";
        candidate.error = undefined;
        candidate.updatedAt = now;
      }
      return run;
    });
    if (stopping.state === "stopped") return stopping;

    this.stoppingRuns.add(runId);
    try {
      const archive = await this.loadArchive(brainId);
      const candidates = archive.candidates.filter((candidate) => candidate.runId === runId);
      if (nativePromotion) {
        // The held replacement scope, not a newly loaded worker, owns this
        // continuation. Wait for its real receipt/unwind before reporting Stop.
        await nativePromotion.catch(() => undefined);
        return this.mutateArchive(brainId, current => {
          const run = current.runs.find(entry => entry.id === runId);
          if (!run) throw new Error("The native installation run disappeared during Stop.");
          if (["promoted", "rolled-back"].includes(run.state)) return run;
          const affected = current.candidates.filter(entry => entry.runId === runId);
          if (affected.some(entry => entry.workerSnapshot?.nativeInstallationCommitted === true || entry.miniNapInstallAttempt)) {
            throw new Error("Native replacement committed before Stop but its final receipt is unresolved; inspect the retained recovery point.");
          }
          run.state = "stopped"; run.error = undefined; run.updatedAt = new Date().toISOString();
          for (const entry of affected) { entry.state = "stopped"; entry.error = undefined; entry.updatedAt = run.updatedAt; }
          return run;
        });
      }
      const workerCandidates = candidates.filter(
        (candidate) => candidate.candidateKind !== "source"
      );
      const connectedMiniPrivate = workerCandidates.some(candidate => connectedMiniPairedCandidate(candidate.workerSnapshot?.nativeFormat));
      const boundaryWait = this.queuedNativeLearningRuns.get(runId);
      if (boundaryWait) {
        boundaryWait.abort(new Error("Queued native learning was stopped."));
        return this.mutateArchive(brainId, current => {
          const run = current.runs.find(entry => entry.id === runId);
          if (!run) throw new Error("The queued native learning run disappeared during Stop.");
          run.state = "stopped"; run.updatedAt = new Date().toISOString();
          for (const candidate of current.candidates.filter(entry => entry.runId === runId)) {
            candidate.state = "stopped"; candidate.updatedAt = run.updatedAt;
          }
          return run;
        });
      }
      const workerCandidateIds = workerCandidates
        .map((candidate) => candidate.workerCandidateId)
        .filter((value): value is string => Boolean(value));

      if (this.tools.cancelAndWait) {
        await authority?.assertCurrent(); authority?.signal.throwIfAborted();
        await this.tools.cancelAndWait(brainId, runId);
      } else {
        await authority?.assertCurrent(); authority?.signal.throwIfAborted();
        this.tools.cancel(brainId, runId);
      }

      if (workerCandidates.length > 0 && this.engine?.cancelRequest) {
        await authority?.assertCurrent(); authority?.signal.throwIfAborted();
        const termination = await this.engine.cancelRequest(runId);
        if (termination.phase !== "not-found" && !termination.acknowledged) {
          throw new Error(
            `Evolution request ${runId} did not acknowledge cancellation.`
          );
        }
        if (
          termination.phase === "running" &&
          !termination.workerTerminationAcknowledged && !(connectedMiniPrivate && termination.connectedMiniNapCancellationAcknowledged)
        ) {
          throw new Error(
            `Evolution worker for ${runId} did not acknowledge process termination.`
          );
        }
      }

      let acknowledgedWorkerCandidateIds = workerCandidateIds;
      if (workerCandidates.length > 0 && !connectedMiniPrivate) {
        const acknowledgement = await this.workerRequest<Record<string, unknown>>(
          "cancel",
          brainId,
          {
            jobId: runId,
            kind: "neural-evolution-proposal",
            reason: "Stopped by operator.",
            candidateIds: workerCandidateIds,
            ...workerCandidates.reduce<Record<string, true>>((flags, candidate) => ({ ...flags, ...nativeLearningFlags(candidate.continuationRequest) }), {})
          },
          30_000,
          `${runId}.cancel`,
          authority
        );
        if (
          acknowledgement.jobId !== runId ||
          acknowledgement.cancelled !== true ||
          acknowledgement.acknowledged !== true
        ) {
          throw new Error("The neural worker returned an invalid cancellation acknowledgement.");
        }
        acknowledgedWorkerCandidateIds = outputStringArray(
          acknowledgement,
          "candidateIds"
        );
      }

      return this.mutateArchive(brainId, (current) => {
        const run = current.runs.find((entry) => entry.id === runId);
        if (!run) throw new Error("The evolution run was not found.");
        const now = new Date().toISOString();
        run.state = "stopped";
        run.error = undefined;
        run.updatedAt = now;
        for (const candidate of current.candidates) {
          if (
            candidate.runId !== run.id ||
            ["promoted", "rolled-back"].includes(candidate.state)
          ) {
            continue;
          }
          candidate.state = "stopped";
          candidate.error = undefined;
          if (
            candidate.candidateKind !== "source" &&
            !candidate.workerCandidateId &&
            acknowledgedWorkerCandidateIds.length === 1
          ) {
            candidate.workerCandidateId = acknowledgedWorkerCandidateIds[0];
          }
          if (
            candidate.workerCandidateId &&
            acknowledgedWorkerCandidateIds.includes(candidate.workerCandidateId)
          ) {
            candidate.workerStatus = "rejected";
          }
          candidate.updatedAt = now;
        }
        return run;
      });
    } catch (error) {
      const message = errorMessage(error);
      await this.mutateArchive(brainId, (archive) => {
        const run = archive.runs.find((entry) => entry.id === runId);
        if (!run || run.state === "stopped") return false;
        run.state = "stopping";
        run.error = `Cancellation is still awaiting acknowledgement: ${message}`;
        run.updatedAt = new Date().toISOString();
        return true;
      });
      throw error;
    } finally {
      this.stoppingRuns.delete(runId);
    }
  }

  async listCandidates(brainId: string, runId?: string): Promise<EvolutionCandidateRecord[]> {
    let archive = await this.loadArchive(brainId);
    const workerBusy = [...this.activeRuns.entries()].some(
      ([activeRunId, activeBrainId]) =>
        activeBrainId === brainId && (!runId || activeRunId === runId)
    );
    const persistentlyStopping = archive.candidates.some(
      (candidate) =>
        (!runId || candidate.runId === runId) && candidate.state === "stopping"
    );
    if (
      !workerBusy &&
      !persistentlyStopping &&
      !(runId && this.stoppingRuns.has(runId))
    ) {
      await this.syncWorkerArchive(brainId);
      archive = await this.loadArchive(brainId);
    }
    return clone(
      archive.candidates
        .filter((candidate) => !runId || candidate.runId === runId)
        .map(candidate => {
          if (connectedMiniPairedCandidate(candidate.workerSnapshot?.nativeFormat)) {
            const { miniNapInstallAttempt, ...publicRecord } = candidate;
            return { ...publicRecord, ...(miniNapInstallAttempt ? { installationReceiptPending: true } : {}),
              promotionAvailable: !miniNapInstallAttempt && this.miniNapInstaller !== undefined &&
                (candidate.workerSnapshot?.nativeFormat !== "mini-connected-factor" ||
                  isSha256(outputString(candidate.workerSnapshot, "prospectiveRootSha256"))) &&
                candidate.state === "awaiting-review" && candidate.workerStatus === "candidate-staged" && candidate.evaluations.at(-1)?.passed === true };
          }
          if (!soloMiniColdCandidate(candidate)) return candidate;
          const { miniFactorInstallAttempt, ...publicRecord } = candidate;
          return { ...publicRecord, ...(miniFactorInstallAttempt ? { installationReceiptPending: true } : {}),
            promotionAvailable: !miniFactorInstallAttempt && candidate.workerSnapshot?.nativeInstallationCommitted !== true &&
            this.miniFactorInstaller !== undefined && candidate.workerStatus === "evaluated" && candidate.evaluations.at(-1)?.passed === true };
        })
        .sort((left, right) => right.createdAt.localeCompare(left.createdAt))
    );
  }

  async approve(request: EvolutionApprovalRequest, authority?: HostActionOriginAuthority,
    deferReassessment?: AuthorizedNativeCandidateOperation["deferReassessment"],
    deferInstallation?: AuthorizedNativeCandidateOperation["deferInstallation"]): Promise<EvolutionCandidateRecord> {
    await authority?.assertCurrent(); authority?.signal.throwIfAborted();
    // A detached authorized operation already owns the loaded writer. Its exact
    // archive must not trigger an unscoped sync RPC (or revive an unloaded brain).
    const saved = (await this.loadArchive(request.brainId)).candidates;
    const savedCandidate = saved.find(entry => entry.id === request.candidateId);
    const savedNative = savedCandidate?.workerSnapshot?.nativeFormat === "ultra26" || savedCandidate?.candidateKind === "weights" || explicitNativeLearning(savedCandidate?.continuationRequest);
    const candidates = authority || savedNative ? saved : await this.listCandidates(request.brainId);
    const candidate = candidates.find(
      (entry) => entry.id === request.candidateId
    );
    if (!candidate) throw new Error("The evolution candidate was not found.");
    if (candidate.candidateKind !== "source") {
      return this.approveWorker(request, candidate, authority, deferReassessment, deferInstallation);
    }
    if (!candidate.worktree) throw new Error("The evolution candidate has no isolated worktree.");
    if (!candidate.evaluatorSha256 || !candidate.proposalParentCommit) {
      throw new Error("The evolution candidate has no immutable evaluator identity.");
    }
    if (["stopping", "stopped", "promoted", "rolled-back"].includes(candidate.state)) {
      throw new Error(`The ${candidate.state} evolution candidate cannot be promoted.`);
    }
    const evaluationTests = [
      ...new Set([...(request.tests ?? []), ...EVOLUTION_TEST_NAMES])
    ];

    let tested: ToolExecutionResult;
    try {
      tested = await this.tools.execute({
        brainId: request.brainId,
        toolId: "source.self-modify",
        action: "test",
        arguments: {
          worktree: candidate.worktree,
          tests: evaluationTests,
          timeoutMs: request.timeoutMs,
          expectedEvaluatorSha256: candidate.evaluatorSha256
        }
      });
    } catch (error) {
      const now = new Date().toISOString();
      tested = {
        id: randomUUID(),
        toolId: "source.self-modify",
        action: "test",
        state: "failed",
        startedAt: now,
        finishedAt: now,
        error: errorMessage(error)
      };
    }
    const testOutput = outputRecord(tested);
    const checks = outputChecks(testOutput, "checks");
    const baselineChecks = outputChecks(testOutput, "baselineChecks");
    const improvementEvidence = sourceImprovementEvidence(baselineChecks, checks);
    const diffSha256 = outputString(testOutput, "diffSha256");
    const evaluatorSha256 = outputString(testOutput, "evaluatorSha256");
    const parentCommit = outputString(testOutput, "parentCommit");
    const benchmarkDomains = outputStringArray(testOutput, "benchmarkDomains");
    const regressions = outputStringArray(testOutput, "regressions");
    const resources = outputResources(testOutput);
    const requiredChecks = new Set<string>(evaluationTests);
    requiredChecks.add("diff-check");
    const checksComplete =
      checks.length > 0 &&
      [...requiredChecks].every((name) =>
        checks.some((check) => check.name === name && check.passed)
      ) &&
      checks.every((check) => check.passed);
    const rejectionReasons = [
      tested.state !== "complete" ? executionError(tested) : undefined,
      !outputBoolean(testOutput, "passed") ? "Candidate checks did not pass." : undefined,
      !outputBoolean(testOutput, "boundaryPassed")
        ? "Immutable evaluator boundary was not verified."
        : undefined,
      evaluatorSha256 !== candidate.evaluatorSha256
        ? "Evaluator hash changed between proposal and evaluation."
        : undefined,
      parentCommit !== candidate.proposalParentCommit
        ? "Candidate parent changed between proposal and evaluation."
        : undefined,
      !isSha256(diffSha256) ? "Evaluation did not return a valid diff hash." : undefined,
      resources.changedPaths === undefined || resources.changedPaths < 1
        ? "An empty source candidate cannot be promoted."
        : undefined,
      !checksComplete ? "Required checks were missing or failed." : undefined,
      !improvementEvidence.passed
        ? "No paired immutable functional improvement was demonstrated; passing checks or one faster timing is not a benefit proof."
        : undefined,
      regressions.length ? `Detected regressions: ${regressions.join(", ")}.` : undefined
    ].filter((reason): reason is string => Boolean(reason));
    const evaluation: EvolutionEvaluationRecord = {
      id: randomUUID(),
      createdAt: new Date().toISOString(),
      passed: rejectionReasons.length === 0,
      diffSha256,
      evaluatorVersion: candidate.evaluatorVersion,
      evaluatorSha256,
      parentCommit,
      boundaryPassed: outputBoolean(testOutput, "boundaryPassed"),
      benchmarkDomains,
      checks,
      baselineChecks,
      improvementEvidence,
      regressions,
      resources,
      rejectionReason: rejectionReasons.join(" ")
    };
    await this.mutateArchive(request.brainId, (archive) => {
      const current = archive.candidates.find((entry) => entry.id === candidate.id);
      const run = archive.runs.find((entry) => entry.id === candidate.runId);
      if (!current || !run) throw new Error("The evolution archive changed unexpectedly.");
      current.evaluations.push(evaluation);
      current.processMeasurement = {
        format: "omni-measured-improvement-process", formatVersion: 1,
        completedCandidates: 1, evaluatorSuccesses: Number(evaluation.passed),
        wallSeconds: Math.max(0, (Date.parse(evaluation.createdAt) - Date.parse(current.createdAt)) / 1000),
        nativeQualityGainMeasured: false, nativeRelativeGain: null,
        metaImprovementEstablished: false,
        reason: "measured source evaluator outcome and elapsed wall cost; no neural benefit inferred"
      };
      current.updatedAt = evaluation.createdAt;
      current.state = evaluation.passed ? "awaiting-review" : "rejected";
      current.error = evaluation.passed ? undefined : evaluation.rejectionReason;
      run.updatedAt = evaluation.createdAt;
      run.state = current.state;
      run.error = current.error;
      return current;
    });
    if (!evaluation.passed || !evaluation.diffSha256) {
      return (await this.listCandidates(request.brainId)).find(
        (entry) => entry.id === candidate.id
      )!;
    }

    const promotionExecution = await this.explicitExecution({
      brainId: request.brainId,
      toolId: "source.self-modify",
      action: "promote",
      arguments: {
        worktree: candidate.worktree,
        expectedDiffSha256: evaluation.diffSha256,
        expectedEvaluatorSha256: candidate.evaluatorSha256
      }
    });
    const promoted = promotionExecution.result;
    const promotedOutput = outputRecord(promoted);
    const updated = await this.mutateArchive(request.brainId, (archive) => {
      const current = archive.candidates.find((entry) => entry.id === candidate.id);
      const run = archive.runs.find((entry) => entry.id === candidate.runId);
      if (!current || !run) throw new Error("The evolution archive changed unexpectedly.");
      const now = new Date().toISOString();
      current.updatedAt = now;
      run.updatedAt = now;
      if (promoted.state !== "complete") {
        current.state = "failed";
        current.error = executionError(promoted);
        run.state = "failed";
        run.error = current.error;
        return current;
      }
      const commit = outputString(promotedOutput, "commit");
      const parentCommit = outputString(promotedOutput, "parentCommit");
      const promotedDiff = outputString(promotedOutput, "diffSha256");
      const promotedEvaluator = outputString(promotedOutput, "evaluatorSha256");
      const brainSnapshotId = outputString(promotedOutput, "brainSnapshotId");
      const runtimeActivation = outputRuntimeActivation(promotedOutput);
      const hasRuntimeActivationOutput =
        promotedOutput.runtimeActivation !== undefined;
      if (
        !isCommit(commit) ||
        parentCommit !== current.proposalParentCommit ||
        promotedDiff !== evaluation.diffSha256 ||
        promotedEvaluator !== current.evaluatorSha256 ||
        (hasRuntimeActivationOutput && !runtimeActivation) ||
        (runtimeActivation &&
          (
            runtimeActivation.promotionCommit !== commit ||
            !brainSnapshotId
          ))
      ) {
        const error =
          "The promoted candidate did not return verifiable source and runtime activation lineage.";
        current.state = "failed";
        current.error = error;
        run.state = "failed";
        run.error = error;
        return current;
      }
      const promotion: EvolutionPromotionRecord = {
        id: randomUUID(),
        candidateId: current.id,
        createdAt: now,
        commit,
        parentCommit: parentCommit!,
        diffSha256: evaluation.diffSha256!,
        evaluatorSha256: current.evaluatorSha256!,
        reason:
          `Passed immutable evaluator ${current.evaluatorSha256} across ` +
          `${evaluation.checks.length} checks with no recorded regression.`,
        approvalRequired: promotionExecution.approvalRequired,
        resources: evaluation.resources,
        brainSnapshotId,
        runtimeActivation
      };
      current.promotion = promotion;
      current.promotionApprovalRequired = false;
      current.state = "promoted";
      current.error = undefined;
      run.state = "promoted";
      run.error = undefined;
      return current;
    });

    const archive = await this.loadArchive(request.brainId);
    const run = archive.runs.find((entry) => entry.id === candidate.runId);
    if (updated.state === "promoted" && run?.recursive) {
      try {
        await this.requestRecursiveReassessment(updated);
      } catch (error) {
        await this.mutateArchive(request.brainId, (currentArchive) => {
          const current = currentArchive.candidates.find((entry) => entry.id === updated.id);
          if (!current) throw new Error("The recursive evolution parent disappeared.");
          current.recursiveError = errorMessage(error);
          current.updatedAt = new Date().toISOString();
          return current;
        });
      }
    }
    return (
      (await this.listCandidates(request.brainId)).find((entry) => entry.id === updated.id) ??
      updated
    );
  }

  private async approveWorker(
    request: EvolutionApprovalRequest,
    candidate: EvolutionCandidateRecord,
    authority?: HostActionOriginAuthority,
    deferReassessment?: AuthorizedNativeCandidateOperation["deferReassessment"],
    deferInstallation?: AuthorizedNativeCandidateOperation["deferInstallation"],
    reviewed?: HostActionOriginAuthority
  ): Promise<EvolutionCandidateRecord> {
    const live = authority ?? reviewed;
    if (connectedMiniPairedCandidate(candidate.workerSnapshot?.nativeFormat)) {
      if (authority) throw new Error("Install a Connected Mini candidate with explicit approval in Evolution.");
      return this.installReviewedMiniNap(candidate, "promote", undefined, reviewed);
    }
    if (!candidate.workerCandidateId) {
      throw new Error("The worker evolution candidate has no isolated overlay identity.");
    }
    if (
      !candidate.workerBenchmarkSha256 ||
      !candidate.workerParentStateChecksum ||
      !candidate.workerCandidateStateChecksum ||
      !candidate.workerCandidateDiffSha256
    ) {
      throw new Error("The worker evolution candidate has incomplete immutable lineage.");
    }
    if (["stopping", "stopped", "promoted", "rolled-back"].includes(candidate.state)) {
      throw new Error(`The ${candidate.state} evolution candidate cannot be promoted.`);
    }
    await live?.assertCurrent(); live?.signal.throwIfAborted();
    await this.assertWorkerPermission(request.brainId, "promote", candidate.candidateKind);
    const miniFactor = candidate.continuationRequest?.weightPatch?.format === "omni-mini-factor-patch" &&
      candidate.workerSnapshot?.nativeFormat === "mini-littlebit";
    const miniCold = miniFactor || soloMiniPracticeCandidate(candidate);
    if (miniCold && candidate.workerSnapshot?.nativeInstallationCommitted === true)
      throw new Error("The committed Mini change still needs its original installation receipt recovered.");
    const deferMiniPractice = async (evaluatedCandidate: EvolutionCandidateRecord): Promise<EvolutionCandidateRecord> => {
      if (!authority || !deferInstallation || !this.miniFactorInstaller || !soloMiniPracticeCandidate(evaluatedCandidate)) return evaluatedCandidate;
      const permission = await this.assertWorkerPermission(request.brainId, "promote", "neural");
      if (permission !== "auto" && permission !== "full") return evaluatedCandidate;
      let consumed = false;
      await deferInstallation(async () => {
        if (consumed) throw new Error("The Mini practice replacement continuation was already consumed.");
        consumed = true;
        await authority.assertCurrent();
        return this.promoteEvaluatedMiniFactor(evaluatedCandidate, authority);
      });
      return evaluatedCandidate;
    };
    if (miniCold && candidate.workerStatus === "evaluated" && candidate.evaluations.at(-1)?.passed)
      return !authority && this.miniFactorInstaller ? this.promoteEvaluatedMiniFactor(candidate) : deferMiniPractice(candidate);
    const timeout =
      typeof request.timeoutMs === "number" &&
      Number.isFinite(request.timeoutMs) &&
      request.timeoutMs > 0
        ? request.timeoutMs
        : 30 * 60_000;
    let evaluated: Record<string, unknown> = {};
    const native = candidate.workerSnapshot?.nativeFormat === "ultra26";
    let evaluationError: string | undefined;
    try {
      if (native && candidate.workerStatus === "evaluated" && candidate.evaluations.some(value => value.passed)) {
        const selected = await this.repository.prepareNativeEvolutionSelection(request.brainId, candidate.workerCandidateId, "promote");
        evaluated = { ...structuredClone(nativeEvolutionSelectionCustody(selected).evaluation), status: "evaluated" };
      } else if (native && !live) {
        if (!this.engine?.requestLoadedNativeCandidate) throw new Error("Native evaluation requires its actually loaded owner; explicitly Load first.");
        evaluated = await this.engine.requestLoadedNativeCandidate("evolution.evaluate", { brainId: request.brainId,
          storagePath: this.repository.brainDirectory(request.brainId), candidateId: candidate.workerCandidateId }, timeout,
          new AbortController().signal, { requestId: `${candidate.runId}.evaluate`, owner: "evolution", brainId: request.brainId,
            label: "Evaluate current native candidate", beforeDispatch: async () => { await this.assertWorkerPermission(request.brainId, "promote", candidate.candidateKind); } });
      } else evaluated = await this.workerRequest(
        "evolution.evaluate",
        request.brainId,
        { candidateId: candidate.workerCandidateId, ...nativeLearningFlags(candidate.continuationRequest) },
        timeout,
        live ? `${candidate.runId}.evaluate` : undefined,
        live,
        candidate.candidateKind
      );
    } catch (error) {
      evaluationError = errorMessage(error);
    }

    const checks = workerChecks(evaluated);
    const checksByName = new Map(checks.map((check) => [check.name, check.passed]));
    const benchmarkSha256 = outputString(evaluated, "benchmarkSha256");
    const evaluationSha256 = outputString(evaluated, "evaluationSha256");
    const evaluatedCandidateId = outputString(evaluated, "candidateId");
    const failures = outputStringArray(evaluated, "failures");
    const practice = candidate.continuationRequest?.practice === true;
    const completeChecks = (practice ? AUTONOMOUS_PRACTICE_REQUIRED_CHECKS : REQUIRED_WORKER_CHECKS).every(
      (name) => checksByName.get(miniCold && name === "ternaryCoverage" ? "miniPackedIntegrity" : name) === true
    ) && (!miniFactor || checksByName.get("directPatchCompleted") === true) &&
      (!miniCold || evaluated.promotionAvailable === false);
    const boundaryPassed =
      checksByName.get("integrity") === true &&
      checksByName.get("architectureCompatible") === true &&
      checksByName.get("resources") === true &&
      checksByName.get(miniCold ? "miniPackedIntegrity" : "ternaryCoverage") === true;
    const rejectionReasons = [
      evaluationError,
      evaluatedCandidateId !== candidate.workerCandidateId
        ? "The worker evaluated a different candidate."
        : undefined,
      benchmarkSha256 !== candidate.workerBenchmarkSha256
        ? "The immutable neural benchmark hash changed after proposal."
        : undefined,
      !isSha256(evaluationSha256)
        ? "The worker evaluation has no verifiable checksum."
        : undefined,
      outputString(evaluated, "status") !== "evaluated"
        ? "The worker did not leave the candidate in evaluated state."
        : undefined,
      evaluated.passed !== true ? "The neural candidate did not pass evaluation." : undefined,
      !completeChecks ? "Required neural evaluation checks were missing or failed." : undefined,
      practice && (!isSha256(outputString(evaluated, "practiceTrainingProofSha256")) ||
        evaluated.practiceTrainingProofSha256 !== candidate.workerSnapshot?.practiceTrainingProofSha256)
        ? "Whole-task practice evaluation did not bind its exact completed training proof." : undefined,
      failures.length ? `Detected neural regressions: ${failures.join(", ")}.` : undefined
    ].filter((reason): reason is string => Boolean(reason));
    const evaluation: EvolutionEvaluationRecord = {
      id: randomUUID(),
      createdAt: new Date().toISOString(),
      passed: rejectionReasons.length === 0,
      diffSha256: candidate.workerCandidateDiffSha256,
      evaluatorVersion: candidate.evaluatorVersion,
      evaluatorSha256: benchmarkSha256,
      boundaryPassed,
      benchmarkDomains: (practice ? AUTONOMOUS_PRACTICE_BENCHMARK_DOMAINS : WORKER_BENCHMARK_DOMAINS)
        .map(domain => miniCold && domain === "ternary-integrity" ? "littlebit-integrity" : domain),
      checks,
      baselineChecks: [],
      regressions: failures,
      resources: {},
      workerResources: clone(recordValue(evaluated.resources)),
      workerMetrics: clone(recordValue(evaluated.metrics)),
      workerEvaluationSha256: evaluationSha256,
      rejectionReason: rejectionReasons.join(" ")
    };
    const evaluatedCandidate = await this.mutateArchive(request.brainId, (archive) => {
      const current = archive.candidates.find((entry) => entry.id === candidate.id);
      const run = archive.runs.find((entry) => entry.id === candidate.runId);
      if (!current || !run) throw new Error("The evolution archive changed unexpectedly.");
      current.evaluations.push(evaluation);
      current.workerStatus = outputString(evaluated, "status") ?? "evaluation-failed";
      if (miniCold) current.promotionAvailable = evaluation.passed && this.miniFactorInstaller !== undefined;
      current.processMeasurement = clone(recordValue(evaluated.processMeasurement));
      current.updatedAt = evaluation.createdAt;
      current.state = evaluation.passed ? "awaiting-review" : "rejected";
      current.error = evaluation.passed ? undefined : evaluation.rejectionReason;
      run.updatedAt = evaluation.createdAt;
      run.state = current.state;
      run.error = current.error;
      return current;
    });
    if (!evaluation.passed) {
      try {
        // The native evaluator already persisted its exact rejected receipt.
        // Never start/load an unavailable owner merely to duplicate it.
        if (native) throw new Error(evaluation.rejectionReason || "The protected native evaluation was rejected.");
        await this.assertWorkerPermission(request.brainId, "reject", candidate.candidateKind);
        await this.workerRequest("evolution.reject", request.brainId, {
          candidateId: candidate.workerCandidateId,
          ...nativeLearningFlags(candidate.continuationRequest),
          reason: evaluation.rejectionReason || "Neural evaluation failed."
        }, 120_000, live ? `${candidate.runId}.reject` : undefined, live, candidate.candidateKind);
      } catch (error) {
        await this.mutateArchive(request.brainId, (archive) => {
          const current = archive.candidates.find((entry) => entry.id === candidate.id);
          if (!current) throw new Error("The evolution archive changed unexpectedly.");
          current.workerSyncError = `Worker rejection could not be recorded: ${errorMessage(error)}`;
          return current;
        });
      }
      return (
        (live || native || candidate.candidateKind === "weights" || explicitNativeLearning(candidate.continuationRequest) ? (await this.loadArchive(request.brainId)).candidates : await this.listCandidates(request.brainId)).find(
          (entry) => entry.id === candidate.id
        ) ?? candidate
      );
    }

    if (miniCold) return deferMiniPractice(evaluatedCandidate);

    const completePromotion = async (): Promise<EvolutionCandidateRecord> => {
    let promoted: Record<string, unknown>;
    try {
      // Only this trusted approve path constructs the promotion proof. Its
      // source permission is reread after evaluation, so a revoked grant
      // cannot be used from a stale candidate card.
      const currentPermission = await this.assertWorkerPermission(request.brainId, "promote", candidate.candidateKind);
      await live?.assertCurrent(); live?.signal.throwIfAborted();
      const architectureMutation = recordValue(candidate.workerSnapshot?.architectureMutation);
      const geometry = candidate.candidateKind === "architecture" &&
        ["resize-width", "repartition-heads"].includes(outputString(architectureMutation, "mutation") ?? "");
      // Auto can promote compatible neural overlays, but a geometry change is
      // an architecture replacement. It needs this explicit Ask approval path
      // or current Full Authority; Auto must never be upgraded to Ask here.
      if (geometry && !["ask", "full"].includes(currentPermission)) {
        throw new Error("Architecture geometry promotion requires Ask approval or Full Authority.");
      }
      const geometryAuthorization = geometry ? {
        mode: currentPermission === "full" ? "full-authority" : "ask",
        approved: true,
        candidateId: candidate.workerCandidateId,
        evaluationSha256,
        candidateStateChecksum: candidate.workerCandidateStateChecksum
      } : undefined;
      if (geometry && !isSha256(evaluationSha256)) {
        throw new Error("The isolated geometry candidate lacks current permission or a sealed evaluation.");
      }
      if (native) {
        const selected = await this.repository.prepareNativeEvolutionSelection(request.brainId, candidate.workerCandidateId!, "promote");
        promoted = await this.installNativeCandidate(request.brainId, candidate, selected, authority, reviewed);
      } else promoted = await this.workerRequest(
        "evolution.promote",
        request.brainId,
        { candidateId: candidate.workerCandidateId,
          ...nativeLearningFlags(candidate.continuationRequest),
          ...(geometryAuthorization ? { geometryAuthorization } : {}) },
        timeout,
        live ? `${candidate.runId}.promote` : undefined,
        live,
        candidate.candidateKind
      );
    } catch (error) {
      const message = errorMessage(error);
      return this.mutateArchive(request.brainId, (archive) => {
        const current = archive.candidates.find((entry) => entry.id === candidate.id);
        const run = archive.runs.find((entry) => entry.id === candidate.runId);
        if (!current || !run) throw new Error("The evolution archive changed unexpectedly.");
        const committed = native && error && typeof error === "object" &&
          (error as { nativeInstallationCommitted?: unknown }).nativeInstallationCommitted === true;
        if (committed) current.workerSnapshot = { ...current.workerSnapshot, nativeInstallationCommitted: true };
        if (native && !committed && ["stopping", "stopped"].includes(run.state)) return current;
        current.state = "failed";
        current.error = committed ? `Native replacement committed; receipt/reload recovery is required: ${message}` : message;
        current.updatedAt = new Date().toISOString();
        run.state = "failed";
        run.error = message;
        run.updatedAt = current.updatedAt;
        return current;
      });
    }
    const promotedCandidateId = outputString(promoted, "candidateId");
    const stateBefore = outputString(promoted, "stateChecksumBefore");
    const stateAfter = outputString(promoted, "stateChecksumAfter");
    const promotionValid =
      promoted.promoted === true &&
      promotedCandidateId === candidate.workerCandidateId &&
      stateBefore === candidate.workerParentStateChecksum &&
      stateAfter === candidate.workerCandidateStateChecksum &&
      promoted.rollbackAvailable === true;
    const updated = await this.mutateArchive(request.brainId, (archive) => {
      const current = archive.candidates.find((entry) => entry.id === candidate.id);
      const run = archive.runs.find((entry) => entry.id === candidate.runId);
      if (!current || !run) throw new Error("The evolution archive changed unexpectedly.");
      const now = new Date().toISOString();
      current.updatedAt = now;
      run.updatedAt = now;
      if (!promotionValid || !stateBefore || !stateAfter) {
        const error =
          "The worker promotion did not return the exact verified parent and candidate state lineage.";
        current.state = "failed";
        current.error = error;
        run.state = "failed";
        run.error = error;
        return current;
      }
      current.neuralPromotion = {
        id: randomUUID(),
        candidateId: current.id,
        createdAt: now,
        parameterChecksumBefore: outputString(promoted, "parameterChecksumBefore"),
        stateChecksumBefore: stateBefore,
        stateChecksumAfter: stateAfter,
        candidateDiffSha256: current.workerCandidateDiffSha256!,
        benchmarkSha256: current.workerBenchmarkSha256!,
        approvalRequired: candidate.promotionApprovalRequired === true,
        reason:
          `Passed immutable neural benchmark ${current.workerBenchmarkSha256} ` +
          `across ${evaluation.checks.length} transactional checks.`,
        rollbackAvailable: true
      };
      current.promotionApprovalRequired = false;
      current.workerStatus = "promoted";
      current.state = "promoted";
      current.error = undefined;
      run.state = "promoted";
      run.error = undefined;
      return current;
    });

    const archive = await this.loadArchive(request.brainId);
    const run = archive.runs.find((entry) => entry.id === candidate.runId);
    if (updated.state === "promoted" && run?.recursive) {
      try {
        await this.requestRecursiveReassessment(updated, deferReassessment);
      } catch (error) {
        await this.mutateArchive(request.brainId, (currentArchive) => {
          const current = currentArchive.candidates.find((entry) => entry.id === updated.id);
          if (!current) throw new Error("The recursive evolution parent disappeared.");
          current.recursiveError = errorMessage(error);
          current.updatedAt = new Date().toISOString();
          return current;
        });
      }
    }
    return (
      (live || native || candidate.candidateKind === "weights" || explicitNativeLearning(candidate.continuationRequest) ? (await this.loadArchive(request.brainId)).candidates : await this.listCandidates(request.brainId)).find(
        (entry) => entry.id === updated.id
      ) ?? updated
    );
    };
    const performPromotion = (): Promise<EvolutionCandidateRecord> => {
      if (!native) return completePromotion();
      const key = `${request.brainId}\0${candidate.runId}`;
      if (this.nativePromotions.has(key)) return Promise.reject(new Error("This native run already owns its replacement continuation."));
      const pending = completePromotion(); this.nativePromotions.set(key, pending);
      return pending.finally(() => { if (this.nativePromotions.get(key) === pending) this.nativePromotions.delete(key); });
    };
    if (native && deferInstallation) {
      let claimed = false;
      await deferInstallation(async () => {
        if (claimed) throw new Error("The native replacement continuation was already consumed.");
        claimed = true;
        return performPromotion();
      });
      return (await this.loadArchive(request.brainId)).candidates.find(entry => entry.id === candidate.id) ?? candidate;
    }
    return performPromotion();
  }

  private async installNativeCandidate(brainId: string, candidate: EvolutionCandidateRecord,
    selection: VerifiedNativeEvolutionSelection, authority?: HostActionOriginAuthority, reviewed?: HostActionOriginAuthority): Promise<Record<string, unknown>> {
    if (!this.nativeEvolutionInstaller) throw new Error("The actual main-owned native installation service is unavailable.");
    const key = `${brainId}\0${candidate.runId}`;
    if (this.nativeInstallations.has(key)) throw new Error("This run already owns a native installation.");
    const permissionToolId = candidate.candidateKind === "weights" ? "brain.weights" : "source.self-modify";
    const permission = JSON.stringify((await this.repository.get(brainId)).toolPermissions?.find(value => value.toolId === permissionToolId));
    const live = authority ?? reviewed;
    const control = new AbortController(), signal = live ? AbortSignal.any([control.signal, live.signal]) : control.signal;
    const assertCurrent = async (): Promise<void> => {
      signal.throwIfAborted();
      await reviewed?.assertCurrent();
      await this.assertWorkerPermission(brainId, selection.operation === "promote" ? "promote" : "rollback", candidate.candidateKind);
      if (JSON.stringify((await this.repository.get(brainId)).toolPermissions?.find(value => value.toolId === permissionToolId)) !== permission) throw new Error("Native replacement permission revision changed.");
      const archive = await this.loadArchive(brainId), current = archive.candidates.find(value => value.id === candidate.id),
        run = archive.runs.find(value => value.id === candidate.runId);
      if (!current || !run || current.workerCandidateId !== selection.candidateId || this.stoppingRuns.has(candidate.runId) ||
          ["stopping", "stopped", "failed", "rejected", "rolled-back"].includes(run.state) ||
          ["stopping", "stopped", "failed", "rejected", "rolled-back"].includes(current.state)) throw new Error("The exact native candidate operation was stopped or changed.");
      signal.throwIfAborted();
    };
    this.nativeInstallations.set(key, control);
    try {
      await authority?.assertCurrent(); await assertCurrent();
      return await this.nativeEvolutionInstaller(selection, `${candidate.runId}.native-${selection.operation}`, { signal, authority, assertCurrent });
    } finally { if (this.nativeInstallations.get(key) === control) this.nativeInstallations.delete(key); }
  }

  private async installEvaluatedMiniFactor(candidate: EvolutionCandidateRecord, operation: "promote" | "rollback",
    authority?: HostActionOriginAuthority): Promise<Record<string, unknown>> {
    const installer = this.miniFactorInstaller;
    if (!installer) throw new Error("The Mini cold installer is unavailable.");
    if (candidate.miniFactorInstallAttempt) throw new Error("Recover the previous Mini operation before applying another change.");
    const expected = this.miniFactorExpectation(candidate, operation), { brainId, candidateId, evaluationSha256 } = expected;
    if (authority && (!expected.practiceTrainingProofSha256 || operation !== "promote"))
      throw new Error("Automatic Mini installation requires an evaluated native practice candidate.");
    const key = `${brainId}\0${candidate.runId}`;
    if (this.nativeInstallations.has(key)) throw new Error("This Mini candidate already has a cold installation in progress.");
    const control = new AbortController(), signal = authority ? AbortSignal.any([control.signal, authority.signal]) : control.signal;
    const assertCurrent = async () => {
      signal.throwIfAborted();
      const level = await this.assertWorkerPermission(brainId, operation, expected.practiceTrainingProofSha256 ? "neural" : "weights");
      if (authority && level !== "auto" && level !== "full") throw new Error("Automatic Mini practice installation is no longer authorized.");
      const archive = await this.loadArchive(brainId), current = archive.candidates.find(value => value.id === candidate.id),
        run = archive.runs.find(value => value.id === candidate.runId);
      const requiredState = operation === "promote" ? "awaiting-review" : "promoted";
      if (run?.state !== requiredState || current?.state !== requiredState || current.workerCandidateId !== candidateId ||
          current.evaluations.at(-1)?.workerEvaluationSha256 !== evaluationSha256 || this.stoppingRuns.has(candidate.runId))
        throw new Error("The reviewed Mini factor candidate or approval changed.");
      signal.throwIfAborted();
    };
    this.nativeInstallations.set(key, control);
    try {
      await assertCurrent();
      return await installer(expected, { signal, authority, assertCurrent, remember: async attempt => {
        await assertCurrent();
        const exact = checkedMiniFactorAttempt(attempt, expected);
        await this.mutateArchive(brainId, archive => {
          const current = archive.candidates.find(value => value.id === candidate.id);
          if (!current || current.miniFactorInstallAttempt || current.workerCandidateId !== candidateId ||
              current.evaluations.at(-1)?.workerEvaluationSha256 !== evaluationSha256)
            throw new Error("Mini factor installation lost its original archive and attempt slot before dispatch.");
          current.miniFactorInstallAttempt = exact;
          current.promotionAvailable = false;
        });
      } });
    } catch (error) {
      if (error && typeof error === "object" && (error as { nativeInstallationCommitted?: unknown }).nativeInstallationCommitted === true) {
        await this.mutateArchive(brainId, archive => {
          const current = archive.candidates.find(value => value.id === candidate.id);
          if (current) {
            current.workerSnapshot = { ...current.workerSnapshot, nativeInstallationCommitted: true };
            current.error = "The Mini Root changed but its installation receipt still needs recovery.";
            current.promotionAvailable = false;
          }
        });
      }
      throw error;
    } finally { if (this.nativeInstallations.get(key) === control) this.nativeInstallations.delete(key); }
  }

  private miniFactorExpectation(candidate: EvolutionCandidateRecord, operation: "promote" | "rollback"): MiniFactorInstallExpectation {
    const { brainId, workerCandidateId: candidateId } = candidate;
    const evaluation = candidate.evaluations.at(-1), evaluationSha256 = evaluation?.workerEvaluationSha256;
    const { workerBaselineManifestSha256: baselineSha256, workerParentParameterChecksum: parentParameters,
      workerCandidateParameterChecksum: candidateParameters, workerParentStateChecksum: parentState, workerCandidateStateChecksum: candidateState } = candidate;
    const practiceTrainingProofSha256 = soloMiniPracticeCandidate(candidate)
      ? outputString(recordValue(candidate.workerSnapshot), "practiceTrainingProofSha256") : undefined;
    if ((!practiceTrainingProofSha256 && candidate.continuationRequest?.weightPatch?.format !== "omni-mini-factor-patch") || !candidateId || !evaluation?.passed ||
        !isSha256(evaluationSha256) || !isSha256(baselineSha256) ||
        !isSha256(parentParameters) || !isSha256(candidateParameters) || !isSha256(parentState) || !isSha256(candidateState))
      throw new Error("Mini installation requires its actual passing native evaluation and complete lineage.");
    const baseline = { stateChecksum: parentState, parameterChecksum: parentParameters };
    const change = { stateChecksum: candidateState, parameterChecksum: candidateParameters };
    return { brainId, candidateId, operation, evaluationSha256, baselineSha256,
      ...(practiceTrainingProofSha256 ? { practiceTrainingProofSha256 } : {}),
      before: operation === "promote" ? baseline : change, after: operation === "promote" ? change : baseline };
  }

  private async promoteEvaluatedMiniFactor(candidate: EvolutionCandidateRecord, authority?: HostActionOriginAuthority): Promise<EvolutionCandidateRecord> {
    const result = await this.installEvaluatedMiniFactor(candidate, "promote", authority);
    return this.recordMiniFactorPromotion(candidate, result);
  }

  private async recordMiniFactorPromotion(candidate: EvolutionCandidateRecord, result: Record<string, unknown>): Promise<EvolutionCandidateRecord> {
    if (result.promoted !== true || result.installed !== true || result.candidateId !== candidate.workerCandidateId ||
        result.stateChecksumBefore !== candidate.workerParentStateChecksum || result.stateChecksumAfter !== candidate.workerCandidateStateChecksum ||
        result.rollbackAvailable !== true) throw new Error("The Mini installer did not return its exact committed promotion lineage.");
    return this.mutateArchive(candidate.brainId, archive => {
      const current = archive.candidates.find(value => value.id === candidate.id), run = archive.runs.find(value => value.id === candidate.runId);
      if (!current || !run || current.workerCandidateId !== candidate.workerCandidateId) throw new Error("The installed Mini factor candidate needs archive reconciliation.");
      if (current.miniFactorInstallAttempt?.selection.operationId !== result.operationId) {
        if (current.state === "promoted" && current.neuralPromotion?.stateChecksumAfter === result.stateChecksumAfter) return current;
        throw new Error("The committed promotion does not match the original pending Mini attempt.");
      }
      const now = new Date().toISOString();
      current.neuralPromotion = { id: randomUUID(), candidateId: current.id, createdAt: now,
        parameterChecksumBefore: candidate.workerParentParameterChecksum, stateChecksumBefore: candidate.workerParentStateChecksum!,
        stateChecksumAfter: candidate.workerCandidateStateChecksum!, candidateDiffSha256: candidate.workerCandidateDiffSha256!,
        benchmarkSha256: candidate.workerBenchmarkSha256!,
        approvalRequired: !soloMiniPracticeCandidate(candidate) || candidate.promotionApprovalRequired === true,
        reason: "Passed its saved LittleBit evaluation and installed while the original runtime was unloaded.", rollbackAvailable: true };
      current.promotionApprovalRequired = false;
      this.clearMiniFactorAttempt(current);
      current.workerSyncError = undefined;
      current.workerStatus = "promoted"; current.state = run.state = "promoted";
      current.error = run.error = undefined; current.updatedAt = run.updatedAt = now;
      return current;
    });
  }

  private clearMiniFactorAttempt(candidate: EvolutionCandidateRecord): void {
    delete candidate.miniFactorInstallAttempt;
    if (candidate.workerSnapshot) delete candidate.workerSnapshot.nativeInstallationCommitted;
  }

  private async reconcileMiniFactorArchive(brainId: string, candidates: readonly EvolutionCandidateRecord[]): Promise<void> {
    if (!this.miniFactorRecovery) return;
    for (const candidate of candidates) {
      const pending = candidate.miniFactorInstallAttempt, key = `${brainId}\0${candidate.runId}`;
      if (!pending || this.nativeInstallations.has(key)) continue;
      const control = new AbortController(); this.nativeInstallations.set(key, control);
      try {
        const operation = pending.selection?.operation;
        if (operation !== "promote" && operation !== "rollback") throw new Error("Unknown Mini factor receipt operation.");
        const attempt = checkedMiniFactorAttempt(pending, this.miniFactorExpectation(candidate, operation));
        const result = await this.miniFactorRecovery(attempt);
        if (!result) continue; // A loaded owner is never retired for background bookkeeping.
        if (result.status === "committed") {
          if (operation === "promote") await this.recordMiniFactorPromotion(candidate, result.result);
          else await this.recordWorkerRollback(brainId, candidate, result.result);
        } else {
          await this.mutateArchive(brainId, archive => {
            const current = archive.candidates.find(value => value.id === candidate.id);
            if (current?.miniFactorInstallAttempt?.selection.selectionSha256 !== attempt.selection.selectionSha256) return;
            this.clearMiniFactorAttempt(current);
            current.error = undefined;
            current.workerSyncError = undefined;
          });
        }
      } catch (error) {
        await this.mutateArchive(brainId, archive => {
          const current = archive.candidates.find(value => value.id === candidate.id);
          if (current?.miniFactorInstallAttempt) current.workerSyncError = errorMessage(error);
        });
      } finally { if (this.nativeInstallations.get(key) === control) this.nativeInstallations.delete(key); }
    }
  }

  private miniNapExpectation(candidate: EvolutionCandidateRecord, operation: "promote" | "rollback"): MiniNapInstallExpectation {
    const snapshot = candidate.workerSnapshot;
    if (snapshot?.nativeFormat === "mini-connected-evolution") {
      if (!isConnectedMiniEvolutionKind(candidate.candidateKind)) throw new Error("Unknown Connected Mini Evolution candidate route.");
      const result = checkedConnectedMiniEvolution(snapshot.evolution, candidate.brainId, candidate.runId, candidate.candidateKind);
      const practice = result.source.mode === "whole-task-practice";
      if (result.status !== "candidate-staged" || !result.candidate || candidate.workerCandidateId !== result.candidate.candidateId ||
          candidate.evaluations.at(-1)?.passed !== true || candidate.evaluations.at(-1)?.workerEvaluationSha256 !== result.evaluation.sha256 ||
          practice !== (candidate.continuationRequest?.practice === true) ||
          operation === "rollback" && !candidate.miniNapPromotionOperationId)
        throw new Error("Connected Mini Evolution requires the exact passing saved cohort and its original promotion.");
      return { brainId: result.brainId, candidateId: result.candidate.candidateId, candidateOperationId: result.operationId,
        operation, promotionOperationId: operation === "promote" ? null : candidate.miniNapPromotionOperationId!,
        manifestSha256: result.candidate.manifestSha256, evaluationSha256: result.evaluation.sha256,
        originalRootSha256: result.originalRootSha256, prospectiveRootSha256: result.candidate.prospectiveRootSha256,
        learnedParameterSha256: result.candidateParameterSha256, originalParameterSha256: result.originalParameterSha256,
        ...(practice ? { practiceManifestSha256: result.source.sha256 } : {}) };
    }
    if (snapshot?.nativeFormat === "mini-connected-factor") {
      const patch = candidate.continuationRequest?.weightPatch;
      const evaluationSha256 = outputString(snapshot, "evaluationSha256");
      const manifestSha256 = outputString(snapshot, "candidateManifestSha256");
      const originalRootSha256 = outputString(snapshot, "originalRootSha256");
      const prospectiveRootSha256 = outputString(snapshot, "prospectiveRootSha256");
      const patchSha256 = outputString(snapshot, "patchSha256");
      const learnedParameterSha256 = outputString(snapshot, "candidateParameterChecksum");
      if (snapshot.passed !== true || !candidate.workerCandidateId || snapshot.candidateId !== candidate.workerCandidateId ||
          patch?.format !== "omni-mini-factor-patch" || !patch.target.startsWith("mini.region.") ||
          candidate.evaluations.at(-1)?.passed !== true || candidate.evaluations.at(-1)?.workerEvaluationSha256 !== evaluationSha256 ||
          !isSha256(evaluationSha256) || !isSha256(manifestSha256) || !isSha256(originalRootSha256) ||
          !isSha256(prospectiveRootSha256) || !isSha256(patchSha256) || !isSha256(learnedParameterSha256) ||
          operation === "rollback" && !candidate.miniNapPromotionOperationId)
        throw new Error("Connected Mini factor installation requires the exact passing saved cohort and original inspection.");
      return { brainId: candidate.brainId, candidateId: candidate.workerCandidateId, candidateOperationId: candidate.runId,
        operation, promotionOperationId: operation === "promote" ? null : candidate.miniNapPromotionOperationId!,
        manifestSha256, evaluationSha256, originalRootSha256, prospectiveRootSha256, learnedParameterSha256,
        factor: { originalParameterSha256: patch.baseParameterChecksum, patchSha256 } };
    }
    const job = checkedConnectedMiniNapJob(candidate.workerSnapshot?.nap, candidate.brainId, candidate.runId);
    if (job.status !== "candidate-staged" || candidate.workerCandidateId !== job.candidate.candidateId ||
        candidate.evaluations.at(-1)?.passed !== true || candidate.evaluations.at(-1)?.workerEvaluationSha256 !== job.evaluation.sha256 ||
        operation === "rollback" && !candidate.miniNapPromotionOperationId) throw new Error("Connected Mini Nap has no exact passing candidate or previous promotion.");
    return { brainId: job.brainId, candidateId: job.candidate.candidateId, candidateOperationId: job.operationId,
      operation, promotionOperationId: operation === "promote" ? null : candidate.miniNapPromotionOperationId!,
      manifestSha256: job.candidate.manifestSha256, evaluationSha256: job.evaluation.sha256, originalRootSha256: job.originalRootSha256,
      prospectiveRootSha256: job.candidate.prospectiveRootSha256, learnedParameterSha256: job.learner.parameterSha256 };
  }

  /** Main-only read of the exact authorized forgetting job's installed state. */
  async reloadedConnectedMiniForgetting(brainId: string, job: NativeCandidateToolJob,
    operationId: string, targetSha256: string, topicSha256: string): Promise<{ parameterChecksum: string; rootSha256: string } | undefined> {
    if (job.brainId !== brainId || job.state !== "complete" || job.run?.state !== "promoted" || job.run.id !== job.runId) return undefined;
    const archive = await this.loadArchive(brainId);
    const candidate = archive.candidates.find(entry => entry.id === job.candidateId && entry.runId === job.runId);
    if (candidate?.state !== "promoted" || candidate.workerSnapshot?.nativeFormat !== "mini-connected-factor" ||
        candidate.workerSnapshot.nativeRuntimeReloaded !== true) return undefined;
    const proof = recordValue(candidate.workerSnapshot.unlearningRecall);
    const installed = recordValue(candidate.workerSnapshot.nativeInstallation), after = recordValue(installed.after);
    const parameterChecksum = outputString(after, "parameterSha256"), rootSha256 = outputString(after, "rootSha256");
    if (proof.format !== "omni-mini-connected-factor-unlearning-recall" || proof.operationId !== operationId ||
        proof.targetSha256 !== targetSha256 || proof.topicSha256 !== topicSha256 ||
        installed.format !== "omni-mini-connected-factor-installation" || installed.committed !== true ||
        installed.operationId !== candidate.miniNapPromotionOperationId ||
        installed.candidateId !== candidate.workerCandidateId || !isSha256(parameterChecksum) || !isSha256(rootSha256) ||
        parameterChecksum !== candidate.workerCandidateParameterChecksum || rootSha256 !== candidate.workerSnapshot.prospectiveRootSha256)
      return undefined;
    const current = await this.repository.readConnectedMiniLifecycleSource(brainId);
    if (!current || current.selectedRootSha256 !== rootSha256 || current.suspendedCheckpointId) return undefined;
    return { parameterChecksum, rootSha256 };
  }

  private async installReviewedMiniNap(candidate: EvolutionCandidateRecord, operation: "promote" | "rollback",
    authority?: HostActionOriginAuthority, reviewed?: HostActionOriginAuthority): Promise<EvolutionCandidateRecord> {
    const install = this.miniNapInstaller, required = operation === "promote" ? "awaiting-review" : "promoted";
    if (!install || candidate.state !== required || candidate.miniNapInstallAttempt)
      throw new Error("Connected Mini needs an evaluated candidate with no other installation pending.");
    const expected = this.miniNapExpectation(candidate, operation), { brainId } = expected, key = `${brainId}\0${candidate.runId}`;
    if (authority && (operation !== "promote" || (!expected.practiceManifestSha256 && (!expected.factor || !candidate.workerSnapshot?.unlearningRecall))))
      throw new Error("Automatic Connected Mini installation requires exact practice evidence or forgetting recall proof.");
    if (this.nativeInstallations.has(key)) throw new Error("This Connected Mini Nap already has a cold operation.");
    const live = authority ?? reviewed;
    const control = new AbortController(), signal = live ? AbortSignal.any([control.signal, live.signal]) : control.signal;
    const requireCurrent = async () => {
      signal.throwIfAborted();
      await reviewed?.assertCurrent();
      const permission = await this.assertWorkerPermission(brainId, operation, expected.factor ? "weights" : "neural");
      if (authority && permission !== "auto" && permission !== "full")
        throw new Error("The live permission no longer allows automatic Connected Mini installation.");
      const archive = await this.loadArchive(brainId), current = archive.candidates.find(value => value.id === candidate.id),
        run = archive.runs.find(value => value.id === candidate.runId);
      if (current?.state !== required || run?.state !== required || current.workerCandidateId !== expected.candidateId ||
          current.evaluations.at(-1)?.workerEvaluationSha256 !== expected.evaluationSha256 || this.stoppingRuns.has(candidate.runId))
        throw new Error("The exact Connected Mini review was stopped or changed.");
      signal.throwIfAborted();
    };
    this.nativeInstallations.set(key, control);
    const pending = (async () => {
      await requireCurrent();
      const result = await install(expected, { signal, authority, assertCurrent: requireCurrent, remember: async raw => {
        await requireCurrent(); const attempt = checkedMiniNapAttempt(raw, expected);
        await this.mutateArchive(brainId, archive => {
          const current = archive.candidates.find(value => value.id === candidate.id);
          if (!current || current.state !== required || current.miniNapInstallAttempt || current.workerCandidateId !== expected.candidateId ||
              current.evaluations.at(-1)?.workerEvaluationSha256 !== expected.evaluationSha256)
            throw new Error("Connected Mini lost the original archive attempt slot.");
          current.miniNapInstallAttempt = attempt; current.promotionAvailable = false;
        });
      } });
      return this.recordMiniNapInstallation(candidate, expected, result);
    })();
    this.nativePromotions.set(key, pending);
    try { return await pending; }
    catch (error) {
      if (error && typeof error === "object" && (error as { nativeInstallationCommitted?: unknown }).nativeInstallationCommitted === true) {
        await this.mutateArchive(brainId, archive => {
          const current = archive.candidates.find(value => value.id === candidate.id);
          if (current?.miniNapInstallAttempt) {
            current.workerSnapshot = { ...current.workerSnapshot, nativeInstallationCommitted: true };
            current.error = "The Connected Mini Root changed; recover the original installation receipt while unloaded.";
          }
        });
      }
      throw error;
    }
    finally {
      if (this.nativeInstallations.get(key) === control) this.nativeInstallations.delete(key);
      if (this.nativePromotions.get(key) === pending) this.nativePromotions.delete(key);
    }
  }

  private async recordMiniNapInstallation(candidate: EvolutionCandidateRecord, expected: MiniNapInstallExpectation,
    result: Record<string, unknown>): Promise<EvolutionCandidateRecord> {
    return this.mutateArchive(candidate.brainId, archive => {
      const current = archive.candidates.find(value => value.id === candidate.id), run = archive.runs.find(value => value.id === candidate.runId);
      if (!current || !run || current.workerCandidateId !== expected.candidateId ||
          current.evaluations.at(-1)?.workerEvaluationSha256 !== expected.evaluationSha256)
        throw new Error("The saved Connected Mini receipt needs archive reconciliation.");
      const original = checkedMiniNapAttempt(current.miniNapInstallAttempt, expected);
      checkedMiniNapInstalled(result, original);
      if (expected.operation === "promote") current.miniNapPromotionOperationId = original.selection.operationId;
      current.workerSnapshot = { ...current.workerSnapshot, nativeInstallation: clone(recordValue(result.nativeInstallation)),
        ...(typeof result.runtimeReloaded === "boolean" ? { nativeRuntimeReloaded: result.runtimeReloaded } : {}) };
      delete current.workerSnapshot.nativeInstallationCommitted;
      delete current.miniNapInstallAttempt;
      current.state = run.state = current.workerStatus = expected.operation === "promote" ? "promoted" : "rolled-back";
      current.error = run.error = current.workerSyncError = undefined;
      current.updatedAt = run.updatedAt = new Date().toISOString();
      current.promotionAvailable = false; current.promotionApprovalRequired = false;
      return current;
    });
  }

  private async reconcileMiniNapArchive(brainId: string, candidates: readonly EvolutionCandidateRecord[]): Promise<void> {
    if (!this.miniNapRecovery) return;
    for (const candidate of candidates) {
      const saved = candidate.miniNapInstallAttempt, key = `${brainId}\0${candidate.runId}`;
      if (!saved || this.nativeInstallations.has(key)) continue;
      const control = new AbortController(); this.nativeInstallations.set(key, control);
      try {
        const operation = saved.selection?.operation;
        if (operation !== "promote" && operation !== "rollback") throw new Error("Unknown Connected Mini receipt operation.");
        const expected = this.miniNapExpectation(candidate, operation), attempt = checkedMiniNapAttempt(saved, expected);
        const recovered = await this.miniNapRecovery(attempt);
        if (!recovered) continue;
        if (recovered.status === "committed") await this.recordMiniNapInstallation(candidate, expected, recovered.result);
        else await this.mutateArchive(brainId, archive => {
          const current = archive.candidates.find(value => value.id === candidate.id);
          if (current?.miniNapInstallAttempt?.selection.selectionSha256 !== attempt.selection.selectionSha256) return;
          delete current.miniNapInstallAttempt; current.workerSyncError = undefined;
          if (current.workerSnapshot) delete current.workerSnapshot.nativeInstallationCommitted;
          current.promotionAvailable = current.state === "awaiting-review";
        });
      } catch (error) {
        await this.mutateArchive(brainId, archive => {
          const current = archive.candidates.find(value => value.id === candidate.id);
          if (current?.miniNapInstallAttempt) current.workerSyncError = errorMessage(error);
        });
      } finally { if (this.nativeInstallations.get(key) === control) this.nativeInstallations.delete(key); }
    }
  }

  async rollback(request: EvolutionRollbackRequest): Promise<EvolutionCandidateRecord> {
    const saved = (await this.loadArchive(request.brainId)).candidates;
    const savedCandidate = saved.find(entry => entry.id === request.candidateId);
    const native = savedCandidate?.workerSnapshot?.nativeFormat === "ultra26" || savedCandidate?.candidateKind === "weights" || explicitNativeLearning(savedCandidate?.continuationRequest);
    const candidate = (native ? saved : await this.listCandidates(request.brainId)).find(
      (entry) => entry.id === request.candidateId
    );
    if (candidate && candidate.candidateKind !== "source") {
      return this.rollbackWorker(request, candidate);
    }
    if (!candidate?.promotion) throw new Error("The candidate has no promotion to roll back.");
    if (candidate.state === "rolled-back") return candidate;

    const rollbackExecution = await this.explicitExecution({
      brainId: request.brainId,
      toolId: "source.self-modify",
      action: "rollback",
      arguments: {
        expectedCommit: candidate.promotion.commit,
        parentCommit: candidate.promotion.parentCommit
      }
    });
    const rolledBack = rollbackExecution.result;
    const output = outputRecord(rolledBack);
    return this.mutateArchive(request.brainId, (archive) => {
      const current = archive.candidates.find((entry) => entry.id === candidate.id);
      const run = archive.runs.find((entry) => entry.id === candidate.runId);
      if (!current?.promotion || !run) throw new Error("The evolution archive changed unexpectedly.");
      const now = new Date().toISOString();
      current.updatedAt = now;
      run.updatedAt = now;
      if (rolledBack.state !== "complete") {
        current.error = executionError(rolledBack);
        return current;
      }
      const rollbackCommit = outputString(output, "rollbackCommit");
      if (!isCommit(rollbackCommit)) {
        throw new Error("Rollback did not return a verifiable commit.");
      }
      current.promotion.rollbackCommit = rollbackCommit;
      current.promotion.rolledBackAt = now;
      current.state = "rolled-back";
      current.error = undefined;
      run.state = "rolled-back";
      run.error = undefined;
      return current;
    });
  }

  private async rollbackWorker(
    request: EvolutionRollbackRequest,
    candidate: EvolutionCandidateRecord,
    reviewed?: HostActionOriginAuthority
  ): Promise<EvolutionCandidateRecord> {
    if (connectedMiniPairedCandidate(candidate.workerSnapshot?.nativeFormat))
      return candidate.state === "rolled-back" ? candidate : this.installReviewedMiniNap(candidate, "rollback", undefined, reviewed);
    if (!candidate.workerCandidateId || !candidate.neuralPromotion) {
      throw new Error("The worker candidate has no neural promotion to roll back.");
    }
    if (candidate.state === "rolled-back") return candidate;
    await this.assertWorkerPermission(request.brainId, "rollback", candidate.candidateKind);
    const result = soloMiniColdCandidate(candidate)
      ? await this.installEvaluatedMiniFactor(candidate, "rollback")
      : candidate.workerSnapshot?.nativeFormat === "ultra26"
      ? await this.installNativeCandidate(request.brainId, candidate,
        await this.repository.prepareNativeEvolutionSelection(request.brainId, candidate.workerCandidateId, "rollback"), undefined, reviewed)
      : await this.workerRequest(
      "evolution.rollback",
      request.brainId,
      { candidateId: candidate.workerCandidateId, ...nativeLearningFlags(candidate.continuationRequest) },
      120_000, reviewed ? `${candidate.runId}.rollback` : undefined, reviewed, candidate.candidateKind
    );
    return this.recordWorkerRollback(request.brainId, candidate, result);
  }

  private async recordWorkerRollback(brainId: string, candidate: EvolutionCandidateRecord, result: Record<string, unknown>): Promise<EvolutionCandidateRecord> {
    const candidateId = outputString(result, "candidateId");
    const stateBefore = outputString(result, "stateChecksumBefore");
    const stateAfter = outputString(result, "stateChecksumAfter");
    if (
      result.rolledBack !== true ||
      candidateId !== candidate.workerCandidateId ||
      !candidate.neuralPromotion || stateBefore !== candidate.neuralPromotion.stateChecksumAfter ||
      stateAfter !== candidate.neuralPromotion.stateChecksumBefore
    ) {
      throw new Error(
        "Worker rollback did not restore the exact verified parent neural state."
      );
    }
    return this.mutateArchive(brainId, (archive) => {
      const current = archive.candidates.find((entry) => entry.id === candidate.id);
      const run = archive.runs.find((entry) => entry.id === candidate.runId);
      if (!current?.neuralPromotion || !run) {
        throw new Error("The evolution archive changed unexpectedly.");
      }
      if (soloMiniColdCandidate(candidate)) {
        if (current.miniFactorInstallAttempt?.selection.operationId !== result.operationId) {
          if (current.state === "rolled-back" && current.neuralPromotion.restoredStateChecksum === stateAfter) return current;
          throw new Error("The committed rollback does not match the original pending Mini attempt.");
        }
        this.clearMiniFactorAttempt(current);
        current.workerSyncError = undefined;
      }
      const now = new Date().toISOString();
      current.neuralPromotion.rollbackAvailable = false;
      current.neuralPromotion.rolledBackAt = now;
      current.neuralPromotion.restoredStateChecksum = stateAfter;
      current.workerStatus = "rolled-back";
      current.state = "rolled-back";
      current.error = undefined;
      current.updatedAt = now;
      run.state = "rolled-back";
      run.error = undefined;
      run.updatedAt = now;
      return current;
    });
  }
}
