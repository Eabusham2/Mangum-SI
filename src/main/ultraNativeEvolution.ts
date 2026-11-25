/** Main-owned native candidate selection; worker/renderer JSON is not file authority. */
import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { lstat, realpath } from "node:fs/promises";
import { join, resolve } from "node:path";
import { canonicalNativeJsonMember, omitNativeJsonObjectMember } from "./nativeJsonValues";
import { collectUltraStateFiles, type NativeUltraStateArchive } from "./ultraStatePortability";
import { assertUltraForestCensusCurrent, readUltraPersistedForestCensus, ultraPersistedCensusSource,
  type UltraPersistedResourceCensus } from "./ultraPersistedResourceCensus";
import { readWholeBrainCatalogMetadata, wholeBrainCatalogCanonical, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";
import { AUTONOMOUS_PRACTICE_REQUIRED_CHECKS, requireAutonomousPracticeCompletionEvidence } from "../shared/autonomousPractice";

type Row = Record<string, unknown>;
const SHA = /^[a-f0-9]{64}$/, ID = /^[a-f0-9]{32}$/;
const row = (value: unknown): Row => { if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Native evolution requires exact saved dictionary proofs."); return value as Row; };
const sha = (value: unknown): string => { if (typeof value !== "string" || !SHA.test(value)) throw new Error("Native evolution has an invalid exact source digest."); return value; };
const digest = (value: string | Uint8Array): string => createHash("sha256").update(value).digest("hex");
const same = (a: unknown, b: unknown): boolean => wholeBrainCatalogCanonical(a) === wholeBrainCatalogCanonical(b);
function freeze<T>(value: T): T { if (value && typeof value === "object" && !Object.isFrozen(value)) { Object.values(value).forEach(freeze); Object.freeze(value); } return value; }
export type NativeEvolutionInstallOperation = "promote" | "rollback";
/** Issued in main, never accepted as a structurally typed IPC claim. */
export interface VerifiedNativeEvolutionSelection { readonly brainId: string; readonly candidateId: string; readonly operation: NativeEvolutionInstallOperation }
interface HeldFile { path: string; sha256: string; dev: bigint; ino: bigint; size: bigint; mtimeNs: bigint; ctimeNs: bigint }
export interface NativeEvolutionSelectionCustody {
  readonly brainDirectory: string;
  readonly currentEngine: string;
  readonly sourceEngine: string;
  readonly currentMetadata: Row;
  readonly sourceMetadata: Row;
  readonly currentCensus: UltraPersistedResourceCensus;
  readonly sourceCensus: UltraPersistedResourceCensus;
  readonly sourceArchive: NativeUltraStateArchive;
  readonly record: Row;
  readonly evaluation: Row;
  readonly beforeStateChecksum: string;
  readonly afterStateChecksum: string;
  readonly beforeParameterChecksum: string;
  readonly afterParameterChecksum: string;
  readonly sourceMetadataSha256: string;
  readonly currentMetadataSha256: string;
  readonly sourceParent: unknown;
}
interface Held extends NativeEvolutionSelectionCustody { files: HeldFile[] }
const issued = new WeakMap<VerifiedNativeEvolutionSelection, Held>();
const requiredChecks = ["integrity", "architectureCompatible", "resources", "ternaryCoverage", "objectiveNonRegression",
  "capabilityRetention", "neuralRetention", "changed", "heldOutToken", "heldOutModality", "heldOutTool",
  "heldOutResources", "statisticallySupportedImprovement", "trainingCompleted"];

async function ownedDirectory(path: string): Promise<void> {
  const info = await lstat(path);
  if (!info.isDirectory() || info.isSymbolicLink() || await realpath(path) !== resolve(path)) throw new Error("Native evolution selection traverses an unowned directory.");
}
async function ownedFile(path: string, expected: string, options: WholeBrainCatalogReadOptions): Promise<HeldFile> {
  options.signal?.throwIfAborted();
  const before = await lstat(path, { bigint: true });
  // Immutable baseline/score files may be content-addressed hardlinks in a
  // prior recovery point. Their complete byte/identity seal, not an arbitrary
  // link-count ban, provides read-only custody here; this API never edits them.
  if (!before.isFile() || before.isSymbolicLink()) throw new Error("Native evolution proof must be a regular owned file.");
  const hash = createHash("sha256");
  for await (const bytes of createReadStream(path, { highWaterMark: 65536 })) { options.signal?.throwIfAborted(); hash.update(bytes); }
  const after = await lstat(path, { bigint: true });
  if (before.dev !== after.dev || before.ino !== after.ino || before.size !== after.size || before.mtimeNs !== after.mtimeNs ||
      before.ctimeNs !== after.ctimeNs || hash.digest("hex") !== expected) throw new Error("Native evolution proof changed across its exact source boundary.");
  return { path, sha256: expected, dev: before.dev, ino: before.ino, size: before.size, mtimeNs: before.mtimeNs, ctimeNs: before.ctimeNs };
}
function checkpoint(value: unknown, brainId: string): Row {
  const item = row(value), fields = ["format", "version", "brainId", "metadataSha256", "completeParent", "filesSha256", "fileCount", "physicalCheckpointBytes", "holdoutBenchmarkSha256", "sha256"];
  if (Object.keys(item).sort().join(",") !== fields.sort().join(",") || item.format !== "omni-ultra-evolution-complete-checkpoint" || item.version !== 1 || item.brainId !== brainId ||
      !Number.isSafeInteger(item.fileCount) || Number(item.fileCount) < 1 || !Number.isSafeInteger(item.physicalCheckpointBytes) || Number(item.physicalCheckpointBytes) < 1) throw new Error("Native evolution checkpoint receipt has another exact schema.");
  for (const name of ["metadataSha256", "filesSha256", "sha256"]) sha(item[name]);
  if (item.holdoutBenchmarkSha256 !== null) sha(item.holdoutBenchmarkSha256);
  const { sha256: expected, ...body } = item;
  if (digest(wholeBrainCatalogCanonical(body)) !== expected) throw new Error("Native evolution checkpoint receipt checksum differs.");
  return item;
}
function installedParent(value: unknown, brainId: string): Row {
  const item = row(value);
  if (Object.keys(item).sort().join(",") !== "brainId,completeParent,format,metadataSha256,operationId,parameterChecksum,sha256,snapshotId,version" ||
      item.format !== "omni-ultra-evolution-installed-parent" || item.version !== 1 || item.brainId !== brainId ||
      typeof item.operationId !== "string" || typeof item.snapshotId !== "string") throw new Error("Native rollback has no exact acknowledged installed parent.");
  sha(item.metadataSha256); sha(item.parameterChecksum); sha(item.sha256);
  const { sha256: expected, ...body } = item;
  if (digest(wholeBrainCatalogCanonical(body)) !== expected) throw new Error("Native installed parent receipt checksum differs.");
  return item;
}
function noPendingExecution(metadata: Row): void {
  if (metadata.ultra_idle_speech !== undefined && metadata.ultra_idle_speech !== null) throw new Error("Finish or explicitly Stop pending native speech before installing changed learned state; its cursor is preserved.");
  const execution = metadata.ultra_execution;
  if (execution !== null && execution !== undefined && row(execution).status === "suspended") throw new Error("Finish or explicitly Stop the pending native turn before installing changed learned state; its old cursor will not be rebound.");
  const queue = metadata.connected_executions;
  if (queue !== null && queue !== undefined) {
    const entries = row(queue).entries;
    if (!Array.isArray(entries) || entries.some(entry => ["queued", "suspended", "running"].includes(String(row(entry).status)))) throw new Error("Native candidate installation waits for the exact inherited executions; no input or cursor is dropped.");
  }
}

/** ID chooses one fixed same-brain namespace. No supplied path is resolved. */
export async function issueNativeEvolutionSelection(brainDirectory: string, brainId: string, candidateId: string,
  operation: NativeEvolutionInstallOperation, options: WholeBrainCatalogReadOptions = {}): Promise<VerifiedNativeEvolutionSelection> {
  if (!ID.test(candidateId) || !["promote", "rollback"].includes(operation) || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(brainId)) throw new Error("Invalid native evolution selection identity.");
  brainDirectory = await realpath(brainDirectory); await ownedDirectory(brainDirectory);
  for (const part of ["engine", "engine/candidates", `engine/candidates/${candidateId}`, "ultra-evolution", `ultra-evolution/${candidateId}`]) await ownedDirectory(join(brainDirectory, ...part.split("/")));
  const currentEngine = join(brainDirectory, "engine"), recordPath = join(currentEngine, "candidates", candidateId, "candidate.json");
  const selectedRecord = await readWholeBrainCatalogMetadata(recordPath, options), record = row(selectedRecord.value);
  if (record.kind !== "neural-evolution" || record.id !== candidateId || record.brainId !== brainId || record.nativeFormat !== "ultra26" || record.nativeEvolutionVersion !== 1 ||
      record.status !== (operation === "promote" ? "evaluated" : "promoted")) throw new Error("The exact native candidate has not reached the required evaluated/promotion state.");
  const role = operation === "promote" ? "model" : "stable";
  const sourceEngine = join(brainDirectory, "ultra-evolution", candidateId, role, "engine");
  await ownedDirectory(join(brainDirectory, "ultra-evolution", candidateId, role)); await ownedDirectory(sourceEngine);
  if (record.modelEngine !== `ultra-evolution/${candidateId}/model/engine`) throw new Error("Native candidate model path does not match its fixed owned namespace.");
  const sourceCheckpoint = checkpoint(operation === "promote" ? record.candidateCheckpoint : record.parentCheckpoint, brainId);
  const currentCheckpoint = operation === "promote" ? checkpoint(record.parentCheckpoint, brainId) : installedParent(record.promotedParent, brainId);
  const baselinePath = join(currentEngine, "evolution-baselines", `${candidateId}.json`), evaluationPath = join(currentEngine, "evolution-baselines", `${candidateId}.evaluation.json`);
  await ownedDirectory(join(currentEngine, "evolution-baselines"));
  const files: HeldFile[] = [await ownedFile(recordPath, digest(selectedRecord.raw), options),
    await ownedFile(baselinePath, sha(record.baselineManifestSha256), options), await ownedFile(evaluationPath, sha(record.evaluationFileSha256), options)];
  const baseline = row((await readWholeBrainCatalogMetadata(baselinePath, options)).value), evaluated = await readWholeBrainCatalogMetadata(evaluationPath, options), evaluation = row(evaluated.value);
  const practice = Object.hasOwn(baseline, "practiceBefore") || Object.hasOwn(record, "practiceRequested") ||
    Object.hasOwn(record, "practice") || Object.hasOwn(record, "practiceTrainingProofSha256");
  if (practice) {
    if (record.practiceRequested !== true || !Object.hasOwn(baseline, "practiceBefore") ||
        !same(record.practice, row(record.training).practice)) throw new Error("Native practice lost its exact method identity.");
    requireAutonomousPracticeCompletionEvidence(record.practice, false, record.practiceTrainingProofSha256);
    const receipt = row(record.practice);
    if (evaluation.practiceTrainingProofSha256 !== record.practiceTrainingProofSha256 ||
        row(baseline.practiceManifest).manifestSha256 !== receipt.manifestSha256 ||
        row(evaluation.practiceHoldouts).manifestSha256 !== receipt.manifestSha256) {
      throw new Error("Native practice lost its protected task manifest or training proof binding.");
    }
    const proofPath = join(currentEngine, "evolution-baselines", `${candidateId}.practice.json`);
    files.push(await ownedFile(proofPath, sha(record.practiceTrainingProofSha256), options));
    const measurement = row((await readWholeBrainCatalogMetadata(proofPath, options)).value);
    if (measurement.format !== "omni-autonomous-practice-training-measurement" || measurement.version !== 1 ||
        measurement.candidateId !== candidateId || measurement.benchmarkSha256 !== record.benchmarkSha256 ||
        !measurement.proof || typeof measurement.proof !== "object" || Array.isArray(measurement.proof)) {
      throw new Error("Native practice has no exact protected training measurement.");
    }
  }
  const rawBody = omitNativeJsonObjectMember(evaluated.raw.toString("utf8"), "evaluationSha256");
  const canonicalBody = canonicalNativeJsonMember(`{"proof":${rawBody}}`, "proof");
  if (baseline.nativeFormat !== "ultra26" || baseline.candidateId !== candidateId || baseline.brainId !== brainId || baseline.benchmarkSha256 !== record.benchmarkSha256 ||
      evaluation.nativeFormat !== "ultra26" || evaluation.passed !== true || evaluation.benchmarkSha256 !== record.benchmarkSha256 || digest(canonicalBody) !== sha(evaluation.evaluationSha256) ||
      !same(record.evaluation, evaluation) || (practice ? AUTONOMOUS_PRACTICE_REQUIRED_CHECKS : requiredChecks).some(key => row(evaluation.checks)[key] !== true) ||
      evaluation.candidateStateChecksum !== record.candidateStateChecksum || evaluation.candidateMetadataSha256 !== row(record.candidateCheckpoint).metadataSha256 ||
      !Array.isArray(evaluation.failures) || evaluation.failures.length) throw new Error("Native promotion lost its protected complete paired evaluation.");
  const scoreFiles: Array<readonly [string, unknown]> = [[".safetensors", baseline.anchorTensorSha256]];
  if (!practice) scoreFiles.push(
    [".paired-baseline.jsonl", row(row(baseline.geometryHoldouts).pairedScores).sha256],
    [".paired-candidate.jsonl", row(row(evaluation.geometryHoldouts).pairedScores).sha256]);
  for (const [suffix, hash] of scoreFiles) {
    files.push(await ownedFile(join(currentEngine, "evolution-baselines", `${candidateId}${suffix}`), sha(hash), options));
  }
  const currentCensus = await readUltraPersistedForestCensus(currentEngine, brainId, undefined, options), sourceCensus = await readUltraPersistedForestCensus(sourceEngine, brainId, undefined, options);
  const currentSource = ultraPersistedCensusSource(currentCensus), source = ultraPersistedCensusSource(sourceCensus);
  const beforeParameterChecksum = sha(operation === "promote" ? record.parentParameterChecksum : record.candidateParameterChecksum),
    afterParameterChecksum = sha(operation === "promote" ? record.candidateParameterChecksum : record.parentParameterChecksum);
  if (currentSource.metadataSha256 !== currentCheckpoint.metadataSha256 || !same(currentSource.metadata.ultra_state, currentCheckpoint.completeParent) ||
      source.metadataSha256 !== sourceCheckpoint.metadataSha256 || !same(source.metadata.ultra_state, sourceCheckpoint.completeParent) ||
      currentSource.hostBinding.parameterChecksum !== beforeParameterChecksum || source.hostBinding.parameterChecksum !== afterParameterChecksum ||
      !same(currentSource.metadata.nativeIdentity, source.metadata.nativeIdentity) || beforeParameterChecksum === afterParameterChecksum ||
      !same(baseline.parentCheckpoint, record.parentCheckpoint)) throw new Error("The actual native current/candidate parent, learned bytes or construction owner changed.");
  noPendingExecution(currentSource.metadata); noPendingExecution(source.metadata);
  const sourceArchive = await collectUltraStateFiles(sourceEngine, brainId, options);
  if (sourceArchive.metadataSha256 !== source.metadataSha256) throw new Error("Native source changed while closing its complete file inventory.");
  const token = Object.freeze({ brainId, candidateId, operation });
  const held: Held = { brainDirectory, currentEngine, sourceEngine, currentMetadata: currentSource.metadata, sourceMetadata: source.metadata,
    currentCensus, sourceCensus, sourceArchive, record: freeze(record), evaluation: freeze(evaluation), files,
    beforeStateChecksum: sha(operation === "promote" ? record.parentStateChecksum : record.candidateStateChecksum),
    afterStateChecksum: sha(operation === "promote" ? record.candidateStateChecksum : record.parentStateChecksum), beforeParameterChecksum, afterParameterChecksum,
    sourceMetadataSha256: source.metadataSha256, currentMetadataSha256: currentSource.metadataSha256, sourceParent: source.metadata.ultra_state };
  issued.set(token, held);
  await assertNativeEvolutionSelectionCurrent(token, options);
  return token;
}

export function nativeEvolutionSelectionCustody(value: unknown): NativeEvolutionSelectionCustody {
  const held = value && typeof value === "object" ? issued.get(value as VerifiedNativeEvolutionSelection) : undefined;
  if (!held) throw new Error("Native installation requires main-issued immutable candidate custody, not serialized worker/renderer data.");
  return held;
}
/** Final source CAS, not a claim that files can never change afterward. */
export async function assertNativeEvolutionSelectionCurrent(value: VerifiedNativeEvolutionSelection,
  options: WholeBrainCatalogReadOptions = {}): Promise<void> {
  nativeEvolutionSelectionCustody(value); const held = issued.get(value)!;
  await assertUltraForestCensusCurrent(held.currentCensus, options); await assertUltraForestCensusCurrent(held.sourceCensus, options);
  for (const file of held.files) {
    const current = await ownedFile(file.path, file.sha256, options);
    if (current.dev !== file.dev || current.ino !== file.ino || current.size !== file.size || current.mtimeNs !== file.mtimeNs || current.ctimeNs !== file.ctimeNs) throw new Error("Native evolution protected file identity changed before publication.");
  }
}

/** Runtime proof is checked only after transport proved the actual loaded owner. */
export function validateNativeEvolutionRuntimeSelection(value: VerifiedNativeEvolutionSelection, raw: unknown, operationId: string): void {
  const held = nativeEvolutionSelectionCustody(value), wire = row(raw);
  if (wire.format !== "omni-ultra-evolution-runtime-selection" || wire.version !== 1 || wire.brainId !== value.brainId || wire.candidateId !== value.candidateId ||
      wire.operation !== value.operation || wire.operationId !== operationId || wire.expectedCurrentMetadataSha256 !== held.currentMetadataSha256 || wire.sourceMetadataSha256 !== held.sourceMetadataSha256 ||
      wire.beforeStateChecksum !== held.beforeStateChecksum || wire.afterStateChecksum !== held.afterStateChecksum || wire.beforeParameterChecksum !== held.beforeParameterChecksum ||
      wire.afterParameterChecksum !== held.afterParameterChecksum || !same(wire.sourceParent, held.sourceParent) || wire.liveFrontierSha256 !== held.beforeStateChecksum) {
    throw new Error("The actual loaded native owner no longer matches this exact candidate selection.");
  }
}

/** Only a measured post-save boundary may advance the selected current
 * metadata hash. It must still contain the same learned bytes and owner. */
export async function assertNativeEvolutionSuspended(value: VerifiedNativeEvolutionSelection, raw: unknown,
  operationId: string, options: WholeBrainCatalogReadOptions = {}): Promise<void> {
  const held = nativeEvolutionSelectionCustody(value), wire = row(raw);
  const fields = ["format", "version", "brainId", "candidateId", "operation", "operationId", "beforeStateChecksum",
    "beforeParameterChecksum", "priorMetadataSha256", "savedMetadataSha256", "savedParent"];
  if (Object.keys(wire).sort().join(",") !== fields.sort().join(",") || wire.format !== "omni-ultra-evolution-suspend-boundary" ||
      wire.version !== 1 || wire.brainId !== value.brainId || wire.candidateId !== value.candidateId || wire.operation !== value.operation ||
      wire.operationId !== operationId || wire.beforeStateChecksum !== held.beforeStateChecksum ||
      wire.beforeParameterChecksum !== held.beforeParameterChecksum || wire.priorMetadataSha256 !== held.currentMetadataSha256) {
    throw new Error("Native replacement has no closed measured source suspension receipt.");
  }
  sha(wire.savedMetadataSha256);
  const census = await readUltraPersistedForestCensus(held.currentEngine, value.brainId, undefined, options), current = ultraPersistedCensusSource(census);
  if (current.metadataSha256 !== wire.savedMetadataSha256 || !same(current.metadata.ultra_state, wire.savedParent) ||
      current.hostBinding.parameterChecksum !== held.beforeParameterChecksum || !same(current.metadata.nativeIdentity, held.currentMetadata.nativeIdentity)) {
    throw new Error("Native suspension receipt differs from the actual saved owner/learned state.");
  }
  noPendingExecution(current.metadata);
  await assertUltraForestCensusCurrent(held.sourceCensus, options);
  for (const file of issued.get(value)!.files) {
    const observed = await ownedFile(file.path, file.sha256, options);
    if (observed.dev !== file.dev || observed.ino !== file.ino || observed.size !== file.size || observed.mtimeNs !== file.mtimeNs || observed.ctimeNs !== file.ctimeNs) {
      throw new Error("Native protected candidate evidence changed after suspension.");
    }
  }
  await assertUltraForestCensusCurrent(census, options);
}

/** Called by the ordinary recovery publication path after reading its actual
 * installed parent/census, never by worker or renderer JSON. */
export function nativeEvolutionInstalledRecord(value: VerifiedNativeEvolutionSelection,
  observed: { metadata: Row; metadataSha256: string; parameterChecksum: string }, snapshotId: string, operationId: string): { record: Row; result: Row } {
  const held = nativeEvolutionSelectionCustody(value);
  if (observed.metadataSha256 !== held.sourceMetadataSha256 || observed.parameterChecksum !== held.afterParameterChecksum ||
      !same(observed.metadata.ultra_state, held.sourceParent) || !same(observed.metadata.nativeIdentity, held.sourceMetadata.nativeIdentity)) throw new Error("Installed native candidate did not retain its exact selected parent and learned bytes.");
  const body = { format: "omni-ultra-evolution-installed-parent", version: 1, brainId: value.brainId,
    metadataSha256: observed.metadataSha256, completeParent: observed.metadata.ultra_state,
    parameterChecksum: observed.parameterChecksum, snapshotId, operationId };
  const parent = { ...body, sha256: digest(wholeBrainCatalogCanonical(body)) };
  const now = new Date().toISOString(), promoted = value.operation === "promote";
  const record = { ...held.record, status: promoted ? "promoted" : "rolled-back", reason: "",
    ...(promoted ? { promotedAt: now, promotedParent: parent, promotedStateChecksum: held.afterStateChecksum,
      promotedMetadataSha256: observed.metadataSha256, promotedParameterChecksum: observed.parameterChecksum,
      rollbackAvailable: true } : { rolledBackAt: now, restoredParent: parent, rollbackAvailable: false }),
    nativeInstallationSnapshotId: snapshotId, nativeInstallationOperationId: operationId };
  const result = { brainId: value.brainId, candidateId: value.candidateId, nativeFormat: "ultra26",
    ...(promoted ? { promoted: true, rollbackAvailable: true } : { rolledBack: true }),
    stateChecksumBefore: held.beforeStateChecksum, stateChecksumAfter: held.afterStateChecksum,
    parameterChecksumBefore: held.beforeParameterChecksum, parameterChecksumAfter: held.afterParameterChecksum,
    installedParent: parent, snapshotId, eventLogRolledBack: false };
  return { record, result };
}
