/** Real protected JSON/file custody up to a mocked census boundary; no brain. */
import { createHash } from "node:crypto";
import { mkdtemp, mkdir, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { issueNativeEvolutionSelection } from "../src/main/ultraNativeEvolution";
import { wholeBrainCatalogCanonical } from "../src/main/wholeBrainCatalogPortability";
import { readUltraPersistedForestCensus } from "../src/main/ultraPersistedResourceCensus";
import { AUTONOMOUS_PRACTICE_REQUIRED_CHECKS } from "../src/shared/autonomousPractice";
import { practiceCompletionReceipt } from "./fixtures/autonomousPractice";

vi.mock("../src/main/ultraPersistedResourceCensus", async original => ({
  ...await original<typeof import("../src/main/ultraPersistedResourceCensus")>(),
  readUltraPersistedForestCensus: vi.fn(async () => { throw new Error("INERT_CENSUS_BOUNDARY"); })
}));
const roots: string[] = [], id = "a".repeat(32), brainId = "practice-selection-component";
const digest = (value: string | Buffer) => createHash("sha256").update(value).digest("hex");
const hash = (value: unknown) => digest(wholeBrainCatalogCanonical(value));
afterEach(async () => { vi.clearAllMocks(); await Promise.all(roots.splice(0).map(path => rm(path, { recursive: true, force: true }))); });

async function fixture(change?: (record: Record<string, unknown>, baseline: Record<string, unknown>, evaluation: Record<string, unknown>) => void) {
  const directory = await realpath(await mkdtemp(join(tmpdir(), "omni-practice-selection-"))); roots.push(directory);
  const engine = join(directory, "engine"), baselines = join(engine, "evolution-baselines"), candidates = join(engine, "candidates", id);
  for (const path of [baselines, candidates, join(directory, "ultra-evolution", id, "model", "engine")]) await mkdir(path, { recursive: true });
  const checkpoint = (marker: string) => {
    const body = { format: "omni-ultra-evolution-complete-checkpoint", version: 1, brainId,
      metadataSha256: marker.repeat(64), completeParent: { fixture: "opaque owned parent" }, filesSha256: marker.repeat(64),
      fileCount: 1, physicalCheckpointBytes: 1, holdoutBenchmarkSha256: null };
    return { ...body, sha256: hash(body) };
  };
  const practice = practiceCompletionReceipt(), benchmark = "b".repeat(64), anchors = Buffer.from("inert native retention anchor file");
  const measurement = { format: "omni-autonomous-practice-training-measurement", version: 1, candidateId: id,
    benchmarkSha256: benchmark, proof: { fixture: "engine verifier tested separately" } };
  const measurementText = JSON.stringify(measurement), proofSha = digest(measurementText);
  const baseline: Record<string, unknown> = { nativeFormat: "ultra26", candidateId: id, brainId, benchmarkSha256: benchmark,
    anchorTensorSha256: digest(anchors), practiceBefore: { fixture: "exact parent" }, practiceManifest: { manifestSha256: practice.manifestSha256 } };
  const evaluation: Record<string, unknown> = { nativeFormat: "ultra26", passed: true, benchmarkSha256: benchmark,
    checks: Object.fromEntries(AUTONOMOUS_PRACTICE_REQUIRED_CHECKS.map(name => [name, true])), failures: [],
    candidateStateChecksum: "d".repeat(64), candidateMetadataSha256: "c".repeat(64), practiceTrainingProofSha256: proofSha,
    practiceHoldouts: { manifestSha256: practice.manifestSha256 } };
  const record: Record<string, unknown> = { id, kind: "neural-evolution", brainId, nativeFormat: "ultra26", nativeEvolutionVersion: 1,
    status: "evaluated", modelEngine: `ultra-evolution/${id}/model/engine`, parentCheckpoint: checkpoint("e"), candidateCheckpoint: checkpoint("c"),
    benchmarkSha256: benchmark, candidateStateChecksum: evaluation.candidateStateChecksum, practiceRequested: true,
    practice, training: { practice }, practiceTrainingProofSha256: proofSha };
  change?.(record, baseline, evaluation);
  evaluation.evaluationSha256 = hash(evaluation);
  record.evaluation = evaluation;
  const baselineText = JSON.stringify(baseline), evaluationText = JSON.stringify(evaluation);
  record.baselineManifestSha256 = digest(baselineText); record.evaluationFileSha256 = digest(evaluationText);
  await Promise.all([
    writeFile(join(candidates, "candidate.json"), JSON.stringify(record)),
    writeFile(join(baselines, `${id}.json`), baselineText), writeFile(join(baselines, `${id}.evaluation.json`), evaluationText),
    writeFile(join(baselines, `${id}.practice.json`), measurementText), writeFile(join(baselines, `${id}.safetensors`), anchors)
  ]);
  return { directory, baselines };
}

describe("Ultra practice selection preserves protected proof custody without fake geometry statistics", () => {
  it("accepts exact practice gates/manifest/proof and reaches only the mocked census boundary", async () => {
    const f = await fixture();
    await expect(issueNativeEvolutionSelection(f.directory, brainId, id, "promote")).rejects.toThrow("INERT_CENSUS_BOUNDARY");
    expect(readUltraPersistedForestCensus).toHaveBeenCalledOnce();
  });
  it("rejects lost method identity, changed proof binding, or missing whole-task preservation", async () => {
    const edits = [
      (r: Record<string, unknown>) => { r.practiceRequested = false; },
      (_r: Record<string, unknown>, _b: Record<string, unknown>, e: Record<string, unknown>) => { e.practiceTrainingProofSha256 = "9".repeat(64); },
      (_r: Record<string, unknown>, _b: Record<string, unknown>, e: Record<string, unknown>) => { (e.checks as Record<string, unknown>).practicePreservedSuccesses = false; }
    ];
    for (const edit of edits) {
      const f = await fixture(edit);
      await expect(issueNativeEvolutionSelection(f.directory, brainId, id, "promote")).rejects.toThrow(/practice|protected complete/);
    }
    expect(readUltraPersistedForestCensus).not.toHaveBeenCalled();
  });
  it("retains the exact measurement file instead of trusting archived success flags", async () => {
    const f = await fixture();
    await writeFile(join(f.baselines, `${id}.practice.json`), '{"forged":true}');
    await expect(issueNativeEvolutionSelection(f.directory, brainId, id, "promote")).rejects.toThrow("proof changed");
    expect(readUltraPersistedForestCensus).not.toHaveBeenCalled();
  });
});
