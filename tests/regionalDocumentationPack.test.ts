/** Public source equality only; no app, neural owner, hardware primitive or training executes. */
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, it } from "vitest";
import { declaredDocumentationCurriculumPack } from "../src/main/documentationCurriculumPack";

const hash = (text: string): string => createHash("sha256").update(text, "utf8").digest("hex");
const normalized = (text: string): string => `${text.replace(/\r\n?/g, "\n").trim()}\n`;
const canonical = (value: unknown): unknown => Array.isArray(value) ? value.map(canonical) : value && typeof value === "object"
  ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, child]) => [key, canonical(child)])) : value;

it("binds exact pack28 regional instructions and twenty-four public records without invented hardware or activation outcomes", () => {
  const pack = declaredDocumentationCurriculumPack();
  expect(pack).toMatchObject({ version: 28, id: "omni-v2-user-documentation-28", format: "omni-ordinary-document-curriculum",
    sourceKind: "project-authored-user-documentation", ordinaryNeuralLearning: true, hiddenPrompt: false, behavioralPersona: false,
    preferenceLabels: false, rewardModel: false, executedHostActions: false });
  expect(pack.records.map(row => row.path)).toEqual([
    "docs/v2/USER_GUIDE.md", "docs/v2/INTEGRATIONS.md", "docs/v2/plugins.md", "docs/v2/html-artifacts.md",
    "docs/v2/executable-training-parsers.md", "docs/v2/managed-environments.md", "docs/v2/clipboard.md",
    "docs/v2/api-teacher-model-discovery.md", "docs/v2/adobe-connected-apps.md", "docs/v2/administrator-access.md", "docs/v2/model-catalog.md", "docs/v2/brain-abilities.md", "docs/TRAINING.md", "docs/v2/learning.md", "docs/v2/navigation.md", "docs/v2/skill-learning.md", "docs/v2/USER_PROFILE.md", "docs/v2/agent-forks.md", "docs/v2/remote-hosting.md", "docs/v2/calendars.md", "docs/v2/everyday-utilities.md", "docs/v2/mobile-companions.md", "docs/v2/trusted-backend-addons.md", "docs/v2/mcp.md"
  ]);
  for (const row of pack.records) {
    const content = normalized(readFileSync(resolve(row.path), "utf8"));
    expect(row.content).toBe(content); expect(row.contentSha256).toBe(hash(content)); expect(row.bytes).toBe(Buffer.byteLength(content));
    expect(row.provenanceUrl).toBe(`https://github.com/Eabusham2/Omni-AGI/blob/main/${row.path}`);
    expect(row).not.toHaveProperty("action"); expect(row).not.toHaveProperty("successfulOutcome");
  }
  const { sha256, records, ...metadata } = pack;
  expect(sha256).toBe(hash(JSON.stringify(canonical({ ...metadata, records: records.map(({ content: _content, ...row }) => row) }))));
  const guide = records.find(row => row.id === "user-guide")!.content, integrations = records.find(row => row.id === "integrations")!.content;
  for (const text of ["device-resources.md", "manual-regional-execution.md", "native-operation-auto.md",
    "packed CPU-tile fallback"]) expect(guide.includes(text), text).toBe(true);
  for (const text of ["window.omni.regionalExecution", "activate({ brainId, reviewId })", "deactivate({ brainId, epoch })",
    "current review", "never exported or copied", "packed-cpu-tile-fallback", "nativeComputeSupported:false",
    "do not provide regional training", "native-mixed-sequential",
    "Perception, media and training do not use that mixed mode", "memory, learning and publication owners"])
    expect(integrations.includes(text), text).toBe(true);
});
