/** Public pack equality only: no archive, app, plugin, brain, learner or provider executes. */
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, it } from "vitest";
import { declaredDocumentationCurriculumPack } from "../src/main/documentationCurriculumPack";

const sha256 = (text: string): string => createHash("sha256").update(text, "utf8").digest("hex");
const normalized = (text: string): string => `${text.replace(/\r\n?/g, "\n").trim()}\n`;
const canonical = (value: unknown): unknown => Array.isArray(value) ? value.map(canonical) : value && typeof value === "object"
  ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, child]) => [key, canonical(child)])) : value;

it("binds the current public portable instructions and exact ordinary manuals without private authority or executed outcomes", () => {
  const pack = declaredDocumentationCurriculumPack();
  expect(pack).toMatchObject({ format: "omni-ordinary-document-curriculum", version: 51, id: "omni-v2-user-documentation-35",
    ordinaryNeuralLearning: true, hiddenPrompt: false, behavioralPersona: false, preferenceLabels: false, rewardModel: false,
    executedHostActions: false, sourceKind: "project-authored-user-documentation" });
  expect(pack.records.map(row => row.path)).toEqual([
    "docs/v2/USER_GUIDE.md", "docs/v2/INTEGRATIONS.md", "docs/v2/plugins.md", "docs/v2/app-settings.md", "docs/v2/html-artifacts.md",
    "docs/v2/executable-training-parsers.md", "docs/v2/managed-environments.md", "docs/v2/clipboard.md",
    "docs/v2/api-teacher-model-discovery.md", "docs/v2/adobe-connected-apps.md", "docs/v2/administrator-access.md", "docs/v2/model-catalog.md",
    "docs/v2/brain-abilities.md", "docs/TRAINING.md", "docs/v2/learning.md", "docs/v2/navigation.md", "docs/v2/portable-workspaces.md", "docs/v2/skill-learning.md",
    "docs/v2/USER_PROFILE.md", "docs/v2/agent-forks.md", "docs/v2/agents-and-model-connections.md", "docs/v2/remote-hosting.md",
    "docs/v2/google-cloud-tpu.md", "docs/v2/integrated-accelerators.md", "docs/v2/calendars.md", "docs/v2/everyday-utilities.md",
    "docs/v2/mobile-companions.md", "docs/v2/trusted-backend-addons.md", "docs/v2/full-app-plugins.md",
    "docs/v2/cooperative-projection.md", "docs/v2/mcp.md", "docs/v2/event-triggers.md"
  ]);
  for (const row of pack.records) {
    const source = normalized(readFileSync(resolve(row.path), "utf8"));
    expect(row.content).toBe(source); expect(row.bytes).toBe(Buffer.byteLength(source)); expect(row.contentSha256).toBe(sha256(source));
    expect(row.provenanceUrl).toBe(`https://github.com/Eabusham2/Omni-AGI/blob/main/${row.path}`);
    expect(row).not.toHaveProperty("action"); expect(row).not.toHaveProperty("successfulOutcome");
  }
  const { records, sha256: packHash, ...metadata } = pack;
  expect(packHash).toBe(sha256(JSON.stringify(canonical({ ...metadata, records: records.map(({ content: _content, ...row }) => row) }))));
  const guide = records.find(row => row.id === "user-guide")!.content, integrations = records.find(row => row.id === "integrations")!.content;
  for (const phrase of ["Backups and exports", "Current brain", "Local reference", "private",
    "separately", "destination"]) expect(guide.includes(phrase), phrase).toBe(true);
  const portable = integrations.split("### Portable workspace interface")[1]?.split("\n### ")[0] ?? "";
  for (const phrase of ["window.omni.portable", "prepare({ requestId })", "reviewDestination()",
    "approveDestination({ reviewId, reviewSha256 })", "Tool access is separate",
    "shared capacity, not empty space added to the portable copy", "credentials and host permissions stay on the original device",
    "Copied pending work remains inactive", "a brain archive, not a portable application folder"])
    expect(portable.includes(phrase), phrase).toBe(true);
});
