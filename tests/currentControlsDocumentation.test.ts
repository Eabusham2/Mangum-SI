import { createHash } from "node:crypto";
import { expect, it } from "vitest";
import { declaredDocumentationCurriculumPack } from "../src/main/documentationCurriculumPack";

it("declares current controls as ordinary user manuals with exact content hashes", () => {
  const pack = declaredDocumentationCurriculumPack();
  expect(pack).toMatchObject({ version: 50, id: "omni-v2-user-documentation-35", executedHostActions: false, hiddenPrompt: false, rewardModel: false });
  const guide = pack.records.find(row => row.id === "user-guide")!.content;
  const integrations = pack.records.find(row => row.id === "integrations")!.content;
  for (const phrase of ["## Start here", "## Conversation", "## Training & Evolution",
    "## Backups and exports", "## Troubleshooting", "Selecting an attachment alone does not start a training job",
    "Saved recordings", "skill-learning.md", "mobile-companions.md", "agent-forks.md", "remote-hosting.md", "/nap", "Nap practice",
    "temporary expert capacity", "During Nap only", "Established connections and permanent",
    "experts are not reset"]) {
    expect(guide.includes(phrase), phrase).toBe(true);
  }
  for (const phrase of ["Choose from provider models", "Local GGUF teacher", "localTeacher",
    "one sealed container", "entryPath", "Bundled program help", "brain.weights", "baseParameterChecksum",
    "unlearn-status", "not_recalled_in_check", "second boundary", "Clean chat too?", "{cleaned by user request}",
    "existing-regional-FFN-temporary-native-experts", "addedMemoryLayerCount", "accumulated-native-gradients", "ordinaryLearningChanged:false", "recyclingPerformed:true"]) expect(integrations.includes(phrase), phrase).toBe(true);
  expect(guide).not.toContain("Parser for the next file or folder");
  expect(guide).not.toMatch(/^#+.*(?:Verification boundary|Recorded evidence|October \d|Current reconciliation)/m);
  for (const row of pack.records) {
    expect(row.contentSha256).toBe(createHash("sha256").update(row.content).digest("hex"));
    expect(row.bytes).toBe(Buffer.byteLength(row.content));
    expect(row).not.toHaveProperty("successfulOutcome");
  }
});

it("keeps advanced operation and MCP reference available outside the main walkthrough", () => {
  const pack = declaredDocumentationCurriculumPack();
  const guide = pack.records.find(row => row.id === "user-guide")!.content;
  const integrations = pack.records.find(row => row.id === "integrations")!.content;
  for (const phrase of ["native-operation-auto.md", "manual-regional-execution.md", "INTEGRATIONS.md"])
    expect(guide.includes(phrase), phrase).toBe(true);
  for (const phrase of ["window.omni.nativeOperationAuto", "stageCoverageByWorkKind", "Stop Auto",
    "Optional basemaps", "mcp.roots.status/select/review/clear", "mcp.diagnostics.page"])
    expect(integrations.includes(phrase), phrase).toBe(true);
  expect(pack.records.some(row => /REQUEST_VERBATIM|AMENDMENTS|CONTINUATION|test-results|pasted-text/.test(row.path))).toBe(false);
});
