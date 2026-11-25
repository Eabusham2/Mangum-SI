import { createHash } from "node:crypto";
import { describe, expect, it } from "vitest";
import { declaredDocumentationCurriculumPack } from "../src/main/documentationCurriculumPack";

const sha256 = (value: string): string =>
  createHash("sha256").update(value, "utf8").digest("hex");

describe("action-canvas documentation curriculum declaration", () => {
  it("reviews pack 28 as the existing twenty-four ordinary records with current canvas instructions", () => {
    const pack = declaredDocumentationCurriculumPack();
    expect(pack).toMatchObject({
      format: "omni-ordinary-document-curriculum",
      version: 28,
      id: "omni-v2-user-documentation-28",
      ordinaryNeuralLearning: true,
      hiddenPrompt: false,
      behavioralPersona: false,
      executedHostActions: false
    });
    expect(pack.records.map((record) => record.id)).toEqual([
      "user-guide",
      "integrations",
      "plugins",
      "html-artifacts",
      "executable-training-parsers",
      "managed-environments",
      "clipboard",
      "api-teacher-model-discovery",
      "adobe-connected-apps",
      "administrator-access",
      "model-catalog", "brain-abilities", "training", "learning", "navigation", "skill-learning", "user-profile", "agent-forks", "remote-hosting", "calendars", "everyday-utilities", "mobile-companions", "trusted-backend-addons", "mcp"
    ]);

    const guide = pack.records.find((record) => record.id === "user-guide")!;
    const integrations = pack.records.find((record) => record.id === "integrations")!;
    expect(guide.content).toContain("action-canvas.md");
    expect(integrations.content).toContain("Saving a revision does not run it");
    expect(integrations.content).toContain("### Action-file canvas metadata");
    expect(integrations.content).toContain("The `steps` array remains the execution order");
    for (const record of [guide, integrations]) {
      expect(record.contentSha256).toBe(sha256(record.content));
      expect(record.bytes).toBe(Buffer.byteLength(record.content));
      expect(record).not.toHaveProperty("toolId");
      expect(record).not.toHaveProperty("action");
      expect(record).not.toHaveProperty("successfulOutcome");
    }
    const recordPaths: string[] = pack.records.map((record) => record.path);
    expect(recordPaths).not.toContain("docs/v2/action-canvas.md");
    expect(pack.sha256).toMatch(/^[a-f0-9]{64}$/);
  });
});
