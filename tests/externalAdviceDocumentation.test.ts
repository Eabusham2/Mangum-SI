import { expect, it } from "vitest";
import { declaredDocumentationCurriculumPack } from "../src/main/documentationCurriculumPack";
it("declares separate advice as ordinary user documentation without executing or substituting a provider", () => {
  const pack = declaredDocumentationCurriculumPack();
  expect(pack).toMatchObject({ version: 47, id: "omni-v2-user-documentation-35", executedHostActions: false, hiddenPrompt: false, rewardModel: false });
  expect(pack.records).toHaveLength(31);
  expect(pack.records.find(item => item.id === "agent-model-connections")?.content).toContain("weights are never merged into Omni");
  const guide = pack.records.find(item => item.id === "user-guide")!.content;
  const integrations = pack.records.find(item => item.id === "integrations")!.content;
  expect(guide).toContain("Assistant");
  expect(guide).toContain("Action reviewer");
  expect(guide).toContain("Preview shared context");
  expect(integrations).toContain("Drafting or previewing does not send a request");
  expect(integrations).toContain("## Separate external advice");
  expect(integrations).toContain("Provider keys stay on the device");
  expect(pack.records.map(item => String(item.path))).not.toContain("docs/v2/external-advice.md");
});
