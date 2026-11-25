import { describe, expect, it } from "vitest";
import catalog from "../tools/catalog.json";
import { initialCapabilityCurriculumPacks } from "../src/main/initialCapabilityCurriculum";

describe("native Best Work curriculum", () => {
  it("teaches the Ponder-only toggle without registering an executable host tool", () => {
    const pack = initialCapabilityCurriculumPacks().find(entry => entry.id === "native-ponder-best-work-control-1");
    expect(pack).toBeDefined();
    expect(pack?.executedHostActions).toBe(false);
    expect(pack?.records[0]?.utterance).toMatch(/During Ponder.*disabled.*again to end/);
    expect(pack?.records.every(record => record.toolId === "cognition.best-work" && record.action === "toggle")).toBe(true);
    expect(catalog.tools.some(tool => tool.id === "cognition.best-work")).toBe(false);
  });
});
