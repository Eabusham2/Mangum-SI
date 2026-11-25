import Ajv from "ajv";
import { describe, expect, it } from "vitest";
import { declaredModelToolCapabilityPack } from "../src/main/modelToolCapabilityPack";
import { MODEL_TOOL_ACTIONS, modelToolActionSchemas } from "../src/shared/modelToolAuthoring";
import { TOOL_ICON_NAMES } from "../src/shared/toolIcons";

describe("declared model tool maker curriculum (no training)", () => {
  it("binds typed create/activate/list examples without forged permissions, outcomes or hidden prompts", () => {
    const pack = declaredModelToolCapabilityPack(), ajv = new Ajv({ strict: false });
    expect(pack).toMatchObject({ id: "model-tool-maker-2", executedHostActions: false, preferenceLabels: false, rewardModel: false });
    expect(declaredModelToolCapabilityPack()).toEqual(pack);
    expect(pack.sha256).toMatch(/^[a-f0-9]{64}$/);
    expect(pack.schemas).toEqual([{ id: "studio.tools", actions: [...MODEL_TOOL_ACTIONS], grant: "ask", actionInputSchemas: modelToolActionSchemas() }]);
    for (const record of pack.records) {
      expect(record.kind).toBe("tool");
      expect(record.toolId).toBe("studio.tools");
      expect(ajv.compile(pack.schemas[0]!.actionInputSchemas[record.action!]!)(record.arguments)).toBe(true);
      expect(record).not.toHaveProperty("successfulOutcome");
      expect(record.arguments).not.toHaveProperty("approved");
    }
    for (const action of MODEL_TOOL_ACTIONS) expect(pack.records.some(record => record.action === action)).toBe(true);
    expect(JSON.stringify(pack)).not.toContain("systemPrompt");
    expect(pack.records.some(record => record.utterance.includes("complete existing plugin SDK"))).toBe(true);
    const iconLesson = pack.records.find(record => record.utterance.includes("actual built-in names"))!;
    for (const name of TOOL_ICON_NAMES) expect(iconLesson.utterance).toContain(name);
    expect(iconLesson.utterance).toContain("Icons grant no access");
  });
});
