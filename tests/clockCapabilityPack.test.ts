import Ajv from "ajv";
import { describe, expect, it } from "vitest";
import { declaredClockCapabilityPack } from "../src/main/clockCapabilityPack";
import { declaredLearningCapabilityPack } from "../src/main/learningCapabilityPack";
import { validateTriggerWatchSpec } from "../src/shared/triggers";

describe("declared clock capability pack (no model training)", () => {
  it("keeps the frozen prior pack separate and validates every declared route against its schema", () => {
    const pack = declaredClockCapabilityPack(), prior = declaredLearningCapabilityPack(), ajv = new Ajv({ strict: false });
    expect(pack.id).toBe("host-clocks-scheduled-wakeups-5"); expect(pack.id).not.toBe(prior.id);
    expect(pack.executedHostActions).toBe(false); expect(pack.preferenceLabels).toBe(false); expect(pack.rewardModel).toBe(false);
    expect(pack.sha256).toMatch(/^[a-f0-9]{64}$/); expect(declaredClockCapabilityPack()).toEqual(pack);
    for (const record of pack.records) {
      const schema = pack.schemas.find(row => row.id === record.toolId);
      expect(schema?.actions).toContain(record.action);
      const input = schema!.actionInputSchemas[record.action!]; expect(input).toBeDefined();
      expect(ajv.compile(input!)(record.arguments)).toBe(true);
    }
    for (const schema of pack.schemas) for (const action of schema.actions) expect(pack.records.some(row => row.toolId === schema.id && row.action === action)).toBe(true);
    expect(JSON.stringify(pack)).not.toContain("systemPrompt"); expect(prior.id).toBe("specific-learn-fact-check-1");
  });

  it("opts verified read templates into interrupted-poll retries, not unknown custom sources", () => {
    const sources = new Map(declaredClockCapabilityPack().records
      .filter(row => row.toolId === "studio.schedule" && row.action === "watch")
      .map(row => [row.arguments.label, validateTriggerWatchSpec(row.arguments.trigger).source]));
    expect([...sources].filter(([, source]) => source.kind === "tool" && source.retrySafe === true)
      .map(([label]) => label)).toEqual(["New Gmail messages", "Failed workflow changes"]);
    expect(sources.get("Custom source ready")).toMatchObject({ kind: "tool", retrySafe: false });
  });

  it("teaches live topics to deliver their first arrival while polls first establish a baseline", () => {
    const rows = declaredClockCapabilityPack().records.filter(row => row.toolId === "studio.schedule" && row.action === "watch");
    for (const row of rows) {
      const spec = validateTriggerWatchSpec(row.arguments.trigger);
      expect(spec.fireInitially).toBe(spec.source.kind === "event");
    }
    for (const source of [{ kind: "event", topic: "example.topic" },
      { kind: "tool", toolId: "configured:reader", action: "read", arguments: {}, everyMs: 1000 },
      { kind: "app", everyMs: 1000, match: { name: "Editor" } }])
      expect(validateTriggerWatchSpec({ version: 1, source }).fireInitially).toBe(source.kind === "event");
  });
});
