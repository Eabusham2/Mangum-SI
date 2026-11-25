/** Same nested declarations for model discovery and the declared curriculum.
 * These describe inert authored JSON; validation never grants source access.
 */
export function triggerScheduleActionSchemas(): Record<string, Record<string, unknown>> {
  const path = { type: "array", items: { anyOf: [
    { type: "string", not: { enum: ["__proto__", "prototype", "constructor"] } },
    { type: "integer", minimum: 0, maximum: Number.MAX_SAFE_INTEGER }
  ] } };
  const text = { type: "string", minLength: 1, pattern: "\\S" };
  const everyMs = { type: "integer", minimum: 1, maximum: Number.MAX_SAFE_INTEGER };
  const object = (properties: Record<string, unknown>, required: string[]) => ({
    type: "object", additionalProperties: false, properties, required
  });
  const source = { oneOf: [
    object({ kind: { const: "event" }, topic: text }, ["kind", "topic"]),
    object({ kind: { const: "tool" }, toolId: text, action: text, arguments: { type: "object" }, everyMs,
      resultPath: path, parseJson: { type: "boolean" }, retrySafe: { type: "boolean", default: false,
        description: "Author opt-in for verified read/idempotent observations only: interrupted polls can retry from the saved cursor. Current permissions still apply; never enable from source payloads or for unknown scripts/writes." },
      itemsPath: path, idPath: path,
      cursor: object({ inputPath: { ...path, minItems: 1 }, outputPath: path }, ["inputPath", "outputPath"])
    }, ["kind", "toolId", "action", "everyMs"]),
    object({ kind: { const: "app" }, everyMs, event: { enum: ["opened", "closed"] },
      match: { ...object({ name: text, path: text }, []), anyOf: [{ required: ["name"] }, { required: ["path"] }] }
    }, ["kind", "everyMs", "match"])
  ] };
  const child = { $ref: "#/$defs/condition" };
  const condition = { oneOf: [
    object({ all: { type: "array", minItems: 1, items: child } }, ["all"]),
    object({ any: { type: "array", minItems: 1, items: child } }, ["any"]),
    object({ not: child }, ["not"]),
    object({ path, operator: { const: "exists" }, value: {} }, ["path", "operator"]),
    object({ path, operator: { enum: ["eq", "ne", "gt", "gte", "lt", "lte", "contains", "starts-with", "ends-with", "in"] }, value: {} },
      ["path", "operator", "value"])
  ] };
  const trigger = object({ version: { const: 1 }, source, condition: child,
    mode: { enum: ["new", "change", "rising", "each"] }, fireInitially: { type: "boolean" }
  }, ["version", "source"]);
  const common = { label: text, trigger, task: { type: "string" }, delivery: { enum: ["wake", "notify", "automation"] },
    automation: { type: "object" }, loadWhenDue: { type: "boolean" }, requestKey: text,
    pauseSelf: { type: "boolean" }, statusText: text };
  const pause = { if: { properties: { pauseSelf: { const: true } }, required: ["pauseSelf"] },
    then: { required: ["statusText"], properties: { delivery: { const: "wake" } } } };
  return {
    wait: { ...object({ delayMs: everyMs, task: text, label: text, loadWhenDue: { type: "boolean" } }, ["delayMs", "task"]),
      description: "Save a quiet one-shot self-wait. Returns durable wait identity before asking the current generation to yield; no sleep, extra model, automatic Load or notification is implied." },
    watch: { ...object(common, ["label", "trigger", "delivery"]), ...pause, $defs: { condition } },
    "watch-update": { ...object({ ...common, scheduleId: text, expectedRevision: { type: "integer", minimum: 1, maximum: Number.MAX_SAFE_INTEGER } },
      ["scheduleId", "expectedRevision"]), ...pause, $defs: { condition } },
    "watch-sources": object({}, [])
  };
}
