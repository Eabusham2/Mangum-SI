/** Inert, portable watch descriptions. Incoming event data is never code. */
export type TriggerJson = null | boolean | number | string | TriggerJson[] | { [key: string]: TriggerJson };
export type TriggerPath = Array<string | number>;
export type TriggerSource = { kind: "event"; topic: string } | {
  kind: "tool"; toolId: string; action: string; arguments: Record<string, TriggerJson>; everyMs: number;
  resultPath?: TriggerPath; parseJson?: boolean;
  /** Author-declared read/idempotent observation; never a tool permission grant. */
  retrySafe?: boolean;
  itemsPath?: TriggerPath; idPath?: TriggerPath; cursor?: { inputPath: TriggerPath; outputPath: TriggerPath };
} | { kind: "app"; everyMs: number; event?: "opened" | "closed"; match: { name?: string; path?: string } };
export type TriggerCondition = { all: TriggerCondition[] } | { any: TriggerCondition[] } | { not: TriggerCondition } | {
  path: TriggerPath; operator: "exists" | "eq" | "ne" | "gt" | "gte" | "lt" | "lte" | "contains" | "starts-with" | "ends-with" | "in";
  value?: TriggerJson;
};
export interface TriggerWatchSpec {
  version: 1; source: TriggerSource; condition?: TriggerCondition;
  mode: "new" | "change" | "rising" | "each"; fireInitially: boolean;
}
export interface TriggerWatchRuntime {
  generation?: string;
  checkpoint?: TriggerJson; sourceRevision?: string; initialized?: boolean;
  observedAt?: string; lastObservationId?: string;
  lastCheckAt?: string; nextCheckAt?: string; error?: string;
  pollCount?: number;
  pollAttempt?: { observationId: string; sessionId: string; startedAt: string; state: "polling" | "approval-required" | "review-required" };
  status?: { state: "watching" | "waiting" | "error" | "paused" | "polling" | "approval-required" | "review-required"; detail?: string; at?: string };
}
export interface TriggerObservation {
  events: Array<{ id: string; data: TriggerJson }>; checkpoint: TriggerJson; sourceRevision: string; observationId: string;
}
export interface TriggerObservationReceipt { accepted: boolean; duplicate: boolean; occurrencesCreated: number; checkpoint?: TriggerJson; reason?: string }

function object(value: unknown, allowed?: readonly string[]): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value) || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) throw new Error("A trigger needs a plain object.");
  const descriptors = Object.getOwnPropertyDescriptors(value);
  if (Reflect.ownKeys(descriptors).some(key => typeof key !== "string" || !descriptors[key]?.enumerable || !("value" in descriptors[key]!) || allowed && !allowed.includes(key))) throw new Error("Trigger fields are unsupported or executable.");
  return value as Record<string, unknown>;
}
function text(value: unknown): string {
  if (typeof value !== "string" || !value.trim() || value.includes("\0") || /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/u.test(value)) throw new Error("A trigger needs nonempty valid text.");
  return value;
}
function path(value: unknown): TriggerPath {
  if (!Array.isArray(value) || value.some(key => !(typeof key === "string" && !["__proto__", "prototype", "constructor"].includes(key)
      || typeof key === "number" && Number.isSafeInteger(key) && key >= 0))) throw new Error("Trigger JSON paths need safe own-field names or indices.");
  return [...value];
}
export function triggerJson(value: unknown, seen = new Set<object>()): TriggerJson {
  if (value === null || typeof value === "string" || typeof value === "boolean") return value;
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (!value || typeof value !== "object" || seen.has(value)) throw new Error("Trigger data must be finite, acyclic JSON.");
  seen.add(value);
  try {
    if (Array.isArray(value)) return value.map(item => triggerJson(item, seen));
    const row = object(value), result: Record<string, TriggerJson> = Object.create(null);
    for (const key of Object.keys(row)) result[key] = triggerJson(row[key], seen);
    return result;
  } finally { seen.delete(value); }
}
export function triggerCanonical(value: unknown): string {
  const row = triggerJson(value);
  const encode = (item: TriggerJson): string => item !== null && typeof item === "object"
    ? Array.isArray(item) ? `[${item.map(encode).join(",")}]` : `{${Object.keys(item).sort().map(key => `${JSON.stringify(key)}:${encode(item[key]!)}`).join(",")}}`
    : JSON.stringify(item);
  return encode(row);
}
export function validateTriggerCondition(value: unknown): TriggerCondition {
  const row = object(value, ["all", "any", "not", "path", "operator", "value"]);
  for (const key of ["all", "any"] as const) if (Object.hasOwn(row, key)) {
    if (Object.keys(row).length !== 1 || !Array.isArray(row[key]) || !row[key].length) throw new Error("A grouped trigger condition needs its own nonempty array.");
    return { [key]: row[key].map(validateTriggerCondition) } as TriggerCondition;
  }
  if (Object.hasOwn(row, "not")) {
    if (Object.keys(row).length !== 1) throw new Error("A negated condition has only one child.");
    return { not: validateTriggerCondition(row.not) };
  }
  if (!["exists", "eq", "ne", "gt", "gte", "lt", "lte", "contains", "starts-with", "ends-with", "in"].includes(String(row.operator))) throw new Error("Unknown trigger comparison.");
  if (row.operator !== "exists" && !Object.hasOwn(row, "value")) throw new Error("A trigger comparison needs a value.");
  return { path: path(row.path), operator: row.operator as Extract<TriggerCondition, { path: TriggerPath }>["operator"],
    ...(Object.hasOwn(row, "value") ? { value: triggerJson(row.value) } : {}) };
}
export function validateTriggerWatchSpec(value: unknown): TriggerWatchSpec {
  const row = object(value, ["version", "source", "condition", "mode", "fireInitially"]);
  if (row.version !== 1 || !["new", "change", "rising", "each"].includes(String(row.mode ?? "new"))
      || row.fireInitially !== undefined && typeof row.fireInitially !== "boolean") throw new Error("Invalid trigger watch format or mode.");
  const source = object(row.source);
  let checked: TriggerSource;
  if (source.kind === "event") { object(source, ["kind", "topic"]); checked = { kind: "event", topic: text(source.topic) }; }
  else {
    if (!Number.isSafeInteger(source.everyMs) || Number(source.everyMs) < 1) throw new Error("A polling watch needs a positive exact millisecond interval.");
    if (source.kind === "tool") {
      object(source, ["kind", "toolId", "action", "arguments", "everyMs", "resultPath", "parseJson", "retrySafe", "itemsPath", "idPath", "cursor"]);
      if (source.parseJson !== undefined && typeof source.parseJson !== "boolean") throw new Error("JSON decoding must be explicitly enabled or disabled.");
      if (source.retrySafe !== undefined && typeof source.retrySafe !== "boolean") throw new Error("Retry safety must be explicitly enabled or disabled by the watch author.");
      const args = object(source.arguments ?? {});
      const cursor = source.cursor === undefined ? undefined : object(source.cursor, ["inputPath", "outputPath"]);
      if (cursor && path(cursor.inputPath).length === 0) throw new Error("A provider cursor needs a nonempty argument field path.");
      checked = { kind: "tool", toolId: text(source.toolId), action: text(source.action), arguments: triggerJson(args) as Record<string, TriggerJson>, everyMs: Number(source.everyMs),
        parseJson: source.parseJson ?? false, retrySafe: source.retrySafe ?? false,
        ...(source.resultPath === undefined ? {} : { resultPath: path(source.resultPath) }),
        ...(source.itemsPath === undefined ? {} : { itemsPath: path(source.itemsPath) }), ...(source.idPath === undefined ? {} : { idPath: path(source.idPath) }),
        ...(cursor ? { cursor: { inputPath: path(cursor.inputPath), outputPath: path(cursor.outputPath) } } : {}) };
    } else if (source.kind === "app") {
      object(source, ["kind", "everyMs", "event", "match"]); const match = object(source.match, ["name", "path"]);
      if (match.name === undefined && match.path === undefined) throw new Error("Choose an app name or executable path.");
      if (source.event !== undefined && !["opened", "closed"].includes(String(source.event))) throw new Error("Choose app opened or closed events.");
      checked = { kind: "app", everyMs: Number(source.everyMs), event: (source.event ?? "opened") as "opened" | "closed",
        match: { ...(match.name === undefined ? {} : { name: text(match.name) }), ...(match.path === undefined ? {} : { path: text(match.path) }) } };
    } else throw new Error("Unknown trigger source.");
  }
  return { version: 1, source: checked, mode: (row.mode ?? (checked.kind === "event" ? "new" : "change")) as TriggerWatchSpec["mode"],
    fireInitially: row.fireInitially as boolean | undefined ?? checked.kind === "event",
    ...(row.condition === undefined ? {} : { condition: validateTriggerCondition(row.condition) }) };
}
export function validateTriggerWatchRuntime(value: unknown): TriggerWatchRuntime {
  const row = object(value, ["generation", "checkpoint", "sourceRevision", "initialized", "observedAt", "lastObservationId", "lastCheckAt", "nextCheckAt", "error", "status", "pollCount", "pollAttempt"]);
  for (const key of ["generation", "sourceRevision", "lastObservationId"] as const) if (row[key] !== undefined) text(row[key]);
  for (const key of ["observedAt", "lastCheckAt", "nextCheckAt"] as const) if (row[key] !== undefined && (typeof row[key] !== "string" || !Number.isFinite(Date.parse(row[key])))) throw new Error("Invalid watch observation time.");
  if (row.initialized !== undefined && typeof row.initialized !== "boolean" || row.error !== undefined && typeof row.error !== "string") throw new Error("Invalid watch runtime checkpoint.");
  if (row.status !== undefined) {
    const status = object(row.status, ["state", "detail", "at"]);
    if (!["watching", "waiting", "error", "paused", "polling", "approval-required", "review-required"].includes(String(status.state)) || status.detail !== undefined && typeof status.detail !== "string"
        || status.at !== undefined && (typeof status.at !== "string" || !Number.isFinite(Date.parse(status.at)))) throw new Error("Invalid watch status.");
  }
  if (row.pollCount !== undefined && (!Number.isSafeInteger(row.pollCount) || Number(row.pollCount) < 0)) throw new Error("Invalid watch poll counter.");
  if (row.pollAttempt !== undefined) {
    const attempt = object(row.pollAttempt, ["observationId", "sessionId", "startedAt", "state"]);
    text(attempt.observationId); text(attempt.sessionId);
    if (!["polling", "approval-required", "review-required"].includes(String(attempt.state)) || typeof attempt.startedAt !== "string" || !Number.isFinite(Date.parse(attempt.startedAt))) throw new Error("Invalid retained watch poll attempt.");
  }
  return triggerJson(row) as unknown as TriggerWatchRuntime;
}
export function triggerPathValue(value: unknown, keys: TriggerPath): unknown {
  let current = value;
  for (const key of keys) {
    if (!current || typeof current !== "object" || !Object.hasOwn(current, key)) return undefined;
    current = (current as Record<string | number, unknown>)[key];
  }
  return current;
}
export function triggerConditionMatches(condition: TriggerCondition | undefined, data: TriggerJson): boolean {
  if (!condition) return true;
  if ("all" in condition) return condition.all.every(child => triggerConditionMatches(child, data));
  if ("any" in condition) return condition.any.some(child => triggerConditionMatches(child, data));
  if ("not" in condition) return !triggerConditionMatches(condition.not, data);
  const actual = triggerPathValue(data, condition.path), expected = condition.value;
  const equal = (left: unknown, right: unknown): boolean => left !== undefined && right !== undefined && triggerCanonical(left) === triggerCanonical(right);
  switch (condition.operator) {
    case "exists": return (actual !== undefined) === (expected === undefined ? true : expected !== false);
    case "eq": return equal(actual, expected);
    case "ne": return actual !== undefined && !equal(actual, expected);
    case "gt": return typeof actual === "number" && typeof expected === "number" && actual > expected;
    case "gte": return typeof actual === "number" && typeof expected === "number" && actual >= expected;
    case "lt": return typeof actual === "number" && typeof expected === "number" && actual < expected;
    case "lte": return typeof actual === "number" && typeof expected === "number" && actual <= expected;
    case "contains": return typeof actual === "string" && typeof expected === "string" ? actual.includes(expected) : Array.isArray(actual) && actual.some(item => equal(item, expected));
    case "starts-with": return typeof actual === "string" && typeof expected === "string" && actual.startsWith(expected);
    case "ends-with": return typeof actual === "string" && typeof expected === "string" && actual.endsWith(expected);
    case "in": return Array.isArray(expected) && expected.some(item => equal(actual, item));
  }
}
