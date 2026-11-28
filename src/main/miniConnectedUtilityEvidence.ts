import { UTILITY_CATEGORIES, UTILITY_UNITS } from "../shared/utility";
import { hostClockSnapshot, validTimeZone } from "./hostClock";

type Row = Record<string, unknown>;
const row = (value: unknown): Row | undefined => value && typeof value === "object" && !Array.isArray(value) ? value as Row : undefined;
const exact = (value: Row, fields: readonly string[]) =>
  Object.keys(value).length === fields.length && fields.every(key => Object.hasOwn(value, key));
const finite = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);
const bounded = (value: unknown, maximum: number): value is string =>
  typeof value === "string" && value.length > 0 && value.length <= maximum && !value.includes("\0");
const amount = (value: unknown, min: number, max: number): value is number =>
  typeof value === "number" && Number.isSafeInteger(value) && value >= min && value <= max;
const zone = (value: unknown): value is string => bounded(value, 100) && /^[A-Za-z][A-Za-z0-9_+\/-]*$/.test(value);
const clockSession = /^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/;

function miniHostClockOutput(args: Row, result: Row): boolean {
  const { epochMilliseconds, timeZone, sessionId, monotonicMilliseconds } = result;
  if (Object.keys(args).some(key => key !== "timeZone") || args.timeZone !== undefined && !zone(args.timeZone) ||
      !exact(result, ["epochMilliseconds", "utc", "local", "timeZone", "utcOffsetMinutes", "monotonicMilliseconds", "sessionId"]) ||
      !amount(epochMilliseconds, 0, 253402300799999) || !zone(timeZone) || typeof sessionId !== "string" || !clockSession.test(sessionId) ||
      !finite(monotonicMilliseconds) || monotonicMilliseconds < 0 || monotonicMilliseconds > Number.MAX_SAFE_INTEGER) return false;
  try {
    if (validTimeZone(args.timeZone ?? timeZone) !== timeZone) return false;
    // Check the saved coordinates using fixed inputs only. No wall-clock or
    // monotonic read, default-zone lookup, or effect is performed on replay.
    const formatted = hostClockSnapshot({ wallMs: () => epochMilliseconds, monotonicMs: () => monotonicMilliseconds, sessionId }, timeZone);
    return result.utc === formatted.utc && result.local === formatted.local && result.utcOffsetMinutes === formatted.utcOffsetMinutes;
  } catch { return false; }
}

export function miniUtilityEvidenceRoute(toolId: unknown, action: unknown): boolean {
  return toolId === "utility.calculate" && action === "evaluate" ||
    toolId === "utility.convert" && (action === "units" || action === "time" || action === "duration" || action === "list") ||
    toolId === "system.time" && action === "now";
}

/** Validate captured output, not re-execute the utility or treat its result as a fresh observation. */
export function miniTypedUtilityOutput(toolId: unknown, action: unknown, input: unknown, output: unknown): output is Row {
  const args = row(input), result = row(output);
  if (!args || !result || !miniUtilityEvidenceRoute(toolId, action)) return false;
  if (toolId === "system.time") return miniHostClockOutput(args, result);
  if (result.version !== 1) return false;
  if (toolId === "utility.calculate") return exact(result, ["format", "version", "expression", "value", "angleUnit", "arithmetic"]) &&
    result.format === "omni-utility-calculation" && result.angleUnit === "radian" && result.arithmetic === "IEEE-754-binary64" &&
    bounded(result.expression, 4096) && result.expression === args.expression && finite(result.value);
  if (action === "units") {
    const original = row(result.input), from = UTILITY_UNITS.find(unit => unit.code === args.from), to = UTILITY_UNITS.find(unit => unit.code === args.to);
    return exact(result, ["format", "version", "category", "input", "value", "unit"]) && result.format === "omni-utility-conversion" &&
      !!from && !!to && from.category === to.category && result.category === from.category && result.unit === to.code && finite(result.value) &&
      !!original && exact(original, ["value", "unit"]) && original.unit === from.code && finite(original.value) && original.value === args.value;
  }
  if (action === "time") return exact(result, ["format", "version", "sourceInstant", "epochMs", "utc", "timeZone", "weekday", "utcOffsetSeconds", "localIso"]) &&
    result.format === "omni-utility-time" && result.sourceInstant === args.instant && bounded(result.sourceInstant, 35) &&
    zone(args.timeZone) && zone(result.timeZone) && amount(result.epochMs, -Number.MAX_SAFE_INTEGER, Number.MAX_SAFE_INTEGER) &&
    amount(result.utcOffsetSeconds, -86400, 86400) && bounded(result.utc, 32) && bounded(result.localIso, 48) &&
    typeof result.weekday === "string" && ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"].includes(result.weekday);
  if (action === "duration") {
    const components = row(result.components), time = result.milliseconds;
    return exact(result, ["format", "version", "milliseconds", "sign", "components", "isoDuration"]) &&
      result.format === "omni-utility-duration" && time === args.milliseconds && typeof time === "number" && Number.isSafeInteger(time) &&
      result.sign === Math.sign(time) && bounded(result.isoDuration, 90) && !!components &&
      exact(components, ["days", "hours", "minutes", "seconds", "milliseconds"]) &&
      amount(components.days, 0, Math.floor(Number.MAX_SAFE_INTEGER / 86400000)) && amount(components.hours, 0, 23) &&
      amount(components.minutes, 0, 59) && amount(components.seconds, 0, 59) && amount(components.milliseconds, 0, 999);
  }
  if (action !== "list" || !exact(result, ["format", "version", "caseSensitive", "units"]) || result.format !== "omni-utility-units" ||
      result.caseSensitive !== true || !Array.isArray(result.units) || args.category !== undefined &&
      !(UTILITY_CATEGORIES as readonly unknown[]).includes(args.category)) return false;
  const expected = UTILITY_UNITS.filter(unit => args.category === undefined || unit.category === args.category);
  return result.units.length === expected.length && result.units.every((value, index) => {
    const unit = row(value), known = expected[index]!;
    return !!unit && exact(unit, ["code", "name", "category"]) && unit.code === known.code && unit.name === known.name && unit.category === known.category;
  });
}
