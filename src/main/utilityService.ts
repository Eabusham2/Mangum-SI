import { UTILITY_CATEGORIES, UTILITY_LIMITS, UTILITY_UNITS, type UtilityCalculationResult, type UtilityCategory,
  type UtilityDurationResult, type UtilityResult, type UtilityTimeResult, type UtilityUnitResult } from "../shared/utility";

function object(value: unknown, allowed: readonly string[], required: readonly string[]): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value) ||
      Reflect.ownKeys(value).some(key => typeof key !== "string" || !allowed.includes(key)) ||
      required.some(key => !Object.prototype.hasOwnProperty.call(value, key)))
    throw new Error("Utility arguments must contain only the declared fields, including all required fields.");
  return value as Record<string, unknown>;
}
function finite(value: unknown, label: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) throw new Error(`${label} must be a finite number.`);
  return Object.is(value, -0) ? 0 : value;
}
function text(value: unknown, label: string, maximum: number): string {
  if (typeof value !== "string" || !value.length || value.length > maximum) throw new Error(`${label} must be a nonempty string of at most ${maximum} characters.`);
  return value;
}
function stop(signal?: AbortSignal): void { signal?.throwIfAborted(); }

type Token = { kind: "number"; value: number } | { kind: "name" | "symbol"; value: string } | { kind: "end"; value: "" };
interface CalculatorFunction { minimum: number; maximum: number; apply: (...values: number[]) => number }
const functions: Readonly<Record<string, CalculatorFunction>> = Object.freeze({
  sqrt: { minimum: 1, maximum: 1, apply: Math.sqrt }, abs: { minimum: 1, maximum: 1, apply: Math.abs },
  min: { minimum: 1, maximum: UTILITY_LIMITS.functionArguments, apply: Math.min }, max: { minimum: 1, maximum: UTILITY_LIMITS.functionArguments, apply: Math.max },
  round: { minimum: 1, maximum: 1, apply: Math.round }, floor: { minimum: 1, maximum: 1, apply: Math.floor },
  ceil: { minimum: 1, maximum: 1, apply: Math.ceil }, sin: { minimum: 1, maximum: 1, apply: Math.sin },
  cos: { minimum: 1, maximum: 1, apply: Math.cos }, log: { minimum: 1, maximum: 1, apply: Math.log },
  exp: { minimum: 1, maximum: 1, apply: Math.exp }, pow: { minimum: 2, maximum: 2, apply: Math.pow }
});
const operators: Readonly<Record<string, { left: number; right: number }>> = Object.freeze({
  "+": { left: 10, right: 11 }, "-": { left: 10, right: 11 },
  "*": { left: 20, right: 21 }, "/": { left: 20, right: 21 }, "%": { left: 20, right: 21 },
  "^": { left: 30, right: 30 }
});

/** Bounded Pratt parser; identifiers are table lookups, never JavaScript or shell source. */
class Calculator {
  private readonly tokens: Token[] = [];
  private cursor = 0;
  private operations = 0;
  constructor(private readonly source: string, private readonly signal?: AbortSignal) {
    const number = /(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?/y;
    const name = /[A-Za-z]+/y;
    let index = 0;
    while (index < source.length) {
      stop(signal);
      const char = source[index]!;
      if (/\s/.test(char)) { index++; continue; }
      if (this.tokens.length >= UTILITY_LIMITS.tokens) throw new Error("Calculator token limit exceeded.");
      if ((char >= "0" && char <= "9") || char === ".") {
        number.lastIndex = index; const match = number.exec(source);
        if (!match) throw new Error(`Invalid calculator number at character ${index + 1}.`);
        this.tokens.push({ kind: "number", value: finite(Number(match[0]), "Calculator number") }); index = number.lastIndex;
      } else if (/[A-Za-z]/.test(char)) {
        name.lastIndex = index; const match = name.exec(source)!;
        this.tokens.push({ kind: "name", value: match[0].toLowerCase() }); index = name.lastIndex;
      } else if ("+-*/%^(),".includes(char)) { this.tokens.push({ kind: "symbol", value: char }); index++; }
      else throw new Error(`Unsupported calculator character at position ${index + 1}.`);
    }
    this.tokens.push({ kind: "end", value: "" });
  }
  private peek(): Token { return this.tokens[this.cursor]!; }
  private take(): Token { return this.tokens[this.cursor++]!; }
  private symbol(value: string): boolean { const token = this.peek(); return token.kind === "symbol" && token.value === value; }
  private consume(value: string): void {
    if (!this.symbol(value)) throw new Error(`Calculator expected '${value}'.`);
    this.take();
  }
  private result(value: number): number {
    stop(this.signal);
    if (++this.operations > UTILITY_LIMITS.operations) throw new Error("Calculator operation limit exceeded.");
    if (!Number.isFinite(value)) throw new Error("Calculator domain error or nonfinite intermediate result.");
    return Object.is(value, -0) ? 0 : value;
  }
  private parse(minimum = 0, depth = 0): number {
    stop(this.signal);
    if (depth > UTILITY_LIMITS.depth) throw new Error("Calculator nesting limit exceeded.");
    const token = this.take();
    let left: number;
    if (token.kind === "number") left = token.value;
    else if (token.kind === "symbol" && (token.value === "+" || token.value === "-")) {
      const value = this.parse(25, depth + 1); left = this.result(token.value === "-" ? -value : value);
    } else if (token.kind === "symbol" && token.value === "(") { left = this.parse(0, depth + 1); this.consume(")"); }
    else if (token.kind === "name") {
      if (token.value === "pi" || token.value === "e") left = token.value === "pi" ? Math.PI : Math.E;
      else {
        const definition = Object.prototype.hasOwnProperty.call(functions, token.value) ? functions[token.value] : undefined;
        if (!definition) throw new Error(`Unknown calculator function or constant '${token.value}'.`);
        this.consume("("); const values: number[] = [];
        if (!this.symbol(")")) while (true) {
          if (values.length >= definition.maximum) throw new Error(`Calculator '${token.value}' has too many arguments.`);
          values.push(this.parse(0, depth + 1));
          if (!this.symbol(",")) break;
          this.take();
        }
        this.consume(")");
        if (values.length < definition.minimum) throw new Error(`Calculator '${token.value}' has too few arguments.`);
        left = this.result(definition.apply(...values));
      }
    } else throw new Error("Calculator expected a number, constant, function or parenthesized expression.");
    while (true) {
      const next = this.peek();
      const binding = next.kind === "symbol" && Object.prototype.hasOwnProperty.call(operators, next.value) ? operators[next.value] : undefined;
      if (!binding || binding.left < minimum) break;
      this.take(); const right = this.parse(binding.right, depth + 1);
      if ((next.value === "/" || next.value === "%") && right === 0) throw new Error("Calculator division or remainder by zero.");
      const value = next.value === "+" ? left + right : next.value === "-" ? left - right : next.value === "*" ? left * right
        : next.value === "/" ? left / right : next.value === "%" ? left % right : left ** right;
      left = this.result(value);
    }
    return left;
  }
  evaluate(): number {
    const value = this.parse();
    if (this.peek().kind !== "end") throw new Error("Unexpected calculator token; implicit multiplication and executable code are not supported.");
    return finite(value, "Calculator result");
  }
}

function calculate(args: unknown, signal?: AbortSignal): UtilityCalculationResult {
  const row = object(args, ["expression"], ["expression"]), expression = text(row.expression, "Expression", UTILITY_LIMITS.expressionCharacters);
  return { format: "omni-utility-calculation", version: 1, expression, value: new Calculator(expression, signal).evaluate(),
    angleUnit: "radian", arithmetic: "IEEE-754-binary64" };
}
function convertUnits(args: unknown): UtilityUnitResult {
  const row = object(args, ["value", "from", "to"], ["value", "from", "to"]), value = finite(row.value, "Conversion value");
  const from = UTILITY_UNITS.find(unit => unit.code === row.from), to = UTILITY_UNITS.find(unit => unit.code === row.to);
  if (!from || !to) throw new Error("Unknown exact unit code; use utility.convert list. Unit codes are case sensitive.");
  if (from.category !== to.category) throw new Error("Unit conversion requires the same physical category.");
  let result: number;
  if (from.category === "temperature") {
    if (value < (from.code === "K" ? 0 : from.code === "degC" ? -273.15 : -459.67)) throw new Error("Absolute temperature cannot be below absolute zero.");
    result = from.code === to.code ? value : from.code === "degC" ? (to.code === "K" ? value + 273.15 : value * 9 / 5 + 32)
      : from.code === "degF" ? (to.code === "K" ? (value + 459.67) * 5 / 9 : (value - 32) * 5 / 9)
        : to.code === "degC" ? value - 273.15 : value * 9 / 5 - 459.67;
  } else result = value * (from.scale / to.scale);
  return { format: "omni-utility-conversion", version: 1, category: from.category,
    input: { value, unit: from.code }, value: finite(result, "Converted value"), unit: to.code };
}

/** Explicit offset and validated Gregorian components avoid Date.parse's silent date normalization. */
function instantMilliseconds(value: string): number {
  const match = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,3}))?(Z|[+-]\d{2}:\d{2})$/.exec(value);
  if (!match) throw new Error("Instant must be an ISO date-time with seconds and an explicit Z or ±HH:MM offset; ambiguous local times are not accepted.");
  const [year, month, day, hour, minute, second] = match.slice(1, 7).map(Number) as [number, number, number, number, number, number];
  const leap = year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0);
  const days = [31, leap ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
  if (month < 1 || month > 12 || day < 1 || day > days[month - 1]! || hour > 23 || minute > 59 || second > 59)
    throw new Error("Instant contains an invalid Gregorian date or clock time; leap seconds are not supported.");
  const suffix = match[8]!, offsetHours = suffix === "Z" ? 0 : Number(suffix.slice(1, 3)), offsetMinutes = suffix === "Z" ? 0 : Number(suffix.slice(4, 6));
  if (suffix === "-00:00") throw new Error("The unknown-local-offset spelling -00:00 is ambiguous; supply Z or a known explicit offset.");
  if (offsetHours > 23 || offsetMinutes > 59) throw new Error("Instant UTC offset is invalid.");
  const offset = (offsetHours * 60 + offsetMinutes) * (suffix.startsWith("-") ? -1 : 1);
  const local = new Date(0); local.setUTCFullYear(year, month - 1, day); local.setUTCHours(hour, minute, second, Number((match[7] ?? "").padEnd(3, "0")));
  return finite(local.getTime() - offset * 60000, "Instant");
}
function pad(value: number, width = 2): string { return String(value).padStart(width, "0"); }
function isoYear(value: number): string { return value >= 0 && value <= 9999 ? pad(value, 4) : `${value < 0 ? "-" : "+"}${pad(Math.abs(value), 6)}`; }
function convertTime(args: unknown): UtilityTimeResult {
  const row = object(args, ["instant", "timeZone"], ["instant", "timeZone"]), instant = text(row.instant, "Instant", 35);
  const zone = text(row.timeZone, "Time zone", 100);
  if (!/^[A-Za-z][A-Za-z0-9_+\/-]*$/.test(zone) || !(zone.includes("/") || zone === "UTC" || zone === "GMT"))
    throw new Error("Time zone must be an IANA zone such as America/Chicago, or UTC; ambiguous abbreviations are not accepted.");
  let formatter: Intl.DateTimeFormat;
  try { formatter = new Intl.DateTimeFormat("en-US-u-ca-gregory-nu-latn", {
    timeZone: zone, era: "short", year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit",
    fractionalSecondDigits: 3, hourCycle: "h23", weekday: "long"
  }); } catch { throw new Error("Unknown or unavailable IANA time zone."); }
  const epochMs = instantMilliseconds(instant), date = new Date(epochMs);
  const parts = Object.fromEntries(formatter.formatToParts(date).filter(part => part.type !== "literal").map(part => [part.type, part.value]));
  const year = parts.era === "BC" ? 1 - Number(parts.year) : Number(parts.year);
  const month = Number(parts.month), day = Number(parts.day), hour = Number(parts.hour), minute = Number(parts.minute), second = Number(parts.second), milliseconds = Number(parts.fractionalSecond);
  const local = new Date(0); local.setUTCFullYear(year, month - 1, day); local.setUTCHours(hour, minute, second, milliseconds);
  const utcOffsetSeconds = finite((local.getTime() - epochMs) / 1000, "Time zone offset"), absolute = Math.abs(utcOffsetSeconds);
  const offset = utcOffsetSeconds === 0 ? "Z" : `${utcOffsetSeconds < 0 ? "-" : "+"}${pad(Math.floor(absolute / 3600))}:${pad(Math.floor(absolute % 3600 / 60))}${absolute % 60 ? `:${pad(absolute % 60)}` : ""}`;
  return { format: "omni-utility-time", version: 1, sourceInstant: instant, epochMs, utc: date.toISOString(),
    timeZone: formatter.resolvedOptions().timeZone, weekday: parts.weekday!, utcOffsetSeconds,
    localIso: `${isoYear(year)}-${pad(month)}-${pad(day)}T${pad(hour)}:${pad(minute)}:${pad(second)}.${pad(milliseconds, 3)}${offset}` };
}
function duration(args: unknown): UtilityDurationResult {
  const row = object(args, ["milliseconds"], ["milliseconds"]), milliseconds = finite(row.milliseconds, "Duration milliseconds");
  if (!Number.isSafeInteger(milliseconds)) throw new Error("Duration must be a safe whole number of milliseconds.");
  let remaining = Math.abs(milliseconds);
  const days = Math.floor(remaining / 86400000); remaining %= 86400000;
  const hours = Math.floor(remaining / 3600000); remaining %= 3600000;
  const minutes = Math.floor(remaining / 60000); remaining %= 60000;
  const seconds = Math.floor(remaining / 1000), ms = remaining % 1000;
  const sign = milliseconds < 0 ? -1 : milliseconds > 0 ? 1 : 0;
  const secondsText = `${seconds}${ms ? `.${pad(ms, 3).replace(/0+$/, "")}` : ""}`;
  return { format: "omni-utility-duration", version: 1, milliseconds, sign, components: { days, hours, minutes, seconds, milliseconds: ms },
    isoDuration: `${sign < 0 ? "-" : ""}P${days ? `${days}D` : ""}T${hours ? `${hours}H` : ""}${minutes ? `${minutes}M` : ""}${secondsText}S` };
}

/** Pure offline actions; the normal tool executor owns permission and approval checks. */
export class UtilityService {
  async execute(toolId: string, action: string, args: unknown, signal?: AbortSignal): Promise<UtilityResult> {
    stop(signal); let result: UtilityResult;
    if (toolId === "utility.calculate" && action === "evaluate") result = calculate(args, signal);
    else if (toolId === "utility.convert" && action === "units") result = convertUnits(args);
    else if (toolId === "utility.convert" && action === "time") result = convertTime(args);
    else if (toolId === "utility.convert" && action === "duration") result = duration(args);
    else if (toolId === "utility.convert" && action === "list") {
      const row = object(args, ["category"], []);
      if (row.category !== undefined && !UTILITY_CATEGORIES.includes(row.category as UtilityCategory)) throw new Error("Unknown utility unit category.");
      result = { format: "omni-utility-units", version: 1, caseSensitive: true,
        units: UTILITY_UNITS.filter(unit => row.category === undefined || row.category === unit.category).map(({ code, name, category }) => ({ code, name, category })) };
    } else throw new Error("Unknown offline utility tool or action.");
    stop(signal); return result;
  }
}
