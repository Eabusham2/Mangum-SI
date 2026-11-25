import { describe, expect, it } from "vitest";
import Ajv from "ajv";
import { UtilityService } from "../src/main/utilityService";
import { declaredUtilityCapabilityPack } from "../src/main/utilityCapabilityPack";
import { UTILITY_ACTION_INPUT_SCHEMAS, UTILITY_LIMITS, UTILITY_UNITS, type UtilityCalculationResult,
  type UtilityDurationResult, type UtilityTimeResult, type UtilityUnitResult, type UtilityUnitListResult } from "../src/shared/utility";

const service = new UtilityService();
const calculate = async (expression: string): Promise<number> => (await service.execute("utility.calculate", "evaluate", { expression }) as UtilityCalculationResult).value;
const units = async (value: number, from: string, to: string): Promise<number> => (await service.execute("utility.convert", "units", { value, from, to }) as UtilityUnitResult).value;
const time = async (instant: string, timeZone: string): Promise<UtilityTimeResult> => await service.execute("utility.convert", "time", { instant, timeZone }) as UtilityTimeResult;

describe("bounded offline calculator", () => {
  it("respects arithmetic precedence, right-associative powers, and unary signs", async () => {
    expect(await calculate("(12 + 3) * 4 - 8 / 2 + 11 % 3")).toBe(58);
    expect(await calculate("2 ^ 3 ^ 2")).toBe(512);
    expect(await calculate("-2^2")).toBe(-4);
    expect(await calculate("(-2)^2")).toBe(4);
    expect(await calculate("2^-2")).toBe(0.25);
    expect(await calculate("10 - 3 - 2")).toBe(5);
    expect(await calculate("1e3 + .5 + 2E-2")).toBe(1000.52);
  });
  it("supports the bounded mathematical function table, constants and radians", async () => {
    expect(await calculate("sqrt(81) + abs(-4) + min(3, 2, 9) + max(3, 2, 9)")).toBe(24);
    expect(await calculate("round(1.5) + floor(1.9) + ceil(1.1)")).toBe(5);
    expect(await calculate("sin(PI / 2) + cos(0) + log(e) + exp(0) + pow(2, 3)")).toBeCloseTo(12);
    expect(await calculate("-5 % 3")).toBe(-2);
    expect(Object.is(await calculate("-0"), -0)).toBe(false);
  });
  it("rejects division by zero, invalid domains, nonfinite literals and nonfinite intermediates", async () => {
    for (const expression of ["1 / 0", "0 % 0", "sqrt(-1)", "log(0)", "pow(-2, .5)", "exp(1000)", "1e309", "1e308 * 10 - 1e308"])
      await expect(calculate(expression)).rejects.toThrow(/finite|domain|zero/);
  });
  it("does not accept JavaScript, prototype names, implicit multiplication or malformed syntax", async () => {
    for (const expression of ["process.exit()", "constructor(1)", "toString(2)", "__proto__", "globalThis", "[1]", "1;2", "1=2", "2(3)", "2pi", "1 2", "sqrt()", "pow(2)", "sin(1,2)", "min(1,)", "()", "(1+2", "1+", "", "   "])
      await expect(calculate(expression)).rejects.toThrow();
    expect(await calculate("7 + 1")).toBe(8);
  });
  it("bounds source length, tokens, recursive depth, operation count and function arity", async () => {
    for (const expression of ["1".repeat(UTILITY_LIMITS.expressionCharacters + 1), Array(300).fill("1").join("+"),
      "(".repeat(70) + "1" + ")".repeat(70), "-".repeat(70) + "1", Array(70).fill("1").join("^"),
      Array(257).fill("+1").join(""), `max(${Array(33).fill("1").join(",")})`])
      await expect(calculate(expression)).rejects.toThrow(/limit|arguments|characters/);
    // 452 tokens and only 63 nested levels: this specifically reaches the separate operation bound.
    await expect(calculate("+".repeat(63) + Array(195).fill("1").join("+"))).rejects.toThrow(/operation limit/);
    expect(await calculate(`max(${Array(32).fill("1").join(",")})`)).toBe(1);
  });
});

describe("offline units, zones and durations", () => {
  it("converts every physical category using explicit exact codes", async () => {
    expect(await units(1, "mi", "km")).toBeCloseTo(1.609344, 12);
    expect(await units(1, "lb", "g")).toBeCloseTo(453.59237, 10);
    expect(await units(1, "wk", "h")).toBe(168);
    expect(await units(1, "acre", "m2")).toBeCloseTo(4046.8564224, 8);
    expect(await units(1, "USgal", "L")).toBeCloseTo(3.785411784, 10);
    expect(await units(1, "impGal", "L")).toBeCloseTo(4.54609, 10);
    expect(await units(36, "km/h", "m/s")).toBe(10);
    expect(await units(1, "kn", "km/h")).toBeCloseTo(1.852, 12);
  });
  it("preserves temperature offsets and enforces absolute zero in all three scales", async () => {
    expect(await units(32, "degF", "degC")).toBe(0);
    expect(await units(-40, "degF", "degC")).toBe(-40);
    expect(await units(100, "degC", "degF")).toBe(212);
    expect(await units(0, "K", "degC")).toBe(-273.15);
    expect(await units(-459.67, "degF", "K")).toBe(0);
    for (const [value, unit] of [[-1, "K"], [-273.16, "degC"], [-459.68, "degF"]] as const)
      await expect(units(value, unit, unit)).rejects.toThrow(/absolute zero/);
  });
  it("distinguishes decimal and binary data, bytes and bits without guessed aliases", async () => {
    expect(await units(1, "MB", "B")).toBe(1_000_000);
    expect(await units(1, "MiB", "B")).toBe(1_048_576);
    expect(await units(1, "MB", "MiB")).toBe(1_000_000 / 1_048_576);
    expect(await units(8, "Mbit", "MB")).toBe(1);
    for (const from of ["KB", "mb", "gal", "ton", "years"])
      await expect(units(1, from, "B")).rejects.toThrow(/code/);
  });
  it("returns independent discoverable unit metadata and rejects incompatible dimensions and overflow", async () => {
    const all = await service.execute("utility.convert", "list", {}) as UtilityUnitListResult;
    expect(all.units).toHaveLength(UTILITY_UNITS.length);
    expect(new Set(all.units.map(unit => unit.code)).size).toBe(all.units.length);
    const data = await service.execute("utility.convert", "list", { category: "data" }) as UtilityUnitListResult;
    expect(data.units.every(unit => unit.category === "data")).toBe(true);
    data.units[0]!.code = "modified";
    expect((await service.execute("utility.convert", "list", { category: "data" }) as UtilityUnitListResult).units[0]!.code).toBe("bit");
    await expect(units(1, "m", "kg")).rejects.toThrow(/category/);
    await expect(units(Number.MAX_VALUE, "km", "nm")).rejects.toThrow(/finite/);
    await expect(service.execute("utility.convert", "list", { category: "currency" })).rejects.toThrow(/category/);
  });
  it("converts the same instant across spring-forward and fall-back without ambiguous local input", async () => {
    expect(await time("2026-03-08T07:59:59Z", "America/Chicago")).toMatchObject({
      localIso: "2026-03-08T01:59:59.000-06:00", utcOffsetSeconds: -21600 });
    expect(await time("2026-03-08T08:00:00Z", "America/Chicago")).toMatchObject({
      localIso: "2026-03-08T03:00:00.000-05:00", utcOffsetSeconds: -18000 });
    expect((await time("2026-11-01T06:30:00Z", "America/Chicago")).localIso).toBe("2026-11-01T01:30:00.000-05:00");
    expect((await time("2026-11-01T07:30:00Z", "America/Chicago")).localIso).toBe("2026-11-01T01:30:00.000-06:00");
  });
  it("handles date boundaries, fractional seconds, quarter-hour zones and years 0 through 99 correctly", async () => {
    const result = await time("2026-10-25T23:30:00.125-05:00", "Asia/Kathmandu");
    expect(result.utc).toBe("2026-10-26T04:30:00.125Z");
    expect(result.localIso).toBe("2026-10-26T10:15:00.125+05:45");
    expect(result.weekday).toBe("Monday");
    expect((await time("0099-02-28T01:02:03.4Z", "UTC")).localIso).toBe("0099-02-28T01:02:03.400Z");
    expect((await time("0000-02-29T01:02:03Z", "UTC")).localIso).toBe("0000-02-29T01:02:03.000Z");
  });
  it("rejects impossible dates, implicit time zones, leap seconds and ambiguous zone abbreviations", async () => {
    for (const instant of ["2026-02-29T01:00:00Z", "2024-02-30T01:00:00Z", "2026-11-01T01:30:00", "2026-01-01", "2026-01-01T24:00:00Z",
      "2026-01-01T00:00:60Z", "2026-01-01T00:00:00+24:00", "2026-01-01T00:00:00+01:60", "2026-01-01T00:00:00.1234Z", "2026-01-01T00:00:00-00:00"])
      await expect(time(instant, "UTC")).rejects.toThrow();
    for (const zone of ["CST", "+05:00", "Not/AZone", " America/Chicago "])
      await expect(time("2026-01-01T00:00:00Z", zone)).rejects.toThrow(/zone/);
  });
  it("decomposes signed safe durations exactly without calendar-month or year assumptions", async () => {
    const result = await service.execute("utility.convert", "duration", { milliseconds: -90_061_001 }) as UtilityDurationResult;
    expect(result).toMatchObject({ sign: -1, components: { days: 1, hours: 1, minutes: 1, seconds: 1, milliseconds: 1 }, isoDuration: "-P1DT1H1M1.001S" });
    expect(await service.execute("utility.convert", "duration", { milliseconds: 0 })).toMatchObject({ sign: 0, isoDuration: "PT0S" });
    const maximum = await service.execute("utility.convert", "duration", { milliseconds: Number.MAX_SAFE_INTEGER }) as UtilityDurationResult;
    const c = maximum.components;
    expect(c.days * 86_400_000 + c.hours * 3_600_000 + c.minutes * 60_000 + c.seconds * 1000 + c.milliseconds).toBe(Number.MAX_SAFE_INTEGER);
    for (const milliseconds of [0.5, Number.MAX_SAFE_INTEGER + 1, Infinity, NaN])
      await expect(service.execute("utility.convert", "duration", { milliseconds })).rejects.toThrow();
  });
});

describe("offline utility boundary and declared learning contract", () => {
  it("rejects undeclared fields, required-field omissions, wrong types and unknown actions", async () => {
    for (const [tool, action, args] of [
      ["utility.calculate", "evaluate", { expression: "1", source: "file" }], ["utility.calculate", "evaluate", {}],
      ["utility.calculate", "evaluate", { expression: 1 }], ["utility.convert", "units", { value: "1", from: "m", to: "km" }],
      ["utility.convert", "units", { value: Infinity, from: "m", to: "km" }], ["utility.convert", "time", { instant: "2026-01-01T00:00:00Z", timeZone: "UTC", locale: "en" }],
      ["utility.convert", "duration", []], ["utility.convert", "list", { files: true }], ["utility.calculate", "shell", {}], ["utility.other", "evaluate", {}]
    ] as const) await expect(service.execute(tool, action, args)).rejects.toThrow();
    const controller = new AbortController(); controller.abort(new Error("Stop utility work"));
    await expect(service.execute("utility.calculate", "evaluate", { expression: "1+1" }, controller.signal)).rejects.toThrow("Stop utility work");
  });
  it("keeps schemas closed, all declared examples valid and every action covered", async () => {
    const pack = declaredUtilityCapabilityPack(), ajv = new Ajv();
    expect(pack.executedHostActions).toBe(false); expect(pack.sha256).toBe(declaredUtilityCapabilityPack().sha256);
    for (const [toolId, actions] of Object.entries(UTILITY_ACTION_INPUT_SCHEMAS)) for (const [action, schema] of Object.entries(actions)) {
      expect(schema.additionalProperties).toBe(false);
      const validate = ajv.compile(schema), records = pack.records.filter(row => row.toolId === toolId && row.action === action);
      expect(records.length).toBeGreaterThan(0);
      for (const record of records) {
        expect(validate(record.arguments), JSON.stringify(validate.errors)).toBe(true);
        await expect(service.execute(toolId, action, record.arguments)).resolves.toBeDefined();
      }
      const good = records[0]!.arguments;
      expect(validate({ ...good, unrecognized: true })).toBe(false);
    }
  });
});
