/** Closed, offline host-tool contracts. None of these actions observes the device or a provider. */
export const UTILITY_CATEGORIES = ["length", "mass", "temperature", "time", "area", "volume", "speed", "data"] as const;
export type UtilityCategory = typeof UTILITY_CATEGORIES[number];
export const UTILITY_LIMITS = Object.freeze({ expressionCharacters: 4096, tokens: 512, depth: 64, operations: 256, functionArguments: 32 });

export interface UtilityUnitDefinition { code: string; name: string; category: UtilityCategory; scale: number }
/** Multipliers to each category's base unit; temperatures use the explicit affine rules in the service. */
export const UTILITY_UNITS: readonly UtilityUnitDefinition[] = Object.freeze(([
  { code: "m", name: "metre", category: "length", scale: 1 },
  { code: "km", name: "kilometre", category: "length", scale: 1000 },
  { code: "cm", name: "centimetre", category: "length", scale: 0.01 },
  { code: "mm", name: "millimetre", category: "length", scale: 0.001 },
  { code: "um", name: "micrometre", category: "length", scale: 1e-6 },
  { code: "nm", name: "nanometre", category: "length", scale: 1e-9 },
  { code: "in", name: "international inch", category: "length", scale: 0.0254 },
  { code: "ft", name: "international foot", category: "length", scale: 0.3048 },
  { code: "yd", name: "international yard", category: "length", scale: 0.9144 },
  { code: "mi", name: "international mile", category: "length", scale: 1609.344 },
  { code: "nmi", name: "nautical mile", category: "length", scale: 1852 },
  { code: "kg", name: "kilogram", category: "mass", scale: 1 },
  { code: "g", name: "gram", category: "mass", scale: 0.001 },
  { code: "mg", name: "milligram", category: "mass", scale: 1e-6 },
  { code: "ug", name: "microgram", category: "mass", scale: 1e-9 },
  { code: "t", name: "metric tonne", category: "mass", scale: 1000 },
  { code: "lb", name: "international avoirdupois pound", category: "mass", scale: 0.45359237 },
  { code: "oz", name: "avoirdupois ounce", category: "mass", scale: 0.45359237 / 16 },
  { code: "st", name: "stone (14 pounds)", category: "mass", scale: 0.45359237 * 14 },
  { code: "K", name: "kelvin", category: "temperature", scale: 1 },
  { code: "degC", name: "degree Celsius", category: "temperature", scale: 1 },
  { code: "degF", name: "degree Fahrenheit", category: "temperature", scale: 5 / 9 },
  { code: "ns", name: "nanosecond", category: "time", scale: 1e-9 },
  { code: "us", name: "microsecond", category: "time", scale: 1e-6 },
  { code: "ms", name: "millisecond", category: "time", scale: 0.001 },
  { code: "s", name: "second", category: "time", scale: 1 },
  { code: "min", name: "minute", category: "time", scale: 60 },
  { code: "h", name: "hour", category: "time", scale: 3600 },
  { code: "d", name: "day (24 hours)", category: "time", scale: 86400 },
  { code: "wk", name: "week (7 fixed days)", category: "time", scale: 604800 },
  { code: "m2", name: "square metre", category: "area", scale: 1 },
  { code: "km2", name: "square kilometre", category: "area", scale: 1e6 },
  { code: "cm2", name: "square centimetre", category: "area", scale: 1e-4 },
  { code: "mm2", name: "square millimetre", category: "area", scale: 1e-6 },
  { code: "ha", name: "hectare", category: "area", scale: 10000 },
  { code: "acre", name: "international acre", category: "area", scale: 4046.8564224 },
  { code: "in2", name: "square international inch", category: "area", scale: 0.0254 ** 2 },
  { code: "ft2", name: "square international foot", category: "area", scale: 0.3048 ** 2 },
  { code: "mi2", name: "square international mile", category: "area", scale: 1609.344 ** 2 },
  { code: "L", name: "litre", category: "volume", scale: 0.001 },
  { code: "mL", name: "millilitre", category: "volume", scale: 1e-6 },
  { code: "m3", name: "cubic metre", category: "volume", scale: 1 },
  { code: "cm3", name: "cubic centimetre", category: "volume", scale: 1e-6 },
  { code: "USgal", name: "US liquid gallon", category: "volume", scale: 0.003785411784 },
  { code: "USqt", name: "US liquid quart", category: "volume", scale: 0.003785411784 / 4 },
  { code: "USpt", name: "US liquid pint", category: "volume", scale: 0.003785411784 / 8 },
  { code: "USflOz", name: "US fluid ounce", category: "volume", scale: 0.003785411784 / 128 },
  { code: "impGal", name: "imperial gallon", category: "volume", scale: 0.00454609 },
  { code: "m/s", name: "metre per second", category: "speed", scale: 1 },
  { code: "km/h", name: "kilometre per hour", category: "speed", scale: 1 / 3.6 },
  { code: "mph", name: "mile per hour", category: "speed", scale: 1609.344 / 3600 },
  { code: "kn", name: "knot", category: "speed", scale: 1852 / 3600 },
  { code: "ft/s", name: "foot per second", category: "speed", scale: 0.3048 },
  { code: "bit", name: "bit", category: "data", scale: 1 / 8 },
  { code: "B", name: "byte (8 bits)", category: "data", scale: 1 },
  { code: "kbit", name: "kilobit (decimal)", category: "data", scale: 1e3 / 8 },
  { code: "Mbit", name: "megabit (decimal)", category: "data", scale: 1e6 / 8 },
  { code: "Gbit", name: "gigabit (decimal)", category: "data", scale: 1e9 / 8 },
  { code: "Tbit", name: "terabit (decimal)", category: "data", scale: 1e12 / 8 },
  { code: "kB", name: "kilobyte (decimal)", category: "data", scale: 1e3 },
  { code: "MB", name: "megabyte (decimal)", category: "data", scale: 1e6 },
  { code: "GB", name: "gigabyte (decimal)", category: "data", scale: 1e9 },
  { code: "TB", name: "terabyte (decimal)", category: "data", scale: 1e12 },
  { code: "PB", name: "petabyte (decimal)", category: "data", scale: 1e15 },
  { code: "KiB", name: "kibibyte (binary)", category: "data", scale: 2 ** 10 },
  { code: "MiB", name: "mebibyte (binary)", category: "data", scale: 2 ** 20 },
  { code: "GiB", name: "gibibyte (binary)", category: "data", scale: 2 ** 30 },
  { code: "TiB", name: "tebibyte (binary)", category: "data", scale: 2 ** 40 },
  { code: "PiB", name: "pebibyte (binary)", category: "data", scale: 2 ** 50 }
] satisfies UtilityUnitDefinition[]).map(unit => Object.freeze(unit)));

type UtilityScalarSchema = { type: string; minimum?: number; maximum?: number; minLength?: number; maxLength?: number }
  & ({ enum: string[] } | { enum?: undefined });
export interface UtilityInputSchema extends Record<string, unknown> {
  type: "object"; additionalProperties: false; properties: Record<string, UtilityScalarSchema>; required: string[];
}
export const UTILITY_ACTION_INPUT_SCHEMAS: Record<string, Record<string, UtilityInputSchema>> = {
  "utility.calculate": {
    evaluate: { type: "object", additionalProperties: false, properties: {
      expression: { type: "string", minLength: 1, maxLength: UTILITY_LIMITS.expressionCharacters }
    }, required: ["expression"] }
  },
  "utility.convert": {
    units: { type: "object", additionalProperties: false, properties: {
      value: { type: "number" }, from: { type: "string", enum: UTILITY_UNITS.map(unit => unit.code) },
      to: { type: "string", enum: UTILITY_UNITS.map(unit => unit.code) }
    }, required: ["value", "from", "to"] },
    time: { type: "object", additionalProperties: false, properties: {
      instant: { type: "string", minLength: 20, maxLength: 35 }, timeZone: { type: "string", minLength: 1, maxLength: 100 }
    }, required: ["instant", "timeZone"] },
    duration: { type: "object", additionalProperties: false, properties: {
      milliseconds: { type: "integer", minimum: -Number.MAX_SAFE_INTEGER, maximum: Number.MAX_SAFE_INTEGER }
    }, required: ["milliseconds"] },
    list: { type: "object", additionalProperties: false, properties: {
      category: { type: "string", enum: [...UTILITY_CATEGORIES] }
    }, required: [] }
  }
};

export interface UtilityCalculationResult {
  format: "omni-utility-calculation"; version: 1; expression: string; value: number; angleUnit: "radian"; arithmetic: "IEEE-754-binary64";
}
export interface UtilityUnitResult {
  format: "omni-utility-conversion"; version: 1; category: UtilityCategory; input: { value: number; unit: string }; value: number; unit: string;
}
export interface UtilityUnitListResult {
  format: "omni-utility-units"; version: 1; caseSensitive: true;
  units: Array<{ code: string; name: string; category: UtilityCategory }>;
}
export interface UtilityTimeResult {
  format: "omni-utility-time"; version: 1; sourceInstant: string; utc: string; epochMs: number; timeZone: string;
  localIso: string; utcOffsetSeconds: number; weekday: string;
}
export interface UtilityDurationResult {
  format: "omni-utility-duration"; version: 1; milliseconds: number; sign: -1 | 0 | 1;
  components: { days: number; hours: number; minutes: number; seconds: number; milliseconds: number };
  isoDuration: string;
}
export type UtilityResult = UtilityCalculationResult | UtilityUnitResult | UtilityUnitListResult | UtilityTimeResult | UtilityDurationResult;
