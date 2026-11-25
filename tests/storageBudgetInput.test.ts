import { expect, it } from "vitest";
import { bytesToStorageGbText, formatStorageGb, GB_BYTES,
  storageBudgetRange, storageGbTextToBytes } from "../src/renderer/src/storageBudgetInput";

it("parses positive decimal GB exactly through one-byte precision without GiB conversion or rounding", () => {
  expect(GB_BYTES).toBe(1_000_000_000);
  expect(storageGbTextToBytes("1")).toBe(1_000_000_000);
  expect(storageGbTextToBytes("1.5")).toBe(1_500_000_000);
  expect(storageGbTextToBytes(" 0.000000001 ")).toBe(1);
  expect(storageGbTextToBytes(".125")).toBe(125_000_000);
  expect(storageGbTextToBytes("001.000000001")).toBe(1_000_000_001);
  expect(storageGbTextToBytes("2.")).toBe(2_000_000_000);
  expect(storageGbTextToBytes("9007199.254740991")).toBe(Number.MAX_SAFE_INTEGER);
  for (const value of ["", " ", ".", "0", "0.000000000", "-1", "+1", "1e3", "1,000", "NaN", "Infinity",
    "1.0000000001", "9007199.254740992", "9".repeat(41)])
    expect(storageGbTextToBytes(value), value).toBeUndefined();
});

it("round-trips existing byte budgets without increasing them while keeping display labels short", () => {
  for (const bytes of [1, 999, 1_024, GB_BYTES, 1_073_741_824, 12_345_678_901, Number.MAX_SAFE_INTEGER]) {
    const text = bytesToStorageGbText(bytes);
    expect(storageGbTextToBytes(text)).toBe(bytes);
    expect(bytesToStorageGbText(String(bytes))).toBe(text);
  }
  expect(bytesToStorageGbText(1_073_741_824)).toBe("1.073741824");
  expect(bytesToStorageGbText(1_230_000_000)).toBe("1.23");
  expect(bytesToStorageGbText(0)).toBe("0");
  expect(formatStorageGb(1_234_567_890)).toBe(`${(1.23456789).toLocaleString(undefined, { maximumFractionDigits: 2 })} GB`);
  for (const value of [-1, 0.5, Number.NaN, Number.POSITIVE_INFINITY, Number.MAX_SAFE_INTEGER + 1, "1.5", "-1", "1e3", "9007199254740992"])
    expect(() => bytesToStorageGbText(value)).toThrow(RangeError);
});

it("maps all slider positions monotonically to the exact fractional-GB endpoint without inflating a saved cap", () => {
  const maximum = 12_345_678_901, range = storageBudgetRange(maximum, 2_048);
  expect(range).toMatchObject({ min: 0, max: 1000, step: 1, disabled: false,
    maximumBytes: maximum, requiredBytes: 2_048, fitsRequired: true });
  expect(range.bytesAt(0)).toBe(0);
  expect(range.bytesAt(range.max)).toBe(maximum);
  expect(storageGbTextToBytes(bytesToStorageGbText(range.bytesAt(range.max)))).toBe(maximum);
  let previous = -1;
  for (let position = 0; position <= range.max; position++) {
    const bytes = range.bytesAt(position);
    expect(bytes).toBeGreaterThan(previous); expect(bytes).toBeLessThanOrEqual(maximum);
    expect(range.positionForBytes(bytes)).toBe(position); previous = bytes;
  }
  for (const bytes of [1, 2_048, 1_073_741_824, maximum - 1]) {
    const position = range.positionForBytes(bytes)!;
    expect(range.bytesAt(position)).toBeLessThanOrEqual(bytes);
    if (position < range.max) expect(range.bytesAt(position + 1)).toBeGreaterThan(bytes);
  }
  expect(range.positionForBytes(maximum + 1)).toBeUndefined();
  for (const position of [-1, 0.5, 1001, Number.NaN]) expect(() => range.bytesAt(position)).toThrow(RangeError);
});

it("represents empty and tiny capacities explicitly without inventing a GB minimum or clamping required bytes", () => {
  const empty = storageBudgetRange(0, 1);
  expect(empty).toMatchObject({ min: 0, max: 0, step: 1, disabled: true, maximumBytes: 0, requiredBytes: 1, fitsRequired: false });
  expect(empty.bytesAt(0)).toBe(0); expect(empty.positionForBytes(0)).toBe(0);
  expect(empty.positionForBytes(1)).toBeUndefined();
  const tiny = storageBudgetRange("7", "8");
  expect(tiny).toMatchObject({ max: 7, disabled: false, requiredBytes: 8, fitsRequired: false });
  for (let position = 0; position <= 7; position++) {
    expect(tiny.bytesAt(position)).toBe(position); expect(tiny.positionForBytes(position)).toBe(position);
  }
  const largest = storageBudgetRange(Number.MAX_SAFE_INTEGER);
  expect(largest.bytesAt(largest.max)).toBe(Number.MAX_SAFE_INTEGER);
  expect(largest.positionForBytes(Number.MAX_SAFE_INTEGER)).toBe(largest.max);
  expect(() => storageBudgetRange(-1)).toThrow(RangeError);
});
