import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import { requireCatalogMemoryHeadroom } from "../src/main/catalogMemoryAdmission";

describe("catalog allocation admission", () => {
  it("retires prior-session runtime caps before the first saved-catalog read", () => {
    const source = readFileSync(new URL("../src/main/index.ts", import.meta.url), "utf8");
    const bootstrap = source.slice(source.indexOf("async function bootstrap()"));
    const retire = bootstrap.indexOf("registry.beginRuntimeSession()");
    expect(retire).toBeGreaterThan(bootstrap.indexOf("const registry = sharedResources"));
    expect(retire).toBeLessThan(bootstrap.indexOf("await repository.initialize()"));
    expect(bootstrap.match(/registry\.beginRuntimeSession\(\)/g)).toHaveLength(1);
  });
  const reading = { residentBytes: 300, selectedCeilingBytes: 500, freeBytes: 2000, heapAvailableBytes: 2000 };
  it("honors the current selected app-family ceiling without rounding it upwards", () => {
    expect(() => requireCatalogMemoryHeadroom(200, reading)).not.toThrow();
    expect(() => requireCatalogMemoryHeadroom(201, reading)).toThrow(/paused/);
    expect(() => requireCatalogMemoryHeadroom(100, { ...reading, selectedCeilingBytes: 350 })).toThrow(/paused/);
  });
  it("uses measured physical and heap headroom when no instance has a ceiling", () => {
    const unloaded = { ...reading, selectedCeilingBytes: null };
    expect(() => requireCatalogMemoryHeadroom(1000, unloaded)).not.toThrow();
    expect(() => requireCatalogMemoryHeadroom(1000, { ...unloaded, freeBytes: 900 })).toThrow(/paused/);
    expect(() => requireCatalogMemoryHeadroom(1000, { ...unloaded, heapAvailableBytes: 900 })).toThrow(/paused/);
  });
  it("fails closed on unavailable or invalid resource measurements", () => {
    for (const patch of [{ freeBytes: NaN }, { heapAvailableBytes: -1 }, { selectedCeilingBytes: NaN }, { residentBytes: Infinity }]) {
      expect(() => requireCatalogMemoryHeadroom(1, { ...reading, ...patch })).toThrow(/unavailable/);
    }
  });
});
