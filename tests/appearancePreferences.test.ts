import { describe, expect, it } from "vitest";
import {
  APPEARANCE_STORAGE_KEY,
  APPEARANCE_PACKS,
  DEFAULT_APPEARANCE,
  activeAppearancePack,
  defaultAppearanceForPlatform,
  loadAppearancePreferences,
  parseAppearancePreferences,
  preferencesForPack,
  resolveColorScheme,
  saveAppearancePreferences,
  type StorageLike
} from "../src/renderer/src/appearance";

class MemoryStorage implements StorageLike {
  readonly values = new Map<string, string>();

  getItem(key: string): string | null {
    return this.values.get(key) ?? null;
  }

  setItem(key: string, value: string): void {
    this.values.set(key, value);
  }
}

describe("versioned appearance preferences", () => {
  it("defaults safely when storage is missing, corrupt, or from another schema", () => {
    const storage = new MemoryStorage();
    expect(loadAppearancePreferences(storage)).toEqual(DEFAULT_APPEARANCE);

    storage.values.set(APPEARANCE_STORAGE_KEY, "not-json");
    expect(loadAppearancePreferences(storage)).toEqual(DEFAULT_APPEARANCE);

    expect(
      parseAppearancePreferences({
        schemaVersion: 0,
        mode: "dark",
        palette: "spectrum",
        layout: "expressive"
      })
    ).toEqual(DEFAULT_APPEARANCE);
  });

  it("uses Liquid Glass only for fresh Apple installs and never replaces a saved choice", () => {
    expect(defaultAppearanceForPlatform("MacIntel")).toEqual({
      ...DEFAULT_APPEARANCE,
      palette: "aqua",
      layout: "glass"
    });
    expect(defaultAppearanceForPlatform("darwin arm64").layout).toBe("glass");
    expect(defaultAppearanceForPlatform("iPhone").layout).toBe("glass");
    expect(defaultAppearanceForPlatform("Win32")).toEqual(DEFAULT_APPEARANCE);
    expect(defaultAppearanceForPlatform("Linux x86_64")).toEqual(DEFAULT_APPEARANCE);

    const freshApple = new MemoryStorage();
    expect(loadAppearancePreferences(freshApple, "MacIntel").layout).toBe("glass");
    const savedStandard = { ...DEFAULT_APPEARANCE, mode: "system" as const };
    saveAppearancePreferences(freshApple, savedStandard);
    expect(loadAppearancePreferences(freshApple, "MacIntel")).toEqual(savedStandard);
  });

  it("persists a validated v1 document and repairs invalid individual choices", () => {
    const storage = new MemoryStorage();
    const chosen = {
      schemaVersion: 1 as const,
      mode: "dark" as const,
      palette: "aqua" as const,
      layout: "glass" as const
    };
    saveAppearancePreferences(storage, chosen);
    expect(loadAppearancePreferences(storage)).toEqual(chosen);

    expect(
      parseAppearancePreferences({
        schemaVersion: 1,
        mode: "sepia",
        palette: "aqua",
        layout: "floating"
      })
    ).toEqual({ ...DEFAULT_APPEARANCE, palette: "aqua" });
  });

  it("tracks the OS in auto mode and pins explicit light or dark mode", () => {
    expect(resolveColorScheme("system", true)).toBe("dark");
    expect(resolveColorScheme("system", false)).toBe("light");
    expect(resolveColorScheme("light", true)).toBe("light");
    expect(resolveColorScheme("dark", false)).toBe("dark");
  });

  it("keeps mode independent while packs and individual palette/layout choices change", () => {
    const dark = { ...DEFAULT_APPEARANCE, mode: "dark" as const };
    const colorful = preferencesForPack(dark, "colorful");
    expect(colorful).toEqual({
      schemaVersion: 1,
      mode: "dark",
      palette: "spectrum",
      layout: "expressive"
    });
    expect(activeAppearancePack(colorful)).toBe("colorful");
    expect(activeAppearancePack({ ...colorful, layout: "classic" })).toBe("custom");
  });

  it("applies every advertised pack as its complete palette and layout pair", () => {
    for (const pack of APPEARANCE_PACKS) {
      const applied = preferencesForPack(
        { ...DEFAULT_APPEARANCE, mode: "light" },
        pack.id
      );
      expect(applied.mode).toBe("light");
      expect(applied.palette).toBe(pack.palette);
      expect(applied.layout).toBe(pack.layout);
      expect(activeAppearancePack(applied)).toBe(pack.id);
    }
  });
});
