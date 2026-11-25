import { describe, expect, it } from "vitest";
import { checkedDictationPreferences, checkedDictationShortcut, formatDictationShortcut, matchesDictationShortcut } from "../src/shared/dictation";
import { checkedAppSettingsSeed, sameAppSettings, type AppSettingsSeed } from "../src/shared/appSettings";
import { DEFAULT_APPEARANCE } from "../src/renderer/src/appearance";
import { DEFAULT_APPEARANCE_WORKSPACE } from "../src/renderer/src/appearanceWorkspace";

const shortcut = { code: "Space", ctrl: true, alt: false, shift: false, meta: false };
describe("focused hold-dictation preferences", () => {
  it("accepts an unassigned preference and canonical physical modifier chords", () => {
    expect(checkedDictationPreferences({ shortcut: null })).toEqual({ shortcut: null });
    expect(checkedDictationShortcut(shortcut)).toEqual(shortcut);
    expect(checkedDictationShortcut({ ...shortcut, code: "KeyD", ctrl: false, meta: true, shift: true })).toEqual({ ...shortcut, code: "KeyD", ctrl: false, meta: true, shift: true });
  });
  it.each(["Enter", "Escape", "Tab", "Backspace", "Delete", "ControlLeft", "Unidentified", "D"])("rejects unsafe/nonphysical code %s", code => {
    expect(() => checkedDictationShortcut({ ...shortcut, code })).toThrow();
  });
  it("rejects plain typing, Shift-only typing, missing flags, unknown fields and reserved OS chords", () => {
    for (const value of [
      { ...shortcut, ctrl: false }, { ...shortcut, ctrl: false, shift: true }, { code: "Space", ctrl: true },
      { ...shortcut, global: true }, { ...shortcut, code: "KeyQ" }, { ...shortcut, code: "KeyW" }, { ...shortcut, code: "KeyR" },
      { ...shortcut, code: "F4", ctrl: false, alt: true }, { ...shortcut, ctrl: false, meta: true }
    ]) expect(() => checkedDictationShortcut(value)).toThrow();
    expect(() => checkedDictationPreferences({})).toThrow();
    expect(() => checkedDictationPreferences({ shortcut: null, enabled: true })).toThrow();
  });
  it("matches the physical code and exact modifier state, not key labels or extra modifiers", () => {
    const event = { code: "Space", ctrlKey: true, altKey: false, shiftKey: false, metaKey: false };
    expect(matchesDictationShortcut(event, shortcut)).toBe(true);
    expect(matchesDictationShortcut({ ...event, shiftKey: true }, shortcut)).toBe(false);
    expect(matchesDictationShortcut({ ...event, code: "KeyD" }, shortcut)).toBe(false);
    expect(matchesDictationShortcut(event, null)).toBe(false);
  });
  it("formats portable and macOS labels without persisting a platform-dependent key name", () => {
    expect(formatDictationShortcut(shortcut)).toBe("Ctrl + Space");
    expect(formatDictationShortcut({ ...shortcut, ctrl: false, meta: true, shift: true, code: "KeyD" }, "darwin")).toBe("⇧⌘D");
    expect(formatDictationShortcut(null)).toBe("Not assigned");
  });
  it("accepts legacy omissions and treats an absent preference as unassigned without changing appearance", () => {
    const seed: AppSettingsSeed = { appearance: { ...DEFAULT_APPEARANCE, mode: "dark", palette: "graphite" },
      workspace: { ...DEFAULT_APPEARANCE_WORKSPACE, arrangement: "focus", profiles: [] } };
    expect(checkedAppSettingsSeed(seed)).toEqual(seed);
    expect(sameAppSettings(seed, { ...seed, dictation: { shortcut: null } })).toBe(true);
    expect(sameAppSettings(seed, { ...seed, dictation: { shortcut } })).toBe(false);
  });
});
