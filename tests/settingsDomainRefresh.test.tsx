import { describe, expect, it } from "vitest";
import { settingsDomainMatches } from "../src/renderer/src/useSettingsDomainRefresh";
import type { AppSettingsDomainChange } from "../src/shared/appSettings";

describe("settings metadata invalidation scope", () => {
  const event = (changes: Partial<AppSettingsDomainChange> = {}): AppSettingsDomainChange => ({ scope: "brain", brainId: "brain-one", operation: "voice.update", sequence: 1, ...changes });
  it("matches only committed operation domains and the intended brain", () => {
    expect(settingsDomainMatches(event(), "brain-one", ["voice.update"])).toBe(true);
    expect(settingsDomainMatches(event(), "brain-two", ["voice.update"])).toBe(false);
    expect(settingsDomainMatches(event(), "brain-one", ["process-memory.update"])).toBe(false);
    expect(settingsDomainMatches(event({ operation: "brain.configure" }), "*", ["brain."])).toBe(true);
    expect(settingsDomainMatches(event({ scope: "installation", brainId: undefined, operation: "tool-preferences.update" }), "brain-two", ["tool-preferences.update"])).toBe(true);
    expect(settingsDomainMatches(event({ sequence: Number.NaN }), "brain-one", ["voice.update"])).toBe(false);
    expect(settingsDomainMatches(event({ scope: "brain", brainId: undefined }), undefined, ["voice.update"])).toBe(false);
  });
});
