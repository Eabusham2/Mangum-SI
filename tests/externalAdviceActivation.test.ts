import { describe, expect, it, vi } from "vitest";
import { configureBrainAdviceActivation } from "../src/main/externalAdviceActivation";
import type { ExternalAdviceChannel, ExternalAdviceConfigureInput, ExternalAdviceSettings } from "../src/shared/externalAdvice";

const configuration = { enabled: true, provider: "openai" as const, model: "shared-model", maxOutputTokens: 256,
  context: { includeTask: false, includeActivity: false, maxCharacters: 0 } };
const input: ExternalAdviceConfigureInput = { expectedRevision: 2, channel: "assistant", configuration };
function fixture() {
  let enabled = true, revision = 1;
  const observed: boolean[] = [];
  const snapshot = (): ExternalAdviceSettings => ({ format: "omni-external-advice-settings", version: 1,
    brainId: "one", revision: 3, updatedAt: "2026-11-15T00:00:00Z", assistant: configuration,
    reviewer: { ...configuration, enabled: false }, deviceAuthority: { assistant: enabled, reviewer: false },
    deviceAuthorityRequired: true, credentialsStoredInBrain: false });
  const ports = {
    ensureOwner: vi.fn(async () => undefined),
    authority: { set: vi.fn(async (brainId: string, channel: ExternalAdviceChannel, value: boolean) => {
      enabled = value; return { brainId, channel, enabled, revision: ++revision, ownerEpoch: "owner" };
    }) },
    advice: { suspend: vi.fn(async () => undefined), configureBrainActivation: vi.fn(async () => snapshot()),
      settings: vi.fn(async () => snapshot()), notifySettingsChanged: vi.fn(() => { observed.push(enabled); }) },
    configurationChanged: vi.fn()
  };
  return { ports, observed, getEnabled: () => enabled };
}

describe("brain advice activation publication", () => {
  it("publishes after the awaited final grant rather than the revoked intermediate state", async () => {
    const f = fixture(); let release!: () => void;
    const finalGrant = new Promise<void>(resolve => { release = resolve; });
    const set = f.ports.authority.set.getMockImplementation()!;
    f.ports.authority.set.mockImplementation(async (owner, channel, enabled) => {
      if (enabled) await finalGrant;
      return set(owner, channel, enabled);
    });
    const pending = configureBrainAdviceActivation("one", input, f.ports);
    await vi.waitFor(() => expect(f.ports.authority.set).toHaveBeenCalledTimes(2));
    expect(f.getEnabled()).toBe(false); expect(f.observed).toEqual([]);
    release(); expect(await pending).toMatchObject({ deviceAuthority: { assistant: true } });
    expect(f.observed).toEqual([true]); expect(f.ports.configurationChanged).toHaveBeenCalledTimes(2);
  });
  it("publishes the revoked state if validation/save fails, without reminting consent", async () => {
    const f = fixture(); f.ports.advice.configureBrainActivation.mockRejectedValueOnce(new Error("settings changed"));
    await expect(configureBrainAdviceActivation("one", input, f.ports)).rejects.toThrow("settings changed");
    expect(f.ports.authority.set).toHaveBeenCalledExactlyOnceWith("one", "assistant", false);
    expect(f.getEnabled()).toBe(false); expect(f.observed).toEqual([false]);
    expect(f.ports.advice.settings).not.toHaveBeenCalled();
  });
  it("publishes revocation if the final consent write fails after a successful save", async () => {
    const f = fixture(); const set = f.ports.authority.set.getMockImplementation()!;
    f.ports.authority.set.mockImplementation(async (owner, channel, enabled) => {
      if (enabled) throw new Error("grant write failed");
      return set(owner, channel, enabled);
    });
    await expect(configureBrainAdviceActivation("one", input, f.ports)).rejects.toThrow("grant write failed");
    expect(f.ports.advice.configureBrainActivation).toHaveBeenCalledTimes(1);
    expect(f.getEnabled()).toBe(false); expect(f.observed).toEqual([false]);
  });
  it("still refreshes other windows after suspension fails in the revoked transition", async () => {
    const f = fixture(); f.ports.advice.suspend.mockRejectedValueOnce(new Error("retirement failed"));
    await expect(configureBrainAdviceActivation("one", input, f.ports)).rejects.toThrow("retirement failed");
    expect(f.ports.advice.configureBrainActivation).not.toHaveBeenCalled(); expect(f.observed).toEqual([false]);
  });
  it("does not announce a change or touch authority for an invalid owner", async () => {
    const f = fixture(); f.ports.ensureOwner.mockRejectedValueOnce(new Error("missing brain"));
    await expect(configureBrainAdviceActivation("missing", input, f.ports)).rejects.toThrow("missing brain");
    expect(f.ports.authority.set).not.toHaveBeenCalled(); expect(f.observed).toEqual([]);
  });
});
