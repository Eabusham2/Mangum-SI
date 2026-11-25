import { describe, expect, it, vi } from "vitest";
import { applyInstanceVoiceSnapshot } from "../src/renderer/src/useInstanceVoice";
import type { LiveVoiceController } from "../src/renderer/src/liveVoiceController";
import type { InstanceVoiceSnapshot } from "../src/shared/voiceRouting";

describe("saved voice settings application boundary", () => {
  const snapshot = { preferences: { input: "native", output: "native", pace: 1.25, deliveryMode: "buffered" } } as InstanceVoiceSnapshot;
  it("refreshes pace/delivery while retaining the active call's actual input/output route", () => {
    const preferences = { schemaVersion: 1, neuralListening: false, neuralVoice: false, pace: 1, deliveryMode: "live" };
    const setPreferences = vi.fn(), controller = { getState: () => ({ enabled: true, preferences }), setPreferences } as unknown as LiveVoiceController;
    expect(applyInstanceVoiceSnapshot(controller, snapshot)).toBe(true);
    expect(setPreferences).toHaveBeenCalledExactlyOnceWith({ ...preferences, pace: 1.25, deliveryMode: "buffered" });
  });
  it("defers application while an utterance is active rather than changing it mid-output", () => {
    const setPreferences = vi.fn(), controller = { getState: () => ({ enabled: true, activeUtterance: { id: "existing" } }), setPreferences } as unknown as LiveVoiceController;
    expect(applyInstanceVoiceSnapshot(controller, snapshot)).toBe(false); expect(setPreferences).not.toHaveBeenCalled();
  });
});
