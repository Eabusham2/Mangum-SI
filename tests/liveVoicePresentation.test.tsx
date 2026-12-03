import { describe, expect, it } from "vitest";
import type { LiveVoiceState } from "../src/shared/liveVoice";
import { liveVoiceStatusCopy } from "../src/renderer/src/liveVoicePresentation";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { NativeAudioInputSummary } from "../src/renderer/src/NativeAudioInputSummary";
import {
  DEFAULT_LIVE_VOICE_PREFERENCES,
  LIVE_VOICE_STORAGE_KEY,
  loadLiveVoicePreferences,
  parseLiveVoicePreferences,
  saveLiveVoicePreferences,
  type LiveVoiceStorage
} from "../src/renderer/src/liveVoicePreferences";

const base = {
  schemaVersion: 1,
  enabled: true,
  phase: "listening",
  capabilities: {
    microphoneCapture: true,
    speechRecognition: true,
    speechSynthesis: true,
    fullDuplex: true,
    bargeIn: true,
    neuralListening: false,
    neuralVoice: false
  },
  preferences: {
    schemaVersion: 1,
    deliveryMode: "live",
    pace: "normal",
    neuralListening: false,
    neuralVoice: false
  },
  capture: "active",
  recognition: "listening",
  synthesis: "idle",
  interimTranscript: "",
  speechBackpressure: {
    queuedChunks: 0,
    pendingCharacters: 0,
    skippedCharacters: 0,
    maxQueuedChunks: 3
  },
  hiddenBehavioralPrompt: false
} as const satisfies LiveVoiceState;

describe("live voice presentation", () => {
  it("uses Ponder as the single recurrent-computation label", () => {
    expect(liveVoiceStatusCopy({ ...base, phase: "pondering" })).toMatchObject({
      title: "Pondering the utterance"
    });
  });

  it("makes duplex barge-in explicit while speaking", () => {
    expect(liveVoiceStatusCopy({ ...base, phase: "speaking", synthesis: "speaking" })).toEqual({
      title: "Speaking the brain reply",
      detail: "The microphone remains live; speaking now immediately barges in.",
      tone: "active"
    });
  });

  it("labels native waveform production and unverified quality without claiming TTS", () => {
    const own = { ...base, preferences: { ...base.preferences, neuralVoice: true },
      capabilities: { ...base.capabilities, neuralVoice: true, neuralVoiceQuality: "needs-speech-training" as const } };
    expect(liveVoiceStatusCopy({ ...own, phase: "rendering-audio", synthesis: "preparing" })).toMatchObject({
      title: "Producing the brain's waveform", detail: expect.stringContaining("Needs speech training")
    });
    expect(liveVoiceStatusCopy({ ...own, phase: "speaking", synthesis: "speaking" })).toMatchObject({
      title: "Playing the brain's waveform", detail: expect.stringContaining("may not match the words")
    });
    expect(liveVoiceStatusCopy({ ...own, phase: "speaking", synthesis: "speaking",
      capabilities: { ...own.capabilities, neuralVoiceQuality: "unverified" } }).detail).toContain("Speech quality not verified");
  });

  it("does not promise voice-triggered barge-in for buffered delivery", () => {
    const copy = liveVoiceStatusCopy({
      ...base,
      phase: "speaking",
      synthesis: "speaking",
      preferences: { ...base.preferences, deliveryMode: "buffered" }
    });
    expect(copy.detail).toBe(
      "Buffered delivery is speaking the complete reply. Use Stop to cancel it."
    );
    expect(copy.detail).not.toContain("speaking now immediately barges in");
  });

  it("shows the real unsupported reason instead of implying transcription", () => {
    expect(
      liveVoiceStatusCopy({
        ...base,
        enabled: false,
        phase: "unavailable",
        capture: "idle",
        recognition: "unavailable",
        error: {
          code: "recognition-unavailable",
          message: "No platform recognizer; no transcript is fabricated.",
          recoverable: false
        }
      })
    ).toEqual({
      title: "Live voice unavailable",
      detail: "No platform recognizer; no transcript is fabricated.",
      tone: "warning"
    });
  });
});

describe("native microphone input summary", () => {
  it("shows only real source/coverage fields, not an invented transcript or model prompt", () => {
    const html = renderToStaticMarkup(<NativeAudioInputSummary input={{ kind: "native-audio", inputSha256: "a".repeat(64), attachmentId: "audio",
      sourceBrainId: "brain", sourceTurnId: "turn", utteranceId: "utterance", sequence: 1, capturedAt: "2026-10-11T12:00:00Z",
      mimeType: "audio/wav", assemblyId: "assembly", sourceBytes: 3184, sourceSha256: "b".repeat(64), decodedWindows: 2,
      modelSamples: 8000, modelSampleRate: 16000, wholeInputTraversed: true, nativeSensory: true, transcriptUsed: false }} />);
    expect(html).toContain("Voice message"); expect(html).toContain("without a platform transcript");
    expect(html).toContain("3,184"); expect(html).toContain("bbbbbbbb");
    expect(html).not.toContain("relativePath"); expect(html).not.toContain("permissionRevision");
  });
});

class MemoryStorage implements LiveVoiceStorage {
  values = new Map<string, string>();
  getItem(key: string): string | null {
    return this.values.get(key) ?? null;
  }
  setItem(key: string, value: string): void {
    this.values.set(key, value);
  }
}

describe("live voice presentation preferences", () => {
  it("defaults safely for absent, corrupt, or unknown schemas", () => {
    const storage = new MemoryStorage();
    expect(loadLiveVoicePreferences(storage)).toEqual(DEFAULT_LIVE_VOICE_PREFERENCES);
    storage.values.set(LIVE_VOICE_STORAGE_KEY, "not json");
    expect(loadLiveVoicePreferences(storage)).toEqual(DEFAULT_LIVE_VOICE_PREFERENCES);
    expect(
      parseLiveVoicePreferences({ schemaVersion: 99, deliveryMode: "buffered", pace: "slow" })
    ).toEqual(DEFAULT_LIVE_VOICE_PREFERENCES);
  });

  it("persists typed delivery and pace without brain or behavior fields", () => {
    const storage = new MemoryStorage();
    saveLiveVoicePreferences(storage, {
      schemaVersion: 1,
      deliveryMode: "buffered",
      pace: "fast",
      neuralListening: false,
      neuralVoice: true
    });
    expect(loadLiveVoicePreferences(storage)).toEqual({
      schemaVersion: 1,
      deliveryMode: "buffered",
      pace: "fast",
      neuralListening: false,
      neuralVoice: true
    });
    expect(storage.values.get(LIVE_VOICE_STORAGE_KEY)).not.toMatch(
      /prompt|behavior|personality|brainId/
    );
  });

  it("repairs invalid individual choices", () => {
    expect(
      parseLiveVoicePreferences({
        schemaVersion: 1,
        deliveryMode: "instant",
        pace: "maximum"
      })
    ).toEqual(DEFAULT_LIVE_VOICE_PREFERENCES);
  });
});
