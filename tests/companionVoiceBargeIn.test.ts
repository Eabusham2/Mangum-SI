import { describe, expect, it, vi } from "vitest";
import { createAcousticBargeIn } from "../src/main/browserCompanion/voiceBargeIn.js";

function fixture(echoCancellation: boolean | string = true) {
  let level = 0, now = 0;
  const callbacks = new Set<() => void>();
  const track = { enabled: true, readyState: "live", getSettings: () => ({ echoCancellation }), stop: vi.fn() };
  const close = vi.fn(async () => {}), notify = vi.fn(), getUserMedia = vi.fn(async () => ({ getTracks: () => [track], getAudioTracks: () => [track] }));
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  class AudioContext {
    state = "running";
    destination = {};
    close = close;
    createMediaStreamSource = node;
    createGain = () => ({ ...node(), gain: { value: 1 } });
    createAnalyser = () => ({ ...node(), fftSize: 1024, getFloatTimeDomainData(samples: Float32Array) {
      for (let index = 0; index < samples.length; ++index) samples[index] = index % 2 ? level : -level;
    } });
  }
  const env = { getUserMedia, AudioContext, now: () => now, startTimer: (run: () => void) => { callbacks.add(run); return () => callbacks.delete(run); } };
  const advance = (value: number, windows: number) => {
    level = value;
    for (let i = 0; i < windows; i++) { now += 32; for (const run of [...callbacks]) run(); }
  };
  return { env, advance, track, close, notify, callbacks };
}

describe("foreground echo-cancelled voice interruption", () => {
  it("ignores silence and single loud frames, then disables mic before the sustained interrupt callback", async () => {
    const f = fixture();
    const probe = createAcousticBargeIn(f.env, () => f.notify(f.track.enabled));
    expect(await probe.prepare()).toBe(true);
    expect(f.track.enabled).toBe(false);
    expect(f.env.getUserMedia).toHaveBeenCalledWith({ audio: { echoCancellation: { exact: true }, noiseSuppression: true, autoGainControl: false }, video: false });
    expect(probe.arm()).toBe(true);
    expect(f.track.enabled).toBe(true);
    f.advance(0.01, 14);
    f.advance(0.18, 2);
    f.advance(0, 2);
    expect(f.notify).not.toHaveBeenCalled();
    f.advance(0.18, 8);
    expect(f.notify.mock.calls).toEqual([[false]]);
    expect(f.callbacks.size).toBe(0);
    f.advance(0.18, 10);
    expect(f.notify).toHaveBeenCalledTimes(1);
    probe.close();
    expect(f.track.stop).toHaveBeenCalledTimes(1);
    expect(f.close).toHaveBeenCalledTimes(1);
  });

  it("waits for fresh silence before rearming after rejected playback echo", async () => {
    const f = fixture();
    const probe = createAcousticBargeIn(f.env, f.notify);
    expect(await probe.prepare()).toBe(true);
    expect(probe.arm(true)).toBe(true);
    f.advance(0.24, 20);
    expect(f.notify).toHaveBeenCalledTimes(1);
    expect(probe.arm(true, true)).toBe(true);
    f.advance(0.24, 20);
    expect(f.notify).toHaveBeenCalledTimes(1);
    expect(probe.liveAudioTrack()).toBe(f.track);
    f.advance(0, 4);
    f.advance(0.24, 10);
    expect(f.notify).toHaveBeenCalledTimes(2);
    probe.close();
  });

  it("does not enable duplex monitoring if echo cancellation is missing or fails", async () => {
    for (const missing of [false, "remote-only"]) {
      const f = fixture(missing);
      const probe = createAcousticBargeIn(f.env, f.notify);
      expect(await probe.prepare()).toBe(false);
      expect(probe.arm()).toBe(false);
      expect(f.track.stop).toHaveBeenCalledTimes(1);
      expect(f.notify).not.toHaveBeenCalled();
    }
  });

  it("keeps the qualified track through speech and retires it if echo control is lost", async () => {
    const f = fixture(), unavailable = vi.fn();
    const probe = createAcousticBargeIn(f.env, f.notify, unavailable);
    expect(await probe.prepare()).toBe(true);
    expect(probe.arm(true)).toBe(true);
    f.advance(0.18, 20);
    expect(f.notify).toHaveBeenCalledTimes(1);
    expect(probe.liveAudioTrack()).toBe(f.track);
    f.track.getSettings = () => ({ echoCancellation: false });
    f.advance(0.18, 2);
    expect(probe.liveAudioTrack()).toBeUndefined();
    expect(unavailable).toHaveBeenCalledOnce();
    expect(f.track.enabled).toBe(false);
    probe.close();
  });

  it("closes a microphone permission result that arrives after Stop", async () => {
    const f = fixture();
    let unlock!: () => void;
    const allowed = new Promise<void>(resolve => { unlock = resolve; });
    const probe = createAcousticBargeIn({ ...f.env, getUserMedia: async () => { await allowed; return f.env.getUserMedia(); } }, f.notify);
    const opening = probe.prepare();
    probe.close(); unlock();
    expect(await opening).toBe(false);
    expect(f.track.stop).toHaveBeenCalledTimes(1);
    expect(f.notify).not.toHaveBeenCalled();
  });

  it("releases the granted track if its reported echo capability cannot be read", async () => {
    const f = fixture();
    f.track.getSettings = () => { throw new Error("The opened audio route disappeared."); };
    const probe = createAcousticBargeIn(f.env, f.notify);
    expect(await probe.prepare()).toBe(false);
    expect(f.track.stop).toHaveBeenCalledTimes(1);
    expect(probe.arm()).toBe(false);
  });
});
