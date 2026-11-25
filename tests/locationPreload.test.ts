import { describe, expect, it, vi } from "vitest";
import { installLocationBridge } from "../src/preload/locationBridge";
import { IPC } from "../src/shared/ipc";
import type { LocationHostReply } from "../src/shared/location";

const id = "00000000-0000-4000-8000-000000000001";
const request = { requestId: id, options: { enableHighAccuracy: true, timeoutMs: 1000, maximumAgeMs: 0 } };
const position = { coords: { latitude: 12, longitude: 34, accuracy: 15, altitude: null, altitudeAccuracy: null, heading: null, speed: null }, timestamp: 1700000000000 } as GeolocationPosition;
function fixture(synchronous = false) {
  const listeners = new Map<string, (event: unknown, value: unknown) => void>();
  const replies: LocationHostReply[] = [];
  let success!: (value: GeolocationPosition) => void, failure!: (value: GeolocationPositionError) => void;
  const watchPosition = vi.fn((yes: typeof success, no: typeof failure, _options: PositionOptions) => {
    success = yes; failure = no; if (synchronous) success(position); return 52;
  });
  const clearWatch = vi.fn();
  const ipc = { on: (channel: string, listener: (event: unknown, value: unknown) => void) => listeners.set(channel, listener),
    removeListener: (channel: string) => listeners.delete(channel), send: (_channel: string, value: LocationHostReply) => replies.push(value) };
  const dispose = installLocationBridge(ipc, IPC.location, { watchPosition, clearWatch });
  return { watchPosition, clearWatch, replies, dispose, listeners,
    request: (value: unknown = request) => listeners.get(IPC.location.request)?.({}, value),
    cancel: () => listeners.get(IPC.location.cancel)?.({}, { requestId: id }),
    success: () => success(position), fail: (code: number) => failure({ code } as GeolocationPositionError) };
}

describe("isolated preload one-fix location adapter; synthetic coordinates only", () => {
  it("does nothing before a main request, forwards only declared options, and clears the first fix", () => {
    const f = fixture(); expect(f.watchPosition).not.toHaveBeenCalled(); f.request();
    expect(f.watchPosition.mock.calls[0]?.[2]).toEqual({ enableHighAccuracy: true, timeout: 1000, maximumAge: 0 });
    f.success(); f.success(); expect(f.replies).toEqual([{ requestId: id, ok: true, position }]);
    expect(f.clearWatch).toHaveBeenCalledExactlyOnceWith(52); f.dispose();
  });
  it("clears cancellation and ignores late callbacks", () => {
    const f = fixture(); f.request(); f.cancel(); f.success(); f.fail(2);
    expect(f.replies).toEqual([]); expect(f.clearWatch).toHaveBeenCalledExactlyOnceWith(52); f.dispose();
  });
  it.each([1, 2, 3])("returns honest provider failure code %s and stops the watch", code => {
    const f = fixture(); f.request(); f.fail(code); f.success();
    expect(f.replies).toHaveLength(1); expect(f.replies[0]).toMatchObject({ ok: false, error: {
      code: code === 1 ? "permission-denied" : code === 3 ? "timeout" : "position-unavailable"
    } }); expect(f.clearWatch).toHaveBeenCalledOnce(); f.dispose();
  });
  it("rejects malformed requests and duplicate starts", () => {
    const f = fixture(); f.request({ ...request, requestId: "untrusted" });
    f.request({ ...request, options: { ...request.options, timeoutMs: -1 } });
    f.request({ ...request, source: "GPS" }); expect(f.watchPosition).not.toHaveBeenCalled();
    f.request(); f.request(); expect(f.watchPosition).toHaveBeenCalledOnce(); f.dispose();
    expect(f.clearWatch).toHaveBeenCalledOnce(); expect(f.listeners.size).toBe(0);
  });
  it("also clears a synchronously completed watch once its id becomes available", () => {
    const f = fixture(true); f.request(); expect(f.replies).toHaveLength(1);
    expect(f.clearWatch).toHaveBeenCalledExactlyOnceWith(52); f.dispose();
  });
  it("reports unsupported without a navigator provider instead of an invented fix", () => {
    const callbacks = new Map<string, (event: unknown, value: unknown) => void>(), send = vi.fn();
    const dispose = installLocationBridge({ on: (key, fn) => callbacks.set(key, fn), removeListener: key => callbacks.delete(key), send }, IPC.location);
    callbacks.get(IPC.location.request)?.({}, request);
    expect(send).toHaveBeenCalledWith(IPC.location.reply, { requestId: id, ok: false, error: { code: "unsupported", message: expect.any(String) } }); dispose();
  });
});
