import { afterEach, describe, expect, it, vi } from "vitest";
import { LocationHostBridge, type LocationRendererTarget } from "../src/main/locationHostBridge";
import { LOCATION_HOST_MAX_PENDING, type LocationHostRequest } from "../src/shared/location";

const options = { enableHighAccuracy: false, timeoutMs: 15_000, maximumAgeMs: 0 };
const position = { coords: { latitude: 41.88, longitude: -87.63, accuracy: 35, altitude: null, heading: null, speed: null }, timestamp: 1_792_900_000_000 };
const nextTurn = async (): Promise<void> => { await Promise.resolve(); await Promise.resolve(); };
function fixture() {
  const requests: LocationHostRequest[] = [], mainFrame = {}, sendCancel = vi.fn();
  let available = true, destroyed = false, activeFrame = mainFrame;
  const target = (): LocationRendererTarget | undefined => available ? { id: 41, mainFrame: activeFrame,
    isDestroyed: () => destroyed, sendRequest: request => { requests.push(request); }, sendCancel } : undefined;
  const bridge = new LocationHostBridge({ renderer: target });
  return { bridge, requests, mainFrame, sendCancel, sender: { senderId: 41, senderFrame: mainFrame },
    available(value: boolean) { available = value; }, destroyed(value: boolean) { destroyed = value; },
    navigate() { activeFrame = {}; } };
}
afterEach(() => { vi.useRealTimers(); });

describe("one-fix location host ownership without a device provider", () => {
  it("reports provider uncertainty without acquiring a fix or exposing provider configuration", async () => {
    const f = fixture();
    expect(await f.bridge.capabilities()).toMatchObject({ implemented: true, oneShot: true, continuousTracking: false,
      deviceProviderAvailability: "unknown", gpsSourceVerified: false, coordinateSystem: "WGS84" });
    expect((await f.bridge.capabilities()).detail).toContain("GOOGLE_API_KEY");
    expect(f.requests).toEqual([]); expect(f.bridge.hasPendingAccess(41)).toBe(false);
    f.available(false); expect((await f.bridge.capabilities()).implemented).toBe(false);
  });
  it("never grants geolocation or sends a request before the authority callback finishes", async () => {
    const f = fixture(), controller = new AbortController(); let release!: () => void;
    const authority = new Promise<void>(resolve => { release = resolve; });
    const pending = f.bridge.current(options, { signal: controller.signal, beforeDispatch: () => authority });
    await nextTurn(); expect(f.requests).toHaveLength(0); expect(f.bridge.hasPendingAccess(41)).toBe(false);
    release(); await nextTurn();
    expect(f.requests).toHaveLength(1); expect(f.bridge.hasPendingAccess(41, f.mainFrame)).toBe(true);
    expect(f.bridge.hasPendingAccess(41, {})).toBe(false); expect(f.bridge.hasPendingAccess(42)).toBe(false);
    const request = f.requests[0]!;
    expect(request.requestId).toMatch(/^[0-9a-f-]{36}$/);
    expect(f.bridge.acceptReply(f.sender, { requestId: request.requestId, ok: true, position })).toBe(true);
    await expect(pending).resolves.toEqual(position); expect(f.bridge.hasPendingAccess(41)).toBe(false);
    expect(f.sendCancel).toHaveBeenCalledExactlyOnceWith({ requestId: request.requestId });
  });
  it("rejects a guessed ID, another renderer, and a child frame without consuming the real response", async () => {
    const f = fixture(), pending = f.bridge.current(options, { signal: new AbortController().signal }); await nextTurn();
    const requestId = f.requests[0]!.requestId;
    expect(f.bridge.acceptReply(f.sender, { requestId: "guessed", ok: true, position })).toBe(false);
    expect(f.bridge.acceptReply({ ...f.sender, senderId: 42 }, { requestId, ok: true, position })).toBe(false);
    expect(f.bridge.acceptReply({ ...f.sender, senderFrame: {} }, { requestId, ok: true, position })).toBe(false);
    expect(f.bridge.hasPendingAccess(41)).toBe(true);
    f.bridge.acceptReply(f.sender, { requestId, ok: true, position }); await expect(pending).resolves.toEqual(position);
    expect(f.bridge.acceptReply(f.sender, { requestId, ok: true, position })).toBe(false);
  });
  it("preserves real provider denial and never returns coordinates or starts a fallback", async () => {
    const f = fixture(), pending = f.bridge.current(options, { signal: new AbortController().signal }); await nextTurn();
    f.bridge.acceptReply(f.sender, { requestId: f.requests[0]!.requestId, ok: false,
      error: { code: "permission-denied", message: "OS Location Services denied this request." } });
    await expect(pending).rejects.toMatchObject({ code: "permission-denied", message: "OS Location Services denied this request." });
    expect(f.requests).toHaveLength(1); expect(f.bridge.hasPendingAccess(41)).toBe(false);
  });
  it("fails malformed provider coordinates closed and clears the one-fix watch", async () => {
    const f = fixture(), pending = f.bridge.current(options, { signal: new AbortController().signal }); await nextTurn();
    f.bridge.acceptReply(f.sender, { requestId: f.requests[0]!.requestId, ok: true,
      position: { ...position, coords: { ...position.coords, latitude: 91 } } });
    await expect(pending).rejects.toMatchObject({ code: "invalid-response" }); expect(f.sendCancel).toHaveBeenCalledOnce();
    expect(f.bridge.hasPendingAccess(41)).toBe(false);
  });
  it("bounds a silent renderer and ignores a late successful reply", async () => {
    vi.useFakeTimers(); const f = fixture();
    const pending = f.bridge.current({ ...options, timeoutMs: 25 }, { signal: new AbortController().signal });
    const rejected = expect(pending).rejects.toMatchObject({ code: "timeout" }); await nextTurn();
    const requestId = f.requests[0]!.requestId; await vi.advanceTimersByTimeAsync(25); await rejected;
    expect(f.sendCancel).toHaveBeenCalledExactlyOnceWith({ requestId }); expect(f.bridge.hasPendingAccess(41)).toBe(false);
    expect(f.bridge.acceptReply(f.sender, { requestId, ok: true, position })).toBe(false);
  });
  it("cancels the exact owned watch on abort, navigation, and app shutdown", async () => {
    for (const mode of ["abort", "navigation", "shutdown"] as const) {
      const f = fixture(), controller = new AbortController();
      const pending = f.bridge.current(options, { signal: controller.signal }); await nextTurn();
      const requestId = f.requests[0]!.requestId;
      const rejected = expect(pending).rejects.toThrow();
      if (mode === "abort") controller.abort(new Error("Stopped by user"));
      else if (mode === "navigation") { f.navigate(); expect(f.bridge.hasPendingAccess(41)).toBe(false); f.bridge.cancelForRenderer(41); }
      else f.bridge.shutdown();
      await rejected; expect(f.sendCancel).toHaveBeenCalledExactlyOnceWith({ requestId });
      expect(f.bridge.acceptReply(f.sender, { requestId, ok: true, position })).toBe(false);
      expect(f.bridge.hasPendingAccess(41)).toBe(false);
    }
  });
  it("does not dispatch after approval was revoked during its asynchronous check", async () => {
    const f = fixture(), controller = new AbortController(); let release!: () => void;
    const authority = new Promise<void>(resolve => { release = resolve; });
    const pending = f.bridge.current(options, { signal: controller.signal, beforeDispatch: () => authority });
    controller.abort(new Error("Permission changed")); release();
    await expect(pending).rejects.toThrow("Permission changed"); expect(f.requests).toHaveLength(0);
    expect(f.bridge.hasPendingAccess(41)).toBe(false);
  });
  it("isolates concurrent request IDs, limits pending work, and cleans every watch", async () => {
    const f = fixture();
    const requests = Array.from({ length: LOCATION_HOST_MAX_PENDING }, () => f.bridge.current(options, { signal: new AbortController().signal }));
    await nextTurn(); expect(new Set(f.requests.map(item => item.requestId)).size).toBe(LOCATION_HOST_MAX_PENDING);
    await expect(f.bridge.current(options, { signal: new AbortController().signal })).rejects.toThrow("Too many");
    const completed = Promise.allSettled(requests);
    const second = f.requests[1]!;
    f.bridge.acceptReply(f.sender, { requestId: second.requestId, ok: true, position: { ...position, timestamp: position.timestamp + 1 } });
    f.bridge.shutdown(); const results = await completed;
    expect(results.filter(result => result.status === "fulfilled")).toEqual([{ status: "fulfilled", value: { ...position, timestamp: position.timestamp + 1 } }]);
    expect(f.sendCancel).toHaveBeenCalledTimes(LOCATION_HOST_MAX_PENDING); expect(f.bridge.hasPendingAccess(41)).toBe(false);
    await expect(f.bridge.current(options, { signal: new AbortController().signal })).rejects.toMatchObject({ code: "host-unavailable" });
  });
  it("fails unavailable/destroyed renderers without device dispatch", async () => {
    const f = fixture(); f.destroyed(true);
    await expect(f.bridge.current(options, { signal: new AbortController().signal })).rejects.toMatchObject({ code: "host-unavailable" });
    expect(f.requests).toHaveLength(0);
  });
});
