import { describe, expect, it, vi } from "vitest";
import { LocationService } from "../src/main/locationService";
import { LocationHostBridge, type LocationHostAdapter } from "../src/main/locationHostBridge";
import { checkedLocationPosition, normalizeLocationOptions, type LocationHostRequest } from "../src/shared/location";

const position = { coords: { latitude: 41.88, longitude: -87.63, accuracy: 35, altitude: 182.4,
  altitudeAccuracy: 12, heading: 78, speed: 2.5 }, timestamp: 1_792_900_000_000 };
const nextTurn = async (): Promise<void> => { for (let i = 0; i < 12; i++) await Promise.resolve(); };
function fixture() {
  const targetFrame = {}, requests: LocationHostRequest[] = [], sendCancel = vi.fn();
  const host = new LocationHostBridge({ renderer: () => ({ id: 17, mainFrame: targetFrame, isDestroyed: () => false,
    sendRequest: request => { requests.push(request); }, sendCancel }) });
  const authorize = vi.fn(async () => undefined), requireCurrent = vi.fn(async () => undefined);
  const service = new LocationService({ host, authorize, now: () => position.timestamp + 100 });
  return { service, host, requests, authorize, requireCurrent, sendCancel,
    answer(value: unknown = position) { host.acceptReply({ senderId: 17, senderFrame: targetFrame }, { requestId: requests[0]!.requestId, ok: true, position: value }); } };
}

describe("permissioned system.location service without acquiring real location", () => {
  it("keeps capability discovery coordinate-free and rechecks current tool authority", async () => {
    const f = fixture();
    expect(await f.service.execute("brain-1", "capabilities", {}, new AbortController().signal, f.requireCurrent)).toMatchObject({
      format: "omni-location-capabilities", oneShot: true, coordinateSystem: "WGS84", gpsSourceVerified: false });
    expect(f.authorize).toHaveBeenCalledTimes(2); expect(f.requireCurrent).toHaveBeenCalledTimes(2); expect(f.requests).toHaveLength(0);
  });
  it("returns the measured WGS84 fix and accuracy, not an invented GPS or IP source", async () => {
    const f = fixture(), pending = f.service.execute("brain-1", "current", { enableHighAccuracy: true, timeoutMs: 2500, maximumAgeMs: 1000 },
      new AbortController().signal, f.requireCurrent);
    await nextTurn();
    expect(f.requests[0]?.options).toEqual({ enableHighAccuracy: true, timeoutMs: 2500, maximumAgeMs: 1000 });
    f.answer();
    await expect(pending).resolves.toEqual({ format: "omni-location", version: 1, source: "device-geolocation", coordinateSystem: "WGS84",
      ...position, receivedAt: new Date(position.timestamp + 100).toISOString(), highAccuracyRequested: true, gpsSourceVerified: false });
    expect(f.authorize).toHaveBeenCalledTimes(3); expect(f.requireCurrent).toHaveBeenCalledTimes(3);
    expect(f.sendCancel).toHaveBeenCalledOnce();
  });
  it("never starts a host request without both current permission and exact Ask authority", async () => {
    for (const deny of ["permission", "ask"] as const) {
      const f = fixture();
      (deny === "permission" ? f.authorize : f.requireCurrent).mockRejectedValueOnce(new Error("Missing exact authority"));
      await expect(f.service.execute("brain-1", "current", {}, new AbortController().signal, f.requireCurrent)).rejects.toThrow("Missing exact authority");
      expect(f.requests).toHaveLength(0); expect(f.host.hasPendingAccess(17)).toBe(false);
    }
  });
  it("does not return a fix after stable tool authority is revoked during the read", async () => {
    const f = fixture(), pending = f.service.execute("brain-1", "current", {}, new AbortController().signal, f.requireCurrent);
    await nextTurn(); f.requireCurrent.mockRejectedValueOnce(new Error("Grant revision changed")); f.answer();
    await expect(pending).rejects.toThrow("Grant revision changed"); expect(f.requests).toHaveLength(1);
  });
  it("actively clears pending device work on permission change, brain unload, and shutdown", async () => {
    for (const mode of ["permission", "unload", "shutdown"] as const) {
      const f = fixture(), pending = f.service.execute("brain-1", "current", {}, new AbortController().signal, f.requireCurrent);
      await nextTurn(); const rejected = expect(pending).rejects.toThrow();
      if (mode === "permission") f.service.permissionChanged("brain-1");
      else if (mode === "unload") f.service.forget("brain-1");
      else await f.service.shutdown();
      await rejected; expect(f.host.hasPendingAccess(17)).toBe(false); expect(f.sendCancel).toHaveBeenCalledOnce();
    }
  });
  it("does not cancel another brain's one-shot request", async () => {
    const f = fixture(), pending = f.service.execute("brain-1", "current", {}, new AbortController().signal, f.requireCurrent);
    await nextTurn(); f.service.permissionChanged("brain-2"); f.service.forget("brain-2");
    expect(f.host.hasPendingAccess(17)).toBe(true); f.answer(); await expect(pending).resolves.toMatchObject(position);
  });
  it("forwards external cancellation and prevents a pre-cancelled request from dispatching", async () => {
    const f = fixture(), controller = new AbortController();
    const pending = f.service.execute("brain-1", "current", {}, controller.signal, f.requireCurrent); await nextTurn();
    const rejected = expect(pending).rejects.toThrow("Stop now"); controller.abort(new Error("Stop now")); await rejected;
    await expect(f.service.execute("brain-1", "current", {}, controller.signal, f.requireCurrent)).rejects.toThrow("Stop now");
    expect(f.requests).toHaveLength(1); expect(f.host.hasPendingAccess(17)).toBe(false);
  });
  it("rejects undeclared actions and arguments, invalid bounds, and invalid provider data before accepting a fix", async () => {
    const f = fixture();
    for (const [action, args] of [["watch", {}], ["capabilities", { latitude: 5 }], ["current", { source: "GPS" }],
      ["current", { enableHighAccuracy: "true" }], ["current", { timeoutMs: 0 }], ["current", { timeoutMs: 60_001 }],
      ["current", { maximumAgeMs: Infinity }], ["current", { maximumAgeMs: -1 }]] as const)
      await expect(f.service.execute("brain-1", action, args, new AbortController().signal, f.requireCurrent)).rejects.toThrow();
    expect(f.requests).toHaveLength(0);
    expect(normalizeLocationOptions({})).toEqual({ enableHighAccuracy: false, timeoutMs: 15_000, maximumAgeMs: 0 });
    for (const coords of [{ ...position.coords, longitude: -181 }, { ...position.coords, accuracy: -1 },
      { ...position.coords, latitude: NaN }, { ...position.coords, speed: -1 }, { ...position.coords, heading: 360 }])
      expect(() => checkedLocationPosition({ ...position, coords })).toThrow();
    expect(() => checkedLocationPosition({ ...position, timestamp: "today" })).toThrow();
  });
  it("revalidates even an injected host result instead of trusting its coordinates or arbitrary payload", async () => {
    const host = { capabilities: vi.fn(), current: vi.fn(async () => ({ ...position, coords: { ...position.coords, accuracy: Infinity } })) } as LocationHostAdapter;
    const service = new LocationService({ host, authorize: async () => undefined });
    await expect(service.execute("brain-1", "current", {}, new AbortController().signal)).rejects.toThrow("accuracy");
    expect(host.current).toHaveBeenCalledOnce();
  });
});
