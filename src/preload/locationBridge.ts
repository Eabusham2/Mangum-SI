import { normalizeLocationOptions, LOCATION_HOST_MAX_PENDING, type LocationHostRequest, type LocationHostReply } from "../shared/location";

interface LocationBridgeIpc {
  on(channel: string, listener: (event: unknown, value: unknown) => void): unknown;
  removeListener(channel: string, listener: (event: unknown, value: unknown) => void): unknown;
  send(channel: string, value: LocationHostReply): void;
}
interface LocationWatch {
  watchPosition(success: (position: GeolocationPosition) => void, failure: (error: GeolocationPositionError) => void, options: PositionOptions): number;
  clearWatch(id: number): void;
}

/** Not exposed through contextBridge: only a main-process approved request can start a watch. */
export function installLocationBridge(ipc: LocationBridgeIpc, channels: { request: string; reply: string; cancel: string }, geolocation?: LocationWatch): () => void {
  const pending = new Map<string, { stop(): void }>();
  const request = (_event: unknown, value: unknown): void => {
    if (!value || typeof value !== "object" || Array.isArray(value)) return;
    const row = value as LocationHostRequest;
    if (Object.keys(row).some(key => !["requestId", "options"].includes(key)) ||
      typeof row.requestId !== "string" || !/^[a-f0-9-]{36}$/.test(row.requestId) || pending.has(row.requestId)) return;
    let options: LocationHostRequest["options"];
    try { options = normalizeLocationOptions(row.options); } catch { return; }
    const fail = (code: "unsupported" | "position-unavailable" | "permission-denied" | "timeout", message: string): void =>
      ipc.send(channels.reply, { requestId: row.requestId, ok: false, error: { code, message } });
    if (!geolocation) { fail("unsupported", "This app renderer has no device geolocation provider."); return; }
    if (pending.size >= LOCATION_HOST_MAX_PENDING) { fail("position-unavailable", "The device location request queue is full."); return; }
    let active = true, watch: number | undefined;
    const stop = (): void => {
      if (!active) return; active = false; pending.delete(row.requestId);
      if (watch !== undefined) geolocation.clearWatch(watch);
    };
    pending.set(row.requestId, { stop });
    try {
      watch = geolocation.watchPosition(position => {
        if (!active) return; stop();
        const c = position.coords;
        ipc.send(channels.reply, { requestId: row.requestId, ok: true, position: {
          timestamp: position.timestamp,
          coords: { latitude: c.latitude, longitude: c.longitude, accuracy: c.accuracy,
            altitude: c.altitude, altitudeAccuracy: c.altitudeAccuracy, heading: c.heading, speed: c.speed }
        } });
      }, error => {
        if (!active) return; stop();
        const code = error.code === 1 ? "permission-denied" : error.code === 3 ? "timeout" : "position-unavailable";
        fail(code, code === "permission-denied" ? "Device location permission was denied. Check the app permission and OS location settings."
          : code === "timeout" ? "Device location timed out; no position was inferred."
          : "Device location is unavailable. Check OS location services and provider configuration (some Electron providers require GOOGLE_API_KEY).");
      }, { enableHighAccuracy: options.enableHighAccuracy, timeout: options.timeoutMs, maximumAge: options.maximumAgeMs });
      // Also handle a provider/test double that completes synchronously before returning its watch id.
      if (!active) geolocation.clearWatch(watch);
    } catch { stop(); fail("position-unavailable", "The device location provider could not start."); }
  };
  const cancel = (_event: unknown, value: unknown): void => {
    if (value && typeof value === "object" && "requestId" in value && typeof value.requestId === "string") pending.get(value.requestId)?.stop();
  };
  ipc.on(channels.request, request); ipc.on(channels.cancel, cancel);
  return () => { for (const entry of [...pending.values()]) entry.stop(); ipc.removeListener(channels.request, request); ipc.removeListener(channels.cancel, cancel); };
}
