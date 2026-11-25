import { randomUUID } from "node:crypto";
import { checkedLocationPosition, LOCATION_HOST_MAX_PENDING, LOCATION_MAX_CACHE_AGE_MS, LOCATION_MAX_TIMEOUT_MS,
  LocationOperationError, normalizeLocationOptions, type DeviceLocationPosition, type LocationCapabilities,
  type LocationCurrentOptions, type LocationHostCancel, type LocationHostRequest, type LocationProviderErrorCode } from "../shared/location";

export interface LocationHostContext { signal: AbortSignal; beforeDispatch?(): Promise<void> }
export interface LocationHostAdapter {
  capabilities(): Promise<LocationCapabilities>;
  current(options: LocationCurrentOptions, context: LocationHostContext): Promise<DeviceLocationPosition>;
  shutdown?(): void | Promise<void>;
}
export interface LocationRendererTarget {
  id: number;
  mainFrame: unknown;
  isDestroyed(): boolean;
  sendRequest(request: LocationHostRequest): void;
  sendCancel(request: LocationHostCancel): void;
}
export interface LocationHostBridgeOptions {
  /** Must return only the currently trusted app renderer, never an arbitrary tab. */
  renderer(): LocationRendererTarget | undefined;
}
export interface LocationReplySender { senderId: number; senderFrame: unknown }
interface PendingLocation {
  target: LocationRendererTarget;
  finish(error?: unknown, position?: DeviceLocationPosition): void;
}
const providerCodes: readonly LocationProviderErrorCode[] = ["permission-denied", "position-unavailable", "timeout", "unsupported"];

/** Main-process ownership for a single device fix. This module never imports Electron or fetches an IP location. */
export class LocationHostBridge implements LocationHostAdapter {
  private readonly pending = new Map<string, PendingLocation>();
  private closing = false;
  constructor(private readonly options: LocationHostBridgeOptions) {}
  private target(): LocationRendererTarget | undefined {
    const target = this.options.renderer();
    return target && Number.isSafeInteger(target.id) && target.id > 0 && target.mainFrame != null && !target.isDestroyed() ? target : undefined;
  }
  async capabilities(): Promise<LocationCapabilities> {
    return { format: "omni-location-capabilities", version: 1, implemented: !this.closing && Boolean(this.target()),
      adapter: "device-geolocation", coordinateSystem: "WGS84", oneShot: true, continuousTracking: false,
      gpsSourceVerified: false, deviceProviderAvailability: "unknown", maxTimeoutMs: LOCATION_MAX_TIMEOUT_MS, maxCacheAgeMs: LOCATION_MAX_CACHE_AGE_MS,
      detail: "One device-provided WGS84 fix, with accuracy and capture time, after current tool and device permission. No continuous tracking or IP-location fallback. High accuracy is a request, not proof of GPS. Electron may require a configured GOOGLE_API_KEY network provider; OS/provider support and availability remain unverified until a request succeeds." };
  }
  async current(value: LocationCurrentOptions, context: LocationHostContext): Promise<DeviceLocationPosition> {
    const options = normalizeLocationOptions(value); context.signal.throwIfAborted();
    if (this.closing) throw new LocationOperationError("host-unavailable", "Device location is closing.");
    await context.beforeDispatch?.(); context.signal.throwIfAborted();
    if (this.closing) throw new LocationOperationError("host-unavailable", "Device location is closing.");
    const target = this.target();
    if (!target) throw new LocationOperationError("host-unavailable", "The trusted app renderer is unavailable for device location.");
    if (this.pending.size >= LOCATION_HOST_MAX_PENDING)
      throw new LocationOperationError("host-unavailable", "Too many one-shot device-location requests are pending.");
    const requestId = randomUUID();
    return new Promise<DeviceLocationPosition>((resolve, reject) => {
      let settled = false;
      const finish = (error?: unknown, position?: DeviceLocationPosition): void => {
        if (settled) return; settled = true; clearTimeout(timer); context.signal.removeEventListener("abort", abort);
        this.pending.delete(requestId);
        // Clear the renderer's watch on every terminal path, including a successful one-fix reply.
        try { if (!target.isDestroyed()) target.sendCancel({ requestId }); } catch { /* navigation or renderer exit */ }
        if (error !== undefined) reject(error); else if (position) resolve(position);
        else reject(new LocationOperationError("invalid-response", "Device location ended without a fix."));
      };
      const abort = (): void => finish(context.signal.reason ?? new LocationOperationError("cancelled", "Device-location request was cancelled."));
      const timer = setTimeout(() => finish(new LocationOperationError("timeout", "Device-location request timed out; no position was inferred.")), options.timeoutMs);
      this.pending.set(requestId, { target, finish });
      context.signal.addEventListener("abort", abort, { once: true });
      if (context.signal.aborted) { abort(); return; }
      try { target.sendRequest({ requestId, options }); } catch {
        finish(new LocationOperationError("host-unavailable", "Could not dispatch the device-location request to the trusted app renderer."));
      }
    });
  }
  /** Gate Electron's geolocation permission to a live approved main-frame request. */
  hasPendingAccess(webContentsId: number, mainFrame?: unknown): boolean {
    if (this.closing) return false;
    const current = this.target(); if (!current || current.id !== webContentsId || mainFrame !== undefined && current.mainFrame !== mainFrame) return false;
    return [...this.pending.values()].some(item => item.target.id === current.id && item.target.mainFrame === current.mainFrame);
  }
  acceptReply(sender: LocationReplySender, value: unknown): boolean {
    if (!value || typeof value !== "object" || Array.isArray(value)) return false;
    const row = value as Record<string, unknown>;
    if (typeof row.requestId !== "string") return false;
    const pending = this.pending.get(row.requestId); if (!pending) return false;
    const current = this.target();
    if (!current || pending.target.id !== sender.senderId || pending.target.mainFrame !== sender.senderFrame ||
        current.id !== pending.target.id || current.mainFrame !== pending.target.mainFrame) return false;
    try {
      if (row.ok === true && Object.keys(row).every(key => ["requestId", "ok", "position"].includes(key))) {
        pending.finish(undefined, checkedLocationPosition(row.position)); return true;
      }
      if (row.ok === false && Object.keys(row).every(key => ["requestId", "ok", "error"].includes(key)) &&
          row.error && typeof row.error === "object" && !Array.isArray(row.error)) {
        const failure = row.error as Record<string, unknown>;
        if (Object.keys(failure).every(key => ["code", "message"].includes(key)) &&
            providerCodes.includes(failure.code as LocationProviderErrorCode) && typeof failure.message === "string" && failure.message.length <= 1024) {
          const message = failure.message.replace(/[\u0000-\u001f\u007f]/g, " ").trim();
          pending.finish(new LocationOperationError(failure.code as LocationProviderErrorCode,
            message || `Device-location provider reported ${failure.code}.`)); return true;
        }
      }
      throw new Error("Invalid device-location reply.");
    } catch {
      pending.finish(new LocationOperationError("invalid-response", "The trusted device-location provider returned an invalid response.")); return true;
    }
  }
  cancelForRenderer(webContentsId: number, reason?: Error): void {
    for (const item of [...this.pending.values()]) if (item.target.id === webContentsId)
      item.finish(reason ?? new LocationOperationError("host-unavailable", "The device-location renderer navigated or closed."));
  }
  shutdown(): void {
    this.closing = true;
    for (const item of [...this.pending.values()]) item.finish(new LocationOperationError("host-unavailable", "Device location stopped because the app is closing."));
  }
}
