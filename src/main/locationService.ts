import { checkedLocationPosition, LocationOperationError, normalizeLocationOptions, requireEmptyLocationArguments,
  type LocationCapabilities, type LocationCurrentResult } from "../shared/location";
import type { LocationHostAdapter } from "./locationHostBridge";

export interface LocationServiceDependencies {
  host: LocationHostAdapter;
  /** Current permission check; the executor supplies exact one-use Ask authority separately. */
  authorize(brainId: string, action: "capabilities" | "current", signal: AbortSignal): Promise<void>;
  now?(): number;
}
interface ActiveLocation { brainId: string; controller: AbortController }

/** Permissioned one-fix location. Only the returned ordinary tool result can enter a brain's history. */
export class LocationService {
  private readonly active = new Set<ActiveLocation>();
  private closing = false;
  constructor(private readonly dependencies: LocationServiceDependencies) {}
  permissionChanged(brainId: string): void {
    for (const operation of this.active) if (operation.brainId === brainId)
      operation.controller.abort(new LocationOperationError("authorization-changed", "Location permission changed before the request completed."));
  }
  forget(brainId: string): void {
    for (const operation of this.active) if (operation.brainId === brainId)
      operation.controller.abort(new LocationOperationError("cancelled", "The location request's brain was unloaded or removed."));
  }
  async shutdown(): Promise<void> {
    this.closing = true;
    for (const operation of this.active) operation.controller.abort(new LocationOperationError("cancelled", "Device location stopped because the app is closing."));
    await this.dependencies.host.shutdown?.();
  }
  async execute(brainId: string, action: string, args: Record<string, unknown>, signal: AbortSignal,
    requireCurrent?: () => Promise<void>): Promise<LocationCapabilities | LocationCurrentResult> {
    if (typeof brainId !== "string" || !brainId || brainId.length > 256 || /[\u0000-\u001f\u007f]/.test(brainId)) throw new Error("Invalid location brain owner.");
    if (action !== "capabilities" && action !== "current") throw new Error("Device location supports only capabilities and current.");
    const options = action === "current" ? normalizeLocationOptions(args) : (requireEmptyLocationArguments(args), undefined);
    if (this.closing) throw new LocationOperationError("host-unavailable", "Device location is closing.");
    signal.throwIfAborted();
    const controller = new AbortController(), operation: ActiveLocation = { brainId, controller };
    const abort = (): void => controller.abort(signal.reason ?? new LocationOperationError("cancelled", "Device-location request was cancelled."));
    signal.addEventListener("abort", abort, { once: true }); this.active.add(operation);
    if (signal.aborted) abort();
    const authorize = async (): Promise<void> => {
      controller.signal.throwIfAborted();
      await this.dependencies.authorize(brainId, action, controller.signal);
      await requireCurrent?.(); controller.signal.throwIfAborted();
      if (this.closing) throw new LocationOperationError("host-unavailable", "Device location is closing.");
    };
    try {
      await authorize();
      if (action === "capabilities") {
        const capabilities = await this.dependencies.host.capabilities(); await authorize(); return capabilities;
      }
      const position = checkedLocationPosition(await this.dependencies.host.current(options!, { signal: controller.signal, beforeDispatch: authorize }));
      await authorize();
      return { format: "omni-location", version: 1, source: "device-geolocation", coordinateSystem: "WGS84", ...position,
        receivedAt: new Date(this.dependencies.now?.() ?? Date.now()).toISOString(), highAccuracyRequested: options!.enableHighAccuracy, gpsSourceVerified: false };
    } finally { signal.removeEventListener("abort", abort); this.active.delete(operation); }
  }
}
