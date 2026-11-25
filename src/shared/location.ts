export const LOCATION_DEFAULT_TIMEOUT_MS = 15_000;
export const LOCATION_MAX_TIMEOUT_MS = 60_000;
export const LOCATION_MAX_CACHE_AGE_MS = 86_400_000;
export const LOCATION_HOST_MAX_PENDING = 8;

export interface LocationCurrentOptions {
  enableHighAccuracy: boolean;
  timeoutMs: number;
  maximumAgeMs: number;
}
export interface DeviceLocationCoordinates {
  latitude: number;
  longitude: number;
  /** Horizontal accuracy, in metres, as reported by the device provider. */
  accuracy: number;
  altitude?: number | null;
  altitudeAccuracy?: number | null;
  heading?: number | null;
  speed?: number | null;
}
export interface DeviceLocationPosition {
  coords: DeviceLocationCoordinates;
  /** Provider capture time, milliseconds since the Unix epoch. */
  timestamp: number;
}
export type LocationProviderErrorCode = "permission-denied" | "position-unavailable" | "timeout" | "unsupported";
export type LocationErrorCode = LocationProviderErrorCode | "cancelled" | "host-unavailable" | "invalid-response" | "authorization-changed";
export interface LocationHostRequest { requestId: string; options: LocationCurrentOptions }
export interface LocationHostCancel { requestId: string }
export type LocationHostReply = { requestId: string; ok: true; position: DeviceLocationPosition }
  | { requestId: string; ok: false; error: { code: LocationProviderErrorCode; message: string } };
export interface LocationCapabilities {
  format: "omni-location-capabilities";
  version: 1;
  implemented: boolean;
  adapter: "device-geolocation";
  coordinateSystem: "WGS84";
  oneShot: true;
  continuousTracking: false;
  gpsSourceVerified: false;
  deviceProviderAvailability: "unknown";
  maxTimeoutMs: number;
  maxCacheAgeMs: number;
  detail: string;
}
export interface LocationCurrentResult extends DeviceLocationPosition {
  format: "omni-location";
  version: 1;
  source: "device-geolocation";
  coordinateSystem: "WGS84";
  receivedAt: string;
  highAccuracyRequested: boolean;
  gpsSourceVerified: false;
}
export class LocationOperationError extends Error {
  constructor(readonly code: LocationErrorCode, message: string) {
    super(message); this.name = "LocationOperationError";
  }
}

function object(value: unknown, allowed: readonly string[], label: string): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value) ||
      Object.keys(value).some(key => !allowed.includes(key))) throw new Error(`${label} must contain only its declared fields.`);
  return value as Record<string, unknown>;
}
function whole(value: unknown, fallback: number, maximum: number, label: string, minimum = 0): number {
  const result = value === undefined ? fallback : value;
  if (!Number.isSafeInteger(result) || Number(result) < minimum || Number(result) > maximum)
    throw new Error(`${label} must be a whole number from ${minimum} to ${maximum}.`);
  return Number(result);
}
export function normalizeLocationOptions(value: unknown): LocationCurrentOptions {
  const row = object(value, ["enableHighAccuracy", "timeoutMs", "maximumAgeMs"], "Location request");
  if (row.enableHighAccuracy !== undefined && typeof row.enableHighAccuracy !== "boolean")
    throw new Error("Location enableHighAccuracy must be a boolean.");
  return { enableHighAccuracy: row.enableHighAccuracy === true,
    timeoutMs: whole(row.timeoutMs, LOCATION_DEFAULT_TIMEOUT_MS, LOCATION_MAX_TIMEOUT_MS, "Location timeoutMs", 1),
    maximumAgeMs: whole(row.maximumAgeMs, 0, LOCATION_MAX_CACHE_AGE_MS, "Location maximumAgeMs") };
}
export function requireEmptyLocationArguments(value: unknown): void {
  object(value, [], "Location capabilities arguments");
}
/** Clone a bounded WGS84 fix, without carrying any renderer-controlled metadata. */
export function checkedLocationPosition(value: unknown): DeviceLocationPosition {
  const row = object(value, ["coords", "timestamp"], "Device location");
  const coords = object(row.coords, ["latitude", "longitude", "accuracy", "altitude", "altitudeAccuracy", "heading", "speed"], "Device coordinates");
  const finite = (candidate: unknown, label: string, minimum: number, maximum: number): number => {
    if (typeof candidate !== "number" || !Number.isFinite(candidate) || candidate < minimum || candidate > maximum)
      throw new Error(`Device location returned invalid ${label}.`);
    return candidate;
  };
  const result: DeviceLocationCoordinates = {
    latitude: finite(coords.latitude, "latitude", -90, 90),
    longitude: finite(coords.longitude, "longitude", -180, 180),
    accuracy: finite(coords.accuracy, "accuracy", 0, Number.MAX_VALUE)
  };
  for (const key of ["altitude", "altitudeAccuracy", "heading", "speed"] as const) {
    const number = coords[key]; if (number === undefined) continue;
    if (number === null) { result[key] = null; continue; }
    result[key] = finite(number, key, key === "altitude" ? -Number.MAX_VALUE : 0,
      key === "heading" ? 360 : Number.MAX_VALUE);
    if (key === "heading" && result[key] === 360) throw new Error("Device location returned invalid heading.");
  }
  return { coords: result, timestamp: finite(row.timestamp, "capture timestamp", 0, 8_640_000_000_000_000) };
}
