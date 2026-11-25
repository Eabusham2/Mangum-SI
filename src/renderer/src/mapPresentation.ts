import type { ActionEvent } from "../../shared/types";
import type { MapDisplayResult, MapSearchResult } from "../../shared/maps";
import { checkedMapGeoJson } from "../../shared/mapGeoJson";
import { checkedLocationPosition } from "../../shared/location";

/** A retained result is display data, never a live connection or permission. */
export function mapDisplayFromAction(event: ActionEvent): MapDisplayResult | undefined {
  if (event.state !== "complete" || event.execution?.state !== "complete" || event.action.kind !== "tool" ||
    typeof event.action.toolId !== "string" || !["maps.search", "maps.display", "system.location"].includes(event.action.toolId) || event.execution.toolId !== event.action.toolId || event.execution.action !== event.action.action) return undefined;
  const output = event.execution.output;
  const value = output && typeof output === "object" && !Array.isArray(output) ? output as Record<string, unknown> : undefined;
  if (!value || value.version !== 1) return undefined;
  try {
    if (event.action.toolId === "system.location" && event.action.action === "current" && value.format === "omni-location" &&
        value.source === "device-geolocation" && value.coordinateSystem === "WGS84" && value.gpsSourceVerified === false) {
      const position = checkedLocationPosition({ coords: value.coords, timestamp: value.timestamp });
      const { longitude, latitude, accuracy } = position.coords;
      return { format: "omni-map-display", version: 1, displayMode: "offline-coordinate-canvas", coordinateReferenceSystem: "EPSG:4326",
        dataOrigin: "supplied-geojson", geoJson: { type: "FeatureCollection", features: [{ type: "Feature", properties: {
          label: "Device location", accuracyMeters: accuracy, capturedAt: new Date(position.timestamp).toISOString()
        }, geometry: { type: "Point", coordinates: [longitude, latitude] } }] }, bounds: [longitude, latitude, longitude, latitude],
        attribution: `Device location · horizontal accuracy ±${accuracy.toLocaleString()} m · captured ${new Date(position.timestamp).toISOString()} · GPS source unverified`,
        basemapDownloaded: false, untrustedTaskData: true };
    }
    if (value.untrustedTaskData !== true || typeof value.attribution !== "string") return undefined;
    const checked = checkedMapGeoJson(value.geoJson);
    if (value.format === "omni-map-display" && event.action.toolId === "maps.display" && event.action.action === "show" &&
      value.displayMode === "offline-coordinate-canvas" && value.basemapDownloaded === false && value.coordinateReferenceSystem === "EPSG:4326") return { ...(value as unknown as MapDisplayResult), ...checked };
    if (value.format === "omni-map-search" && event.action.toolId === "maps.search" && ["search", "reverse"].includes(event.action.action ?? "") && value.provider === "private-photon" &&
      value.provenance && typeof value.connectionId === "string" && typeof value.connectionRevision === "number" && typeof value.query === "string") {
      const source = value as unknown as MapSearchResult;
      return { format: "omni-map-display", version: 1, displayMode: "offline-coordinate-canvas", coordinateReferenceSystem: "EPSG:4326", dataOrigin: "search-result",
        ...checked, attribution: source.attribution, attributionUrl: source.attributionUrl, basemapDownloaded: false, untrustedTaskData: true,
        search: { connectionId: source.connectionId, connectionRevision: source.connectionRevision, query: source.query, provenance: source.provenance,
          ...(source.operation ? { operation: source.operation } : {}), ...(source.coordinates ? { coordinates: source.coordinates } : {}),
          ...(source.locationBias ? { locationBias: source.locationBias } : {}), ...(source.radiusKm !== undefined ? { radiusKm: source.radiusKm } : {}) } };
    }
  } catch { /* malformed imported data never becomes an active control */ }
  return undefined;
}

export function safeMapAttributionUrl(value: unknown): string | undefined {
  if (typeof value !== "string") return undefined;
  try { const url = new URL(value); return url.protocol === "https:" && !url.username && !url.password ? url.href : undefined; } catch { return undefined; }
}

export function transformedMapView(current: [number, number, number, number], factor: number, dx = 0, dy = 0): [number, number, number, number] {
  const width = (current[2] - current[0]) * factor, height = (current[3] - current[1]) * factor;
  if (!Number.isFinite(width + height) || width <= 0 || height <= 0) return current;
  const x = current[0] / 2 + current[2] / 2 + dx * width, y = current[1] / 2 + current[3] / 2 + dy * height;
  const result: [number, number, number, number] = [x - width / 2, y - height / 2, x + width / 2, y + height / 2];
  return result.every(Number.isFinite) && result[2] > result[0] && result[3] > result[1] ? result : current;
}
