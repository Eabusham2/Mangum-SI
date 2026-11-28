/** Root data only. Actual source authority is the installation-private fence. */
export const MINI_CONNECTED_SOURCE_FENCE = "unlearningSourceFence";

export function checkedMiniConnectedSourceFence(value: unknown): void {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Connected Mini source fence is not a selected marker.");
  const marker = value as Record<string, unknown>;
  if (Object.keys(marker).length !== 2 || !Object.hasOwn(marker, "revision") || !Object.hasOwn(marker, "selectionSha256") ||
      typeof marker.revision !== "number" || !Number.isSafeInteger(marker.revision) || marker.revision < 1 ||
      typeof marker.selectionSha256 !== "string" || !/^[a-f0-9]{64}$/.test(marker.selectionSha256))
    throw new Error("Connected Mini source fence lost its exact installation selection.");
}
