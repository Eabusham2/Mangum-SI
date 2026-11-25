/** Native connected addresses use Python's canonical ASCII-escaped JSON strings. */
export function ultraAsciiJson(value: unknown): string {
  return JSON.stringify(value).replace(/[^\x20-\x7e]/g, character => `\\u${character.charCodeAt(0).toString(16).padStart(4, "0")}`);
}

export function checkedUltraQualifiedIdentity(row: Record<string, unknown>): void {
  const fields = ["nativeRegionId", "originalNativeOwnerId", "sourceStateVersion", "connectedOwnershipSha256"];
  if (!fields.some(key => row[key] !== undefined)) return;
  if (row.sourceStateVersion !== 3 || typeof row.nativeRegionId !== "string" || !row.nativeRegionId || row.nativeRegionId.includes("\0") ||
      typeof row.originalNativeOwnerId !== "string" || !row.originalNativeOwnerId || row.originalNativeOwnerId.includes("\0") ||
      typeof row.connectedOwnershipSha256 !== "string" || !/^[a-f0-9]{64}$/.test(row.connectedOwnershipSha256) ||
      row.nativeOwnerId !== ultraAsciiJson([row.nativeRegionId, row.originalNativeOwnerId])) {
    throw new Error("Invalid exact qualified Ultra native owner identity.");
  }
}
