/** Administrator access is a separate device-owned permission, not a tool grant. */
export const ELEVATION_PERMISSION_ID = "system.elevation";
export const ELEVATION_RECEIPT_FORMAT = "omni.elevation.receipt";

export type ElevationAdapter = "windows-uac" | "macos-administrator" | "linux-polkit" | "unavailable";
export interface ElevationCapabilities {
  platform: string;
  adapter: ElevationAdapter;
  available: boolean;
  /** Availability is not an OS authorization or a claim that consent will succeed. */
  authorization: "os-consent-required" | "unavailable";
  permissionToolId: typeof ELEVATION_PERMISSION_ID;
  detail: string;
}

export interface ElevationReceipt {
  format: typeof ELEVATION_RECEIPT_FORMAT;
  version: 1;
  requestId: string;
  requestSha256: string;
  commandSha256: string;
  platform: string;
  adapter: ElevationAdapter;
  state: "complete" | "command-failed" | "denied" | "cancelled" | "unavailable" | "uncertain";
  startedAt: string;
  finishedAt: string;
  helperLaunched: boolean;
  elevatedActionStarted: boolean;
  actionMayHaveOccurred: boolean;
  /** Neither failure nor Stop is evidence that already started effects were undone. */
  retrySafe: false;
  stopGuaranteed: false;
  outputMode: "separate-text" | "combined-text" | "macos-shell-result";
  stdout: string;
  stderr: string;
  truncated: boolean;
  exitCode?: number;
  osErrorCode?: number;
  error?: string;
  repeated?: boolean;
}
