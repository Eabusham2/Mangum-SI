export const CREATIVE_CLOUD_REQUIRED_SCOPES = ["openid", "creative_sdk", "profile", "address", "AdobeID", "email", "cc_files", "cc_libraries"] as const;
export interface CreativeCloudClient {
  id: string;
  revision: number;
  label: string;
  clientId: string;
  redirectUri: string;
  authentication: "native-pkce" | "web-app";
  clientSecretConfigured: boolean;
  enabled: boolean;
  offlineAccess: boolean;
  eligibleClientConfirmed: true;
  retainedResultsAccepted: true;
  scopes: string[];
  account: { state: "disconnected" | "linking" | "linked" | "expired"; name?: string; email?: string; expiresAt?: string };
  credentialPersistence: "encrypted" | "session";
}
export interface CreativeCloudClientSave {
  id: string;
  expectedRevision: number;
  label: string;
  clientId: string;
  redirectUri: string;
  authentication: "native-pkce" | "web-app";
  /** Write-only; omit to retain, null to clear. Native PKCE has no client secret. */
  clientSecret?: string | null;
  enabled: boolean;
  offlineAccess: boolean;
  eligibleClientConfirmed: true;
  retainedResultsAccepted: true;
}
export interface CreativeCloudDisconnectResult {
  localDisconnected: true;
  providerRevocation: "complete" | "not-needed" | "failed";
  message?: string;
}
/** Safe current-user frontend projection; developer registration stays in main. */
export interface CreativeCloudAccount {
  id: string;
  revision: number;
  label: string;
  account: CreativeCloudClient["account"];
}
export interface CreativeCloudAccountAvailability {
  configured: boolean;
  pdfConfigured: boolean;
  accounts: CreativeCloudAccount[];
}
export interface CreativeCloudConnectionsApi {
  availability(): Promise<CreativeCloudAccountAvailability>;
  link(id: string, expectedRevision: number): Promise<CreativeCloudAccount>;
  cancelLink(id: string): Promise<void>;
  disconnect(id: string, expectedRevision: number): Promise<CreativeCloudDisconnectResult>;
}
export interface CreativeCloudResult {
  format: "omni-creative-cloud-result";
  version: 1;
  id: string;
  brainId: string;
  requestId: string;
  requestSha256: string;
  clientId: string;
  clientRevision: number;
  action: string;
  state: "complete" | "pending" | "outcome-unknown" | "failed";
  observedAt: string;
  httpStatus?: number;
  data?: Record<string, unknown>;
  message?: string;
  automaticRetry: false;
  untrustedTaskData: true;
  authority: "historical-not-live";
  inherited?: true;
  resumable?: false;
  custody?: Array<{ brainId: string; originalSha256: string }>;
}
/** No credential or account-link operations are available to a model/plugin. */
export const CREATIVE_CLOUD_TOOL_ACTIONS = ["accounts", "libraries", "library", "elements", "element", "create-library", "rename-library", "create-color", "archive-element", "operation-status", "result"] as const;
export function creativeCloudRequiredToolIds(action: string): readonly string[] {
  return action === "accounts" || action === "result" ? ["adobe.creative-cloud"] : ["adobe.creative-cloud", "web.fetch"];
}
