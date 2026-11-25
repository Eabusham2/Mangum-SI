/// <reference types="vite/client" />
import type { McpAuthorizationServer } from "./mcpOAuthProtocol";

// Google OAuth grants client-wide API scopes, not a generic MCP resource token.
// Only a registry entry installed by Omni, with one of these exact endpoints,
// may use the shared credential. Colons cannot occur in ordinary server IDs.
export const GOOGLE_WORKSPACE_ACCOUNT = "google:workspace";
export const GOOGLE_WORKSPACE_RESOURCE = "https://workspacemcp.googleapis.com/mcp/v1";
export const GOOGLE_WORKSPACE_AUTHORITY: McpAuthorizationServer = {
  issuer: "https://accounts.google.com",
  authorizationEndpoint: "https://accounts.google.com/o/oauth2/v2/auth",
  tokenEndpoint: "https://oauth2.googleapis.com/token",
  revocationEndpoint: "https://oauth2.googleapis.com/revoke",
  clientMetadataSupported: false,
  tokenAuthenticationMethods: ["none", "client_secret_post"]
};

const googleScope = (name: string) => `https://www.googleapis.com/auth/${name}`;
export const GOOGLE_WORKSPACE_PRODUCTS = [
  { id: "gmail", label: "Gmail", access: ["gmail.readonly", "gmail.compose", "gmail.modify"] },
  { id: "drive", label: "Google Drive", access: ["drive.readonly", "drive.file"] },
  { id: "docs", label: "Google Docs", access: ["documents.readonly", "documents"] },
  { id: "sheets", label: "Google Sheets", access: ["spreadsheets.readonly", "spreadsheets"] },
  { id: "slides", label: "Google Slides", access: ["presentations.readonly", "presentations"] },
  { id: "calendar", label: "Google Calendar", access: ["calendar.events.readonly", "calendar.events", "calendar.calendarlist.readonly"] }
].map(({ id, label, access }) => ({
  id: `google-workspace-${id}`, label, url: `https://${id}mcp.googleapis.com/mcp/v1`, scopes: access.map(googleScope)
}));
export const GOOGLE_WORKSPACE_SCOPES = [...new Set(GOOGLE_WORKSPACE_PRODUCTS.flatMap(service => service.scopes))];
export function googleWorkspaceProduct(endpoint: string) {
  return GOOGLE_WORKSPACE_PRODUCTS.find(product => product.url === endpoint);
}
export function googleWorkspaceHasAccess(endpoint: string, granted: readonly string[] | undefined): boolean {
  return googleWorkspaceProduct(endpoint)?.scopes.some(scope => granted?.includes(scope)) ?? false;
}

export interface GoogleWorkspaceClient {
  clientId: string;
  clientSecret?: string;
}
export function configuredGoogleWorkspaceClient(clientId: string | undefined, clientSecret: string | undefined): GoogleWorkspaceClient | undefined {
  const id = clientId?.trim();
  if (!id || !/^[a-zA-Z0-9_-]+\.apps\.googleusercontent\.com$/.test(id)) return undefined;
  return { clientId: id, ...(clientSecret?.trim() ? { clientSecret: clientSecret.trim() } : {}) };
}
