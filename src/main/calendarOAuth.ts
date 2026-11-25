import { createHash, randomBytes, timingSafeEqual } from "node:crypto";
import type { CalendarProvider } from "../shared/calendar";
import { calendarExact, calendarHttp, calendarJson, calendarText, type CalendarHttpContext } from "./calendarProvider";

export type CalendarOAuthProvider = Exclude<CalendarProvider, "caldav">;
export const CALENDAR_REDIRECT_PLACEHOLDER = "http://127.0.0.1:0/oauth/calendar/callback";
export interface CalendarAuthorizationRequest {
  provider: CalendarOAuthProvider; authorizationUrl: string; redirectUri: string; signal: AbortSignal;
}
export interface CalendarAuthorizationResult { callbackUrl: string; redirectUri: string }
export interface CalendarOAuthCredential { kind: "oauth"; accessToken: string; refreshToken?: string; expiresAt: number; scopes: string[] }
export interface CalendarOAuthClient { provider: CalendarOAuthProvider; clientId: string; readOnly: boolean }
export const CALENDAR_OAUTH_ENDPOINTS = {
  google: { authorize: "https://accounts.google.com/o/oauth2/v2/auth", token: "https://oauth2.googleapis.com/token" },
  outlook: { authorize: "https://login.microsoftonline.com/common/oauth2/v2.0/authorize", token: "https://login.microsoftonline.com/common/oauth2/v2.0/token" }
} as const;
export function calendarOAuthScopes(client: Pick<CalendarOAuthClient, "provider" | "readOnly">): string[] {
  return client.provider === "google" ? ["https://www.googleapis.com/auth/calendar.calendarlist.readonly", `https://www.googleapis.com/auth/calendar.events${client.readOnly ? ".readonly" : ""}`]
    : ["offline_access", client.readOnly ? "Calendars.Read" : "Calendars.ReadWrite"];
}
export function calendarOAuthStart(client: CalendarOAuthClient): { request: Omit<CalendarAuthorizationRequest, "signal">; verifier: string; state: string } {
  const verifier = randomBytes(48).toString("base64url"), state = randomBytes(32).toString("base64url");
  const url = new URL(CALENDAR_OAUTH_ENDPOINTS[client.provider].authorize);
  const parameters: Record<string, string> = { client_id: client.clientId, redirect_uri: CALENDAR_REDIRECT_PLACEHOLDER, response_type: "code", state,
    scope: calendarOAuthScopes(client).join(" "), code_challenge: createHash("sha256").update(verifier).digest("base64url"), code_challenge_method: "S256" };
  if (client.provider === "google") { parameters.access_type = "offline"; parameters.prompt = "consent"; }
  else { parameters.response_mode = "query"; parameters.prompt = "select_account"; }
  for (const [key, value] of Object.entries(parameters)) url.searchParams.set(key, value);
  return { request: { provider: client.provider, authorizationUrl: url.href, redirectUri: CALENDAR_REDIRECT_PLACEHOLDER }, verifier, state };
}
export function calendarOAuthCallback(result: CalendarAuthorizationResult, expectedState: string): { code: string; redirectUri: string } {
  const raw = result as unknown as Record<string, unknown>;
  calendarExact(raw, ["callbackUrl", "redirectUri"]);
  const redirect = new URL(calendarText(raw.redirectUri, "loopback redirect", 2048));
  if (redirect.protocol !== "http:" || redirect.hostname !== "127.0.0.1" || !redirect.port || Number(redirect.port) < 1 || redirect.pathname !== "/oauth/calendar/callback" || redirect.username || redirect.password || redirect.hash || redirect.search)
    throw new Error("Calendar login requires the exact reserved loopback callback.");
  const callback = new URL(calendarText(raw.callbackUrl, "authorization callback", 16000)), state = callback.searchParams.get("state") ?? "";
  if (callback.origin !== redirect.origin || callback.pathname !== redirect.pathname || callback.username || callback.password || callback.hash ||
      callback.searchParams.getAll("state").length !== 1 || Buffer.byteLength(state) !== Buffer.byteLength(expectedState) || !timingSafeEqual(Buffer.from(state), Buffer.from(expectedState)) ||
      callback.searchParams.has("error") || callback.searchParams.getAll("code").length !== 1) throw new Error("Calendar authorization was declined or its state/callback did not match the pending login.");
  return { code: calendarText(callback.searchParams.get("code"), "authorization code", 32000), redirectUri: redirect.href };
}
export function calendarToken(value: unknown, now: number, client: CalendarOAuthClient, prior?: CalendarOAuthCredential): CalendarOAuthCredential {
  const row = value as Record<string, unknown>;
  const accessToken = calendarText(row.access_token, "access token", 30000);
  if (!/^[A-Za-z0-9._~+/-]+=*$/.test(accessToken) || typeof row.token_type !== "string" || row.token_type.toLowerCase() !== "bearer" ||
      !Number.isSafeInteger(row.expires_in) || Number(row.expires_in) < 1 || Number(row.expires_in) > 366 * 86400) throw new Error("Calendar provider returned an invalid token or expiry.");
  const refreshToken = row.refresh_token !== undefined ? calendarText(row.refresh_token, "refresh token", 30000) : prior?.refreshToken;
  const scopes = typeof row.scope === "string" ? row.scope.split(/\s+/).filter(Boolean) : prior?.scopes ?? calendarOAuthScopes(client);
  // offline_access requests a refresh token; it need not appear in a provider's token scope echo.
  const required = calendarOAuthScopes(client).filter(scope => scope !== "offline_access");
  if (required.some(scope => !scopes.some(given => given === scope || client.provider === "outlook" && given === `https://graph.microsoft.com/${scope}`))) throw new Error("Calendar authorization did not grant the configured calendar scopes.");
  return { kind: "oauth", accessToken, expiresAt: now + Number(row.expires_in) * 1000, scopes, ...(refreshToken ? { refreshToken } : {}) };
}
export async function calendarOAuthExchange(client: CalendarOAuthClient, request: { code: string; redirectUri: string; verifier: string } | { refreshToken: string }, context: CalendarHttpContext, now: number, clientSecret?: string, prior?: CalendarOAuthCredential): Promise<CalendarOAuthCredential> {
  const body = new URLSearchParams({ client_id: client.clientId });
  if ("code" in request) {
    body.set("grant_type", "authorization_code"); body.set("code", request.code); body.set("redirect_uri", request.redirectUri); body.set("code_verifier", request.verifier);
  } else { body.set("grant_type", "refresh_token"); body.set("refresh_token", request.refreshToken); }
  if (clientSecret) body.set("client_secret", clientSecret);
  if (client.provider === "outlook") body.set("scope", calendarOAuthScopes(client).join(" "));
  const response = await calendarHttp(context, { url: CALENDAR_OAUTH_ENDPOINTS[client.provider].token, method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded", Accept: "application/json" }, body: body.toString() }, 128 * 1024);
  return calendarToken(calendarJson(response), now, client, prior);
}
