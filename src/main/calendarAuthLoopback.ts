import { createServer } from "node:http";
import type { CalendarAuthorizationRequest, CalendarAuthorizationResult } from "./calendarOAuth";

const CALLBACK_PATH = "/oauth/calendar/callback";
/** User-started native OAuth: system browser + private loopback, never an agent/embedded login. */
export async function authorizeCalendarAccount(input: CalendarAuthorizationRequest, options: {
  openExternal(url: string): Promise<void>;
  timeoutMs?: number;
}): Promise<CalendarAuthorizationResult> {
  input.signal.throwIfAborted();
  const authorization = new URL(input.authorizationUrl), placeholder = new URL(input.redirectUri);
  const google = input.provider === "google" && authorization.origin === "https://accounts.google.com" && authorization.pathname === "/o/oauth2/v2/auth";
  const outlook = input.provider === "outlook" && authorization.origin === "https://login.microsoftonline.com" && authorization.pathname === "/common/oauth2/v2.0/authorize";
  const state = authorization.searchParams.get("state"), challenge = authorization.searchParams.get("code_challenge");
  if ((!google && !outlook) || authorization.username || authorization.password || authorization.hash ||
    placeholder.protocol !== "http:" || placeholder.hostname !== "127.0.0.1" || placeholder.port !== "0" ||
    placeholder.pathname !== CALLBACK_PATH || placeholder.username || placeholder.password || placeholder.search || placeholder.hash ||
    authorization.searchParams.get("redirect_uri") !== placeholder.href || authorization.searchParams.get("response_type") !== "code" ||
    !state || !/^[A-Za-z0-9_-]{16,256}$/.test(state) || !challenge || !/^[A-Za-z0-9_-]{43,128}$/.test(challenge) ||
    authorization.searchParams.get("code_challenge_method") !== "S256") throw new Error("Calendar sign-in requires the registered provider's PKCE authorization endpoint and a private loopback callback.");
  const timeoutMs = options.timeoutMs ?? 600_000;
  if (!Number.isSafeInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > 600_000) throw new Error("Invalid calendar sign-in deadline.");
  return new Promise<CalendarAuthorizationResult>((resolve, reject) => {
    let settled = false, redirectUri = "";
    const server = createServer({ maxHeaderSize: 8192, requestTimeout: 5000, headersTimeout: 5000 }, (request, response) => {
      const reply = (status: number, body: string): void => {
        response.writeHead(status, { "Content-Type": "text/plain; charset=utf-8", "Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
          "X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'", "Connection": "close" });
        response.end(body);
      };
      if (!redirectUri || request.method !== "GET" || !request.url || request.url.length > 8192 || !request.url.startsWith("/") || request.url.startsWith("//") ||
        request.headers.host !== new URL(redirectUri).host) { reply(400, "Invalid calendar callback."); return; }
      let callback: URL;
      try { callback = new URL(request.url, redirectUri); } catch { reply(400, "Invalid calendar callback."); return; }
      if (callback.pathname !== CALLBACK_PATH || callback.origin !== new URL(redirectUri).origin || callback.searchParams.getAll("state").length !== 1 ||
        callback.searchParams.get("state") !== state || callback.searchParams.getAll("code").length > 1 || callback.searchParams.getAll("error").length > 1 ||
        (!callback.searchParams.get("code") && !callback.searchParams.get("error"))) { reply(400, "Invalid calendar callback."); return; }
      if (settled) { reply(410, "This calendar sign-in has finished."); return; }
      reply(200, callback.searchParams.has("error") ? "Calendar sign-in was not completed. Return to Omni." : "Sign-in received. Return to Omni to finish connecting your calendar.");
      finish(undefined, { redirectUri, callbackUrl: callback.href });
    });
    const finish = (error?: Error, value?: CalendarAuthorizationResult): void => {
      if (settled) return; settled = true; clearTimeout(timer); input.signal.removeEventListener("abort", abort);
      server.close(); server.closeAllConnections();
      if (error) reject(error); else resolve(value!);
    };
    const abort = (): void => finish(new Error("Calendar sign-in was cancelled."));
    const timer = setTimeout(() => finish(new Error("Calendar sign-in timed out. Start Connect again when ready.")), timeoutMs);
    input.signal.addEventListener("abort", abort, { once: true });
    server.once("error", () => finish(new Error("The private calendar sign-in callback could not start.")));
    server.on("clientError", (_error, socket) => { socket.end("HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n"); });
    if (input.signal.aborted) { abort(); return; }
    server.listen(0, "127.0.0.1", () => {
      if (settled) { server.close(); return; }
      const address = server.address();
      if (!address || typeof address === "string") { finish(new Error("Calendar sign-in callback has no loopback address.")); return; }
      redirectUri = `http://127.0.0.1:${address.port}${CALLBACK_PATH}`;
      authorization.searchParams.set("redirect_uri", redirectUri);
      void options.openExternal(authorization.href).catch(() => finish(new Error("The system browser could not open calendar sign-in.")));
    });
  });
}
