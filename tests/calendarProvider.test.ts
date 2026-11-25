import { describe, expect, it, vi } from "vitest";
import { calendarDate, calendarEtag, calendarEventInput, calendarHttp, calendarRestExecute, calendarStableId } from "../src/main/calendarProvider";
import { calendarOAuthCallback, calendarOAuthStart, calendarToken } from "../src/main/calendarOAuth";
import { calendarActionSchemas, declaredCalendarCapabilityPack } from "../src/main/calendarCapabilityPack";

const event = { title: "Event", start: "2026-10-26T10:00:00-05:00", end: "2026-10-26T10:30:00-05:00" };
const context = (fetcher: typeof fetch) => ({ fetch: fetcher, signal: new AbortController().signal, assertCurrent: vi.fn(async () => undefined), beforeEffect: vi.fn(async () => undefined), accessToken: "synthetic-provider-access-not-real" });
describe("Closed calendar provider/time/OAuth contracts — inert only", () => {
  it("rejects invalid calendar dates, wall times, unknown offsets, backwards ranges and hidden event operands", () => {
    for (const value of ["2026-02-30T10:00:00Z", "2026-10-26T25:00:00Z", "2026-10-26T10:00:00", "2026-10-26T10:00:00-00:00", "2026-10-26T10:00:00+24:00"]) expect(() => calendarDate(value)).toThrow();
    expect(calendarDate("2028-02-29", true)).toBe("2028-02-29");
    expect(() => calendarEventInput({ ...event, end: "2026-10-26T09:00:00-05:00" })).toThrow(/after start/);
    expect(() => calendarEventInput({ ...event, attendees: [{ email: "anyone@example.invalid" }] })).toThrow(/unsupported/);
    expect(() => calendarEventInput({ ...event, timeZone: "Not/AZone" })).toThrow(/IANA/);
    expect(() => calendarEtag("*")).toThrow(/exact ETag/);
  });
  it("preserves and clears user description/location text without altering its whitespace", async () => {
    expect(calendarEventInput({ ...event, description: "  text\n  ", location: "  room  " })).toMatchObject({ description: "  text\n  ", location: "  room  " });
    const calls: RequestInit[] = [];
    const fetcher = vi.fn(async (_url, init) => { calls.push(init ?? {}); return new Response(JSON.stringify({ etag: '"v1"', summary: "Title" }), { headers: { "Content-Type": "application/json" } }); }) as typeof fetch;
    await calendarRestExecute("google", "update", { calendarId: "primary", eventId: "event-1", etag: '"v1"', event: calendarEventInput({ ...event, description: "", location: "" }) }, "abc123", context(fetcher));
    expect(JSON.parse(String(calls.at(-1)!.body))).toMatchObject({ description: "", location: "" });
  });
  it("preserves explicit Outlook all-day dates in the supplied timezone and rejects timezone guessing", async () => {
    const fetcher = vi.fn(async (_url, init) => new Response(String(init?.body), { status: 201, headers: { "Content-Type": "application/json" } })) as typeof fetch;
    const data = { title: "Local day", start: "2026-11-01", end: "2026-11-02", allDay: true, timeZone: "America/Chicago" };
    const result = await calendarRestExecute("outlook", "create", { calendarId: "default", event: data }, "stable", context(fetcher));
    expect(result).toMatchObject({ event: { start: { dateTime: "2026-11-01T00:00:00", timeZone: "America/Chicago" }, end: { dateTime: "2026-11-02T00:00:00", timeZone: "America/Chicago" }, isAllDay: true } });
    await expect(calendarRestExecute("outlook", "create", { calendarId: "default", event: { ...data, timeZone: undefined } }, "stable", context(fetcher))).rejects.toThrow(/explicit supported calendar timeZone/);
  });
  it("restricts Graph continuation to the exact route and original range with no arbitrary credentials/host", async () => {
    const fetcher = vi.fn(async () => new Response(JSON.stringify({ value: [] }), { headers: { "Content-Type": "application/json" } })) as typeof fetch;
    const args = { calendarId: "default", timeMin: "2026-10-26T00:00:00Z", timeMax: "2026-10-27T00:00:00Z", limit: 100 };
    const good = new URL("https://graph.microsoft.com/v1.0/me/calendars/default/calendarView"); good.searchParams.set("startDateTime", args.timeMin); good.searchParams.set("endDateTime", args.timeMax); good.searchParams.set("$top", "100"); good.searchParams.set("$skiptoken", "opaque-value");
    await calendarRestExecute("outlook", "events", { ...args, pageToken: good.href }, "id", context(fetcher)); expect(fetcher).toHaveBeenCalledTimes(1);
    for (const bad of [good.href.replace("graph.microsoft.com", "evil.invalid"), good.href.replace("calendarView", "events"), `${good.href}&$filter=secret`, good.href.replace("2026-10-26", "2025-10-26")]) await expect(calendarRestExecute("outlook", "events", { ...args, pageToken: bad }, "id", context(fetcher))).rejects.toThrow(/continuation/);
    expect(fetcher).toHaveBeenCalledTimes(1);
  });
  it("does not mutate Outlook meetings or recurring instances even with a matching ETag", async () => {
    const fetcher = vi.fn(async () => new Response(JSON.stringify({ "@odata.etag": 'W/"v1"', type: "occurrence" }), { headers: { "Content-Type": "application/json" } })) as typeof fetch;
    const ctx = context(fetcher); await expect(calendarRestExecute("outlook", "delete", { calendarId: "default", eventId: "meeting", etag: 'W/"v1"' }, "id", ctx)).rejects.toThrow(/simple personal/);
    expect(fetcher).toHaveBeenCalledTimes(1); expect(ctx.beforeEffect).not.toHaveBeenCalled();
  });
  it("enforces full-body response caps and closes readers on overflow", async () => {
    let cancelled = false;
    const response = new Response(new ReadableStream({ pull(controller) { controller.enqueue(new TextEncoder().encode("too-long")); }, cancel() { cancelled = true; } }));
    const fetcher = vi.fn(async () => response) as typeof fetch;
    await expect(calendarHttp(context(fetcher), { url: "https://www.googleapis.com/calendar/v3/users/me/calendarList" }, 4)).rejects.toThrow(/bounded page/);
    expect(cancelled).toBe(true);
  });
  it("does not follow ordinary API credential redirects and detects Unicode-escaped credential reflection", async () => {
    const redirect = vi.fn(async () => new Response(null, { status: 302, headers: { location: "https://evil.invalid/steal" } })) as typeof fetch;
    await expect(calendarRestExecute("google", "calendars", {}, "id", context(redirect))).rejects.toThrow(/HTTP 302/); expect(redirect).toHaveBeenCalledTimes(1);
    const token = "synthetic-provider-access-not-real", escaped = token.replace(/./g, character => `\\u${character.charCodeAt(0).toString(16).padStart(4, "0")}`);
    const reflected = vi.fn(async () => new Response(`{"items":[{"summary":"${escaped}"}]}`, { headers: { "Content-Type": "application/json" } })) as typeof fetch;
    await expect(calendarRestExecute("google", "calendars", {}, "id", context(reflected))).rejects.toThrow(/reflected a credential/);
  });
  it("validates OAuth callback endpoint, duplicates, state and token scopes", () => {
    const start = calendarOAuthStart({ provider: "google", clientId: "fixture-client", readOnly: true });
    const uri = "http://127.0.0.1:45678/oauth/calendar/callback", callback = new URL(uri); callback.searchParams.set("state", start.state); callback.searchParams.set("code", "fixture-code");
    expect(calendarOAuthCallback({ redirectUri: uri, callbackUrl: callback.href }, start.state)).toEqual({ code: "fixture-code", redirectUri: uri });
    for (const result of [ { redirectUri: uri.replace("127.0.0.1", "localhost"), callbackUrl: callback.href }, { redirectUri: uri, callbackUrl: `${callback.href}&code=second` }, { redirectUri: uri, callbackUrl: callback.href.replace("fixture-code", "fixture-code#error") }, { redirectUri: uri, callbackUrl: callback.href.replace(start.state, "漢".repeat(start.state.length)) } ]) expect(() => calendarOAuthCallback(result, start.state)).toThrow();
    expect(() => calendarToken({ access_token: "synthetic-token", token_type: "Bearer", expires_in: 60, scope: "unrelated" }, Date.now(), { provider: "google", clientId: "fixture", readOnly: true })).toThrow(/scopes/);
  });
  it("publishes closed schemas and one declared example per action, not private values/executed receipts", () => {
    const pack = declaredCalendarCapabilityPack(), schemas = calendarActionSchemas(); expect(pack.executedHostActions).toBe(false);
    expect(pack.sha256).toMatch(/^[0-9a-f]{64}$/); expect(calendarStableId("brain", "request")).toHaveLength(64);
    for (const action of Object.keys(schemas)) {
      expect(schemas[action]!.additionalProperties).toBe(false); expect(pack.records.some(record => record.action === action)).toBe(true);
      if (!["connections", "operation"].includes(action)) expect(schemas[action]!.required).toContain("expectedRevision");
      expect(schemas[action]!.properties).not.toHaveProperty("password"); expect(schemas[action]!.properties).not.toHaveProperty("endpoint");
    }
  });
});
