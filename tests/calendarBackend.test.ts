import { createHash } from "node:crypto";
import { mkdtemp, mkdir, readFile, realpath, rm, symlink } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { CalendarConnectionSave, CalendarToolResult } from "../src/shared/calendar";
import { CalendarService, type CalendarServiceOptions } from "../src/main/calendarService";
import { SecureSecretStore } from "../src/main/secureSecretStore";
import { calendarOAuthScopes, type CalendarAuthorizationRequest, type CalendarAuthorizationResult } from "../src/main/calendarOAuth";
import { calendarStableId } from "../src/main/calendarProvider";
import { calendarIcsSummary } from "../src/main/calendarCaldav";

const roots: string[] = [], services: CalendarService[] = [];
afterEach(async () => { for (const service of services.splice(0)) await service.shutdown(); for (const root of roots.splice(0)) await rm(root, { force: true, recursive: true }); });
const ACCESS = "synthetic-calendar-access-not-real", REFRESH = "synthetic-calendar-refresh-not-real", NEW_ACCESS = "synthetic-calendar-refreshed-not-real";
const json = (value: unknown, status = 200) => new Response(JSON.stringify(value), { status, headers: { "Content-Type": "application/json" } });
const policy = () => ({ assertCurrent: vi.fn(async () => undefined) });
const event = { title: "Synthetic appointment", start: "2026-10-26T10:00:00-05:00", end: "2026-10-26T10:30:00-05:00" };
const settings = (provider: "google" | "outlook" = "google", readOnly = true): CalendarConnectionSave => ({ id: "calendar-example", expectedRevision: 0, provider, label: "Synthetic account", enabled: true, readOnly, clientId: `synthetic-${provider}-client` });
async function fixture(provider: "google" | "outlook" = "google", readOnly = true) {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-calendar-backend-"))); roots.push(root);
  const brain = join(root, "brain"), path = join(root, "device", "calendar.sqlite3"); await mkdir(brain);
  const secrets = new SecureSecretStore(join(root, "device", "secrets.json"), { available: () => false, encrypt: value => Buffer.from(value), decrypt: value => value.toString() });
  let now = Date.parse("2026-10-25T00:00:00Z"), loseAck = false, responseStatus = 201, currentEvent: Record<string, unknown> = provider === "google" ? { id: "event-1", etag: '"etag-1"', summary: "Old title" } : { id: "event-1", "@odata.etag": 'W/"etag-1"', type: "singleInstance", subject: "Old title" };
  const tokens: URLSearchParams[] = [], writes: Array<{ url: string; method: string; body: unknown; headers: Headers }> = [];
  let authorization: URL | undefined, callbackWrong = false, reflect = false;
  const authorize = vi.fn(async (input: CalendarAuthorizationRequest): Promise<CalendarAuthorizationResult> => {
    authorization = new URL(input.authorizationUrl); const redirectUri = "http://127.0.0.1:49137/oauth/calendar/callback", callback = new URL(redirectUri);
    callback.searchParams.set("code", "synthetic-authorization-code"); callback.searchParams.set("state", callbackWrong ? "not-the-pending-state" : authorization.searchParams.get("state")!);
    return { callbackUrl: callback.href, redirectUri };
  });
  const fetcher = vi.fn(async (input: string | URL | Request, init?: RequestInit): Promise<Response> => {
    const url = new URL(String(input)), headers = new Headers(init?.headers); expect(init).toMatchObject({ redirect: "manual", credentials: "omit" });
    if (url.hostname === "oauth2.googleapis.com" || url.hostname === "login.microsoftonline.com") {
      const body = new URLSearchParams(String(init?.body)); tokens.push(body);
      if (body.get("grant_type") === "authorization_code") {
        expect(body.get("redirect_uri")).toBe("http://127.0.0.1:49137/oauth/calendar/callback");
        expect(createHash("sha256").update(body.get("code_verifier")!).digest("base64url")).toBe(authorization!.searchParams.get("code_challenge"));
      } else expect(body.get("refresh_token")).toBe(REFRESH);
      return json({ access_token: body.get("grant_type") === "refresh_token" ? NEW_ACCESS : ACCESS, refresh_token: REFRESH, token_type: "Bearer", expires_in: 3600,
        scope: calendarOAuthScopes({ provider, readOnly }).join(" ") });
    }
    expect(url.origin).toBe(provider === "google" ? "https://www.googleapis.com" : "https://graph.microsoft.com");
    expect(headers.get("Authorization")).toMatch(/^Bearer synthetic-calendar-(?:access|refreshed)-not-real$/);
    if (init?.method !== "GET") {
      writes.push({ url: url.href, method: String(init?.method), body: init?.body ? JSON.parse(String(init.body)) : null, headers });
      if (loseAck) throw new Error("Synthetic acknowledgement lost");
      if (responseStatus >= 400) return json({}, responseStatus);
      if (init?.method === "DELETE") return new Response(null, { status: 204 });
      return json({ ...currentEvent, ...(init?.body ? JSON.parse(String(init.body)) : {}) }, responseStatus);
    }
    if (reflect) return json({ items: [{ id: "bad", summary: ACCESS }] });
    if (url.pathname.endsWith("/events/event-1")) return json(currentEvent);
    return json(provider === "google" ? { items: [{ id: "primary", summary: "Calendar one" }] } : { value: [{ id: "default", name: "Calendar one" }] });
  });
  const options: CalendarServiceOptions = { authorize, fetch: fetcher as typeof fetch, now: () => now,
    brainRoot: async id => { if (id !== "brain") throw new Error("Wrong synthetic owner"); return brain; }, admit: vi.fn(async () => undefined), reserveWrite: vi.fn(async () => undefined) };
  const service = new CalendarService(path, secrets, options); services.push(service); await service.initialize();
  const connect = async () => { await service.save(settings(provider, readOnly)); return service.connect("calendar-example", 1); };
  const execute = (action: string, args: Record<string, unknown>, request = `request-${action}`, context = policy(), signal = new AbortController().signal) => service.execute("brain", action, args, request, signal, context);
  const args = () => ({ connectionId: "calendar-example", expectedRevision: 2 });
  return { root, brain, path, secrets, service, options, authorize, fetcher, tokens, writes, connect, execute, args, authorization: () => authorization,
    advance: (value: number) => { now += value; }, wrongCallback: () => { callbackWrong = true; }, loseAck: () => { loseAck = true; }, status: (value: number) => { responseStatus = value; },
    currentEvent: (value: Record<string, unknown>) => { currentEvent = value; }, reflect: () => { reflect = true; } };
}

describe("Calendar account service (fake OAuth/provider only; no real accounts or brains)", () => {
  it("summarizes one CalDAV event without borrowing fields from recurrence overrides", () => {
    const master = ["BEGIN:VEVENT", "UID:team", "SUMMARY:Weekly sync", "DTSTART:20261201T090000Z",
      "DTEND:20261201T093000Z", "RRULE:FREQ=WEEKLY", "END:VEVENT"];
    const override = ["BEGIN:VEVENT", "UID:team", "RECURRENCE-ID:20261208T090000Z", "SUMMARY:Rescheduled",
      "LOCATION:Annex", "DTSTART:20261208T150000Z", "END:VEVENT"];
    const calendar = (...events: string[][]) => ["BEGIN:VCALENDAR", "VERSION:2.0", ...events.flat(), "END:VCALENDAR"].join("\r\n");
    for (const source of [calendar(master, override), calendar(override, master)]) {
      expect(calendarIcsSummary(source)).toMatchObject({ title: "Weekly sync", start: "20261201T090000Z",
        end: "20261201T093000Z", location: "", eventCount: 2, recurring: true, calendarData: source });
    }
    const cancelled = ["BEGIN:VEVENT", "UID:team", "RECURRENCE-ID:20261215T090000Z", "STATUS:CANCELLED", "END:VEVENT"];
    expect(calendarIcsSummary(calendar(override, cancelled))).toMatchObject({ title: "Rescheduled", start: "20261208T150000Z",
      end: undefined, location: "Annex", eventCount: 2, recurring: true });
  });
  it("saves trusted client settings without connecting, and defaults are explicit read-only", async () => {
    const f = await fixture(); expect(await f.service.list()).toEqual([]);
    const saved = await f.service.save(settings()); expect(saved).toMatchObject({ connected: false, readOnly: true, revision: 1, credentialPersistence: "session" });
    expect(f.authorize).not.toHaveBeenCalled(); expect(f.fetcher).not.toHaveBeenCalled();
    await expect(f.service.save({ ...settings(), expectedRevision: 0 })).rejects.toThrow(/revision/);
    await expect(f.service.save({ ...settings(), expectedRevision: 1, endpoint: "https://evil.invalid" })).rejects.toThrow(/fixed provider/);
    await expect(f.execute("connect", {}, "model-cannot-connect")).rejects.toThrow(/Unsupported/);
  });
  it("uses Google PKCE + exact ephemeral loopback and never exposes credentials to settings/history", async () => {
    const f = await fixture(); expect(await f.connect()).toMatchObject({ connected: true, revision: 2 });
    expect(f.authorization()!.origin).toBe("https://accounts.google.com"); expect(f.authorization()!.searchParams.get("access_type")).toBe("offline");
    expect(f.authorization()!.searchParams.get("code_challenge_method")).toBe("S256");
    expect(JSON.stringify(await f.service.list())).not.toContain(ACCESS); expect((await readFile(f.path)).includes(Buffer.from(REFRESH))).toBe(false);
    const result = await f.execute("calendars", f.args()); expect(result).toMatchObject({ format: "omni-calendar", untrustedTaskData: true, data: { items: [{ id: "primary" }] } });
    expect(f.fetcher.mock.calls.at(-1)![0]).toBe("https://www.googleapis.com/calendar/v3/users/me/calendarList?maxResults=100");
  });
  it("supports Microsoft delegated calendars through fixed Graph/OAuth routes", async () => {
    const f = await fixture("outlook"); await f.connect(); expect(f.authorization()!.href).toContain("https://login.microsoftonline.com/common/oauth2/v2.0/authorize");
    expect(f.authorization()!.searchParams.get("scope")).toContain("Calendars.Read");
    const result = await f.execute("events", { ...f.args(), calendarId: "default", timeMin: "2026-10-26T00:00:00-05:00", timeMax: "2026-10-27T00:00:00-05:00" });
    expect(result).toMatchObject({ provider: "outlook", data: { items: [{ id: "default" }] } });
    const url = new URL(String(f.fetcher.mock.calls.at(-1)![0])); expect(url.pathname).toBe("/v1.0/me/calendars/default/calendarView"); expect(url.searchParams.get("startDateTime")).toBe("2026-10-26T00:00:00-05:00");
  });
  it("rejects wrong OAuth state before token exchange and cannot resurrect a cancelled callback", async () => {
    const f = await fixture(); await f.service.save(settings()); f.wrongCallback(); await expect(f.service.connect("calendar-example", 1)).rejects.toThrow(/state\/callback/); expect(f.fetcher).not.toHaveBeenCalled();
    let release!: (value: CalendarAuthorizationResult) => void, pendingInput: CalendarAuthorizationRequest | undefined;
    f.authorize.mockImplementation(async input => { pendingInput = input; return new Promise(resolve => { release = resolve; }); });
    const pending = f.service.connect("calendar-example", 1), rejected = expect(pending).rejects.toThrow(/cancelled/);
    await vi.waitFor(() => expect(pendingInput).toBeDefined()); await f.service.cancelConnect("calendar-example");
    const redirectUri = "http://127.0.0.1:49137/oauth/calendar/callback", callback = new URL(redirectUri); callback.searchParams.set("code", "late"); callback.searchParams.set("state", new URL(pendingInput!.authorizationUrl).searchParams.get("state")!);
    release({ callbackUrl: callback.href, redirectUri }); await rejected; expect((await f.service.list())[0]!.connected).toBe(false); expect(f.fetcher).not.toHaveBeenCalled();
  });
  it("refreshes only inside an authorized operation and uses the rotated bearer", async () => {
    const f = await fixture(); await f.connect(); f.advance(3590_000); expect(f.tokens).toHaveLength(1);
    await f.execute("calendars", f.args()); expect(f.tokens).toHaveLength(2); expect(f.tokens[1]!.get("grant_type")).toBe("refresh_token");
    expect(new Headers(f.fetcher.mock.calls.at(-1)![1]?.headers).get("Authorization")).toBe(`Bearer ${NEW_ACCESS}`);
  });
  it("requires current connection revision, rejects model credentials, and clears mismatched account grants", async () => {
    const f = await fixture(); await f.connect(); const count = f.fetcher.mock.calls.length;
    await expect(f.execute("calendars", { ...f.args(), expectedRevision: 1 })).rejects.toThrow(/revision/);
    await expect(f.execute("calendars", { ...f.args(), accessToken: "anything" })).rejects.toThrow(/unsupported/);
    expect(f.fetcher).toHaveBeenCalledTimes(count);
    await f.service.save({ ...settings(), expectedRevision: 2, label: "Renamed only" }); expect((await f.service.list())[0]!.connected).toBe(true);
    await f.service.save({ ...settings(), expectedRevision: 3, clientId: "changed-client" }); expect((await f.service.list())[0]!.connected).toBe(false);
    await expect(f.execute("calendars", { ...f.args(), expectedRevision: 4 })).rejects.toThrow(/Connect this calendar/);
  });
  it("read-only connections reject writes before any provider request", async () => {
    const f = await fixture(); await f.connect(); const count = f.fetcher.mock.calls.length;
    await expect(f.execute("create", { ...f.args(), calendarId: "primary", event })).rejects.toThrow(/read-only/); expect(f.fetcher).toHaveBeenCalledTimes(count);
  });
  it("creates deterministic personal Google events, retains safe receipts, and never replays after unload", async () => {
    const f = await fixture("google", false); await f.connect(); const request = { ...f.args(), calendarId: "primary", event };
    const result = await f.execute("create", request, "create-once"); expect(result).toMatchObject({ data: { state: "complete", dispatched: true } });
    expect(f.writes[0]).toMatchObject({ method: "POST", body: { id: calendarStableId("brain", "create-once"), summary: event.title, start: { dateTime: event.start }, end: { dateTime: event.end } } });
    expect(new URL(f.writes[0]!.url).searchParams.get("sendUpdates")).toBe("none");
    const receipt = await readFile(join(f.brain, "calendar-operations", `${calendarStableId("brain", "create-once")}.json`), "utf8");
    expect(JSON.parse(receipt)).toMatchObject({ brainId: "brain", authority: "historical-not-live" }); expect(receipt).not.toContain(ACCESS); expect(receipt).not.toContain(REFRESH);
    await f.service.forget("brain"); expect(await f.execute("create", request, "create-once")).toEqual(result); expect(f.writes).toHaveLength(1);
    await expect(f.execute("create", { ...request, event: { ...event, title: "Different" } }, "create-once")).rejects.toThrow(/different operands/);
  });
  it("creates Graph events with transaction identity and exact UTC instants without hidden attendees", async () => {
    const f = await fixture("outlook", false); await f.connect(); await f.execute("create", { ...f.args(), calendarId: "default", event }, "graph-create");
    expect(f.writes[0]!.body).toMatchObject({ subject: event.title, transactionId: calendarStableId("brain", "graph-create"), start: { dateTime: "2026-10-26T15:00:00.000", timeZone: "UTC" } });
    expect(f.writes[0]!.body).not.toHaveProperty("attendees");
  });
  it("retains uncertain lost acknowledgements across service restart and refuses automatic retry", async () => {
    const f = await fixture("google", false); await f.connect(); f.loseAck(); const request = { ...f.args(), calendarId: "primary", event };
    await expect(f.execute("create", request, "lost-write")).rejects.toMatchObject({ output: { data: { state: "uncertain", dispatched: true } } });
    const resumed = new CalendarService(f.path, f.secrets, f.options); services.push(resumed); await resumed.initialize();
    expect(await resumed.execute("brain", "create", request, "lost-write", new AbortController().signal, policy())).toMatchObject({ data: { state: "uncertain" } });
    expect(f.writes).toHaveLength(1); expect(await f.execute("operation", { requestId: "lost-write" }, "review-lost")).toMatchObject({ data: { state: "uncertain" } });
  });
  it("keeps the dispatched identity non-replayable even when its result admission lease is lost", async () => {
    const f = await fixture("google", false); await f.connect(); let leaseLost = false;
    f.options.admit = async () => { if (leaseLost) throw new Error("Synthetic transfer lease ended"); };
    const original = f.options.fetch!;
    f.options.fetch = (async (url, init) => { const response = await original(url, init); if (init?.method === "POST") leaseLost = true; return response; }) as typeof fetch;
    const request = { ...f.args(), calendarId: "primary", event };
    await expect(f.execute("create", request, "lost-lease")).rejects.toThrow(/transfer lease ended/);
    expect(await f.execute("operation", { requestId: "lost-lease" }, "inspect-lost-lease")).toMatchObject({ data: { state: "uncertain", dispatched: true } });
    await f.service.forget("brain"); leaseLost = false;
    expect(await f.execute("create", request, "lost-lease")).toMatchObject({ data: { state: "uncertain" } }); expect(f.writes).toHaveLength(1);
  });
  it("uses exact conditional ETags and records definitive412 without resubmitting", async () => {
    const f = await fixture("google", false); await f.connect(); f.status(412);
    const request = { ...f.args(), calendarId: "primary", eventId: "event-1", event, etag: '"etag-1"' };
    await expect(f.execute("update", request, "stale-update")).rejects.toMatchObject({ output: { data: { state: "failed" } } });
    expect(f.writes[0]!.headers.get("If-Match")).toBe('"etag-1"'); expect(f.writes[0]!.method).toBe("PATCH");
    expect(await f.execute("update", request, "stale-update")).toMatchObject({ data: { state: "failed" } }); expect(f.writes).toHaveLength(1);
    await expect(f.execute("delete", { ...f.args(), calendarId: "primary", eventId: "event-1", etag: "*" }, "wildcard")).rejects.toThrow(/exact ETag/);
  });
  it("refuses mutation of recurring/meeting events and any ETag changed during pre-read", async () => {
    const f = await fixture("google", false); await f.connect();
    const base = { ...f.args(), calendarId: "primary", eventId: "event-1", etag: '"etag-1"' };
    f.currentEvent({ id: "event-1", etag: '"etag-1"', attendees: [{ email: "fixture@example.invalid" }] });
    await expect(f.execute("delete", base, "meeting-delete")).rejects.toMatchObject({ output: { data: { state: "failed", dispatched: false } } });
    f.currentEvent({ id: "event-1", etag: '"etag-1"', recurrence: ["RRULE:FREQ=DAILY"] });
    await expect(f.execute("update", { ...base, event }, "recurrence-update")).rejects.toThrow(/did not complete/);
    f.currentEvent({ id: "event-1", etag: '"changed"' }); await expect(f.execute("delete", base, "etag-changed")).rejects.toThrow(/did not complete/); expect(f.writes).toHaveLength(0);
  });
  it("withholds reflected tokens and revoked owner results before they become task data", async () => {
    const f = await fixture(); await f.connect(); f.reflect(); await expect(f.execute("calendars", f.args())).rejects.toThrow(/reflected a credential/);
    const guard = policy(); let allowed = true; guard.assertCurrent = vi.fn(async () => { if (!allowed) throw new Error("Synthetic owner revoked"); });
    const original = f.options.fetch!; f.options.fetch = (async (url, init) => { const response = await original(url, init); allowed = false; return response; }) as typeof fetch;
    await expect(f.execute("calendars", f.args(), "revoked-read", guard)).rejects.toThrow(/owner revoked/);
  });
  it("disconnect and removal clear local credentials, retain tombstone revisions and never revoke remotely", async () => {
    const f = await fixture(); await f.connect(); const count = f.fetcher.mock.calls.length;
    expect(await f.service.disconnect("calendar-example", 2)).toMatchObject({ connected: false, revision: 3 }); expect(f.fetcher).toHaveBeenCalledTimes(count);
    await f.service.remove("calendar-example", 3); expect(await f.service.list()).toEqual([]);
    expect(await f.service.save(settings())).toMatchObject({ revision: 5 });
    await expect(f.service.connect("calendar-example", 1)).rejects.toThrow(/current enabled/);
  });
  it("refuses a symlinked receipt directory before provider effect dispatch", async () => {
    const f = await fixture("google", false); await f.connect(); const other = join(f.root, "outside"); await mkdir(other); await symlink(other, join(f.brain, "calendar-operations"));
    await expect(f.execute("create", { ...f.args(), calendarId: "primary", event }, "linked-receipt")).rejects.toThrow(/crossed a link/); expect(f.writes).toHaveLength(0);
  });
});
