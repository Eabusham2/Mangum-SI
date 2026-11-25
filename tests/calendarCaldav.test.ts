import { mkdtemp, mkdir, realpath, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { calendarCaldavDiscover, calendarCaldavEndpoint, calendarCaldavExecute, calendarCaldavHref, calendarDavRows, calendarIcsEvent, calendarIcsSummary, parseCalendarXml, type CalendarCaldavContext } from "../src/main/calendarCaldav";
import { CalendarService } from "../src/main/calendarService";
import { SecureSecretStore } from "../src/main/secureSecretStore";
const DAV = "DAV:", CAL = "urn:ietf:params:xml:ns:caldav", endpoint = "https://caldav.icloud.com/", home = "https://p12-caldav.icloud.com/account/calendars/", selected = `${home}personal/`;
const password = "synthetic-app-specific-not-real", username = "synthetic@example.invalid";
const xml = (properties: string, href = "/", status = "HTTP/1.1 200 OK") => `<d:multistatus xmlns:d="DAV:" xmlns:c="${CAL}"><d:response><d:href>${href}</d:href><d:propstat><d:prop>${properties}</d:prop><d:status>${status}</d:status></d:propstat></d:response></d:multistatus>`;
const response = (text: string, status = 207, headers: Record<string, string> = {}) => new Response(text, { status, headers: { "Content-Type": "application/xml", ...headers } });
const event = { title: "Personal appointment", start: "2026-10-26T10:00:00-05:00", end: "2026-10-26T10:30:00-05:00", description: "Example", location: "Room 1" };
const timezone = ["BEGIN:VTIMEZONE", "TZID:America/Chicago", "BEGIN:STANDARD", "DTSTART:19701101T020000", "TZOFFSETFROM:-0500", "TZOFFSETTO:-0600",
  "RRULE:FREQ=YEARLY;BYMONTH=11;BYDAY=1SU", "END:STANDARD", "BEGIN:DAYLIGHT", "DTSTART:19700308T020000", "TZOFFSETFROM:-0600", "TZOFFSETTO:-0500",
  "RRULE:FREQ=YEARLY;BYMONTH=3;BYDAY=2SU", "RDATE:20270314T020000", "END:DAYLIGHT", "END:VTIMEZONE"].join("\r\n");
const zonedAppointment = (timezoneFirst = true): string => {
  const appointment = ["BEGIN:VEVENT", "UID:personal-appointment@omni.local", "SUMMARY:Personal appointment", "DTSTART;TZID=America/Chicago:20261026T100000",
    "DTEND;TZID=America/Chicago:20261026T103000", "SEQUENCE:2", "END:VEVENT"].join("\r\n");
  return ["BEGIN:VCALENDAR", "VERSION:2.0", ...(timezoneFirst ? [timezone, appointment] : [appointment, timezone]), "END:VCALENDAR", ""].join("\r\n");
};
const ctx = (fetcher: typeof fetch): CalendarCaldavContext => ({ fetch: fetcher, signal: new AbortController().signal, assertCurrent: vi.fn(async () => undefined), beforeEffect: vi.fn(async () => undefined), endpoint, username, password });
const roots: string[] = [], services: CalendarService[] = [];
afterEach(async () => { for (const service of services.splice(0)) await service.shutdown(); for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });

describe("iCloud/CalDAV protocol (synthetic XML/ICS/network only)", () => {
  it("discovers principal and home from namespace-aware DAV, including trusted iCloud partition redirects", async () => {
    const fetcher = vi.fn(async (input, init) => {
      const url = String(input); expect(init?.method).toBe("PROPFIND"); expect(init?.redirect).toBe("manual");
      expect(new Headers(init?.headers).get("Authorization")).toBe(`Basic ${Buffer.from(`${username}:${password}`).toString("base64")}`);
      if (url === endpoint) return new Response(null, { status: 301, headers: { location: "https://p12-caldav.icloud.com/" } });
      if (url === "https://p12-caldav.icloud.com/") return response(xml("<d:current-user-principal><d:href>/account/principal/</d:href></d:current-user-principal>"));
      expect(url).toBe("https://p12-caldav.icloud.com/account/principal/"); return response(xml("<c:calendar-home-set><d:href>/account/calendars/</d:href></c:calendar-home-set>"));
    }) as typeof fetch;
    expect(await calendarCaldavDiscover(ctx(fetcher))).toBe(home); expect(fetcher).toHaveBeenCalledTimes(3);
  });
  it("rejects credential redirects to other hosts and caps trusted redirect loops", async () => {
    const evil = vi.fn(async () => new Response(null, { status: 302, headers: { location: "https://icloud.com.evil.invalid/account" } })) as typeof fetch;
    await expect(calendarCaldavDiscover(ctx(evil))).rejects.toThrow(/boundary/); expect(evil).toHaveBeenCalledTimes(1);
    const loop = vi.fn(async () => new Response(null, { status: 307, headers: { location: endpoint } })) as typeof fetch;
    await expect(calendarCaldavDiscover(ctx(loop))).rejects.toThrow(/HTTP 307/); expect(loop).toHaveBeenCalledTimes(4);
  });
  it("decodes valid ampersands without rejecting normal names and ignores failed DAV properties", () => {
    const rows = calendarDavRows(xml("<d:displayname>Research &amp; Planning</d:displayname><c:calendar-description>One &#38; two</c:calendar-description>"));
    expect(rows[0]!.properties.get(`{${DAV}}displayname`)!.text).toBe("Research & Planning"); expect(rows[0]!.properties.get(`{${CAL}}calendar-description`)!.text).toBe("One & two");
    expect(calendarDavRows(xml("<d:displayname>Not granted</d:displayname>", "/", "HTTP/1.1 404 Not Found"))[0]!.properties.size).toBe(0);
    for (const invalid of ["<!DOCTYPE x [<!ENTITY ext SYSTEM 'https://evil.invalid'>]><x/>", "<d:x xmlns:d='DAV:'>&unknown;</d:x>", "<d:x xmlns:d='DAV:'>bare & text</d:x>", "<d:x xmlns:d='DAV:'><d:y></d:x>", "<x/><y/>"]) expect(() => parseCalendarXml(invalid)).toThrow();
  });
  it("accepts default iCloud HTTPS but never model path escapes, credential URLs or different custom origins", () => {
    expect(calendarCaldavEndpoint()).toBe(endpoint);
    for (const url of ["http://caldav.icloud.com/", "https://user:pass@caldav.icloud.com/", "https://caldav.icloud.com/?token=private"]) expect(() => calendarCaldavEndpoint(url)).toThrow();
    expect(calendarCaldavHref("one.ics", endpoint, selected, selected)).toBe(`${selected}one.ics`);
    for (const url of ["../other.ics", "https://p12-caldav.icloud.com/unrelated.ics", `${selected}%2e%2e%2fother.ics`, "https://evil.invalid/one.ics"]) expect(() => calendarCaldavHref(url, endpoint, selected, selected)).toThrow();
    expect(() => calendarCaldavHref("https://other.example.invalid/home/", "https://calendar.example.invalid/")).toThrow(/boundary/);
  });
  it("writes escaped/folded Unicode iCalendar without allowing new properties/components", () => {
    const input = { ...event, title: `Research & Planning; ${"界".repeat(60)}`, description: "Line one\nEND:VEVENT\nBEGIN:VTODO\\,;" };
    const body = calendarIcsEvent(input, "fixture@omni.local", Date.parse("2026-10-25T00:00:00Z"));
    expect(body).toContain("DESCRIPTION:Line one\\nEND:VEVENT\\nBEGIN:VTODO\\\\\\,\\;");
    expect(body.match(/^BEGIN:VEVENT$/gm)).toHaveLength(1); expect(body).not.toContain("\nBEGIN:VTODO\r\n");
    for (const line of body.split("\r\n")) expect(Buffer.byteLength(line)).toBeLessThanOrEqual(75);
    expect(calendarIcsSummary(body)).toMatchObject({ title: input.title, description: input.description, start: "20261026T150000Z", end: "20261026T153000Z" });
  });
  it("edits simple iCalendar preserving UID/custom metadata and clearing text, but rejects recurrence/meeting/alarm", () => {
    const original = calendarIcsEvent(event, "retained-uid@omni.local", Date.now()).replace("SEQUENCE:0", "SEQUENCE:4\r\nX-CUSTOM-METADATA:Retain this");
    const changed = calendarIcsEvent({ ...event, description: "", location: "" }, "ignored-new-uid", Date.now(), original);
    expect(changed).toContain("UID:retained-uid@omni.local"); expect(changed).toContain("X-CUSTOM-METADATA:Retain this"); expect(changed).toContain("SEQUENCE:5"); expect(calendarIcsSummary(changed)).toMatchObject({ description: "", location: "" });
    for (const extra of ["RRULE:FREQ=DAILY", "ATTENDEE:mailto:test@example.invalid", "BEGIN:VALARM\r\nEND:VALARM"]) expect(() => calendarIcsEvent(event, "uid", Date.now(), original.replace("END:VEVENT", `${extra}\r\nEND:VEVENT`))).toThrow(/simple/);
  });
  it("keeps timezone recurrence separate from one-off appointments and preserves timezone definitions during edits", () => {
    for (const timezoneFirst of [true, false]) {
      const original = zonedAppointment(timezoneFirst);
      expect(calendarIcsSummary(original)).toMatchObject({ title: event.title, uid: "personal-appointment@omni.local",
        start: "20261026T100000", end: "20261026T103000", recurring: false, eventCount: 1 });
      const changed = calendarIcsEvent({ ...event, title: "Moved appointment" }, "ignored", Date.now(), original);
      expect(changed).toContain(timezone); expect(changed).toContain("UID:personal-appointment@omni.local"); expect(changed).toContain("SEQUENCE:3");
      expect(calendarIcsSummary(changed)).toMatchObject({ title: "Moved appointment", start: "20261026T150000Z", end: "20261026T153000Z", recurring: false, eventCount: 1 });
    }
  });
  it("still rejects actual event recurrence, meetings, nested alarms and multiple events alongside a timezone", () => {
    const original = zonedAppointment();
    for (const recurrence of ["RRULE:FREQ=DAILY", "RDATE;TZID=America/Chicago:20261027T100000", "EXDATE;TZID=America/Chicago:20261027T100000", "RECURRENCE-ID;TZID=America/Chicago:20261026T100000"]) {
      const recurring = original.replace("END:VEVENT", `${recurrence}\r\nEND:VEVENT`);
      expect(calendarIcsSummary(recurring)).toMatchObject({ recurring: true, eventCount: 1 });
      expect(() => calendarIcsEvent(event, "uid", Date.now(), recurring)).toThrow(/simple/);
    }
    for (const extra of ["ATTENDEE:mailto:test@example.invalid", "ORGANIZER:mailto:test@example.invalid", "BEGIN:VALARM\r\nDESCRIPTION:Do not replace the event description\r\nEND:VALARM"]) {
      expect(() => calendarIcsEvent(event, "uid", Date.now(), original.replace("END:VEVENT", `${extra}\r\nEND:VEVENT`))).toThrow(/simple/);
    }
    const multiple = original.replace("END:VCALENDAR", "BEGIN:VEVENT\r\nUID:second\r\nEND:VEVENT\r\nEND:VCALENDAR");
    expect(calendarIcsSummary(multiple)).toMatchObject({ eventCount: 2 });
    expect(() => calendarIcsEvent(event, "uid", Date.now(), multiple)).toThrow(/simple/);
  });
  it("updates and deletes nonrecurring timezone-qualified CalDAV events after an exact ETag check", async () => {
    const body = zonedAppointment(), requests: Array<{ method: string; headers: Headers; body: string }> = [];
    const fetcher = vi.fn(async (_url, init) => {
      requests.push({ method: String(init?.method), headers: new Headers(init?.headers), body: String(init?.body ?? "") });
      return init?.method === "GET" ? new Response(body, { headers: { "Content-Type": "text/calendar", etag: '"v1"' } })
        : new Response(null, { status: init?.method === "DELETE" ? 204 : 201, headers: { etag: '"v2"' } });
    }) as typeof fetch;
    const credential = { kind: "caldav" as const, home, password }, context = ctx(fetcher);
    await calendarCaldavExecute("update", { calendarId: selected, eventId: `${selected}one.ics`, etag: '"v1"', event }, "ignored", credential, context, Date.now());
    expect(requests.at(-1)).toMatchObject({ method: "PUT" }); expect(requests.at(-1)!.body).toContain(timezone);
    expect(requests.at(-1)!.headers.get("If-Match")).toBe('"v1"');
    await expect(calendarCaldavExecute("delete", { calendarId: selected, eventId: `${selected}one.ics`, etag: '"v1"' }, "ignored", credential, context, Date.now()))
      .resolves.toMatchObject({ deleted: true, eventId: `${selected}one.ics` });
    expect(requests.map(request => request.method)).toEqual(["GET", "PUT", "GET", "DELETE"]);
    expect(requests.at(-1)!.headers.get("If-Match")).toBe('"v1"'); expect(context.beforeEffect).toHaveBeenCalledTimes(2);
  });
  it("lists calendars and time-filtered event objects with exact collection containment and actual ETags", async () => {
    const body = calendarIcsEvent(event, "test@omni.local", Date.now());
    const fetcher = vi.fn(async (_url, init) => init?.method === "PROPFIND"
      ? response(xml("<d:resourcetype><c:calendar/></d:resourcetype><d:displayname>Research &amp; Planning</d:displayname>", "/account/calendars/personal/"))
      : response(xml(`<d:getetag>"v1"</d:getetag><c:calendar-data><![CDATA[${body}]]></c:calendar-data>`, "/account/calendars/personal/one.ics"))) as typeof fetch;
    const credential = { kind: "caldav" as const, home, password };
    expect(await calendarCaldavExecute("calendars", {}, "id", credential, ctx(fetcher), Date.now())).toMatchObject({ items: [{ id: selected, title: "Research & Planning" }] });
    expect(await calendarCaldavExecute("events", { calendarId: selected, timeMin: "2026-10-26T00:00:00Z", timeMax: "2026-10-27T00:00:00Z" }, "id", credential, ctx(fetcher), Date.now())).toMatchObject({ items: [{ id: `${selected}one.ics`, etag: '"v1"', title: event.title }], truncated: false });
    expect(String(vi.mocked(fetcher).mock.calls.at(-1)![1]?.body)).toContain('start="20261026T000000Z" end="20261027T000000Z"');
  });
  it("creates with If-None-Match and stable UID, then requires fresh ETag for update/delete without redirects", async () => {
    const body = calendarIcsEvent(event, "existing@omni.local", Date.now()), requests: Array<{ method: string; headers: Headers; body: string }> = [];
    const fetcher = vi.fn(async (_url, init) => {
      requests.push({ method: String(init?.method), headers: new Headers(init?.headers), body: String(init?.body ?? "") });
      return init?.method === "GET" ? new Response(body, { headers: { "Content-Type": "text/calendar", etag: '"v1"' } }) : new Response(null, { status: init?.method === "DELETE" ? 204 : 201, headers: { etag: '"v2"' } });
    }) as typeof fetch;
    const credential = { kind: "caldav" as const, home, password }, context = ctx(fetcher);
    expect(await calendarCaldavExecute("create", { calendarId: selected, event }, "stableid", credential, context, Date.now())).toMatchObject({ event: { id: `${selected}stableid.ics`, uid: "stableid@omni.local" } });
    expect(requests[0]!.headers.get("If-None-Match")).toBe("*");
    await calendarCaldavExecute("update", { calendarId: selected, eventId: `${selected}one.ics`, etag: '"v1"', event }, "ignored", credential, context, Date.now());
    expect(requests.at(-1)!.headers.get("If-Match")).toBe('"v1"'); expect(requests.at(-1)!.body).toContain("UID:existing@omni.local");
    await calendarCaldavExecute("delete", { calendarId: selected, eventId: `${selected}one.ics`, etag: '"v1"' }, "ignored", credential, context, Date.now()); expect(requests.at(-1)!.method).toBe("DELETE");
    const count = requests.length; await expect(calendarCaldavExecute("delete", { calendarId: selected, eventId: `${selected}one.ics`, etag: '"different"' }, "id", credential, context, Date.now())).rejects.toThrow(/changed/); expect(requests).toHaveLength(count + 1);
  });
  it("holds CalDAV disconnected after save, verifies only explicit connect, and clears its app password on disconnect", async () => {
    const root = await realpath(await mkdtemp(join(tmpdir(), "omni-calendar-caldav-"))); roots.push(root); const brain = join(root, "brain"); await mkdir(brain);
    const secrets = new SecureSecretStore(join(root, "secrets.json"), { available: () => false, encrypt: value => Buffer.from(value), decrypt: value => value.toString() });
    const fetcher = vi.fn(async () => response(xml(`<c:calendar-home-set><d:href>${home}</d:href></c:calendar-home-set>`))) as typeof fetch;
    const service = new CalendarService(join(root, "calendar.sqlite3"), secrets, { authorize: vi.fn(async () => { throw new Error("No OAuth for CalDAV"); }), fetch: fetcher, brainRoot: async () => brain }); services.push(service); await service.initialize();
    const saved = await service.save({ id: "icloud", expectedRevision: 0, provider: "caldav", label: "Synthetic iCloud", enabled: true, readOnly: true, username, password });
    expect(saved).toMatchObject({ connected: false, endpoint }); expect(fetcher).not.toHaveBeenCalled(); expect(await service.connect("icloud", 1)).toMatchObject({ connected: true, revision: 2 });
    expect(JSON.stringify(await service.list())).not.toContain(password);
    expect(await service.save({ id: "icloud", expectedRevision: 2, provider: "caldav", label: "Same account", enabled: true, readOnly: true, username })).toMatchObject({ connected: true, revision: 3 });
    await service.disconnect("icloud", 3); const count = vi.mocked(fetcher).mock.calls.length; await expect(service.connect("icloud", 4)).rejects.toThrow(/app-specific password/); expect(fetcher).toHaveBeenCalledTimes(count);
  });
  it("withholds reflected app passwords before decoded XML becomes task data", async () => {
    const fetcher = vi.fn(async () => response(xml(`<d:displayname>${password}</d:displayname>`))) as typeof fetch;
    await expect(calendarCaldavDiscover(ctx(fetcher))).rejects.toThrow(/reflected a credential/);
  });
});
