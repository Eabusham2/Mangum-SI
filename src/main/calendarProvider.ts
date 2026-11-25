import { createHash } from "node:crypto";
import type { CalendarEventInput, CalendarProvider } from "../shared/calendar";

export const CALENDAR_RESPONSE_LIMIT = 8 * 1024 * 1024;
export const CALENDAR_GOOGLE_API = "https://www.googleapis.com/calendar/v3";
export const CALENDAR_GRAPH_API = "https://graph.microsoft.com/v1.0";
export interface CalendarHttpContext {
  fetch?: typeof fetch;
  signal: AbortSignal;
  assertCurrent(): Promise<void>;
  admit?(bytes: number): Promise<void>;
  /** Reject accidental credential reflection before task data/history can receive it. */
  sensitive?: readonly string[];
}
export interface CalendarHttpRequest {
  method?: string;
  url: string;
  headers?: Record<string, string>;
  body?: string;
}
export interface CalendarHttpResult { status: number; headers: Headers; text: string; url: string }
export class CalendarHttpError extends Error {
  constructor(readonly status: number, readonly location?: string) { super(`Calendar provider returned HTTP ${status}; no automatic retry or credential redirect occurred.`); this.name = "CalendarHttpError"; }
}
export function calendarRejectReflectedCredentials(text: string, sensitive: readonly string[] = []): void {
  for (const secret of sensitive.filter(Boolean)) {
    const variants = [secret, JSON.stringify(secret).slice(1, -1), encodeURIComponent(secret), secret.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&apos;")];
    if (variants.some(value => text.includes(value))) throw new Error("Calendar provider reflected a credential; its response was withheld from task data and learning.");
  }
}
export function calendarObject(value: unknown): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Calendar request must be an object.");
  return value as Record<string, unknown>;
}
export function calendarExact(value: Record<string, unknown>, keys: readonly string[]): void {
  if (Object.keys(value).some(key => !keys.includes(key))) throw new Error("Calendar request contains unsupported fields or caller-supplied credentials/endpoints.");
}
export function calendarText(value: unknown, label: string, maximum = 4096, multiline = false): string {
  if (typeof value !== "string" || !value.trim() || value.length > maximum || (multiline ? /[\0\u0001-\u0008\u000b\u000c\u000e-\u001f]/ : /[\u0000-\u001f\u007f]/).test(value)) throw new Error(`Invalid calendar ${label}.`);
  return value.trim();
}
export function calendarInteger(value: unknown, minimum = 0, maximum = Number.MAX_SAFE_INTEGER): number {
  if (!Number.isSafeInteger(value) || Number(value) < minimum || Number(value) > maximum) throw new Error("Calendar revision/range must be an exact supported integer.");
  return Number(value);
}
export function calendarId(value: unknown): string {
  const text = calendarText(value, "connection id", 128);
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(text)) throw new Error("Invalid calendar connection id.");
  return text;
}
const DATE = /^\d{4}-\d{2}-\d{2}$/;
const INSTANT = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?(?:Z|[+-]\d{2}:\d{2})$/;
export function calendarDate(value: unknown, allDay = false): string {
  const text = calendarText(value, allDay ? "date" : "time with an explicit UTC offset", 80);
  if (!(allDay ? DATE : INSTANT).test(text)) throw new Error("Calendar dates must be YYYY-MM-DD; timed events require seconds and an explicit UTC offset or Z.");
  if (!allDay && text.endsWith("-00:00")) throw new Error("An unknown -00:00 offset is not an explicit known calendar time offset.");
  const datePart = text.slice(0, 10), day = new Date(`${datePart}T00:00:00Z`);
  if (!Number.isFinite(day.getTime()) || day.toISOString().slice(0, 10) !== datePart || !Number.isFinite(Date.parse(allDay ? `${text}T00:00:00Z` : text))) throw new Error("Calendar date is not a real date/time.");
  if (!allDay) {
    const hour = Number(text.slice(11, 13)), minute = Number(text.slice(14, 16)), second = Number(text.slice(17, 19));
    const offset = text.endsWith("Z") ? undefined : text.slice(-6);
    if (hour > 23 || minute > 59 || second > 59 || offset && (Number(offset.slice(1, 3)) > 23 || Number(offset.slice(4)) > 59)) throw new Error("Calendar time or UTC offset is out of range.");
  }
  return text;
}
export function calendarEventInput(value: unknown): CalendarEventInput {
  const row = calendarObject(value);
  calendarExact(row, ["title", "start", "end", "allDay", "timeZone", "description", "location"]);
  if (row.allDay !== undefined && typeof row.allDay !== "boolean") throw new Error("Calendar allDay must be a boolean.");
  const allDay = row.allDay === true, start = calendarDate(row.start, allDay), end = calendarDate(row.end, allDay);
  if (Date.parse(end) <= Date.parse(start)) throw new Error("Calendar end must be after start; all-day end dates are exclusive.");
  const result: CalendarEventInput = { title: calendarText(row.title, "event title", 2048), start, end, allDay };
  if (row.description !== undefined) {
    if (typeof row.description !== "string" || row.description.length > 65536 || /[\0\u0001-\u0008\u000b\u000c\u000e-\u001f]/.test(row.description)) throw new Error("Invalid calendar description.");
    result.description = row.description;
  }
  if (row.location !== undefined) {
    if (typeof row.location !== "string" || row.location.length > 4096 || /[\u0000-\u001f\u007f]/.test(row.location)) throw new Error("Invalid calendar location.");
    result.location = row.location;
  }
  if (row.timeZone !== undefined) {
    result.timeZone = calendarText(row.timeZone, "IANA time zone", 128);
    try { new Intl.DateTimeFormat("en", { timeZone: result.timeZone }); } catch { throw new Error("Calendar timeZone must be a supported IANA zone."); }
  }
  return result;
}
export function calendarEtag(value: unknown): string {
  const result = calendarText(value, "exact event ETag", 1024);
  if (result === "*" || !/^(?:W\/)?"[^"\r\n]+"$/.test(result)) throw new Error("Use the exact ETag from a fresh event read, not a wildcard.");
  return result;
}
/** Bound complete response consumption, not only the initial response headers. */
export async function calendarHttp(context: CalendarHttpContext, request: CalendarHttpRequest, maximum = CALENDAR_RESPONSE_LIMIT): Promise<CalendarHttpResult> {
  const signal = AbortSignal.any([context.signal, AbortSignal.timeout(30_000)]);
  signal.throwIfAborted(); await context.assertCurrent(); signal.throwIfAborted();
  const response = await (context.fetch ?? fetch)(request.url, {
    method: request.method ?? "GET", headers: request.headers, body: request.body,
    redirect: "manual", credentials: "omit", signal
  });
  try {
    await context.assertCurrent(); signal.throwIfAborted();
    if (!response.ok) throw new CalendarHttpError(response.status, response.headers.get("location") ?? undefined);
    const length = response.headers.get("content-length");
    if (length && (!/^\d+$/.test(length) || Number(length) > maximum)) throw new Error("Calendar response exceeds the admitted bounded page.");
    const pieces: Uint8Array[] = []; let bytes = 0;
    if (response.body) {
      const reader = response.body.getReader();
      const abort = (): void => { void reader.cancel(signal.reason).catch(() => undefined); };
      signal.addEventListener("abort", abort, { once: true });
      try {
        for (;;) {
          signal.throwIfAborted(); const part = await reader.read(); signal.throwIfAborted();
          if (part.done) break;
          bytes += part.value.byteLength;
          if (bytes > maximum) throw new Error("Calendar response exceeds the admitted bounded page.");
          await context.admit?.(bytes * 8 + 65536); await context.assertCurrent(); signal.throwIfAborted(); pieces.push(part.value);
        }
      } finally { signal.removeEventListener("abort", abort); await reader.cancel().catch(() => undefined); reader.releaseLock(); }
    }
    await context.assertCurrent(); signal.throwIfAborted();
    const text = new TextDecoder("utf-8", { fatal: true }).decode(Buffer.concat(pieces));
    calendarRejectReflectedCredentials(text, context.sensitive);
    if (response.headers.get("content-type")?.includes("json")) {
      // Escaped Unicode can hide a reflected bearer token from a raw byte substring check.
      calendarRejectReflectedCredentials(JSON.stringify(JSON.parse(text || "{}")), context.sensitive);
    }
    return { status: response.status, headers: response.headers, text, url: request.url };
  } finally { if (!response.body?.locked) await response.body?.cancel().catch(() => undefined); }
}
export function calendarJson(response: CalendarHttpResult): Record<string, unknown> {
  return response.text ? calendarObject(JSON.parse(response.text)) : {};
}
export function calendarStableId(brainId: string, requestId: string): string {
  return createHash("sha256").update(`omni-calendar\0${brainId}\0${requestId}`).digest("hex");
}
export interface CalendarRemoteArguments {
  calendarId?: string; eventId?: string; event?: CalendarEventInput; etag?: string;
  timeMin?: string; timeMax?: string; pageToken?: string; limit?: number;
}
export interface CalendarProviderContext extends CalendarHttpContext {
  accessToken: string;
  beforeEffect(): Promise<void>;
}
function encodeId(value: string | undefined): string { return encodeURIComponent(calendarText(value, "resource id", 4096)); }
function graphPage(base: URL, token: string | undefined): URL {
  if (!token) return base;
  const page = new URL(calendarText(token, "page token", 16000));
  if (page.origin !== base.origin || page.pathname !== base.pathname || page.username || page.password || page.hash) throw new Error("Calendar continuation must remain on its exact provider route.");
  const allowed = new Set([...base.searchParams.keys(), "$skiptoken", "$skip"]);
  for (const key of page.searchParams.keys()) if (!allowed.has(key) || page.searchParams.getAll(key).length !== 1) throw new Error("Calendar continuation contains unsupported query operands.");
  for (const [key, value] of base.searchParams) if (page.searchParams.get(key) !== value) throw new Error("Calendar continuation changed its original read range or page size.");
  return page;
}
function googleEvent(input: CalendarEventInput): Record<string, unknown> {
  const time = (value: string) => input.allDay ? { date: value } : { dateTime: value, ...(input.timeZone ? { timeZone: input.timeZone } : {}) };
  return { summary: input.title, start: time(input.start), end: time(input.end),
    ...(input.description !== undefined ? { description: input.description } : {}), ...(input.location !== undefined ? { location: input.location } : {}) };
}
function graphEvent(input: CalendarEventInput): Record<string, unknown> {
  // UTC carries the exact requested instants without relying on Outlook's Windows/IANA mapping.
  if (input.allDay && !input.timeZone) throw new Error("Outlook all-day events require an explicit supported calendar timeZone; date-only values do not identify an instant.");
  const time = (value: string) => ({ dateTime: input.allDay ? `${value}T00:00:00` : new Date(value).toISOString().replace(/Z$/, ""), timeZone: input.allDay ? input.timeZone! : "UTC" });
  return { subject: input.title, start: time(input.start), end: time(input.end), isAllDay: input.allDay === true,
    ...(input.description !== undefined ? { body: { contentType: "text", content: input.description } } : {}),
    ...(input.location !== undefined ? { location: { displayName: input.location } } : {}) };
}
export async function calendarRestExecute(provider: Exclude<CalendarProvider, "caldav">, action: string, args: CalendarRemoteArguments, stableId: string, context: CalendarProviderContext): Promise<unknown> {
  const google = provider === "google", api = google ? CALENDAR_GOOGLE_API : CALENDAR_GRAPH_API;
  const calendarsRoute = google ? "/users/me/calendarList" : "/me/calendars";
  const eventsRoute = action === "calendars" ? "" : google ? `/calendars/${encodeId(args.calendarId)}/events` : `/me/calendars/${encodeId(args.calendarId)}/events`;
  const headers: Record<string, string> = { Authorization: `Bearer ${context.accessToken}`, Accept: "application/json", ...(google ? {} : { Prefer: 'outlook.body-content-type="text", outlook.timezone="UTC"' }) };
  let url: URL, method = "GET", body: string | undefined;
  if (action === "calendars") {
    url = new URL(`${api}${calendarsRoute}`); url.searchParams.set(google ? "maxResults" : "$top", "100");
  } else if (action === "events") {
    url = new URL(`${api}${google ? eventsRoute : eventsRoute.replace(/\/events$/, "/calendarView")}`);
    url.searchParams.set(google ? "timeMin" : "startDateTime", args.timeMin!); url.searchParams.set(google ? "timeMax" : "endDateTime", args.timeMax!);
    url.searchParams.set(google ? "maxResults" : "$top", String(args.limit ?? 100));
    if (google) { url.searchParams.set("singleEvents", "true"); url.searchParams.set("orderBy", "startTime"); }
  } else {
    url = new URL(`${api}${eventsRoute}${action === "create" ? "" : `/${encodeId(args.eventId)}`}`);
    if (action === "create") { method = "POST"; body = JSON.stringify(google ? { ...googleEvent(args.event!), id: stableId } : { ...graphEvent(args.event!), transactionId: stableId }); }
    else if (action === "update") { method = "PATCH"; headers["If-Match"] = args.etag!; body = JSON.stringify(google ? googleEvent(args.event!) : graphEvent(args.event!)); }
    else if (action === "delete") { method = "DELETE"; headers["If-Match"] = args.etag!; }
    else if (action !== "event") throw new Error("Unsupported calendar action.");
  }
  if (args.pageToken) {
    if (google) url.searchParams.set("pageToken", args.pageToken);
    else url = graphPage(url, args.pageToken);
  }
  if (body) headers["Content-Type"] = "application/json";
  if (["update", "delete"].includes(action)) {
    const current = await calendarHttp({ ...context, sensitive: [...context.sensitive ?? [], context.accessToken] }, { url: url.href,
      headers: { Authorization: headers.Authorization!, Accept: "application/json", ...(google ? {} : { Prefer: headers.Prefer! }) } });
    const event = calendarJson(current), etag = event[google ? "etag" : "@odata.etag"] ?? current.headers.get("etag");
    if (calendarEtag(etag) !== args.etag) throw new Error("Calendar event changed; read its current ETag before editing.");
    const attendeeList = event.attendees;
    const recurring = google ? event.recurrence !== undefined || event.recurringEventId !== undefined : event.type !== undefined && event.type !== "singleInstance";
    const special = google && event.eventType !== undefined && event.eventType !== "default";
    if (recurring || special || Array.isArray(attendeeList) && attendeeList.length > 0 || attendeeList !== undefined && !Array.isArray(attendeeList))
      throw new Error("Calendar edits/deletes support simple personal events only; edit recurring events, meetings and special event types in the calendar app.");
  }
  if (google && method !== "GET") url.searchParams.set("sendUpdates", "none");
  if (method !== "GET") await context.beforeEffect();
  const response = await calendarHttp({ ...context, sensitive: [...context.sensitive ?? [], context.accessToken, `Bearer ${context.accessToken}`] }, { url: url.href, method, headers, body });
  const data = calendarJson(response);
  if (action === "delete") return { deleted: true, eventId: args.eventId };
  if (action === "calendars" || action === "events") {
    const rawItems = data[google ? "items" : "value"];
    if (!Array.isArray(rawItems)) throw new Error("Calendar provider returned no result page.");
    if (rawItems.length > 1000) throw new Error("Calendar provider exceeded the bounded page item count.");
    const next = data[google ? "nextPageToken" : "@odata.nextLink"];
    if (next !== undefined && typeof next !== "string") throw new Error("Calendar provider returned an invalid continuation.");
    return { items: rawItems, ...(next ? { nextPageToken: next } : {}) };
  }
  const etag = typeof data[google ? "etag" : "@odata.etag"] === "string" ? data[google ? "etag" : "@odata.etag"] : response.headers.get("etag");
  return { event: data, ...(etag ? { etag } : {}) };
}
