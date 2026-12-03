import type { CalendarEventInput } from "../shared/calendar";
import { calendarEtag, calendarHttp, calendarText, CalendarHttpError, type CalendarHttpContext, type CalendarRemoteArguments } from "./calendarProvider";

const DAV = "DAV:", CAL = "urn:ietf:params:xml:ns:caldav";
interface XmlNode { name: string; ns: string; text: string; children: XmlNode[] }
const xmlEscape = (value: string) => value.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&apos;");
function xmlText(value: string): string {
  if (value.replace(/&(?:amp|lt|gt|quot|apos|#(?:\d+|x[\da-fA-F]+));/g, "").includes("&")) throw new Error("CalDAV XML contains a malformed or unsupported entity.");
  return value.replace(/&([^;\s<]*);/g, (_all, entity: string) => {
    const named: Record<string, string> = { amp: "&", lt: "<", gt: ">", quot: '"', apos: "'" };
    if (named[entity] !== undefined) return named[entity]!;
    if (!/^#(?:\d+|x[\da-fA-F]+)$/.test(entity)) throw new Error("CalDAV XML contains an unsupported entity.");
    const point = entity.startsWith("#x") ? Number.parseInt(entity.slice(2), 16) : Number(entity.slice(1));
    if (point < 1 || point > 0x10ffff || point >= 0xd800 && point <= 0xdfff || point < 32 && ![9, 10, 13].includes(point)) throw new Error("CalDAV XML contains an invalid character.");
    return String.fromCodePoint(point);
  });
}
/** Small bounded namespace-aware DAV reader. No DTD, external entity or script machinery. */
export function parseCalendarXml(source: string): XmlNode {
  if (source.length > 8 * 1024 * 1024 || /<!\s*(?:DOCTYPE|ENTITY)/i.test(source)) throw new Error("CalDAV XML entity declarations are not supported.");
  const root: XmlNode = { name: "root", ns: "", text: "", children: [] };
  const stack: Array<{ node: XmlNode; raw: string; namespaces: Map<string, string> }> = [{ node: root, raw: "root", namespaces: new Map() }];
  let cursor = 0, count = 0;
  while (cursor < source.length) {
    const open = source.indexOf("<", cursor);
    if (open < 0) { stack.at(-1)!.node.text += xmlText(source.slice(cursor)); cursor = source.length; break; }
    stack.at(-1)!.node.text += xmlText(source.slice(cursor, open));
    if (source.startsWith("<!--", open)) { const end = source.indexOf("-->", open + 4); if (end < 0) throw new Error("Unclosed CalDAV XML comment."); cursor = end + 3; continue; }
    if (source.startsWith("<![CDATA[", open)) { const end = source.indexOf("]]>", open + 9); if (end < 0) throw new Error("Unclosed CalDAV XML CDATA."); stack.at(-1)!.node.text += source.slice(open + 9, end); cursor = end + 3; continue; }
    if (source.startsWith("<?xml", open) && root.children.length === 0 && stack.length === 1) { const end = source.indexOf("?>", open + 5); if (end < 0) throw new Error("Invalid CalDAV XML declaration."); cursor = end + 2; continue; }
    const end = source.indexOf(">", open + 1); if (end < 0) throw new Error("Unclosed CalDAV XML tag.");
    let token = source.slice(open + 1, end).trim(); cursor = end + 1;
    if (token.startsWith("/")) {
      token = token.slice(1).trim();
      if (stack.length < 2 || token !== stack.at(-1)!.raw) throw new Error("Mismatched CalDAV XML tags.");
      stack.pop(); continue;
    }
    const selfClosing = token.endsWith("/"); if (selfClosing) token = token.slice(0, -1).trimEnd();
    const match = /^([A-Za-z_][\w.:-]*)([\s\S]*)$/.exec(token); if (!match || token.startsWith("!")) throw new Error("Unsupported CalDAV XML declaration.");
    const raw = match[1]!, attributes = match[2]!, namespaces = new Map(stack.at(-1)!.namespaces), names = new Set<string>();
    const attribute = /\s+([A-Za-z_][\w.:-]*)\s*=\s*(?:"([^"]*)"|'([^']*)')/y; let offset = 0;
    while (offset < attributes.length) {
      if (!attributes.slice(offset).trim()) break;
      attribute.lastIndex = offset; const item = attribute.exec(attributes);
      if (!item || names.has(item[1]!)) throw new Error("Invalid CalDAV XML attributes.");
      names.add(item[1]!); offset = attribute.lastIndex; const value = xmlText(item[2] ?? item[3] ?? "");
      if (item[1] === "xmlns") namespaces.set("", value);
      else if (item[1]!.startsWith("xmlns:")) namespaces.set(item[1]!.slice(6), value);
    }
    const parts = raw.split(":"); if (parts.length > 2) throw new Error("Invalid CalDAV XML namespace.");
    const prefix = parts.length === 2 ? parts[0]! : "", ns = namespaces.get(prefix) ?? "";
    if (prefix && !ns) throw new Error("Unknown CalDAV XML namespace prefix.");
    const node: XmlNode = { name: parts.at(-1)!, ns, text: "", children: [] }; stack.at(-1)!.node.children.push(node);
    if (++count > 100000 || stack.length > 32) throw new Error("CalDAV XML exceeds the bounded structure.");
    if (!selfClosing) stack.push({ node, raw, namespaces });
  }
  if (stack.length !== 1 || root.children.length !== 1 || root.text.trim()) throw new Error("CalDAV XML must contain one complete document.");
  return root.children[0]!;
}
const child = (node: XmlNode, ns: string, name: string) => node.children.find(item => item.ns === ns && item.name === name);
interface DavRow { href: string; properties: Map<string, XmlNode> }
export function calendarDavRows(source: string): DavRow[] {
  const root = parseCalendarXml(source);
  if (root.ns !== DAV || root.name !== "multistatus") throw new Error("CalDAV returned no DAV multistatus.");
  const rows: DavRow[] = [];
  for (const node of root.children.filter(item => item.ns === DAV && item.name === "response")) {
    const href = child(node, DAV, "href")?.text.trim(); if (!href) continue;
    const properties = new Map<string, XmlNode>();
    for (const propstat of node.children.filter(item => item.ns === DAV && item.name === "propstat")) {
      if (!/^HTTP\/\d(?:\.\d)?\s+200(?:\s|$)/.test(child(propstat, DAV, "status")?.text.trim() ?? "")) continue;
      for (const property of child(propstat, DAV, "prop")?.children ?? []) properties.set(`{${property.ns}}${property.name}`, property);
    }
    rows.push({ href, properties });
  }
  return rows;
}
export function calendarCaldavEndpoint(value: unknown = "https://caldav.icloud.com/"): string {
  const url = new URL(calendarText(value, "CalDAV server", 2048));
  if (url.protocol !== "https:" || url.username || url.password || url.hash || url.search || !url.hostname || url.hostname.endsWith(".")) throw new Error("CalDAV needs an exact HTTPS server without embedded credentials/query/fragment.");
  return url.href;
}
export function calendarCaldavHref(value: string, endpoint: string, base = endpoint, within?: string): string {
  const configured = new URL(endpoint), resolved = new URL(calendarText(value, "CalDAV resource", 8192), base);
  const icloud = configured.hostname === "icloud.com" || configured.hostname.endsWith(".icloud.com");
  const permitted = resolved.origin === configured.origin || icloud && (resolved.hostname === "icloud.com" || resolved.hostname.endsWith(".icloud.com")) && !resolved.port;
  if (!permitted || resolved.protocol !== "https:" || resolved.username || resolved.password || resolved.search || resolved.hash) throw new Error("CalDAV discovery/resource left its configured HTTPS server boundary.");
  if (/%(?:2f|5c|00)/i.test(resolved.pathname) || resolved.pathname.split("/").some(part => { const decoded = decodeURIComponent(part); return decoded === "." || decoded === ".." || /[\\\u0000-\u001f]/.test(decoded); })) throw new Error("CalDAV resource contains an encoded path escape.");
  if (within) { const parent = new URL(within); if (resolved.origin !== parent.origin || !resolved.pathname.startsWith(parent.pathname.endsWith("/") ? parent.pathname : `${parent.pathname}/`) || resolved.pathname === parent.pathname) throw new Error("CalDAV event/calendar must belong to the selected account/calendar collection."); }
  return resolved.href;
}
export interface CalendarCaldavCredential { kind: "caldav"; password: string; home: string }
export interface CalendarCaldavContext extends CalendarHttpContext {
  endpoint: string; username: string; password: string;
  beforeEffect(): Promise<void>;
}
async function dav(context: CalendarCaldavContext, url: string, method: string, body?: string, headers: Record<string, string> = {}, discovery = false) {
  const basic = Buffer.from(`${context.username}:${context.password}`).toString("base64");
  let current = calendarCaldavHref(url, context.endpoint);
  for (let redirects = 0; ; redirects++) {
    try {
      return await calendarHttp({ ...context, sensitive: [...context.sensitive ?? [], context.password, basic, `Basic ${basic}`] }, { url: current, method, body,
        headers: { Authorization: `Basic ${basic}`, Accept: "application/xml,text/calendar",
          ...(body ? { "Content-Type": method === "PUT" ? "text/calendar; charset=utf-8" : "application/xml; charset=utf-8" } : {}), ...headers } });
    } catch (error) {
      if (!discovery || method !== "PROPFIND" || redirects >= 3 || !(error instanceof CalendarHttpError) || ![301, 302, 307, 308].includes(error.status) || !error.location) throw error;
      // Explicit DAV discovery only: validate the declared trust family before a fresh authenticated request.
      // Ordinary API calls and all writes never follow response-directed credential redirects.
      current = calendarCaldavHref(error.location, context.endpoint, current);
    }
  }
}
const propfind = (properties: string) => `<?xml version="1.0" encoding="utf-8"?><d:propfind xmlns:d="DAV:" xmlns:c="${CAL}"><d:prop>${properties}</d:prop></d:propfind>`;
export async function calendarCaldavDiscover(context: CalendarCaldavContext): Promise<string> {
  const firstResponse = await dav(context, context.endpoint, "PROPFIND", propfind("<d:current-user-principal/><c:calendar-home-set/>"), { Depth: "0" }, true);
  const first = calendarDavRows(firstResponse.text);
  const direct = first.flatMap(row => row.properties.get(`{${CAL}}calendar-home-set`)?.children ?? []).find(item => item.ns === DAV && item.name === "href")?.text.trim();
  if (direct) return calendarCaldavHref(direct, context.endpoint, firstResponse.url);
  const principal = first.flatMap(row => row.properties.get(`{${DAV}}current-user-principal`)?.children ?? []).find(item => item.ns === DAV && item.name === "href")?.text.trim();
  if (!principal) throw new Error("CalDAV did not return a current-user principal. Use an iCloud app-specific password or the exact server's principal URL.");
  const principalUrl = calendarCaldavHref(principal, context.endpoint, firstResponse.url);
  const principalResponse = await dav(context, principalUrl, "PROPFIND", propfind("<c:calendar-home-set/>"), { Depth: "0" }, true);
  const rows = calendarDavRows(principalResponse.text);
  const home = rows.flatMap(row => row.properties.get(`{${CAL}}calendar-home-set`)?.children ?? []).find(item => item.ns === DAV && item.name === "href")?.text.trim();
  if (!home) throw new Error("CalDAV did not return a calendar home collection.");
  return calendarCaldavHref(home, context.endpoint, principalResponse.url);
}
function unfoldedIcs(source: string): string[] {
  if (source.length > 2 * 1024 * 1024 || /\0/.test(source)) throw new Error("Calendar object exceeds its bounded event size.");
  return source.replace(/\r?\n[ \t]/g, "").split(/\r?\n/).filter(Boolean);
}
function* scopedIcsLines(lines: string[]): Generator<{ name: string; value: string; component?: string; parent?: string }> {
  const components: string[] = [];
  for (const line of lines) {
    const colon = line.indexOf(":"), name = line.slice(0, colon).split(";")[0]?.toUpperCase();
    if (colon < 1 || !name) throw new Error("Invalid calendar property line.");
    const value = line.slice(colon + 1);
    if (name === "BEGIN") {
      const component = value.toUpperCase(), parent = components.at(-1);
      components.push(component); yield { name, value, component, parent };
    } else if (name === "END") {
      const component = components.pop();
      if (component !== value.toUpperCase()) throw new Error("Mismatched calendar components.");
      yield { name, value, component, parent: components.at(-1) };
    } else yield { name, value, component: components.at(-1) };
  }
  if (components.length) throw new Error("Unclosed calendar component.");
}
function icsUnescape(value: string): string { return value.replace(/\\([nN,;\\])/g, (_all, character: string) => character.toLowerCase() === "n" ? "\n" : character); }
function icsEscape(value: string): string { return value.replace(/\\/g, "\\\\").replace(/\r?\n|\r/g, "\\n").replace(/,/g, "\\,").replace(/;/g, "\\;"); }
export function calendarIcsSummary(source: string): Record<string, unknown> {
  let current: Map<string, string> | undefined, selected: Map<string, string> | undefined;
  let events = 0, recurring = false;
  for (const { name, value, component } of scopedIcsLines(unfoldedIcs(source))) {
    if (component !== "VEVENT") continue;
    if (name === "BEGIN") { current = new Map(); events++; }
    else if (name === "END" && current) {
      // Prefer the series master, or the first detached occurrence if no master was returned.
      if (!selected || (selected.has("RECURRENCE-ID") && !current.has("RECURRENCE-ID"))) selected = current;
      current = undefined;
    } else if (current) {
      if (["RRULE", "RDATE", "EXDATE", "RECURRENCE-ID"].includes(name)) recurring = true;
      if (["UID", "SUMMARY", "DTSTART", "DTEND", "DESCRIPTION", "LOCATION", "RECURRENCE-ID"].includes(name)) current.set(name, value);
    }
  }
  const values = selected ?? new Map<string, string>();
  return { title: icsUnescape(values.get("SUMMARY") ?? ""), uid: values.get("UID"), start: values.get("DTSTART"), end: values.get("DTEND"),
    description: icsUnescape(values.get("DESCRIPTION") ?? ""), location: icsUnescape(values.get("LOCATION") ?? ""),
    recurring, eventCount: events, calendarData: source };
}
function foldIcs(line: string): string {
  const output: string[] = []; let piece = "", size = 0;
  for (const character of line) { const length = Buffer.byteLength(character); if (size + length > 75) { output.push(piece); piece = " "; size = 1; } piece += character; size += length; }
  output.push(piece); return output.join("\r\n");
}
function stamp(value: string): string { return new Date(value).toISOString().replace(/[-:]/g, "").replace(/\.\d{3}Z$/, "Z"); }
function assertSimpleIcs(source: string): string[] {
  const original = unfoldedIcs(source); let events = 0, calendars = 0, unsupported = false;
  for (const { name, component, parent } of scopedIcsLines(original)) {
    if (name === "BEGIN") {
      if (component === "VEVENT") events++;
      if (component === "VCALENDAR") calendars++;
      unsupported ||= !(component === "VCALENDAR" && parent === undefined ||
        (component === "VEVENT" || component === "VTIMEZONE") && parent === "VCALENDAR" ||
        (component === "STANDARD" || component === "DAYLIGHT") && parent === "VTIMEZONE");
    } else if (component === "VEVENT" && ["RRULE", "RDATE", "EXDATE", "RECURRENCE-ID", "ATTENDEE", "ORGANIZER", "DURATION"].includes(name)) unsupported = true;
  }
  // Timezone observances recur even when the appointment itself does not.
  // Preserve those definitions, while refusing actual recurring/meeting events.
  if (events !== 1 || calendars !== 1 || unsupported)
    throw new Error("CalDAV edits/deletes support simple, non-recurring personal events only; recurring/meeting/alarm objects must be edited in the calendar app.");
  return original;
}
export function calendarIcsEvent(event: CalendarEventInput, uid: string, now: number, existing?: string): string {
  const date = (value: string) => event.allDay ? value.replace(/-/g, "") : stamp(value);
  const replacement = new Map<string, string>([
    ["SUMMARY", `SUMMARY:${icsEscape(event.title)}`], ["DTSTART", `DTSTART${event.allDay ? ";VALUE=DATE" : ""}:${date(event.start)}`],
    ["DTEND", `DTEND${event.allDay ? ";VALUE=DATE" : ""}:${date(event.end)}`], ["DTSTAMP", `DTSTAMP:${stamp(new Date(now).toISOString())}`],
    ["LAST-MODIFIED", `LAST-MODIFIED:${stamp(new Date(now).toISOString())}`]
  ]);
  if (event.description !== undefined) replacement.set("DESCRIPTION", `DESCRIPTION:${icsEscape(event.description)}`);
  if (event.location !== undefined) replacement.set("LOCATION", `LOCATION:${icsEscape(event.location)}`);
  let lines: string[];
  if (!existing) lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Omni AGI//Calendar//EN", "BEGIN:VEVENT", `UID:${uid}`, ...replacement.values(), "SEQUENCE:0", "END:VEVENT", "END:VCALENDAR"];
  else {
    const original = assertSimpleIcs(existing);
    lines = []; let inEvent = false;
    for (const line of original) {
      if (line.toUpperCase() === "BEGIN:VEVENT") inEvent = true;
      const name = line.slice(0, line.indexOf(":")).split(";")[0]!.toUpperCase();
      if (inEvent && name === "SEQUENCE") { const sequence = Number(line.slice(line.indexOf(":") + 1)); if (!Number.isSafeInteger(sequence) || sequence < 0) throw new Error("Invalid existing calendar event sequence."); lines.push(`SEQUENCE:${sequence + 1}`); continue; }
      if (inEvent && replacement.has(name)) continue;
      if (line.toUpperCase() === "END:VEVENT") { lines.push(...replacement.values()); inEvent = false; }
      lines.push(line);
    }
  }
  return `${lines.map(foldIcs).join("\r\n")}\r\n`;
}
export async function calendarCaldavExecute(action: string, args: CalendarRemoteArguments, stableId: string, credential: CalendarCaldavCredential, context: CalendarCaldavContext, now: number): Promise<unknown> {
  if (args.pageToken) throw new Error("CalDAV does not expose page tokens; narrow the requested time range if a page is truncated.");
  if (action === "calendars") {
    const rows = calendarDavRows((await dav(context, credential.home, "PROPFIND", propfind("<d:resourcetype/><d:displayname/><c:calendar-description/><c:supported-calendar-component-set/>"), { Depth: "1" })).text);
    const items = rows.filter(row => row.properties.get(`{${DAV}}resourcetype`)?.children.some(node => node.ns === CAL && node.name === "calendar")).map(row => ({
      id: calendarCaldavHref(row.href, context.endpoint, credential.home, credential.home), title: row.properties.get(`{${DAV}}displayname`)?.text ?? row.href,
      description: row.properties.get(`{${CAL}}calendar-description`)?.text ?? "" }));
    return { items };
  }
  const calendar = calendarCaldavHref(args.calendarId!, context.endpoint, credential.home, credential.home);
  if (!calendar.endsWith("/")) throw new Error("CalDAV calendar id must be its discovered collection URL.");
  if (action === "events") {
    const report = `<?xml version="1.0"?><c:calendar-query xmlns:d="DAV:" xmlns:c="${CAL}"><d:prop><d:getetag/><c:calendar-data/></d:prop><c:filter><c:comp-filter name="VCALENDAR"><c:comp-filter name="VEVENT"><c:time-range start="${xmlEscape(stamp(args.timeMin!))}" end="${xmlEscape(stamp(args.timeMax!))}"/></c:comp-filter></c:comp-filter></c:filter></c:calendar-query>`;
    const rows = calendarDavRows((await dav(context, calendar, "REPORT", report, { Depth: "1" })).text), limit = args.limit ?? 100;
    const items = rows.filter(row => row.properties.has(`{${CAL}}calendar-data`)).slice(0, limit).map(row => ({ id: calendarCaldavHref(row.href, context.endpoint, calendar, calendar),
      etag: row.properties.get(`{${DAV}}getetag`)?.text.trim(), ...calendarIcsSummary(row.properties.get(`{${CAL}}calendar-data`)!.text) }));
    return { items, truncated: rows.length > limit, ...(rows.length > limit ? { message: "Narrow the time range to retrieve omitted CalDAV objects." } : {}) };
  }
  const eventUrl = action === "create" ? `${calendar}${stableId}.ics` : calendarCaldavHref(args.eventId!, context.endpoint, calendar, calendar);
  if (action === "event") {
    const response = await dav(context, eventUrl, "GET");
    return { event: { id: eventUrl, ...calendarIcsSummary(response.text) }, etag: response.headers.get("etag") };
  }
  let existing: string | undefined;
  if (action === "update" || action === "delete") {
    const response = await dav(context, eventUrl, "GET");
    if (calendarEtag(response.headers.get("etag")) !== args.etag) throw new Error("CalDAV event changed; read its current ETag before editing.");
    existing = response.text; assertSimpleIcs(existing);
  } else if (action !== "create") throw new Error("Unsupported calendar action.");
  if (action === "delete") {
    await context.beforeEffect(); await dav(context, eventUrl, "DELETE", undefined, { "If-Match": args.etag! });
    return { deleted: true, eventId: eventUrl };
  }
  const body = calendarIcsEvent(args.event!, `${stableId}@omni.local`, now, existing);
  await context.beforeEffect(); const response = await dav(context, eventUrl, "PUT", body, action === "create" ? { "If-None-Match": "*" } : { "If-Match": args.etag! });
  return { event: { id: eventUrl, ...calendarIcsSummary(body) }, etag: response.headers.get("etag") };
}
