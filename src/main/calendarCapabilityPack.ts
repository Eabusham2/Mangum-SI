import { createHash } from "node:crypto";
import { CALENDAR_TOOL_ID } from "../shared/calendar";
import type { DeclaredCapabilityPack } from "./learningCapabilityPack";

/** Closed model-facing operands; settings credentials and OAuth are never model arguments. */
type CalendarPropertySchema = { type: string; enum?: undefined; [key: string]: unknown };
export interface CalendarInputSchema extends Record<string, unknown> {
  type: "object"; additionalProperties: false; properties: Record<string, CalendarPropertySchema>; required: string[];
}
export function calendarActionSchemas(): Record<string, CalendarInputSchema> {
  const text = { type: "string", minLength: 1, maxLength: 8192 };
  const connection = { connectionId: { type: "string", minLength: 1, maxLength: 128 }, expectedRevision: { type: "integer", minimum: 1 } };
  const event = { type: "object", additionalProperties: false, properties: {
    title: { type: "string", minLength: 1, maxLength: 2048 }, start: { type: "string", minLength: 10, maxLength: 80 }, end: { type: "string", minLength: 10, maxLength: 80 },
    allDay: { type: "boolean" }, timeZone: { type: "string", minLength: 1, maxLength: 128 }, description: { type: "string", maxLength: 65536 }, location: { type: "string", maxLength: 4096 }
  }, required: ["title", "start", "end"] };
  const schema = (properties: Record<string, CalendarPropertySchema>, required = Object.keys(properties)): CalendarInputSchema => ({ type: "object", properties, required, additionalProperties: false });
  const calendar = { ...connection, calendarId: text }, selectedEvent = { ...calendar, eventId: text }, etag = { type: "string", minLength: 3, maxLength: 1024 };
  return {
    connections: schema({}),
    calendars: schema({ ...connection, pageToken: { type: "string", minLength: 1, maxLength: 16000 } }, ["connectionId", "expectedRevision"]),
    events: schema({ ...calendar, timeMin: { type: "string", maxLength: 80 }, timeMax: { type: "string", maxLength: 80 }, pageToken: { type: "string", minLength: 1, maxLength: 16000 }, limit: { type: "integer", minimum: 1, maximum: 500 } }, ["connectionId", "expectedRevision", "calendarId", "timeMin", "timeMax"]),
    event: schema(selectedEvent), create: schema({ ...calendar, event }), update: schema({ ...selectedEvent, etag, event }), delete: schema({ ...selectedEvent, etag }),
    operation: schema({ requestId: { type: "string", minLength: 1, maxLength: 256 } })
  };
}
export function declaredCalendarCapabilityPack(): DeclaredCapabilityPack {
  const body = {
    format: "omni-declared-capability-pack", version: 1, id: "native-calendar-connections-1", sourceKind: "project-authored-declared-examples", executedHostActions: false,
    preferenceLabels: false, rewardModel: false, license: "PolyForm-Noncommercial-1.0.0-or-commercial-license", provenanceUrl: "https://github.com/Eabusham2/Omni-AGI",
    schemas: [{ id: CALENDAR_TOOL_ID, actions: ["connections", "calendars", "events", "event", "create", "update", "delete", "operation"], grant: "ask", actionInputSchemas: calendarActionSchemas() }],
    records: [
      { utterance: "Check which calendars I explicitly connected, without starting account sign-in.", kind: "tool", toolId: CALENDAR_TOOL_ID, action: "connections", arguments: {} },
      { utterance: "List calendars in the Google connection at its current revision.", kind: "tool", toolId: CALENDAR_TOOL_ID, action: "calendars", arguments: { connectionId: "example-google", expectedRevision: 2 } },
      { utterance: "Read tomorrow's events using a specific offset and calendar, after checking the connection revision.", kind: "tool", toolId: CALENDAR_TOOL_ID, action: "events", arguments: { connectionId: "example-outlook", expectedRevision: 2, calendarId: "example-calendar", timeMin: "2026-10-26T00:00:00-05:00", timeMax: "2026-10-27T00:00:00-05:00", limit: 100 } },
      { utterance: "Create a personal event only after permission; no guests, conferencing or recurring invitation.", kind: "tool", toolId: CALENDAR_TOOL_ID, action: "create", arguments: { connectionId: "example-google", expectedRevision: 2, calendarId: "primary", event: { title: "Example appointment", start: "2026-10-26T10:00:00-05:00", end: "2026-10-26T10:30:00-05:00" } } },
      { utterance: "Read the selected event and its exact current ETag before proposing an edit.", kind: "tool", toolId: CALENDAR_TOOL_ID, action: "event", arguments: { connectionId: "example-google", expectedRevision: 2, calendarId: "primary", eventId: "example-event" } },
      { utterance: "Update this simple personal event only if its just-read ETag still matches.", kind: "tool", toolId: CALENDAR_TOOL_ID, action: "update", arguments: { connectionId: "example-google", expectedRevision: 2, calendarId: "primary", eventId: "example-event", etag: '"example-exact-etag"', event: { title: "Updated example appointment", start: "2026-10-26T11:00:00-05:00", end: "2026-10-26T11:30:00-05:00", description: "", location: "" } } },
      { utterance: "Delete the selected simple personal event only after permission and with its exact fresh ETag.", kind: "tool", toolId: CALENDAR_TOOL_ID, action: "delete", arguments: { connectionId: "example-google", expectedRevision: 2, calendarId: "primary", eventId: "example-event", etag: '"example-exact-etag"' } },
      { utterance: "Inspect a lost calendar write's retained outcome rather than automatically submitting it again.", kind: "tool", toolId: CALENDAR_TOOL_ID, action: "operation", arguments: { requestId: "example-request" } }
    ]
  };
  const canonical = (value: unknown): unknown => Array.isArray(value) ? value.map(canonical) : value && typeof value === "object" ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => a.localeCompare(b)).map(([key, item]) => [key, canonical(item)])) : value;
  return { ...body, sha256: createHash("sha256").update(JSON.stringify(canonical(body))).digest("hex") };
}
