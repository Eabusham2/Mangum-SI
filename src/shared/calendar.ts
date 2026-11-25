export type CalendarProvider = "google" | "outlook" | "caldav";
export interface CalendarConnection {
  id: string; revision: number; provider: CalendarProvider; label: string; enabled: boolean;
  readOnly: boolean; clientId?: string; endpoint?: string; username?: string;
  connected: boolean; credentialPersistence: "encrypted" | "session";
}
/** Only the person's trusted settings form may configure credentials. Never a model tool operand. */
export interface CalendarConnectionSave {
  id: string; expectedRevision: number; provider: CalendarProvider; label: string;
  enabled: boolean; readOnly: boolean; clientId?: string; clientSecret?: string | null;
  endpoint?: string; username?: string; password?: string;
}
export interface CalendarConnectionsApi {
  list(): Promise<CalendarConnection[]>;
  save(value: CalendarConnectionSave): Promise<CalendarConnection>;
  connect(id: string, expectedRevision: number): Promise<CalendarConnection>;
  cancelConnect(id: string): Promise<void>;
  disconnect(id: string, expectedRevision: number): Promise<CalendarConnection>;
  remove(id: string, expectedRevision: number): Promise<void>;
}
export interface CalendarEventInput {
  title: string; start: string; end: string;
  allDay?: boolean; timeZone?: string; description?: string; location?: string;
}
export interface CalendarToolContext { assertCurrent(): Promise<void> }
export interface CalendarToolResult {
  format: "omni-calendar"; version: 1; connectionId?: string;
  provider?: CalendarProvider; action: string; observedAt: string;
  data: unknown; untrustedTaskData: true;
}
export const CALENDAR_TOOL_ID = "integration.calendar";
export const CALENDAR_ACTIONS = ["connections", "calendars", "events", "event", "create", "update", "delete", "operation"] as const;
