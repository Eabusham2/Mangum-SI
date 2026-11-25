import { useEffect, useRef, useState } from "react";
import type { CalendarConnection, CalendarConnectionSave, CalendarConnectionsApi, CalendarProvider } from "../../shared/calendar";
import { RendererRequestOwner } from "./rendererRequestOwner";
import { useWorkspaceDomIds } from "./WorkspaceDomScope";
import "./calendarConnections.css";

const providerLabels: Record<CalendarProvider, string> = { google: "Google Calendar", outlook: "Outlook / Microsoft 365", caldav: "Apple / iCloud / CalDAV" };
type Flight = { api: CalendarConnectionsApi; kind: "refresh" | "save" | "connect" | "cancel" | "disconnect" | "remove"; id?: string };
const newConnection = (): CalendarConnectionSave => ({ id: `calendar-${crypto.randomUUID()}`, expectedRevision: 0, provider: "google", label: "Google Calendar", enabled: true, readOnly: true });
const editableConnection = (entry: CalendarConnection): CalendarConnectionSave => ({ id: entry.id, expectedRevision: entry.revision, provider: entry.provider,
  label: entry.label, enabled: entry.enabled, readOnly: entry.readOnly, ...(entry.clientId ? { clientId: entry.clientId } : {}),
  ...(entry.endpoint ? { endpoint: entry.endpoint } : {}), ...(entry.username ? { username: entry.username } : {}) });
const validEndpoint = (value: string | undefined): boolean => { try { const url = new URL(value ?? ""); return url.protocol === "https:" && !url.username && !url.password && !url.hash; } catch { return false; } };

/** Local account settings only. A provider sign-in starts only after an explicit Connect. */
export function CalendarConnectionsPanel({ api }: { api?: CalendarConnectionsApi }) {
  const domId = useWorkspaceDomIds();
  const [entries, setEntries] = useState<CalendarConnection[]>([]), [draft, setDraft] = useState<CalendarConnectionSave>();
  const [busy, setBusy] = useState(Boolean(api)), [loaded, setLoaded] = useState(false), [linkingId, setLinkingId] = useState<string>();
  const [error, setError] = useState(""), [notice, setNotice] = useState("");
  const [clientSecret, setClientSecret] = useState(""), [password, setPassword] = useState(""), [clearClientSecret, setClearClientSecret] = useState(false);
  const [removeId, setRemoveId] = useState<string>();
  const owner = useRef(new RendererRequestOwner<CalendarConnectionsApi | undefined>()), flight = useRef<Flight | undefined>(undefined), currentApi = useRef(api);
  currentApi.current = api;
  const clearSecrets = (): void => { setClientSecret(""); setPassword(""); setClearClientSecret(false); };

  useEffect(() => {
    const active = owner.current.activate(api); flight.current = undefined;
    setEntries([]); setDraft(undefined); setBusy(Boolean(api)); setLoaded(false); setLinkingId(undefined); setRemoveId(undefined); setError(""); setNotice(""); clearSecrets();
    const current = (): boolean => active() && currentApi.current === api;
    if (api) void api.list().then(value => { if (current()) { setEntries(value); setLoaded(true); } }, () => {
      if (current()) setError("Could not read calendar connections. Refresh to try again.");
    }).finally(() => { if (current()) setBusy(false); });
    return () => {
      const pending = flight.current;
      owner.current.retire(api); flight.current = undefined;
      if (pending && pending.api === api && pending.kind === "connect" && pending.id) void pending.api.cancelConnect(pending.id).catch(() => undefined);
    };
  }, [api]);

  if (!api) return null;
  const upsert = (entry: CalendarConnection): void => setEntries(values => [...values.filter(value => value.id !== entry.id), entry]);
  const reload = async (current: () => boolean): Promise<void> => { const values = await api.list(); if (current()) { setEntries(values); setLoaded(true); } };
  const run = async (kind: Flight["kind"], id: string | undefined, work: (current: () => boolean) => Promise<void>, failure: string, replace = false): Promise<void> => {
    if (flight.current && !replace) return;
    if (replace && (flight.current?.kind !== "connect" || flight.current.id !== id)) return;
    const active = owner.current.next(api); if (!active() || currentApi.current !== api) return;
    const request: Flight = { api, kind, id }; flight.current = request;
    const current = (): boolean => active() && currentApi.current === api && flight.current === request;
    setBusy(true); setError(""); setNotice(""); setRemoveId(undefined); clearSecrets();
    if (kind === "connect") setLinkingId(id);
    if (kind === "cancel") setLinkingId(undefined);
    try { await work(current); }
    catch { if (current()) { setError(failure); await reload(current).catch(() => undefined); } }
    finally { if (current()) { clearSecrets(); setBusy(false); setLinkingId(undefined); flight.current = undefined; } }
  };
  const edit = (entry?: CalendarConnection): void => { if (busy || flight.current) return; setDraft(entry ? editableConnection(entry) : newConnection()); clearSecrets(); setRemoveId(undefined); setError(""); setNotice(""); };
  const previous = draft ? entries.find(entry => entry.id === draft.id) : undefined;
  const caldavNeedsPassword = draft?.provider === "caldav" && (!previous || previous.username !== draft.username || previous.endpoint !== draft.endpoint);
  const ready = draft && draft.label.trim() && (draft.provider === "caldav"
    ? validEndpoint(draft.endpoint) && draft.username?.trim() && (!caldavNeedsPassword || password)
    : draft.clientId?.trim());

  return <details id={domId("calendar-connections")} className="calendar-connections" onToggle={event => {
    if (event.target === event.currentTarget && !event.currentTarget.open) { clearSecrets(); setDraft(undefined); setRemoveId(undefined); }
  }}><summary>Calendars</summary>
    {error ? <p role="alert" className="calendar-connections__error">{error}</p> : null}
    {notice ? <p role="status">{notice}</p> : null}
    {!loaded && busy ? <p role="status">Reading calendar connections…</p> : null}
    {loaded && !entries.length ? <p>No calendars connected yet.</p> : null}
    <div className="calendar-connections__list">{entries.map(entry => <div key={entry.id}>
      <span><strong>{entry.label}</strong><small>{providerLabels[entry.provider]} · {entry.connected ? "Connected" : "Not connected"} · {entry.enabled ? entry.readOnly ? "Read only" : "Read and write" : "Disabled"}</small>
        {entry.connected && entry.credentialPersistence === "session" ? <small>Credentials are kept for this app session only.</small> : null}
      </span>
      <div className="calendar-connections__actions">
        {linkingId === entry.id ? <><span role="status">Waiting for sign-in…</span><button type="button" className="button button--secondary" onClick={() => void run("cancel", entry.id, async current => {
          await api.cancelConnect(entry.id); if (current()) { await reload(current); if (current()) setNotice("Calendar sign-in canceled."); }
        }, "Could not cancel calendar sign-in. Refresh before trying again.", true)}>Cancel sign-in</button></> : <button type="button" className="button button--secondary" disabled={busy || !entry.enabled} onClick={() => void run("connect", entry.id, async current => {
          const linked = await api.connect(entry.id, entry.revision); if (current()) { upsert(linked); setNotice("Calendar account connected."); }
        }, entry.provider === "caldav" ? "Could not verify this CalDAV connection. Review the settings and re-enter the app-specific password if needed." : "Calendar sign-in did not finish. Refresh the connection, then try again.")}>{entry.provider === "caldav" ? "Verify connection" : entry.connected ? "Reconnect" : "Connect"}</button>}
        <button type="button" className="button button--ghost" disabled={busy} onClick={() => edit(entry)}>Edit</button>
        {entry.connected ? <button type="button" className="button button--ghost" disabled={busy} onClick={() => void run("disconnect", entry.id, async current => {
          const value = await api.disconnect(entry.id, entry.revision); if (current()) { upsert(value); setDraft(undefined); setNotice("Calendar disconnected from Omni."); }
        }, "Could not disconnect this calendar. Refresh before trying again.")}>Disconnect</button> : null}
        <button type="button" className="button button--ghost" disabled={busy} onClick={() => { setRemoveId(entry.id); setDraft(undefined); clearSecrets(); setNotice(""); }}>Remove</button>
      </div>
      {removeId === entry.id ? <div className="calendar-connections__confirmation"><p>Remove {entry.label} from Omni? Events at the calendar provider are not deleted.</p>
        <button type="button" className="button button--secondary" disabled={busy} onClick={() => void run("remove", entry.id, async current => {
          await api.remove(entry.id, entry.revision); if (current()) { setEntries(values => values.filter(value => value.id !== entry.id)); setNotice("Calendar connection removed."); }
        }, "Could not remove this calendar connection. Refresh before trying again.")}>Remove connection</button>
        <button type="button" className="button button--ghost" disabled={busy} onClick={() => setRemoveId(undefined)}>Keep connection</button></div> : null}
    </div>)}</div>
    <div className="calendar-connections__actions"><button type="button" className="button button--secondary" disabled={busy} onClick={() => edit()}>Add calendar</button>
      <button type="button" className="button button--ghost" disabled={busy} onClick={() => void run("refresh", undefined, reload, "Could not read calendar connections. Refresh to try again.")}>Refresh</button></div>
    {draft ? <form onSubmit={event => {
      event.preventDefault(); if (!ready || busy || flight.current) return;
      const request: CalendarConnectionSave = { ...draft, label: draft.label.trim(), ...(draft.provider === "google" ? clearClientSecret ? { clientSecret: null } : clientSecret ? { clientSecret } : {} : {}),
        ...(draft.provider === "caldav" && password ? { password } : {}) };
      void run("save", draft.id, async current => { const value = await api.save(request); if (current()) { upsert(value); setDraft(undefined); setNotice(value.provider === "caldav" ? "Credentials saved. Choose Verify connection to check this account." : "Calendar saved. Choose Connect to sign in."); } },
        "Could not save this connection. Review the settings and re-enter any secret before trying again.");
    }}><fieldset disabled={busy}><legend>{draft.expectedRevision > 0 ? "Edit calendar" : "New calendar"}</legend>
      <label htmlFor={domId("calendar-provider")}>Provider<select id={domId("calendar-provider")} value={draft.provider} disabled={draft.expectedRevision > 0} onChange={event => {
        const provider = event.currentTarget.value as CalendarProvider; clearSecrets();
        setDraft({ id: draft.id, expectedRevision: draft.expectedRevision, provider, label: providerLabels[provider], enabled: draft.enabled, readOnly: draft.readOnly,
          ...(provider === "caldav" ? { endpoint: "https://caldav.icloud.com", username: "" } : { clientId: "" }) });
      }}>{Object.entries(providerLabels).map(([value, label]) => <option key={value} value={value}>{label}</option>)}</select></label>
      <label htmlFor={domId("calendar-label")}>Name<input id={domId("calendar-label")} name="calendar-label" autoComplete="off" required maxLength={200} value={draft.label} onChange={event => setDraft({ ...draft, label: event.currentTarget.value })} /></label>
      {draft.provider === "caldav" ? <>
        <label htmlFor={domId("calendar-endpoint")}>CalDAV HTTPS address<input id={domId("calendar-endpoint")} name="calendar-endpoint" type="url" required value={draft.endpoint ?? ""} onChange={event => setDraft({ ...draft, endpoint: event.currentTarget.value })} /></label>
        <label htmlFor={domId("calendar-username")}>Account / username<input id={domId("calendar-username")} name="calendar-username" autoComplete="off" required value={draft.username ?? ""} onChange={event => setDraft({ ...draft, username: event.currentTarget.value })} /></label>
        <label htmlFor={domId("calendar-password")}>App-specific password<input id={domId("calendar-password")} name="calendar-password" type="password" autoComplete="new-password" required={caldavNeedsPassword} value={password} placeholder={!caldavNeedsPassword ? "Leave blank to keep the saved password" : "Use an app-specific password, not your main password"} onChange={event => setPassword(event.currentTarget.value)} /></label>
      </> : <>
        <label htmlFor={domId("calendar-client-id")}>Registered client ID<input id={domId("calendar-client-id")} name="calendar-client-id" autoComplete="off" required value={draft.clientId ?? ""} onChange={event => setDraft({ ...draft, clientId: event.currentTarget.value })} /></label>
        {draft.provider === "google" ? <><label htmlFor={domId("calendar-client-secret")}>Desktop client secret (optional)<input id={domId("calendar-client-secret")} name="calendar-client-secret" type="password" autoComplete="new-password" disabled={clearClientSecret} value={clientSecret} placeholder={draft.expectedRevision > 0 ? "Leave blank to keep the saved secret" : "If included in your Google desktop client"} onChange={event => setClientSecret(event.currentTarget.value)} /></label>
          {draft.expectedRevision > 0 ? <label className="calendar-connections__check"><input type="checkbox" checked={clearClientSecret} onChange={event => { setClearClientSecret(event.currentTarget.checked); setClientSecret(""); }} />Clear saved desktop client secret</label> : null}</> : null}
      </>}
      <label className="calendar-connections__check"><input type="checkbox" checked={draft.enabled} onChange={event => setDraft({ ...draft, enabled: event.currentTarget.checked })} />Enabled</label>
      <label className="calendar-connections__check"><input type="checkbox" checked={draft.readOnly} onChange={event => setDraft({ ...draft, readOnly: event.currentTarget.checked })} />Read only</label>
      <div className="calendar-connections__actions"><button type="submit" className="button button--primary" disabled={!ready}>Save calendar</button>
        <button type="button" className="button button--ghost" onClick={() => { setDraft(undefined); clearSecrets(); }}>Discard changes</button></div>
    </fieldset></form> : null}
    <details className="calendar-connections__help"><summary>Connection setup</summary>
      <p>Google: use your registered Desktop app OAuth client. Enter its client ID and optional desktop client secret, save, then Connect.</p>
      <p>Outlook / Microsoft 365: use your registered mobile/desktop public client with the loopback redirect enabled. Enter its client ID, save, then Connect.</p>
      <p>Apple / iCloud: use the default CalDAV address, your Apple account name and an app-specific password. Save, then Verify connection. Never enter your main Apple password. Other CalDAV accounts need their HTTPS service address. After disconnecting, enter the app-specific password again before verifying.</p>
      <p>Connections start read only. To allow event changes, turn off Read only, then connect or verify again. The brain still needs its calendar tool permission; connecting an account does not grant that permission.</p>
      <p>Passwords and tokens stay in the native credential store when encryption is available, otherwise only for this app session. No calendar is read or edited by opening these settings.</p>
    </details>
  </details>;
}
