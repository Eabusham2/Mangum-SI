import { useEffect, useId, useRef, useState } from "react";
import type { RemoteHostHealth, RemoteHostProfile, RemoteHostSaveRequest, RemoteHostingApi, RemoteHostingContext } from "../../shared/remoteHosting";
import type { ExternalAdviceApi } from "../../shared/externalAdvice";
import "./remoteHostingControls.css";

type HostingPage = NonNullable<RemoteHostingContext["page"]>;
type ServerDraft = { id?: string; expectedRevision?: number; name: string; endpoint: string };
const currentApi = (): RemoteHostingApi | undefined => typeof window === "undefined" ? undefined : window.omni?.remoteHosting;
const currentAdviceApi = (): ExternalAdviceApi | undefined => typeof window === "undefined" ? undefined : window.omni?.advice;

/** Online advice is not a full-host server or an accelerator-memory grant. */
export function GroqOnlineControls({ api = currentAdviceApi(), disabled = false }: {
  brainId?: string; api?: ExternalAdviceApi; disabled?: boolean;
}) {
  return <details className="remote-hosting-controls__editor">
    <summary>Groq online · optional assistant</summary>
    <p>Use your Groq API key with a hosted model for separate advice or action review. It does not run this brain or add RAM/VRAM to its allocation.</p>
    {!api ? <p role="status">The desktop advice service is unavailable.</p> : null}
    <button type="button" className="button" disabled={disabled || !api} onClick={() => window.dispatchEvent(new CustomEvent("omni-open-model-connections"))}>
      Model connections
    </button>
  </details>;
}

/** UI check only; main revalidates the actual endpoint and never trusts renderer capacity data. */
export function remoteHostEndpointAllowed(value: string): boolean {
  try {
    const url = new URL(value);
    const loopback = ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname.toLowerCase());
    return !url.username && !url.password && !url.search && !url.hash &&
      (url.protocol === "https:" || url.protocol === "http:" && loopback);
  } catch { return false; }
}

/** Per-brain host handoff; selecting a location never starts, copies or checks anything. */
export function RemoteHostingControls({ brainId, page, api = currentApi(), disabled = false, adviceApi = currentAdviceApi() }: {
  brainId?: string; page?: HostingPage; api?: RemoteHostingApi; disabled?: boolean; adviceApi?: ExternalAdviceApi;
}) {
  const headingId = useId();
  const scope = JSON.stringify([brainId ?? null, page ?? null]);
  const [context, setContext] = useState<RemoteHostingContext>();
  const [profiles, setProfiles] = useState<RemoteHostProfile[]>([]), [selectedId, setSelectedId] = useState("");
  const [location, setLocation] = useState<"local" | "remote">("local");
  const [draft, setDraft] = useState<ServerDraft>(), [token, setToken] = useState("");
  const [removeId, setRemoveId] = useState("");
  const [health, setHealth] = useState<{ id: string; revision: number; value: RemoteHostHealth }>();
  const [loadedScope, setLoadedScope] = useState(""), [busy, setBusy] = useState("");
  const [error, setError] = useState(""), [notice, setNotice] = useState("");
  const owner = useRef({ scope, api }); owner.current = { scope, api };
  const mounted = useRef(false), epoch = useRef(0), flight = useRef<object | undefined>(undefined);
  const ready = loadedScope === scope && Boolean(context);
  const activeContext = ready ? context : undefined;
  const selected = ready ? profiles.find(profile => profile.id === selectedId) : undefined;
  const visibleDraft = ready ? draft : undefined;
  const targetPage: HostingPage = page ?? context?.page ?? (brainId ? "rcc" : "build");
  const owned = (): boolean => mounted.current && owner.current.scope === scope && owner.current.api === api;
  const editable = (): boolean => owned() && !disabled && !flight.current;

  const refresh = async () => {
    if (!api || !owned() || flight.current) return;
    const request = {}, generation = epoch.current; flight.current = request;
    setBusy("refresh"); setError(""); setNotice(""); setToken(""); setDraft(undefined); setRemoveId(""); setHealth(undefined);
    try {
      const [contextResult, profilesResult] = await Promise.allSettled([api.context(), api.list()]);
      if (!owned() || generation !== epoch.current || flight.current !== request) return;
      if (contextResult.status !== "fulfilled" || profilesResult.status !== "fulfilled" ||
          !["local", "remote"].includes(contextResult.value.mode) || contextResult.value.mode === "remote" && !contextResult.value.host) {
        setLoadedScope(""); setError("Could not read hosting settings. Refresh to try again."); return;
      }
      const next = contextResult.value, entries = profilesResult.value;
      setContext(next); setProfiles(entries); setLocation(next.mode); setLoadedScope(scope);
      setSelectedId(previous => entries.some(profile => profile.id === previous) ? previous : next.host?.id ?? entries[0]?.id ?? "");
    } catch {
      if (owned() && generation === epoch.current && flight.current === request) { setLoadedScope(""); setError("Could not read hosting settings. Refresh to try again."); }
    } finally {
      if (owned() && generation === epoch.current && flight.current === request) { flight.current = undefined; setBusy(""); }
    }
  };
  useEffect(() => {
    mounted.current = true; epoch.current++; flight.current = undefined;
    setContext(undefined); setProfiles([]); setSelectedId(""); setLocation("local"); setDraft(undefined); setToken("");
    setRemoveId(""); setHealth(undefined); setLoadedScope(""); setError(""); setNotice(""); setBusy("");
    void refresh();
    return () => { mounted.current = false; epoch.current++; flight.current = undefined; };
  }, [api, scope]);

  if (!api) return null;
  const run = async (kind: string, operation: (current: () => boolean) => Promise<void>, failure: string) => {
    if (!editable() || !ready) return;
    const request = {}, generation = epoch.current; flight.current = request;
    const current = (): boolean => owned() && generation === epoch.current && flight.current === request;
    setBusy(kind); setError(""); setNotice(""); setRemoveId("");
    try { await operation(current); }
    catch { if (current()) setError(failure); }
    finally { if (current()) { flight.current = undefined; setBusy(""); } }
  };
  const edit = (profile?: RemoteHostProfile) => {
    if (!editable()) return;
    setDraft(profile ? { id: profile.id, expectedRevision: profile.revision, name: profile.name, endpoint: profile.endpoint }
      : { name: "My server", endpoint: "" });
    setToken(""); setRemoveId(""); setError(""); setNotice("");
  };
  const existing = visibleDraft?.id ? profiles.find(profile => profile.id === visibleDraft.id) : undefined;
  const changedCredentialedEndpoint = Boolean(existing?.hasCredential && visibleDraft?.endpoint.trim() !== existing.endpoint);
  const saveAllowed = Boolean(visibleDraft?.name.trim() && remoteHostEndpointAllowed(visibleDraft.endpoint.trim()) && (!changedCredentialedEndpoint || token.trim()));
  const locked = disabled || Boolean(busy) || !ready;
  const openLibrary = (profile: RemoteHostProfile) => void run("open", async current => {
    await api.open({ hostId: profile.id, page: "library" });
    if (current()) setNotice("Server library opened.");
  }, "Could not open the server library. Check the connection and try again.");
  const check = (profile: RemoteHostProfile) => void run("check", async current => {
    setToken(""); setHealth(undefined);
    const value = await api.check(profile.id);
    if (current()) { setHealth({ id: profile.id, revision: profile.revision, value }); setNotice("Connection checked. No brain was loaded."); }
  }, "Could not connect to this Omni server. Review its address and token, then try again.");
  const currentHealth = health && (activeContext?.mode === "remote" ? activeContext.host?.id === health.id : selected?.id === health.id && selected.revision === health.revision) ? health.value : undefined;

  return <section className="surface remote-hosting-controls" aria-labelledby={headingId} aria-busy={Boolean(busy)}>
    <div className="remote-hosting-controls__heading"><h2 id={headingId}>Execution host</h2>
      <button type="button" className="button button--ghost" disabled={disabled || Boolean(busy)} onClick={() => void refresh()}>Refresh hosting</button></div>
    {!ready && busy === "refresh" ? <p role="status">Reading hosting settings…</p> : null}
    {activeContext?.mode === "remote" && activeContext.host ? <>
      <p>Hosted on <strong>{activeContext.host.name}</strong>. RAM, accelerators and storage below belong to this server; this device’s allocation is unchanged.</p>
      <p className="remote-hosting-controls__address">{activeContext.host.endpoint}</p>
      <div className="remote-hosting-controls__actions">
        <button type="button" className="button" disabled={locked} onClick={() => check(activeContext.host!)}>Check connection</button>
        <button type="button" className="button" disabled={locked} onClick={() => openLibrary(activeContext.host!)}>Open server library</button>
      </div>
      <p className="remote-hosting-controls__note">This brain stays on this host. Opening another workspace does not move it or switch its computation to this device.</p>
    </> : <>
      <label className="remote-hosting-controls__location">Run this brain on<select aria-label="Execution host location" value={location} disabled={locked} onChange={event => {
        if (!editable()) return;
        setLocation(event.currentTarget.value as "local" | "remote"); setToken(""); setDraft(undefined); setRemoveId(""); setError(""); setNotice(""); setHealth(undefined);
      }}><option value="local">This device</option><option value="remote">Server or accelerator rental</option></select></label>
      {ready && location === "local" ? <p>Use the existing local RAM, accelerator and storage settings below.</p> : null}
      {ready && location === "remote" ? <div className="remote-hosting-controls__remote">
        <p>Connect to an Omni full-host server on your own machine or accelerator rental. Selecting one does not copy or start a brain.</p>
        {profiles.length ? <label>Server<select aria-label="Saved Omni server" value={selectedId} disabled={locked} onChange={event => {
          if (!editable()) return;
          setSelectedId(event.currentTarget.value); setToken(""); setDraft(undefined); setRemoveId(""); setHealth(undefined); setError(""); setNotice("");
        }}>{profiles.map(profile => <option value={profile.id} key={profile.id}>{profile.name}</option>)}</select></label> : <p>No servers saved yet.</p>}
        {selected ? <><p className="remote-hosting-controls__address">{selected.endpoint}{!selected.hasCredential ? " · Token needed to connect" : ""}</p>
          <div className="remote-hosting-controls__actions">
            <button type="button" className="button" disabled={locked || !selected.hasCredential} onClick={() => check(selected)}>Check connection</button>
            <button type="button" className="button" disabled={locked || !selected.hasCredential} onClick={() => openLibrary(selected)}>Open server library</button>
            <button type="button" className="button button--ghost" disabled={locked} onClick={() => edit(selected)}>Edit connection</button>
            <button type="button" className="button button--ghost" disabled={locked} onClick={() => { if (!editable()) return; setRemoveId(selected.id); setDraft(undefined); setToken(""); setError(""); setNotice(""); }}>Remove connection</button>
          </div>
          {targetPage !== "library" ? <div className="remote-hosting-controls__handoff">
            <p>{brainId ? "Unload this brain first. A private copy goes to the server; the original stays on this device." : "Continue setup in the server workspace. This local setup will not be submitted."}</p>
            <button type="button" className="button button--primary" disabled={locked || !selected.hasCredential} onClick={() => void run("handoff", async current => {
              await api.open({ hostId: selected.id, ...(brainId ? { copyLocalBrainId: brainId, page: "rcc" as const } : { page: "build" as const }) });
              if (current()) setNotice(brainId ? "Server copy opened. The original remains on this device." : "Server setup opened.");
            }, brainId ? "Could not copy this brain to the server. Unload it and finish or stop saved work, then check the connection and retry." : "Could not open server setup. Check the connection and try again.")}>{brainId ? "Copy to server & open" : "Continue setup on server"}</button>
          </div> : null}
          {removeId === selected.id ? <div className="remote-hosting-controls__confirmation"><p>Remove {selected.name} from this device’s saved connections? Brains and data on the server are not deleted.</p>
            <div className="remote-hosting-controls__actions"><button type="button" className="button" disabled={locked} onClick={() => void run("remove", async current => {
              await api.remove(selected.id, selected.revision);
              if (current()) { setProfiles(values => values.filter(profile => profile.id !== selected.id)); setSelectedId(profiles.find(profile => profile.id !== selected.id)?.id ?? ""); setHealth(undefined); setNotice("Server connection removed."); }
            }, "Could not remove this connection. Refresh before trying again.")}>Confirm remove connection</button>
              <button type="button" className="button button--ghost" disabled={locked} onClick={() => { if (editable()) setRemoveId(""); }}>Keep connection</button></div>
          </div> : null}
        </> : null}
        <details className="remote-hosting-controls__editor" open={Boolean(visibleDraft)} onToggle={event => {
          if (event.target === event.currentTarget && !event.currentTarget.open && editable()) { setToken(""); setDraft(undefined); }
        }}><summary>Server connection settings</summary>
          {visibleDraft ? <form onSubmit={event => {
            event.preventDefault(); if (!editable() || !saveAllowed) return;
            const request: RemoteHostSaveRequest = { ...visibleDraft, name: visibleDraft.name.trim(), endpoint: visibleDraft.endpoint.trim(), ...(token.trim() ? { token: token.trim() } : {}) };
            setToken("");
            void run("save", async current => {
              const profile = await api.save(request);
              if (current()) { setProfiles(values => [...values.filter(item => item.id !== profile.id), profile]); setSelectedId(profile.id); setDraft(undefined); setHealth(undefined); setNotice("Server connection saved. Choose Check connection or open its workspace when ready."); }
            }, "Could not save this server connection. Review the settings and re-enter its token before trying again.");
          }}><fieldset disabled={locked}><legend>{visibleDraft.id ? "Edit server" : "Add server"}</legend>
            <label>Connection name<input aria-label="Server connection name" value={visibleDraft.name} autoComplete="off" required maxLength={200} onChange={event => { if (editable()) setDraft({ ...visibleDraft, name: event.currentTarget.value }); }} /></label>
            <label>Server address<input aria-label="Server address" value={visibleDraft.endpoint} type="url" autoComplete="off" placeholder="https://your-server.example" required spellCheck={false} onChange={event => { if (editable()) { setDraft({ ...visibleDraft, endpoint: event.currentTarget.value }); setToken(""); } }} /></label>
            <label>Access token<input aria-label="Server access token" type="password" value={token} autoComplete="new-password" spellCheck={false}
              placeholder={existing?.hasCredential && !changedCredentialedEndpoint ? "Leave blank to keep the saved token" : "Token from your Omni server"}
              required={changedCredentialedEndpoint} onChange={event => { if (editable()) setToken(event.currentTarget.value); }} /></label>
            {changedCredentialedEndpoint ? <p>Enter a new token for the changed server address.</p> : null}
            <p className="remote-hosting-controls__note">Tokens are write-only. Use HTTPS, or HTTP only for a loopback server on this device.</p>
            <div className="remote-hosting-controls__actions"><button type="submit" className="button button--primary" disabled={!saveAllowed}>Save server connection</button>
              <button type="button" className="button button--ghost" onClick={() => { if (editable()) { setDraft(undefined); setToken(""); } }}>Discard changes</button></div>
          </fieldset></form> : <button type="button" className="button" disabled={locked} onClick={() => edit()}>Add server</button>}
        </details>
      </div> : null}
    </>}
    <GroqOnlineControls key={scope} brainId={brainId} api={adviceApi} disabled={disabled} />
    {currentHealth ? <p role="status">{currentHealth.hostName} · Omni {currentHealth.appVersion} · full-host connection checked.</p> : null}
    {notice ? <p role="status">{notice}</p> : null}
    {error ? <p role="alert" className="remote-hosting-controls__error">{error}</p> : null}
  </section>;
}
