import { useEffect, useRef, useState } from "react";
import type { CreativeCloudAccountAvailability, CreativeCloudConnectionsApi } from "../../shared/creativeCloud";
import "./adobeDocuments.css";
import { RendererRequestOwner } from "./rendererRequestOwner";
import { useWorkspaceDomIds } from "./WorkspaceDomScope";

export function CreativeCloudConnectionsPanel({ api }: { api?: CreativeCloudConnectionsApi }) {
  const domId = useWorkspaceDomIds();
  const [availability, setAvailability] = useState<CreativeCloudAccountAvailability>();
  const [busy, setBusy] = useState(false), [error, setError] = useState(""), [notice, setNotice] = useState("");
  const owner = useRef(new RendererRequestOwner<CreativeCloudConnectionsApi | undefined>());
  useEffect(() => {
    const current = owner.current.activate(api); setAvailability(undefined); setError(""); setNotice(""); setBusy(false);
    if (api) void api.availability().then(value => { if (current()) setAvailability(value); }, failure => { if (current()) setError(failure instanceof Error ? failure.message : String(failure)); });
    return () => owner.current.retire(api);
  }, [api]);
  if (!api) return null;
  const reload = async (current: () => boolean): Promise<void> => { const value = await api.availability(); if (current()) setAvailability(value); };
  const attempt = async (work: (current: () => boolean) => Promise<void>): Promise<void> => {
    if (busy) return; const current = owner.current.next(api); if (!current()) return; setBusy(true); setError(""); setNotice("");
    try { await work(current); } catch (failure) { if (current()) { setError(failure instanceof Error ? failure.message : String(failure)); await reload(current).catch(() => undefined); } }
    finally { if (current()) setBusy(false); }
  };
  const configured = availability?.configured === true;
  return <details id={domId("creative-cloud-connections")} className="adobe-connections"><summary>Creative Cloud</summary>
    {error ? <p role="alert" className="adobe-connections__error">{error}</p> : null}{notice ? <p role="status">{notice}</p> : null}
    {!configured ? <><p>{availability ? "Adobe connection is not configured." : error ? "Adobe connection is unavailable." : "Checking Adobe connection…"}</p>
      <button type="button" className="button button--secondary" disabled>Connect account</button></> : null}
    <div className="adobe-connections__list">{configured ? availability.accounts.map(client => <div key={client.id}><span><strong>{client.label}</strong>
      <small>{client.account.state === "linked" ? `Connected${client.account.name || client.account.email ? ` · ${client.account.name ?? client.account.email}` : ""}` : client.account.state === "linking" ? "Waiting for Adobe sign-in" : client.account.state === "expired" ? "Sign-in expired" : "Not connected"}</small></span>
      {client.account.state === "linking" ? <button type="button" className="button button--secondary" onClick={() => {
        const current = owner.current.next(api); void api.cancelLink(client.id).then(() => current() ? reload(current) : undefined)
          .catch(failure => { if (current()) setError(failure instanceof Error ? failure.message : String(failure)); }).finally(() => { if (current()) setBusy(false); });
      }}>Cancel sign-in</button>
        : <button type="button" className="button button--secondary" disabled={busy} onClick={() => void attempt(async current => {
          setAvailability(value => value ? { ...value, accounts: value.accounts.map(entry => entry.id === client.id ? { ...entry, account: { state: "linking" } } : entry) } : value);
          const linked = await api.link(client.id, client.revision); if (current()) { setAvailability(value => value ? { ...value, accounts: value.accounts.map(entry => entry.id === linked.id ? linked : entry) } : value); setNotice("Adobe account connected."); }
        })}>{client.account.state === "linked" ? "Reconnect account" : "Connect account"}</button>}
      {client.account.state === "linked" || client.account.state === "expired" ? <button type="button" className="button button--ghost" disabled={busy} onClick={() => void attempt(async current => {
        const result = await api.disconnect(client.id, client.revision); if (current()) { await reload(current); if (current()) setNotice(result.message ?? "Adobe account disconnected."); }
      })}>Disconnect</button> : null}
    </div>) : null}</div>
    <div className="adobe-connections__actions"><button type="button" className="button button--ghost" disabled={busy} onClick={() => void attempt(reload)}>Refresh accounts</button></div>
  </details>;
}
