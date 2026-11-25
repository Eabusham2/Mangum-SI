import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { MODEL_CATALOG_FORMAT, MODEL_CATALOG_TRANSFER_BYTES, modelCatalogId, modelCatalogScopeIdentity, normalizeModelCatalogScope,
  type ModelCatalogApi, type ModelCatalogEntry, type ModelCatalogMutation, type ModelCatalogPage, type ModelCatalogScope } from "../../shared/modelCatalog";
import { conciseUiMessage } from "./uiPresentation";
import "./savedModelCatalog.css";

export function savedModelPageForScope(value: ModelCatalogPage, scope: ModelCatalogScope): ModelCatalogPage {
  if (!value || value.format !== MODEL_CATALOG_FORMAT || value.version !== 1 || modelCatalogScopeIdentity(value.scope) !== modelCatalogScopeIdentity(scope) ||
      value.source !== "device-saved-catalog" || value.currentAvailabilityVerified !== false || value.generationCompatibilityVerified !== false ||
      !Number.isSafeInteger(value.revision) || value.revision < 0 || !Array.isArray(value.entries) || value.entries.length > 100 ||
      !Number.isSafeInteger(value.total) || value.total < value.entries.length || value.entries.some(entry => !entry || modelCatalogId(entry.id) !== entry.id ||
        !["user", "provider-observed", "imported"].includes(entry.origin) || !Array.isArray(entry.observations) || entry.observations.length > 3 ||
        entry.observations.some(row => !["provider-observed", "imported-observation"].includes(row.kind) || row.generationCompatibilityVerified !== false))) {
    throw new Error("Saved model catalog belongs to another owner/endpoint or has invalid provenance. Reload it.");
  }
  return value;
}
export function savedCatalogRequestIsCurrent(current: object | null, owner: object, sequence: number, expected: number): boolean {
  return current === owner && sequence === expected;
}
export function savedModelProvenance(entry: ModelCatalogEntry): string {
  const observed = entry.observations.at(-1);
  if (observed?.kind === "provider-observed") return `Provider listed on ${new Date(observed.discoveredAt).toLocaleString()} · saved observation, not a live availability check`;
  if (observed?.kind === "imported-observation") return `Imported observation dated ${new Date(observed.discoveredAt).toLocaleString()} · not independently verified`;
  return entry.origin === "imported" ? "Imported model ID · availability not checked" : "User-saved model ID · availability not checked";
}

interface Props {
  scope: ModelCatalogScope;
  api?: ModelCatalogApi;
  model: string;
  refreshToken?: number;
  defaultOpen?: boolean;
  onChange(model: string): void;
}
/** The saved catalog performs local IPC only and never selects/starts a model on load. */
export function SavedModelCatalog(props: Props) {
  const api = props.api ?? (typeof window !== "undefined" ? window.omni?.modelCatalog : undefined);
  if (!api) return null;
  let scope: ModelCatalogScope;
  try { scope = normalizeModelCatalogScope(props.scope); }
  catch (error) { return <small role="status">{conciseUiMessage(error, "Enter the local server endpoint to access its saved catalog.")}</small>; }
  return <SavedCatalogOwner key={modelCatalogScopeIdentity(scope)} {...props} scope={scope} api={api} />;
}
function SavedCatalogOwner({ scope, api, model, refreshToken, defaultOpen, onChange }: Props & { api: ModelCatalogApi }) {
  const identity = modelCatalogScopeIdentity(scope), owner = useRef<object | null>(null), sequence = useRef(0), inFlight = useRef(false);
  const reloadQueued = useRef(false);
  const inputId = useId();
  const [page, setPage] = useState<ModelCatalogPage>(), [busy, setBusy] = useState(false), [error, setError] = useState(""), [notice, setNotice] = useState("");
  const [filter, setFilter] = useState(""), [activeFilter, setActiveFilter] = useState(""), [after, setAfter] = useState<string>(), [history, setHistory] = useState<Array<string | undefined>>([]);
  const [id, setId] = useState(""), [label, setLabel] = useState(""), [previousId, setPreviousId] = useState<string>(), [removeId, setRemoveId] = useState<string>();
  const [transfer, setTransfer] = useState(""), [replace, setReplace] = useState(false);
  useLayoutEffect(() => { const lease = {}; owner.current = lease; inFlight.current = false; reloadQueued.current = false; setBusy(false);
    return () => { if (owner.current === lease) owner.current = null; sequence.current += 1; }; }, [api, identity]);
  const current = (lease: object, expected: number): boolean => savedCatalogRequestIsCurrent(owner.current, lease, sequence.current, expected);
  const load = async (cursor?: string, prior: Array<string | undefined> = [], query = "") => {
    const lease = owner.current; if (!lease || inFlight.current) return;
    inFlight.current = true; const expected = ++sequence.current; setBusy(true); setError("");
    try {
      const value = await api.page(scope, { filter: query, ...(cursor ? { after: cursor, expectedRevision: page?.revision } : {}) });
      if (!current(lease, expected)) return;
      setPage(savedModelPageForScope(value, scope)); setAfter(cursor); setHistory(prior); setActiveFilter(query);
    } catch (reason) { if (current(lease, expected)) setError(conciseUiMessage(reason, "Saved model catalog could not load.")); }
    finally { if (current(lease, expected)) { inFlight.current = false; setBusy(false); if (reloadQueued.current) { reloadQueued.current = false; void load(); } } }
  };
  useEffect(() => { if (inFlight.current) reloadQueued.current = true; else void load(); }, [api, identity, refreshToken]);
  const mutate = async (operation: (revision: number) => Promise<ModelCatalogMutation>, success: string) => {
    const lease = owner.current, reviewed = page; if (!lease || !reviewed || inFlight.current) return;
    inFlight.current = true; const expected = ++sequence.current; setBusy(true); setError(""); setNotice("");
    try {
      const result = await operation(reviewed.revision);
      if (!current(lease, expected)) return;
      if (modelCatalogScopeIdentity(result.scope) !== identity || result.source !== "device-saved-catalog" || result.currentAvailabilityVerified !== false ||
          !Number.isSafeInteger(result.revision) || result.revision <= reviewed.revision) throw new Error("Saved catalog edit acknowledgement belongs to another owner or revision.");
      const fresh = await api.page(scope, { filter: activeFilter });
      if (!current(lease, expected)) return;
      setPage(savedModelPageForScope(fresh, scope)); setAfter(undefined); setHistory([]); setPreviousId(undefined); setRemoveId(undefined); setId(""); setLabel(""); setNotice(success);
    } catch (reason) { if (current(lease, expected)) setError(conciseUiMessage(reason, "The saved catalog edit was not accepted. Reload before retrying.")); }
    finally { if (current(lease, expected)) { inFlight.current = false; setBusy(false); if (reloadQueued.current) { reloadQueued.current = false; void load(); } } }
  };
  const exportCatalog = async () => {
    const lease = owner.current, reviewed = page; if (!lease || !reviewed || inFlight.current) return;
    inFlight.current = true; const expected = ++sequence.current; setBusy(true); setError("");
    try {
      const result = await api.export({ scope, expectedRevision: reviewed.revision });
      if (!current(lease, expected)) return;
      if (modelCatalogScopeIdentity(result.scope) !== identity || result.revision !== reviewed.revision || result.credentialsIncluded !== false ||
          typeof result.contents !== "string" || new TextEncoder().encode(result.contents).byteLength > MODEL_CATALOG_TRANSFER_BYTES) throw new Error("Saved catalog export belongs to another owner or is invalid.");
      setTransfer(result.contents); setNotice(`Exported ${result.models.toLocaleString()} saved IDs. No credentials or live authorization included.`);
    } catch (reason) { if (current(lease, expected)) setError(conciseUiMessage(reason, "Saved catalog export could not finish.")); }
    finally { if (current(lease, expected)) { inFlight.current = false; setBusy(false); if (reloadQueued.current) { reloadQueued.current = false; void load(); } } }
  };
  const readImport = async (file: File | undefined) => {
    const lease = owner.current; if (!file || !lease || inFlight.current) return;
    if (file.size > MODEL_CATALOG_TRANSFER_BYTES) { setError("Saved model catalog imports are limited to 16 MiB."); return; }
    inFlight.current = true; const expected = ++sequence.current; setBusy(true); setError("");
    try { const text = await file.text(); if (current(lease, expected)) { setTransfer(text); setNotice("File read locally. Review it, then choose Import; no catalog has changed."); } }
    catch (reason) { if (current(lease, expected)) setError(conciseUiMessage(reason, "Catalog file could not be read.")); }
    finally { if (current(lease, expected)) { inFlight.current = false; setBusy(false); if (reloadQueued.current) { reloadQueued.current = false; void load(); } } }
  };
  const download = () => {
    if (!transfer || busy) return;
    const url = URL.createObjectURL(new Blob([transfer], { type: "application/json" })), link = document.createElement("a");
    link.href = url; link.download = `omni-${scope.provider}-model-catalog.json`; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  return <details className="saved-model-catalog" open={defaultOpen}>
    <summary>Saved model catalog{page ? ` · ${page.total.toLocaleString()}` : ""}</summary>
    <small>Saved choices for this {scope.provider === "openai-compatible-local" ? "local endpoint" : "provider"}; not a current availability or compatibility check.</small>
    <div className="saved-model-catalog__actions"><button type="button" className="button button--ghost" disabled={busy} onClick={() => void load(undefined, [], filter)}>Reload saved catalog</button>
      <label htmlFor={`${inputId}-filter`}>Find saved ID<input id={`${inputId}-filter`} value={filter} maxLength={200} disabled={busy} onChange={event => setFilter(event.target.value)} onKeyDown={event => { if (event.key === "Enter") { event.preventDefault(); void load(undefined, [], filter); } }} /></label></div>
    {page?.entries.length ? <label>Saved models<select disabled={busy} value={page.entries.some(entry => entry.id === model) ? model : ""} onChange={event => { if (event.target.value) onChange(event.target.value); }}>
      <option value="">Choose a saved model explicitly</option>{page.entries.map(entry => <option key={entry.id} value={entry.id}>{entry.id}{entry.label ? ` · ${entry.label}` : ""}</option>)}
    </select></label> : page ? <small>No saved IDs match. Add or import an ID below; no model will be guessed.</small> : null}
    <div className="saved-model-catalog__actions">{history.length ? <button type="button" className="button button--ghost" disabled={busy} onClick={() => void load(history.at(-1), history.slice(0, -1), activeFilter)}>Previous saved models</button> : null}
      {page?.nextAfter ? <button type="button" className="button button--ghost" disabled={busy} onClick={() => void load(page.nextAfter, [...history, after], activeFilter)}>More saved models</button> : null}</div>
    {page ? <details><summary>Maintain saved IDs</summary>
      <ul className="saved-model-catalog__entries">{page.entries.map(entry => <li key={entry.id}><code>{entry.id}</code>{entry.label ? <span>{entry.label}</span> : null}<small>{savedModelProvenance(entry)}</small>
        <div className="saved-model-catalog__actions"><button type="button" className="button button--ghost" disabled={busy} onClick={() => { setPreviousId(entry.id); setId(entry.id); setLabel(entry.label ?? ""); setRemoveId(undefined); }}>Edit {entry.id}</button>
          <button type="button" className="button button--ghost" disabled={busy} onClick={() => setRemoveId(entry.id)}>Remove {entry.id}</button></div></li>)}</ul>
      {removeId ? <div role="group" aria-label="Confirm saved model removal"><span>Remove saved ID <code>{removeId}</code> and its retained observations?</span>
        <button type="button" className="button button--danger" disabled={busy} onClick={() => void mutate(revision => api.remove({ scope, expectedRevision: revision, id: removeId }), "Saved model removed. No running model or provider was changed.")}>Confirm remove</button>
        <button type="button" className="button button--ghost" disabled={busy} onClick={() => setRemoveId(undefined)}>Keep ID</button></div> : null}
      <label htmlFor={`${inputId}-id`}>{previousId ? "Edit model ID" : "Add model ID"}<input id={`${inputId}-id`} value={id} maxLength={200} autoComplete="off" spellCheck={false} disabled={busy} onChange={event => setId(event.target.value)} /></label>
      <label htmlFor={`${inputId}-label`}>Label (optional)<input id={`${inputId}-label`} value={label} maxLength={160} disabled={busy} onChange={event => setLabel(event.target.value)} /></label>
      {previousId && previousId !== id ? <small>Changing the ID does not transfer provider observations to the new ID.</small> : null}
      <div className="saved-model-catalog__actions"><button type="button" className="button button--secondary" disabled={busy || !id.trim()} onClick={() => void mutate(revision => api.save({ scope, expectedRevision: revision, id: id.trim(), ...(label.trim() ? { label: label.trim() } : {}), ...(previousId ? { previousId } : {}) }), "Saved model updated. No model was selected or started.")}>{previousId ? "Save changes" : "Save ID"}</button>
        {previousId ? <button type="button" className="button button--ghost" disabled={busy} onClick={() => { setPreviousId(undefined); setId(""); setLabel(""); }}>New entry</button> : null}</div>
    </details> : null}
    {page ? <details><summary>Import / export saved catalog</summary>
      <div className="saved-model-catalog__actions"><button type="button" className="button button--ghost" disabled={busy} onClick={() => void exportCatalog()}>Export catalog</button>
        <label className="saved-model-catalog__file">Read catalog file<input type="file" accept="application/json,.json" disabled={busy} onChange={event => { void readImport(event.target.files?.[0]); event.target.value = ""; }} /></label>
        {transfer ? <button type="button" className="button button--ghost" disabled={busy} onClick={download}>Download JSON</button> : null}</div>
      <label htmlFor={`${inputId}-json`}>Catalog JSON<textarea id={`${inputId}-json`} value={transfer} spellCheck={false} disabled={busy} onChange={event => { if (new TextEncoder().encode(event.target.value).byteLength <= MODEL_CATALOG_TRANSFER_BYTES) setTransfer(event.target.value); else setError("Catalog JSON exceeds 16 MiB."); }} /></label>
      <label className="saved-model-catalog__replace"><input type="checkbox" checked={replace} disabled={busy} onChange={event => setReplace(event.target.checked)} />Replace this provider/endpoint's saved catalog instead of merging</label>
      <button type="button" className={`button ${replace ? "button--danger" : "button--secondary"}`} disabled={busy || !transfer.trim()} onClick={() => void mutate(revision => api.import({ scope, expectedRevision: revision, contents: transfer, mode: replace ? "replace" : "merge" }), "Catalog imported as saved IDs and imported observations—not live provider availability.")}>{replace ? "Import and replace saved catalog" : "Import and merge saved catalog"}</button>
    </details> : null}
    {busy ? <small role="status">Updating the device's saved catalog…</small> : null}{notice ? <small role="status">{notice}</small> : null}{error ? <small role="alert">{error}</small> : null}
  </details>;
}
