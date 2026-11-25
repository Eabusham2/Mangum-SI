import { useEffect, useRef, useState } from "react";
import type { OmniPluginPackage, PluginCatalogEntry, PluginInstanceAccess, PluginsApi } from "../../shared/plugins";
import type { PluginBackendApi, PluginBackendSelection, PluginBackendSnapshot } from "../../shared/pluginBackend";
import { backendDraftSelections, backendJsonObject, backendSchemaProperties } from "./pluginBackendDraft";
import "./pluginBackendControls.css";

const currentApi = (): PluginBackendApi | undefined => typeof window === "undefined" ? undefined : window.omni?.pluginBackend;
const failureText = (failure: unknown) => failure instanceof Error ? failure.message : String(failure);

export function backendSnapshotMatches(value: PluginBackendSnapshot, brainId: string, pluginId: string, contentSha256: string): boolean {
  return value.brainId === brainId && value.pluginId === pluginId && value.contentSha256 === contentSha256 &&
    Number.isSafeInteger(value.revision) && value.revision >= 0;
}

/** Public in-app SDK help shared by the source editor and module settings. */
export function PluginBackendSdkGuide() {
  return <details className="plugin-backend-guide"><summary>Native backend SDK & examples</summary>
    <p>This is full-power Python, not a fixed list of modes. Import engine modules, replace inference or training logic, and access the actual worker, brain, model and memory. The editable starters demonstrate particular paths, not every parameter-update or recall path.</p>
    <dl><dt>Request lifecycle</dt><dd><code>activate(ctx)</code>, <code>on_brain(ctx, brain)</code>, <code>around_request(ctx, call_next)</code> are optional. Return a cleanup callable from activation or brain hooks. <code>around_request</code> returns the real request result or replaces that operation.</dd>
      <dt>Current owner</dt><dd><code>ctx.method</code>, mutable <code>ctx.params</code>, <code>ctx.settings</code>, the actual <code>ctx.worker</code> and <code>ctx.worker_globals</code>. <code>ctx.brain</code> looks up the current loaded brain; it does not load one. <code>on_brain</code> also sees a brain acquired during the request.</dd>
      <dt>Scoped changes</dt><dd><code>ctx.patch(target, name, value)</code> replaces an attribute or dictionary key. <code>ctx.wrap(target, name, factory)</code> passes the original value to your factory. Helper-managed references restore in reverse order after the request, including failures.</dd>
      <dt>Persistent effects</dt><dd>Raw writes, trained weights, files, deleted data and background work are not automatically undone. Disabling a module stops its future admission; it is not a rollback of earlier effects.</dd>
      <dt>Controls</dt><dd>Use <code>settingsSchema</code> and <code>defaults</code> for module-owned ticks, numbers, text and choices. Advanced settings JSON keeps nested/custom structures available. The host validates saved settings against the schema.</dd></dl>
    <p>JavaScript feature modules use <code>globalThis.omniRuntime</code> in their isolated runtime and keep your existing tool permissions. Native Python has the worker’s full OS access. Enable the modules you want and save their settings; no separate plugin approval is needed.</p>
  </details>;
}

export function settingsFields(module: { settingsSchema?: Record<string, unknown> }, values: Record<string, unknown>, disabled: boolean,
  update: (key: string, value: unknown) => void) {
  return backendSchemaProperties(module).map(([key, schema]) => {
    const label = typeof schema.title === "string" ? schema.title : key;
    const description = typeof schema.description === "string" ? schema.description : undefined;
    if (Array.isArray(schema.enum)) {
      const choices = schema.enum, selected = choices.findIndex(value => JSON.stringify(value) === JSON.stringify(values[key]));
      return <label key={key} title={description}>{label}<select aria-label={label} disabled={disabled} value={selected < 0 ? "" : String(selected)}
        onChange={event => { const index = Number(event.currentTarget.value); if (Number.isInteger(index) && index >= 0 && index < choices.length) update(key, choices[index]); }}>
        {selected < 0 ? <option value="" disabled>Choose…</option> : null}
        {choices.map((value, index) => <option key={index} value={index}>{typeof value === "string" ? value : JSON.stringify(value)}</option>)}
      </select></label>;
    }
    if (schema.type === "boolean") return <label key={key} className="plugin-backend-check" title={description}>
      <input aria-label={label} type="checkbox" disabled={disabled} checked={values[key] === true} onChange={event => update(key, event.currentTarget.checked)} />{label}</label>;
    if (schema.type === "number" || schema.type === "integer") return <label key={key} title={description}>{label}
      <input aria-label={label} type="number" disabled={disabled} value={typeof values[key] === "number" || typeof values[key] === "string" ? String(values[key]) : ""}
        min={typeof schema.minimum === "number" ? schema.minimum : undefined} max={typeof schema.maximum === "number" ? schema.maximum : undefined}
        step={schema.type === "integer" ? 1 : "any"} onChange={event => {
          const text = event.currentTarget.value, number = Number(text);
          update(key, text.trim() && Number.isFinite(number) ? number : text);
        }} /></label>;
    if (schema.type === "string") return <label key={key} title={description}>{label}
      <input aria-label={label} disabled={disabled} type="text" value={typeof values[key] === "string" ? values[key] : ""}
        onChange={event => update(key, event.currentTarget.value)} /></label>;
    return null;
  });
}

/** Explicit module enablement without a separate native-code approval step. */
export function PluginBackendControls({ brainId, entry, packageValue, access, api = currentApi(), pluginsApi, onNotice, disabled = false }: {
  brainId: string; entry: PluginCatalogEntry; packageValue: OmniPluginPackage; access?: PluginInstanceAccess;
  api?: PluginBackendApi; pluginsApi?: Pick<PluginsApi, "onEvent">; onNotice?(message: string): void; disabled?: boolean;
}) {
  const modules = packageValue.manifest.backendModules ?? [];
  const pluginId = entry.pluginId, contentSha256 = entry.activeContentSha256;
  const scope = JSON.stringify([brainId, pluginId, contentSha256]);
  const [snapshot, setSnapshot] = useState<PluginBackendSnapshot>();
  const [draft, setDraft] = useState<PluginBackendSelection[]>([]), [jsonDraft, setJsonDraft] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false), [error, setError] = useState("");
  const [loadedScope, setLoadedScope] = useState("");
  const owner = useRef({ scope, api }); owner.current = { scope, api };
  const lifetime = useRef(0), requestNumber = useRef(0), pending = useRef(false), mounted = useRef(false);
  const notice = useRef(onNotice); notice.current = onNotice;
  const available = snapshot && loadedScope === scope && backendSnapshotMatches(snapshot, brainId, pluginId, contentSha256) ? snapshot : undefined;
  const exactPackage = packageValue.manifest.id === pluginId;
  const effectiveAccess = entry.enabled && access?.enabled && access.brainId === brainId && access.pluginId === pluginId && access.contentSha256 === contentSha256;

  const accept = (next: PluginBackendSnapshot) => {
    if (!backendSnapshotMatches(next, brainId, pluginId, contentSha256)) throw new Error("The backend reply does not belong to this exact instance and package version.");
    const selections = backendDraftSelections(modules, next.selections);
    setSnapshot(next); setDraft(selections); setJsonDraft(Object.fromEntries(selections.map(selection => [selection.moduleId, JSON.stringify(selection.values, null, 2)])));
    setLoadedScope(scope);
  };
  const refresh = async () => {
    if (!api || !exactPackage || !mounted.current || owner.current.scope !== scope || owner.current.api !== api) return;
    const epoch = lifetime.current, number = ++requestNumber.current;
    pending.current = true; setBusy(true); setError(""); setLoadedScope("");
    try {
      const value = await api.inspect(brainId, pluginId, contentSha256);
      if (epoch !== lifetime.current || number !== requestNumber.current || owner.current.scope !== scope || owner.current.api !== api) return;
      accept(value);
    } catch (failure) {
      if (epoch === lifetime.current && number === requestNumber.current && owner.current.scope === scope && owner.current.api === api) setError(failureText(failure));
    } finally {
      if (epoch === lifetime.current && number === requestNumber.current && owner.current.scope === scope && owner.current.api === api) { pending.current = false; setBusy(false); }
    }
  };
  useEffect(() => {
    mounted.current = true; lifetime.current++; requestNumber.current++; pending.current = false;
    setSnapshot(undefined); setDraft([]); setJsonDraft({}); setLoadedScope(""); setError(""); setBusy(false);
    if (modules.length) void refresh();
    const unsubscribe = pluginsApi?.onEvent(event => {
      if (event.pluginId === pluginId && (event.type === "catalog" || event.brainId === brainId)) void refresh();
    });
    return () => { mounted.current = false; lifetime.current++; requestNumber.current++; pending.current = false; unsubscribe?.(); };
  }, [brainId, pluginId, contentSha256, api, pluginsApi, entry.revision, access?.revision]);

  if (!modules.length) return null;
  const edit = (moduleId: string, values: Record<string, unknown>) => {
    if (!mounted.current || owner.current.scope !== scope || owner.current.api !== api) return;
    setDraft(before => before.map(selection => selection.moduleId === moduleId ? { ...selection, values } : selection));
    setJsonDraft(before => ({ ...before, [moduleId]: JSON.stringify(values, null, 2) })); setError("");
  };
  const run = async (disable: boolean) => {
    if (!api || !available || disabled || pending.current || !exactPackage || !mounted.current || owner.current.scope !== scope || owner.current.api !== api) return;
    let selections: PluginBackendSelection[] = [];
    try {
      if (!disable) selections = draft.map(selection => ({ ...selection, values: backendJsonObject(jsonDraft[selection.moduleId] ?? "{}", `${selection.moduleId} settings`) }));
    } catch (failure) { setError(failureText(failure)); return; }
    const epoch = lifetime.current, number = ++requestNumber.current;
    pending.current = true; setBusy(true); setError("");
    try {
      const next = disable ? await api.revoke(brainId, pluginId, contentSha256, available.revision) : await api.configure({
        brainId, pluginId, contentSha256, expectedRevision: available.revision, selections
      });
      if (epoch !== lifetime.current || number !== requestNumber.current || owner.current.scope !== scope || owner.current.api !== api) return;
      accept(next);
      notice.current?.(disable ? "Native modules disabled. Earlier mutations are not undone." : "Backend module settings saved for this exact instance and version.");
    } catch (failure) {
      if (epoch === lifetime.current && number === requestNumber.current && owner.current.scope === scope && owner.current.api === api) {
        setError(`${failureText(failure)} Reload current backend settings before retrying if they changed elsewhere.`);
      }
    } finally {
      if (epoch === lifetime.current && number === requestNumber.current && owner.current.scope === scope && owner.current.api === api) { pending.current = false; setBusy(false); }
    }
  };
  const locked = disabled || busy || !api || !available || !exactPackage;
  const anyEnabled = draft.some(selection => selection.enabled);
  return <details className="plugin-backend-controls"><summary>Native AI backend modules</summary>
    <div className="plugin-backend-controls__body">
      <p>Trusted Python runs inside the AI worker with the app’s OS access. It can change how the AI works, alter or lose brain data, and access files or programs. It is installed native code, not a sandbox.</p>
      {!api ? <p role="status">Native backend controls are unavailable in this renderer.</p> : null}
      {!exactPackage ? <p role="alert">This package is not the selected immutable version.</p> : null}
      {available ? <p role="status">{available.effective ? "Enabled for native requests." : anyEnabled ? "Selections saved or ready to save; native execution is not currently effective." : "All native modules are off."}{!effectiveAccess ? " Enable this exact package globally and for this instance before it can run." : ""}{available.detail ? ` ${available.detail}` : ""}</p> : api ? <p role="status">{busy ? "Reading current backend settings…" : "Reload to inspect this exact version."}</p> : null}
      {modules.map(module => {
        const selection = draft.find(item => item.moduleId === module.id), values = selection?.values ?? module.defaults;
        return <section className="plugin-backend-module" key={module.id} aria-label={`${module.title} backend module`}>
          <label className="plugin-backend-check"><input type="checkbox" aria-label={`Enable ${module.title}`} disabled={locked} checked={selection?.enabled === true}
            onChange={event => { if (!mounted.current || owner.current.scope !== scope || owner.current.api !== api) return; const enabled = event.currentTarget.checked; setDraft(before => before.map(item => item.moduleId === module.id ? { ...item, enabled } : item)); }} /><strong>{module.title}</strong></label>
          <p>{module.description}</p>
          <details><summary>Python source</summary><pre>{module.source}</pre></details>
          <div className="plugin-backend-fields">{settingsFields(module, values, locked, (key, value) => edit(module.id, { ...values, [key]: value }))}</div>
          <details><summary>Advanced settings JSON</summary>
            <label>All settings for {module.title}<textarea aria-label={`${module.title} settings JSON`} value={jsonDraft[module.id] ?? JSON.stringify(values, null, 2)}
              disabled={locked} spellCheck={false} onChange={event => {
                if (!mounted.current || owner.current.scope !== scope || owner.current.api !== api) return;
                const text = event.currentTarget.value; setJsonDraft(before => ({ ...before, [module.id]: text }));
                try { const parsed = backendJsonObject(text); setDraft(before => before.map(item => item.moduleId === module.id ? { ...item, values: parsed } : item)); setError(""); }
                catch { /* Keep invalid text visible until it is corrected or explicitly submitted. */ }
              }} /></label>
          </details>
        </section>;
      })}
      <div className="plugin-manager__actions">
        <button type="button" className="button button--primary" disabled={locked} onClick={() => void run(false)}>Save backend settings</button>
        {anyEnabled || available?.selections.some(selection => selection.enabled) ? <button type="button" className="button" disabled={locked} onClick={() => void run(true)}>Disable all native modules</button> : null}
        <button type="button" className="button" disabled={disabled || busy || !api} onClick={() => void refresh()}>Reload backend settings</button>
      </div>
      <p>Stop or finish the active operation and any saved chat continuation before changing backend settings. Changes apply at a worker request boundary. Helper-managed references restore after each request; disabling does not undo prior learning, raw writes, files or data loss.</p>
      <PluginBackendSdkGuide />
      {error ? <p className="plugin-manager__error" role="alert">{error}</p> : null}
    </div>
  </details>;
}
