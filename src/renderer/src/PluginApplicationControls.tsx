import { useEffect, useRef, useState } from "react";
import type { OmniPluginPackage, PluginCatalogEntry, PluginsApi } from "../../shared/plugins";
import type { PluginApplicationApi, PluginApplicationSelection, PluginApplicationSnapshot } from "../../shared/pluginApplication";
import { backendDraftSelections, backendJsonObject } from "./pluginBackendDraft";
import { settingsFields } from "./PluginBackendControls";
import "./pluginBackendControls.css";

const currentApi = (): PluginApplicationApi | undefined => typeof window === "undefined" ? undefined : window.omni?.pluginApplication;
export function applicationSnapshotMatches(value: PluginApplicationSnapshot, pluginId: string, hash: string): boolean {
  return value.pluginId === pluginId && value.contentSha256 === hash && Number.isSafeInteger(value.revision) && value.revision >= 0;
}

export function PluginApplicationGuide() {
  return <details className="plugin-backend-guide"><summary>Full application SDK</summary>
    <p>Application modules are trusted native code, not a sandbox. They can change the whole app and access files, processes and networks. Enable only code you trust. There is no separate approval gate.</p>
    <dl><dt>Lifecycle</dt><dd><code>module.exports.activate(ctx)</code> may return a cleanup function or <code>{"{ dispose, invoke }"}</code>. Async activation and cleanup are supported.</dd>
      <dt>Entire application</dt><dd><code>ctx.require</code> provides Node and Electron. <code>ctx.services</code> exposes the actual brain service, engine, tools, cloud hosting, resources, plugins, IPC, menus and other app services.</dd>
      <dt>Windows and UI</dt><dd><code>ctx.onWindow(fn)</code> sees existing and future windows. Use their Electron APIs for DOM, styles, custom menus or your own features. <code>ctx.on(event, fn)</code> subscribes to app events.</dd>
      <dt>Hooks and cleanup</dt><dd><code>ctx.patch(target, key, value)</code>, <code>ctx.wrap(target, key, factory)</code> and <code>ctx.onCleanup(fn)</code>. References and registered listeners restore on disable, version changes and shutdown; arbitrary writes and other effects are not undone.</dd>
      <dt>Custom actions</dt><dd>Export <code>invoke(ctx, action, args)</code>. UI code can call <code>window.omni.pluginApplication.invoke</code> with this package ID, exact hash, module ID and action.</dd>
      <dt>Neural internals</dt><dd>Combine this with the existing native Python backend modules for direct inference, training, weights and memory changes inside the actual AI worker.</dd></dl>
    <p>Application selections are installation-wide and start off. They are separate from per-brain Python settings. Importing or saving source alone never runs it.</p>
  </details>;
}

export function PluginApplicationControls({ entry, packageValue, api = currentApi(), pluginsApi, disabled = false, onNotice }: {
  entry: PluginCatalogEntry; packageValue: OmniPluginPackage; api?: PluginApplicationApi;
  pluginsApi?: Pick<PluginsApi, "onEvent">; disabled?: boolean; onNotice?(message: string): void;
}) {
  const modules = packageValue.manifest.applicationModules ?? [];
  const pluginId = entry.pluginId, hash = entry.activeContentSha256, scope = JSON.stringify([pluginId, hash]);
  const [snapshot, setSnapshot] = useState<PluginApplicationSnapshot>();
  const [draft, setDraft] = useState<PluginApplicationSelection[]>([]), [jsonDraft, setJsonDraft] = useState<Record<string, string>>({});
  const [loadedScope, setLoadedScope] = useState(""), [busy, setBusy] = useState(false), [error, setError] = useState("");
  const [statusStale, setStatusStale] = useState(false);
  const owner = useRef({ scope, api }); owner.current = { scope, api };
  const mounted = useRef(false), generation = useRef(0), flight = useRef(false), notice = useRef(onNotice); notice.current = onNotice;
  const exact = packageValue.manifest.id === pluginId;
  const available = snapshot && loadedScope === scope && applicationSnapshotMatches(snapshot, pluginId, hash) ? snapshot : undefined;
  const accept = (value: PluginApplicationSnapshot) => {
    if (!applicationSnapshotMatches(value, pluginId, hash)) throw new Error("Application settings belong to a different package version.");
    const next = backendDraftSelections(modules, value.selections);
    setSnapshot(value); setDraft(next); setJsonDraft(Object.fromEntries(next.map(item => [item.moduleId, JSON.stringify(item.values, null, 2)]))); setLoadedScope(scope); setStatusStale(false);
  };
  const run = async (operation: () => Promise<PluginApplicationSnapshot>, message?: string, readOnly = false) => {
    if (!api || !exact || !mounted.current || disabled && !readOnly || flight.current) return;
    const epoch = generation.current; flight.current = true; setBusy(true); setError("");
    try {
      const next = await operation();
      if (!mounted.current || epoch !== generation.current || owner.current.api !== api || owner.current.scope !== scope) return;
      accept(next); if (message) notice.current?.(message);
    } catch (failure) {
      if (mounted.current && epoch === generation.current && owner.current.api === api && owner.current.scope === scope)
        setError(`${failure instanceof Error ? failure.message : "Application settings could not be updated."} Reload if another window changed them. Your draft is still here.`);
    } finally {
      if (mounted.current && epoch === generation.current && owner.current.api === api && owner.current.scope === scope) { flight.current = false; setBusy(false); }
    }
  };
  useEffect(() => {
    mounted.current = true; generation.current++; flight.current = false;
    setSnapshot(undefined); setDraft([]); setJsonDraft({}); setLoadedScope(""); setError(""); setBusy(false); setStatusStale(false);
    if (api && modules.length) void run(() => api.inspect(pluginId, hash), undefined, true);
    const unsubscribe = pluginsApi?.onEvent(event => {
      if (event.pluginId === pluginId && mounted.current) setStatusStale(true);
    });
    return () => { mounted.current = false; generation.current++; flight.current = false; unsubscribe?.(); };
  }, [api, pluginsApi, pluginId, hash]);
  if (!modules.length) return null;
  const locked = disabled || busy || !available || !api || !exact || Boolean(available.recoveryToken);
  const editable = () => mounted.current && owner.current.api === api && owner.current.scope === scope && !locked;
  const editValues = (moduleId: string, values: Record<string, unknown>) => {
    if (!editable()) return;
    setDraft(before => before.map(item => item.moduleId === moduleId ? { ...item, values } : item));
    setJsonDraft(before => ({ ...before, [moduleId]: JSON.stringify(values, null, 2) }));
  };
  return <details className="plugin-backend-controls"><summary>Full application modules</summary>
    <div className="plugin-backend-controls__body">
      <p>Full Node/Electron access to the whole app. These settings affect this installation, not just one brain.</p>
      <p role="status">{!api ? "Application controls are unavailable in this connection." : !entry.enabled ? "Package disabled globally; modules cannot run." : statusStale ? "Package access changed; reload current application status." : available?.effective ? "Application modules active." : busy ? "Reading application settings…" : "Application modules are off or awaiting explicit save."}{available?.detail && !statusStale ? ` ${available.detail}` : ""}</p>
      {modules.map(module => {
        const selected = draft.find(item => item.moduleId === module.id), values = selected?.values ?? module.defaults ?? {};
        return <section className="plugin-backend-module" key={module.id} aria-label={`${module.title} application module`}>
          <label className="plugin-backend-check"><input type="checkbox" aria-label={`Enable application module ${module.title}`} disabled={locked}
            checked={selected?.enabled === true} onChange={event => { if (!editable()) return; const enabled = event.currentTarget.checked; setDraft(before => before.map(item => item.moduleId === module.id ? { ...item, enabled } : item)); }} /><strong>{module.title}</strong></label>
          <p>{module.description}</p>
          <div className="plugin-backend-fields">{settingsFields(module, values, locked, (key, value) => editValues(module.id, { ...values, [key]: value }))}</div>
          <details><summary>Source and advanced settings</summary><pre>{module.source}</pre>
            <label>Settings JSON<textarea aria-label={`${module.title} application settings JSON`} disabled={locked} spellCheck={false}
              value={jsonDraft[module.id] ?? JSON.stringify(values, null, 2)} onChange={event => {
                if (!editable()) return;
                const value = event.currentTarget.value; setJsonDraft(before => ({ ...before, [module.id]: value }));
                try { const values = backendJsonObject(value); setDraft(before => before.map(item => item.moduleId === module.id ? { ...item, values } : item)); }
                catch { /* Keep authored invalid JSON until corrected or explicitly submitted. */ }
              }} /></label></details>
        </section>;
      })}
      <div className="plugin-manager__actions">
        <button type="button" className="button button--primary" disabled={locked} onClick={() => {
          try {
            const selections = draft.map(item => ({ ...item, values: backendJsonObject(jsonDraft[item.moduleId] ?? "{}") }));
            void run(() => api!.configure({ pluginId, contentSha256: hash, expectedRevision: available!.revision, selections }), "Application module settings saved.");
          } catch (failure) { setError(failure instanceof Error ? failure.message : "Check settings JSON."); }
        }}>Save application settings</button>
        <button type="button" className="button" disabled={locked} onClick={() => void run(() => api!.revoke(pluginId, hash, available!.revision), "Application modules disabled. Prior effects are not undone.")}>Disable application modules</button>
        <button type="button" className="button" disabled={disabled || busy || !api} onClick={() => void run(() => api!.inspect(pluginId, hash), undefined, true)}>Reload application settings</button>
        {available?.recoveryToken && api?.reset ? <button type="button" className="button" disabled={disabled || busy || !exact} onClick={() => void run(async () => {
          await api.reset!({ expectedRecoveryToken: available.recoveryToken! });
          return api.inspect(pluginId, hash);
        }, "Damaged application settings were backed up; all application modules were reset to Off.")}>Back up damaged settings & reset application modules</button> : null}
      </div>
      <PluginApplicationGuide />
      {error ? <p role="alert" className="plugin-manager__error">{error}</p> : null}
    </div>
  </details>;
}
