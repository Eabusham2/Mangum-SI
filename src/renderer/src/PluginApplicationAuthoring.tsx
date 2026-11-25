import { useEffect, useState } from "react";
import type { OmniPluginPackage } from "../../shared/plugins";
import type { PluginApplicationModuleDefinition } from "../../shared/pluginApplication";
import { backendJsonObject } from "./pluginBackendDraft";
import { APPLICATION_STARTERS, addApplicationStarter, removeApplicationModule, replaceApplicationModule } from "./pluginApplicationDraft";
import { PluginApplicationGuide } from "./PluginApplicationControls";
import "./pluginBackendControls.css";

/** Draft-only editor: source is never evaluated in the renderer or on save. */
export function PluginApplicationAuthoring({ packageValue, onChange, disabled = false }: {
  packageValue: OmniPluginPackage; onChange(value: OmniPluginPackage): void; disabled?: boolean;
}) {
  const modules = packageValue.manifest.applicationModules ?? [];
  const [selectedId, setSelectedId] = useState("");
  const selected = modules.find(module => module.id === selectedId) ?? modules[0];
  const [schemaText, setSchemaText] = useState("{}"), [defaultsText, setDefaultsText] = useState("{}"), [error, setError] = useState("");
  const schema = JSON.stringify(selected?.settingsSchema ?? {}, null, 2), defaults = JSON.stringify(selected?.defaults ?? {}, null, 2);
  useEffect(() => { setSchemaText(schema); setDefaultsText(defaults); setError(""); }, [selected?.id, schema, defaults]);
  const edit = (change: Partial<PluginApplicationModuleDefinition>) => {
    if (!selected || disabled) return;
    onChange(replaceApplicationModule(packageValue, selected.id, { ...selected, ...change }));
    if (change.id !== undefined) setSelectedId(change.id);
  };
  return <details className="plugin-backend-authoring"><summary>Full application modules</summary>
    <div className="plugin-backend-authoring__body">
      <p>Trusted JavaScript can extend the entire app: cloud hosts, inference routing, tools, windows, menus and UI. It runs in Electron Main with full Node access, not a sandbox.</p>
      <div className="plugin-manager__actions" role="group" aria-label="Add application module">{APPLICATION_STARTERS.map(starter =>
        <button type="button" className="button" disabled={disabled} key={starter.id} onClick={() => {
          const next = addApplicationStarter(packageValue, starter.id); onChange(next.packageValue); setSelectedId(next.moduleId);
        }}>+ {starter.title}</button>)}</div>
      {modules.length > 1 ? <div className="plugin-manager__actions" role="group" aria-label="Edit application module">{modules.map(module =>
        <button type="button" className="button" disabled={disabled} key={module.id} aria-pressed={selected?.id === module.id}
          onClick={() => setSelectedId(module.id)}>{module.title}</button>)}</div> : null}
      {selected ? <section className="plugin-backend-authoring__module" aria-label="Application module editor">
        <div className="plugin-backend-fields">
          <label>Application module name<input value={selected.title} disabled={disabled} onChange={event => edit({ title: event.currentTarget.value })} /></label>
          <label>Application module ID<input value={selected.id} disabled={disabled} spellCheck={false} onChange={event => edit({ id: event.currentTarget.value })} /></label>
        </div>
        <label>Description<input value={selected.description} disabled={disabled} onChange={event => edit({ description: event.currentTarget.value })} /></label>
        <label>Main-process JavaScript<textarea aria-label="Application JavaScript" value={selected.source} disabled={disabled} spellCheck={false}
          onChange={event => edit({ source: event.currentTarget.value })} /></label>
        <details><summary>Settings controls & defaults</summary>
          <label>Settings JSON Schema<textarea aria-label="Application settings schema" value={schemaText} disabled={disabled} spellCheck={false} onChange={event => setSchemaText(event.currentTarget.value)} /></label>
          <label>Default settings JSON<textarea aria-label="Application default settings" value={defaultsText} disabled={disabled} spellCheck={false} onChange={event => setDefaultsText(event.currentTarget.value)} /></label>
          <button type="button" className="button" disabled={disabled} onClick={() => {
            try { edit({ settingsSchema: backendJsonObject(schemaText, "Settings schema"), defaults: backendJsonObject(defaultsText, "Defaults") }); setError(""); }
            catch (failure) { setError(failure instanceof Error ? failure.message : "Check the schema and defaults."); }
          }}>Apply application schema & defaults</button>
        </details>
        <button type="button" className="button" disabled={disabled} onClick={() => onChange(removeApplicationModule(packageValue, selected.id))}>Remove application module from draft</button>
      </section> : null}
      <p>Importing, pasting or saving does not run this code. Enable the exact modules in the installed package’s controls; no separate approval is required.</p>
      <PluginApplicationGuide />
      {error ? <p role="alert" className="plugin-manager__error">{error}</p> : null}
    </div>
  </details>;
}
