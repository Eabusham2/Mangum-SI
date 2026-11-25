import { useEffect, useState } from "react";
import type { OmniPluginPackage } from "../../shared/plugins";
import type { PluginBackendModuleDefinition } from "../../shared/pluginBackend";
import { PLUGIN_BACKEND_STARTERS, addPluginBackendStarter, backendJsonObject, removePluginBackendModule, replacePluginBackendModule } from "./pluginBackendDraft";
import { PluginBackendSdkGuide } from "./PluginBackendControls";
import "./pluginBackendControls.css";

/** Draft-only native source editor; saving does not execute module code. */
export function PluginBackendAuthoring({ packageValue, onChange, disabled = false }: {
  packageValue: OmniPluginPackage; onChange(value: OmniPluginPackage): void; disabled?: boolean;
}) {
  const modules = packageValue.manifest.backendModules ?? [];
  const [selectedId, setSelectedId] = useState("");
  const selected = modules.find(module => module.id === selectedId) ?? modules[0];
  const [schemaText, setSchemaText] = useState("{}"), [defaultsText, setDefaultsText] = useState("{}");
  const [error, setError] = useState("");
  const schema = JSON.stringify(selected?.settingsSchema ?? {}, null, 2), defaults = JSON.stringify(selected?.defaults ?? {}, null, 2);
  useEffect(() => { setSchemaText(schema); setDefaultsText(defaults); setError(""); }, [selected?.id, schema, defaults]);
  const edit = (next: Partial<PluginBackendModuleDefinition>) => {
    if (!selected || disabled) return;
    try {
      onChange(replacePluginBackendModule(packageValue, selected.id, { ...selected, ...next }));
      if (next.id !== undefined) setSelectedId(next.id);
      setError("");
    } catch (failure) { setError(failure instanceof Error ? failure.message : "Check the backend module draft."); }
  };
  return <details className="plugin-backend-authoring"><summary>Native AI backend modules</summary>
    <div className="plugin-backend-authoring__body">
      <p>Edit inference, branching, parameter updates, recall or training in Python. These are unrestricted native modules, separate from the isolated JavaScript feature runtime.</p>
      <p>Adding or saving a draft never runs it. Enable the modules you want and save their settings for an instance.</p>
      <div className="plugin-manager__actions" role="group" aria-label="Add backend module">
        {PLUGIN_BACKEND_STARTERS.map(starter => <button type="button" className="button" disabled={disabled} title={starter.description} key={starter.id}
          onClick={() => { const result = addPluginBackendStarter(packageValue, starter.id); onChange(result.packageValue); setSelectedId(result.moduleId); }}>+ {starter.title}</button>)}
      </div>
      {modules.length > 1 ? <div className="plugin-manager__actions" role="group" aria-label="Edit backend module">
        {modules.map(module => <button type="button" className="button" key={module.id} disabled={disabled} aria-pressed={selected?.id === module.id}
          onClick={() => setSelectedId(module.id)}>{module.title}</button>)}
      </div> : null}
      {selected ? <section className="plugin-backend-authoring__module" aria-label="Native backend module editor">
        <div className="plugin-backend-fields">
          <label>Backend module name<input value={selected.title} disabled={disabled} onChange={event => edit({ title: event.currentTarget.value })} /></label>
          <label>Backend module ID<input value={selected.id} disabled={disabled} spellCheck={false} onChange={event => edit({ id: event.currentTarget.value })} /></label>
        </div>
        <label>Backend description<input value={selected.description} disabled={disabled} onChange={event => edit({ description: event.currentTarget.value })} /></label>
        <label>Python source<textarea aria-label="Native backend Python" value={selected.source} disabled={disabled} spellCheck={false}
          onChange={event => edit({ source: event.currentTarget.value })} /></label>
        <details><summary>Settings controls & defaults</summary>
          <p>Boolean schema properties become ticks. Numbers, text and enums get fields; arbitrary nested settings remain editable as JSON.</p>
          <label>Settings JSON Schema<textarea aria-label="Backend settings schema" value={schemaText} disabled={disabled} spellCheck={false}
            onChange={event => setSchemaText(event.currentTarget.value)} /></label>
          <label>Default settings JSON<textarea aria-label="Backend default settings" value={defaultsText} disabled={disabled} spellCheck={false}
            onChange={event => setDefaultsText(event.currentTarget.value)} /></label>
          <button type="button" className="button" disabled={disabled} onClick={() => {
            try { edit({ settingsSchema: backendJsonObject(schemaText, "Settings schema"), defaults: backendJsonObject(defaultsText, "Defaults") }); }
            catch (failure) { setError(failure instanceof Error ? failure.message : "Check schema and defaults JSON."); }
          }}>Apply schema & defaults to draft</button>
        </details>
        <div><button type="button" className="button" disabled={disabled} onClick={() => onChange(removePluginBackendModule(packageValue, selected.id))}>Remove backend module from draft</button></div>
      </section> : null}
      <PluginBackendSdkGuide />
      {error ? <p role="alert" className="plugin-manager__error">{error}</p> : null}
    </div>
  </details>;
}
