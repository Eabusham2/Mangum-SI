import { useState } from "react";
import { MCP_PRESETS, type McpCatalogSnapshot, type McpPreset, type McpPresetDraft } from "../../shared/mcpPresets";
import { McpPresetReview } from "./McpPresetPicker";
import { PersonalizationPanel } from "./PersonalizationPanel";
import "./connectedApps.css";

export function matchingIntegrationPresets(search: string) {
  const terms = search.toLocaleLowerCase().trim().split(/\s+/).filter(Boolean);
  return MCP_PRESETS.filter(preset => terms.every(term => `${preset.label} ${preset.category} ${preset.scope}`.toLocaleLowerCase().includes(term)));
}

/** Browsing and choosing only prepare the existing explicit setup flow. */
export function IntegrationAdder({ id, onChoose, onCustom, onPluginMaker, onCreativeCloud, onGoogleWorkspace, onBrowse,
  loadCatalog, creativeCloudAvailable = false, disabled = false }: {
  id?: string;
  onChoose(draft: McpPresetDraft, preset: McpPreset): void;
  onCustom(): void; onPluginMaker(): void; onCreativeCloud(): void;
  onGoogleWorkspace?(): void;
  loadCatalog?(): Promise<McpCatalogSnapshot>;
  onBrowse?(): void;
  creativeCloudAvailable?: boolean; disabled?: boolean;
}) {
  const [search, setSearch] = useState(""), [selected, setSelected] = useState("");
  const [catalog, setCatalog] = useState<McpCatalogSnapshot>();
  const [libraryOpen, setLibraryOpen] = useState(false);
  const libraryId = id ? `${id}-library` : "integration-mcp-library";
  const presets = matchingIntegrationPresets(search), selectedPreset = presets.find(value => value.id === selected);
  const listings = catalog?.entries.find(entry => entry.id === selected)?.listings;
  const preset = selectedPreset && listings?.length ? { ...selectedPreset, sources: [...selectedPreset.sources, ...listings] } : selectedPreset;
  const cloudMatches = search.toLocaleLowerCase().trim().split(/\s+/).filter(Boolean)
    .every(term => "adobe creative cloud libraries design account".includes(term));
  const googleMatches = onGoogleWorkspace && search.toLocaleLowerCase().trim().split(/\s+/).filter(Boolean)
    .every(term => "google workspace g suite gsuite gmail mail drive docs sheets slides calendar".includes(term));
  return <><details id={id} className="integration-adder" onToggle={event => {
    if (!event.currentTarget.open) return;
    onBrowse?.();
    if (loadCatalog) void loadCatalog().then(setCatalog).catch(() => undefined);
  }}>
    <summary>Add an app or integration</summary>
    <label>Find an app<input type="search" value={search} disabled={disabled} placeholder="Search apps and integrations"
      onChange={event => setSearch(event.currentTarget.value)} /></label>
    <div className="integration-adder__catalog" role="group" aria-label="Available integration setup options">
      {googleMatches ? <button type="button" disabled={disabled} onClick={onGoogleWorkspace}>
        <strong>Connect Google Workspace</strong><small>Gmail, Drive, Docs, Sheets, Slides and Calendar · one Google sign-in</small>
      </button> : null}
      {cloudMatches && creativeCloudAvailable ? <button type="button" disabled={disabled} onClick={onCreativeCloud}>
        <strong>Adobe Creative Cloud</strong><small>Sign in to use Creative Cloud Libraries</small>
      </button> : null}
      {presets.map(value => <button type="button" key={value.id} aria-pressed={selected === value.id} disabled={disabled}
        onClick={() => setSelected(value.id)}><strong>{value.label}</strong><small>{value.status === "documentation-only" ? "Developer documentation only"
          : value.status === "preview" ? "Provider preview · setup required" : value.transport === "http" ? "Account or service connection" : "Installed local bridge"}</small></button>)}
    </div>
    {!presets.length && !googleMatches && !(cloudMatches && creativeCloudAvailable) ? <p>No matching built-in setup. Add a custom connection or make an integration below.</p> : null}
    {preset ? <McpPresetReview preset={preset} disabled={disabled} onChoose={onChoose} label={`Set up ${preset.label}`} /> : null}
    <div className="integration-adder__actions">
      <button type="button" className="button button--secondary" disabled={disabled} aria-haspopup="dialog" aria-expanded={libraryOpen}
        aria-controls={libraryOpen ? libraryId : undefined} onClick={() => setLibraryOpen(true)}>Browse MCP Library</button>
      <button type="button" className="button button--secondary" disabled={disabled} onClick={onCustom}>Custom connection</button>
      <button type="button" className="button button--secondary" disabled={disabled} onClick={onPluginMaker}>Make an integration</button>
    </div>
  </details>
    {libraryOpen ? <PersonalizationPanel id={libraryId} initialView="mcp-library"
      api={window.omni?.userProfile} onClose={() => setLibraryOpen(false)} /> : null}
  </>;
}
