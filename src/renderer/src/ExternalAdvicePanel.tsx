import { useEffect, useRef, useState } from "react";
import { AgentParentContextChoice, type AgentSharingChoice } from "./AgentParentContextChoice";
import type { ExternalAdviceApi, ExternalAdviceChannel, ExternalAdviceChannelConfiguration, ExternalAdviceCredentialStatus, ExternalAdvicePreview, ExternalAdviceProvider, ExternalAdviceRequest, ExternalAdviceSettings } from "../../shared/externalAdvice";
import { conciseUiMessage } from "./uiPresentation";
import { advicePanelActive, emptyAdvicePanel, mergeAdvicePanel } from "./externalAdvicePresentation";
import { ExternalAdviceModelPicker } from "./ExternalAdviceModelPicker";
import "./externalAdvice.css";
import { useWorkspaceDomIds } from "./WorkspaceDomScope";
import { MODEL_PROVIDERS, isCliModelProvider, modelProvider, modelProviderEndpoint, providerEndpointConfigurable } from "../../shared/modelProviders";
import { CliModelConnectionControls } from "./CliModelConnectionControls";
import type { CliModelProvider } from "../../shared/cliModels";

const providers = MODEL_PROVIDERS;
const defaultConfig: ExternalAdviceChannelConfiguration = { enabled: false, provider: "openai", model: "", maxOutputTokens: 2048,
  context: { includeTask: true, includeActivity: true, maxCharacters: 16000 } };
const pending = (entry: ExternalAdviceRequest) => entry.state === "queued" || entry.state === "streaming";
export function adviceAgentSettingsSaved(settings: ExternalAdviceSettings | undefined, channel: ExternalAdviceChannel,
  draft: ExternalAdviceChannelConfiguration): boolean {
  return !!settings && draft.enabled && settings.deviceAuthority?.[channel] === true && JSON.stringify(settings[channel]) === JSON.stringify(draft);
}

/** Optional, separate advice. This is not an alternate OmniCortex chat backend. */
export function ExternalAdvicePanel({ brainId, api, hidden, onClose, initialProvider, embedded = false }: {
  /** Omit the brain for app-wide connection setup only. */
  brainId?: string; api?: ExternalAdviceApi; hidden: boolean; onClose(): void;
  /** Explicit setup entry point only; saved settings are unchanged until Save. */
  initialProvider?: ExternalAdviceProvider;
  embedded?: boolean;
}) {
  return <PanelOwner key={`${brainId}:${initialProvider ?? "saved"}`} brainId={brainId} api={api} hidden={hidden} onClose={onClose}
    initialProvider={initialProvider} embedded={embedded} />;
}
function PanelOwner({ brainId, api, hidden, onClose, initialProvider, embedded }: {
  brainId?: string; api?: ExternalAdviceApi; hidden: boolean; onClose(): void;
  initialProvider?: ExternalAdviceProvider; embedded: boolean;
}) {
  const domId = useWorkspaceDomIds();
  const [settings, setSettings] = useState<ExternalAdviceSettings>();
  const [channel, setChannel] = useState<ExternalAdviceChannel>("assistant");
  const [draft, setDraft] = useState<ExternalAdviceChannelConfiguration>(() => ({ ...defaultConfig,
    ...(initialProvider ? { provider: initialProvider } : {}) }));
  const [credentials, setCredentials] = useState<ExternalAdviceCredentialStatus[]>([]);
  const [key, setKey] = useState("");
  const [prompt, setPrompt] = useState("");
  const [agentContext, setAgentContext] = useState<AgentSharingChoice>("none");
  const [preview, setPreview] = useState<ExternalAdvicePreview>();
  const [panel, setPanel] = useState(emptyAdvicePanel);
  const entries = panel.entries;
  const [next, setNext] = useState<string>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const alive = useRef(false);
  const operationPending = useRef(false);
  const settingsReadSequence = useRef(0);
  const currentValues = useRef({ settings, draft, channel });
  currentValues.current = { settings, draft, channel };
  const appWide = brainId === undefined;
  const append = (incoming: ExternalAdviceRequest[], activeIds: readonly string[] = [], persisted?: number) =>
    setPanel(previous => mergeAdvicePanel(previous, incoming.map(request => ({ request, active: activeIds.includes(request.id), persistedCharacters: persisted }))));
  useEffect(() => {
    alive.current = true;
    if (!api) return () => { alive.current = false; };
    let current = true;
    const sequence = ++settingsReadSequence.current;
    void Promise.all([appWide ? api.globalSettings() : api.settings(brainId!), api.credentialStatus(),
      appWide ? Promise.resolve(undefined) : api.history(brainId!)]).then(([value, keys, history]) => {
      if (!current || settingsReadSequence.current !== sequence) return;
      const selected = { ...value.assistant, enabled: value.assistant.enabled && (appWide || value.deviceAuthority?.assistant === true) };
      setSettings(value); setDraft(initialProvider && selected.provider !== initialProvider
        ? { ...selected, enabled: false, provider: initialProvider, model: "", endpoint: undefined, cliExecutable: undefined, localResidentBytes: undefined } : selected); setCredentials(keys);
      if (history) {
        append(history.entries, history.activeRequestIds); setNext(history.nextAfter);
        if (history.retirementBlocked) setError(history.retirementBlocked.error);
      }
    }).catch(reason => { if (current) setError(conciseUiMessage(reason, "Assistant settings could not load.")); });
    const unsubscribe = !appWide ? api.onEvent(event => { if (current && event.brainId === brainId) append([event.request], event.active ? [event.request.id] : [], event.persistence?.persistedCharacters); }) : undefined;
    const unsubscribeSettings = api.onSettingsChanged?.(() => {
      if (operationPending.current) return;
      const nextSequence = ++settingsReadSequence.current;
      void Promise.all([appWide ? api.globalSettings() : api.settings(brainId!), api.credentialStatus()]).then(([value, keys]) => {
        if (!current || nextSequence !== settingsReadSequence.current) return;
        setPreview(undefined); setCredentials(keys);
        const latest = currentValues.current;
        const saved = latest.settings?.[latest.channel];
        if (appWide && saved && JSON.stringify(saved) !== JSON.stringify(latest.draft)) {
          setError("Model connections changed elsewhere. Close and reopen to reload before saving.");
          return;
        }
        setSettings(value); setDraft({ ...value[latest.channel], enabled: value[latest.channel].enabled && (appWide || value.deviceAuthority?.[latest.channel] === true) });
      }).catch(reason => { if (current && nextSequence === settingsReadSequence.current) setError(conciseUiMessage(reason, "Model connections could not refresh.")); });
    });
    return () => { current = false; alive.current = false; unsubscribe?.(); unsubscribeSettings?.(); };
  }, [api, brainId, appWide, initialProvider]);
  const run = async (operation: () => Promise<void>) => {
    if (operationPending.current || !api) return; operationPending.current = true; setBusy(true); setError("");
    try { await operation(); } catch (reason) { if (alive.current) setError(conciseUiMessage(reason, "The advice request could not finish.")); }
    finally { operationPending.current = false; if (alive.current) setBusy(false); }
  };
  const selectChannel = (value: ExternalAdviceChannel) => {
    if (busy) return;
    setChannel(value); setDraft(settings ? { ...settings[value], enabled: settings[value].enabled && (appWide || settings.deviceAuthority?.[value] === true) } : defaultConfig); setKey(""); setPreview(undefined); setError("");
  };
  const update = (value: Partial<ExternalAdviceChannelConfiguration>) => { setDraft(previous => ({ ...previous, ...value })); setPreview(undefined); };
  const definition = modelProvider(draft.provider), cli = isCliModelProvider(draft.provider);
  let credentialEndpoint: string | undefined;
  try { if (providerEndpointConfigurable(draft.provider) && draft.provider !== "ollama" && draft.provider !== "openai-compatible-local") credentialEndpoint = modelProviderEndpoint(draft.provider, draft.endpoint); } catch { /* Keep draft text editable; Main validates on Save. */ }
  const configured = credentials.find(item => item.provider === draft.provider && item.endpoint === credentialEndpoint);
  const settingsDirty = !adviceAgentSettingsSaved(settings, channel, draft);
  const endpointKeyReady = !providerEndpointConfigurable(draft.provider) || ["ollama", "openai-compatible-local"].includes(draft.provider) || !!credentialEndpoint;
  const active = advicePanelActive(panel, "assistant");
  const agentsApi = typeof window === "undefined" ? undefined : window.omni?.externalAgents;
  return <aside hidden={hidden} className={`external-advice-panel${embedded ? " external-advice-panel--embedded" : ""}`}
    aria-label={appWide ? "App-wide model connections" : "Separate assistant and action reviewer"} id={domId(embedded ? "external-advice-panel-embedded" : "external-advice-panel")}>
    <header><div><strong>{appWide ? "Model connections" : "Assistant & reviewer"}</strong><small>{appWide ? "Shared across the app" : "Separate from OmniCortex"}</small></div>
      <button type="button" className="button button--ghost" aria-label={appWide ? "Close model connections" : "Close assistant panel"} onClick={onClose}>Close</button></header>
    <div className="external-advice-panel__body">
      <div className="external-advice-panel__tabs" role="group" aria-label="Advice channel">
        <button type="button" className="button" aria-pressed={channel === "assistant"} onClick={() => selectChannel("assistant")}>Assistant</button>
        <button type="button" className="button" aria-pressed={channel === "reviewer"} onClick={() => selectChannel("reviewer")}>Action reviewer</button>
      </div>
      {!api ? <p role="status">The desktop advice service is unavailable.</p> : null}
      {appWide ? <details className="external-advice-panel__settings" open>
        <summary>{channel === "assistant" ? "Assistant" : "Reviewer"} settings</summary>
        {settings?.legacyConnections?.some(item => item.channel === channel) ? <details><summary>Previously saved connections</summary>
          {settings.legacyConnections.filter(item => item.channel === channel).map((item, index) => <button type="button" className="button button--ghost" key={`${item.brainId}:${index}`}
            disabled={busy} onClick={() => { setDraft({ ...item.configuration, enabled: false }); setKey(""); setPreview(undefined); }}>
            {modelProvider(item.configuration.provider).label} · {item.configuration.model} · {item.brainId}
          </button>)}
        </details> : null}
        <label className="external-advice-panel__check"><input type="checkbox" checked={draft.enabled} onChange={event => update({ enabled: event.target.checked })} />
          <span>Make this connection available across the app</span></label>
        <label>Provider<select value={draft.provider} onChange={event => { update({ provider: event.target.value as ExternalAdviceProvider, model: "", endpoint: undefined, cliExecutable: undefined, localResidentBytes: undefined }); setKey(""); }}>
          {providers.map(provider => <option key={provider.id} value={provider.id}>{provider.label}</option>)}</select></label>
        {draft.provider === "groq" && !embedded ? <small>Groq runs its hosted models online. This optional assistant/reviewer does not host or replace this brain, add local memory, or learn into OmniCortex automatically.</small> : null}
        <label>Model ID<input value={draft.model} autoComplete="off" spellCheck={false} onChange={event => update({ model: event.target.value })} placeholder={draft.provider === "opencode-cli" ? "provider/model (from OpenCode)" : definition.kind === "local" ? "Choose a model served by your local endpoint" : cli ? "Model selected by your CLI account" : "Choose a model available to your account"} /></label>
        {providerEndpointConfigurable(draft.provider) ? <label>{definition.kind === "local" ? "Local endpoint" : "HTTPS API base URL"}<input value={draft.endpoint ?? ""} onChange={event => { update({ endpoint: event.target.value }); setKey(""); }} placeholder={definition.defaultEndpoint ?? "https://your-provider.example/v1"} /></label> : null}
        {cli ? <><label>CLI executable<input value={draft.cliExecutable ?? ""} onChange={event => update({ cliExecutable: event.target.value || undefined })} placeholder={draft.provider.replace(/-cli$/, "")} /></label>
          <CliModelConnectionControls provider={draft.provider as CliModelProvider} executable={draft.cliExecutable} /></> : null}
        {definition.kind !== "api" ? <details open={draft.provider === "opencode-cli" || undefined}><summary>Local helper RAM reservation</summary><label>Reserved MiB<input type="number" min={definition.kind === "local" ? 1 : 0} placeholder={draft.provider === "opencode-cli" ? "Required; 0 for remote models" : undefined}
          value={draft.localResidentBytes === undefined ? "" : draft.localResidentBytes / 1024 ** 2} onChange={event => update({ localResidentBytes: event.target.value === "" ? undefined : Math.ceil(Number(event.target.value) * 1024 ** 2) })} /></label>
          <small>{draft.provider === "opencode-cli" ? "Enter 0 for remote models; otherwise reserve enough for the CLI and local models. RCC still charges at least 512 MiB for the CLI process. This is a reservation, not measured use."
            : "Conservative user allocation, not measured residency. Local helper chat, weight assistance and agents use this brain's RCC. Each CLI process reserves at least 512 MiB even when this is blank or zero."}</small></details> : null}
        {settings ? <ExternalAdviceModelPicker key={`${draft.provider}:${draft.endpoint ?? ""}`} brainId={settings.brainId} appWide channel={channel} settingsRevision={settings.revision} credentialRevision={configured?.revision ?? 0}
          configuration={settings[channel]} catalogConfiguration={draft} model={draft.model} api={api} onChange={model => update({ model })}
          canDiscover={settings[channel].provider === draft.provider && settings[channel].endpoint === draft.endpoint &&
            (!providerEndpointConfigurable(draft.provider) || !!settings[channel].endpoint) &&
            (definition.key !== "required" || configured?.configured === true)} /> : null}
        <label>{cli && draft.provider !== "claude-cli" ? "Host response budget hint" : "Output-token budget"}<input type="number" min={1} max={65536} value={draft.maxOutputTokens} onChange={event => update({ maxOutputTokens: Number(event.target.value) })} /></label>
        <fieldset><legend>Shared context</legend>
          <label className="external-advice-panel__check"><input type="checkbox" checked={draft.context.includeTask} onChange={event => update({ context: { ...draft.context, includeTask: event.target.checked } })} /><span>Recent user task</span></label>
          <label className="external-advice-panel__check"><input type="checkbox" checked={draft.context.includeActivity} onChange={event => update({ context: { ...draft.context, includeActivity: event.target.checked } })} /><span>Recent recorded replies and action status</span></label>
          <label>Context characters<input type="number" min={0} value={draft.context.maxCharacters} onChange={event => update({ context: { ...draft.context, maxCharacters: Number(event.target.value) } })} /></label>
        </fieldset>
        <button type="button" className="button button--primary" disabled={busy || !api || !settings} onClick={() => void run(async () => {
          const result = await api!.configureGlobal({ expectedRevision: settings!.revision, channel, configuration: draft });
          if (alive.current) { setSettings(result); setDraft(result[channel]); setPreview(undefined); }
        })}>Save {channel === "assistant" ? "assistant" : "reviewer"} settings</button>
        {definition.key === "none" ? <small>No API key is needed. Start your own trusted local server and choose an installed local model. Omni does not start it or pull models. A loopback address alone cannot guarantee that a server never forwards data.</small> : cli ? <small>The CLI keeps its own sign-in. No API key or account token is copied into Omni.</small> : <details><summary>Your provider key · {configured?.configured ? configured.persistence : definition.key === "optional" ? "optional" : "not added"}</summary>
          <label>API key<input type="password" autoComplete="new-password" value={key} onChange={event => setKey(event.target.value)} /></label>
          <div className="external-advice-panel__row"><button type="button" className="button" disabled={busy || !api || !key || !endpointKeyReady} onClick={() => void run(async () => {
            const result = await api!.saveCredential({ provider: draft.provider, ...(credentialEndpoint ? { endpoint: credentialEndpoint } : {}), credential: key }); if (alive.current) { setCredentials(result); setKey(""); setPreview(undefined); }
          })}>Save key</button><button type="button" className="button button--ghost" disabled={busy || !api || !configured?.configured} onClick={() => void run(async () => {
            const result = await api!.removeCredential(draft.provider, credentialEndpoint); if (alive.current) { setCredentials(result); setKey(""); setPreview(undefined); }
          })}>Remove key</button></div>
          <small>Keys stay on this device, outside the brain and its exports. Provider requests may incur charges.</small>
        </details>}
      </details> : <div className="external-advice-panel__settings">
        <strong>{settings?.[channel].model ? `${modelProvider(settings[channel].provider).label} · ${settings[channel].model}` : "No shared model selected"}</strong>
        <label className="external-advice-panel__check"><input type="checkbox" checked={draft.enabled} disabled={busy || !api || !settings?.[channel].model}
          onChange={event => { const enabled = event.target.checked; void run(async () => {
            const result = await api!.configure(brainId!, { expectedRevision: settings!.revision, channel, configuration: { ...settings![channel], enabled } });
            if (alive.current) { setSettings(result); setDraft({ ...result[channel], enabled: result[channel].enabled && result.deviceAuthority?.[channel] === true }); setPreview(undefined); }
          }); }} /><span>Enable {channel === "assistant" ? "assistant" : "pre-action review"} for this brain</span></label>
        <button type="button" className="button button--ghost" onClick={() => window.dispatchEvent(new CustomEvent("omni-open-model-connections"))}>Model connections</button>
      </div>}
      {appWide ? null : channel === "reviewer" ? <p>The reviewer holds new tool actions for at least one second and until review finishes. Flagged or failed reviews ask you; existing tool permissions still apply. It cannot inspect hidden intentions or guarantee safety.</p> : <>
        <label>Ask the separate assistant<textarea rows={4} value={prompt} onChange={event => { setPrompt(event.target.value); setPreview(undefined); }} placeholder="Ask for help with the task or recorded activity…" /></label>
        <AgentParentContextChoice value={agentContext} onChange={setAgentContext} disabled={busy || !agentsApi} />
        <div className="external-advice-panel__row"><button type="button" className="button" disabled={busy || !api || !prompt.trim() || active} onClick={() => void run(async () => {
          const value = await api!.preview(brainId!, { channel: "assistant", prompt }); if (alive.current) setPreview(value);
        })}>Preview shared context</button>
        <button type="button" className="button button--primary" disabled={busy || !api || !preview || active} onClick={() => void run(async () => {
          const value = await api!.start(brainId!, { channel: "assistant", prompt, requestId: crypto.randomUUID(), expectedSettingsRevision: preview!.settingsRevision, previewSha256: preview!.sha256 });
          if (alive.current) { append([value], pending(value) ? [value.id] : []); setPreview(undefined); setPrompt(""); }
        })}>Send to assistant</button>
        <button type="button" className="button" disabled={busy || !agentsApi || !prompt.trim() || settingsDirty || !draft.enabled || settings?.deviceAuthority?.[channel] !== true || !!key} onClick={() => void run(async () => {
          await agentsApi!.start(brainId!, { requestId: crypto.randomUUID(), objective: prompt, connection: { channel },
            ...(agentContext !== "none" ? { contextPolicy: agentContext } : {}) });
          if (alive.current) setAgentContext("none");
          if (alive.current) { window.dispatchEvent(new CustomEvent("omni-open-helper-agents", { detail: { brainId } })); setPrompt(""); setPreview(undefined); }
        })}>Run as agent</button></div>
        {preview ? <details open><summary>Exact request · {preview.requestText.length.toLocaleString()} characters</summary><pre tabIndex={0}>{preview.requestText}</pre>
          <small>{preview.context.items.length} recorded items · {preview.context.omittedItems.toLocaleString()} omitted{preview.context.truncated ? " · partial history" : ""}. No automatic OmniCortex learning.</small></details> : null}
      </>}
      {error ? <p role="alert" className="external-advice-panel__error">{error}</p> : null}
      {!appWide ? <section aria-label={`${channel === "assistant" ? "Assistant" : "Reviewer"} history`} className="external-advice-panel__history">
        {entries.filter(item => item.channel === channel).map(item => <article key={item.id} aria-label={`${item.provider} ${item.state}`}>
          <header><strong>{item.provider} · {item.model}</strong><span role={pending(item) && panel.live[item.id] ? "status" : undefined}>{pending(item) && !panel.live[item.id] ? "Saved prefix" : item.state}</span></header>
          <details><summary>{channel === "assistant" ? "Your request and shared context" : "Reviewed proposal and context"}</summary><pre tabIndex={0}>{item.requestText}</pre></details>
          <div className="external-advice-panel__response">{item.response || (pending(item) && panel.live[item.id] ? "Waiting for provider…" : "No text returned.")}</div>
          {(panel.persisted[item.id] ?? item.response.length) < item.response.length ? <small role="status">Latest text has not reached its saved checkpoint.</small> : null}
          {pending(item) && !panel.live[item.id] ? <small>No provider request is running for this saved prefix.</small> : null}
          {item.error ? <p role="alert">{item.error}</p> : null}
          {pending(item) && panel.live[item.id] ? <button type="button" className="button button--ghost" disabled={busy || !api} onClick={() => void run(async () => { await api!.cancel(brainId!, item.id); })}>Stop advice request</button> : null}
        </article>)}
        {next ? <button type="button" className="button" disabled={busy || !api} onClick={() => void run(async () => {
          const value = await api!.history(brainId!, { after: next }); if (alive.current) { append(value.entries, value.activeRequestIds); setNext(value.nextAfter); if (value.retirementBlocked) setError(value.retirementBlocked.error); }
        })}>More saved advice</button> : null}
      </section> : null}
    </div>
  </aside>;
}
