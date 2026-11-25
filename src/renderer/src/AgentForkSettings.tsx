import { useEffect, useId, useRef, useState } from "react";
import type { BrainDocument } from "../../shared/types";
import type { AgentForkApi, AgentForkPolicy, AgentForkSettings as AgentForkPreferences, AgentForkSettingsUpdate, AgentForkStatus } from "../../shared/agentFork";
import "./agentForkSettings.css";

export type AgentForkConfigPatch = AgentForkPreferences;
const currentApi = (): AgentForkApi | undefined => typeof window === "undefined" ? undefined : window.omni?.agentForks;
const samePreferences = (a: AgentForkConfigPatch, b: AgentForkConfigPatch) => a.agentForkEnabled === b.agentForkEnabled &&
  a.agentMaxConcurrent === b.agentMaxConcurrent && a.agentBranchOverrideEnabled === b.agentBranchOverrideEnabled;
const validPolicy = (value: AgentForkPolicy | null): value is AgentForkPolicy => Boolean(value && /^[a-f0-9]{64}$/.test(value.revision) && value.settings &&
  typeof value.settings.agentForkEnabled === "boolean" && typeof value.settings.agentBranchOverrideEnabled === "boolean" &&
  Number.isSafeInteger(value.settings.agentMaxConcurrent) && value.settings.agentMaxConcurrent >= 1);

export function agentForkMaximum(value: string): number | undefined {
  if (!/^\d+$/.test(value.trim())) return undefined;
  const count = Number(value);
  return Number.isSafeInteger(count) && count >= 1 ? count : undefined;
}
const countText = (value: number) => value.toLocaleString();
const bytesText = (value: number | null): string => value === null || !Number.isFinite(value) || value < 0 ? "Unavailable"
  : value >= 1024 ** 3 ? `${(value / 1024 ** 3).toFixed(1)} GiB` : value >= 1024 ** 2 ? `${(value / 1024 ** 2).toFixed(1)} MiB` : `${Math.ceil(value).toLocaleString()} bytes`;
const ownStatus = (value: AgentForkStatus, brainId: string) => value.brainId === brainId && typeof value.rootBrainId === "string" && value.rootBrainId.length > 0 &&
  Number.isSafeInteger(value.activeAgents) && value.activeAgents >= 0 && (value.capacity === null || Number.isSafeInteger(value.capacity) && value.capacity >= 0) &&
  (value.policy === null || validPolicy(value.policy));

/** Status is an owner-bound resource estimate. It neither creates nor resumes an agent. */
function useAgentForkStatus(brainId: string, api?: AgentForkApi) {
  const [snapshot, setSnapshot] = useState<{ brainId: string; api: AgentForkApi; value: AgentForkStatus }>();
  const [error, setError] = useState(""), [loading, setLoading] = useState(false);
  const owner = useRef({ brainId, api }); owner.current = { brainId, api };
  const latest = useRef<{ brainId: string; api: AgentForkApi; value: AgentForkStatus } | undefined>(undefined);
  const mounted = useRef(false), lifetime = useRef(0), readNumber = useRef(0);
  const refresh = async (): Promise<void> => {
    if (!api || !mounted.current || owner.current.brainId !== brainId || owner.current.api !== api) return;
    const generation = lifetime.current, request = ++readNumber.current; setLoading(true);
    const current = () => mounted.current && generation === lifetime.current && request === readNumber.current && owner.current.brainId === brainId && owner.current.api === api;
    try {
      const value = await api.status(brainId);
      if (!current()) return;
      if (!ownStatus(value, brainId)) throw new Error("Foreign agent status");
      latest.current = { brainId, api, value }; setSnapshot(latest.current); setError("");
    } catch {
      if (current()) { latest.current = undefined; setSnapshot(undefined); setError("Agent resource status is unavailable. Your allocation has not been changed."); }
    } finally { if (current()) setLoading(false); }
  };
  useEffect(() => {
    mounted.current = true; lifetime.current++; readNumber.current++; latest.current = undefined; setSnapshot(undefined); setError(""); setLoading(Boolean(api));
    let timer: ReturnType<typeof setTimeout> | undefined;
    const generation = lifetime.current;
    const active = () => mounted.current && generation === lifetime.current && owner.current.brainId === brainId && owner.current.api === api;
    const poll = async () => {
      await refresh();
      if (active() && api) timer = setTimeout(() => void poll(), 5000);
    };
    const unsubscribe = api?.onChange?.(value => {
      if (!api || !active() || !ownStatus(value, brainId)) return;
      // The host publishes a complete status snapshot. Reading again here can
      // create a status -> event -> status loop as resource estimates change.
      readNumber.current++; latest.current = { brainId, api, value }; setSnapshot(latest.current); setError(""); setLoading(false);
    });
    if (api) void poll();
    return () => { mounted.current = false; lifetime.current++; readNumber.current++; latest.current = undefined; if (timer !== undefined) clearTimeout(timer); unsubscribe?.(); };
  }, [brainId, api]);
  const status = snapshot?.brainId === brainId && snapshot.api === api ? snapshot.value : undefined;
  const currentStatus = () => mounted.current && owner.current.brainId === brainId && owner.current.api === api && latest.current?.brainId === brainId && latest.current.api === api ? latest.current.value : undefined;
  const invalidate = () => { if (mounted.current && owner.current.brainId === brainId && owner.current.api === api) { readNumber.current++; latest.current = undefined; setSnapshot(undefined); } };
  return { status, error, loading, refresh, currentStatus, invalidate };
}

function ResourcePauseNotice({ status, onOpenAllocation, onResume, busy = false, disabled = false, managedByMain = false }: {
  status?: AgentForkStatus; onOpenAllocation?: () => void; onResume?(): void; busy?: boolean; disabled?: boolean; managedByMain?: boolean;
}) {
  if (!status?.paused) return null;
  return <section className="agent-fork-pause" role="alert" aria-label="Agent allocation pause">
    <strong>Paused / pausing at a safe boundary</strong>
    <p>{status.reason || "This brain has grown close to the resources you allocated."}</p>
    <p>{status.capacity === null ? "Current capacity is unavailable. Review your allocation; new work stays guarded until its fit can be verified."
      : status.canReduceAgents && status.activeAgents > 0
      ? "Lower the agent limit or disable agents to free room, or review your allocation."
      : "No active agents can be reduced. More allocated memory or storage is needed; choose available resources or acquire more before resuming."}</p>
    {managedByMain ? <p>Agent settings and the shared allocation are managed by the main brain.</p> : null}
    <div className="agent-fork-settings__actions"><button type="button" className="button" disabled={disabled || busy || !onOpenAllocation} onClick={onOpenAllocation}>{managedByMain ? "Open main brain settings" : "Review allocation"}</button>
      {onResume ? <button type="button" className="button" disabled={disabled || busy} onClick={onResume}>{busy ? "Checking fit…" : managedByMain ? "Resume main brain family" : "Resume after changes"}</button> : null}</div>
    <p className="agent-fork-settings__note">Allocation is never raised automatically. Resume checks the current fit.</p>
  </section>;
}

/** Optional always-visible chat warning; it does not need the settings panel to be open. */
export function AgentResourceNotice({ brainId, api = currentApi(), onOpenAllocation, onOpenMainBrain, disabled = false }: {
  brainId: string; api?: AgentForkApi; onOpenAllocation(): void; onOpenMainBrain?(rootBrainId: string): void; disabled?: boolean;
}) {
  const { status, error: statusError, refresh } = useAgentForkStatus(brainId, api);
  const [busy, setBusy] = useState(false), [error, setError] = useState("");
  const owner = useRef({ brainId, api }); owner.current = { brainId, api };
  const mounted = useRef(false), lifetime = useRef(0), running = useRef(false);
  useEffect(() => {
    mounted.current = true; lifetime.current++; running.current = false; setBusy(false); setError("");
    return () => { mounted.current = false; lifetime.current++; running.current = false; };
  }, [brainId, api]);
  const resume = async () => {
    if (!api || disabled || running.current || !mounted.current || owner.current.brainId !== brainId || owner.current.api !== api) return;
    const generation = lifetime.current; running.current = true; setBusy(true); setError("");
    const current = () => mounted.current && generation === lifetime.current && owner.current.brainId === brainId && owner.current.api === api;
    try {
      const result = await api.resume(brainId);
      if (!current()) return;
      if (result.brainId !== brainId) throw new Error("Foreign resume result");
      await refresh();
    } catch { if (current()) setError("Could not resume within the current allocation. Review its fit and try again."); }
    finally { if (current()) { running.current = false; setBusy(false); } }
  };
  if (!status?.paused && !error && !statusError) return null;
  const mainBrainId = status && status.rootBrainId !== brainId ? status.rootBrainId : undefined;
  return <div className="agent-fork-resource-notice"><ResourcePauseNotice status={status}
    onOpenAllocation={mainBrainId ? onOpenMainBrain ? () => onOpenMainBrain(mainBrainId) : undefined : onOpenAllocation}
    onResume={api ? () => void resume() : undefined} busy={busy} disabled={disabled} managedByMain={Boolean(mainBrainId)} />
    {statusError ? <p role="alert">{statusError}</p> : null}
    {error ? <p role="alert">{error}</p> : null}</div>;
}

type AgentDraft = { brainId: string; revision: string; enabled: boolean; maximum: string; override: boolean };
const draftForPolicy = (brainId: string, policy: AgentForkPolicy): AgentDraft => ({ brainId, revision: policy.revision,
  enabled: policy.settings.agentForkEnabled, maximum: String(policy.settings.agentMaxConcurrent), override: policy.settings.agentBranchOverrideEnabled });

export function AgentForkSettings({ brain, onSave, onOpenAllocation, onOpenMainBrain, api = currentApi(), disabled = false }: {
  brain: BrainDocument; onSave(request: AgentForkSettingsUpdate): Promise<void>; onOpenAllocation(): void;
  onOpenMainBrain?(rootBrainId: string): void; api?: AgentForkApi; disabled?: boolean;
}) {
  const headingId = useId(), brainId = brain.id;
  const [draft, setDraft] = useState<AgentDraft>();
  const [busy, setBusy] = useState(""), [notice, setNotice] = useState(""), [error, setError] = useState("");
  const owner = useRef({ brainId, api }); owner.current = { brainId, api };
  const mounted = useRef(false), lifetime = useRef(0), action = useRef<object | undefined>(undefined);
  const { status, error: statusError, loading, refresh, currentStatus, invalidate } = useAgentForkStatus(brainId, api);
  const policy = status?.policy && validPolicy(status.policy) ? status.policy : undefined;
  const revision = policy?.revision;
  const mainBrainId = status && status.rootBrainId !== brainId ? status.rootBrainId : undefined;
  const currentDraft = policy ? draft?.brainId === brainId && draft.revision === policy.revision ? draft : draftForPolicy(brainId, policy) : undefined;
  useEffect(() => {
    mounted.current = true; lifetime.current++; action.current = undefined; setBusy(""); setError(""); setNotice("");
    return () => { mounted.current = false; lifetime.current++; action.current = undefined; };
  }, [brainId, api]);
  useEffect(() => { setDraft(policy ? draftForPolicy(brainId, policy) : undefined); }, [brainId, api, revision]);
  const owned = () => mounted.current && owner.current.brainId === brainId && owner.current.api === api;
  const currentRootPolicy = () => {
    const value = currentStatus();
    return value?.rootBrainId === brainId && value.policy && validPolicy(value.policy) ? value.policy : undefined;
  };
  const edit = (patch: Partial<AgentDraft>) => {
    if (!owned() || disabled || action.current || !currentDraft || !policy || currentRootPolicy()?.revision !== policy.revision) return;
    setDraft({ ...currentDraft, ...patch }); setError(""); setNotice("");
  };
  const parsedCount = currentDraft ? agentForkMaximum(currentDraft.maximum) : undefined;
  // Disabling agents must remain possible even after an unfinished numeric edit.
  const count = currentDraft?.enabled ? parsedCount : parsedCount ?? policy?.settings.agentMaxConcurrent;
  const desired: AgentForkConfigPatch | undefined = currentDraft && policy ? { agentForkEnabled: currentDraft.enabled,
    agentMaxConcurrent: count ?? policy.settings.agentMaxConcurrent, agentBranchOverrideEnabled: currentDraft.override } : undefined;
  const dirty = Boolean(policy && desired && (count === undefined || !samePreferences(policy.settings, desired)));
  const run = async (kind: "save" | "resume") => {
    if (!owned() || disabled || action.current) return;
    if (kind === "save" && (!policy || !desired || mainBrainId || !dirty || count === undefined || currentRootPolicy()?.revision !== policy.revision)) return;
    if (kind === "resume" && (!api || dirty || !currentStatus())) return;
    const request = {}, generation = lifetime.current; action.current = request; setBusy(kind); setNotice(""); setError("");
    const current = () => owned() && generation === lifetime.current && action.current === request;
    try {
      if (kind === "save") {
        await onSave({ settings: { ...desired! }, expectedRevision: policy!.revision });
        if (!current()) return;
        await refresh();
        if (current()) {
          const latestPolicy = currentRootPolicy();
          setNotice(latestPolicy && samePreferences(latestPolicy.settings, desired!)
            ? "Agent settings saved. Your allocation was not increased."
            : "Save acknowledged. Review the latest agent policy before making another change.");
        }
      } else {
        const result = await api!.resume(brainId);
        if (!current()) return;
        if (result.brainId !== brainId) throw new Error("Foreign resume result");
        setNotice(result.paused ? "The allocation still does not fit. Work remains paused." : "The resource pause was cleared within the current allocation.");
        await refresh();
      }
    } catch (failure) {
      if (!current()) return;
      if (kind === "save") {
        const message = failure instanceof Error ? failure.message : "";
        const conflict = /stale|changed.*(?:window|revision)|AGENT_FORK_SETTINGS_CHANGED/i.test(message);
        invalidate(); await refresh();
        if (current()) setError(conflict
          ? "Agent settings changed in another window. Your stale changes were not applied. Review the latest policy before saving again; nothing was retried."
          : "Agent settings could not be confirmed. The latest policy was requested; review it before saving again. Nothing was retried.");
      } else setError("Could not resume within the current allocation. Review its fit and try again.");
    } finally { if (current()) { action.current = undefined; setBusy(""); } }
  };
  const openMain = mainBrainId && onOpenMainBrain ? () => {
    if (owned() && currentStatus()?.rootBrainId === mainBrainId) onOpenMainBrain(mainBrainId);
  } : undefined;
  const allocationAction = mainBrainId ? openMain : onOpenAllocation;
  return <section className="surface agent-fork-settings" aria-labelledby={headingId} aria-busy={Boolean(busy)}>
    <h2 id={headingId}>Agent settings</h2>
    <p>Helper models and Omni brain forks share the agent limit and selected allocation.</p>
    <ResourcePauseNotice status={status} onOpenAllocation={allocationAction} onResume={api && !dirty ? () => void run("resume") : undefined}
      busy={busy === "resume"} disabled={disabled || Boolean(busy)} managedByMain={Boolean(mainBrainId)} />
    {status ? <div className="agent-fork-settings__status" role="status">
      <p>{countText(status.activeAgents)} active Omni {status.activeAgents === 1 ? "fork" : "forks"}. {status.capacity === null ? "Fork capacity estimate unavailable." : `Estimated room for up to ${countText(status.capacity)} Omni forks within your allocation.`}</p>
      <details><summary>Allocation estimate</summary><dl><div><dt>Current allocation</dt><dd>{bytesText(status.allocationBytes)}</dd></div>
        <div><dt>Estimated per agent</dt><dd>{bytesText(status.estimatedAgentBytes)}</dd></div></dl>
        <p>Estimates can change as the brain grows; the runtime checks actual fit before work.</p></details>
    </div> : <p role="status">{api ? loading ? "Checking agent resources…" : "Agent resource estimate unavailable." : "Agent resource status is unavailable in this renderer."}</p>}
    {mainBrainId ? <div role="status"><p>This active agent’s settings are managed by the main brain. Edit that policy rather than this child’s saved config.</p>
      {!status?.paused ? <button type="button" className="button" disabled={disabled || Boolean(busy) || !openMain} onClick={openMain}>Open main brain settings</button> : null}</div>
      : policy && currentDraft ? <form onSubmit={event => { event.preventDefault(); void run("save"); }}>
        <label className="agent-fork-settings__check"><input type="checkbox" aria-label="Allow this brain to make agents" checked={currentDraft.enabled}
          disabled={disabled || Boolean(busy)} onChange={event => edit({ enabled: event.currentTarget.checked })} /><span>Allow this brain to make agents</span></label>
        {currentDraft.enabled ? <>
          <label className="agent-fork-settings__maximum">Maximum simultaneous agents<input type="number" aria-label="Maximum simultaneous agents" min={1} step={1} inputMode="numeric"
            value={currentDraft.maximum} disabled={disabled || Boolean(busy)} aria-invalid={count === undefined} onChange={event => edit({ maximum: event.currentTarget.value })} /></label>
          {count === undefined ? <p className="agent-fork-settings__error" role="alert">Use a whole number of at least 1 within the supported integer range.</p> : null}
          <label className="agent-fork-settings__check"><input type="checkbox" aria-label="Allow main brain to choose agent Best Work" checked={currentDraft.override}
            disabled={disabled || Boolean(busy)} onChange={event => edit({ override: event.currentTarget.checked })} /><span>Allow main brain to choose agent Best Work</span></label>
          <p className="agent-fork-settings__note">Off by default: agents inherit this brain’s Best Work setting. When allowed, the main brain may choose it per agent.</p>
        </> : null}
        <div className="agent-fork-settings__actions"><button type="submit" className="button button--primary" disabled={disabled || Boolean(busy) || !dirty || count === undefined}>{busy === "save" ? "Saving…" : "Save agent settings"}</button>
          {!status?.paused ? <button type="button" className="button" disabled={disabled || Boolean(busy)} onClick={onOpenAllocation}>Review allocation</button> : null}</div>
      </form> : <p role="status">Current agent policy is unavailable. Editing stays off until it is verified.</p>}
    {statusError ? <p className="agent-fork-settings__error" role="alert">{statusError}</p> : null}
    {error ? <p className="agent-fork-settings__error" role="alert">{error}</p> : null}
    {notice ? <p role="status">{notice}</p> : null}
  </section>;
}
