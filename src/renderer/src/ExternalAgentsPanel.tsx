import { useEffect, useId, useMemo, useRef, useState } from "react";
import { AgentParentContextChoice, type AgentSharingChoice } from "./AgentParentContextChoice";
import type { ExternalAgentApi, ExternalAgentEvent, ExternalAgentHistory, ExternalAgentState, ExternalAgentSummary, ExternalAgentToolEvent } from "../../shared/externalAgents";
import type { ExternalAdviceChannel } from "../../shared/externalAdvice";
import type { ActionEvent, OmniApi } from "../../shared/types";
import { Icon } from "./icons";
import { ChatToolActivityDetails } from "./ChatToolActivityDetails";
import { chatToolActivity, toolResultLabel } from "./chatToolActivity";
import { conciseUiMessage } from "./uiPresentation";
import "./externalAgents.css";

export interface ExternalAgentsPanelProps {
  brainId: string; api?: ExternalAgentApi; onClose?(): void; onConfigureModels?(): void;
}
const active = (state: ExternalAgentState): boolean => ["queued", "running", "waiting-tool", "waiting-approval"].includes(state);
const STATE_LABELS: Partial<Record<ExternalAgentState, string>> = { "waiting-tool": "Using tools", "waiting-approval": "Needs approval" };
const stateLabel = (state: ExternalAgentState): string => STATE_LABELS[state] ?? `${state[0]!.toUpperCase()}${state.slice(1)}`;
const connectionLabel = (agent: ExternalAgentSummary): string => agent.connection ? `${agent.connection.provider} · ${agent.connection.model}` : `${agent.selection.channel === "assistant" ? "Assistant" : "Reviewer"} connection`;
const owned = (agent: ExternalAgentSummary, brainId: string): boolean => agent.brainId === brainId && agent.kind === "external" && agent.mergePolicy === "messages-only" && agent.automaticLearning === false &&
  typeof agent.id === "string" && typeof agent.objective === "string" && Number.isSafeInteger(agent.revision) && agent.revision >= 0 &&
  ["queued", "running", "waiting-tool", "waiting-approval", "waiting", "complete", "cancelled", "failed", "interrupted"].includes(agent.state) &&
  ["assistant", "reviewer"].includes(agent.selection?.channel);
function currentApi(): ExternalAgentApi | undefined {
  return typeof window === "undefined" ? undefined : (window as Window & { omni?: Pick<OmniApi, "externalAgents"> }).omni?.externalAgents;
}
function mergeItems<T extends { id: string }>(incoming: T[], existing: T[], incomingWins: boolean): T[] {
  const previous = new Map(existing.map(item => [item.id, item]));
  const merged = new Map(incoming.map(item => [item.id, incomingWins ? item : previous.get(item.id) ?? item]));
  for (const item of existing) if (!merged.has(item.id)) merged.set(item.id, item);
  return [...merged.values()];
}
function appendItems<T extends { id: string }>(existing: T[], incoming: T[]): T[] {
  const values = new Map(existing.map(item => [item.id, item])); for (const item of incoming) values.set(item.id, item); return [...values.values()];
}
/** Events can outrun the initial history read. Preserve every observed record
 * while keeping the newest revision's session/duplicate-message state. */
export function mergeExternalAgentHistory(existing: ExternalAgentHistory | undefined, incoming: ExternalAgentHistory): ExternalAgentHistory {
  if (!existing) return incoming;
  const wins = incoming.revision >= existing.revision;
  return { ...(wins ? incoming : existing), messages: mergeItems(incoming.messages, existing.messages, wins),
    tools: mergeItems(incoming.tools, existing.tools, wins), requests: mergeItems(incoming.requests, existing.requests, wins) };
}
interface Scope {
  brainId: string; api?: ExternalAgentApi; closed: boolean;
  agents: Map<string, ExternalAgentSummary>; history: Map<string, ExternalAgentHistory>; loaded: Set<string>;
  reads: Map<string, number>; pending: Set<string>; live: Map<string, string>; selected: string;
  intents: Map<string, { text: string; requestId: string }>; timer?: ReturnType<typeof setTimeout>;
}

/** Display-only adapter for a host-recorded FOREIGN tool receipt. It is never
 * persisted, merged into a native trace, or submitted as learning material. */
function toolProjection(brainId: string, tool: ExternalAgentToolEvent): ActionEvent {
  const state = tool.state === "requested" ? "running" : tool.state === "interrupted" ? "stopped" : tool.state;
  const resolved = tool.invocation, matching = resolved?.brainId === brainId && !Object.hasOwn(resolved, "approvalToken") &&
    resolved.toolId === tool.result?.toolId && resolved.action === tool.result?.action;
  const displayed = matching ? resolved : tool.call;
  return { id: tool.id, brainId, state, createdAt: tool.startedAt, updatedAt: tool.finishedAt ?? tool.startedAt,
    action: { kind: "tool", source: "brain", toolId: displayed.toolId, action: displayed.action, arguments: displayed.arguments },
    execution: resolved && !matching ? undefined : tool.result };
}
function ExternalTool({ brainId, tool }: { brainId: string; tool: ExternalAgentToolEvent }) {
  const [expanded, setExpanded] = useState(false);
  const event = useMemo(() => toolProjection(brainId, tool), [brainId, tool]);
  const displayed = event.action.kind === "tool" ? event.action : tool.call;
  const recognized = toolResultLabel(event);
  return <article className="external-agents-panel__tool">
    <strong>{chatToolActivity(event).title} <small>{tool.state.replaceAll("-", " ")}</small></strong>
    <details onToggle={toggle => setExpanded(toggle.currentTarget.open)}><summary>{displayed.toolId} · {displayed.action}</summary>
      {expanded ? <><pre>{JSON.stringify(displayed.arguments, null, 2)}</pre>
        {tool.error ? <p role="alert">{tool.error}</p> : null}
        {recognized || !tool.result || tool.result.state === "approval-required" ? null : <pre>{JSON.stringify(tool.result.output ?? tool.result.error ?? null, null, 2)}</pre>}</> : null}
    </details>
    <ChatToolActivityDetails event={event} />
  </article>;
}
function ApprovalArguments({ value }: { value: Record<string, unknown> }) {
  const [expanded, setExpanded] = useState(false);
  return <details onToggle={event => setExpanded(event.currentTarget.open)}><summary>Exact requested arguments</summary>{expanded ? <pre>{JSON.stringify(value, null, 2)}</pre> : null}</details>;
}
function History({ brainId, history, live, streaming }: { brainId: string; history: ExternalAgentHistory; live?: string; streaming: boolean }) {
  const tools = new Map(history.tools.map(tool => [`${tool.turnId}\0${tool.call.id}`, tool])), shown = new Set<string>();
  return <>
    {history.messages.map(message => {
      const key = `${message.turnId}\0${message.toolCallId ?? ""}`;
      if (message.role === "tool" && tools.has(key)) {
        const tool = tools.get(key)!; if (shown.has(tool.id)) return null; shown.add(tool.id);
        return <ExternalTool key={tool.id} brainId={brainId} tool={tool} />;
      }
      const linked = message.toolCalls?.flatMap(call => {
        const tool = tools.get(`${message.turnId}\0${call.id}`); if (!tool || shown.has(tool.id)) return [];
        shown.add(tool.id); return [tool];
      }) ?? [];
      return <article className={`external-agents-panel__message external-agents-panel__message--${message.role}`} key={message.id}>
        {message.role === "system" ? <details><summary>Session instructions</summary><pre>{message.content}</pre></details> : <>
          <small>{message.role === "user" ? "You" : message.role === "assistant" ? "Agent" : "Tool result"}</small><div>{message.content}</div></>}
        {linked.map(tool => <ExternalTool key={tool.id} brainId={brainId} tool={tool} />)}
      </article>;
    })}
    {history.tools.filter(tool => !shown.has(tool.id)).map(tool => <ExternalTool key={tool.id} brainId={brainId} tool={tool} />)}
    {live ? <article className="external-agents-panel__message" aria-live="polite"><small>{streaming ? "Live output" : "Uncommitted output"}</small><div>{live}</div></article> : null}
  </>;
}

/** Independent configured models only. Opening/closing performs metadata reads,
 * never native brain creation, provider setup or automatic cancellation. */
export function ExternalAgentsPanel({ brainId, api = currentApi(), onClose, onConfigureModels }: ExternalAgentsPanelProps) {
  const id = useId(), scope = useRef<Scope | undefined>(undefined);
  const [agents, setAgents] = useState<ExternalAgentSummary[]>([]), [selected, setSelected] = useState("");
  const [history, setHistory] = useState<ExternalAgentHistory>(), [live, setLive] = useState("");
  const [objective, setObjective] = useState(""), [channel, setChannel] = useState<ExternalAdviceChannel>("assistant");
  const [contextPolicy, setContextPolicy] = useState<AgentSharingChoice>("none");
  const [drafts, setDrafts] = useState<Record<string, string>>({}), [pending, setPending] = useState<string[]>([]);
  const [loading, setLoading] = useState(Boolean(api)), [historyLoading, setHistoryLoading] = useState(false), [error, setError] = useState("");
  const objectiveRef = useRef(""), draftsRef = useRef<Record<string, string>>({});
  const historyViewport = useRef<HTMLDivElement | null>(null), following = useRef(true);
  useEffect(() => {
    const viewport = historyViewport.current;
    if (viewport && following.current) viewport.scrollTop = viewport.scrollHeight;
  }, [selected, history?.messages.length, history?.tools.length, live]);
  const alive = (owner: Scope): boolean => scope.current === owner && !owner.closed;
  const publish = (owner: Scope): void => {
    if (!alive(owner)) return;
    setAgents([...owner.agents.values()]); setPending([...owner.pending]);
    setSelected(owner.selected); setHistory(owner.history.get(owner.selected)); setLive(owner.live.get(owner.selected) ?? "");
  };
  const adopt = (owner: Scope, agent: ExternalAgentSummary): void => {
    if (!owned(agent, owner.brainId)) return;
    const previous = owner.agents.get(agent.id);
    if (previous && previous.revision > agent.revision) return;
    if (previous && !active(previous.state) && active(agent.state)) owner.live.delete(agent.id);
    owner.agents.set(agent.id, agent);
    if (!owner.selected) owner.selected = agent.id;
  };
  const readHistory = async (owner: Scope, agentId: string): Promise<void> => {
    if (!owner.api) return;
    const version = (owner.reads.get(agentId) ?? 0) + 1; owner.reads.set(agentId, version);
    if (alive(owner) && owner.selected === agentId) setHistoryLoading(true);
    try {
      const value = await owner.api.history(owner.brainId, agentId);
      if (!alive(owner) || owner.reads.get(agentId) !== version) return;
      if (!owned(value, owner.brainId) || value.id !== agentId || value.format !== "omni-external-agent-session" || value.version !== 1) throw new Error("Agent history belongs to another session.");
      adopt(owner, value); owner.history.set(agentId, mergeExternalAgentHistory(owner.history.get(agentId), value)); owner.loaded.add(agentId); publish(owner);
    } catch (failure) { if (alive(owner) && owner.selected === agentId && owner.reads.get(agentId) === version) setError(conciseUiMessage(failure, "Agent history could not load.")); }
    finally { if (alive(owner) && owner.selected === agentId && owner.reads.get(agentId) === version) setHistoryLoading(false); }
  };
  useEffect(() => {
    const owner: Scope = { brainId, api, closed: false, agents: new Map(), history: new Map(), loaded: new Set(), reads: new Map(), pending: new Set(), live: new Map(), selected: "", intents: new Map() };
    scope.current = owner; following.current = true; setAgents([]); setSelected(""); setHistory(undefined); setLive(""); setPending([]); setError(""); setLoading(Boolean(api)); setHistoryLoading(false);
    objectiveRef.current = ""; draftsRef.current = {}; setObjective(""); setDrafts({}); setChannel("assistant"); setContextPolicy("none");
    const receive = (event: ExternalAgentEvent): void => {
      if (!alive(owner) || event.brainId !== brainId || !owned(event.agent, brainId)) return;
      const previous = owner.agents.get(event.agent.id);
      if (previous && previous.revision > event.agent.revision) return;
      adopt(owner, event.agent);
      if (event.message || event.tool) {
        const existing = owner.history.get(event.agent.id);
        const base: ExternalAgentHistory = { ...event.agent, format: "omni-external-agent-session", version: 1, messages: event.message ? [event.message] : [], tools: event.tool ? [event.tool] : [], requests: [] };
        owner.history.set(event.agent.id, { ...(existing ?? base), ...event.agent,
          messages: appendItems(existing?.messages ?? [], event.message ? [event.message] : []),
          tools: appendItems(existing?.tools ?? [], event.tool ? [event.tool] : []), requests: existing?.requests ?? [] });
        if (event.message?.role === "assistant") owner.live.delete(event.agent.id);
      }
      if (event.delta && event.message?.role !== "assistant") owner.live.set(event.agent.id, (owner.live.get(event.agent.id) ?? "") + event.delta);
      if (owner.selected === event.agent.id && !owner.loaded.has(event.agent.id) && !owner.reads.has(event.agent.id)) void readHistory(owner, event.agent.id);
      else if (owner.selected === event.agent.id && previous && previous.state !== event.agent.state && !active(event.agent.state)) void readHistory(owner, event.agent.id);
      if (event.delta && !event.message && !event.tool) owner.timer ??= setTimeout(() => { owner.timer = undefined; publish(owner); }, 40);
      else publish(owner);
    };
    const unsubscribe = api?.onEvent?.(receive);
    if (api) void api.list(brainId).then(values => {
      if (!alive(owner)) return; for (const agent of values) adopt(owner, agent); publish(owner); setLoading(false);
      if (owner.selected) void readHistory(owner, owner.selected);
    }).catch(failure => { if (alive(owner)) { setLoading(false); setError(conciseUiMessage(failure, "External agents could not load.")); } });
    return () => { owner.closed = true; unsubscribe?.(); if (owner.timer) clearTimeout(owner.timer); if (scope.current === owner) scope.current = undefined; };
  }, [api, brainId]);

  const run = async (key: string, operation: (owner: Scope) => Promise<ExternalAgentSummary>, after?: (owner: Scope, agent: ExternalAgentSummary) => void): Promise<void> => {
    const owner = scope.current;
    if (!owner || owner.api !== api || owner.brainId !== brainId || !owner.api || owner.pending.has(key)) return;
    owner.pending.add(key); setError(""); publish(owner);
    try {
      const result = await operation(owner); if (!alive(owner)) return;
      if (!owned(result, brainId)) throw new Error("Agent result belongs to another instance.");
      adopt(owner, result); after?.(owner, result); publish(owner);
      if (owner.selected === result.id) void readHistory(owner, result.id);
    } catch (failure) { if (alive(owner) && (key === "start" || key.startsWith(`${owner.selected}:`))) setError(conciseUiMessage(failure, "The external agent request was not confirmed. Inspect its saved state before retrying.")); }
    finally { owner.pending.delete(key); publish(owner); }
  };
  const start = (): void => {
    const owner = scope.current, submitted = objectiveRef.current, text = submitted.trim(); if (!owner || owner.brainId !== brainId || owner.api !== api || !text) return;
    const identity = `${channel}\0${contextPolicy}\0${text}`, existing = owner.intents.get("start");
    const intent = existing?.text === identity ? existing : { text: identity, requestId: globalThis.crypto.randomUUID() }; owner.intents.set("start", intent);
    void run("start", current => current.api!.start(brainId, { objective: text, requestId: intent.requestId, connection: { channel },
      ...(contextPolicy !== "none" ? { contextPolicy } : {}) }), (current, result) => {
      current.selected = result.id; current.intents.delete("start"); setContextPolicy("none"); if (objectiveRef.current === submitted) { objectiveRef.current = ""; setObjective(""); }
    });
  };
  const submit = (): void => {
    const owner = scope.current, agent = owner?.agents.get(owner.selected), submitted = draftsRef.current[owner?.selected ?? ""] ?? "", text = submitted.trim();
    if (!owner || owner.brainId !== brainId || owner.api !== api || !agent || !text) return;
    const action = active(agent.state) ? "steer" : "send", key = `${agent.id}:${action}`, old = owner.intents.get(key);
    const intent = old?.text === text ? old : { text, requestId: globalThis.crypto.randomUUID() }; owner.intents.set(key, intent);
    void run(key, current => current.api![action](brainId, agent.id, { requestId: intent.requestId, text }), current => {
      current.intents.delete(key);
      if (draftsRef.current[agent.id] === submitted) { draftsRef.current = { ...draftsRef.current, [agent.id]: "" }; setDrafts(draftsRef.current); }
    });
  };
  const agent = agents.find(value => value.id === selected), selectedActive = Boolean(agent && active(agent.state));
  const approval = agent?.pendingApproval, token = approval?.result.approvalToken;
  const validApproval = Boolean(agent && approval && token && approval.invocation.brainId === brainId && approval.result.state === "approval-required" &&
    approval.result.toolId === approval.invocation.toolId && approval.result.action === approval.invocation.action);
  return <section className="external-agents-panel" aria-label="External agents">
    <header><div><strong>External agents</strong><small>Separate models · messages-only results</small></div>
      {onClose ? <button type="button" className="button button--ghost" aria-label="Close external agents" onClick={onClose}><Icon name="close" size={15} /></button> : null}</header>
    <form onSubmit={event => { event.preventDefault(); start(); }} className="external-agents-panel__launch">
      <div className="external-agents-panel__row"><label htmlFor={`${id}-connection`}>Connection<select id={`${id}-connection`} value={channel} disabled={!api}
        onChange={event => { if (scope.current?.brainId === brainId && scope.current.api === api) setChannel(event.target.value as ExternalAdviceChannel); }}><option value="assistant">Assistant</option><option value="reviewer">Reviewer</option></select></label>
      <AgentParentContextChoice value={contextPolicy} onChange={setContextPolicy} disabled={!api || pending.includes("start")} />
        {onConfigureModels ? <button type="button" className="button button--ghost" onClick={onConfigureModels}>Configure models</button> : null}</div>
      <label htmlFor={`${id}-objective`}>Task<textarea id={`${id}-objective`} rows={2} value={objective} disabled={!api}
        onChange={event => { if (scope.current?.brainId === brainId && scope.current.api === api) { objectiveRef.current = event.target.value; setObjective(event.target.value); } }} placeholder="Give an independent agent a task…" /></label>
      <button type="submit" className="button button--primary" disabled={!api || !objective.trim() || pending.includes("start")}>{pending.includes("start") ? "Starting…" : "Start agent"}</button>
    </form>
    {!api ? <p role="status">External agents are unavailable in this connection.</p> : null}
    {loading ? <p role="status">Reading external agents…</p> : null}
    {error ? <p role="alert" className="external-agents-panel__error">{error}</p> : null}
    <div className="external-agents-panel__list" role="group" aria-label="Agent sessions">{agents.map(value => <button type="button" key={value.id}
      className={`external-agents-panel__card${selected === value.id ? " is-selected" : ""}`} aria-pressed={selected === value.id}
      onClick={() => { const owner = scope.current; if (!owner || owner.brainId !== brainId || owner.api !== api || !owner.agents.has(value.id)) return; owner.selected = value.id; following.current = true; setError(""); publish(owner); void readHistory(owner, value.id); }}>
      <strong>{connectionLabel(value)}</strong><span>{stateLabel(value.state)}</span><small>{value.objective}</small>
    </button>)}</div>
    {!loading && api && !agents.length ? <p>No external agents yet.</p> : null}
    {agent ? <section className="external-agents-panel__session" aria-label="Selected external agent">
      <div className="external-agents-panel__row"><strong>{connectionLabel(agent)}</strong><span>{stateLabel(agent.state)}</span>
        {!["complete", "cancelled"].includes(agent.state) ? <button type="button" className="button button--ghost" disabled={pending.includes(`${agent.id}:cancel`)}
          onClick={() => void run(`${agent.id}:cancel`, current => current.api!.cancel(brainId, agent.id))}>{pending.includes(`${agent.id}:cancel`) ? "Cancelling…" : "Cancel agent"}</button> : null}
        {!selectedActive ? <button type="button" className="button button--ghost" disabled={pending.includes(`${agent.id}:continue`)} onClick={() => {
          const owner = scope.current; if (!owner || owner.brainId !== brainId || owner.api !== api) return; const key = `${agent.id}:continue`, old = owner.intents.get(key);
          const intent = old ?? { text: "continue", requestId: globalThis.crypto.randomUUID() }; owner.intents.set(key, intent);
          void run(key, current => current.api!.continue(brainId, agent.id, { requestId: intent.requestId }), current => { current.intents.delete(key); });
        }}>Continue</button> : null}</div>
      {agent.error ? <p role="status" className="external-agents-panel__error">{agent.error}</p> : null}
      {historyLoading ? <p role="status">Reading saved messages…</p> : null}
      <div ref={historyViewport} className="external-agents-panel__history" aria-label="Agent messages"
        onScroll={event => { const viewport = event.currentTarget; following.current = viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight < 32; }}>
        {history ? <History brainId={brainId} history={history} live={live} streaming={selectedActive} /> : live ? <article className="external-agents-panel__message" aria-live="polite"><small>{selectedActive ? "Live output" : "Uncommitted output"}</small><div>{live}</div></article> : null}</div>
      {validApproval && approval && token ? <section className="external-agents-panel__approval" aria-label="Pending agent tool approval">
        <strong>{approval.invocation.toolId} · {approval.invocation.action}</strong><ApprovalArguments value={approval.invocation.arguments} />
        <button type="button" className="button button--primary" disabled={pending.includes(`${agent.id}:approve`)} onClick={() => {
          const owner = scope.current; if (!owner || owner.brainId !== brainId || owner.api !== api) return;
          const current = owner.agents.get(agent.id)?.pendingApproval;
          if (current?.result.approvalToken !== token) { setError("The approval changed. Review the current request."); return; }
          void run(`${agent.id}:approve`, owner => owner.api!.approve(brainId, agent.id, token));
        }}>Approve exact action</button>
      </section> : null}
      <form onSubmit={event => { event.preventDefault(); submit(); }}><label htmlFor={`${id}-message`}>{selectedActive ? "Steer agent" : "Message agent"}
        <textarea id={`${id}-message`} rows={3} value={drafts[agent.id] ?? ""} onChange={event => {
          if (scope.current?.brainId !== brainId || scope.current.api !== api || scope.current.selected !== agent.id) return;
          draftsRef.current = { ...draftsRef.current, [agent.id]: event.target.value }; setDrafts(draftsRef.current);
        }} /></label>
        <button type="submit" className="button button--primary" disabled={!(drafts[agent.id] ?? "").trim() || pending.includes(`${agent.id}:${selectedActive ? "steer" : "send"}`)}>{selectedActive ? "Steer" : "Send"}</button>
      </form>
    </section> : null}
  </section>;
}
