import { useEffect, useId, useRef, useState } from "react";
import type { NativeAgentCoordinatorEvent, NativeAgentJob, NativeAgentSummary, NativeAgentsApi } from "../../shared/nativeAgents";
import { architectureChoiceLabel, isArchitectureChoice } from "../../shared/brainArchitecture";
import { conciseUiMessage } from "./uiPresentation";
import "./nativeAgents.css";

export interface NativeAgentsPanelProps {
  brainId: string;
  api?: NativeAgentsApi;
  onOpenBrain?(brainId: string): void;
}
const currentApi = (): NativeAgentsApi | undefined => typeof window === "undefined" ? undefined
  : (window as Window & { omni?: { agentForks?: { native?: NativeAgentsApi } } }).omni?.agentForks?.native;
const cancellable = (job: NativeAgentJob): boolean => ["queued", "sending", "previewing"].includes(job.state);
const pendingMerge = (job: NativeAgentJob): boolean => job.kind === "merge" && ["queued", "previewing", "applying", "interrupted"].includes(job.state);
const ownChild = (child: NativeAgentSummary, parentId: string): boolean => child.parentId === parentId && child.id !== parentId && child.kind === "native" &&
  typeof child.id === "string" && typeof child.name === "string" && typeof child.rootId === "string" &&
  isArchitectureChoice(child.architecture) && ["running", "idle", "unknown"].includes(child.state);
const ownJob = (job: NativeAgentJob, parentId: string): boolean => job.parentId === parentId && job.childId !== parentId &&
  typeof job.id === "string" && typeof job.childId === "string" && typeof job.requestId === "string" && typeof job.updatedAt === "string" &&
  (job.kind === "message" ? typeof job.text === "string" && ["queued", "sending", "complete", "failed", "interrupted", "cancelled"].includes(job.state)
    : job.kind === "merge" && job.sourceRetained === true && job.mergePolicy === "existing-reviewed-native-overlay" &&
      ["queued", "previewing", "applying", "applied", "failed", "interrupted", "cancelled"].includes(job.state));

/** A queued request is not a completed reply or an applied weight merge. */
export function nativeAgentJobLabel(job: NativeAgentJob): string {
  if (job.kind === "message") {
    if (job.state === "queued") return "Message queued · waiting for the fork to be idle";
    if (job.state === "sending") return "Sending message";
    if (job.state === "complete") return job.reply?.childId === job.childId && job.reply.turnId === job.id ? "Reply complete" : "Reply not confirmed";
    if (job.state === "failed") return "Message not sent";
    if (job.state === "cancelled") return "Message cancelled";
    return "Message outcome unconfirmed";
  }
  if (job.state === "queued") return "Merge queued · waiting for both brains to be idle";
  if (job.state === "previewing") return "Checking merge";
  if (job.state === "applying") return "Applying merge…";
  if (job.state === "applied") return job.result?.brainId === job.parentId && typeof job.result.updatedAt === "string" ? "Merge applied" : "Merge not confirmed";
  if (job.state === "failed") return "Merge not applied";
  if (job.state === "cancelled") return "Merge not applied · cancelled";
  return "Merge outcome unconfirmed";
}
interface Scope {
  brainId: string; api?: NativeAgentsApi; closed: boolean; selected: string;
  children: Map<string, NativeAgentSummary>; jobs: Map<string, NativeAgentJob>;
  observed: Map<string, number>; sequence: number; pending: Set<string>;
  intents: Map<string, { text: string; requestId: string }>;
  refresh?: Promise<void>; timer?: ReturnType<typeof setTimeout>;
}

/** Metadata and durable coordination only. The panel never creates/loads a brain,
 * steers a busy child, or treats closing this view as cancelling its work. */
export function NativeAgentsPanel({ brainId, api = currentApi(), onOpenBrain }: NativeAgentsPanelProps) {
  const id = useId(), scope = useRef<Scope | undefined>(undefined);
  const [children, setChildren] = useState<NativeAgentSummary[]>([]), [jobs, setJobs] = useState<NativeAgentJob[]>([]);
  const [selected, setSelected] = useState(""), [drafts, setDrafts] = useState<Record<string, string>>({});
  const draftsRef = useRef<Record<string, string>>({});
  const [pending, setPending] = useState<string[]>([]), [loading, setLoading] = useState(Boolean(api)), [error, setError] = useState("");
  const alive = (owner: Scope): boolean => scope.current === owner && !owner.closed;
  const current = (): Scope | undefined => {
    const owner = scope.current; return owner && alive(owner) && owner.brainId === brainId && owner.api === api ? owner : undefined;
  };
  const publish = (owner: Scope): void => {
    if (!alive(owner)) return;
    setChildren([...owner.children.values()]); setJobs([...owner.jobs.values()]); setSelected(owner.selected); setPending([...owner.pending]);
  };
  const adoptJob = (owner: Scope, job: NativeAgentJob, since?: number): boolean => {
    if (!ownJob(job, owner.brainId) || since !== undefined && (owner.observed.get(job.id) ?? 0) > since) return false;
    const previous = owner.jobs.get(job.id);
    if (previous && Date.parse(previous.updatedAt) > Date.parse(job.updatedAt)) return false;
    owner.jobs.set(job.id, job); owner.observed.set(job.id, ++owner.sequence); return true;
  };
  const refresh = (owner: Scope): Promise<void> => {
    if (!owner.api || !alive(owner)) return Promise.resolve();
    if (owner.refresh) return owner.refresh;
    const since = owner.sequence;
    owner.refresh = Promise.all([owner.api.list(owner.brainId), owner.api.jobs(owner.brainId)]).then(([items, operations]) => {
      if (!alive(owner)) return;
      owner.children = new Map(items.filter(child => ownChild(child, owner.brainId)).map(child => [child.id, child]));
      for (const job of operations) adoptJob(owner, job, since);
      if (!owner.children.has(owner.selected)) owner.selected = owner.children.keys().next().value ?? "";
      publish(owner);
    }).catch(failure => { if (alive(owner)) setError(conciseUiMessage(failure, "Self-fork status could not load.")); })
      .finally(() => { owner.refresh = undefined; if (alive(owner)) setLoading(false); });
    return owner.refresh;
  };
  useEffect(() => {
    const owner: Scope = { brainId, api, closed: false, selected: "", children: new Map(), jobs: new Map(), observed: new Map(), sequence: 0, pending: new Set(), intents: new Map() };
    scope.current = owner; draftsRef.current = {}; setChildren([]); setJobs([]); setSelected(""); setDrafts({}); setPending([]); setLoading(Boolean(api)); setError("");
    const receive = (event: NativeAgentCoordinatorEvent): void => {
      if (!alive(owner) || event.parentId !== brainId) return;
      if (event.job && adoptJob(owner, event.job)) publish(owner);
      if (event.error) setError(event.error);
    };
    const unsubscribe = api?.onEvent?.(receive);
    const poll = async (): Promise<void> => {
      await refresh(owner);
      if (alive(owner) && api) owner.timer = setTimeout(() => void poll(), 5000);
    };
    if (api) void poll();
    return () => { owner.closed = true; unsubscribe?.(); if (owner.timer) clearTimeout(owner.timer); if (scope.current === owner) scope.current = undefined; };
  }, [brainId, api]);

  const run = async (key: string, childId: string, operation: (api: NativeAgentsApi) => Promise<NativeAgentJob>, after?: () => void,
    expected?: { kind?: NativeAgentJob["kind"]; requestId?: string; id?: string }): Promise<void> => {
    const owner = current();
    if (!owner?.api || !owner.children.has(childId) || owner.pending.has(key)) return;
    const since = owner.sequence; owner.pending.add(key); setError(""); publish(owner);
    try {
      const result = await operation(owner.api); if (!alive(owner)) return;
      if (!ownJob(result, brainId) || result.childId !== childId) throw new Error("The self-fork receipt belongs to another parent or child.");
      if (expected && (expected.kind !== undefined && result.kind !== expected.kind || expected.requestId !== undefined && result.requestId !== expected.requestId || expected.id !== undefined && result.id !== expected.id))
        throw new Error("The self-fork receipt belongs to another request.");
      adoptJob(owner, result, since); after?.(); publish(owner);
    } catch (failure) {
      if (alive(owner)) setError(conciseUiMessage(failure, "The request was not confirmed. Review its saved status before retrying."));
    } finally { owner.pending.delete(key); publish(owner); }
  };
  const send = (): void => {
    const owner = current(), childId = owner?.selected, submitted = draftsRef.current[childId ?? ""] ?? "", text = submitted.trim();
    if (!owner || !childId || !owner.children.has(childId) || !text) return;
    const key = `${childId}:message`, old = owner.intents.get(key), intent = old?.text === text ? old : { text, requestId: globalThis.crypto.randomUUID() };
    owner.intents.set(key, intent);
    void run(key, childId, service => service.message(brainId, childId, { text, requestId: intent.requestId }), () => {
      owner.intents.delete(key);
      if (draftsRef.current[childId] === submitted) { draftsRef.current = { ...draftsRef.current, [childId]: "" }; setDrafts(draftsRef.current); }
    }, { kind: "message", requestId: intent.requestId });
  };
  const requestMerge = (childId: string): void => {
    const owner = current(); if (!owner || !owner.children.has(childId) || [...owner.jobs.values()].some(job => job.childId === childId && pendingMerge(job))) return;
    const key = `${childId}:merge`, old = owner.intents.get(key), intent = old ?? { text: "merge", requestId: globalThis.crypto.randomUUID() }; owner.intents.set(key, intent);
    void run(key, childId, service => service.queueMerge(brainId, childId, { requestId: intent.requestId }), () => { owner.intents.delete(key); }, { kind: "merge", requestId: intent.requestId });
  };
  const visible = Boolean(current()), visibleChildren = visible ? children : [];
  const child = visibleChildren.find(value => value.id === selected), childJobs = visible ? jobs.filter(job => job.childId === selected) : [];
  return <section className="native-agents-panel" aria-label="Self-fork agents">
    <header><div><strong>Self-forks</strong><small>Native branches of this brain</small></div>
      {api ? <button type="button" className="button button--ghost" onClick={() => { const owner = current(); if (owner) void refresh(owner); }}>Refresh</button> : null}</header>
    {!api ? <p role="status">Self-fork controls are unavailable in this connection.</p> : null}
    {loading ? <p role="status">Reading self-forks…</p> : null}
    {visible && error ? <p className="native-agents-panel__error" role="alert">{error}</p> : null}
    {!loading && api && !visibleChildren.length ? <p>Ask this brain to start a self-fork task.</p> : null}
    <div className="native-agents-panel__list" role="group" aria-label="Self-fork sessions">{visibleChildren.map(value => <button type="button" key={value.id}
      className={`native-agents-panel__card${value.id === selected ? " is-selected" : ""}`} aria-pressed={value.id === selected} onClick={() => {
        const owner = current(); if (!owner || !owner.children.has(value.id)) return; owner.selected = value.id; setError(""); publish(owner);
      }}><strong>{value.name}</strong><span>{value.state === "unknown" ? "State unavailable" : value.state === "running" ? "Running" : "Idle"}</span>
      <small>{architectureChoiceLabel(value.architecture)} · self-fork</small></button>)}</div>
    {child ? <section className="native-agents-panel__session" aria-label="Selected self-fork">
      <div className="native-agents-panel__row"><strong>{child.name}</strong>
        {onOpenBrain ? <button type="button" className="button button--ghost" onClick={() => { const owner = current(); if (owner?.children.has(child.id)) onOpenBrain(child.id); }}>Open fork</button> : null}
        <button type="button" className="button button--ghost" disabled={pending.includes(`${child.id}:merge`) || childJobs.some(pendingMerge)} onClick={() => requestMerge(child.id)}>Request merge</button></div>
      <small>Messages wait until this fork is idle. Merges wait until both brains are idle; the fork is retained.</small>
      <div className="native-agents-panel__jobs" aria-label="Self-fork requests">{childJobs.map(job => <article className="native-agents-panel__job" key={job.id}>
        <div className="native-agents-panel__row"><strong>{nativeAgentJobLabel(job)}</strong>
          {cancellable(job) ? <button type="button" className="button button--ghost" disabled={pending.includes(`${job.id}:cancel`) || Boolean(job.cancellationRequested)} onClick={() => {
            const owner = current(), latest = owner?.jobs.get(job.id); if (!owner || !latest || !cancellable(latest)) return;
            void run(`${job.id}:cancel`, job.childId, service => service.cancel(brainId, job.id), undefined, { id: job.id });
          }}>{job.cancellationRequested ? "Cancellation requested" : "Cancel request"}</button> : null}</div>
        {job.kind === "message" ? <><small>You</small><div>{job.text}</div>
          {job.state === "complete" && job.reply?.childId === job.childId && job.reply.turnId === job.id ? <><small>Fork reply</small><div>{job.reply.text}</div></> : null}</> : null}
        {job.detail ? <p>{job.detail}</p> : null}{job.error ? <p className="native-agents-panel__error">{job.error}</p> : null}
      </article>)}</div>
      <form onSubmit={event => { event.preventDefault(); send(); }}><label htmlFor={`${id}-message`}>Message fork<textarea id={`${id}-message`} rows={3}
        value={drafts[child.id] ?? ""} onChange={event => { const owner = current(); if (owner?.selected !== child.id || !owner.children.has(child.id)) return;
          draftsRef.current = { ...draftsRef.current, [child.id]: event.target.value }; setDrafts(draftsRef.current); }} /></label>
        <button type="submit" className="button button--primary" disabled={!(drafts[child.id] ?? "").trim() || pending.includes(`${child.id}:message`)}>{pending.includes(`${child.id}:message`) ? "Queuing…" : "Queue message"}</button></form>
    </section> : null}
  </section>;
}
