/** Foreign-session metadata and synthetic IPC only; no model/provider/brain. */
import React, { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ExternalAgentsPanel, mergeExternalAgentHistory, type ExternalAgentsPanelProps } from "../src/renderer/src/ExternalAgentsPanel";
import type { ExternalAgentApi, ExternalAgentEvent, ExternalAgentHistory, ExternalAgentMessage, ExternalAgentSummary } from "../src/shared/externalAgents";

const bridge = vi.hoisted(() => ({ current: undefined as undefined | Harness }));
vi.mock("react", async original => {
  const actual = await original<typeof import("react")>();
  return { ...actual, useState: (initial: unknown) => bridge.current ? bridge.current.state(initial) : actual.useState(initial),
    useRef: (initial: unknown) => bridge.current ? bridge.current.ref(initial) : actual.useRef(initial),
    useEffect: (effect: () => void | (() => void), deps?: readonly unknown[]) => bridge.current ? bridge.current.effect(effect, deps) : actual.useEffect(effect, deps),
    useId: () => bridge.current ? bridge.current.ref("external-agents-test").current as string : actual.useId() };
});
class Harness {
  private cursor = 0;
  private values = new Map<number, unknown>();
  private effects = new Map<number, { deps?: readonly unknown[]; cleanup?: void | (() => void) }>();
  private queued: Array<() => void> = [];
  state(initial: unknown): [unknown, (value: unknown) => void] {
    const index = this.cursor++; if (!this.values.has(index)) this.values.set(index, typeof initial === "function" ? (initial as () => unknown)() : initial);
    return [this.values.get(index), value => this.values.set(index, typeof value === "function" ? (value as (before: unknown) => unknown)(this.values.get(index)) : value)];
  }
  ref(initial: unknown) { const index = this.cursor++; if (!this.values.has(index)) this.values.set(index, { current: initial }); return this.values.get(index) as { current: unknown }; }
  effect(effect: () => void | (() => void), deps?: readonly unknown[]) {
    const index = this.cursor++, before = this.effects.get(index);
    if (before?.deps && deps && deps.length === before.deps.length && deps.every((value, i) => Object.is(value, before.deps![i]))) return;
    this.queued.push(() => { if (typeof before?.cleanup === "function") before.cleanup(); this.effects.set(index, { deps, cleanup: effect() }); });
  }
  render(props: ExternalAgentsPanelProps): ReactNode {
    this.cursor = 0; bridge.current = this; let tree;
    try { tree = ExternalAgentsPanel(props); } finally { bridge.current = undefined; }
    const queued = this.queued; this.queued = []; for (const run of queued) run(); return tree;
  }
  unmount() { for (const effect of this.effects.values()) if (typeof effect.cleanup === "function") effect.cleanup(); this.effects.clear(); }
}
type Props = Record<string, unknown>;
function nodes(node: ReactNode): ReactElement<Props>[] {
  if (Array.isArray(node)) return node.flatMap(nodes); if (!isValidElement(node)) return [];
  return [node as ReactElement<Props>, ...nodes((node.props as { children?: ReactNode }).children)];
}
const text = (node: ReactNode): string => typeof node === "string" || typeof node === "number" ? String(node) : Array.isArray(node) ? node.map(text).join("") : isValidElement(node) ? text((node.props as { children?: ReactNode }).children) : "";
function element(tree: ReactNode, type: string, test: (props: Props) => boolean = () => true) {
  const value = nodes(tree).find(node => node.type === type && test(node.props)); expect(value).toBeDefined(); return value!;
}
const button = (tree: ReactNode, label: string) => element(tree, "button", props => text(props.children as ReactNode) === label);
const click = (node: ReactElement<Props>) => (node.props.onClick as () => void)();
const input = (tree: ReactNode, suffix: string, value: string) => (element(tree, "textarea", props => String(props.id).endsWith(suffix)).props.onChange as (event: { target: { value: string } }) => void)({ target: { value } });
const submit = (form: ReactElement<Props>) => (form.props.onSubmit as (event: { preventDefault(): void }) => void)({ preventDefault: vi.fn() });
const flush = async () => { for (let i = 0; i < 12; i++) await Promise.resolve(); };
const at = "2030-01-02T03:04:05Z";
const agent = (changes: Partial<ExternalAgentSummary> = {}): ExternalAgentSummary => ({ id: "agent-one", brainId: "brain-one", objective: "Review this task", state: "complete",
  selection: { channel: "assistant" }, connection: { channel: "assistant", provider: "openai", model: "configured-model", kind: "api", localResidentBytes: 0 },
  createdAt: at, updatedAt: at, revision: 1, turns: 1, lastText: "Stored response", kind: "external", mergePolicy: "messages-only", automaticLearning: false, ...changes });
const message = (id: string, content: string, role: ExternalAgentMessage["role"] = "assistant"): ExternalAgentMessage => ({ id, content, role, turnId: "turn-one", createdAt: at });
const history = (summary = agent(), messages = [message("request", "Review this task", "user"), message("reply", "Stored response")]): ExternalAgentHistory =>
  ({ ...summary, format: "omni-external-agent-session", version: 1, messages, tools: [], requests: [] });
function fixture(initial: ExternalAgentSummary[] = [agent()]) {
  const values = new Map(initial.map(item => [item.id, item])), listeners = new Set<(event: ExternalAgentEvent) => void>();
  const api = {
    start: vi.fn<ExternalAgentApi["start"]>(async () => agent({ id: "new-agent", state: "queued" })),
    send: vi.fn<ExternalAgentApi["send"]>(async (_brain, id) => values.get(id)!), steer: vi.fn<ExternalAgentApi["steer"]>(async (_brain, id) => values.get(id)!),
    continue: vi.fn<ExternalAgentApi["continue"]>(async (_brain, id) => values.get(id)!), approve: vi.fn<ExternalAgentApi["approve"]>(async (_brain, id) => values.get(id)!),
    cancel: vi.fn<ExternalAgentApi["cancel"]>(async (_brain, id) => agent({ ...values.get(id)!, state: "cancelled", revision: 20 })),
    list: vi.fn<ExternalAgentApi["list"]>(async () => [...values.values()]),
    history: vi.fn<ExternalAgentApi["history"]>(async (_brain, id) => history(values.get(id) ?? agent({ id }))),
    onEvent: (listener: (event: ExternalAgentEvent) => void) => { listeners.add(listener); return () => { listeners.delete(listener); }; }
  };
  return { api, listeners, emit(event: ExternalAgentEvent) { values.set(event.agent.id, event.agent); for (const listener of listeners) listener(event); } };
}
afterEach(() => { vi.useRealTimers(); });

describe("independent external agent panel", () => {
  it("renders the existing-style controls without starting, loading, forking or contacting a model on open", () => {
    const f = fixture(), html = renderToStaticMarkup(<ExternalAgentsPanel brainId="brain-one" api={f.api} onClose={() => {}} onConfigureModels={() => {}} />);
    for (const label of ["External agents", "messages-only", "Assistant", "Reviewer", "Configure models", "Start agent"]) expect(html).toContain(label);
    expect(f.api.start).not.toHaveBeenCalled(); expect(f.api.list).not.toHaveBeenCalled();
    expect(html).not.toMatch(/API key|password|Merge brain|Fork brain/);
    expect(renderToStaticMarkup(<ExternalAgentsPanel brainId="brain-one" />)).toContain("unavailable in this connection");
  });

  it("preserves message and new-task drafts during streamed and durable events", async () => {
    vi.useFakeTimers(); const f = fixture([agent({ state: "running" })]), h = new Harness(), props = { brainId: "brain-one", api: f.api };
    h.render(props); await flush(); let tree = h.render(props);
    input(tree, "-message", "Steer later"); input(tree, "-objective", "A second task");
    f.emit({ brainId: "brain-one", agent: agent({ state: "running" }), delta: "Live words" }); await vi.advanceTimersByTimeAsync(40);
    f.emit({ brainId: "brain-one", agent: agent({ state: "running", revision: 2 }), message: message("next", "A new durable response") });
    tree = h.render(props);
    expect(element(tree, "textarea", value => String(value.id).endsWith("-message")).props.value).toBe("Steer later");
    expect(element(tree, "textarea", value => String(value.id).endsWith("-objective")).props.value).toBe("A second task");
    const html = renderToStaticMarkup(<>{tree}</>); expect(html).toContain("A new durable response"); expect(html).not.toContain("Live words");
    h.unmount(); expect(f.listeners.size).toBe(0); expect(f.api.cancel).not.toHaveBeenCalled();
  });

  it("merges a history read outrun by an event without losing older messages or accepting other owners", async () => {
    const f = fixture(), h = new Harness(), props = { brainId: "brain-one", api: f.api }; let finish!: (value: ExternalAgentHistory) => void;
    f.api.history.mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
    h.render(props); await flush();
    f.emit({ brainId: "brain-one", agent: agent({ revision: 2 }), message: message("new", "New response") });
    f.emit({ brainId: "brain-two", agent: agent({ brainId: "brain-two", revision: 999 }), message: message("foreign", "PRIVATE OTHER OWNER") });
    finish(history(agent(), [message("old", "Earlier question", "user")])); await flush();
    const html = renderToStaticMarkup(<>{h.render(props)}</>);
    expect(html.indexOf("Earlier question")).toBeLessThan(html.indexOf("New response")); expect(html).not.toContain("PRIVATE OTHER OWNER"); h.unmount();
  });

  it("starts the chosen configured channel only on request and keeps fresh typing on acknowledgement", async () => {
    const f = fixture([]), h = new Harness(), props = { brainId: "brain-one", api: f.api }; let finish!: (value: ExternalAgentSummary) => void;
    f.api.start.mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
    h.render(props); await flush(); let tree = h.render(props);
    input(tree, "-objective", "First task");
    (element(tree, "select").props.onChange as (event: { target: { value: string } }) => void)({ target: { value: "reviewer" } });
    tree = h.render(props); submit(element(tree, "form"));
    expect(f.api.start).toHaveBeenCalledExactlyOnceWith("brain-one", { objective: "First task", requestId: expect.any(String), connection: { channel: "reviewer" } });
    input(tree, "-objective", "New text while starting");
    f.emit({ brainId: "brain-one", agent: agent({ id: "new-agent", state: "queued" }) }); await flush(); tree = h.render(props);
    expect(button(tree, "Cancel agent").props.disabled).toBe(false);
    finish(agent({ id: "new-agent", state: "queued" })); await flush(); tree = h.render(props);
    expect(element(tree, "textarea", value => String(value.id).endsWith("-objective")).props.value).toBe("New text while starting"); h.unmount();
  });

  it("allows steering and cancellation while an earlier send is still awaiting its acknowledgement", async () => {
    const f = fixture(), h = new Harness(), props = { brainId: "brain-one", api: f.api }; let finish!: (value: ExternalAgentSummary) => void;
    f.api.send.mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
    h.render(props); await flush(); let tree = h.render(props); input(tree, "-message", "Follow-up"); tree = h.render(props);
    submit(nodes(tree).filter(node => node.type === "form")[1]!); expect(f.api.send).toHaveBeenCalledOnce();
    f.emit({ brainId: "brain-one", agent: agent({ state: "running", revision: 2 }) }); tree = h.render(props);
    input(tree, "-message", "Change direction"); tree = h.render(props); expect(button(tree, "Steer").props.disabled).toBe(false);
    submit(nodes(tree).filter(node => node.type === "form")[1]!); await flush();
    expect(f.api.steer).toHaveBeenCalledWith("brain-one", "agent-one", { requestId: expect.any(String), text: "Change direction" });
    expect(button(h.render(props), "Cancel agent").props.disabled).toBe(false);
    click(button(h.render(props), "Cancel agent")); await flush(); expect(f.api.cancel).toHaveBeenCalledWith("brain-one", "agent-one");
    finish(agent({ revision: 1 })); await flush(); h.unmount();
  });

  it("approves only the current exact token and never renders that token in history", async () => {
    const pending = { turnId: "turn-one", callId: "call-one", invocation: { brainId: "brain-one", toolId: "system.files", action: "write", arguments: { path: "file.ts", content: "new" } },
      result: { id: "tool-result", state: "approval-required" as const, toolId: "system.files", action: "write", startedAt: at, approvalToken: "EXACT-PRIVATE-TOKEN" } };
    const waiting = agent({ state: "waiting-approval", pendingApproval: pending }), f = fixture([waiting]), h = new Harness(), props = { brainId: "brain-one", api: f.api };
    h.render(props); await flush(); const tree = h.render(props), approve = button(tree, "Approve exact action");
    expect(renderToStaticMarkup(<>{tree}</>)).not.toContain("EXACT-PRIVATE-TOKEN");
    click(approve); await flush(); expect(f.api.approve).toHaveBeenCalledExactlyOnceWith("brain-one", "agent-one", "EXACT-PRIVATE-TOKEN");
    f.emit({ brainId: "brain-one", agent: agent({ ...waiting, revision: 3, pendingApproval: { ...pending, result: { ...pending.result, approvalToken: "REPLACEMENT-TOKEN" } } }) });
    click(approve); await flush(); expect(f.api.approve).toHaveBeenCalledTimes(1); h.unmount();
  });

  it("continues or cancels a waiting session only through explicit controls", async () => {
    const f = fixture([agent({ state: "waiting" })]), h = new Harness(), props = { brainId: "brain-one", api: f.api };
    h.render(props); await flush(); let tree = h.render(props);
    click(button(tree, "Continue")); await flush(); expect(f.api.continue).toHaveBeenCalledWith("brain-one", "agent-one", { requestId: expect.any(String) });
    tree = h.render(props); click(button(tree, "Cancel agent")); await flush(); expect(f.api.cancel).toHaveBeenCalledOnce(); h.unmount();
  });

  it("ignores a late list from a replaced brain/API and preserves revision-matched history records", async () => {
    const old = fixture(), current = fixture([agent({ id: "other-agent", brainId: "brain-two", objective: "Current task" })]), h = new Harness(); let finish!: (value: ExternalAgentSummary[]) => void;
    old.api.list.mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
    h.render({ brainId: "brain-one", api: old.api }); h.render({ brainId: "brain-two", api: current.api }); await flush();
    finish([agent({ objective: "PRIVATE OLD TASK" })]); await flush();
    const html = renderToStaticMarkup(<>{h.render({ brainId: "brain-two", api: current.api })}</>);
    expect(html).toContain("Current task"); expect(html).not.toContain("PRIVATE OLD TASK"); h.unmount();
    const newer = history(agent({ revision: 3 }), [message("newer", "Newest")]);
    const merged = mergeExternalAgentHistory(newer, history(agent(), [message("old", "Older", "user")]));
    expect(merged.revision).toBe(3); expect(merged.messages.map(item => item.id)).toEqual(["old", "newer"]);
  });

  it.each(["direct", "gateway"] as const)("reuses recorded file diffs once, escapes markup and defers unknown result formatting (%s)", async mode => {
    const f = fixture(), h = new Harness(), props = { brainId: "brain-one", api: f.api }, summary = agent();
    const actual = { brainId: "brain-one", toolId: "system.files", action: "write", arguments: { path: "/work/file.ts", content: "new\n" } };
    const call = mode === "gateway" ? { id: "file-call", toolId: "tools", action: "execute", arguments: { toolId: actual.toolId, action: actual.action, arguments: actual.arguments } }
      : { id: "file-call", toolId: actual.toolId, action: actual.action, arguments: actual.arguments };
    const saved = history(summary, [message("user", "Edit this file", "user"), { ...message("tool-use", "<script>not executable</script>"), toolCalls: [call] },
      { ...message("tool-message", "DUPLICATE_RAW_RESULT", "tool"), toolCallId: call.id }]);
    saved.tools = [{ id: "file-tool-event", turnId: "turn-one", call, state: "complete", startedAt: at, ...(mode === "gateway" ? { invocation: actual } : {}),
      result: { id: "write-result", toolId: "system.files", action: "write", state: "complete", startedAt: at,
        output: { sha256: "a".repeat(64), bytes: 4, editPreview: { format: "omni-file-edit-preview", version: 1, path: "/work/file.ts", consistency: "observed-before-write",
          before: { state: "text", text: "old\n", bytes: 4, sha256: "b".repeat(64) }, after: { text: "new\n", bytes: 4, sha256: "a".repeat(64) } } } } },
    { id: "opaque-result", turnId: "turn-one", call: { id: "other", toolId: "custom.example", action: "inspect", arguments: {} }, state: "complete", startedAt: at,
      result: { id: "other-result", toolId: "custom.example", action: "inspect", state: "complete", startedAt: at,
        output: { toJSON: () => { throw new Error("Hidden output should not be formatted"); } } } }];
    f.api.history.mockResolvedValue(saved); h.render(props); await flush();
    const html = renderToStaticMarkup(<>{h.render(props)}</>);
    expect(html).toContain("View changes — /work/file.ts"); expect(html).toContain("+1</span>"); expect(html).toContain("−1</span>");
    expect(html).toContain("Edited file"); expect(html).toContain("system.files");
    expect(saved.tools[0]?.call).toBe(call); if (mode === "gateway") expect(saved.tools[0]?.call.toolId).toBe("tools");
    expect(html).not.toContain("DUPLICATE_RAW_RESULT"); expect(html).toContain("&lt;script&gt;not executable&lt;/script&gt;"); expect(html).not.toContain("<script>"); h.unmount();
  });
});
