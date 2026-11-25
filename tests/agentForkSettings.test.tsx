import React, { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { BrainDocument } from "../src/shared/types";
import type { AgentForkApi, AgentForkPolicy, AgentForkSettingsUpdate, AgentForkStatus } from "../src/shared/agentFork";
import { AgentForkSettings, AgentResourceNotice, agentForkMaximum, type AgentForkConfigPatch } from "../src/renderer/src/AgentForkSettings";

const hooks = vi.hoisted(() => ({ active: undefined as undefined | {
  useState(initial: unknown): [unknown, (value: unknown) => void]; useRef(initial: unknown): { current: unknown };
  useEffect(effect: () => void | (() => void), dependencies?: readonly unknown[]): void; useId(): string;
} }));
vi.mock("react", async original => {
  const actual = await original<typeof import("react")>();
  return { ...actual,
    useState: (initial: unknown) => hooks.active ? hooks.active.useState(initial) : actual.useState(initial),
    useRef: (initial: unknown) => hooks.active ? hooks.active.useRef(initial) : actual.useRef(initial),
    useEffect: (effect: () => void | (() => void), dependencies?: readonly unknown[]) => hooks.active ? hooks.active.useEffect(effect, dependencies) : actual.useEffect(effect, dependencies),
    useId: () => hooks.active ? hooks.active.useId() : actual.useId()
  };
});
class View {
  private cursor = 0; private values = new Map<number, unknown>();
  private effects = new Map<number, { dependencies?: readonly unknown[]; cleanup?: void | (() => void) }>();
  private pending: Array<() => void> = []; writes = 0;
  useState(initial: unknown): [unknown, (value: unknown) => void] {
    const slot = this.cursor++; if (!this.values.has(slot)) this.values.set(slot, typeof initial === "function" ? (initial as () => unknown)() : initial);
    return [this.values.get(slot), value => { this.writes++; this.values.set(slot, typeof value === "function" ? (value as (before: unknown) => unknown)(this.values.get(slot)) : value); }];
  }
  useRef(initial: unknown): { current: unknown } { const slot = this.cursor++; if (!this.values.has(slot)) this.values.set(slot, { current: initial }); return this.values.get(slot) as { current: unknown }; }
  useId(): string { const slot = this.cursor++; if (!this.values.has(slot)) this.values.set(slot, `agent-fork-test-${slot}`); return this.values.get(slot) as string; }
  useEffect(effect: () => void | (() => void), dependencies?: readonly unknown[]) {
    const slot = this.cursor++, prior = this.effects.get(slot);
    if (prior?.dependencies && dependencies && prior.dependencies.length === dependencies.length && dependencies.every((value, index) => Object.is(value, prior.dependencies![index]))) return;
    this.pending.push(() => { if (typeof prior?.cleanup === "function") prior.cleanup(); this.effects.set(slot, { dependencies, cleanup: effect() }); });
  }
  render<P>(component: (props: P) => ReactNode, props: P): ReactNode {
    this.cursor = 0; hooks.active = this; let result: ReactNode;
    try { result = component(props); } finally { hooks.active = undefined; }
    const effects = this.pending; this.pending = []; effects.forEach(effect => effect()); return result;
  }
  unmount() { this.effects.forEach(effect => { if (typeof effect.cleanup === "function") effect.cleanup(); }); this.effects.clear(); }
}
function children(tree: ReactElement): ReactNode {
  if (typeof tree.type === "function") return (tree.type as (props: unknown) => ReactNode)(tree.props);
  return (tree.props as { children?: ReactNode }).children;
}
function nodes(tree: ReactNode): ReactElement<Record<string, unknown>>[] {
  if (Array.isArray(tree)) return tree.flatMap(nodes); if (!isValidElement(tree)) return [];
  return [tree as ReactElement<Record<string, unknown>>, ...nodes(children(tree))];
}
function text(tree: ReactNode): string {
  if (typeof tree === "string" || typeof tree === "number") return String(tree);
  if (Array.isArray(tree)) return tree.map(text).join(""); return isValidElement(tree) ? text(children(tree)) : "";
}
function find(tree: ReactNode, type: string, match: (props: Record<string, unknown>) => boolean = () => true) {
  const result = nodes(tree).find(node => node.type === type && match(node.props)); expect(result).toBeDefined(); return result!;
}
const button = (tree: ReactNode, label: string) => find(tree, "button", props => text(props.children as ReactNode) === label);
const input = (tree: ReactNode, label: string) => find(tree, "input", props => props["aria-label"] === label);
const click = (node: ReactElement<Record<string, unknown>>) => (node.props.onClick as () => void)();
const check = (node: ReactElement<Record<string, unknown>>, checked: boolean) => (node.props.onChange as (event: { currentTarget: { checked: boolean } }) => void)({ currentTarget: { checked } });
const change = (node: ReactElement<Record<string, unknown>>, value: string) => (node.props.onChange as (event: { currentTarget: { value: string } }) => void)({ currentTarget: { value } });
const submit = (tree: ReactNode) => (find(tree, "form").props.onSubmit as (event: { preventDefault(): void }) => void)({ preventDefault: vi.fn() });
const flush = async () => { for (let turn = 0; turn < 16; turn++) await Promise.resolve(); };
const brain = (fields: Partial<AgentForkConfigPatch> = {}, id = "brain-a"): BrainDocument => ({ id, config: {
  name: "Saved owner", bestWorkEnabled: true, contextWindowTokens: 4096, ...fields
} }) as BrainDocument;
const REVISION = "a".repeat(64), NEW_REVISION = "b".repeat(64);
const policy = (fields: Partial<AgentForkConfigPatch> = {}, revision = REVISION): AgentForkPolicy => ({ revision,
  settings: { agentForkEnabled: false, agentMaxConcurrent: 1, agentBranchOverrideEnabled: false, ...fields } });
const status = (patch: Partial<AgentForkStatus> = {}): AgentForkStatus => ({ brainId: "brain-a", rootBrainId: "brain-a", enabled: false,
  maxConcurrent: 1, activeAgents: 0, capacity: 3, availableSlots: 3, allocationBytes: 8 * 1024 ** 3,
  estimatedAgentBytes: 1024 ** 3, paused: false, canReduceAgents: false,
  policy: policy({ agentForkEnabled: patch.enabled ?? false, agentMaxConcurrent: patch.maxConcurrent ?? 1 }), ...patch });
function host(initial = status()) {
  let current = initial;
  let listener: ((value: AgentForkStatus) => void) | undefined; const stop = vi.fn(() => { listener = undefined; });
  return { status: vi.fn<AgentForkApi["status"]>(async () => current), resume: vi.fn<AgentForkApi["resume"]>(async () => ({ ...current, paused: false })),
    configure: vi.fn<AgentForkApi["configure"]>(async (_id, request) => {
      if (request.expectedRevision !== current.policy?.revision) throw new Error("Agent settings changed in another window.");
      current = { ...current, enabled: request.settings.agentForkEnabled, maxConcurrent: request.settings.agentMaxConcurrent,
        policy: policy(request.settings, current.policy.revision === REVISION ? NEW_REVISION : "c".repeat(64)) };
      return brain(request.settings);
    }),
    onChange: vi.fn<NonNullable<AgentForkApi["onChange"]>>(callback => { listener = callback; return stop; }),
    emit: (value: AgentForkStatus) => { if (value.brainId === current.brainId) current = value; listener?.(value); }, stop };
}
async function mounted(api = host(), fields: Partial<AgentForkConfigPatch> = {}) {
  const view = new View(), props = { brain: brain(fields), api, onSave: vi.fn<(request: AgentForkSettingsUpdate) => Promise<void>>(async request => { await api.configure("brain-a", request); }),
    onOpenAllocation: vi.fn(), onOpenMainBrain: vi.fn() };
  const render = () => view.render(AgentForkSettings, props); render(); await flush(); return { view, props, api, render, tree: render() };
}

describe("agent forking settings — synthetic owner/status callbacks, no model or agent", () => {
  it("defaults off and stays inert during static rendering without guessing resource capacity", () => {
    const api = host(), onSave = vi.fn(async () => undefined), allocation = vi.fn();
    const html = renderToStaticMarkup(<AgentForkSettings brain={brain()} api={api} onSave={onSave} onOpenAllocation={allocation} />);
    expect(html).not.toContain("checked="); expect(html).not.toContain("Maximum simultaneous agents"); expect(html).toContain("Agent resource estimate unavailable");
    expect(html).toContain("Helper models and Omni brain forks"); expect(html).not.toContain("3 agents"); expect(api.status).not.toHaveBeenCalled(); expect(api.resume).not.toHaveBeenCalled(); expect(onSave).not.toHaveBeenCalled();
  });
  it("shows owner resource estimates within the allocation, not a proven capacity promise", async () => {
    const { view, api, render } = await mounted(); const tree = render();
    expect(api.status).toHaveBeenCalledExactlyOnceWith("brain-a"); expect(text(tree)).toContain("Estimated room for up to 3 Omni forks within your allocation");
    expect(text(tree)).toContain("8.0 GiB"); expect(text(tree)).toContain("runtime checks actual fit"); expect(api.resume).not.toHaveBeenCalled(); view.unmount();
  });
  it("does not expose editable defaults before an authoritative policy is verified", async () => {
    const api = host(); let finish!: (value: AgentForkStatus) => void; api.status.mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    const view = new View(), onSave = vi.fn(async (_request: AgentForkSettingsUpdate) => undefined);
    const props = { brain: brain({ agentForkEnabled: true, agentMaxConcurrent: 99, agentBranchOverrideEnabled: true }), api, onSave, onOpenAllocation: vi.fn() };
    const render = () => view.render(AgentForkSettings, props); render(); expect(nodes(render()).some(node => node.type === "form")).toBe(false);
    finish(status({ policy: null })); await flush(); expect(nodes(render()).some(node => node.type === "form")).toBe(false);
    expect(text(render())).toContain("Editing stays off until it is verified"); expect(onSave).not.toHaveBeenCalled(); view.unmount();
  });
  it("uses current policy settings instead of stale brain config for every editable field", async () => {
    const current = status({ enabled: true, maxConcurrent: 4, policy: policy({ agentForkEnabled: true, agentMaxConcurrent: 4, agentBranchOverrideEnabled: true }, NEW_REVISION) });
    const { view, props, render } = await mounted(host(current), { agentForkEnabled: false, agentMaxConcurrent: 1, agentBranchOverrideEnabled: false });
    expect(input(render(), "Allow this brain to make agents").props.checked).toBe(true); expect(input(render(), "Maximum simultaneous agents").props.value).toBe("4");
    expect(input(render(), "Allow main brain to choose agent Best Work").props.checked).toBe(true);
    change(input(render(), "Maximum simultaneous agents"), "5"); render(); submit(render()); await flush();
    expect(props.onSave).toHaveBeenCalledExactlyOnceWith({ expectedRevision: NEW_REVISION,
      settings: { agentForkEnabled: true, agentMaxConcurrent: 5, agentBranchOverrideEnabled: true } }); view.unmount();
  });
  it("saves only the three agent fields on explicit submit and inherits main-brain Best Work by default", async () => {
    const { view, props, render } = await mounted(); const original = JSON.stringify(props.brain);
    check(input(render(), "Allow this brain to make agents"), true); render();
    expect(input(render(), "Maximum simultaneous agents").props.value).toBe("1"); expect(input(render(), "Allow main brain to choose agent Best Work").props.checked).toBe(false);
    expect(text(render())).toContain("agents inherit this brain’s Best Work setting"); expect(props.onSave).not.toHaveBeenCalled();
    submit(render()); await flush(); expect(props.onSave).toHaveBeenCalledExactlyOnceWith({ settings: { agentForkEnabled: true, agentMaxConcurrent: 1, agentBranchOverrideEnabled: false }, expectedRevision: REVISION });
    expect(JSON.stringify(props.brain)).toBe(original); expect(props.onOpenAllocation).not.toHaveBeenCalled(); expect(text(render())).toContain("allocation was not increased"); view.unmount();
  });
  it("permits an explicit per-agent Best Work choice without adding any foreign-model selection", async () => {
    const { view, props, render } = await mounted(host(status({ enabled: true })), { agentForkEnabled: true });
    check(input(render(), "Allow main brain to choose agent Best Work"), true); render(); change(input(render(), "Maximum simultaneous agents"), "4"); render();
    submit(render()); await flush(); expect(props.onSave.mock.calls[0]![0]).toEqual({ settings: { agentForkEnabled: true, agentMaxConcurrent: 4, agentBranchOverrideEnabled: true }, expectedRevision: REVISION });
    expect(nodes(render()).some(node => node.type === "select")).toBe(false); view.unmount();
  });
  it("validates positive safe whole counts without inventing a product cap from the estimate", async () => {
    const { view, props, render } = await mounted(host(status({ enabled: true })), { agentForkEnabled: true });
    for (const value of ["", "0", "-1", "1.5", "1e3", "9007199254740992", "NaN"]) {
      expect(agentForkMaximum(value)).toBeUndefined(); change(input(render(), "Maximum simultaneous agents"), value); render();
      expect(button(render(), "Save agent settings").props.disabled).toBe(true); submit(render());
    }
    expect(props.onSave).not.toHaveBeenCalled(); change(input(render(), "Maximum simultaneous agents"), "1000000"); render(); submit(render()); await flush();
    expect(props.onSave.mock.calls[0]![0].settings.agentMaxConcurrent).toBe(1000000); view.unmount();
  });
  it("still permits disabling agents after an unfinished numeric edit", async () => {
    const { view, props, render } = await mounted(host(status({ enabled: true, maxConcurrent: 2 })), { agentForkEnabled: true, agentMaxConcurrent: 2 });
    change(input(render(), "Maximum simultaneous agents"), ""); render(); check(input(render(), "Allow this brain to make agents"), false); render();
    expect(button(render(), "Save agent settings").props.disabled).toBe(false); submit(render()); await flush();
    expect(props.onSave).toHaveBeenCalledExactlyOnceWith({ settings: { agentForkEnabled: false, agentMaxConcurrent: 2, agentBranchOverrideEnabled: false }, expectedRevision: REVISION }); view.unmount();
  });
  it("offers lower/disable agents and explicit allocation navigation while paused without changing allocation", async () => {
    const { view, api, props, render } = await mounted(host(status({ paused: true, activeAgents: 1, canReduceAgents: true, capacity: 1, availableSlots: 0, reason: "Brain growth reached its current budget." })));
    expect(text(render())).toContain("Paused / pausing at a safe boundary"); expect(text(render())).toContain("Lower the agent limit or disable agents");
    expect(text(render())).not.toContain("unloaded"); click(button(render(), "Review allocation")); expect(props.onOpenAllocation).toHaveBeenCalledTimes(1);
    expect(api.resume).not.toHaveBeenCalled(); expect(props.onSave).not.toHaveBeenCalled(); expect(button(render(), "Resume after changes").props.disabled).toBe(false); view.unmount();
  });
  it("reports unknown estimates as unavailable without diagnosing insufficient hardware", async () => {
    const { view, render } = await mounted(host(status({ paused: true, activeAgents: 0, capacity: null, allocationBytes: null, estimatedAgentBytes: null })));
    const tree = render(); expect(text(tree)).toContain("Fork capacity estimate unavailable"); expect(text(tree)).toContain("Current capacity is unavailable");
    expect(text(tree)).not.toContain("acquire more before resuming"); expect(text(tree)).not.toContain("0.0 GiB"); view.unmount();
  });
  it("explains the need to review or acquire resources when known capacity is exhausted and no agents remain", async () => {
    const { view, render } = await mounted(host(status({ paused: true, activeAgents: 0, capacity: 0 })));
    expect(text(render())).toContain("No active agents can be reduced"); expect(text(render())).toContain("acquire more before resuming"); view.unmount();
  });
  it("resumes only by explicit action and leaves a backend refusal visibly paused", async () => {
    const initial = status({ paused: true, activeAgents: 1, canReduceAgents: true, capacity: 1, availableSlots: 0 }), api = host(initial);
    const { view, props, render } = await mounted(api); let finish!: (value: AgentForkStatus) => void;
    api.resume.mockImplementation(() => new Promise(resolve => { finish = resolve; })); const tree = render();
    click(button(tree, "Resume after changes")); click(button(tree, "Resume after changes")); expect(api.resume).toHaveBeenCalledExactlyOnceWith("brain-a");
    finish(initial); await flush(); expect(text(render())).toContain("allocation still does not fit. Work remains paused"); expect(props.onSave).not.toHaveBeenCalled(); view.unmount();
  });
  it("saves reduced settings during a pause but does not silently Resume afterward", async () => {
    const { view, api, props, render } = await mounted(host(status({ enabled: true, maxConcurrent: 3, paused: true, activeAgents: 1, canReduceAgents: true })), { agentForkEnabled: true, agentMaxConcurrent: 3 });
    props.onSave.mockImplementation(async request => { props.brain = await api.configure("brain-a", request); render(); });
    change(input(render(), "Maximum simultaneous agents"), "1"); render(); expect(nodes(render()).some(node => node.type === "button" && text(node.props.children as ReactNode) === "Resume after changes")).toBe(false);
    submit(render()); await flush(); render(); expect(props.onSave).toHaveBeenCalledTimes(1); expect(api.resume).not.toHaveBeenCalled();
    expect(button(render(), "Resume after changes").props.disabled).toBe(false); view.unmount();
  });
  it("invalidates stale handlers immediately when a new authoritative policy revision arrives", async () => {
    const { view, api, props, render } = await mounted(host(status({ enabled: true, maxConcurrent: 2 })), { agentForkEnabled: true, agentMaxConcurrent: 2 });
    change(input(render(), "Maximum simultaneous agents"), "3"); render(); const stale = render();
    api.emit(status({ enabled: true, maxConcurrent: 5, policy: policy({ agentForkEnabled: true, agentMaxConcurrent: 5, agentBranchOverrideEnabled: true }, NEW_REVISION) }));
    submit(stale); await flush(); render(); render();
    expect(props.onSave).not.toHaveBeenCalled(); expect(input(render(), "Maximum simultaneous agents").props.value).toBe("5"); view.unmount();
  });
  it("refreshes current policy after a CAS conflict and never retries or overwrites it automatically", async () => {
    const { view, api, props, render } = await mounted(host(status({ enabled: true, maxConcurrent: 2 })));
    change(input(render(), "Maximum simultaneous agents"), "3"); render();
    props.onSave.mockImplementationOnce(async () => {
      api.emit(status({ enabled: true, maxConcurrent: 5, policy: policy({ agentForkEnabled: true, agentMaxConcurrent: 5, agentBranchOverrideEnabled: true }, NEW_REVISION) }));
      throw new Error("Agent settings changed in another window. Your stale changes were not applied.");
    });
    submit(render()); submit(render()); await flush(); render();
    expect(props.onSave).toHaveBeenCalledTimes(1); expect(api.configure).not.toHaveBeenCalled(); expect(api.status.mock.calls.length).toBeGreaterThan(1);
    expect(text(render())).toContain("Your stale changes were not applied"); expect(text(render())).toContain("nothing was retried");
    expect(input(render(), "Maximum simultaneous agents").props.value).toBe("5"); expect(input(render(), "Allow main brain to choose agent Best Work").props.checked).toBe(true);
    change(input(render(), "Maximum simultaneous agents"), "6"); render(); submit(render()); await flush();
    expect(props.onSave.mock.calls[1]![0]).toEqual({ expectedRevision: NEW_REVISION,
      settings: { agentForkEnabled: true, agentMaxConcurrent: 6, agentBranchOverrideEnabled: true } }); view.unmount();
  });
  it("refreshes but does not retry an unclassified save failure or expose its raw error", async () => {
    const { view, api, props, render } = await mounted(); check(input(render(), "Allow this brain to make agents"), true); render();
    props.onSave.mockRejectedValueOnce(new Error("internal detail not for UI")); const reads = api.status.mock.calls.length;
    submit(render()); await flush(); expect(props.onSave).toHaveBeenCalledTimes(1); expect(api.status.mock.calls.length).toBeGreaterThan(reads);
    expect(text(render())).toContain("latest policy was requested"); expect(text(render())).not.toContain("internal detail"); view.unmount();
  });
  it("shows active-child settings as main-managed and navigates without trying to save or load the child", async () => {
    const api = host(status({ brainId: "child-brain", rootBrainId: "main-brain", enabled: true }));
    const { view, props, render } = await mounted(api); props.brain = brain({ agentForkEnabled: true }, "child-brain"); render(); await flush();
    expect(text(render())).toContain("settings are managed by the main brain"); expect(nodes(render()).some(node => node.type === "form")).toBe(false);
    click(button(render(), "Open main brain settings")); expect(props.onOpenMainBrain).toHaveBeenCalledExactlyOnceWith("main-brain");
    expect(props.onSave).not.toHaveBeenCalled(); expect(api.configure).not.toHaveBeenCalled(); expect(props.onOpenAllocation).not.toHaveBeenCalled(); view.unmount();
  });
  it("does not apply late reads/saves to a different brain or an unmounted owner", async () => {
    const { view, api, props, render } = await mounted(); check(input(render(), "Allow this brain to make agents"), true); render();
    let saveDone!: () => void; props.onSave.mockImplementation(() => new Promise(resolve => { saveDone = resolve; })); submit(render());
    props.brain = brain({}, "brain-b"); api.status.mockResolvedValue(status({ brainId: "brain-b", rootBrainId: "brain-b", capacity: 7 })); render(); await flush(); render();
    const writes = view.writes; saveDone(); await flush(); expect(view.writes).toBe(writes); expect(text(render())).toContain("up to 7 Omni forks"); expect(text(render())).not.toContain("Agent settings saved");
    let late!: (value: AgentForkStatus) => void; const delayed = host(); delayed.status.mockImplementation(() => new Promise(resolve => { late = resolve; }));
    const delayedProps = { ...props, api: delayed }; view.render(AgentForkSettings, delayedProps);
    const afterSignal = view.writes; view.unmount(); late(status({ brainId: "brain-b" })); await flush(); expect(view.writes).toBe(afterSignal);
  });
  it("uses owner-filtered signals and bounded polling, then removes both on unmount", async () => {
    vi.useFakeTimers();
    try {
      const { view, api } = await mounted(); expect(api.status).toHaveBeenCalledTimes(1);
      api.emit(status({ brainId: "different-brain" })); await flush(); expect(api.status).toHaveBeenCalledTimes(1);
      api.emit(status({ capacity: 4 })); await flush(); expect(api.status).toHaveBeenCalledTimes(1);
      await vi.advanceTimersByTimeAsync(5000); await flush(); expect(api.status).toHaveBeenCalledTimes(2);
      view.unmount(); expect(api.stop).toHaveBeenCalledTimes(1); await vi.advanceTimersByTimeAsync(10000); expect(api.status).toHaveBeenCalledTimes(2);
    } finally { vi.clearAllTimers(); vi.useRealTimers(); }
  });
  it("rejects foreign/unavailable resource results without fake zero capacity or raw error details", async () => {
    const api = host(status({ brainId: "foreign-brain" })), mountedView = await mounted(api);
    expect(text(mountedView.render())).toContain("Agent resource status is unavailable"); expect(text(mountedView.render())).not.toContain("0 active agents");
    const failing = host(); failing.status.mockRejectedValueOnce(new Error("internal credentials must not be shown")); mountedView.props.api = failing;
    mountedView.render(); await flush(); expect(text(mountedView.render())).not.toContain("internal credentials");
    expect(text(mountedView.render())).toContain("Agent resource status is unavailable"); mountedView.view.unmount();
  });
  it("shows the chat resource warning and allocation/resume controls independently of settings", async () => {
    const api = host(status({ paused: true, activeAgents: 0, capacity: 0 })), view = new View(), onOpenAllocation = vi.fn();
    const props = { brainId: "brain-a", api, onOpenAllocation }, render = () => view.render(AgentResourceNotice, props);
    render(); await flush(); expect(text(render())).toContain("Paused / pausing"); click(button(render(), "Review allocation")); expect(onOpenAllocation).toHaveBeenCalledTimes(1);
    expect(api.resume).not.toHaveBeenCalled(); api.status.mockResolvedValueOnce(status({ paused: false })); click(button(render(), "Resume after changes")); await flush();
    expect(api.resume).toHaveBeenCalledExactlyOnceWith("brain-a"); expect(render()).toBeNull(); view.unmount();
  });
  it("routes an active-child pause to the main brain settings and explicitly labels family Resume", async () => {
    const api = host(status({ brainId: "child-brain", rootBrainId: "main-brain", paused: true, activeAgents: 1, canReduceAgents: true }));
    const view = new View(), onOpenAllocation = vi.fn(), onOpenMainBrain = vi.fn();
    const props = { brainId: "child-brain", api, onOpenAllocation, onOpenMainBrain }, render = () => view.render(AgentResourceNotice, props);
    render(); await flush(); click(button(render(), "Open main brain settings")); expect(onOpenMainBrain).toHaveBeenCalledExactlyOnceWith("main-brain");
    expect(onOpenAllocation).not.toHaveBeenCalled(); click(button(render(), "Resume main brain family")); await flush();
    expect(api.resume).toHaveBeenCalledExactlyOnceWith("child-brain"); view.unmount();
  });
});
