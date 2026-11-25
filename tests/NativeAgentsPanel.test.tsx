/** Synthetic parent/child metadata and IPC only; no saved brain or provider. */
import React, { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { NativeAgentCoordinatorEvent, NativeAgentJob, NativeAgentMergeJob, NativeAgentMessageJob, NativeAgentSummary, NativeAgentsApi } from "../src/shared/nativeAgents";
import { NativeAgentsPanel, nativeAgentJobLabel, type NativeAgentsPanelProps } from "../src/renderer/src/NativeAgentsPanel";

const bridge = vi.hoisted(() => ({ current: undefined as undefined | Harness }));
vi.mock("react", async original => {
  const actual = await original<typeof import("react")>();
  return { ...actual, useState: (initial: unknown) => bridge.current ? bridge.current.state(initial) : actual.useState(initial),
    useRef: (initial: unknown) => bridge.current ? bridge.current.ref(initial) : actual.useRef(initial),
    useEffect: (effect: () => void | (() => void), deps?: readonly unknown[]) => bridge.current ? bridge.current.effect(effect, deps) : actual.useEffect(effect, deps),
    useId: () => bridge.current ? bridge.current.ref("native-agents-test").current as string : actual.useId() };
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
  render(props: NativeAgentsPanelProps): ReactNode {
    this.cursor = 0; bridge.current = this; let tree;
    try { tree = NativeAgentsPanel(props); } finally { bridge.current = undefined; }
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
const input = (tree: ReactNode, value: string) => (element(tree, "textarea").props.onChange as (event: { target: { value: string } }) => void)({ target: { value } });
const submit = (tree: ReactNode) => (element(tree, "form").props.onSubmit as (event: { preventDefault(): void }) => void)({ preventDefault: vi.fn() });
const flush = async () => { for (let i = 0; i < 12; i++) await Promise.resolve(); };
const html = (tree: ReactNode) => renderToStaticMarkup(<>{tree}</>);
const at = "2030-01-02T03:04:05Z";
const child = (changes: Partial<NativeAgentSummary> = {}): NativeAgentSummary => ({ id: "child-one", parentId: "parent-one", rootId: "root-one", name: "Research fork", architecture: "standard", state: "running", kind: "native", ...changes });
const message = (changes: Partial<NativeAgentMessageJob> = {}): NativeAgentMessageJob => ({ id: "message-one", requestId: "request-one", parentId: "parent-one", childId: "child-one", createdAt: at, updatedAt: at, kind: "message", state: "queued", text: "Study this", ...changes });
const merge = (changes: Partial<NativeAgentMergeJob> = {}): NativeAgentMergeJob => ({ id: "merge-one", requestId: "request-merge", parentId: "parent-one", childId: "child-one", createdAt: at, updatedAt: at, kind: "merge", state: "queued", sourceRetained: true, mergePolicy: "existing-reviewed-native-overlay", ...changes });
function fixture(children = [child()], jobs: NativeAgentJob[] = []) {
  const listeners = new Set<(event: NativeAgentCoordinatorEvent) => void>();
  const api = {
    list: vi.fn<NativeAgentsApi["list"]>(async () => children), jobs: vi.fn<NativeAgentsApi["jobs"]>(async () => jobs),
    message: vi.fn<NativeAgentsApi["message"]>(async (_parent, id, request) => message({ childId: id, text: request.text, requestId: request.requestId })),
    queueMerge: vi.fn<NativeAgentsApi["queueMerge"]>(async (_parent, id, request) => merge({ childId: id, requestId: request.requestId })),
    status: vi.fn<NativeAgentsApi["status"]>(async () => message()),
    cancel: vi.fn<NativeAgentsApi["cancel"]>(async (_parent, id) => ({ ...(jobs.find(job => job.id === id) ?? message({ id })), state: "cancelled" })),
    onEvent: (listener: (event: NativeAgentCoordinatorEvent) => void) => { listeners.add(listener); return () => { listeners.delete(listener); }; }
  };
  return { api, listeners, emit(event: NativeAgentCoordinatorEvent) { for (const listener of listeners) listener(event); } };
}
afterEach(() => { vi.useRealTimers(); });

describe("native self-fork coordination panel", () => {
  it("renders metadata controls without creating, loading or mutating a brain", () => {
    const f = fixture(), rendered = renderToStaticMarkup(<NativeAgentsPanel brainId="parent-one" api={f.api} />);
    expect(rendered).toContain("Self-forks"); expect(rendered).not.toMatch(/Steer|Start agent|Fork now/);
    expect(f.api.list).not.toHaveBeenCalled(); expect(f.api.message).not.toHaveBeenCalled(); expect(f.api.queueMerge).not.toHaveBeenCalled();
    expect(renderToStaticMarkup(<NativeAgentsPanel brainId="parent-one" />)).toContain("unavailable in this connection");
  });

  it("shows only native direct children and keeps separate drafts when selecting forks", async () => {
    const f = fixture([child(), child({ id: "child-two", name: "Second fork", state: "unknown" }), child({ id: "foreign", parentId: "other-parent", name: "PRIVATE OTHER FORK" }),
      child({ id: "parent-one", name: "NOT A CHILD" }), { ...child({ id: "foreign-model", name: "NOT NATIVE" }), kind: "external" } as unknown as NativeAgentSummary]);
    const h = new Harness(), open = vi.fn(), props = { brainId: "parent-one", api: f.api, onOpenBrain: open };
    h.render(props); await flush(); let tree = h.render(props); input(tree, "First draft");
    click(element(tree, "button", props => text(props.children as ReactNode).startsWith("Second fork"))); tree = h.render(props); input(tree, "Second draft");
    expect(html(tree)).toContain("State unavailable"); expect(html(tree)).not.toMatch(/PRIVATE OTHER FORK|NOT A CHILD|NOT NATIVE/);
    click(button(tree, "Open fork")); expect(open).toHaveBeenCalledExactlyOnceWith("child-two");
    click(element(tree, "button", props => text(props.children as ReactNode).startsWith("Research fork"))); tree = h.render(props);
    expect(element(tree, "textarea").props.value).toBe("First draft"); expect(html(tree)).toContain("Messages wait until this fork is idle");
    expect(f.api.message).not.toHaveBeenCalled(); h.unmount(); expect(f.listeners.size).toBe(0); expect(f.api.cancel).not.toHaveBeenCalled();
  });

  it("queues rather than steering a busy child, preserves fresh typing and does not regress a completed event on late acknowledgement", async () => {
    const f = fixture(), h = new Harness(), props = { brainId: "parent-one", api: f.api }; let finish!: (value: NativeAgentMessageJob) => void;
    f.api.message.mockImplementationOnce(() => new Promise(resolve => { finish = resolve; })); h.render(props); await flush();
    let tree = h.render(props); input(tree, "First request"); tree = h.render(props); submit(tree);
    const request = f.api.message.mock.calls[0]![2]; expect(f.api.message).toHaveBeenCalledWith("parent-one", "child-one", { text: "First request", requestId: expect.any(String) });
    input(tree, "Fresh unsent text");
    f.emit({ parentId: "parent-one", job: message({ requestId: request.requestId, state: "complete", reply: { childId: "child-one", turnId: "message-one", text: "Confirmed reply" } }) });
    finish(message({ requestId: request.requestId })); await flush(); tree = h.render(props);
    expect(element(tree, "textarea").props.value).toBe("Fresh unsent text"); expect(html(tree)).toContain("Reply complete"); expect(html(tree)).toContain("Confirmed reply");
    expect(html(tree)).not.toContain("Message queued"); expect(html(tree)).not.toContain("Steer"); h.unmount();
  });

  it("preserves an observed applied merge when the initial jobs read returns older queued state", async () => {
    const f = fixture(), h = new Harness(), props = { brainId: "parent-one", api: f.api }; let finish!: (value: NativeAgentJob[]) => void;
    f.api.jobs.mockImplementationOnce(() => new Promise(resolve => { finish = resolve; })); h.render(props);
    f.emit({ parentId: "parent-one", job: merge({ state: "applied", result: { brainId: "parent-one", updatedAt: at } }) });
    finish([merge()]); await flush(); const rendered = html(h.render(props));
    expect(rendered).toContain("Merge applied"); expect(rendered).not.toContain("Merge queued"); h.unmount();
  });

  it("requests a native merge explicitly and labels queued, applying, failed and unconfirmed outcomes honestly", async () => {
    const f = fixture(), h = new Harness(), props = { brainId: "parent-one", api: f.api }; h.render(props); await flush();
    click(button(h.render(props), "Request merge")); await flush(); let tree = h.render(props);
    expect(f.api.queueMerge).toHaveBeenCalledWith("parent-one", "child-one", { requestId: expect.any(String) });
    expect(html(tree)).toContain("Merge queued"); expect(html(tree)).not.toContain("Merge applied"); expect(button(tree, "Request merge").props.disabled).toBe(true);
    const oldCancel = button(tree, "Cancel request");
    f.emit({ parentId: "parent-one", job: merge({ state: "applying" }) }); click(oldCancel); await flush();
    expect(f.api.cancel).not.toHaveBeenCalled(); expect(html(h.render(props))).toContain("Applying merge…");
    f.emit({ parentId: "parent-one", job: merge({ state: "interrupted", error: "Host stopped before confirmation" }) }); tree = h.render(props);
    expect(html(tree)).toContain("Merge outcome unconfirmed"); expect(button(tree, "Request merge").props.disabled).toBe(true);
    expect(nativeAgentJobLabel(merge({ state: "failed" }))).toBe("Merge not applied");
    expect(nativeAgentJobLabel(merge({ state: "applied", result: { brainId: "other-parent", updatedAt: at } }))).toBe("Merge not confirmed"); h.unmount();
  });

  it("cancels the exact queued request without cancelling its brain or claiming a merge was applied", async () => {
    const job = merge(), f = fixture([child()], [job]), h = new Harness(), props = { brainId: "parent-one", api: f.api };
    h.render(props); await flush(); click(button(h.render(props), "Cancel request")); await flush();
    expect(f.api.cancel).toHaveBeenCalledExactlyOnceWith("parent-one", "merge-one"); expect(html(h.render(props))).toContain("Merge not applied · cancelled");
    expect(f.api.queueMerge).not.toHaveBeenCalled(); h.unmount(); expect(f.api.cancel).toHaveBeenCalledTimes(1);
  });

  it("retains a failed request draft, reuses its id on retry and rejects a foreign or mismatched receipt", async () => {
    const f = fixture(), h = new Harness(), props = { brainId: "parent-one", api: f.api };
    f.api.message.mockRejectedValueOnce(new Error("Acknowledgement unavailable")); h.render(props); await flush();
    let tree = h.render(props); input(tree, "Keep this draft"); tree = h.render(props); submit(tree); await flush();
    tree = h.render(props); expect(element(tree, "textarea").props.value).toBe("Keep this draft"); expect(html(tree)).toContain("Acknowledgement unavailable");
    f.api.message.mockResolvedValueOnce(message({ requestId: "wrong-request", parentId: "another-parent" })); submit(tree); await flush();
    expect(f.api.message.mock.calls[1]![2].requestId).toBe(f.api.message.mock.calls[0]![2].requestId);
    tree = h.render(props); expect(element(tree, "textarea").props.value).toBe("Keep this draft"); expect(html(tree)).toContain("another parent or child");
    submit(tree); await flush(); expect(element(h.render(props), "textarea").props.value).toBe(""); h.unmount();
  });

  it("does not show a prior parent's data or accept stale callbacks after the owner changes", async () => {
    const old = fixture(), next = fixture([child({ id: "other-child", parentId: "parent-two", name: "Current fork" })]), h = new Harness();
    const oldProps = { brainId: "parent-one", api: old.api }, nextProps = { brainId: "parent-two", api: next.api };
    h.render(oldProps); await flush(); let tree = h.render(oldProps); input(tree, "Old private draft"); tree = h.render(oldProps);
    const staleOpen = button(tree, "Request merge"); const first = h.render(nextProps); expect(html(first)).not.toContain("Research fork");
    old.emit({ parentId: "parent-one", job: message({ text: "PRIVATE OLD EVENT" }) }); click(staleOpen); await flush();
    const rendered = html(h.render(nextProps)); expect(rendered).toContain("Current fork"); expect(rendered).not.toMatch(/Old private draft|PRIVATE OLD EVENT|Research fork/);
    expect(old.api.queueMerge).not.toHaveBeenCalled(); expect(next.api.queueMerge).not.toHaveBeenCalled(); h.unmount();
  });

  it("polls metadata without events and stops polling when the panel closes", async () => {
    vi.useFakeTimers(); const f = fixture(), api = { ...f.api, onEvent: undefined }, h = new Harness(), props = { brainId: "parent-one", api };
    h.render(props); await flush(); expect(html(h.render(props))).toContain("Running");
    f.api.list.mockResolvedValue([child({ state: "idle" })]); await vi.advanceTimersByTimeAsync(5000); await flush();
    expect(html(h.render(props))).toContain("Idle"); expect(f.api.list).toHaveBeenCalledTimes(2);
    h.unmount(); await vi.advanceTimersByTimeAsync(10000); expect(f.api.list).toHaveBeenCalledTimes(2); expect(f.api.message).not.toHaveBeenCalled();
  });
});
