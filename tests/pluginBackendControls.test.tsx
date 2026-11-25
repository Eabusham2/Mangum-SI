import React, { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { PluginBackendApi, PluginBackendSnapshot } from "../src/shared/pluginBackend";
import type { PluginCatalogEntry, PluginInstanceAccess, PluginsApi } from "../src/shared/plugins";
import { newPluginAuthoringPackage } from "../src/renderer/src/pluginModuleDraft";
import { PluginBackendControls, PluginBackendSdkGuide, backendSnapshotMatches } from "../src/renderer/src/PluginBackendControls";
import { PluginBackendAuthoring } from "../src/renderer/src/PluginBackendAuthoring";
import { addPluginBackendStarter } from "../src/renderer/src/pluginBackendDraft";

const hooks = vi.hoisted(() => ({ active: undefined as undefined | {
  useState(initial: unknown): [unknown, (value: unknown) => void];
  useRef(initial: unknown): { current: unknown };
  useEffect(effect: () => void | (() => void), dependencies?: readonly unknown[]): void;
} }));
vi.mock("react", async original => {
  const actual = await original<typeof import("react")>();
  return { ...actual,
    useState: (initial: unknown) => hooks.active ? hooks.active.useState(initial) : actual.useState(initial),
    useRef: (initial: unknown) => hooks.active ? hooks.active.useRef(initial) : actual.useRef(initial),
    useEffect: (effect: () => void | (() => void), dependencies?: readonly unknown[]) => hooks.active ? hooks.active.useEffect(effect, dependencies) : actual.useEffect(effect, dependencies)
  };
});

class View {
  private cursor = 0;
  private readonly values = new Map<number, unknown>();
  private readonly effects = new Map<number, { dependencies?: readonly unknown[]; cleanup?: void | (() => void) }>();
  private pending: Array<() => void> = [];
  writes = 0;
  useState(initial: unknown): [unknown, (value: unknown) => void] {
    const slot = this.cursor++;
    if (!this.values.has(slot)) this.values.set(slot, typeof initial === "function" ? (initial as () => unknown)() : initial);
    return [this.values.get(slot), value => { this.writes++; this.values.set(slot, typeof value === "function" ? (value as (prior: unknown) => unknown)(this.values.get(slot)) : value); }];
  }
  useRef(initial: unknown): { current: unknown } {
    const slot = this.cursor++;
    if (!this.values.has(slot)) this.values.set(slot, { current: initial });
    return this.values.get(slot) as { current: unknown };
  }
  useEffect(effect: () => void | (() => void), dependencies?: readonly unknown[]) {
    const slot = this.cursor++, prior = this.effects.get(slot);
    if (prior && dependencies && prior.dependencies && dependencies.length === prior.dependencies.length && dependencies.every((item, index) => Object.is(item, prior.dependencies![index]))) return;
    this.pending.push(() => { if (typeof prior?.cleanup === "function") prior.cleanup(); this.effects.set(slot, { dependencies, cleanup: effect() }); });
  }
  render(props: React.ComponentProps<typeof PluginBackendControls>): ReactNode {
    return this.renderComponent(() => PluginBackendControls(props));
  }
  renderDraft(props: React.ComponentProps<typeof PluginBackendAuthoring>): ReactNode {
    return this.renderComponent(() => PluginBackendAuthoring(props));
  }
  private renderComponent(component: () => ReactNode): ReactNode {
    this.cursor = 0; hooks.active = this;
    let result: ReactNode;
    try { result = component(); } finally { hooks.active = undefined; }
    const effects = this.pending; this.pending = []; for (const effect of effects) effect();
    return result;
  }
  unmount() { for (const effect of this.effects.values()) if (typeof effect.cleanup === "function") effect.cleanup(); this.effects.clear(); }
}

function nodes(tree: ReactNode): ReactElement<Record<string, unknown>>[] {
  if (Array.isArray(tree)) return tree.flatMap(nodes);
  if (!isValidElement(tree)) return [];
  return [tree as ReactElement<Record<string, unknown>>, ...nodes((tree.props as { children?: ReactNode }).children)];
}
function text(tree: ReactNode): string {
  if (typeof tree === "string" || typeof tree === "number") return String(tree);
  if (Array.isArray(tree)) return tree.map(text).join("");
  return isValidElement(tree) ? text((tree.props as { children?: ReactNode }).children) : "";
}
function find(tree: ReactNode, type: string, match: (props: Record<string, unknown>) => boolean) {
  const node = nodes(tree).find(node => node.type === type && match(node.props)); expect(node).toBeDefined(); return node!;
}
const field = (tree: ReactNode, label: string, type = "input") => find(tree, type, props => props["aria-label"] === label);
const button = (tree: ReactNode, label: string) => find(tree, "button", props => text(props.children as ReactNode) === label);
const click = (tree: ReactElement<Record<string, unknown>>) => (tree.props.onClick as () => void)();
const check = (tree: ReactElement<Record<string, unknown>>, checked: boolean) => (tree.props.onChange as (event: { currentTarget: { checked: boolean } }) => void)({ currentTarget: { checked } });
const change = (tree: ReactElement<Record<string, unknown>>, value: string) => (tree.props.onChange as (event: { currentTarget: { value: string } }) => void)({ currentTarget: { value } });
const flush = async () => { for (let step = 0; step < 12; step++) await Promise.resolve(); };
const HASH = "a".repeat(64);
function packageValue() {
  const result = addPluginBackendStarter(newPluginAuthoringPackage(), "custom").packageValue;
  result.manifest.backendModules![0] = { ...result.manifest.backendModules![0]!, title: "Custom cognition", settingsSchema: {
    type: "object", properties: { customMode: { type: "boolean", title: "Use custom mode" }, count: { type: "integer", title: "My count", minimum: 1, maximum: 32 },
      weight: { type: "number", title: "My weight" }, name: { type: "string", title: "My name" }, choice: { enum: ["first", "second", { nested: true }], title: "My choice" }, extra: { type: "object" } }
  }, defaults: { customMode: false, count: 4, weight: 0.5, name: "Local", choice: "first", extra: { retained: true } } };
  return result;
}
const entry = (): PluginCatalogEntry => ({ pluginId: "my.plugin", name: "My plugin", description: "Fixture", enabled: true,
  activeVersion: "1.0.0", activeContentSha256: HASH, revision: 2, updatedAt: "2026-10-25T00:00:00Z", versions: [] });
const access = (): PluginInstanceAccess => ({ brainId: "brain-a", pluginId: "my.plugin", contentSha256: HASH, enabled: true,
  capabilities: [], toolPermissions: [], revision: 2, updatedAt: "2026-10-25T00:00:00Z" });
const snapshot = (patch: Partial<PluginBackendSnapshot> = {}): PluginBackendSnapshot => ({ brainId: "brain-a", pluginId: "my.plugin", contentSha256: HASH,
  revision: 3, nativeCodeApprovalRequired: true, nativeCodeApproved: false, effective: false, selections: [], ...patch });
function host(initial = snapshot()) {
  return { inspect: vi.fn<PluginBackendApi["inspect"]>(async () => initial),
    configure: vi.fn<PluginBackendApi["configure"]>(async request => snapshot({ revision: request.expectedRevision + 1, nativeCodeApprovalRequired: initial.nativeCodeApprovalRequired, nativeCodeApproved: true, selections: request.selections, effective: request.selections.some(item => item.enabled) })),
    revoke: vi.fn<PluginBackendApi["revoke"]>(async (_brainId, _pluginId, _hash, revision) => snapshot({ revision: revision + 1, nativeCodeApprovalRequired: initial.nativeCodeApprovalRequired })) };
}
function props(api = host()): React.ComponentProps<typeof PluginBackendControls> { return { brainId: "brain-a", entry: entry(), packageValue: packageValue(), access: access(), api }; }
async function mount(api = host()) { const view = new View(), options = props(api); view.render(options); await flush(); return { view, api, options, tree: view.render(options) }; }

describe("trusted backend controls — inert APIs, no native source or brain execution", () => {
  it("renders initially inert collapsed settings and explains full native access distinctly from UI modules", () => {
    const api = host(), options = props(api), html = renderToStaticMarkup(<PluginBackendControls {...options} />);
    expect(html).toContain("Native AI backend modules"); expect(html).not.toContain("<details open");
    expect(html).toContain("app’s OS access"); expect(html).toContain("not a sandbox"); expect(html).toContain("Python source");
    expect(html).not.toContain("checked="); for (const method of Object.values(api)) expect(method).not.toHaveBeenCalled();
    const guide = renderToStaticMarkup(<PluginBackendSdkGuide />);
    for (const value of ["activate(ctx)", "on_brain(ctx, brain)", "around_request(ctx, call_next)", "ctx.worker_globals", "ctx.wrap", "not automatically undone", "no separate plugin approval"]) expect(guide).toContain(value);
    const author = renderToStaticMarkup(<PluginBackendAuthoring packageValue={options.packageValue} onChange={() => { throw new Error("Draft rendering is inert"); }} />);
    expect(author).toContain("Native backend Python"); expect(author).toContain("Branch settings example"); expect(author).toContain("Apply schema &amp; defaults to draft");
    expect(author).toContain("Adding or saving a draft never runs it");
  });

  it("loads only local exact-scope settings and makes no approval or configure call on mount", async () => {
    const { view, api, options, tree } = await mount();
    expect(api.inspect).toHaveBeenCalledExactlyOnceWith("brain-a", "my.plugin", HASH);
    expect(api.configure).not.toHaveBeenCalled(); expect(api.revoke).not.toHaveBeenCalled();
    expect(field(tree, "Enable Custom cognition").props.checked).toBe(false);
    expect(field(tree, "Use custom mode").props.checked).toBe(false);
    expect(field(tree, "My count").props.value).toBe("4"); expect(field(tree, "My count").props.step).toBe(1);
    expect(field(tree, "My weight").props.step).toBe("any"); expect(field(tree, "My name").props.value).toBe("Local");
    expect(field(tree, "My choice", "select").props.value).toBe("0");
    expect(text(tree)).toContain("All native modules are off"); view.render(options); view.unmount();
  });

  it("saves an enabled selection without native approval and compare-and-sets the inspected revision", async () => {
    const { view, api, options } = await mount(); let tree = view.render(options);
    check(field(tree, "Enable Custom cognition"), true); tree = view.render(options);
    expect(button(tree, "Save backend settings").props.disabled).toBe(false);
    expect(nodes(tree).some(node => node.props["aria-label"] === "Approve exact native backend code")).toBe(false);
    let complete!: (value: PluginBackendSnapshot) => void; api.configure.mockImplementation(() => new Promise(resolve => { complete = resolve; }));
    click(button(tree, "Save backend settings")); click(button(tree, "Save backend settings"));
    expect(api.configure).toHaveBeenCalledTimes(1); const request = api.configure.mock.calls[0]![0];
    expect(request).toMatchObject({ brainId: "brain-a", pluginId: "my.plugin", contentSha256: HASH, expectedRevision: 3,
      selections: [{ moduleId: "backend-custom", enabled: true, values: { customMode: false, count: 4, extra: { retained: true } } }] });
    expect(request).not.toHaveProperty("approveNativeCode");
    complete(snapshot({ revision: 4, nativeCodeApproved: true, selections: request.selections, effective: true })); await flush(); tree = view.render(options);
    expect(text(tree)).toContain("Enabled for native requests"); expect(button(tree, "Disable all native modules").props.disabled).toBe(false); view.unmount();
  });

  it("skips separate native approval for manually added packages but still waits for explicit module enable and save", async () => {
    const { view, api, options } = await mount(host(snapshot({ nativeCodeApprovalRequired: false }))); let tree = view.render(options);
    expect(nodes(tree).some(node => node.props["aria-label"] === "Approve exact native backend code")).toBe(false);
    expect(field(tree, "Enable Custom cognition").props.checked).toBe(false); expect(api.configure).not.toHaveBeenCalled();
    check(field(tree, "Enable Custom cognition"), true); tree = view.render(options);
    expect(button(tree, "Save backend settings").props.disabled).toBe(false); expect(api.configure).not.toHaveBeenCalled();
    api.configure.mockImplementation(async request => snapshot({ nativeCodeApprovalRequired: false, nativeCodeApproved: true, revision: 4, selections: request.selections, effective: true }));
    click(button(tree, "Save backend settings")); await flush(); tree = view.render(options);
    expect(api.configure).toHaveBeenCalledTimes(1); expect(api.configure.mock.calls[0]![0]).not.toHaveProperty("approveNativeCode");
    expect(api.configure.mock.calls[0]![0]).toMatchObject({ expectedRevision: 3, selections: [{ moduleId: "backend-custom", enabled: true }] });
    expect(text(tree)).toContain("Enabled for native requests"); expect(button(tree, "Disable all native modules").props.disabled).toBe(false); view.unmount();
  });

  it("disables manual native access without a review or valid draft and restores it only on a later explicit save", async () => {
    const initial = snapshot({ nativeCodeApprovalRequired: false, nativeCodeApproved: true, effective: true,
      selections: [{ moduleId: "backend-custom", enabled: true, values: packageValue().manifest.backendModules![0]!.defaults }] });
    const { view, api, options } = await mount(host(initial)); const onNotice = vi.fn(); options.onNotice = onNotice;
    let tree = view.render(options); change(field(tree, "Custom cognition settings JSON", "textarea"), "{invalid"); tree = view.render(options);
    api.revoke.mockResolvedValueOnce({ ...initial, revision: 4, nativeCodeApproved: false, effective: false,
      selections: initial.selections.map(selection => ({ ...selection, enabled: false })) });
    click(button(tree, "Disable all native modules")); await flush(); tree = view.render(options);
    expect(api.revoke).toHaveBeenCalledExactlyOnceWith("brain-a", "my.plugin", HASH, 3); expect(api.configure).not.toHaveBeenCalled();
    expect(onNotice).toHaveBeenCalledWith("Native modules disabled. Earlier mutations are not undone.");
    expect(nodes(tree).some(node => node.props["aria-label"] === "Approve exact native backend code")).toBe(false);
    expect(button(tree, "Save backend settings").props.disabled).toBe(false);
    click(button(tree, "Save backend settings")); await flush(); expect(api.configure.mock.calls[0]![0].expectedRevision).toBe(4);
    expect(api.configure.mock.calls[0]![0]).not.toHaveProperty("approveNativeCode"); view.unmount();
  });

  it("does not restore the removed approval gate when an older adapter omits its legacy flag", async () => {
    const incomplete = snapshot(); delete (incomplete as Partial<PluginBackendSnapshot>).nativeCodeApprovalRequired;
    const { view, api, options } = await mount(host(incomplete)); let tree = view.render(options);
    expect(nodes(tree).some(node => node.props["aria-label"] === "Approve exact native backend code")).toBe(false);
    check(field(tree, "Enable Custom cognition"), true); tree = view.render(options);
    expect(button(tree, "Save backend settings").props.disabled).toBe(false); click(button(tree, "Save backend settings")); await flush();
    expect(api.configure).toHaveBeenCalledTimes(1); expect(api.configure.mock.calls[0]![0]).not.toHaveProperty("approveNativeCode"); view.unmount();
  });

  it("round-trips schema controls and arbitrary nested JSON instead of limiting native behavior to presets", async () => {
    const { view, api, options } = await mount(); let tree = view.render(options);
    change(field(tree, "My count"), "9"); tree = view.render(options); change(field(tree, "My weight"), "0.25"); tree = view.render(options);
    change(field(tree, "My name"), "Custom training"); tree = view.render(options); change(field(tree, "My choice", "select"), "2"); tree = view.render(options);
    check(field(tree, "Use custom mode"), true); tree = view.render(options);
    const values = JSON.parse(field(tree, "Custom cognition settings JSON", "textarea").props.value as string) as Record<string, unknown>;
    expect(values).toMatchObject({ count: 9, weight: 0.25, name: "Custom training", choice: { nested: true }, customMode: true, extra: { retained: true } });
    values.myOwnMode = { algorithm: "not-a-built-in-mode", stages: [1, 2] };
    change(field(tree, "Custom cognition settings JSON", "textarea"), JSON.stringify(values)); tree = view.render(options);
    click(button(tree, "Save backend settings")); await flush();
    expect(api.configure.mock.calls[0]![0].selections[0]!.values.myOwnMode).toEqual(values.myOwnMode);
    expect(api.configure.mock.calls[0]![0]).not.toHaveProperty("approveNativeCode"); view.unmount();
  });

  it("preserves invalid settings text and blocks saving it without blocking disable", async () => {
    const initial = snapshot({ nativeCodeApproved: true, effective: true,
      selections: [{ moduleId: "backend-custom", enabled: true, values: packageValue().manifest.backendModules![0]!.defaults }] });
    const { view, api, options } = await mount(host(initial)); let tree = view.render(options);
    change(field(tree, "Custom cognition settings JSON", "textarea"), "{not valid"); tree = view.render(options);
    click(button(tree, "Save backend settings")); await flush(); tree = view.render(options);
    expect(api.configure).not.toHaveBeenCalled(); expect(field(tree, "Custom cognition settings JSON", "textarea").props.value).toBe("{not valid");
    click(button(tree, "Disable all native modules")); click(button(tree, "Disable all native modules")); await flush();
    expect(api.revoke).toHaveBeenCalledExactlyOnceWith("brain-a", "my.plugin", HASH, 3);
    expect(text(view.render(options))).toContain("All native modules are off"); view.unmount();
  });

  it("does not reuse prior settings after version changes or accept responses for the wrong owner", async () => {
    const { view, api, options } = await mount(host(snapshot({ nativeCodeApproved: true }))); let tree = view.render(options);
    const staleSave = button(tree, "Save backend settings");
    const nextHash = "c".repeat(64), next = { ...options, entry: { ...options.entry, activeContentSha256: nextHash, revision: 4 }, access: { ...access(), contentSha256: nextHash } };
    api.inspect.mockResolvedValueOnce(snapshot({ contentSha256: nextHash })); view.render(next); await flush(); tree = view.render(next);
    click(staleSave); await flush(); expect(api.configure).not.toHaveBeenCalled();
    expect(field(tree, "Enable Custom cognition").props.checked).toBe(false);
    expect(backendSnapshotMatches(snapshot(), "other-brain", "my.plugin", HASH)).toBe(false);
    api.inspect.mockResolvedValueOnce(snapshot({ brainId: "wrong-brain", contentSha256: nextHash })); click(button(tree, "Reload backend settings")); await flush(); tree = view.render(next);
    expect(text(tree)).toContain("does not belong to this exact instance"); expect(button(tree, "Save backend settings").props.disabled).toBe(true); view.unmount();
  });

  it("ignores old reads, old writes and old-adapter callbacks after an owner switch or unmount", async () => {
    const slow = host(); let finishRead!: (value: PluginBackendSnapshot) => void;
    slow.inspect.mockImplementation(() => new Promise(resolve => { finishRead = resolve; })); const view = new View(), old = props(slow); view.render(old);
    const fresh = host(snapshot({ brainId: "brain-b", nativeCodeApproved: true })), next = { ...props(fresh), brainId: "brain-b", access: { ...access(), brainId: "brain-b" } };
    view.render(next); await flush(); finishRead(snapshot()); await flush(); let tree = view.render(next);
    expect(text(tree)).toContain("All native modules are off"); expect(field(tree, "Enable Custom cognition").props.disabled).toBe(false);
    let finishWrite!: (value: PluginBackendSnapshot) => void; fresh.configure.mockImplementation(() => new Promise(resolve => { finishWrite = resolve; }));
    const oldSave = button(tree, "Save backend settings"), oldReload = button(tree, "Reload backend settings"), inspected = fresh.inspect.mock.calls.length;
    click(oldSave); const writesBefore = view.writes; view.unmount(); click(oldSave); click(oldReload);
    finishWrite(snapshot({ brainId: "brain-b", nativeCodeApproved: true, revision: 4 })); await flush(); expect(view.writes).toBe(writesBefore);
    expect(fresh.configure).toHaveBeenCalledTimes(1); expect(fresh.inspect).toHaveBeenCalledTimes(inspected);
    expect(fresh.revoke).not.toHaveBeenCalled();
  });

  it("can store dormant selections without bypassing existing package access", async () => {
    const { view, api, options } = await mount(); const dormant = { ...options, entry: { ...entry(), enabled: false, revision: 3 }, access: { ...access(), enabled: false, revision: 3 } };
    view.render(dormant); await flush(); let tree = view.render(dormant);
    check(field(tree, "Enable Custom cognition"), true); tree = view.render(dormant);
    api.configure.mockImplementation(async request => snapshot({ revision: 4, nativeCodeApproved: true, effective: false, selections: request.selections }));
    click(button(tree, "Save backend settings")); await flush(); tree = view.render(dormant);
    expect(api.configure).toHaveBeenCalledTimes(1); expect(text(tree)).toContain("native execution is not currently effective");
    expect(text(tree)).toContain("Enable this exact package globally and for this instance"); view.unmount();
  });

  it("refreshes only relevant plugin/instance events and unsubscribes owned listeners", async () => {
    const api = host(), view = new View(); let listener!: Parameters<PluginsApi["onEvent"]>[0]; const unsubscribe = vi.fn();
    const pluginsApi = { onEvent: vi.fn((callback: typeof listener) => { listener = callback; return unsubscribe; }) };
    const options = { ...props(api), pluginsApi }; view.render(options); await flush(); view.render(options);
    listener({ type: "instance", brainId: "unrelated", pluginId: "my.plugin", contentSha256: HASH, catalogRevision: 2, at: "2026-10-25T00:00:00Z" }); await flush(); expect(api.inspect).toHaveBeenCalledTimes(1);
    listener({ type: "instance", brainId: "brain-a", pluginId: "my.plugin", contentSha256: HASH, catalogRevision: 2, at: "2026-10-25T00:00:00Z" }); await flush(); expect(api.inspect).toHaveBeenCalledTimes(2);
    view.unmount(); expect(unsubscribe).toHaveBeenCalledTimes(1);
  });

  it("edits Python and settings schema as draft data only, requiring an explicit JSON apply", () => {
    let current = newPluginAuthoringPackage(); const publish = vi.fn((value: typeof current) => { current = value; });
    const view = new View(), render = () => view.renderDraft({ packageValue: current, onChange: publish });
    let tree = render(); click(button(tree, "+ Custom backend")); tree = render(); tree = render();
    expect(current.manifest.backendModules).toHaveLength(1);
    const source = "def around_request(ctx, call_next):\n    return call_next()\n# authored, not executed";
    change(field(tree, "Native backend Python", "textarea"), source); tree = render();
    expect(current.manifest.backendModules![0]!.source).toBe(source);
    const before = publish.mock.calls.length;
    change(field(tree, "Backend settings schema", "textarea"), "{broken"); tree = render();
    click(button(tree, "Apply schema & defaults to draft")); tree = render(); expect(publish).toHaveBeenCalledTimes(before);
    expect(text(tree)).toContain("JSON");
    change(field(tree, "Backend settings schema", "textarea"), JSON.stringify({ type: "object", properties: { ownMode: { type: "boolean" } }, additionalProperties: false })); tree = render();
    change(field(tree, "Backend default settings", "textarea"), '{"ownMode":false}'); tree = render();
    expect(current.manifest.backendModules![0]!.defaults).toEqual({ customMode: false });
    click(button(tree, "Apply schema & defaults to draft")); tree = render();
    expect(current.manifest.backendModules![0]!.defaults).toEqual({ ownMode: false });
    click(button(tree, "+ Recall experiment")); tree = render(); tree = render(); expect(current.manifest.backendModules).toHaveLength(2);
    click(button(tree, "Remove backend module from draft")); tree = render(); expect(current.manifest.backendModules).toHaveLength(1);
    expect(current.manifest.backendModules![0]!.source).toBe(source); view.unmount();
  });
});
