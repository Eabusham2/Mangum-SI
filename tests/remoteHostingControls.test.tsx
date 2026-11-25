import React, { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { RemoteHostHealth, RemoteHostProfile, RemoteHostingApi, RemoteHostingContext } from "../src/shared/remoteHosting";
import type { DeviceResourceSettings } from "../src/shared/deviceResources";
import { GroqOnlineControls, RemoteHostingControls, remoteHostEndpointAllowed } from "../src/renderer/src/RemoteHostingControls";
import { ExternalAdvicePanel } from "../src/renderer/src/ExternalAdvicePanel";
import type { ExternalAdviceApi } from "../src/shared/externalAdvice";
import { DeviceAllocationSelector } from "../src/renderer/src/DeviceAllocationSelector";
import { deviceTopologyFixture } from "./fixtures/deviceResourceTopology";

const hooks = vi.hoisted(() => ({ active: undefined as undefined | {
  useState(initial: unknown): [unknown, (value: unknown) => void]; useRef(initial: unknown): { current: unknown };
  useEffect(effect: () => void | (() => void), dependencies?: readonly unknown[]): void;
  useCallback(callback: unknown, dependencies: readonly unknown[]): unknown; useId(): string;
} }));
vi.mock("react", async original => {
  const actual = await original<typeof import("react")>();
  return { ...actual,
    useState: (initial: unknown) => hooks.active ? hooks.active.useState(initial) : actual.useState(initial),
    useRef: (initial: unknown) => hooks.active ? hooks.active.useRef(initial) : actual.useRef(initial),
    useEffect: (effect: () => void | (() => void), dependencies?: readonly unknown[]) => hooks.active ? hooks.active.useEffect(effect, dependencies) : actual.useEffect(effect, dependencies),
    useCallback: (callback: unknown, dependencies: readonly unknown[]) => hooks.active ? hooks.active.useCallback(callback, dependencies) : actual.useCallback(callback as () => unknown, dependencies),
    useId: () => hooks.active ? hooks.active.useId() : actual.useId()
  };
});
const same = (a?: readonly unknown[], b?: readonly unknown[]) => Boolean(a && b && a.length === b.length && a.every((value, index) => Object.is(value, b[index])));
class View {
  private cursor = 0; private values = new Map<number, unknown>();
  private effects = new Map<number, { dependencies?: readonly unknown[]; cleanup?: void | (() => void) }>();
  private pending: Array<() => void> = []; writes = 0;
  useState(initial: unknown): [unknown, (value: unknown) => void] {
    const slot = this.cursor++; if (!this.values.has(slot)) this.values.set(slot, typeof initial === "function" ? (initial as () => unknown)() : initial);
    return [this.values.get(slot), value => { this.writes++; this.values.set(slot, typeof value === "function" ? (value as (before: unknown) => unknown)(this.values.get(slot)) : value); }];
  }
  useRef(initial: unknown): { current: unknown } { const slot = this.cursor++; if (!this.values.has(slot)) this.values.set(slot, { current: initial }); return this.values.get(slot) as { current: unknown }; }
  useId(): string { const slot = this.cursor++; if (!this.values.has(slot)) this.values.set(slot, `remote-hosting-test-${slot}`); return this.values.get(slot) as string; }
  useCallback(callback: unknown, dependencies: readonly unknown[]): unknown {
    const slot = this.cursor++, prior = this.values.get(slot) as { callback: unknown; dependencies: readonly unknown[] } | undefined;
    if (!prior || !same(prior.dependencies, dependencies)) this.values.set(slot, { callback, dependencies });
    return (this.values.get(slot) as { callback: unknown }).callback;
  }
  useEffect(effect: () => void | (() => void), dependencies?: readonly unknown[]) {
    const slot = this.cursor++, prior = this.effects.get(slot); if (prior && same(prior.dependencies, dependencies)) return;
    this.pending.push(() => { if (typeof prior?.cleanup === "function") prior.cleanup(); this.effects.set(slot, { dependencies, cleanup: effect() }); });
  }
  render<P>(component: (props: P) => ReactNode, props: P): ReactNode {
    this.cursor = 0; hooks.active = this; let value: ReactNode;
    try { value = component(props); } finally { hooks.active = undefined; }
    const effects = this.pending; this.pending = []; effects.forEach(effect => effect()); return value;
  }
  unmount() { this.effects.forEach(effect => { if (typeof effect.cleanup === "function") effect.cleanup(); }); this.effects.clear(); }
}
function nodes(tree: ReactNode): ReactElement<Record<string, unknown>>[] {
  if (Array.isArray(tree)) return tree.flatMap(nodes); if (!isValidElement(tree)) return [];
  return [tree as ReactElement<Record<string, unknown>>, ...nodes((tree.props as { children?: ReactNode }).children)];
}
function text(tree: ReactNode): string {
  if (typeof tree === "string" || typeof tree === "number") return String(tree);
  if (Array.isArray(tree)) return tree.map(text).join(""); return isValidElement(tree) ? text((tree.props as { children?: ReactNode }).children) : "";
}
function find(tree: ReactNode, type: string, match: (props: Record<string, unknown>) => boolean = () => true) {
  const value = nodes(tree).find(node => node.type === type && match(node.props)); expect(value).toBeDefined(); return value!;
}
const button = (tree: ReactNode, label: string) => find(tree, "button", props => text(props.children as ReactNode) === label);
const field = (tree: ReactNode, label: string, type = "input") => find(tree, type, props => props["aria-label"] === label);
const click = (node: ReactElement<Record<string, unknown>>) => (node.props.onClick as () => void)();
const change = (node: ReactElement<Record<string, unknown>>, value: string) => (node.props.onChange as (event: { currentTarget: { value: string } }) => void)({ currentTarget: { value } });
const submit = (tree: ReactNode) => (find(tree, "form").props.onSubmit as (event: { preventDefault(): void }) => void)({ preventDefault: vi.fn() });
const flush = async () => { for (let step = 0; step < 16; step++) await Promise.resolve(); };
const profile = (patch: Partial<RemoteHostProfile> = {}): RemoteHostProfile => ({ id: "host-a", name: "GPU server", endpoint: "https://gpu.example.invalid", revision: 3, hasCredential: true, ...patch });
const health: RemoteHostHealth = { format: "omni-full-host", version: 1, protocolVersion: 1, appVersion: "2.0.0", hostName: "rental-node", capabilities: ["full-studio-backend", "server-resource-allocation"] };
function host(entries = [profile()], context: RemoteHostingContext = { mode: "local" }) {
  return { context: vi.fn<RemoteHostingApi["context"]>(async () => context), list: vi.fn<RemoteHostingApi["list"]>(async () => entries),
    save: vi.fn<RemoteHostingApi["save"]>(async request => profile({ id: request.id ?? "host-new", name: request.name, endpoint: request.endpoint, revision: (request.expectedRevision ?? 0) + 1, hasCredential: Boolean(request.token) || entries.some(entry => entry.id === request.id && entry.hasCredential) })),
    remove: vi.fn<RemoteHostingApi["remove"]>(async () => undefined), check: vi.fn<RemoteHostingApi["check"]>(async () => health), open: vi.fn<RemoteHostingApi["open"]>(async () => undefined) };
}
async function mounted(api = host(), extra: Partial<React.ComponentProps<typeof RemoteHostingControls>> = {}) {
  const view = new View(), props = { api, ...extra }, render = () => view.render(RemoteHostingControls, props);
  render(); await flush(); return { view, api, props, render, tree: render() };
}
function chooseServer(render: () => ReactNode) { change(field(render(), "Execution host location", "select"), "remote"); return render(); }

describe("remote hosting controls — inert host APIs, no server, provider or brain", () => {
  it("keeps static and missing-runtime rendering inert without replacing local controls", () => {
    const api = host(), html = renderToStaticMarkup(<RemoteHostingControls api={api} />);
    expect(html).toContain("This device"); expect(html).toContain("Server or accelerator rental"); expect(html).not.toContain("Copy to server");
    Object.values(api).forEach(method => expect(method).not.toHaveBeenCalled());
    expect(renderToStaticMarkup(<RemoteHostingControls />)).toBe("");
  });
  it("reads local settings once and performs no connection, save or handoff when merely selecting a host", async () => {
    const { api, view, render } = await mounted(host([profile(), profile({ id: "host-b", name: "Other server" })]));
    expect(api.context).toHaveBeenCalledTimes(1); expect(api.list).toHaveBeenCalledTimes(1);
    chooseServer(render); change(field(render(), "Saved Omni server", "select"), "host-b"); render();
    expect(api.check).not.toHaveBeenCalled(); expect(api.open).not.toHaveBeenCalled(); expect(api.save).not.toHaveBeenCalled(); view.unmount();
  });
  it("saves new connections only on submit, clears the write-only token and never automatically connects", async () => {
    const { api, view, render } = await mounted(host([])); chooseServer(render); click(button(render(), "Add server")); render();
    change(field(render(), "Server connection name"), "My rental"); render(); change(field(render(), "Server address"), "https://rental.example.invalid"); render();
    change(field(render(), "Server access token"), "fixture-private-token"); render(); expect(api.save).not.toHaveBeenCalled();
    submit(render()); submit(render()); await flush(); const tree = render();
    expect(api.save).toHaveBeenCalledExactlyOnceWith({ name: "My rental", endpoint: "https://rental.example.invalid", token: "fixture-private-token" });
    expect(api.check).not.toHaveBeenCalled(); expect(api.open).not.toHaveBeenCalled(); expect(text(tree)).not.toContain("fixture-private-token");
    click(button(tree, "Edit connection")); render(); expect(field(render(), "Server access token").props.value).toBe(""); view.unmount();
  });
  it("edits the exact connection revision, preserves omitted tokens and requires a new token for a changed address", async () => {
    const { api, view, render } = await mounted(); chooseServer(render); click(button(render(), "Edit connection")); render(); submit(render()); await flush(); render();
    expect(api.save.mock.calls[0]![0]).toMatchObject({ id: "host-a", expectedRevision: 3 }); expect(api.save.mock.calls[0]![0]).not.toHaveProperty("token");
    click(button(render(), "Edit connection")); render(); change(field(render(), "Server address"), "https://changed.example.invalid"); render();
    expect(field(render(), "Server access token").props.required).toBe(true); expect(button(render(), "Save server connection").props.disabled).toBe(true);
    submit(render()); expect(api.save).toHaveBeenCalledTimes(1); change(field(render(), "Server access token"), "new-host-token"); render(); submit(render()); await flush();
    expect(api.save.mock.calls[1]![0]).toMatchObject({ id: "host-a", expectedRevision: 4, endpoint: "https://changed.example.invalid", token: "new-host-token" }); view.unmount();
  });
  it("permits HTTPS and loopback HTTP but rejects credential, query and non-loopback plaintext endpoints", () => {
    for (const endpoint of ["https://gpu.example.invalid", "https://192.0.2.1:8443/base", "http://localhost:9000", "http://127.0.0.1:9000", "http://[::1]:9000"]) expect(remoteHostEndpointAllowed(endpoint)).toBe(true);
    for (const endpoint of ["http://192.0.2.1", "ftp://host.invalid", "https://user:secret@host.invalid", "https://host.invalid?token=secret", "https://host.invalid#secret", "not-a-url"]) expect(remoteHostEndpointAllowed(endpoint)).toBe(false);
  });
  it("checks a connection only on request and never displays backend errors that might echo a token", async () => {
    const { api, view, render } = await mounted(); chooseServer(render);
    api.check.mockRejectedValueOnce(new Error("PROVIDER ECHO private-token")); click(button(render(), "Check connection")); await flush();
    expect(text(render())).toContain("Could not connect to this Omni server"); expect(text(render())).not.toContain("PROVIDER ECHO");
    click(button(render(), "Check connection")); await flush(); expect(api.check).toHaveBeenCalledTimes(2); expect(text(render())).toContain("rental-node");
    expect(text(render())).toContain("No brain was loaded"); expect(api.open).not.toHaveBeenCalled(); view.unmount();
  });
  it("copies only the explicit existing brain and retains the original, with a single handoff call", async () => {
    const { api, view, render } = await mounted(host(), { brainId: "local-brain", page: "rcc" }); const tree = chooseServer(render);
    expect(text(tree)).toContain("Unload this brain first"); expect(text(tree)).toContain("original stays on this device");
    let finish!: () => void; api.open.mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    click(button(tree, "Copy to server & open")); click(button(tree, "Copy to server & open"));
    expect(api.open).toHaveBeenCalledExactlyOnceWith({ hostId: "host-a", copyLocalBrainId: "local-brain", page: "rcc" });
    finish(); await flush(); expect(text(render())).toContain("original remains on this device"); view.unmount();
  });
  it("opens fresh setup and an existing host library through separate explicit actions", async () => {
    const { api, view, render } = await mounted(host(), { page: "build" }); chooseServer(render);
    click(button(render(), "Continue setup on server")); await flush(); expect(api.open).toHaveBeenLastCalledWith({ hostId: "host-a", page: "build" });
    click(button(render(), "Open server library")); await flush(); expect(api.open).toHaveBeenLastCalledWith({ hostId: "host-a", page: "library" }); view.unmount();
    const library = await mounted(host(), { page: "library" }); const tree = chooseServer(library.render);
    expect(nodes(tree).some(node => node.type === "button" && text(node.props.children as ReactNode) === "Continue setup on server")).toBe(false);
    click(button(tree, "Open server library")); await flush(); expect(library.api.open).toHaveBeenCalledExactlyOnceWith({ hostId: "host-a", page: "library" }); library.view.unmount();
  });
  it("uses a server banner in hosted windows and never offers a toggle that silently switches computation locally", async () => {
    const api = host([], { mode: "remote", host: profile(), brainId: "server-brain", page: "rcc" }); const { view, render } = await mounted(api, { brainId: "server-brain" });
    const tree = render(); expect(text(tree)).toContain("RAM, accelerators and storage below belong to this server"); expect(text(tree)).toContain("This brain stays on this host");
    expect(nodes(tree).some(node => node.props["aria-label"] === "Execution host location")).toBe(false); expect(api.open).not.toHaveBeenCalled();
    click(button(tree, "Open server library")); await flush(); expect(api.open).toHaveBeenCalledExactlyOnceWith({ hostId: "host-a", page: "library" }); view.unmount();
  });
  it("removes only the confirmed saved connection with CAS, without deleting remote brains", async () => {
    const { api, view, render } = await mounted(); chooseServer(render); click(button(render(), "Remove connection")); render();
    expect(api.remove).not.toHaveBeenCalled(); expect(text(render())).toContain("Brains and data on the server are not deleted");
    click(button(render(), "Confirm remove connection")); await flush(); expect(api.remove).toHaveBeenCalledExactlyOnceWith("host-a", 3); expect(text(render())).toContain("No servers saved yet");
    expect(api.open).not.toHaveBeenCalled(); view.unmount();
  });
  it("ignores stale adapter/owner results and old handlers after unmount", async () => {
    const old = host(); let finish!: (context: RemoteHostingContext) => void; old.context.mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    const view = new View(), prior = { api: old, brainId: "brain-old" }; view.render(RemoteHostingControls, prior);
    const fresh = host([profile({ name: "Current host" })]), props = { api: fresh, brainId: "brain-new" }; view.render(RemoteHostingControls, props); await flush();
    finish({ mode: "remote", host: profile({ name: "Late wrong server" }) }); await flush();
    const render = () => view.render(RemoteHostingControls, props); let tree = chooseServer(render); expect(text(tree)).not.toContain("Late wrong server");
    let checked!: (value: RemoteHostHealth) => void; fresh.check.mockImplementation(() => new Promise(resolve => { checked = resolve; }));
    const oldOpen = button(tree, "Open server library"); click(button(tree, "Check connection")); const writes = view.writes; view.unmount(); click(oldOpen);
    checked(health); await flush(); expect(view.writes).toBe(writes); expect(fresh.open).not.toHaveBeenCalled();
  });
  it("does not assume local execution when its hosting context cannot be read", async () => {
    const api = host(); api.context.mockRejectedValueOnce(new Error("internal token must not show")); const { view, render } = await mounted(api);
    expect(text(render())).toContain("Could not read hosting settings"); expect(text(render())).not.toContain("internal token");
    expect(field(render(), "Execution host location", "select").props.disabled).toBe(true); expect(api.open).not.toHaveBeenCalled(); view.unmount();
  });
});

describe("explicit Groq online entry — inert UI only", () => {
  it("opens app-wide model connections only after a click, without dispatching a provider", () => {
    const dispatch = vi.fn(() => { throw new Error("UI entry dispatched provider work"); });
    const api = { settings: dispatch } as unknown as ExternalAdviceApi;
    const view = new View(), props = { brainId: "brain-one", api };
    const render = () => view.render(GroqOnlineControls, props);
    expect(nodes(render()).some(node => node.type === ExternalAdvicePanel)).toBe(false);
    const dispatchEvent = vi.fn(), original = globalThis.window;
    try {
      globalThis.window = { dispatchEvent } as unknown as Window & typeof globalThis;
      click(button(render(), "Model connections"));
      expect(dispatchEvent).toHaveBeenCalledWith(expect.objectContaining({ type: "omni-open-model-connections" }));
    } finally { globalThis.window = original; }
    expect(dispatch).not.toHaveBeenCalled();
    expect(nodes(render()).some(node => node.type === ExternalAdvicePanel)).toBe(false);
    view.unmount();
  });
  it("makes app-wide setup available before creating a brain and honors the parent disabled state", () => {
    const view = new View(), api = {} as ExternalAdviceApi;
    const empty = view.render(GroqOnlineControls, { api });
    expect(button(empty, "Model connections").props.disabled).toBe(false);
    expect(text(empty)).not.toContain("Create or select a brain first");
    const disabled = view.render(GroqOnlineControls, { api, brainId: "one", disabled: true });
    expect(button(disabled, "Model connections").props.disabled).toBe(true);
    expect(nodes(disabled).some(node => node.type === ExternalAdvicePanel)).toBe(false);
    view.unmount();
  });
});

const settings = (): DeviceResourceSettings => ({ version: 1, allocations: [], allowStorageSpill: true, autoIncreaseStorage: false, storageDirectories: [] });
function catalog() { return { deviceTopology: vi.fn(async () => deviceTopologyFixture()), selectSpillPools: vi.fn(async (_brainId?: string) => ({ selectionId: "local-selection", directories: ["/local/only"] })),
  configureSpillPools: vi.fn(async (_request: { brainId?: string; directories: string[] }) => ({ selectionId: "server-selection", directories: ["/server/authorized"] })) }; }
describe("host-owned spill folder selection — inert topology APIs, no file dialogs or filesystem", () => {
  it("keeps the local native picker unchanged", async () => {
    const view = new View(), api = catalog(), onChange = vi.fn(), props = { catalog: api, settings: settings(), ramMode: "auto" as const, ramPercent: 65, onChange, hostingContext: { mode: "local" as const } };
    const render = () => view.render(DeviceAllocationSelector, props); render(); await flush(); const tree = render();
    click(button(tree, "Select spill drives or folders…")); click(button(tree, "Select spill drives or folders…")); await flush();
    expect(api.selectSpillPools).toHaveBeenCalledExactlyOnceWith(undefined); expect(api.configureSpillPools).not.toHaveBeenCalled();
    expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ storageDirectories: ["/local/only"] }), "local-selection"); view.unmount();
  });
  it("authorizes typed server paths only on Apply and never invokes the client picker", async () => {
    const view = new View(), api = catalog(), onChange = vi.fn(), props = { catalog: api, brainId: "server-brain", settings: settings(), ramMode: "auto" as const, ramPercent: 65, onChange, hostingContext: { mode: "remote" as const, host: profile() } };
    const render = () => view.render(DeviceAllocationSelector, props); render(); await flush(); render(); click(button(render(), "Edit server spill folders…")); render();
    change(field(render(), "Server spill folders", "textarea"), "/server/one\n/server/two\n/server/one"); render(); expect(api.configureSpillPools).not.toHaveBeenCalled();
    click(button(render(), "Apply server folders")); click(button(render(), "Apply server folders")); await flush();
    expect(api.configureSpillPools).toHaveBeenCalledExactlyOnceWith({ brainId: "server-brain", directories: ["/server/one", "/server/two"] });
    expect(api.selectSpillPools).not.toHaveBeenCalled(); expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ storageDirectories: ["/server/authorized"] }), undefined); view.unmount();
  });
  it("blocks folder selection if remote context is unknown or the server configure API is missing", async () => {
    const view = new View(), api = catalog(), hostingApi = { context: vi.fn<RemoteHostingApi["context"]>(async () => { throw new Error("unavailable"); }) }, onChange = vi.fn();
    const props = { catalog: api, settings: settings(), ramMode: "auto" as const, ramPercent: 65, onChange, hostingApi };
    view.render(DeviceAllocationSelector, props); await flush(); let tree = view.render(DeviceAllocationSelector, props); click(button(tree, "Select spill drives or folders…")); await flush();
    expect(api.selectSpillPools).not.toHaveBeenCalled(); expect(text(tree)).toContain("Hosting location is unavailable");
    const noConfigure = { ...props, catalog: { deviceTopology: api.deviceTopology, selectSpillPools: api.selectSpillPools }, hostingContext: { mode: "remote" as const, host: profile() } };
    view.render(DeviceAllocationSelector, noConfigure); await flush(); tree = view.render(DeviceAllocationSelector, noConfigure); click(button(tree, "Edit server spill folders…"));
    expect(api.selectSpillPools).not.toHaveBeenCalled(); expect(api.configureSpillPools).not.toHaveBeenCalled(); expect(text(tree)).toContain("No local folders will be selected instead"); view.unmount();
  });
  it("ignores late server authorizations after an instance/API change or unmount", async () => {
    const view = new View(), api = catalog(), onChange = vi.fn(); let finish!: (selection: { selectionId: string; directories: string[] }) => void;
    api.configureSpillPools.mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    const props = { catalog: api, brainId: "old-brain", settings: settings(), ramMode: "auto" as const, ramPercent: 65, onChange, hostingContext: { mode: "remote" as const, host: profile() } };
    const render = () => view.render(DeviceAllocationSelector, props); render(); await flush(); render(); click(button(render(), "Edit server spill folders…")); render();
    click(button(render(), "Apply server folders")); const current = { ...props, brainId: "current-brain", catalog: catalog() }; view.render(DeviceAllocationSelector, current); await flush(); view.render(DeviceAllocationSelector, current);
    finish({ selectionId: "late-old-selection", directories: ["/late/old"] }); await flush(); expect(onChange).not.toHaveBeenCalled(); view.unmount();
  });
});
