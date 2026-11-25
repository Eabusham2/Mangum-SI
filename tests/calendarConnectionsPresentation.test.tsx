import React, { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { CalendarConnection, CalendarConnectionSave, CalendarConnectionsApi } from "../src/shared/calendar";
import { CalendarConnectionsPanel } from "../src/renderer/src/CalendarConnectionsPanel";

const hooks = vi.hoisted(() => ({ current: undefined as undefined | {
  useState(initial: unknown): [unknown, (value: unknown) => void];
  useRef(initial: unknown): { current: unknown };
  useEffect(effect: () => void | (() => void), dependencies?: readonly unknown[]): void;
} }));
vi.mock("react", async original => {
  const actual = await original<typeof import("react")>();
  return { ...actual,
    useState: (initial: unknown) => hooks.current ? hooks.current.useState(initial) : actual.useState(initial),
    useRef: (initial: unknown) => hooks.current ? hooks.current.useRef(initial) : actual.useRef(initial),
    useEffect: (effect: () => void | (() => void), dependencies?: readonly unknown[]) => hooks.current ? hooks.current.useEffect(effect, dependencies) : actual.useEffect(effect, dependencies)
  };
});
vi.mock("../src/renderer/src/WorkspaceDomScope", () => ({ useWorkspaceDomIds: () => (id: string) => `calendar-test-${id}` }));

class PanelHarness {
  private cursor = 0;
  private readonly state = new Map<number, unknown>();
  private readonly effects = new Map<number, { dependencies?: readonly unknown[]; cleanup?: void | (() => void) }>();
  private pending: Array<() => void> = [];
  useState(initial: unknown): [unknown, (value: unknown) => void] {
    const position = this.cursor++;
    if (!this.state.has(position)) this.state.set(position, typeof initial === "function" ? (initial as () => unknown)() : initial);
    return [this.state.get(position), value => this.state.set(position, typeof value === "function" ? (value as (before: unknown) => unknown)(this.state.get(position)) : value)];
  }
  useRef(initial: unknown): { current: unknown } {
    const position = this.cursor++;
    if (!this.state.has(position)) this.state.set(position, { current: initial });
    return this.state.get(position) as { current: unknown };
  }
  useEffect(effect: () => void | (() => void), dependencies?: readonly unknown[]): void {
    const position = this.cursor++, before = this.effects.get(position);
    if (before && dependencies && before.dependencies && dependencies.length === before.dependencies.length && dependencies.every((value, index) => Object.is(value, before.dependencies![index]))) return;
    this.pending.push(() => {
      if (typeof before?.cleanup === "function") before.cleanup();
      this.effects.set(position, { dependencies, cleanup: effect() });
    });
  }
  render(api?: CalendarConnectionsApi): ReactNode {
    this.cursor = 0; hooks.current = this;
    let tree: ReactNode;
    try { tree = CalendarConnectionsPanel({ api }); } finally { hooks.current = undefined; }
    const pending = this.pending; this.pending = []; for (const effect of pending) effect();
    return tree;
  }
  unmount(): void { for (const effect of this.effects.values()) if (typeof effect.cleanup === "function") effect.cleanup(); this.effects.clear(); this.state.clear(); }
}
function nodes(tree: ReactNode): ReactElement<Record<string, unknown>>[] {
  if (Array.isArray(tree)) return tree.flatMap(nodes);
  if (!isValidElement(tree)) return [];
  return [tree as ReactElement<Record<string, unknown>>, ...nodes((tree.props as { children?: ReactNode }).children)];
}
function textOf(tree: ReactNode): string {
  if (typeof tree === "string" || typeof tree === "number") return String(tree);
  if (Array.isArray(tree)) return tree.map(textOf).join("");
  return isValidElement(tree) ? textOf((tree.props as { children?: ReactNode }).children) : "";
}
function find(tree: ReactNode, type: string, predicate: (props: Record<string, unknown>) => boolean = () => true) {
  const value = nodes(tree).find(node => node.type === type && predicate(node.props)); expect(value).toBeDefined(); return value!;
}
const button = (tree: ReactNode, label: string) => find(tree, "button", props => textOf(props.children as ReactNode) === label);
const input = (tree: ReactNode, name: string) => find(tree, "input", props => props.name === `calendar-${name}`);
const click = (node: ReactElement<Record<string, unknown>>) => (node.props.onClick as () => void)();
const change = (node: ReactElement<Record<string, unknown>>, value: string) => (node.props.onChange as (event: { currentTarget: { value: string } }) => void)({ currentTarget: { value } });
const check = (node: ReactElement<Record<string, unknown>>, checked: boolean) => (node.props.onChange as (event: { currentTarget: { checked: boolean } }) => void)({ currentTarget: { checked } });
function checkbox(tree: ReactNode, label: string) { return find(find(tree, "label", props => textOf(props.children as ReactNode) === label), "input"); }
const submit = (tree: ReactNode) => (find(tree, "form").props.onSubmit as (event: { preventDefault(): void }) => void)({ preventDefault: vi.fn() });
const flush = async () => { for (let count = 0; count < 10; count++) await Promise.resolve(); };
const entry = (changes: Partial<CalendarConnection> = {}): CalendarConnection => ({ id: "personal-calendar", revision: 3, provider: "google", label: "Personal calendar",
  enabled: true, readOnly: true, clientId: "registered-client", connected: false, credentialPersistence: "encrypted", ...changes });
function saved(request: CalendarConnectionSave): CalendarConnection {
  return { id: request.id, revision: request.expectedRevision + 1, provider: request.provider, label: request.label, enabled: request.enabled, readOnly: request.readOnly,
    clientId: request.clientId, endpoint: request.endpoint, username: request.username, connected: false, credentialPersistence: "encrypted" };
}
function hostApi(initial: CalendarConnection[] = []) {
  return { list: vi.fn(async () => structuredClone(initial)), save: vi.fn<CalendarConnectionsApi["save"]>(async request => saved(request)),
    connect: vi.fn<CalendarConnectionsApi["connect"]>(async (id, revision) => entry({ id, revision: revision + 1, connected: true })), cancelConnect: vi.fn(async (_id: string) => undefined),
    disconnect: vi.fn<CalendarConnectionsApi["disconnect"]>(async (id, revision) => entry({ id, revision: revision + 1, connected: false })), remove: vi.fn(async (_id: string, _revision: number) => undefined) };
}
async function mounted(host = hostApi()) { const view = new PanelHarness(); view.render(host); await flush(); return { view, host, tree: view.render(host) }; }

describe("calendar connection settings — inert native API fixtures, no provider or brain", () => {
  it("keeps static rendering collapsed and inert with provider setup under help", () => {
    const host = hostApi(), html = renderToStaticMarkup(<CalendarConnectionsPanel api={host} />);
    expect(html).toContain('id="calendar-test-calendar-connections"'); expect(html).toContain("Calendars"); expect(html).not.toContain("<details open");
    for (const text of ["Connection setup", "Desktop app OAuth client", "mobile/desktop public client", "app-specific password", "main Apple password", "does not grant that permission"]) expect(html).toContain(text);
    for (const method of Object.values(host)) expect(method).not.toHaveBeenCalled();
    expect(renderToStaticMarkup(<CalendarConnectionsPanel />)).toBe("");
  });
  it("reads only the local connection list on mount and does not sign in automatically", async () => {
    const { host, view, tree } = await mounted(hostApi([entry()]));
    expect(host.list).toHaveBeenCalledTimes(1); expect(textOf(tree)).toContain("Personal calendar"); expect(textOf(tree)).toContain("Read only");
    expect(host.connect).not.toHaveBeenCalled(); expect(host.save).not.toHaveBeenCalled(); view.unmount();
  });
  it("saves a new read-only enabled Google connection only on submit, clears secrets and never auto-connects", async () => {
    const { host, view } = await mounted(); let tree = view.render(host); click(button(tree, "Add calendar")); tree = view.render(host);
    expect(checkbox(tree, "Enabled").props.checked).toBe(true); expect(checkbox(tree, "Read only").props.checked).toBe(true);
    change(input(tree, "client-id"), "desktop-client"); tree = view.render(host); change(input(tree, "client-secret"), "fixture-desktop-secret"); tree = view.render(host);
    expect(host.save).not.toHaveBeenCalled(); submit(tree); submit(tree); await flush(); tree = view.render(host);
    expect(host.save).toHaveBeenCalledTimes(1); expect(host.save.mock.calls[0]![0]).toMatchObject({ id: expect.stringMatching(/^calendar-/), expectedRevision: 0, provider: "google", label: "Google Calendar", enabled: true, readOnly: true, clientId: "desktop-client", clientSecret: "fixture-desktop-secret" });
    expect(host.connect).not.toHaveBeenCalled(); expect(textOf(tree)).toContain("Choose Connect to sign in");
    click(button(tree, "Add calendar")); tree = view.render(host); expect(input(tree, "client-secret").props.value).toBe(""); view.unmount();
  });
  it("clears secrets on provider changes and saves iCloud credentials without a Google secret or OAuth call", async () => {
    const { host, view } = await mounted(); let tree = view.render(host); click(button(tree, "Add calendar")); tree = view.render(host);
    change(input(tree, "client-secret"), "previous-provider-secret"); tree = view.render(host);
    change(find(tree, "select"), "caldav"); tree = view.render(host);
    expect(input(tree, "endpoint").props.value).toBe("https://caldav.icloud.com"); expect(input(tree, "password").props.value).toBe("");
    expect(button(tree, "Save calendar").props.disabled).toBe(true);
    change(input(tree, "username"), "fixture@example.invalid"); tree = view.render(host); change(input(tree, "password"), "fixture-app-password"); tree = view.render(host);
    submit(tree); await flush(); tree = view.render(host);
    const request = host.save.mock.calls[0]![0]; expect(request).toMatchObject({ provider: "caldav", endpoint: "https://caldav.icloud.com", username: "fixture@example.invalid", password: "fixture-app-password", readOnly: true });
    expect(request).not.toHaveProperty("clientSecret"); expect(request).not.toHaveProperty("clientId"); expect(host.connect).not.toHaveBeenCalled();
    expect(textOf(tree)).toContain("Credentials saved"); expect(textOf(tree)).toContain("Choose Verify connection");
    click(button(tree, "Edit")); tree = view.render(host); expect(input(tree, "password").props.value).toBe(""); expect(input(tree, "password").props.required).toBe(false);
    submit(tree); await flush(); expect(host.save.mock.calls[1]![0]).not.toHaveProperty("password"); view.unmount();
  });
  it("rejects non-HTTPS or embedded-credential CalDAV endpoints before submitting", async () => {
    const { host, view } = await mounted(); let tree = view.render(host); click(button(tree, "Add calendar")); tree = view.render(host); change(find(tree, "select"), "caldav"); tree = view.render(host);
    change(input(tree, "username"), "fixture"); tree = view.render(host); change(input(tree, "password"), "fixture-password"); tree = view.render(host);
    for (const endpoint of ["http://example.invalid", "https://user:password@example.invalid", "https://example.invalid/#fragment"]) {
      change(input(tree, "endpoint"), endpoint); tree = view.render(host); expect(button(tree, "Save calendar").props.disabled).toBe(true); submit(tree);
    }
    expect(host.save).not.toHaveBeenCalled(); view.unmount();
  });
  it("configures an Outlook public client without retaining a prior Google secret and waits for explicit sign-in", async () => {
    const { host, view } = await mounted(); let tree = view.render(host); click(button(tree, "Add calendar")); tree = view.render(host);
    change(input(tree, "client-secret"), "previous-google-secret"); tree = view.render(host); change(find(tree, "select"), "outlook"); tree = view.render(host);
    expect(nodes(tree).some(node => node.type === "input" && node.props.type === "password")).toBe(false);
    change(input(tree, "client-id"), "microsoft-public-client"); tree = view.render(host); submit(tree); await flush(); tree = view.render(host);
    expect(host.save.mock.calls[0]![0]).toMatchObject({ provider: "outlook", clientId: "microsoft-public-client", readOnly: true });
    expect(host.save.mock.calls[0]![0]).not.toHaveProperty("clientSecret"); expect(host.connect).not.toHaveBeenCalled();
    host.connect.mockResolvedValueOnce(entry({ provider: "outlook", connected: true, revision: 2 })); click(button(tree, "Connect")); await flush();
    expect(host.connect).toHaveBeenCalledWith(host.save.mock.calls[0]![0].id, 1); view.render(undefined); view.unmount();
  });
  it("edits exact revisions, preserves omitted secrets and can explicitly clear a Google desktop secret", async () => {
    const { host, view } = await mounted(hostApi([entry()])); let tree = view.render(host); click(button(tree, "Edit")); tree = view.render(host);
    expect(find(tree, "select").props.disabled).toBe(true); check(checkbox(tree, "Read only"), false); tree = view.render(host);
    submit(tree); await flush(); tree = view.render(host);
    expect(host.save.mock.calls[0]![0]).toMatchObject({ id: "personal-calendar", expectedRevision: 3, provider: "google", readOnly: false });
    expect(host.save.mock.calls[0]![0]).not.toHaveProperty("clientSecret");
    click(button(tree, "Edit")); tree = view.render(host); check(checkbox(tree, "Clear saved desktop client secret"), true); tree = view.render(host);
    expect(input(tree, "client-secret").props.disabled).toBe(true); submit(tree); await flush();
    expect(host.save.mock.calls[1]![0]).toMatchObject({ id: "personal-calendar", expectedRevision: 4, clientSecret: null }); view.unmount();
  });
  it("starts OAuth only on exact revision Connect, cancels once and ignores the later canceled result", async () => {
    const host = hostApi([entry()]); let finish!: (value: CalendarConnection) => void;
    host.connect.mockImplementation(() => new Promise(resolve => { finish = resolve; })); const { view } = await mounted(host);
    let tree = view.render(host); click(button(tree, "Connect")); click(button(tree, "Connect")); tree = view.render(host);
    expect(host.connect).toHaveBeenCalledExactlyOnceWith("personal-calendar", 3); expect(textOf(tree)).toContain("Waiting for sign-in");
    const cancel = button(tree, "Cancel sign-in"); click(cancel); click(cancel); await flush(); tree = view.render(host);
    expect(host.cancelConnect).toHaveBeenCalledExactlyOnceWith("personal-calendar"); expect(textOf(tree)).toContain("Calendar sign-in canceled");
    finish(entry({ revision: 99, label: "Stale signed-in result", connected: true })); await flush(); tree = view.render(host);
    expect(textOf(tree)).not.toContain("Stale signed-in result"); expect(textOf(tree)).not.toContain("Calendar account connected"); view.unmount();
  });
  it("cancels an owned pending sign-in on unmount and guards old adapters and reads", async () => {
    const old = hostApi([entry()]); let finish!: (value: CalendarConnection) => void;
    old.connect.mockImplementation(() => new Promise(resolve => { finish = resolve; })); const { view } = await mounted(old);
    click(button(view.render(old), "Connect")); const current = hostApi([entry({ label: "Current calendar", revision: 8 })]); view.render(current); await flush();
    expect(old.cancelConnect).toHaveBeenCalledExactlyOnceWith("personal-calendar");
    finish(entry({ label: "Old connected calendar", revision: 100, connected: true })); await flush(); let tree = view.render(current);
    expect(textOf(tree)).toContain("Current calendar"); expect(textOf(tree)).not.toContain("Old connected calendar");
    let late!: (value: CalendarConnection[]) => void; const delayed = hostApi(); delayed.list.mockImplementation(() => new Promise(resolve => { late = resolve; }));
    view.render(delayed); view.render(current); await flush(); late([entry({ label: "Late read" })]); await flush(); tree = view.render(current);
    expect(textOf(tree)).not.toContain("Late read"); click(button(tree, "Connect")); await flush(); view.unmount();
    expect(current.connect).toHaveBeenCalledExactlyOnceWith("personal-calendar", 8);
  });
  it("sends exact disconnect/remove revisions and confirms removal without touching calendar events", async () => {
    const { host, view } = await mounted(hostApi([entry({ connected: true })])); let tree = view.render(host);
    click(button(tree, "Disconnect")); await flush(); tree = view.render(host);
    expect(host.disconnect).toHaveBeenCalledExactlyOnceWith("personal-calendar", 3); expect(textOf(tree)).toContain("disconnected from Omni");
    click(button(tree, "Remove")); tree = view.render(host); expect(host.remove).not.toHaveBeenCalled(); expect(textOf(tree)).toContain("Events at the calendar provider are not deleted");
    click(button(tree, "Keep connection")); tree = view.render(host); expect(host.remove).not.toHaveBeenCalled();
    click(button(tree, "Remove")); tree = view.render(host); click(button(tree, "Remove connection")); await flush(); tree = view.render(host);
    expect(host.remove).toHaveBeenCalledExactlyOnceWith("personal-calendar", 4); expect(textOf(tree)).toContain("Calendar connection removed"); expect(textOf(tree)).not.toContain("Personal calendar"); view.unmount();
  });
  it("uses generic errors, removes attempted secrets after failure, and permits an explicit retry", async () => {
    const { host, view } = await mounted(); let tree = view.render(host); click(button(tree, "Add calendar")); tree = view.render(host); change(find(tree, "select"), "caldav"); tree = view.render(host);
    change(input(tree, "username"), "fixture-user"); tree = view.render(host); change(input(tree, "password"), "private-secret"); tree = view.render(host);
    host.save.mockRejectedValueOnce(new Error("PROVIDER ECHO private-secret")); submit(tree); await flush(); tree = view.render(host);
    expect(textOf(tree)).toContain("Could not save this connection"); expect(textOf(tree)).not.toContain("PROVIDER ECHO"); expect(textOf(tree)).not.toContain("private-secret");
    expect(input(tree, "password").props.value).toBe(""); expect(button(tree, "Save calendar").props.disabled).toBe(true);
    change(input(tree, "password"), "replacement-secret"); tree = view.render(host); submit(tree); await flush(); tree = view.render(host);
    expect(host.save).toHaveBeenCalledTimes(2); expect(textOf(tree)).toContain("Credentials saved"); view.unmount();
  });
  it("discards secret drafts when closing the panel and explicitly verifies saved CalDAV credentials", async () => {
    const { host, view } = await mounted(hostApi([entry({ provider: "caldav", connected: true, username: "fixture", endpoint: "https://caldav.icloud.com", clientId: undefined })]));
    let tree = view.render(host); expect(textOf(tree)).toContain("Connected"); expect(button(tree, "Verify connection")).toBeDefined();
    click(button(tree, "Edit")); tree = view.render(host); change(input(tree, "password"), "discard-me"); tree = view.render(host);
    const details = find(tree, "details", props => props.id === "calendar-test-calendar-connections"), closed = { open: false };
    (details.props.onToggle as (event: { target: unknown; currentTarget: { open: boolean } }) => void)({ target: closed, currentTarget: closed }); tree = view.render(host);
    expect(nodes(tree).some(node => node.type === "form")).toBe(false); expect(host.save).not.toHaveBeenCalled();
    click(button(tree, "Edit")); tree = view.render(host); expect(input(tree, "password").props.value).toBe("");
    click(button(tree, "Discard changes")); tree = view.render(host); click(button(tree, "Verify connection")); await flush();
    expect(host.connect).toHaveBeenCalledExactlyOnceWith("personal-calendar", 3); view.unmount();
  });
  it("does not update a new adapter with a late save and labels session-only credentials", async () => {
    const first = hostApi([entry()]); let finish!: (value: CalendarConnection) => void; first.save.mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    const { view } = await mounted(first); let tree = view.render(first); click(button(tree, "Edit")); tree = view.render(first); submit(tree);
    const current = hostApi([entry({ label: "Session calendar", credentialPersistence: "session", connected: true })]); view.render(current); await flush();
    finish(entry({ label: "Late saved calendar", revision: 77 })); await flush(); tree = view.render(current);
    expect(textOf(tree)).toContain("Session calendar"); expect(textOf(tree)).toContain("this app session only"); expect(textOf(tree)).not.toContain("Late saved calendar"); view.unmount();
  });
});
