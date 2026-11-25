import React, { isValidElement, type ReactElement, type ReactNode } from "react";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { PluginManager, PluginStaticPanel } from "../src/renderer/src/PluginManager";
import { PLUGIN_PANEL_CSP, pluginPanelUrl, staticPluginPanelDocument } from "../src/shared/pluginPanels";
import type { PluginsApi } from "../src/shared/plugins";
import type { OmniPluginPackage, PluginCatalogEntry, PluginEvent, PluginInstanceAccess } from "../src/shared/plugins";
import { PluginModuleAuthoring } from "../src/renderer/src/PluginModuleAuthoring";
import { newPluginAuthoringPackage } from "../src/renderer/src/pluginModuleDraft";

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
    useEffect: (effect: () => void | (() => void), dependencies?: readonly unknown[]) => hooks.active ? hooks.active.useEffect(effect, dependencies) : actual.useEffect(effect, dependencies),
    useMemo: (compute: () => unknown, dependencies: readonly unknown[]) => hooks.active ? compute() : actual.useMemo(compute, dependencies)
  };
});
vi.mock("../src/renderer/src/WorkspaceDomScope", () => ({ useWorkspaceDomIds: () => (name: string) => name }));

/** Inert API/React callbacks only; no browser, Electron, plugin code or brain. */
class ManagerView {
  private cursor = 0;
  private values = new Map<number, unknown>();
  private effects = new Map<number, { dependencies?: readonly unknown[]; cleanup?: void | (() => void) }>();
  private pending: Array<() => void> = [];
  useState(initial: unknown): [unknown, (value: unknown) => void] {
    const slot = this.cursor++;
    if (!this.values.has(slot)) this.values.set(slot, typeof initial === "function" ? (initial as () => unknown)() : initial);
    return [this.values.get(slot), value => this.values.set(slot, typeof value === "function" ? (value as (prior: unknown) => unknown)(this.values.get(slot)) : value)];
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
  render(api: PluginsApi, options: Omit<React.ComponentProps<typeof PluginManager>, "api"> = {}): ReactNode {
    this.cursor = 0; hooks.active = this;
    let tree: ReactNode;
    try { tree = PluginManager({ api, ...options }); } finally { hooks.active = undefined; }
    const effects = this.pending; this.pending = []; for (const effect of effects) effect();
    return tree;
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
function button(tree: ReactNode, label: string) {
  const found = nodes(tree).find(node => node.type === "button" && text(node.props.children as ReactNode) === label);
  expect(found).toBeDefined(); return found!;
}
const click = (node: ReactElement<Record<string, unknown>>) => (node.props.onClick as () => void)();
function author(tree: ReactNode) {
  const found = nodes(tree).find(node => node.type === PluginModuleAuthoring);
  expect(found).toBeDefined(); return found!.props as React.ComponentProps<typeof PluginModuleAuthoring>;
}
const flush = async () => { for (let step = 0; step < 16; step++) await Promise.resolve(); };
function host() {
  const hashes = new Map([["first.plugin", "a".repeat(64)], ["second.plugin", "b".repeat(64)]]);
  const packages = new Map<string, OmniPluginPackage>();
  for (const [id] of hashes) {
    const value = newPluginAuthoringPackage(); value.manifest.id = id; value.manifest.name = id;
    packages.set(id, value);
  }
  const entry = (id: string): PluginCatalogEntry => ({ pluginId: id, name: id, description: "Inert fixture", enabled: false,
    activeVersion: "1.0.0", activeContentSha256: hashes.get(id)!, revision: 1, updatedAt: "2026-11-07T00:00:00Z", versions: [] });
  const result = (value: OmniPluginPackage) => ({ installed: true, contentSha256: "c".repeat(64), entry: entry(value.manifest.id), package: value });
  const api = { list: vi.fn(async () => [...packages.keys()].map(entry)), package: vi.fn(async (id: string) => packages.get(id)!),
    onEvent: vi.fn<PluginsApi["onEvent"]>(() => () => undefined), installFile: vi.fn(async () => result(packages.get("first.plugin")!)),
    installPackage: vi.fn(async (value: unknown) => result(value as OmniPluginPackage)),
    edit: vi.fn(async (_id: string, _hash: string, value: unknown) => result(value as OmniPluginPackage)),
    exportFile: vi.fn(async () => "/tmp/fixture.omni-plugin"), setEnabled: vi.fn(), activate: vi.fn(),
    instance: vi.fn<PluginsApi["instance"]>(), setInstanceAccess: vi.fn<PluginsApi["setInstanceAccess"]>()
  };
  return { api: api as typeof api & PluginsApi, packages, hashes };
}
async function mount() {
  const fixture = host(), view = new ManagerView();
  view.render(fixture.api); await flush(); view.render(fixture.api); await flush();
  return { ...fixture, view, tree: view.render(fixture.api) };
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<T>((accept, fail) => { resolve = accept; reject = fail; });
  return { promise, resolve, reject };
}
function instanceToggle(tree: ReactNode) {
  const label = nodes(tree).find(node => node.type === "label" && text(node.props.children as ReactNode) === "Enable this exact version");
  const input = label && nodes(label).find(node => node.type === "input" && node.props.type === "checkbox");
  expect(input).toBeDefined(); return input!;
}
function setInstanceEnabled(tree: ReactNode, enabled: boolean) {
  (instanceToggle(tree).props.onChange as (event: { currentTarget: { checked: boolean } }) => void)({ currentTarget: { checked: enabled } });
}
async function mountAccess() {
  const fixture = host(), view = new ManagerView(), onNotice = vi.fn();
  const options = { brainId: "brain", onNotice };
  let current: PluginInstanceAccess = { brainId: "brain", pluginId: "first.plugin", contentSha256: fixture.hashes.get("first.plugin")!,
    enabled: false, capabilities: [], toolPermissions: [], revision: 1, updatedAt: "2026-11-07T00:00:00Z" };
  const listeners = new Set<(event: PluginEvent) => void>();
  fixture.api.onEvent.mockImplementation(listener => { listeners.add(listener); return () => { listeners.delete(listener); }; });
  fixture.api.instance.mockImplementation(async () => structuredClone(current));
  fixture.api.setInstanceAccess.mockImplementation(async request => {
    current = { ...current, ...structuredClone(request), revision: current.revision + 1 }; return structuredClone(current);
  });
  const render = () => view.render(fixture.api, options);
  render(); await flush(); render(); await flush(); render();
  return { ...fixture, view, render, onNotice,
    switchBrain: (brainId: string) => { options.brainId = brainId; },
    current: () => structuredClone(current),
    replace: (value: PluginInstanceAccess) => { current = structuredClone(value); },
    emit: (type: PluginEvent["type"] = "instance") => {
      const event: PluginEvent = { type, pluginId: current.pluginId, contentSha256: current.contentSha256, brainId: current.brainId,
        instanceRevision: current.revision, catalogRevision: 1, at: "2026-11-07T00:00:00Z" };
      for (const listener of listeners) listener(event);
    }
  };
}

describe("plugin manager presentation boundary", () => {
  it("offers the maker/import surface without exposing a direct executor", () => {
    const api = {
      list: vi.fn(async () => []), package: vi.fn(), installFile: vi.fn(), installPackage: vi.fn(),
      edit: vi.fn(), activate: vi.fn(), setEnabled: vi.fn(), exportFile: vi.fn(),
      instance: vi.fn(), setInstanceAccess: vi.fn()
    } as unknown as PluginsApi;
    const html = renderToStaticMarkup(<PluginManager brainId="brain" api={api} />);
    expect(html).toContain("Plugins and custom tools");
    expect(html).toContain("New plugin");
    expect(html).toContain("Paste JSON");
    expect(html).toContain("Import package");
    expect(html).toContain("Plugin package JSON");
    expect(html).not.toContain("inherited packages may need review");
    expect("execute" in api).toBe(false);
  });

  it("keeps static plugin markup in an opaque iframe without privileges", () => {
    const source = readFileSync(resolve(process.cwd(), "src/renderer/src/PluginManager.tsx"), "utf8");
    expect(source).toContain('sandbox=""');
    expect(source).toContain("pluginPanelUrl");
    expect(source).not.toContain("srcDoc=");
    expect(source).not.toContain("dangerouslySetInnerHTML");
    expect(source).not.toContain("allow-scripts");
    expect(source).not.toContain("allow-same-origin");
    expect(source).not.toMatch(/\beval\s*\(/);
    const document = staticPluginPanelDocument("</title><script>bad()</script>", "<svg/onload=bad()>", "</style><script>bad()</script>");
    expect(PLUGIN_PANEL_CSP).toContain("default-src 'none'");
    expect(document).toContain("default-src 'none'");
    expect(document).toContain("&lt;/title&gt;&lt;script&gt;bad()&lt;/script&gt;");
    expect(document).not.toContain("</style><script>");
    const url = pluginPanelUrl({ pluginId: "example.notes", contentSha256: "a".repeat(64), panelId: "about" });
    const frame = renderToStaticMarkup(<PluginStaticPanel title="Static" pluginId="example.notes"
      contentSha256={"a".repeat(64)} panelId="about" />);
    expect(frame).toContain("sandbox=\"\"");
    expect(frame).toContain(url);
    expect(frame).toContain("referrerPolicy=\"no-referrer\"");
    expect(frame).not.toContain("allow-scripts");
  });

  it("creates or pastes a new package without retaining an earlier edit target", async () => {
    const { view, api } = await mount(); let tree = view.render(api);
    click(button(tree, "Edit as new version")); tree = view.render(api);
    expect(button(tree, "Save new version")).toBeDefined();
    click(button(tree, "New plugin")); tree = view.render(api);
    expect(JSON.parse(author(tree).value).manifest.id).toBe("my.plugin");
    expect(author(tree).showPackageJson).toBe(false);
    click(button(tree, "Paste JSON")); tree = view.render(api);
    expect(author(tree).showPackageJson).toBe(true);
    const pasted = newPluginAuthoringPackage(); pasted.manifest.id = "pasted.plugin";
    author(tree).onChange(JSON.stringify(pasted)); tree = view.render(api);
    click(button(tree, "Add package")); await flush();
    expect(api.installPackage).toHaveBeenCalledExactlyOnceWith(pasted, "Plugin maker");
    expect(api.edit).not.toHaveBeenCalled(); view.unmount();
  });

  it("keeps edited package identity bound while another plugin is selected", async () => {
    const { view, api, packages, hashes } = await mount(); let tree = view.render(api);
    click(button(tree, "Edit as new version")); tree = view.render(api);
    click(button(tree, "second.plugin1.0.0 · off")); view.render(api); await flush(); tree = view.render(api);
    click(button(tree, "Save new version")); await flush();
    expect(api.edit).toHaveBeenCalledExactlyOnceWith("first.plugin", hashes.get("first.plugin"), packages.get("first.plugin"));
    expect(api.installPackage).not.toHaveBeenCalled(); view.unmount();
  });

  it("keeps file import and exact selected-version export available without an approval step", async () => {
    const { view, api, hashes } = await mount(); let tree = view.render(api);
    click(button(tree, "Export")); await flush();
    expect(api.exportFile).toHaveBeenCalledExactlyOnceWith("first.plugin", hashes.get("first.plugin"));
    tree = view.render(api); click(button(tree, "Import package")); await flush();
    expect(api.installFile).toHaveBeenCalledExactlyOnceWith(); expect(api.setEnabled).not.toHaveBeenCalled(); view.unmount();
  });

  it("preserves malformed pasted text and does not submit it", async () => {
    const { view, api } = await mount(); let tree = view.render(api);
    click(button(tree, "Paste JSON")); tree = view.render(api); author(tree).onChange("{not json"); tree = view.render(api);
    click(button(tree, "Add package")); await flush(); tree = view.render(api);
    expect(author(tree).value).toBe("{not json"); expect(api.installPackage).not.toHaveBeenCalled();
    expect(nodes(tree).some(node => node.props.role === "alert")).toBe(true); view.unmount();
  });
});

describe("plugin instance-access save and update-event ordering", () => {
  it.each(["instance", "semantic-learning"] as const)("does not mistake its own %s event for an external change before save acknowledgment", async eventType => {
    const f = await mountAccess(), ack = deferred<PluginInstanceAccess>();
    f.api.setInstanceAccess.mockImplementation(request => {
      f.replace({ ...f.current(), ...structuredClone(request), revision: 2 });
      f.emit(eventType);
      return ack.promise;
    });
    let tree = f.render(); setInstanceEnabled(tree, true); tree = f.render();
    click(button(tree, "Save instance access")); await flush(); tree = f.render();
    expect(text(tree)).not.toContain("Plugin access changed elsewhere");
    expect(f.onNotice).not.toHaveBeenCalled();
    ack.resolve(f.current()); await flush(); tree = f.render();
    expect(text(tree)).not.toContain("Plugin access changed elsewhere");
    expect(instanceToggle(tree).props.checked).toBe(true);
    expect(f.onNotice).toHaveBeenCalledExactlyOnceWith("Plugin access saved.");
    f.view.unmount();
  });

  it("still detects a genuine external revision that conflicts with an unsaved draft", async () => {
    const f = await mountAccess(); let tree = f.render();
    setInstanceEnabled(tree, true); f.render();
    f.replace({ ...f.current(), revision: 2, enabled: false }); f.emit();
    await flush(); tree = f.render();
    expect(text(tree)).toContain("Plugin access changed elsewhere");
    expect(instanceToggle(tree).props.checked).toBe(false);
    expect(f.api.setInstanceAccess).not.toHaveBeenCalled();
    expect(f.onNotice).not.toHaveBeenCalled(); f.view.unmount();
  });

  it("retains a genuine newer external change when it arrives during the user's own save", async () => {
    const f = await mountAccess(), ack = deferred<PluginInstanceAccess>();
    let committed!: PluginInstanceAccess;
    f.api.setInstanceAccess.mockImplementation(request => {
      committed = { ...f.current(), ...structuredClone(request), revision: 2 };
      f.replace(committed); f.emit(); return ack.promise;
    });
    let tree = f.render(); setInstanceEnabled(tree, true); tree = f.render();
    click(button(tree, "Save instance access")); await flush();
    f.replace({ ...committed, revision: 3, enabled: false }); f.emit();
    ack.resolve(committed); await flush(); tree = f.render();
    expect(instanceToggle(tree).props.checked).toBe(false);
    expect(text(tree)).toContain("Plugin access changed elsewhere"); f.view.unmount();
  });

  it("reports a failed save without a success notice", async () => {
    const f = await mountAccess(); f.api.setInstanceAccess.mockRejectedValueOnce(new Error("Access storage unavailable"));
    let tree = f.render(); setInstanceEnabled(tree, true); tree = f.render();
    click(button(tree, "Save instance access")); await flush(); tree = f.render();
    expect(text(tree)).toContain("Access storage unavailable");
    expect(f.onNotice).not.toHaveBeenCalled();
    expect(button(tree, "Save instance access").props.disabled).toBe(false); f.view.unmount();
  });

  it.each([
    { brainId: "another-brain" },
    { pluginId: "another.plugin" },
    { contentSha256: "f".repeat(64) }
  ])("rejects a save acknowledgment for a different owner or package: %o", async changed => {
    const f = await mountAccess();
    f.api.setInstanceAccess.mockResolvedValueOnce({ ...f.current(), revision: 2, ...changed });
    let tree = f.render(); setInstanceEnabled(tree, true); tree = f.render();
    click(button(tree, "Save instance access")); await flush(); tree = f.render();
    expect(text(tree)).toContain("reply belongs to another instance or package version");
    expect(instanceToggle(tree).props.checked).toBe(true);
    expect(f.onNotice).not.toHaveBeenCalled();
    expect(button(tree, "Save instance access").props.disabled).toBe(false); f.view.unmount();
  });

  it.each(["package version", "brain owner"] as const)("does not attach a rejected old save to a new %s", async changed => {
    const f = await mountAccess(), ack = deferred<PluginInstanceAccess>();
    f.api.setInstanceAccess.mockImplementationOnce(() => ack.promise);
    let tree = f.render(); setInstanceEnabled(tree, true); tree = f.render();
    click(button(tree, "Save instance access")); await flush();
    const next = changed === "package version"
      ? { ...f.current(), contentSha256: "d".repeat(64) }
      : { ...f.current(), brainId: "replacement-brain" };
    f.replace(next);
    if (changed === "package version") { f.hashes.set("first.plugin", next.contentSha256); f.emit("catalog"); await flush(); }
    else f.switchBrain(next.brainId);
    f.render(); await flush(); tree = f.render();
    expect(instanceToggle(tree).props.checked).toBe(false);
    ack.reject(new Error("Old access request failed")); await flush(); tree = f.render();
    expect(text(tree)).not.toContain("Old access request failed");
    expect(instanceToggle(tree).props.checked).toBe(false);
    expect(f.onNotice).not.toHaveBeenCalled();
    expect(button(tree, "Save instance access").props.disabled).toBe(false); f.view.unmount();
  });

  it("does not let a pre-save access read overwrite the acknowledged saved revision", async () => {
    const f = await mountAccess(), old = f.current(), delayedRead = deferred<PluginInstanceAccess>();
    f.api.instance.mockImplementationOnce(() => delayedRead.promise);
    f.emit();
    let tree = f.render(); setInstanceEnabled(tree, true); tree = f.render();
    click(button(tree, "Save instance access")); await flush(); tree = f.render();
    expect(f.onNotice).toHaveBeenCalledExactlyOnceWith("Plugin access saved.");
    expect(instanceToggle(tree).props.checked).toBe(true);
    delayedRead.resolve(old); await flush(); tree = f.render();
    expect(instanceToggle(tree).props.checked).toBe(true);
    expect(text(tree)).not.toContain("Plugin access changed elsewhere"); f.view.unmount();
  });

  it("preserves new unsaved edits while a post-acknowledgment status refresh is pending", async () => {
    const f = await mountAccess(), refreshed = deferred<PluginInstanceAccess>();
    let committed!: PluginInstanceAccess;
    f.api.setInstanceAccess.mockImplementation(async request => {
      committed = { ...f.current(), ...structuredClone(request), revision: 2 }; f.replace(committed); f.emit(); return committed;
    });
    f.api.instance.mockImplementationOnce(() => refreshed.promise);
    let tree = f.render(); setInstanceEnabled(tree, true); tree = f.render();
    click(button(tree, "Save instance access")); await flush(); tree = f.render();
    expect(button(tree, "Save instance access").props.disabled).toBe(false);
    setInstanceEnabled(tree, false); f.render();
    refreshed.resolve(committed); await flush(); tree = f.render();
    expect(instanceToggle(tree).props.checked).toBe(false);
    expect(text(tree)).not.toContain("Plugin access changed elsewhere"); f.view.unmount();
  });
});
