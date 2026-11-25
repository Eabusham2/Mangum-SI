/** Existing React controls and inert packages only; no app/brain/code activation. */
import React, { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { canonicalPluginPackage } from "../src/main/pluginCatalog";
import type { PluginCatalogEntry, PluginEvent, PluginsApi } from "../src/shared/plugins";
import type { PluginApplicationApi, PluginApplicationSnapshot } from "../src/shared/pluginApplication";
import { newPluginAuthoringPackage, readPluginAuthoringPackage } from "../src/renderer/src/pluginModuleDraft";
import { APPLICATION_STARTERS, addApplicationStarter, removeApplicationModule, replaceApplicationModule } from "../src/renderer/src/pluginApplicationDraft";
import { PluginApplicationAuthoring } from "../src/renderer/src/PluginApplicationAuthoring";
import { PluginApplicationControls, PluginApplicationGuide } from "../src/renderer/src/PluginApplicationControls";

const hooks = vi.hoisted(() => ({ current: undefined as undefined | {
  useState(initial: unknown): [unknown, (value: unknown) => void]; useRef(initial: unknown): { current: unknown };
  useEffect(effect: () => void | (() => void), deps?: readonly unknown[]): void;
} }));
vi.mock("react", async original => {
  const react = await original<typeof import("react")>();
  return { ...react, useState: (value: unknown) => hooks.current ? hooks.current.useState(value) : react.useState(value),
    useRef: (value: unknown) => hooks.current ? hooks.current.useRef(value) : react.useRef(value),
    useEffect: (effect: () => void | (() => void), deps?: readonly unknown[]) => hooks.current ? hooks.current.useEffect(effect, deps) : react.useEffect(effect, deps) };
});
class View {
  cursor = 0; values = new Map<number, unknown>(); effects = new Map<number, { deps?: readonly unknown[]; cleanup?: void | (() => void) }>(); pending: Array<() => void> = [];
  useState(initial: unknown): [unknown, (value: unknown) => void] {
    const slot = this.cursor++; if (!this.values.has(slot)) this.values.set(slot, typeof initial === "function" ? (initial as () => unknown)() : initial);
    return [this.values.get(slot), value => this.values.set(slot, typeof value === "function" ? (value as (old: unknown) => unknown)(this.values.get(slot)) : value)];
  }
  useRef(initial: unknown) { const slot = this.cursor++; if (!this.values.has(slot)) this.values.set(slot, { current: initial }); return this.values.get(slot) as { current: unknown }; }
  useEffect(effect: () => void | (() => void), deps?: readonly unknown[]) {
    const slot = this.cursor++, old = this.effects.get(slot);
    if (old?.deps && deps && deps.length === old.deps.length && deps.every((value, index) => Object.is(value, old.deps![index]))) return;
    this.pending.push(() => { if (typeof old?.cleanup === "function") old.cleanup(); this.effects.set(slot, { deps, cleanup: effect() }); });
  }
  render(props: Parameters<typeof PluginApplicationControls>[0]) {
    this.cursor = 0; hooks.current = this; let result: ReactNode;
    try { result = PluginApplicationControls(props); } finally { hooks.current = undefined; }
    const pending = this.pending; this.pending = []; pending.forEach(effect => effect()); return result;
  }
  unmount() { for (const effect of this.effects.values()) if (typeof effect.cleanup === "function") effect.cleanup(); this.effects.clear(); }
}
function nodes(node: ReactNode): ReactElement<Record<string, unknown>>[] {
  if (Array.isArray(node)) return node.flatMap(nodes); if (!isValidElement(node)) return [];
  return [node as ReactElement<Record<string, unknown>>, ...nodes((node.props as { children?: ReactNode }).children)];
}
function text(node: ReactNode): string {
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(text).join(""); return isValidElement(node) ? text((node.props as { children?: ReactNode }).children) : "";
}
function find(tree: ReactNode, type: string, predicate: (props: Record<string, unknown>) => boolean = () => true) {
  const node = nodes(tree).find(item => item.type === type && predicate(item.props)); expect(node).toBeDefined(); return node!;
}
const button = (tree: ReactNode, label: string) => find(tree, "button", props => text(props.children as ReactNode) === label);
const click = (node: ReactElement<Record<string, unknown>>) => (node.props.onClick as () => void)();
const flush = async () => { await Promise.resolve(); await Promise.resolve(); await Promise.resolve(); };
function fixture() {
  const value = addApplicationStarter(newPluginAuthoringPackage(), "custom").packageValue;
  const canonical = canonicalPluginPackage(value), pluginId = value.manifest.id, hash = canonical.sha256;
  const entry = { pluginId, activeContentSha256: hash, enabled: true, revision: 1 } as PluginCatalogEntry;
  const snapshot: PluginApplicationSnapshot = { pluginId, contentSha256: hash, revision: 0, effective: false,
    selections: [{ moduleId: "custom", enabled: false, values: {} }] };
  const api = { inspect: vi.fn(async () => structuredClone(snapshot)),
    configure: vi.fn<PluginApplicationApi["configure"]>(async request => ({ ...snapshot, revision: request.expectedRevision + 1, selections: request.selections, effective: request.selections.some(item => item.enabled) })),
    revoke: vi.fn<PluginApplicationApi["revoke"]>(async () => ({ ...snapshot, revision: 1 })), invoke: vi.fn(async () => null),
    reset: vi.fn(async () => ({ backupPath: "/private/application-addons/settings.recovery.json" })) };
  return { packageValue: canonical.package, entry, snapshot, api };
}

describe("full application module authoring and controls", () => {
  it("creates, pastes, edits and exports canonical packages without executing their source", () => {
    let value = newPluginAuthoringPackage(); const original = JSON.stringify(value);
    for (const kind of APPLICATION_STARTERS) value = addApplicationStarter(value, kind.id).packageValue;
    expect(JSON.stringify(newPluginAuthoringPackage())).toBe(original);
    expect(value.manifest.applicationModules).toHaveLength(3);
    const parsed = readPluginAuthoringPackage(JSON.stringify(value)), canonical = canonicalPluginPackage(parsed);
    expect(canonical.package.manifest.applicationModules?.map(item => item.id)).toEqual(["custom", "inference", "window"]);
    const first = parsed.manifest.applicationModules![0]!, changed = replaceApplicationModule(parsed, first.id, { ...first, source: "throw new Error('never run on save')" });
    expect(canonicalPluginPackage(changed).sha256).not.toBe(canonical.sha256);
    expect(parsed.manifest.applicationModules![0]!.source).toBe(first.source);
    expect(removeApplicationModule(changed, "custom").manifest.applicationModules).toHaveLength(2);
    expect(addApplicationStarter(parsed, "custom").moduleId).toBe("custom-2");
    expect(() => readPluginAuthoringPackage(JSON.stringify({ ...value, manifest: { ...value.manifest, applicationModules: [null] } }))).toThrow();
  });
  it("uses the existing styles, explicit enablement and in-app SDK help, without running modules during render", () => {
    const f = fixture(), changed = vi.fn();
    const author = renderToStaticMarkup(<PluginApplicationAuthoring packageValue={f.packageValue} onChange={changed} />);
    const controls = renderToStaticMarkup(<PluginApplicationControls {...f} />);
    for (const label of ["+ Custom app module", "+ Cloud / inference hook", "+ Window / UI hook", "Application JavaScript", "Full application SDK"]) expect(author).toContain(label);
    expect(author).toContain('class="plugin-backend-authoring"'); expect(controls).toContain('class="plugin-backend-controls"');
    expect(controls).toContain("Save application settings"); expect(controls).not.toContain('checked=""');
    for (const call of Object.values(f.api)) expect(call).not.toHaveBeenCalled(); expect(changed).not.toHaveBeenCalled();
    const guide = renderToStaticMarkup(<PluginApplicationGuide />);
    for (const label of ["ctx.require", "ctx.services", "ctx.onWindow", "ctx.patch", "no separate approval gate", "actual AI worker"]) expect(guide).toContain(label);
  });
  it("reads even during parent loading, but only explicitly saves user-selected modules", async () => {
    const f = fixture(), view = new View(); let props = { ...f, disabled: true };
    view.render(props); await flush(); expect(f.api.inspect).toHaveBeenCalledOnce(); expect(f.api.configure).not.toHaveBeenCalled();
    props = { ...f, disabled: false }; let tree = view.render(props);
    const checkbox = find(tree, "input", value => String(value["aria-label"]).startsWith("Enable application"));
    (checkbox.props.onChange as (event: { currentTarget: { checked: boolean } }) => void)({ currentTarget: { checked: true } });
    tree = view.render(props); expect(f.api.configure).not.toHaveBeenCalled();
    const save = button(tree, "Save application settings"); click(save); click(save); await flush();
    expect(f.api.configure).toHaveBeenCalledExactlyOnceWith({ pluginId: f.entry.pluginId, contentSha256: f.entry.activeContentSha256,
      expectedRevision: 0, selections: [{ moduleId: "custom", enabled: true, values: {} }] }); view.unmount();
  });
  it("retains authored JSON and module selection after a rejected save", async () => {
    const f = fixture(), view = new View(), props = { ...f }; f.api.configure.mockRejectedValue(new Error("Settings changed elsewhere."));
    view.render(props); await flush(); let tree = view.render(props);
    const area = find(tree, "textarea"); (area.props.onChange as (event: { currentTarget: { value: string } }) => void)({ currentTarget: { value: '{"cloud":"mine"}' } });
    tree = view.render(props); click(button(tree, "Save application settings")); await flush(); tree = view.render(props);
    expect(find(tree, "textarea").props.value).toBe('{"cloud":"mine"}'); expect(text(tree)).toContain("Your draft is still here");
    expect(f.api.configure).toHaveBeenCalledOnce(); view.unmount();
  });
  it("keeps invalid JSON visible and refuses to dispatch a configuration", async () => {
    const f = fixture(), view = new View(); view.render(f); await flush(); let tree = view.render(f);
    (find(tree, "textarea").props.onChange as (event: { currentTarget: { value: string } }) => void)({ currentTarget: { value: "{broken" } });
    tree = view.render(f); click(button(tree, "Save application settings")); await flush(); tree = view.render(f);
    expect(find(tree, "textarea").props.value).toBe("{broken"); expect(f.api.configure).not.toHaveBeenCalled(); view.unmount();
  });
  it("ignores late snapshots from a previous package version or API", async () => {
    const first = fixture(), second = fixture(), view = new View(); let finish!: (value: PluginApplicationSnapshot) => void;
    first.api.inspect.mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    view.render(first); view.render(second); await flush();
    finish({ ...first.snapshot, selections: [{ moduleId: "custom", enabled: true, values: {} }] }); await flush();
    const tree = view.render(second); expect(find(tree, "input", value => String(value["aria-label"]).startsWith("Enable application")).props.checked).toBe(false);
    expect(first.api.configure).not.toHaveBeenCalled(); expect(second.api.configure).not.toHaveBeenCalled(); view.unmount();
  });
  it("backs up/reset damaged preferences only through the explicit recovery action", async () => {
    const f = fixture(), view = new View(); f.api.inspect.mockResolvedValue({ ...f.snapshot, recoveryToken: "a".repeat(64), detail: "Settings are damaged; modules are off." });
    view.render(f); await flush(); let tree = view.render(f);
    expect(button(tree, "Save application settings").props.disabled).toBe(true); expect(f.api.reset).not.toHaveBeenCalled();
    click(button(tree, "Back up damaged settings & reset application modules")); await flush();
    expect(f.api.reset).toHaveBeenCalledExactlyOnceWith({ expectedRecoveryToken: "a".repeat(64) }); expect(f.api.configure).not.toHaveBeenCalled(); view.unmount();
  });
  it("marks external status changes stale without discarding authored settings or claiming old activation", async () => {
    const f = fixture(), view = new View(); let notify!: (event: PluginEvent) => void;
    const unsubscribe = vi.fn(), pluginsApi: Pick<PluginsApi, "onEvent"> = { onEvent: handler => { notify = handler; return unsubscribe; } };
    f.api.inspect.mockResolvedValue({ ...f.snapshot, effective: true, selections: [{ moduleId: "custom", enabled: true, values: {} }] });
    const props = { ...f, pluginsApi }; view.render(props); await flush(); let tree = view.render(props);
    expect(text(tree)).toContain("Application modules active.");
    (find(tree, "textarea").props.onChange as (event: { currentTarget: { value: string } }) => void)({ currentTarget: { value: '{"cloud":"keep my edits"}' } });
    notify({ type: "catalog", pluginId: f.entry.pluginId } as PluginEvent); tree = view.render(props);
    expect(find(tree, "textarea").props.value).toBe('{"cloud":"keep my edits"}');
    expect(text(tree)).toContain("reload current application status"); expect(text(tree)).not.toContain("Application modules active.");
    view.unmount(); expect(unsubscribe).toHaveBeenCalledOnce();
  });
});
