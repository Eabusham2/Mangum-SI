import { describe, expect, it, vi } from "vitest";
import { brainSessionId, commandAction, createWorkspaceTabsState, focusedSession, paneForTab, paneOrder, workspacePaneRects, workspaceTabsReducer, type WorkspaceTabsAction, type WorkspaceTabsState } from "../src/renderer/src/workspaceTabsState";
import { installWorkspaceTabsMenu } from "../src/main/workspaceTabsMenu";
import { WORKSPACE_COMMAND_CHANNEL, isWorkspaceCommand } from "../src/shared/workspaceTabs";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { WorkspaceBackButton } from "../src/renderer/src/WorkspaceBackButton";
import { WorkspaceDomScopeProvider, WorkspacePresentationScope, useWorkspaceDomIds, useWorkspacePresentation } from "../src/renderer/src/WorkspaceDomScope";

const apply = (state: WorkspaceTabsState, ...actions: WorkspaceTabsAction[]) => actions.reduce(workspaceTabsReducer, state);
function coherent(state: WorkspaceTabsState): void {
  const panes = paneOrder(state.tree);
  expect(new Set(panes).size).toBe(panes.length);
  expect(panes.sort()).toEqual(Object.keys(state.panes).sort());
  const tabs: string[] = [];
  for (const pane of Object.values(state.panes)) {
    expect(pane.tabs.length).toBeGreaterThan(0); expect(pane.tabs).toContain(pane.active);
    for (const id of pane.tabs) expect(state.sessions[id]).toBeDefined();
    tabs.push(...pane.tabs);
  }
  expect(new Set(tabs).size).toBe(tabs.length);
  expect(state.panes[state.focusedPane]).toBeDefined();
  const brains = Object.values(state.sessions).flatMap(session => session.kind === "brain" ? [session.brainId] : []);
  expect(new Set(brains).size).toBe(brains.length);
}

describe("retained workspace tab presentation", () => {
  it("starts at Home and opens a distinct Home for New tab without an engine", () => {
    const initial = createWorkspaceTabsState(), next = apply(initial, { type: "new-home" });
    expect(focusedSession(initial)).toMatchObject({ kind: "home", id: "home:1" });
    expect(focusedSession(next).kind).toBe("home");
    expect(next.panes["pane:1"]!.tabs).toHaveLength(2); expect(initial.panes["pane:1"]!.tabs).toEqual(["home:1"]); coherent(next);
  });
  it("replaces only the requesting Home presentation and keeps its retained session", () => {
    const state = apply(createWorkspaceTabsState(), { type: "open-brain", brainId: "a", label: "Same name", sourceHome: "home:1" });
    expect(focusedSession(state)).toMatchObject({ brainId: "a" }); expect(state.sessions["home:1"]).toBeDefined();
    expect(paneForTab(state, "home:1")).toBeUndefined(); coherent(state);
  });
  it("gives different same-named brains independent owners and reuses an existing brain", () => {
    let state = apply(createWorkspaceTabsState(), { type: "open-brain", brainId: "a", label: "Same" }, { type: "open-brain", brainId: "b", label: "Same" });
    const before = Object.keys(state.sessions).length;
    state = apply(state, { type: "open-brain", brainId: "a", label: "Renamed" });
    expect(Object.keys(state.sessions)).toHaveLength(before); expect(focusedSession(state)).toMatchObject({ brainId: "a", label: "Renamed" }); coherent(state);
  });
  it("closing the only brain tab retains its owner and fills presentation with Home", () => {
    const opened = apply(createWorkspaceTabsState(), { type: "open-brain", brainId: "a", label: "A", sourceHome: "home:1" });
    const closed = apply(opened, { type: "close-tab", tabId: brainSessionId("a") });
    expect(closed.sessions[brainSessionId("a")]).toBe(opened.sessions[brainSessionId("a")]);
    expect(paneForTab(closed, brainSessionId("a"))).toBeUndefined(); expect(focusedSession(closed).kind).toBe("home"); coherent(closed);
    const reopened = apply(closed, { type: "open-brain", brainId: "a", label: "A" });
    expect(Object.values(reopened.sessions).filter(session => session.kind === "brain")).toHaveLength(1); coherent(reopened);
  });
  it("late background create completion creates a retained owner without stealing focus", () => {
    const state = apply(createWorkspaceTabsState(), { type: "new-home" }, { type: "open-brain", brainId: "a", label: "A", sourceHome: "home:1", reveal: false });
    expect(focusedSession(state)).toMatchObject({ id: "home:2" }); expect(state.sessions[brainSessionId("a")]).toBeDefined();
    expect(paneForTab(state, brainSessionId("a"))).toBeUndefined(); coherent(state);
  });
  it("splits with a new Home and moves a tab without duplicating its retained owner", () => {
    const original = apply(createWorkspaceTabsState(), { type: "open-brain", brainId: "a", label: "A" });
    const split = apply(original, { type: "split", axis: "row", tabId: brainSessionId("a") });
    expect(paneOrder(split.tree)).toHaveLength(2); expect(focusedSession(split)).toMatchObject({ brainId: "a" });
    expect(split.sessions[brainSessionId("a")]).toBe(original.sessions[brainSessionId("a")]); coherent(split);
  });
  it("dragging to pane edges splits right/below and preserves all sessions", () => {
    let state = apply(createWorkspaceTabsState(), { type: "open-brain", brainId: "a", label: "A" }, { type: "open-brain", brainId: "b", label: "B" });
    state = apply(state, { type: "move-tab", tabId: brainSessionId("a"), paneId: "pane:1", edge: "right" }); coherent(state);
    state = apply(state, { type: "move-tab", tabId: brainSessionId("b"), paneId: state.focusedPane, edge: "bottom" }); coherent(state);
    expect(paneOrder(state.tree)).toHaveLength(3); expect(Object.values(state.sessions).filter(session => session.kind === "brain")).toHaveLength(2);
    const area = workspacePaneRects(state.tree).reduce((sum, rect) => sum + rect.width * rect.height, 0); expect(area).toBe(10000);
  });
  it("reorders within the same pane without creating a spurious Home", () => {
    const state = apply(createWorkspaceTabsState(), { type: "open-brain", brainId: "a", label: "A", sourceHome: "home:1" });
    const moved = apply(state, { type: "move-tab", tabId: brainSessionId("a"), paneId: "pane:1" });
    expect(moved.panes["pane:1"]!.tabs).toEqual([brainSessionId("a")]); expect(Object.keys(moved.sessions)).toHaveLength(Object.keys(state.sessions).length); coherent(moved);
  });
  it("closing a pane moves its tab presentation, not its retained work", () => {
    let state = apply(createWorkspaceTabsState(), { type: "open-brain", brainId: "a", label: "A" }, { type: "split", axis: "column", tabId: brainSessionId("a") });
    const sessions = state.sessions;
    state = apply(state, { type: "close-pane" });
    expect(paneOrder(state.tree)).toHaveLength(1); expect(state.sessions).toEqual(sessions); expect(focusedSession(state)).toMatchObject({ brainId: "a" }); coherent(state);
  });
  it("reopening a brain in another pane focuses that unique presentation", () => {
    let state = apply(createWorkspaceTabsState(), { type: "open-brain", brainId: "a", label: "A" }, { type: "split", axis: "row" });
    state = apply(state, { type: "open-brain", brainId: "a", label: "A" });
    expect(state.focusedPane).toBe("pane:1"); expect(Object.values(state.panes).flatMap(pane => pane.tabs).filter(id => id === brainSessionId("a"))).toHaveLength(1); coherent(state);
  });
  it("only an explicit deletion forgets a retained brain, and later presentation remains coherent", () => {
    const state = apply(createWorkspaceTabsState(), { type: "open-brain", brainId: "a", label: "A" }, { type: "close-tab", tabId: brainSessionId("a") }, { type: "forget-brain", brainId: "a" });
    expect(state.sessions[brainSessionId("a")]).toBeUndefined(); coherent(state);
  });
  it("all native commands resolve the current pane and stay presentation only", () => {
    let state = createWorkspaceTabsState();
    for (const command of ["new-tab", "split-right", "split-down", "focus-next-pane", "close-tab", "close-pane"] as const) { state = workspaceTabsReducer(state, commandAction(command, state)); coherent(state); }
    expect(commandAction("close-tab", state)).toEqual({ type: "close-tab", tabId: state.panes[state.focusedPane]!.active });
  });
});

type Item = { id?: string; role?: string; label?: string; submenu?: FakeMenu; click?: () => void };
class FakeMenu {
  items: Item[];
  constructor(items: Item[] = []) { this.items = items; }
  append(item: Item): void { this.items.push(item); }
  getMenuItemById(id: string): Item | undefined {
    for (const item of this.items) {
      if (item.id === id) return item;
      const found = item.submenu?.getMenuItemById(id);
      if (found) return found;
    }
    return undefined;
  }
}
function harness(initial: FakeMenu | null) {
  let current = initial;
  const build = (rows: Array<Record<string, unknown>>): FakeMenu => new FakeMenu(rows.map(row => ({ ...row,
    ...(Array.isArray(row.submenu) ? { submenu: build(row.submenu) } : {}) })) as Item[]);
  const menu = { getApplicationMenu: () => current, buildFromTemplate: vi.fn(build),
    setApplicationMenu: vi.fn((value: FakeMenu) => { current = value; }) };
  return { menu: menu as unknown as Parameters<typeof installWorkspaceTabsMenu>[0]["menu"], current: () => current };
}

describe("native workspace tab commands", () => {
  it("extends existing View without replacing its controls and installs once", () => {
    const view = new FakeMenu([{ label: "Original zoom" }]);
    const original = new FakeMenu([{ label: "Edit" }, { label: "View", role: "viewMenu", submenu: view }]);
    const h = harness(original);
    installWorkspaceTabsMenu({ menu: h.menu, focusedStudio: () => undefined, platform: "darwin" });
    expect(h.current()).toBe(original);
    expect(view.items[0]!.label).toBe("Original zoom");
    expect(original.getMenuItemById("omni-workspace-new")).toBeDefined();
    const count = view.items.length;
    installWorkspaceTabsMenu({ menu: h.menu, focusedStudio: () => undefined, platform: "darwin" });
    expect(view.items).toHaveLength(count);
  });

  it("only delivers a presentation command to the current live Studio target", () => {
    const h = harness(null), send = vi.fn();
    let target: { isDestroyed(): boolean; send: typeof send } | undefined;
    installWorkspaceTabsMenu({ menu: h.menu, focusedStudio: () => target, platform: "linux" });
    const newTab = h.current()!.getMenuItemById("omni-workspace-new")!;
    newTab.click!(); expect(send).not.toHaveBeenCalled();
    target = { isDestroyed: () => true, send };
    newTab.click!(); expect(send).not.toHaveBeenCalled();
    target = { isDestroyed: () => false, send };
    newTab.click!(); expect(send).toHaveBeenCalledExactlyOnceWith(WORKSPACE_COMMAND_CHANNEL, "new-tab");
  });

  it("preserves an existing custom menu even if it has no View role", () => {
    const original = new FakeMenu([{ label: "Custom feature" }]), h = harness(original);
    installWorkspaceTabsMenu({ menu: h.menu, focusedStudio: () => undefined, platform: "win32" });
    expect(h.current()).toBe(original);
    expect(original.items[0]!.label).toBe("Custom feature");
    expect(original.getMenuItemById("omni-workspace-new")).toBeDefined();
  });

  it("accepts only the closed presentation command vocabulary", () => {
    expect(isWorkspaceCommand("navigate-back")).toBe(true);
    expect(isWorkspaceCommand("split-down")).toBe(true);
    expect(isWorkspaceCommand("focus-next-pane")).toBe(true);
    for (const value of ["execute", "load-brain", {}, undefined, "new-tab\u0000"]) expect(isWorkspaceCommand(value)).toBe(false);
  });
  it("adds a native Back menu entry using the same presentation-only command", () => {
    const h = harness(null), send = vi.fn();
    installWorkspaceTabsMenu({ menu: h.menu, platform: "win32", focusedStudio: () => ({ isDestroyed: () => false, send }) });
    h.current()!.getMenuItemById("omni-navigation-back")!.click!();
    expect(send).toHaveBeenCalledExactlyOnceWith(WORKSPACE_COMMAND_CHANNEL, "navigate-back");
  });
});

describe("workspace Back button presentation", () => {
  it("renders an accessible disabled root Back button without performing navigation", () => {
    const onBack = vi.fn(), html = renderToStaticMarkup(<WorkspaceBackButton canNavigateBack={false} onBack={onBack} />);
    expect(html).toContain('aria-label="Back"'); expect(html).toContain('disabled=""'); expect(html).toContain('title="Back (Alt+Left)"');
    expect(onBack).not.toHaveBeenCalled();
  });
  it("enables the existing titlebar control when presentation history exists", () => {
    expect(renderToStaticMarkup(<WorkspaceBackButton canNavigateBack onBack={vi.fn()} />)).not.toContain('disabled=""');
  });
  it("retained subpages inherit the same ID namespace but cannot present focused dialogs while hidden", () => {
    function Field() { const id = useWorkspaceDomIds(), presentation = useWorkspacePresentation(); return <input id={id("only-this-view")} data-visible={presentation.visible} data-focused={presentation.focused} />; }
    const html = renderToStaticMarkup(<WorkspaceDomScopeProvider prefix="retained-session"><WorkspacePresentationScope visible={false} focused={false}><Field /></WorkspacePresentationScope></WorkspaceDomScopeProvider>);
    expect(html).toContain('id="retained-session-only-this-view"'); expect(html).toContain('data-visible="false"'); expect(html).toContain('data-focused="false"');
  });
});
