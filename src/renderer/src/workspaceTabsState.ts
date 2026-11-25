import type { WorkspaceCommand } from "../../shared/workspaceTabs";

export type WorkspaceSession =
  | { id: string; kind: "home"; label: string }
  | { id: string; kind: "brain"; brainId: string; label: string };
export interface WorkspacePane { id: string; tabs: string[]; active: string }
export type WorkspacePaneTree =
  | { kind: "pane"; id: string }
  | { kind: "split"; id: string; axis: "row" | "column"; first: WorkspacePaneTree; second: WorkspacePaneTree };
export interface WorkspaceTabsState {
  sequence: number;
  sessions: Record<string, WorkspaceSession>;
  panes: Record<string, WorkspacePane>;
  tree: WorkspacePaneTree;
  focusedPane: string;
}
export type WorkspaceTabsAction =
  | { type: "new-home"; paneId?: string }
  | { type: "open-brain"; brainId: string; label: string; sourceHome?: string; reveal?: boolean }
  | { type: "label"; brainId: string; label: string }
  | { type: "focus-pane"; paneId: string }
  | { type: "focus-tab"; tabId: string; paneId?: string }
  | { type: "close-tab"; tabId: string }
  | { type: "split"; axis: "row" | "column"; paneId?: string; tabId?: string }
  | { type: "move-tab"; tabId: string; paneId: string; before?: string; edge?: "right" | "bottom" }
  | { type: "close-pane"; paneId?: string }
  | { type: "next-pane" }
  | { type: "forget-brain"; brainId: string };

export function createWorkspaceTabsState(): WorkspaceTabsState {
  return {
    sequence: 1,
    sessions: { "home:1": { id: "home:1", kind: "home", label: "Home" } },
    panes: { "pane:1": { id: "pane:1", tabs: ["home:1"], active: "home:1" } },
    tree: { kind: "pane", id: "pane:1" },
    focusedPane: "pane:1"
  };
}

export function paneOrder(tree: WorkspacePaneTree): string[] {
  return tree.kind === "pane" ? [tree.id] : [...paneOrder(tree.first), ...paneOrder(tree.second)];
}
export function paneForTab(state: WorkspaceTabsState, tabId: string): WorkspacePane | undefined {
  return Object.values(state.panes).find(pane => pane.tabs.includes(tabId));
}
export function focusedSession(state: WorkspaceTabsState): WorkspaceSession {
  return state.sessions[state.panes[state.focusedPane]!.active]!;
}
export function brainSessionId(brainId: string): string { return `brain:${brainId}`; }

function editTree(tree: WorkspacePaneTree, id: string, replacement: WorkspacePaneTree): WorkspacePaneTree {
  if (tree.kind === "pane") return tree.id === id ? replacement : tree;
  return { ...tree, first: editTree(tree.first, id, replacement), second: editTree(tree.second, id, replacement) };
}
function removeTreePane(tree: WorkspacePaneTree, id: string): WorkspacePaneTree | undefined {
  if (tree.kind === "pane") return tree.id === id ? undefined : tree;
  const first = removeTreePane(tree.first, id), second = removeTreePane(tree.second, id);
  return first && second ? { ...tree, first, second } : first ?? second;
}
function newHome(state: WorkspaceTabsState, paneId: string): string {
  const id = `home:${++state.sequence}`;
  state.sessions[id] = { id, kind: "home", label: "Home" };
  state.panes[paneId]!.tabs.push(id);
  state.panes[paneId]!.active = id;
  return id;
}
function removeTab(state: WorkspaceTabsState, tabId: string): void {
  const pane = paneForTab(state, tabId);
  if (!pane) return;
  const index = pane.tabs.indexOf(tabId);
  pane.tabs.splice(index, 1);
  if (!pane.tabs.length) newHome(state, pane.id);
  else if (pane.active === tabId) pane.active = pane.tabs[Math.min(index, pane.tabs.length - 1)]!;
}
function splitPane(state: WorkspaceTabsState, paneId: string, axis: "row" | "column", tabId?: string): string {
  const pane = state.panes[paneId];
  if (!pane) return state.focusedPane;
  const id = `pane:${++state.sequence}`;
  state.panes[id] = { id, tabs: [], active: "" };
  state.tree = editTree(state.tree, paneId, {
    kind: "split", id: `split:${state.sequence}`, axis,
    first: { kind: "pane", id: paneId }, second: { kind: "pane", id }
  });
  if (tabId && state.sessions[tabId]) {
    removeTab(state, tabId);
    state.panes[id]!.tabs = [tabId]; state.panes[id]!.active = tabId;
  } else newHome(state, id);
  state.focusedPane = id;
  return id;
}

/** Presentation only: removing a tab never removes its retained session. */
export function workspaceTabsReducer(previous: WorkspaceTabsState, action: WorkspaceTabsAction): WorkspaceTabsState {
  if (action.type === "focus-pane" && action.paneId === previous.focusedPane) return previous;
  if (action.type === "focus-tab" && previous.panes[previous.focusedPane]?.active === action.tabId) return previous;
  const state: WorkspaceTabsState = {
    ...previous,
    sessions: { ...previous.sessions },
    panes: Object.fromEntries(Object.entries(previous.panes).map(([id, pane]) => [id, { ...pane, tabs: [...pane.tabs] }]))
  };
  const focused = state.panes[state.focusedPane]!;
  switch (action.type) {
    case "new-home": {
      const id = action.paneId && state.panes[action.paneId] ? action.paneId : state.focusedPane;
      newHome(state, id); state.focusedPane = id; break;
    }
    case "open-brain": {
      const id = brainSessionId(action.brainId);
      state.sessions[id] = { id, kind: "brain", brainId: action.brainId, label: action.label };
      const existing = paneForTab(state, id);
      // A background/closed create result gets an owner, not permission to take focus.
      if (action.reveal === false) break;
      if (existing) { existing.active = id; state.focusedPane = existing.id; break; }
      const source = action.sourceHome && paneForTab(state, action.sourceHome);
      const target = source || focused;
      if (source && action.sourceHome) {
        const index = source.tabs.indexOf(action.sourceHome);
        source.tabs.splice(index, 1, id);
      } else target.tabs.push(id);
      target.active = id; state.focusedPane = target.id; break;
    }
    case "label": {
      const id = brainSessionId(action.brainId), current = state.sessions[id];
      if (current) state.sessions[id] = { ...current, label: action.label };
      break;
    }
    case "focus-pane": if (state.panes[action.paneId]) state.focusedPane = action.paneId; break;
    case "focus-tab": {
      if (!state.sessions[action.tabId]) break;
      const existing = paneForTab(state, action.tabId);
      if (existing) { existing.active = action.tabId; state.focusedPane = existing.id; }
      else {
        const target = state.panes[action.paneId ?? state.focusedPane] ?? focused;
        target.tabs.push(action.tabId); target.active = action.tabId; state.focusedPane = target.id;
      }
      break;
    }
    case "close-tab": removeTab(state, action.tabId); break;
    case "split": splitPane(state, action.paneId ?? state.focusedPane, action.axis, action.tabId); break;
    case "move-tab": {
      if (!state.sessions[action.tabId] || !state.panes[action.paneId]) break;
      if (action.edge) { splitPane(state, action.paneId, action.edge === "right" ? "row" : "column", action.tabId); break; }
      const target = state.panes[action.paneId]!;
      if (action.before === action.tabId) break;
      const source = paneForTab(state, action.tabId);
      if (source?.id === target.id) source.tabs = source.tabs.filter(id => id !== action.tabId);
      else removeTab(state, action.tabId);
      const before = action.before ? target.tabs.indexOf(action.before) : -1;
      target.tabs.splice(before < 0 ? target.tabs.length : before, 0, action.tabId);
      target.active = action.tabId; state.focusedPane = target.id; break;
    }
    case "close-pane": {
      const id = action.paneId ?? state.focusedPane;
      if (!state.panes[id] || Object.keys(state.panes).length === 1) break;
      const order = paneOrder(state.tree), index = order.indexOf(id);
      const target = state.panes[order[index === 0 ? 1 : index - 1]!]!;
      target.tabs.push(...state.panes[id]!.tabs);
      target.active = state.panes[id]!.active;
      delete state.panes[id]; state.tree = removeTreePane(state.tree, id)!; state.focusedPane = target.id;
      break;
    }
    case "next-pane": {
      const order = paneOrder(state.tree);
      state.focusedPane = order[(order.indexOf(state.focusedPane) + 1) % order.length]!; break;
    }
    case "forget-brain": {
      const id = brainSessionId(action.brainId);
      removeTab(state, id); delete state.sessions[id]; break;
    }
  }
  return state;
}

export function commandAction(command: WorkspaceCommand, state: WorkspaceTabsState): WorkspaceTabsAction {
  switch (command) {
    // The layout sends Back to presentation history before reaching this reducer.
    case "navigate-back": return { type: "focus-pane", paneId: state.focusedPane };
    case "new-tab": return { type: "new-home" };
    case "close-tab": return { type: "close-tab", tabId: state.panes[state.focusedPane]!.active };
    case "split-right": return { type: "split", axis: "row" };
    case "split-down": return { type: "split", axis: "column" };
    case "close-pane": return { type: "close-pane" };
    case "focus-next-pane": return { type: "next-pane" };
  }
}

export interface WorkspacePaneRect { id: string; left: number; top: number; width: number; height: number }
export function workspacePaneRects(tree: WorkspacePaneTree, rect = { left: 0, top: 0, width: 100, height: 100 }): WorkspacePaneRect[] {
  if (tree.kind === "pane") return [{ id: tree.id, ...rect }];
  const first = { ...rect }, second = { ...rect };
  if (tree.axis === "row") { first.width /= 2; second.width /= 2; second.left += first.width; }
  else { first.height /= 2; second.height /= 2; second.top += first.height; }
  return [...workspacePaneRects(tree.first, first), ...workspacePaneRects(tree.second, second)];
}
