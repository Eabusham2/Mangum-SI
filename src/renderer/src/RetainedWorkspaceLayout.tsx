import { useEffect, useId, useRef, useState, type Dispatch, type ReactNode } from "react";
import type { WorkspaceCommand } from "@shared/workspaceTabs";
import { commandAction, paneForTab, workspacePaneRects, type WorkspaceSession, type WorkspaceTabsAction, type WorkspaceTabsState } from "./workspaceTabsState";
import "./workspaceTabs.css";
import { WorkspaceDomScopeProvider } from "./WorkspaceDomScope";

const tabDragType = "application/x-omni-workspace-tab";
export interface WorkspaceVisibility { visible: boolean; focused: boolean }

export function RetainedWorkspaceLayout({ state, dispatch, renderSession, onNavigateBack }: {
  state: WorkspaceTabsState;
  dispatch: Dispatch<WorkspaceTabsAction>;
  renderSession(session: WorkspaceSession, visibility: WorkspaceVisibility): ReactNode;
  onNavigateBack?(): void;
}) {
  const scope = useId();
  const latestState = useRef(state); latestState.current = state;
  const back = useRef(onNavigateBack); back.current = onNavigateBack;
  const [menu, setMenu] = useState<{ tabId: string; paneId: string; x: number; y: number } | null>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const [viewOpen, setViewOpen] = useState(false);
  const [dragging, setDragging] = useState(false);
  const rects = workspacePaneRects(state.tree);

  useEffect(() => window.omni?.workspaceTabs?.onCommand(command => {
    if (command === "navigate-back") { back.current?.(); return; }
    dispatch(commandAction(command, latestState.current));
  }), [dispatch]);
  useEffect(() => {
    if (!menu && !viewOpen) return;
    const dismiss = (event: PointerEvent): void => {
      if (menuRef.current?.contains(event.target as Node)) return;
      setMenu(null); setViewOpen(false);
    };
    const escape = (event: globalThis.KeyboardEvent): void => {
      if (event.key === "Escape") { setMenu(null); setViewOpen(false); }
    };
    window.addEventListener("pointerdown", dismiss);
    window.addEventListener("keydown", escape);
    return () => { window.removeEventListener("pointerdown", dismiss); window.removeEventListener("keydown", escape); };
  }, [Boolean(menu), viewOpen]);

  const run = (command: WorkspaceCommand): void => {
    if (command === "navigate-back") back.current?.();
    else dispatch(commandAction(command, latestState.current));
    setViewOpen(false);
  };
  return <div className="workspace-tabs-layout">
    <div className="workspace-tabs-toolbar">
      <button className="workspace-tabs-new" aria-label="New tab" onClick={() => dispatch({ type: "new-home" })} title="Open a new Home tab"><span aria-hidden="true">＋</span> <span>New tab</span></button>
      <div className="workspace-tabs-view" ref={!menu ? menuRef : undefined}>
        <button aria-haspopup="menu" aria-expanded={viewOpen} onClick={() => setViewOpen(open => !open)}>View ▾</button>
        {viewOpen ? <div className="workspace-tabs-menu" role="menu">
          <button role="menuitem" onClick={() => run("split-right")}>Split right</button>
          <button role="menuitem" onClick={() => run("split-down")}>Split below</button>
          <button role="menuitem" onClick={() => run("focus-next-pane")}>Next pane</button>
          <button role="menuitem" disabled={rects.length < 2} onClick={() => run("close-pane")}>Close pane</button>
        </div> : null}
      </div>
    </div>
    <div className={`workspace-tabs-stage${dragging ? " is-dragging-tab" : ""}`}>
      {rects.map(rect => {
        const pane = state.panes[rect.id]!;
        return <div key={pane.id} className={`workspace-pane-chrome${state.focusedPane === pane.id ? " is-focused" : ""}`}
          data-workspace-pane={pane.id}
          style={{ left: `${rect.left}%`, top: `${rect.top}%`, width: `${rect.width}%`, height: `${rect.height}%` }}
          onPointerDownCapture={() => dispatch({ type: "focus-pane", paneId: pane.id })}>
          <div className="workspace-pane-tabbar" role="tablist" aria-label="Workspace tabs"
            onDragOver={event => { if (event.dataTransfer.types.includes(tabDragType)) event.preventDefault(); }}
            onDrop={event => { const tabId = event.dataTransfer.getData(tabDragType); if (tabId) { event.preventDefault(); dispatch({ type: "move-tab", tabId, paneId: pane.id }); } setDragging(false); }}>
            {pane.tabs.map(tabId => {
              const session = state.sessions[tabId]!, selected = pane.active === tabId;
              return <div key={tabId} className={`workspace-tab${selected ? " is-active" : ""}`} draggable
                onDragStart={event => { event.dataTransfer.setData(tabDragType, tabId); event.dataTransfer.effectAllowed = "move"; setDragging(true); }}
                onDragEnd={() => setDragging(false)}
                onContextMenu={event => { event.preventDefault(); setViewOpen(false); setMenu({ tabId, paneId: pane.id, x: event.clientX, y: event.clientY }); }}
                onDragOver={event => { if (event.dataTransfer.types.includes(tabDragType)) event.preventDefault(); }}
                onDrop={event => { const source = event.dataTransfer.getData(tabDragType); if (source) { event.preventDefault(); event.stopPropagation(); dispatch({ type: "move-tab", tabId: source, paneId: pane.id, before: tabId }); } setDragging(false); }}>
                <button role="tab" id={`${scope}-tab-${tabId}`} aria-controls={`${scope}-panel-${tabId}`} aria-selected={selected}
                  tabIndex={selected ? 0 : -1} title={session.label}
                  onClick={() => dispatch({ type: "focus-tab", tabId })}
                  onKeyDown={event => {
                    if (event.key !== "ArrowRight" && event.key !== "ArrowLeft" && event.key !== "Home" && event.key !== "End") return;
                    event.preventDefault();
                    const current = pane.tabs.indexOf(tabId);
                    const index = event.key === "Home" ? 0 : event.key === "End" ? pane.tabs.length - 1
                      : (current + (event.key === "ArrowRight" ? 1 : pane.tabs.length - 1)) % pane.tabs.length;
                    const next = pane.tabs[index]!;
                    dispatch({ type: "focus-tab", tabId: next });
                    event.currentTarget.closest('[role="tablist"]')?.querySelector<HTMLButtonElement>(`[data-tab-index="${index}"]`)?.focus();
                  }} data-tab-index={pane.tabs.indexOf(tabId)}>{session.kind === "home" ? "⌂" : "◉"} <span>{session.label}</span></button>
                <button className="workspace-tab-close" aria-label={`Close ${session.label} tab`} title="Close tab; keep its work and loaded state"
                  onClick={() => dispatch({ type: "close-tab", tabId })}>×</button>
              </div>;
            })}
            <button className="workspace-pane-new" aria-label="New tab in this pane" onClick={() => dispatch({ type: "new-home", paneId: pane.id })}>＋</button>
          </div>
          {dragging ? <div className="workspace-pane-drop-grid">
            {(["center", "right", "bottom"] as const).map(edge => <div key={edge} className={`workspace-pane-drop-${edge}`}
              onDragOver={event => { if (event.dataTransfer.types.includes(tabDragType)) event.preventDefault(); }}
              onDrop={event => { const tabId = event.dataTransfer.getData(tabDragType); if (tabId) { event.preventDefault(); dispatch({ type: "move-tab", tabId, paneId: pane.id, ...(edge === "center" ? {} : { edge }) }); } setDragging(false); }}>
              {edge === "center" ? "Move here" : edge === "right" ? "Split right" : "Split below"}
            </div>)}
          </div> : null}
        </div>;
      })}
      {/* Flat keyed hosts never change parent when moved between panes. Closing
          removes presentation only; React and the brain controller stay alive. */}
      {Object.values(state.sessions).map(session => {
        const pane = paneForTab(state, session.id), visible = pane?.active === session.id;
        const rect = visible ? rects.find(item => item.id === pane.id) : undefined;
        const focused = Boolean(visible && pane?.id === state.focusedPane);
        return <section key={session.id} id={`${scope}-panel-${session.id}`} role="tabpanel"
          aria-labelledby={visible ? `${scope}-tab-${session.id}` : undefined}
          className="workspace-session-host" hidden={!visible} inert={!visible}
          data-workspace-session={session.id} data-focused={focused || undefined}
          style={rect ? { left: `${rect.left}%`, top: `calc(${rect.top}% + var(--workspace-tab-h))`, width: `${rect.width}%`, height: `calc(${rect.height}% - var(--workspace-tab-h))` } : undefined}
          onPointerDownCapture={() => { if (pane) dispatch({ type: "focus-pane", paneId: pane.id }); }}
          onFocusCapture={() => { if (pane && state.focusedPane !== pane.id) dispatch({ type: "focus-pane", paneId: pane.id }); }}>
          <WorkspaceDomScopeProvider prefix={`${scope}-${session.id}`} visible={Boolean(visible)} focused={focused}>
            {renderSession(session, { visible: Boolean(visible), focused })}
          </WorkspaceDomScopeProvider>
        </section>;
      })}
    </div>
    {menu ? <div ref={menuRef} className="workspace-tabs-menu workspace-tabs-context" role="menu"
      style={{ left: Math.min(menu.x, Math.max(8, window.innerWidth - 210)), top: Math.min(menu.y, Math.max(8, window.innerHeight - 160)) }}>
      <button role="menuitem" onClick={() => { dispatch({ type: "split", axis: "row", paneId: menu.paneId, tabId: menu.tabId }); setMenu(null); }}>Move to split right</button>
      <button role="menuitem" onClick={() => { dispatch({ type: "split", axis: "column", paneId: menu.paneId, tabId: menu.tabId }); setMenu(null); }}>Move to split below</button>
      <button role="menuitem" onClick={() => { dispatch({ type: "close-tab", tabId: menu.tabId }); setMenu(null); }}>Close tab</button>
    </div> : null}
  </div>;
}
