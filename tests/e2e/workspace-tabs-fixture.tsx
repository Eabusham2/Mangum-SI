import React, { useEffect, useReducer, useState } from "react";
import { createRoot } from "react-dom/client";
import { App } from "../../src/renderer/src/App";
import { RetainedWorkspaceLayout } from "../../src/renderer/src/RetainedWorkspaceLayout";
import { createWorkspaceTabsState, focusedSession, workspaceTabsReducer, type WorkspaceSession } from "../../src/renderer/src/workspaceTabsState";
import { useWorkspaceDomIds } from "../../src/renderer/src/WorkspaceDomScope";
import type { WorkspaceCommand } from "../../src/shared/workspaceTabs";
import "../../src/renderer/src/styles.css";

const commands = new Set<(command: WorkspaceCommand) => void>();
const fixture = {
  mounts: {} as Record<string, number>, unmounts: {} as Record<string, number>,
  command(command: WorkspaceCommand) { for (const callback of commands) callback(command); },
  emit(brainId: string, delta: string) { window.dispatchEvent(new CustomEvent("fixture-brain-event", { detail: { brainId, delta } })); }
};
Object.assign(window, { __tabsFixture: fixture });
function Probe({ session }: { session: WorkspaceSession }) {
  const id = useWorkspaceDomIds();
  const [draft, setDraft] = useState(""), [queue, setQueue] = useState<string[]>([]), [output, setOutput] = useState("");
  useEffect(() => {
    fixture.mounts[session.id] = (fixture.mounts[session.id] ?? 0) + 1;
    const event = (event: Event) => {
      const detail = (event as CustomEvent<{ brainId: string; delta: string }>).detail;
      if (session.kind === "brain" && detail.brainId === session.brainId) setOutput(previous => previous + detail.delta);
    };
    window.addEventListener("fixture-brain-event", event);
    return () => { fixture.unmounts[session.id] = (fixture.unmounts[session.id] ?? 0) + 1; window.removeEventListener("fixture-brain-event", event); };
  }, [session.id]);
  return <div style={{ padding: 20 }}>
    <h2>{session.label} · inert retained controller</h2>
    <label htmlFor={id("fixture-draft")}>Draft {session.label}</label>
    <textarea id={id("fixture-draft")} value={draft} onChange={event => setDraft(event.target.value)} />
    <button onClick={() => setQueue(previous => [...previous, draft])}>Queue {session.label}</button>
    <output data-probe-queue={session.id}>{queue.join(" | ")}</output>
    <output data-probe-output={session.id}>{output}</output>
  </div>;
}
function LayoutFixture() {
  const [state, dispatch] = useReducer(workspaceTabsReducer, undefined, createWorkspaceTabsState);
  return <>
    <div style={{ height: 40, display: "flex", gap: 8 }}>
      <span>Inert UI state only · no engine or resource claim</span>
      {(["a", "b"] as const).map(brainId => <button key={brainId} onClick={() => {
        const source = focusedSession(state);
        dispatch({ type: "open-brain", brainId, label: brainId.toUpperCase(), ...(source.kind === "home" ? { sourceHome: source.id } : {}) });
      }}>Open {brainId.toUpperCase()}</button>)}
    </div>
    <div className="app-shell" style={{ height: "calc(100dvh - 40px)", ["--titlebar-total-h" as string]: "0px" }}>
      <RetainedWorkspaceLayout state={state} dispatch={dispatch} renderSession={session => <Probe session={session} />} />
    </div>
  </>;
}
const app = new URLSearchParams(window.location.search).has("app");
if (!app) {
  // Only the presentation command subscription exists. No brain/engine API.
  window.omni = { workspaceTabs: { onCommand(callback) { commands.add(callback); return () => commands.delete(callback); } } } as unknown as NonNullable<Window["omni"]>;
}
createRoot(document.getElementById("root")!).render(app ? <App /> : <LayoutFixture />);
