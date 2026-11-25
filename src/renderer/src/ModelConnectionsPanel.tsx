import { useEffect, useRef } from "react";
import type { ExternalAdviceApi } from "../../shared/externalAdvice";
import { ExternalAdvicePanel } from "./ExternalAdvicePanel";
import { useWorkspaceBackScope } from "./WorkspaceBackButton";
import "./onboarding.css";

export const MODEL_CONNECTIONS_PANEL_ID = "model-connections-panel";

/** App-owned setup: opening never selects or loads a brain. */
export function ModelConnectionsPanel({ api, onClose }: { api?: ExternalAdviceApi; onClose(): void }) {
  const dialog = useRef<HTMLDialogElement>(null), close = useRef(onClose);
  close.current = onClose;
  useWorkspaceBackScope(dialog, () => { close.current(); return "handled"; });
  useEffect(() => {
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : undefined;
    const modal = dialog.current;
    if (modal && !modal.open) modal.showModal();
    modal?.querySelector<HTMLButtonElement>("button")?.focus({ preventScroll: true });
    return () => { modal?.close(); if (previous?.isConnected) previous.focus({ preventScroll: true }); };
  }, []);
  return <dialog ref={dialog} id={MODEL_CONNECTIONS_PANEL_ID} className="onboarding-backdrop model-connections-dialog"
    aria-modal="true" aria-label="Model connections"
    onCancel={event => { event.preventDefault(); event.stopPropagation(); close.current(); }}
    onClick={event => { if (event.target === event.currentTarget) close.current(); }}>
    <ExternalAdvicePanel api={api} embedded hidden={false} onClose={() => close.current()} />
  </dialog>;
}
