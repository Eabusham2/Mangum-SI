import { useEffect, useId, useRef, useState } from "react";
import type { PluginsApi } from "../../shared/plugins";
import { PluginManager } from "./PluginManager";
import { Icon } from "./icons";
import { useWorkspaceBackScope } from "./WorkspaceBackButton";
import "./onboarding.css";

export const APPLICATION_ADDONS_PANEL_ID = "application-addons-panel";

/** The existing manager, available without selecting, loading or creating a brain. */
export function ApplicationAddonsPanel({ api, onClose }: { api?: PluginsApi; onClose(): void }) {
  const dialog = useRef<HTMLDialogElement>(null), panel = useRef<HTMLElement>(null), heading = useRef<HTMLHeadingElement>(null);
  const close = useRef(onClose); close.current = onClose;
  const titleId = useId(), [notice, setNotice] = useState("");
  useWorkspaceBackScope(panel, () => { close.current(); return "handled"; });
  useEffect(() => {
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : undefined;
    const modal = dialog.current; if (modal && !modal.open) modal.showModal(); heading.current?.focus({ preventScroll: true });
    return () => { modal?.close(); if (previous?.isConnected) previous.focus({ preventScroll: true }); };
  }, []);
  return <dialog ref={dialog} id={APPLICATION_ADDONS_PANEL_ID} className="onboarding-backdrop" aria-modal="true" aria-labelledby={titleId}
    onCancel={event => { event.preventDefault(); event.stopPropagation(); close.current(); }}
    onClick={event => { if (event.target === event.currentTarget) close.current(); }}>
    <section ref={panel} className="onboarding-tour" tabIndex={-1}>
      <header className="onboarding-header"><h2 id={titleId} ref={heading} tabIndex={-1}>Add-ons</h2>
        <button type="button" className="button button--ghost" aria-label="Close add-ons" onClick={() => close.current()}><Icon name="close" size={16} />Close</button></header>
      <div className="onboarding-body"><PluginManager api={api} onNotice={setNotice} />
        {notice ? <p role="status" className="plugin-manager__notice">{notice}</p> : null}</div>
    </section>
  </dialog>;
}
