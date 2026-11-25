import { useEffect, useId, useRef, useState } from "react";
import { Icon } from "./icons";
import { OnboardingProfileStep, type OnboardingProfileApi } from "./OnboardingProfileStep";
import { ONBOARDING_EMAIL_URL, ONBOARDING_GITHUB_URL } from "./onboardingTutorial";
import { useWorkspaceBackScope } from "./WorkspaceBackButton";
import { McpLibrary } from "./McpLibrary";
import type { McpLibraryApi } from "../../shared/mcpLibrary";
import "./onboarding.css";

export const PERSONALIZATION_PANEL_ID = "personalization-panel";
type PersonalizationView = "about-you" | "mcp-library";
const PERSONALIZATION_VIEWS = [{ id: "about-you", label: "About you" }, { id: "mcp-library", label: "MCP Library" }] as const;

export function PersonalizationHelpLinks() {
  const [error, setError] = useState("");
  const active = useRef(true);
  useEffect(() => { active.current = true; return () => { active.current = false; }; }, []);
  return <details>
    <summary>Help</summary>
    <div className="onboarding-credit-links">
      {[{ href: ONBOARDING_EMAIL_URL, label: "Contact" }, { href: ONBOARDING_GITHUB_URL, label: "GitHub" }].map(link =>
        <a key={link.href} className="button button--ghost" href={link.href}
          target={link.href.startsWith("https:") ? "_blank" : undefined} rel="noopener noreferrer"
          onClick={event => {
            const open = window.omni?.window?.openExternal;
            if (!open) return;
            event.preventDefault(); setError("");
            void window.omni!.window.openExternal(link.href).catch(() => { if (active.current) setError("This link could not open. Copy its address to open it instead."); });
          }}>{link.label}</a>)}
    </div>
    {error ? <p className="onboarding-profile__message" role="status">{error}</p> : null}
  </details>;
}

export function PersonalizationPanelContents({ api, titleId, heading, onClose, mcp, view = "about-you", onView,
  showProfile = true, showLibrary = false }: {
  api?: OnboardingProfileApi; titleId: string; heading?: React.Ref<HTMLHeadingElement>; onClose(): void;
  mcp?: Partial<McpLibraryApi>; view?: PersonalizationView; onView?(view: PersonalizationView): void; showProfile?: boolean; showLibrary?: boolean;
}) {
  return <>
    <header className="onboarding-header">
      <h2 id={titleId} ref={heading} tabIndex={-1}>Personalization</h2>
      <button type="button" className="button button--ghost" aria-label="Close personalization" onClick={onClose}>
        <Icon name="close" size={16} />Close
      </button>
    </header>
    {onView ? <nav className="onboarding-steps personalization-tabs" role="tablist" aria-label="Personalization settings">
      {PERSONALIZATION_VIEWS.map(item => <button key={item.id} id={`${titleId}-${item.id}-tab`} data-view={item.id} type="button" role="tab"
        aria-controls={`${titleId}-${item.id}`} aria-selected={view === item.id} tabIndex={view === item.id ? 0 : -1}
        onClick={() => onView(item.id)} onKeyDown={event => {
          const next = event.key === "Home" ? "about-you" : event.key === "End" ? "mcp-library"
            : event.key === "ArrowLeft" || event.key === "ArrowRight" ? view === "about-you" ? "mcp-library" : "about-you" : undefined;
          if (!next) return;
          event.preventDefault(); onView(next);
          event.currentTarget.parentElement?.querySelector<HTMLButtonElement>(`[data-view="${next}"]`)?.focus();
        }}>{item.label}</button>)}
    </nav> : null}
    <div className="onboarding-body personalization-view" id={`${titleId}-about-you`} hidden={view !== "about-you"}
      role={onView ? "tabpanel" : undefined} aria-labelledby={onView ? `${titleId}-about-you-tab` : undefined}>
      {showProfile ? <OnboardingProfileStep api={api} showTutorialHints={false} /> : null}
      {showProfile ? <PersonalizationHelpLinks /> : null}
    </div>
    {onView ? <div className="onboarding-body personalization-view" id={`${titleId}-mcp-library`} hidden={view !== "mcp-library"}
      role="tabpanel" aria-labelledby={`${titleId}-mcp-library-tab`}>
      {showLibrary ? <McpLibrary api={mcp} active={view === "mcp-library"} /> : null}
    </div> : null}
  </>;
}

/** A settings surface, not a tutorial step; opening reads but never saves or learns. */
export function PersonalizationPanel({ api, onClose, id = PERSONALIZATION_PANEL_ID, initialView = "about-you" }: {
  api?: OnboardingProfileApi; onClose(): void; id?: string; initialView?: PersonalizationView;
}) {
  const dialog = useRef<HTMLDialogElement>(null), panel = useRef<HTMLElement>(null), heading = useRef<HTMLHeadingElement>(null);
  const close = useRef(onClose); close.current = onClose;
  const [views, setViews] = useState(() => ({ current: initialView, profile: initialView === "about-you", library: initialView === "mcp-library" }));
  const titleId = useId();
  useWorkspaceBackScope(panel, () => { close.current(); return "handled"; });
  useEffect(() => {
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : undefined;
    const modal = dialog.current;
    if (modal && !modal.open) modal.showModal();
    heading.current?.focus({ preventScroll: true });
    return () => {
      modal?.close();
      if (previous?.isConnected) previous.focus({ preventScroll: true });
    };
  }, []);
  return <dialog ref={dialog} id={id} className="onboarding-backdrop"
    aria-modal="true" aria-labelledby={titleId}
    onCancel={event => { event.preventDefault(); event.stopPropagation(); close.current(); }}
    onClick={event => { if (event.target === event.currentTarget) close.current(); }}>
    <section ref={panel} className="onboarding-tour" tabIndex={-1}>
      <PersonalizationPanelContents api={api} titleId={titleId} heading={heading} onClose={onClose}
        mcp={typeof window !== "undefined" ? window.omni?.mcp : undefined} view={views.current} showProfile={views.profile} showLibrary={views.library}
        onView={current => setViews(previous => ({ current, profile: previous.profile || current === "about-you", library: previous.library || current === "mcp-library" }))} />
    </section>
  </dialog>;
}
