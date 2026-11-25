import { useEffect, useRef, useState, type RefObject } from "react";
import { Icon } from "./icons";
import { NAVIGATION_BACK_EVENT, hasWorkspaceBackLayer, type BackScopeDetail, type BackScopeResult } from "./workspaceBackNavigation";

/** Registers an existing owner's semantic Previous/dismiss action, not a new cancel path. */
export function useWorkspaceBackScope(ref: RefObject<HTMLElement | null>, handler: () => BackScopeResult, available = true): void {
  const latest = useRef(handler); latest.current = handler;
  useEffect(() => {
    const element = ref.current; if (!element) return;
    element.setAttribute("data-navigation-back-scope", "");
    const back = (event: Event) => {
      const detail = (event as CustomEvent<BackScopeDetail>).detail;
      if (!detail) return;
      detail.result = latest.current();
      if (detail.result !== "none") event.preventDefault();
    };
    element.addEventListener(NAVIGATION_BACK_EVENT, back);
    return () => { element.removeEventListener(NAVIGATION_BACK_EVENT, back); element.removeAttribute("data-navigation-back-scope"); element.removeAttribute("data-navigation-back-available"); };
  }, [ref]);
  useEffect(() => { ref.current?.setAttribute("data-navigation-back-available", String(available)); }, [ref, available]);
}

export function WorkspaceBackButton({ canNavigateBack, onBack }: { canNavigateBack: boolean; onBack(): void }) {
  const [layer, setLayer] = useState(false);
  useEffect(() => {
    const update = () => setLayer(hasWorkspaceBackLayer(document));
    const observer = new MutationObserver(update);
    observer.observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ["open", "hidden", "inert", "aria-expanded", "aria-modal", "data-focused", "data-navigation-back-available"] });
    document.addEventListener("toggle", update, true); update();
    return () => { observer.disconnect(); document.removeEventListener("toggle", update, true); };
  }, []);
  return <button type="button" className="titlebar__back" aria-label="Back" title="Back (Alt+Left)" disabled={!canNavigateBack && !layer} onClick={onBack}>
    <Icon name="arrow" size={16} /><span className="visually-hidden">Back</span>
  </button>;
}
