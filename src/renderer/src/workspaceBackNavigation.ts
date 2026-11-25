export type WorkspaceNavigationView = "chat" | "data" | "map" | "tools" | "settings";
export interface WorkspaceNavigationLocation { sessionId: string; page: "library" | "build" | "workspace"; view?: WorkspaceNavigationView }
export interface WorkspaceNavigationRequest { sequence: number; location: WorkspaceNavigationLocation }
const key = (value: WorkspaceNavigationLocation) => JSON.stringify([value.sessionId, value.page, value.page === "workspace" ? value.view ?? "chat" : null]);

/** Presentation history only: callers restore already-retained owners, never load a brain. */
export class WorkspaceBackHistory {
  private entries: WorkspaceNavigationLocation[] = [];
  private cursor = -1;
  private restoring?: string;
  record(location: WorkspaceNavigationLocation): boolean {
    const identity = key(location);
    if (this.restoring) {
      if (this.restoring === identity) this.restoring = undefined;
      return false;
    }
    if (this.cursor >= 0 && key(this.entries[this.cursor]!) === identity) return false;
    this.entries = [...this.entries.slice(0, this.cursor + 1), { ...location }]; this.cursor++;
    return true;
  }
  canBack(valid: (location: WorkspaceNavigationLocation) => boolean): boolean {
    return this.entries.slice(0, this.cursor).some(valid);
  }
  back(valid: (location: WorkspaceNavigationLocation) => boolean): WorkspaceNavigationLocation | undefined {
    for (let index = this.cursor - 1; index >= 0; index--) {
      const target = this.entries[index]!;
      if (!valid(target)) continue;
      this.cursor = index; this.restoring = key(target); return { ...target };
    }
    return undefined;
  }
  forgetSession(sessionId: string): void {
    const before = this.entries.slice(0, this.cursor + 1).filter(location => location.sessionId !== sessionId).length;
    const restoring = this.entries.find(location => key(location) === this.restoring);
    this.entries = this.entries.filter(location => location.sessionId !== sessionId);
    this.cursor = Math.min(before - 1, this.entries.length - 1);
    if (restoring?.sessionId === sessionId) this.restoring = undefined;
  }
}

export type WorkspaceBackSource = "button" | "keyboard" | "native" | "browser";
/** A hardware gesture may arrive through both Chromium and Electron, but real repeated clicks remain distinct. */
export class WorkspaceBackInputGate {
  private last?: { source: WorkspaceBackSource; at: number };
  accept(source: WorkspaceBackSource, at: number): boolean {
    if (source !== "button" && this.last && this.last.source !== "button" && this.last.source !== source && at >= this.last.at && at - this.last.at < 80) return false;
    this.last = { source, at }; return true;
  }
}

export interface BackKey { key: string; altKey?: boolean; metaKey?: boolean; ctrlKey?: boolean; shiftKey?: boolean; defaultPrevented?: boolean; isComposing?: boolean }
export function workspaceBackKey(event: BackKey, editing = false, mac = false): boolean {
  if (event.defaultPrevented || event.isComposing) return false;
  if (event.key === "BrowserBack" || event.key === "GoBack") return true;
  if (editing) return false;
  return event.key === "ArrowLeft" && event.altKey === true && !event.ctrlKey && !event.metaKey && !event.shiftKey ||
    mac && event.key === "[" && event.metaKey === true && !event.ctrlKey && !event.altKey && !event.shiftKey;
}

/** Keeps a browser/PWA Back gesture in this document; it does not use URLs as app routes. */
export function installDocumentBackGuard(target: Pick<Window, "addEventListener" | "removeEventListener">,
  history: Pick<History, "state" | "pushState">, href: string, back: () => void): () => void {
  let active = true;
  const marker = "omniWorkspaceBackGuard";
  const arm = () => {
    if (!active) return;
    const previous = history.state;
    const value = previous && typeof previous === "object" && !Array.isArray(previous) ? previous as Record<string, unknown> : {};
    history.pushState({ ...value, [marker]: true }, "", href);
  };
  try { if (!(history.state && typeof history.state === "object" && history.state[marker] === true)) arm(); }
  catch { return () => {}; }
  const pop = () => { if (active) { back(); try { arm(); } catch { /* No navigation outside the app is requested. */ } } };
  target.addEventListener("popstate", pop);
  return () => { active = false; target.removeEventListener("popstate", pop); };
}

export const NAVIGATION_BACK_EVENT = "omni:navigation-back";
export type BackScopeResult = "handled" | "blocked" | "none";
export interface BackScopeDetail { result: BackScopeResult }
const visible = (element: Element): boolean => !element.closest("[hidden], [inert]") && element.getClientRects().length > 0;
const topVisible = (root: ParentNode, selector: string): HTMLElement | undefined => [...root.querySelectorAll<HTMLElement>(selector)].filter(visible).at(-1);
const dispatchScope = (element: HTMLElement): BackScopeResult => {
  const detail: BackScopeDetail = { result: "none" };
  element.dispatchEvent(new CustomEvent<BackScopeDetail>(NAVIGATION_BACK_EVENT, { detail, cancelable: true }));
  return detail.result;
};

/** Modal owners keep their cancel/approval rules. Unknown modal UI consumes Back. */
export function dismissWorkspaceBackLayer(document: Document): BackScopeResult {
  const native = document.activeElement?.closest<HTMLDialogElement>("dialog[open]") ?? topVisible(document, "dialog[open]") as HTMLDialogElement | undefined;
  if (native && visible(native)) {
    // Reuse the actual tutorial's Previous action before treating first-step Back as Skip.
    const previous = native.matches(".onboarding-backdrop") ? native.querySelector<HTMLButtonElement>(".onboarding-navigation button:first-child") : null;
    if (previous && !previous.disabled) { previous.click(); return "handled"; }
    const scoped = dispatchScope(native); if (scoped !== "none") return scoped;
    native.dispatchEvent(new Event("cancel", { cancelable: true }));
    return "handled"; // Never close() a dialog behind its React owner.
  }
  const modal = topVisible(document, '[role="dialog"][aria-modal="true"]');
  if (modal) { const result = dispatchScope(modal); return result === "none" ? "blocked" : result; }
  let popup: HTMLElement | undefined;
  try { popup = topVisible(document, ":popover-open"); } catch { /* Older browser without popovers. */ }
  if (popup) {
    const appearance = popup.closest(".appearance-control")?.querySelector<HTMLButtonElement>(".appearance-trigger[aria-expanded=true]");
    if (appearance) appearance.click();
    else if (typeof popup.hidePopover === "function") popup.hidePopover();
    else return "blocked";
    return "handled";
  }
  if (topVisible(document, '[role="menu"]')) {
    document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
    return "handled";
  }
  return "none";
}

/** Focused wizard steps or other explicit presentation owners get first refusal. */
export function dispatchFocusedBackScope(document: Document): BackScopeResult {
  const focused = document.querySelector<HTMLElement>('[data-workspace-session][data-focused="true"]');
  const scope = focused && topVisible(focused, "[data-navigation-back-scope]");
  return scope ? dispatchScope(scope) : "none";
}
export function hasWorkspaceBackLayer(document: Document): boolean {
  if (topVisible(document, 'dialog[open], [role="dialog"][aria-modal="true"], [role="menu"]')) return true;
  const focused = document.querySelector<HTMLElement>('[data-workspace-session][data-focused="true"]');
  if (focused && topVisible(focused, '[data-navigation-back-available="true"]')) return true;
  try { return Boolean(topVisible(document, ":popover-open")); } catch { return false; }
}
