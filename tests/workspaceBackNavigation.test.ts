import { readFileSync } from "node:fs";
import { describe, expect, it, vi } from "vitest";
import ts from "typescript";
import {
  NAVIGATION_BACK_EVENT, WorkspaceBackHistory, WorkspaceBackInputGate, dismissWorkspaceBackLayer,
  dispatchFocusedBackScope, hasWorkspaceBackLayer, installDocumentBackGuard, workspaceBackKey,
  type BackScopeDetail, type WorkspaceNavigationLocation
} from "../src/renderer/src/workspaceBackNavigation";
import { brainSessionId, commandAction, createWorkspaceTabsState, focusedSession, paneForTab, workspaceTabsReducer } from "../src/renderer/src/workspaceTabsState";

const home = (page: "library" | "build" = "library"): WorkspaceNavigationLocation => ({ sessionId: "home:1", page });
const brain = (view: "chat" | "settings" | "data" | "map" | "tools" = "chat", id = "a"): WorkspaceNavigationLocation => ({ sessionId: brainSessionId(id), page: "workspace", view });
const valid = () => true;

describe("workspace Back — inert presentation history, no native brain work", () => {
  it("starts disabled and deduplicates the same page without manufacturing Home", () => {
    const history = new WorkspaceBackHistory(); expect(history.back(valid)).toBeUndefined();
    expect(history.record(home())).toBe(true); expect(history.record(home())).toBe(false);
    expect(history.canBack(valid)).toBe(false); expect(history.back(valid)).toBeUndefined();
  });
  it("walks actual Home, setup and workspace subpage visits in reverse order", () => {
    const history = new WorkspaceBackHistory();
    const visits = [home(), home("build"), brain(), brain("data"), brain("settings")];
    visits.forEach(location => history.record(location));
    for (const target of visits.slice(0, -1).reverse()) {
      expect(history.back(valid)).toEqual(target); history.record(target);
    }
    expect(history.canBack(valid)).toBe(false);
  });
  it("waits for the exact retained target and accepts a no-op page acknowledgement", () => {
    const history = new WorkspaceBackHistory(); [home(), home("build"), brain()].forEach(location => history.record(location));
    const requested = history.back(valid)!; expect(requested).toEqual(home("build"));
    history.record(brain()); // An earlier effect from the old focused owner is not a new visit.
    history.record(requested); // ACK must work even if the retained Home is already on Build.
    history.record(home()); expect(history.back(valid)).toEqual(home("build"));
  });
  it("new intentional navigation after Back truncates the abandoned forward visits", () => {
    const history = new WorkspaceBackHistory(); [home(), brain(), brain("tools")].forEach(location => history.record(location));
    const target = history.back(valid)!; history.record(target); history.record(brain("settings"));
    expect(history.back(valid)).toEqual(brain()); history.record(brain());
    expect(history.back(valid)).toEqual(home());
  });
  it("skips deleted or otherwise invalid owners instead of recreating or loading them", () => {
    const history = new WorkspaceBackHistory(); [home(), brain("chat", "deleted"), brain()].forEach(location => history.record(location));
    expect(history.back(location => location.sessionId !== brainSessionId("deleted"))).toEqual(home());
  });
  it("forgetting a target during restoration cannot leave later navigation permanently suppressed", () => {
    const history = new WorkspaceBackHistory(); [home(), brain("chat", "deleted"), brain()].forEach(location => history.record(location));
    expect(history.back(valid)).toEqual(brain("chat", "deleted")); history.forgetSession(brainSessionId("deleted"));
    expect(history.record(brain("settings"))).toBe(true); expect(history.back(valid)).toEqual(home());
  });
  it("Back can reveal the existing closed owner without replacing retained session identity", () => {
    let tabs = createWorkspaceTabsState();
    tabs = workspaceTabsReducer(tabs, { type: "open-brain", brainId: "a", label: "A", sourceHome: "home:1" });
    const owner = tabs.sessions["home:1"];
    expect(paneForTab(tabs, "home:1")).toBeUndefined();
    tabs = workspaceTabsReducer(tabs, { type: "focus-tab", tabId: "home:1" });
    expect(focusedSession(tabs).id).toBe("home:1"); expect(tabs.sessions["home:1"]).toBe(owner);
    expect(tabs.sessions[brainSessionId("a")]).toBeDefined();
  });
  it("the reducer fallback for an unintercepted native Back is harmless and creates no tabs", () => {
    const tabs = createWorkspaceTabsState();
    expect(workspaceTabsReducer(tabs, commandAction("navigate-back", tabs))).toEqual(tabs);
  });
  it("recognizes dedicated system Back, Alt+Left and Mac Command+[ while respecting editing", () => {
    expect(workspaceBackKey({ key: "BrowserBack" }, true)).toBe(true); expect(workspaceBackKey({ key: "GoBack" })).toBe(true);
    expect(workspaceBackKey({ key: "ArrowLeft", altKey: true })).toBe(true);
    expect(workspaceBackKey({ key: "[", metaKey: true }, false, true)).toBe(true);
    expect(workspaceBackKey({ key: "[", metaKey: true }, false, false)).toBe(false);
    expect(workspaceBackKey({ key: "ArrowLeft", altKey: true }, true)).toBe(false);
    expect(workspaceBackKey({ key: "ArrowLeft", altKey: true, defaultPrevented: true })).toBe(false);
    expect(workspaceBackKey({ key: "BrowserBack", isComposing: true })).toBe(false);
  });
  it("deduplicates Chromium/native echoes but preserves repeated button or keyboard gestures", () => {
    const gate = new WorkspaceBackInputGate();
    expect(gate.accept("keyboard", 100)).toBe(true); expect(gate.accept("native", 101)).toBe(false);
    expect(gate.accept("keyboard", 120)).toBe(true); expect(gate.accept("browser", 121)).toBe(false);
    expect(gate.accept("native", 300)).toBe(true);
    expect(gate.accept("button", 301)).toBe(true); expect(gate.accept("button", 302)).toBe(true);
  });
  it("the PWA guard stays on the same document, preserves unrelated state and detaches cleanly", () => {
    const target = new EventTarget(), values: unknown[] = [], back = vi.fn();
    const history = { state: { other: 7 }, pushState(value: unknown, _unused: string, url?: string | URL | null) { expect(url).toBe("https://omni.test/studio"); this.state = value as typeof this.state; values.push(value); } };
    const stop = installDocumentBackGuard(target, history, "https://omni.test/studio", back);
    expect(values).toEqual([{ other: 7, omniWorkspaceBackGuard: true }]);
    target.dispatchEvent(new Event("popstate")); expect(back).toHaveBeenCalledTimes(1); expect(values).toHaveLength(2);
    stop(); target.dispatchEvent(new Event("popstate")); expect(back).toHaveBeenCalledTimes(1);
  });
  it("does not stack another browser sentinel when an existing guard is reused", () => {
    const history = { state: { omniWorkspaceBackGuard: true }, pushState: vi.fn() };
    const stop = installDocumentBackGuard(new EventTarget(), history, "https://omni.test", vi.fn());
    expect(history.pushState).not.toHaveBeenCalled(); stop();
  });
});

class ElementFixture extends EventTarget {
  hidden = false; previous?: { disabled: boolean; click(): void }; result: "handled" | "blocked" | "none" = "none";
  constructor(private onboarding = false) { super(); this.addEventListener(NAVIGATION_BACK_EVENT, event => { (event as CustomEvent<BackScopeDetail>).detail.result = this.result; }); }
  closest() { return this.hidden ? this : null; }
  getClientRects() { return this.hidden ? [] : [{}]; }
  matches() { return this.onboarding; }
  querySelector() { return this.previous ?? null; }
}
function documentFixture({ dialog, modal, scope }: { dialog?: ElementFixture; modal?: ElementFixture; scope?: ElementFixture } = {}): Document {
  const focused = { querySelectorAll: (selector: string) => selector.includes("navigation-back") && scope ? [scope] : [] };
  return { activeElement: null,
    querySelector: (selector: string) => selector.includes("data-focused") ? focused : null,
    querySelectorAll: (selector: string) => selector === "dialog[open]" ? dialog ? [dialog] : []
      : selector === '[role="dialog"][aria-modal="true"]' ? modal ? [modal] : []
      : selector.includes("dialog[open],") ? dialog ? [dialog] : modal ? [modal] : [] : []
  } as unknown as Document;
}
describe("Back layer ownership — synthetic DOM ports", () => {
  it("reuses tutorial Previous rather than skipping a later onboarding step", () => {
    const dialog = new ElementFixture(true), click = vi.fn(); dialog.previous = { disabled: false, click };
    expect(dismissWorkspaceBackLayer(documentFixture({ dialog }))).toBe("handled"); expect(click).toHaveBeenCalledOnce();
  });
  it("uses existing native dialog cancel without force-closing approval state", () => {
    const dialog = new ElementFixture(), cancel = vi.fn(event => event.preventDefault()); dialog.addEventListener("cancel", cancel);
    expect(dismissWorkspaceBackLayer(documentFixture({ dialog }))).toBe("handled"); expect(cancel).toHaveBeenCalledOnce();
  });
  it("leaves an unknown custom permission dialog blocking instead of deleting it", () => {
    expect(dismissWorkspaceBackLayer(documentFixture({ modal: new ElementFixture() }))).toBe("blocked");
  });
  it("lets the focused wizard step Back even when there is no earlier global history", () => {
    const scope = new ElementFixture(); scope.result = "handled";
    const document = documentFixture({ scope }); expect(hasWorkspaceBackLayer(document)).toBe(true);
    expect(dispatchFocusedBackScope(document)).toBe("handled"); scope.result = "blocked";
    expect(dispatchFocusedBackScope(document)).toBe("blocked"); // Busy source/build work is not cancelled.
  });
  it("ignores hidden retained dialogs and wizard scopes", () => {
    const dialog = new ElementFixture(), scope = new ElementFixture(); dialog.hidden = true; scope.hidden = true;
    expect(dismissWorkspaceBackLayer(documentFixture({ dialog }))).toBe("none");
    expect(dispatchFocusedBackScope(documentFixture({ scope }))).toBe("none"); expect(hasWorkspaceBackLayer(documentFixture({ scope }))).toBe(false);
  });
});

it("the real renderer wires one history handler and retains only visited pages without new model operations", () => {
  const app = readFileSync("src/renderer/src/App.tsx", "utf8"), layout = readFileSync("src/renderer/src/RetainedWorkspaceLayout.tsx", "utf8");
  const back = app.slice(app.indexOf("const navigateBack = useCallback"), app.indexOf("useEffect(() => {", app.indexOf("const navigateBack = useCallback")));
  expect(back).toContain("dismissWorkspaceBackLayer(document)"); expect(back).toContain("dispatchFocusedBackScope(document)");
  expect(back).toContain('type: "focus-tab"'); expect(back).not.toMatch(/window\.omni|\.load\(|\.delete\(|\.cancel\(/);
  expect(app).toContain('onBack={() => navigateBack("button")}'); expect(app).toContain('onNavigateBack={() => navigateBack("native")}');
  expect(app).toContain('navigateBack("keyboard")'); expect(app).toContain('navigateBack("browser")');
  expect(app).toContain("onNavigationChange(target)"); expect(app).toContain("[navigationRequest?.sequence, session.id, session.kind, page, workspaceView, onNavigationChange]");
  expect(app).toContain('buildVisited || page === "build"'); expect(app).toContain('onCancel={() => setPage("library")}');
  expect(app).toContain('visitedViews.has("data")'); expect(app).toContain('visitedViews.has("settings")');
  expect(app).toContain('observeActivity={presentation.visible ? window.omni?.brain.routerActivity : undefined}');
  expect(layout).toContain('if (command === "navigate-back") { back.current?.(); return; }');
});

it("the actual retained-controller effect consumes a Back request once and does not lock later user navigation", () => {
  const source = readFileSync("src/renderer/src/App.tsx", "utf8"), file = ts.createSourceFile("App.tsx", source, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  const controller = file.statements.find((node): node is ts.FunctionDeclaration => ts.isFunctionDeclaration(node) && node.name?.text === "WorkspaceSessionController")!;
  const effect = controller.body!.statements.find(node => ts.isExpressionStatement(node) && node.getText(file).includes("appliedNavigationSequence.current"))!;
  expect(effect).toBeDefined();
  const compiled = ts.transpileModule(effect.getText(file), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None } }).outputText;
  const run = new Function("useEffect", "navigationRequest", "appliedNavigationSequence", "session", "page", "workspaceView", "onNavigationChange", "setPage", "setWorkspaceView", compiled);
  const consumed = { current: undefined as number | undefined }, acknowledgement = vi.fn(), setPage = vi.fn(), setView = vi.fn();
  const request = { sequence: 9, location: brain() }, owner = { id: brainSessionId("a"), kind: "brain" };
  const render = (view: "chat" | "settings") => run((callback: () => void) => callback(), request, consumed, owner, "workspace", view, acknowledgement, setPage, setView);
  render("settings"); expect(setView).toHaveBeenCalledExactlyOnceWith("chat"); expect(acknowledgement).not.toHaveBeenCalled();
  render("chat"); expect(consumed.current).toBe(9); expect(acknowledgement).toHaveBeenCalledExactlyOnceWith(brain());
  setView.mockClear(); render("settings"); expect(setView).not.toHaveBeenCalled(); expect(acknowledgement).toHaveBeenCalledTimes(1);
  const homeRequest = { sequence: 10, location: home("build") };
  run((callback: () => void) => callback(), homeRequest, consumed, { id: "home:1", kind: "home" }, "build", "chat", acknowledgement, setPage, setView);
  expect(consumed.current).toBe(10); expect(acknowledgement).toHaveBeenLastCalledWith(home("build"));
});
