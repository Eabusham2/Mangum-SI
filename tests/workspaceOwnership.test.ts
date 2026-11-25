import React, { isValidElement, type ReactElement, type ReactNode } from "react";
import { readFileSync } from "node:fs";
import ts from "typescript";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { BrainDocument, BuildProgressEvent } from "../src/shared/types";
import { matchWorkspaceBuildEvent, type WorkspaceCreateIntent } from "../src/renderer/src/workspaceBuildOwner";
import { FocusedWorkspaceOwner } from "../src/renderer/src/focusedWorkspaceOwner";
import { activeInitializationTrainingJob, initializationIsRunning, initializationRecoveryPresentation,
  initializationRunningPresentation } from "../src/renderer/src/initializationRecoveryPresentation";
import { runtimeJobStopPresentation } from "../src/renderer/src/runtimeJobPresentation";

const event = (value: Partial<BuildProgressEvent>): BuildProgressEvent => ({ phase: "allocating", sequence: 1, progress: .1, label: "Build", ...value });
const home = { id: "home:1", kind: "home", label: "Home" } as const;
describe("independent renderer request owners", () => {
  it("requires exact create intent even before the producer has a brain ID", () => {
    const intent: WorkspaceCreateIntent = { uiRequestId: "create-a" };
    expect(matchWorkspaceBuildEvent(home, event({}), intent)).toBe(false);
    expect(matchWorkspaceBuildEvent(home, event({ uiRequestId: "create-b" }), intent)).toBe(false);
    expect(matchWorkspaceBuildEvent(home, event({ uiRequestId: "create-a" }), intent)).toBe(true);
    expect(intent.brainId).toBeUndefined();
  });
  it("binds once to the exact producer brain and rejects mixed owner job payloads", () => {
    const intent: WorkspaceCreateIntent = { uiRequestId: "create-a" };
    expect(matchWorkspaceBuildEvent(home, event({ uiRequestId: "create-a", brainId: "brain-a" }), intent)).toBe(true);
    expect(intent.brainId).toBe("brain-a");
    expect(matchWorkspaceBuildEvent(home, event({ uiRequestId: "create-a", brainId: "brain-b" }), intent)).toBe(false);
    expect(matchWorkspaceBuildEvent(home, event({ uiRequestId: "create-a", brainId: "brain-a", job: { brainId: "brain-b" } as BuildProgressEvent["job"] }), intent)).toBe(false);
  });
  it("does not deliver another brain's retry/progress to an existing owner", () => {
    const brain = { id: "brain:a", kind: "brain", brainId: "a", label: "Same name" } as const;
    expect(matchWorkspaceBuildEvent(brain, event({ brainId: "b" }), null)).toBe(false);
    expect(matchWorkspaceBuildEvent(brain, event({ brainId: "a" }), null)).toBe(true);
    expect(matchWorkspaceBuildEvent(home, event({ uiRequestId: "a", brainId: "a" }), null)).toBe(false);
  });
});
describe("focused native-control ownership", () => {
  it("does not let an old cleanup erase a newly focused owner", () => {
    const focus = new FocusedWorkspaceOwner(), first = Symbol("a"), second = Symbol("b");
    focus.claim(first); const revision = focus.nextRevision(first)!; focus.claim(second);
    expect(focus.release(first)).toBe(false); expect(focus.owns(second)).toBe(true);
    expect(focus.nextRevision(first)).toBeUndefined(); expect(focus.nextRevision(second)).toBeGreaterThan(revision);
  });
  it("releasing focus retires delayed callbacks and keeps revisions increasing", () => {
    const focus = new FocusedWorkspaceOwner(), owner = Symbol("a"); focus.claim(owner);
    const first = focus.nextRevision(owner)!; expect(focus.release(owner)).toBe(true); expect(focus.owns(owner)).toBe(false);
    expect(focus.nextRevision(owner)).toBeUndefined(); focus.claim(owner); expect(focus.nextRevision(owner)).toBeGreaterThan(first);
  });
});

/** Run the actual private controller, with inert presentation children and IPC.
 * Extracting this declaration avoids importing the full app/engine dependency
 * graph or adding a production export/helper just for the loading regression.
 */
function sessionControllerHarness(props: Record<string, unknown>) {
  const source = readFileSync(new URL("../src/renderer/src/App.tsx", import.meta.url), "utf8");
  const file = ts.createSourceFile("App.tsx", source, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  const declaration = file.statements.find(statement => ts.isFunctionDeclaration(statement) && statement.name?.text === "WorkspaceSessionController");
  expect(declaration).toBeDefined();
  const code = ts.transpileModule(declaration!.getText(file), { compilerOptions: {
    target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None, jsx: ts.JsxEmit.React
  } }).outputText;
  let cursor = 0;
  const values = new Map<number, unknown>();
  const effects = new Map<number, { dependencies?: readonly unknown[]; cleanup?: void | (() => void) }>();
  let pending: Array<() => void> = [];
  const bindings = {
    React,
    useState(initial: unknown) {
      const slot = cursor++;
      if (!values.has(slot)) values.set(slot, typeof initial === "function" ? (initial as () => unknown)() : initial);
      return [values.get(slot), (next: unknown) => values.set(slot,
        typeof next === "function" ? (next as (current: unknown) => unknown)(values.get(slot)) : next)];
    },
    useRef(initial: unknown) {
      const slot = cursor++;
      if (!values.has(slot)) values.set(slot, { current: initial });
      return values.get(slot);
    },
    useEffect(effect: () => void | (() => void), dependencies?: readonly unknown[]) {
      const slot = cursor++, previous = effects.get(slot);
      if (previous?.dependencies && dependencies && previous.dependencies.length === dependencies.length &&
          dependencies.every((value, index) => Object.is(value, previous.dependencies![index]))) return;
      pending.push(() => {
        if (typeof previous?.cleanup === "function") previous.cleanup();
        effects.set(slot, { dependencies, cleanup: effect() });
      });
    },
    useCallback: (callback: unknown) => callback,
    navItems: [{ id: "chat" }],
    matchWorkspaceBuildEvent, activeInitializationTrainingJob, initializationIsRunning,
    initializationRecoveryPresentation, initializationRunningPresentation, runtimeJobStopPresentation,
    ...Object.fromEntries(["WorkspaceShell", "LibraryPage", "BrandMark", "WorkspacePresentationScope", "SimpleBuildWizard",
      "BuildProgressStatus", "PluginRuntimeApprovalQueue", "TrainingEventLog"].map(name => [name, name]))
  };
  const Controller = new Function(...Object.keys(bindings), `${code}; return WorkspaceSessionController;`)(...Object.values(bindings)) as (props: Record<string, unknown>) => ReactNode;
  return {
    render() {
      cursor = 0;
      const tree = Controller(props), scheduled = pending; pending = [];
      scheduled.forEach(effect => effect());
      return tree;
    },
    close() { effects.forEach(effect => { if (typeof effect.cleanup === "function") effect.cleanup(); }); }
  };
}
function controllerNodes(tree: ReactNode): ReactElement<Record<string, unknown>>[] {
  if (Array.isArray(tree)) return tree.flatMap(controllerNodes);
  if (!isValidElement(tree)) return [];
  const node = tree as ReactElement<Record<string, unknown>>;
  return [node, ...controllerNodes(node.props.children as ReactNode)];
}
function controllerProps(session: Record<string, unknown>, activeBrain: BrainDocument | null = null) {
  return { session, activeBrain, setActiveBrain: vi.fn(), summaries: [], setSummaries: vi.fn(), showToast: vi.fn(),
    onOpenBrain: vi.fn(), readBrain: vi.fn(), onDeleted: vi.fn(), onHome: vi.fn(), storageOperation: null,
    onPageChange: vi.fn(), onNavigationChange: vi.fn(), visible: true, focused: true };
}
function controllerBridge(list: () => Promise<unknown[]> = async () => []) {
  let buildListener: ((value: BuildProgressEvent) => void) | undefined;
  const api = { brain: { list: vi.fn(list),
    onBuild: (listener: typeof buildListener) => { buildListener = listener; return () => { buildListener = undefined; }; },
    onStorageOperation: () => () => undefined } };
  vi.stubGlobal("window", { omni: api });
  return { api, build: (value: BuildProgressEvent) => buildListener?.(value) };
}
const settleController = async () => { for (let turn = 0; turn < 6; turn++) await Promise.resolve(); };
afterEach(() => vi.unstubAllGlobals());

describe("connected workspace controller loading — inert bridge, no brain work", () => {
  it("opens an already-fetched brain without inheriting Home's library wait", async () => {
    const { api } = controllerBridge();
    const brain = { id: "ready-owner", name: "Existing brain", readiness: { state: "ready" } } as BrainDocument;
    const view = sessionControllerHarness(controllerProps({ id: "brain:ready-owner", kind: "brain", brainId: brain.id, label: brain.name }, brain));
    try {
      const first = controllerNodes(view.render());
      expect(first.find(node => node.type === "WorkspaceShell")?.props.brain).toBe(brain);
      expect(first.some(node => node.props.className === "loading-overlay")).toBe(false);
      await settleController();
      expect(controllerNodes(view.render()).some(node => node.props.className === "loading-overlay")).toBe(false);
      expect(api.brain.list).not.toHaveBeenCalled();
    } finally { view.close(); }
  });

  it("keeps Home's initial library and subsequent document read waits until each request settles", async () => {
    let finishList!: (value: unknown[]) => void, finishRead!: (value: BrainDocument) => void;
    const { api } = controllerBridge(() => new Promise(resolve => { finishList = resolve; }));
    const brain = { id: "ready-owner", name: "Existing brain", readiness: { state: "ready" } } as BrainDocument;
    const props = controllerProps(home);
    props.readBrain.mockImplementation(() => new Promise(resolve => { finishRead = resolve; }));
    const view = sessionControllerHarness(props);
    const library = () => controllerNodes(view.render()).find(node => node.type === "LibraryPage")!;
    try {
      expect(library().props.loading).toBe(true);
      expect(api.brain.list).toHaveBeenCalledOnce();
      finishList([]); await settleController();
      const ready = library(); expect(ready.props.loading).toBe(false);
      (ready.props.onOpen as (id: string) => void)(brain.id);
      expect(library().props.loading).toBe(true);
      finishRead(brain); await settleController();
      expect(library().props.loading).toBe(false);
      expect(props.onOpenBrain).toHaveBeenCalledExactlyOnceWith(brain, home.id, undefined);
      (library().props.onBuild as () => void)();
      const build = controllerNodes(view.render());
      expect(build.some(node => node.type === "SimpleBuildWizard")).toBe(true);
      expect(build.some(node => node.props.className === "loading-overlay")).toBe(false);
    } finally { view.close(); }
  });

  it("continues showing owned build progress independently of initial document loading", () => {
    const host = controllerBridge();
    const brain = { id: "ready-owner", name: "Existing brain", readiness: { state: "ready" } } as BrainDocument;
    const view = sessionControllerHarness(controllerProps({ id: "brain:ready-owner", kind: "brain", brainId: brain.id, label: brain.name }, brain));
    try {
      view.render();
      host.build(event({ brainId: brain.id, label: "Allocating saved work" }));
      const tree = controllerNodes(view.render());
      expect(tree.some(node => node.props.className === "loading-overlay build-readiness-overlay")).toBe(true);
      expect(tree.some(node => node.props.className === "loading-overlay")).toBe(false);
    } finally { view.close(); }
  });
});
