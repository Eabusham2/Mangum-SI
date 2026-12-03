/** Inert controller/React contracts only; no worker, model, provider or training. */
import React, { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { readFileSync } from "node:fs";
import { afterEach, describe, expect, it, vi } from "vitest";
import { isNapCommand, napOptionsFromJson, napStartRequest, napWaitsForCurrentWork, NapRunController, type NapStartOptions } from "../src/renderer/src/napControls";
import { EvolutionWorkspace } from "../src/renderer/src/EvolutionWorkspace";
import { DEFAULT_CONFIG, type BrainDocument, type EvolutionRun, type EvolutionStartRequest } from "../src/shared/types";
import { EMPTY_CHAT_WORKSPACE_ACTIVITY } from "../src/renderer/src/chatWorkspaceActivity";

const hooks = vi.hoisted(() => ({ active: false, cursor: 0, values: undefined as Map<number, unknown> | undefined }));
vi.mock("react", async original => {
  const actual = await original<typeof import("react")>();
  return { ...actual,
    useState: (initial: unknown) => {
      if (!hooks.active) return actual.useState(initial);
      const value = () => typeof initial === "function" ? (initial as () => unknown)() : initial;
      if (!hooks.values) return [value(), vi.fn()];
      const index = hooks.cursor++, values = hooks.values;
      if (!values.has(index)) values.set(index, value());
      return [values.get(index), (next: unknown) => values.set(index,
        typeof next === "function" ? (next as (old: unknown) => unknown)(values.get(index)) : next)];
    },
    useRef: (initial: unknown) => hooks.active ? { current: initial } : actual.useRef(initial),
    useMemo: (calculate: () => unknown, dependencies: readonly unknown[]) => hooks.active ? calculate() : actual.useMemo(calculate, dependencies),
    useCallback: (callback: () => unknown, dependencies: readonly unknown[]) => hooks.active ? callback : actual.useCallback(callback, dependencies),
    useEffect: (effect: () => void, dependencies: readonly unknown[]) => hooks.active ? undefined : actual.useEffect(effect, dependencies)
  };
});
afterEach(() => { hooks.active = false; hooks.cursor = 0; hooks.values = undefined; vi.unstubAllGlobals(); vi.useRealTimers(); });

function run(state: EvolutionRun["state"] = "awaiting-review"): EvolutionRun {
  return { id: "nap-run", brainId: "brain-a", objective: "Nap", state, recursive: false,
    generation: 1, candidateIds: ["nap-candidate"], createdAt: "2026-11-09T00:00:00Z", updatedAt: "2026-11-09T00:00:00Z" };
}
function fixture() {
  const start = vi.fn(async (_request: EvolutionStartRequest) => run()), notify = vi.fn();
  return { start, notify, controller: new NapRunController("brain-a", { start }, notify) };
}
function nodes(value: ReactNode): ReactElement<Record<string, any>>[] {
  if (Array.isArray(value)) return value.flatMap(nodes);
  if (!isValidElement(value)) return [];
  const element = value as ReactElement<Record<string, any>>;
  return [element, ...nodes(element.props.children)];
}
function evaluationOptions(): Required<NapStartOptions> {
  return {
    geometryHoldouts: { token: [{ path: "/selected/final-text.jsonl", records: 4 }],
      modality: [{ path: "/selected/final-audio.wav", kind: "audio", conditionText: "recorded utterance" }],
      tool: [{ path: "/selected/final-tools.jsonl", records: 3 }] },
    napDevelopment: [{ path: "/selected/practice-checks.jsonl", records: 5 }]
  };
}

describe("explicit Nap command", () => {
  it.each(["/nap", "/NAP", "/nAp", "  /nap\n", "\t/NAP \r\n"])("recognizes only the complete command: %j", value => {
    expect(isNapCommand(value)).toBe(true);
  });
  it.each(["", "/nap focus", "/nap\ntrain", "/napping", "please /nap", "/nap?", "/nap\0", "//nap"])("does not reinterpret ordinary chat: %j", value => {
    expect(isNapCommand(value)).toBe(false);
  });
  it("uses exactly the explicit one-shot neural recipe without source edits or promotion authority", () => {
    expect(napStartRequest("brain-a")).toEqual({ brainId: "brain-a", objective: "Nap", candidateKind: "neural", nap: true, recursive: false });
    const first = napStartRequest("brain-a"); first.objective = "changed";
    expect(napStartRequest("brain-a").objective).toBe("Nap");
  });
  it("keeps omitted or blank evaluation inputs absent so existing registrations are reused", () => {
    expect(napOptionsFromJson("brain-a", " \n", "\t")).toEqual({});
    expect(napStartRequest("brain-a", {})).not.toHaveProperty("geometryHoldouts");
    expect(napStartRequest("brain-a", {})).not.toHaveProperty("napDevelopment");
  });
  it("parses final evaluation and Nap practice declarations as separate cloned operands", () => {
    const options = evaluationOptions();
    const parsed = napOptionsFromJson("brain-a", JSON.stringify(options.geometryHoldouts), JSON.stringify(options.napDevelopment));
    expect(parsed).toEqual(options);
    const request = napStartRequest("brain-a", parsed);
    parsed.geometryHoldouts!.token[0]!.records = 99;
    parsed.napDevelopment![0]!.path = "/different/file.jsonl";
    expect(request).toEqual({ ...napStartRequest("brain-a"), ...options });
  });
  it.each([
    ["{", "", "Final evaluation data must be valid JSON"],
    ["", "[", "Nap practice checks must be valid JSON"],
    ["{}", "", "Final evaluation data has an invalid declaration"],
    ["", "[]", "Nap practice checks need"],
    ["", '[{"path":"/selected/checks.jsonl","records":0}]', "Nap practice checks need"],
    ["", '[{"path":"/selected/checks.jsonl","records":1,"train":true}]', "Nap practice checks need"]
  ])("rejects invalid evaluation declarations before dispatch", (holdouts, development, error) => {
    expect(() => napOptionsFromJson("brain-a", holdouts, development)).toThrow(error);
  });
});

describe("Nap runs through existing evolution only on request", () => {
  it("does no work or polling when constructed, observed or left unused", () => {
    vi.useFakeTimers();
    const { controller, start, notify } = fixture();
    const listener = vi.fn(), unsubscribe = controller.subscribe(listener);
    for (let i = 0; i < 3; i++) expect(controller.getSnapshot()).toEqual({ waiting: false, pending: false, error: "" });
    vi.advanceTimersByTime(60_000);
    expect(start).not.toHaveBeenCalled(); expect(notify).not.toHaveBeenCalled(); expect(listener).not.toHaveBeenCalled();
    expect(vi.getTimerCount()).toBe(0); unsubscribe();
  });
  it("deduplicates simultaneous commands and button clicks without treating a pending request as completion", async () => {
    const { controller, start } = fixture();
    let finish!: (value: EvolutionRun) => void;
    start.mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    const first = controller.request();
    expect(controller.getSnapshot().pending).toBe(true);
    expect(await controller.request()).toBe(false); expect(start).toHaveBeenCalledOnce();
    finish(run()); expect(await first).toBe(true);
    expect(start).toHaveBeenCalledWith(napStartRequest("brain-a"));
    expect(controller.getSnapshot()).toEqual({ waiting: false, pending: false, error: "", run: run() });
  });
  it("waits without timers until observed work finishes, then submits the explicit request once", async () => {
    vi.useFakeTimers();
    const { controller, start } = fixture();
    controller.setBusy(true);
    const pending = controller.request();
    expect(controller.getSnapshot()).toMatchObject({ waiting: true, pending: false });
    expect(await controller.request()).toBe(false);
    vi.advanceTimersByTime(60_000); expect(vi.getTimerCount()).toBe(0); expect(start).not.toHaveBeenCalled();
    controller.setBusy(true); expect(start).not.toHaveBeenCalled();
    controller.setBusy(false); controller.setBusy(false);
    expect(await pending).toBe(true); expect(start).toHaveBeenCalledExactlyOnceWith(napStartRequest("brain-a"));
    expect(controller.getSnapshot()).toMatchObject({ waiting: false, pending: false });
  });
  it("retains the first exact evaluation declarations across waiting and rejects a second competing request", async () => {
    const { controller, start } = fixture(); controller.setBusy(true);
    const options = evaluationOptions(), original = structuredClone(options);
    const pending = controller.request(options);
    options.geometryHoldouts.token[0]!.path = "/mutated/final.jsonl";
    options.geometryHoldouts.modality[0]!.conditionText = "mutated";
    options.napDevelopment[0]!.records = 100;
    const different = evaluationOptions(); different.napDevelopment[0]!.path = "/different/practice.jsonl";
    expect(await controller.request(different)).toBe(false);
    expect(start).not.toHaveBeenCalled(); controller.setBusy(false);
    expect(await pending).toBe(true);
    expect(start).toHaveBeenCalledExactlyOnceWith({ ...napStartRequest("brain-a"), ...original });
  });
  it("forgets cancelled wait operands rather than leaking them into a later /nap", async () => {
    const { controller, start } = fixture(); controller.setBusy(true);
    const pending = controller.request(evaluationOptions()); controller.cancelWait();
    expect(await pending).toBe(false); controller.setBusy(false);
    expect(await controller.request()).toBe(true);
    expect(start).toHaveBeenCalledExactlyOnceWith(napStartRequest("brain-a"));
  });
  it("reports invalid typed evaluation inputs without even queuing a waiting operation", async () => {
    const { controller, start } = fixture(); controller.setBusy(true);
    expect(await controller.request({ napDevelopment: [] })).toBe(false);
    expect(controller.getSnapshot()).toMatchObject({ waiting: false, pending: false, error: expect.stringContaining("Nap practice checks need") });
    controller.setBusy(false); expect(start).not.toHaveBeenCalled();
  });
  it("can cancel only its pending wait and never starts later or stops unrelated work", async () => {
    const { controller, start, notify } = fixture();
    controller.setBusy(true); const pending = controller.request();
    controller.cancelWait(); expect(await pending).toBe(false);
    expect(controller.getSnapshot()).toMatchObject({ waiting: false, pending: false });
    controller.setBusy(false); expect(start).not.toHaveBeenCalled();
    expect(notify).toHaveBeenLastCalledWith("Nap wait cancelled; no Nap work was started.");
  });
  it("does not start work merely because the observed workspace becomes idle", () => {
    const { controller, start } = fixture();
    controller.setBusy(true); controller.setBusy(false); controller.cancelWait();
    expect(start).not.toHaveBeenCalled();
  });
  it("waits for queued work, post-reply learning and a loaded brain, not just the typing indicator", () => {
    const idle = EMPTY_CHAT_WORKSPACE_ACTIVITY;
    expect(napWaitsForCurrentWork(idle, true)).toBe(false);
    expect(napWaitsForCurrentWork(idle, false)).toBe(true);
    for (const patch of [{ turnActive: true }, { queuedMessages: 1 }, { queuedJobs: 1 }, { runningJobs: 1 },
      { postReplyWork: 1 }, { phase: "reply-complete-learning" as const }, { phase: "action-result-learning" as const }]) {
      expect(napWaitsForCurrentWork({ ...idle, ...patch }, true)).toBe(true);
    }
  });
  it("keeps visible failure state and permits an explicit retry only", async () => {
    const { controller, start, notify } = fixture();
    start.mockRejectedValueOnce(new Error("Selected RCC allocation is too small"));
    expect(await controller.request()).toBe(false);
    expect(controller.getSnapshot()).toEqual({ waiting: false, pending: false, error: "Selected RCC allocation is too small" });
    expect(notify).toHaveBeenLastCalledWith("Selected RCC allocation is too small");
    expect(start).toHaveBeenCalledOnce();
    expect(await controller.request()).toBe(true); expect(start).toHaveBeenCalledTimes(2);
  });
  it("does not invent a runtime in an interface preview", async () => {
    const notify = vi.fn(), controller = new NapRunController("brain-a", undefined, notify);
    expect(await controller.request()).toBe(false);
    expect(controller.getSnapshot().pending).toBe(false);
    expect(controller.getSnapshot().error).toContain("desktop runtime");
  });
  it("rejects another brain's returned run", async () => {
    const { controller, start } = fixture(); start.mockResolvedValue({ ...run(), brainId: "brain-b" });
    expect(await controller.request()).toBe(false);
    expect(controller.getSnapshot().run).toBeUndefined();
    expect(controller.getSnapshot().error).toContain("not confirmed for this brain");
  });
  it("retains a real failed run without claiming success", async () => {
    const { controller, start, notify } = fixture(); start.mockResolvedValue({ ...run("failed"), error: "Held-out evidence is missing" });
    expect(await controller.request()).toBe(false);
    expect(controller.getSnapshot().run?.state).toBe("failed");
    expect(notify).toHaveBeenLastCalledWith("Held-out evidence is missing");
  });
  it.each(["awaiting-review", "rejected", "promoted"] as const)("reports the actual %s state without calling approve", async state => {
    const { controller, start, notify } = fixture(); start.mockResolvedValue(run(state));
    expect(await controller.request()).toBe(true);
    expect(controller.getSnapshot().run?.state).toBe(state);
    expect(notify.mock.calls.at(-1)?.[0]).toMatch(state === "promoted" ? /passed evaluation and was promoted/ : state === "rejected" ? /rejected by evaluation/ : /ready for review/);
  });
});

describe("one existing-style Nap button and command wiring", () => {
  const brain = { id: "brain-a", config: DEFAULT_CONFIG, toolPermissions: [{ toolId: "source.self-modify", level: "ask" }] } as BrainDocument;
  it("renders and invokes the single explicit button without needing an invented focus or goal", async () => {
    const { controller, start } = fixture(); vi.stubGlobal("window", { omni: { evolution: { start } } });
    hooks.active = true;
    const tree = EvolutionWorkspace({ brain, objective: "", embedded: true, onOpenPermissions() {}, onToast() {},
      nap: { state: controller.getSnapshot(), request: controller.request, setBusy: controller.setBusy, cancelWait: controller.cancelWait } });
    hooks.active = false;
    expect(start).not.toHaveBeenCalled();
    const button = nodes(tree).find(node => node.type === "button" && node.props.title === "Integrate learned knowledge and evaluate self-generated practice")!;
    expect(button.props.disabled).toBe(false);
    expect(button.props.className).toBe("button button--secondary evolution-start");
    const html = renderToStaticMarkup(tree);
    expect(html.match(/>Nap</g)).toHaveLength(1);
    await button.props.onClick(); await Promise.resolve();
    expect(start).toHaveBeenCalledExactlyOnceWith(napStartRequest("brain-a"));
  });
  it("reuses the collapsed evaluation fields for Nap, and ordinary improvement never consumes practice checks", async () => {
    const options = evaluationOptions(), start = vi.fn(async (_request: EvolutionStartRequest) => run()), request = vi.fn(async () => true);
    vi.stubGlobal("window", { omni: { evolution: { start, listCandidates: vi.fn(async () => []) } } });
    const values = new Map<number, unknown>([[0, JSON.stringify(options.geometryHoldouts)], [8, JSON.stringify(options.napDevelopment)]]);
    const render = () => {
      hooks.active = true; hooks.cursor = 0; hooks.values = values;
      try { return EvolutionWorkspace({ brain, objective: "Existing improvement goal", onOpenPermissions() {}, onToast() {},
        nap: { state: { waiting: false, pending: false, error: "" }, request, setBusy() {}, cancelWait() {} } }); }
      finally { hooks.active = false; }
    };
    let tree = render();
    const html = renderToStaticMarkup(tree);
    expect(html).toContain("Nap practice checks"); expect(html).toContain("Real held-out files");
    expect(html).toContain('placeholder="[{&quot;path&quot;:&quot;/absolute/nap-practice.jsonl&quot;,&quot;records&quot;:20}]"');
    expect(html).not.toMatch(/<details class="evolution-evaluation-options"[^>]*\bopen\b/);
    nodes(tree).find(node => node.type === "button" && node.props.title === "Integrate learned knowledge and evaluate self-generated practice")!.props.onClick();
    await Promise.resolve(); expect(request).toHaveBeenCalledExactlyOnceWith(options);
    expect(start).not.toHaveBeenCalled();
    tree = render();
    nodes(tree).find(node => node.type === "button" && node.props.className === "button button--primary evolution-start")!.props.onClick();
    await Promise.resolve();
    expect(start).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ candidateKind: "substrate", geometryHoldouts: options.geometryHoldouts }));
    expect(start.mock.calls[0]![0]).not.toHaveProperty("napDevelopment");
    expect(start.mock.calls[0]![0]).not.toHaveProperty("nap");
    expect(values.get(0)).toBe(JSON.stringify(options.geometryHoldouts)); expect(values.get(8)).toBe(JSON.stringify(options.napDevelopment));
  });
  it("keeps malformed source declarations editable and displays the parse error without starting Nap", async () => {
    const request = vi.fn(async () => true), onToast = vi.fn(); vi.stubGlobal("window", { omni: {} });
    const values = new Map<number, unknown>([[8, "[{bad json"]]);
    const render = () => {
      hooks.active = true; hooks.cursor = 0; hooks.values = values;
      try { return EvolutionWorkspace({ brain, objective: "", onOpenPermissions() {}, onToast,
        nap: { state: { waiting: false, pending: false, error: "" }, request, setBusy() {}, cancelWait() {} } }); }
      finally { hooks.active = false; }
    };
    const tree = render();
    nodes(tree).find(node => node.type === "button" && node.props.title === "Integrate learned knowledge and evaluate self-generated practice")!.props.onClick();
    await Promise.resolve(); expect(request).not.toHaveBeenCalled();
    expect(values.get(8)).toBe("[{bad json");
    const html = renderToStaticMarkup(render()); expect(html).toContain('role="alert"'); expect(html).toContain("Nap practice checks must be valid JSON.");
    expect(onToast).toHaveBeenCalledWith("Nap practice checks must be valid JSON.");
  });
  it("shows the existing run/Stop UI and a pending/error presentation without bypassing permissions", () => {
    vi.stubGlobal("window", {});
    const html = renderToStaticMarkup(React.createElement(EvolutionWorkspace, { brain, objective: "", onOpenPermissions() {}, onToast() {},
      nap: { state: { waiting: false, pending: true, error: "Resource allocation required", run: run("experimenting") }, request: async () => false,
        setBusy() {}, cancelWait() {} } }));
    expect(html).toContain("Starting Nap…"); expect(html).toContain("Resource allocation required");
    expect(html).toContain("Runs &amp; candidate lineage"); expect(html).toContain(">Stop<");
    expect(html).toContain("ask permission"); expect(html).toContain('role="alert"');
  });
  it("shows a cancellable wait before any candidate exists", () => {
    vi.stubGlobal("window", {});
    const cancelWait = vi.fn(); hooks.active = true;
    const tree = EvolutionWorkspace({ brain, objective: "", onOpenPermissions() {}, onToast() {},
      nap: { state: { waiting: true, pending: false, error: "" }, request: async () => false, setBusy() {}, cancelWait } });
    hooks.active = false;
    const html = renderToStaticMarkup(tree);
    expect(html).toContain("Nap queued"); expect(html).toContain("Nap is waiting for this brain to be ready.");
    expect(html).not.toContain("Nap is preparing its isolated candidate");
    nodes(tree).find(node => node.type === "button" && node.props.children === "Cancel wait")!.props.onClick();
    expect(cancelWait).toHaveBeenCalledOnce();
  });
  it("intercepts Send/Queue/Steer before neural dispatch, navigates to the existing page, and preserves replacement drafts/files", () => {
    const app = readFileSync(new URL("../src/renderer/src/App.tsx", import.meta.url), "utf8");
    for (const start of ["  const send = async (", "  const steerCurrentTurn = async (", "  const queueCurrentTurn = ("]) {
      const body = app.slice(app.indexOf(start), app.indexOf(start) + 1050);
      expect(body.indexOf("consumeNapCommand")).toBeGreaterThan(0);
      expect(body.indexOf("consumeNapCommand")).toBeLessThan(body.indexOf("if (allocationLock)"));
    }
    const consume = app.slice(app.indexOf("  const consumeNapCommand"), app.indexOf("  const send = async ("));
    expect(consume).not.toMatch(/setSending\(|setPartialText\(|taskAttachmentDraft\.take\(|steerCurrentTurn\(/);
    expect(consume).toContain("taskAttachmentDraft.restore"); expect(consume).toContain("recoverFailedChatDraft");
    expect(consume).toContain('setInput(current => current === text ? "" : current)');
    expect(app).toContain('onView("data");\n    return nap.request();');
    expect(app).toContain("nap.setBusy(napBusy || busyNow)");
    expect(app).toContain("onActivityChange={receiveChatActivity}");
    expect(app).toContain("|| isNapCommand(input)");
    const hook = readFileSync(new URL("../src/renderer/src/useNap.ts", import.meta.url), "utf8");
    expect(hook).not.toMatch(/setInterval|setTimeout|\.request\(|\.start\(/);
  });
});
