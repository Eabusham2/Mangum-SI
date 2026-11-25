import { afterEach, describe, expect, it, vi } from "vitest";
import type { LiveVoiceRecognitionHandlers } from "../src/shared/liveVoice";

// A deterministic hook lifecycle: no DOM implementation, microphone or engine.
const hooks = vi.hoisted(() => ({ slots: [] as any[], index: 0, pending: [] as (() => void)[] }));
vi.mock("react", () => ({
  useRef: (initial: unknown) => { const i = hooks.index++; return hooks.slots[i] ??= { current: initial }; },
  useState: (initial: unknown) => {
    const i = hooks.index++;
    if (!hooks.slots[i]) hooks.slots[i] = { value: initial };
    return [hooks.slots[i].value, (value: unknown) => { hooks.slots[i].value = value; }];
  },
  useEffect: (effect: () => void | (() => void), deps: unknown[]) => {
    const i = hooks.index++, old = hooks.slots[i];
    if (old && deps.length === old.deps.length && deps.every((d, j) => d === old.deps[j])) return;
    hooks.pending.push(() => { old?.cleanup?.(); hooks.slots[i] = { deps, cleanup: effect() }; });
  }
}));
import { appendDictation, useComposerDictation } from "../src/renderer/src/useComposerDictation";

class ElementStub extends EventTarget {
  constructor(private editor = false) { super(); }
  closest() { return this.editor ? this : null; }
}
function key(type: string, extra: Record<string, unknown> = {}) {
  return Object.assign(new Event(type, { cancelable: true }), {
    code: "Space", key: " ", ctrlKey: true, altKey: false, shiftKey: false, metaKey: false,
    repeat: false, isComposing: false, ...extra
  });
}
function fixture() {
  hooks.slots = []; hooks.index = 0; hooks.pending = [];
  const win = new EventTarget(), doc = Object.assign(new EventTarget(), { visibilityState: "visible" });
  vi.stubGlobal("window", win); vi.stubGlobal("document", doc); vi.stubGlobal("Element", ElementStub);
  let handlers!: LiveVoiceRecognitionHandlers;
  const stop = vi.fn(), abort = vi.fn(), onSend = vi.fn(), onError = vi.fn();
  const recognition = { available: true, start: vi.fn((value: LiveVoiceRecognitionHandlers) => { handlers = value; return { stop, abort }; }) };
  const options = { owner: "brain-one", enabled: true, focused: true, input: "Written draft",
    shortcut: { code: "Space", ctrl: true, alt: false, shift: false, meta: false },
    recognition, onInput: (text: string) => { options.input = text; }, onSend, onError };
  const render = () => {
    hooks.index = 0;
    const result = useComposerDictation(options);
    for (const effect of hooks.pending.splice(0)) effect();
    return result;
  };
  return { win, doc, options, render, stop, abort, onSend, onError, recognition, handlers: () => handlers };
}
afterEach(() => {
  for (const slot of hooks.slots) slot?.cleanup?.();
  vi.unstubAllGlobals(); vi.useRealTimers();
});
describe("composer dictation ownership and ordinary text delivery", () => {
  it("appends a separate transcript while preserving draft whitespace", () => {
    expect(appendDictation("draft", "words")).toBe("draft words");
    expect(appendDictation("draft\n", "words")).toBe("draft\nwords");
    expect(appendDictation("draft ", "")).toBe("draft ");
  });
  it("mic dictation is editable text and never sends on stop", () => {
    const f = fixture(), ui = f.render(); ui.start();
    f.handlers().onInterim("spoken"); f.render();
    expect(f.options.input).toBe("Written draft spoken");
    ui.stop(); f.handlers().onFinal({ transcript: "spoken words" }); f.handlers().onEnd();
    expect(f.options.input).toBe("Written draft spoken words"); expect(f.onSend).not.toHaveBeenCalled();
  });
  it("hotkey release waits for the last final transcript and sends text once", () => {
    const f = fixture(); f.render(); const down = key("keydown"); f.win.dispatchEvent(down);
    expect(down.defaultPrevented).toBe(true); expect(f.recognition.start).toHaveBeenCalledOnce();
    f.handlers().onInterim("first"); f.render();
    const repeat = key("keydown", { repeat: true }); f.win.dispatchEvent(repeat);
    expect(repeat.defaultPrevented).toBe(true); expect(f.recognition.start).toHaveBeenCalledOnce();
    // Modifier release order must not strand the held physical shortcut.
    f.win.dispatchEvent(key("keyup", { ctrlKey: false })); expect(f.stop).toHaveBeenCalledOnce();
    expect(f.onSend).not.toHaveBeenCalled();
    f.handlers().onFinal({ transcript: "final words" }); f.handlers().onEnd(); f.handlers().onEnd();
    expect(f.onSend).toHaveBeenCalledExactlyOnceWith("Written draft final words");
  });
  it("cancels on window blur without sending partial text", () => {
    const f = fixture(); f.render(); f.win.dispatchEvent(key("keydown"));
    f.handlers().onInterim("partial"); f.render(); f.win.dispatchEvent(new Event("blur"));
    f.handlers().onFinal({ transcript: "late" }); f.handlers().onEnd();
    expect(f.abort).toHaveBeenCalledOnce(); expect(f.onSend).not.toHaveBeenCalled();
    expect(f.options.input).toBe("Written draft partial");
  });
  it("does not send when recognition ends naturally until the held key is released", () => {
    const f = fixture(); f.render(); f.win.dispatchEvent(key("keydown"));
    f.handlers().onFinal({ transcript: "ended early" }); f.handlers().onEnd(); f.render();
    expect(f.onSend).not.toHaveBeenCalled();
    f.win.dispatchEvent(key("keyup"));
    expect(f.onSend).toHaveBeenCalledExactlyOnceWith("Written draft ended early");
  });
  it("cancels an ended-but-unreleased shortcut when the window loses focus", () => {
    const f = fixture(); f.render(); f.win.dispatchEvent(key("keydown"));
    f.handlers().onFinal({ transcript: "never send" }); f.handlers().onEnd(); f.render();
    f.win.dispatchEvent(new Event("blur")); f.win.dispatchEvent(key("keyup"));
    expect(f.onSend).not.toHaveBeenCalled();
  });
  it("Escape cancels a completed transcript still waiting for physical release", () => {
    const f = fixture(); f.render(); f.win.dispatchEvent(key("keydown"));
    f.handlers().onFinal({ transcript: "keep draft" }); f.handlers().onEnd();
    expect(f.render().waitingForRelease).toBe(true);
    f.win.dispatchEvent(key("keydown", { code: "Escape", key: "Escape" })); f.win.dispatchEvent(key("keyup"));
    expect(f.onSend).not.toHaveBeenCalled(); expect(f.options.input).toBe("Written draft keep draft");
  });
  it("focusing another editor or changing the configured shortcut cancels held sending", () => {
    const f = fixture(); f.render(); f.win.dispatchEvent(key("keydown"));
    const focus = new Event("focusin"); Object.defineProperty(focus, "target", { value: new ElementStub(true) });
    f.doc.dispatchEvent(focus); f.handlers().onFinal({ transcript: "late" }); f.handlers().onEnd(); f.win.dispatchEvent(key("keyup"));
    expect(f.onSend).not.toHaveBeenCalled();
    f.render(); f.win.dispatchEvent(key("keydown")); const previous = f.handlers();
    f.options.shortcut = { ...f.options.shortcut, alt: true }; f.render();
    previous.onFinal({ transcript: "old shortcut" }); previous.onEnd(); f.win.dispatchEvent(key("keyup"));
    expect(f.onSend).not.toHaveBeenCalled();
  });
  it("ignores late results after user edits, owner switch or workspace disabling", () => {
    const f = fixture(); let ui = f.render(); ui.start(); f.handlers().onInterim("old");
    ui.cancel(); f.options.input = "My manual edit"; ui = f.render();
    f.handlers().onFinal({ transcript: "stale" }); f.handlers().onEnd(); expect(f.options.input).toBe("My manual edit");
    ui.start(); const previous = f.handlers(); f.options.owner = "brain-two"; f.render();
    previous.onFinal({ transcript: "wrong brain" }); previous.onEnd(); expect(f.options.input).toBe("My manual edit");
    f.options.enabled = false; ui = f.render(); expect(ui.start()).toBe(false); expect(f.onSend).not.toHaveBeenCalled();
  });
  it("never captures another editor, a modal shortcut picker, IME or default-prevented keys", () => {
    const f = fixture(); f.render();
    const event = key("keydown"); Object.defineProperty(event, "target", { value: new ElementStub(true) });
    f.win.dispatchEvent(event);
    f.win.dispatchEvent(key("keydown", { isComposing: true }));
    const prevented = key("keydown"); prevented.preventDefault(); f.win.dispatchEvent(prevented);
    expect(f.recognition.start).not.toHaveBeenCalled();
  });
  it("keeps timed-out recognition as a draft instead of auto-sending", () => {
    vi.useFakeTimers(); const f = fixture(); f.render(); f.win.dispatchEvent(key("keydown"));
    f.handlers().onInterim("keep me"); f.win.dispatchEvent(key("keyup")); vi.runAllTimers();
    expect(f.options.input).toBe("Written draft keep me"); expect(f.onSend).not.toHaveBeenCalled();
    expect(f.onError).toHaveBeenCalled();
  });
  it("only the focused pane receives shortcuts, but a visible pane's mic can activate on its first click", () => {
    const f = fixture(); f.options.focused = false; const ui = f.render();
    f.win.dispatchEvent(key("keydown")); expect(f.recognition.start).not.toHaveBeenCalled();
    expect(ui.start()).toBe(true); f.handlers().onInterim("clicked here");
    f.options.focused = true; f.render(); ui.stop(); f.handlers().onEnd();
    expect(f.options.input).toBe("Written draft clicked here"); expect(f.onSend).not.toHaveBeenCalled();
  });
  it("losing pane focus cancels a held shortcut without sending", () => {
    const f = fixture(); f.render(); f.win.dispatchEvent(key("keydown")); const prior = f.handlers();
    f.options.focused = false; f.render(); prior.onFinal({ transcript: "old pane" }); prior.onEnd();
    f.win.dispatchEvent(key("keyup")); expect(f.onSend).not.toHaveBeenCalled(); expect(f.abort).toHaveBeenCalled();
  });
});
