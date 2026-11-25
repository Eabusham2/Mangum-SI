/** Synthetic input gestures only: no permission prompt, microphone or audio. */
import React, { type ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DictationMicButton, DICTATION_HOLD_MS, type DictationMicButtonProps } from "../src/renderer/src/DictationMicButton";

const bridge = vi.hoisted(() => ({ current: undefined as undefined | Harness }));
vi.mock("react", async original => {
  const actual = await original<typeof import("react")>();
  return { ...actual, useRef: (initial: unknown) => bridge.current ? bridge.current.ref(initial) : actual.useRef(initial),
    useEffect: (effect: () => void | (() => void), dependencies?: readonly unknown[]) => bridge.current ? bridge.current.effect(effect, dependencies) : actual.useEffect(effect, dependencies) };
});
type Props = Record<string, unknown>;
class Harness {
  private cursor = 0;
  private readonly refs = new Map<number, { current: unknown }>();
  private readonly effects = new Map<number, { dependencies?: readonly unknown[]; cleanup?: void | (() => void) }>();
  private pending: Array<() => void> = [];
  ref(initial: unknown) { const index = this.cursor++; if (!this.refs.has(index)) this.refs.set(index, { current: initial }); return this.refs.get(index)!; }
  effect(effect: () => void | (() => void), dependencies?: readonly unknown[]) {
    const index = this.cursor++, before = this.effects.get(index);
    if (before?.dependencies && dependencies && dependencies.length === before.dependencies.length && dependencies.every((value, i) => Object.is(value, before.dependencies![i]))) return;
    this.pending.push(() => { if (typeof before?.cleanup === "function") before.cleanup(); this.effects.set(index, { dependencies, cleanup: effect() }); });
  }
  render(props: DictationMicButtonProps): ReactElement<Props> {
    this.cursor = 0; bridge.current = this;
    let node;
    try { node = DictationMicButton(props); } finally { bridge.current = undefined; }
    const pending = this.pending; this.pending = []; for (const run of pending) run();
    return node as ReactElement<Props>;
  }
  unmount() { for (const item of this.effects.values()) if (typeof item.cleanup === "function") item.cleanup(); this.effects.clear(); }
}
let now = 0;
beforeEach(() => { now = 0; vi.spyOn(performance, "now").mockImplementation(() => now); });
afterEach(() => { vi.restoreAllMocks(); });
const callbacks = () => ({ active: false, onStart: vi.fn<DictationMicButtonProps["onStart"]>(() => undefined), onStop: vi.fn(), onCancel: vi.fn() });
function target() {
  const captured = new Set<number>();
  return { setPointerCapture: vi.fn((id: number) => { captured.add(id); }), hasPointerCapture: (id: number) => captured.has(id),
    releasePointerCapture: vi.fn((id: number) => { captured.delete(id); }) };
}
function pointer(button: ReactElement<Props>, name: "onPointerDown" | "onPointerUp" | "onPointerCancel" | "onLostPointerCapture", element: ReturnType<typeof target>, extra: Props = {}) {
  (button.props[name] as (event: Props) => void)({ pointerId: 1, button: 0, isPrimary: true, currentTarget: element, preventDefault: vi.fn(), ...extra });
}
const click = (button: ReactElement<Props>) => (button.props.onClick as (event: Props) => void)({ preventDefault: vi.fn() });
function key(button: ReactElement<Props>, type: "onKeyDown" | "onKeyUp", value: string, repeat = false) {
  const event = { key: value, repeat, preventDefault: vi.fn(), stopPropagation: vi.fn() };
  (button.props[type] as (event: Props) => void)(event); return event;
}
const flush = async () => { await Promise.resolve(); await Promise.resolve(); };

describe("dictation microphone gestures", () => {
  it("renders an accessible local icon without opening audio on mount", () => {
    const props = callbacks(), html = renderToStaticMarkup(<DictationMicButton {...props} disabled />);
    expect(html).toContain('class="composer__dictation-mic"'); expect(html).toContain('aria-label="Start dictation"');
    expect(html).toContain('aria-pressed="false"'); expect(html).toContain("hold to talk"); expect(html).toContain("disabled");
    expect(props.onStart).not.toHaveBeenCalled(); expect(props.onStop).not.toHaveBeenCalled();
  });

  it("starts immediately, latches a quick click, and stops on the next click without synthetic double toggles", () => {
    const h = new Harness(), props = callbacks(), element = target(); let button = h.render(props);
    pointer(button, "onPointerDown", element); expect(props.onStart).toHaveBeenCalledTimes(1);
    now = 80; pointer(button, "onPointerUp", element); click(button);
    expect(props.onStart).toHaveBeenCalledTimes(1); expect(props.onStop).not.toHaveBeenCalled();
    button = h.render(props); now = 200; pointer(button, "onPointerDown", element);
    now = 240; pointer(button, "onPointerUp", element); click(button);
    expect(props.onStop).toHaveBeenCalledTimes(1); expect(element.setPointerCapture).toHaveBeenCalledTimes(2);
    expect(element.releasePointerCapture).toHaveBeenCalledTimes(2); h.unmount();
  });

  it("stops a held start on release even while its permission promise is pending", async () => {
    const h = new Harness(), props = callbacks(), element = target(); let finish!: (value: boolean) => void;
    props.onStart.mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    const button = h.render(props); pointer(button, "onPointerDown", element);
    now = DICTATION_HOLD_MS; pointer(button, "onPointerUp", element); click(button);
    expect(props.onStop).toHaveBeenCalledTimes(1); expect(props.onStart).toHaveBeenCalledTimes(1);
    finish(false); await flush(); h.unmount();
  });

  it.each(["onPointerCancel", "onLostPointerCapture", "onBlur"])("cancels its held gesture on %s", handler => {
    const h = new Harness(), props = callbacks(), element = target(), button = h.render(props);
    pointer(button, "onPointerDown", element);
    if (handler === "onBlur") (button.props.onBlur as () => void)();
    else pointer(button, handler as "onPointerCancel", element);
    click(button); expect(props.onCancel).toHaveBeenCalledTimes(1); expect(props.onStop).not.toHaveBeenCalled();
    h.unmount();
  });

  it("retains sticky listening when caret focus changes, but cancels its request on unmount", () => {
    const h = new Harness(), props = callbacks(), element = target(), button = h.render(props);
    pointer(button, "onPointerDown", element); now = 50; pointer(button, "onPointerUp", element); click(button);
    (button.props.onBlur as () => void)(); expect(props.onCancel).not.toHaveBeenCalled();
    h.unmount(); expect(props.onCancel).toHaveBeenCalledTimes(1);
  });

  it.each([" ", "Enter"])("toggles on %j without repeating or bubbling into message sending", value => {
    const h = new Harness(), props = callbacks(), button = h.render(props);
    const down = key(button, "onKeyDown", value); key(button, "onKeyDown", value, true); click(button); key(button, "onKeyUp", value);
    expect(down.preventDefault).toHaveBeenCalled(); expect(down.stopPropagation).toHaveBeenCalled(); expect(props.onStart).toHaveBeenCalledTimes(1);
    key(button, "onKeyDown", value); key(button, "onKeyUp", value); click(button);
    expect(props.onStop).toHaveBeenCalledTimes(1); h.unmount();
  });

  it("uses physical event time for holds and suppresses a delayed pointer click after a busy render", () => {
    const h = new Harness(), props = callbacks(), element = target(), button = h.render(props);
    pointer(button, "onPointerDown", element, { timeStamp: 10 }); now = 2000;
    pointer(button, "onPointerUp", element, { timeStamp: 90 }); now = 4000; click(button);
    expect(props.onStart).toHaveBeenCalledTimes(1); expect(props.onStop).not.toHaveBeenCalled(); h.unmount();
  });

  it.each([false, Promise.resolve(false)])("can retry immediately when start reports unavailable", async result => {
    const h = new Harness(), props = callbacks(), element = target(); props.onStart.mockReturnValue(result);
    let button = h.render(props); pointer(button, "onPointerDown", element); now = 40; pointer(button, "onPointerUp", element); click(button); await flush();
    button = h.render(props); now = 100; pointer(button, "onPointerDown", element); now = 150; pointer(button, "onPointerUp", element); click(button); await flush();
    expect(props.onStart).toHaveBeenCalledTimes(2); expect(props.onStop).not.toHaveBeenCalled(); h.unmount();
  });

  it("ignores disabled/non-primary presses and cancels only once when a held active button is disabled", () => {
    const h = new Harness(), props = callbacks(), element = target(); let button = h.render({ ...props, disabled: true });
    pointer(button, "onPointerDown", element); expect(props.onStart).not.toHaveBeenCalled();
    button = h.render(props); pointer(button, "onPointerDown", element, { button: 2 }); pointer(button, "onPointerDown", element, { isPrimary: false });
    expect(props.onStart).not.toHaveBeenCalled(); pointer(button, "onPointerDown", element);
    h.render({ ...props, active: true }); h.render({ ...props, active: true, disabled: true });
    expect(props.onCancel).toHaveBeenCalledTimes(1); h.render({ ...props, active: false, disabled: true }); h.unmount();
  });
});
