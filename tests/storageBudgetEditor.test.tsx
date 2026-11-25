import React, { type ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { StorageBudgetEditor, type StorageBudgetEditorProps } from "../src/renderer/src/StorageBudgetEditor";
import { storageBudgetRange } from "../src/renderer/src/storageBudgetInput";

// Lightweight hook/event harness only: no DOM/browser, native pointer behavior,
// model, runtime or allocation authority is simulated or claimed here.
const hooks = vi.hoisted(() => ({ cursor: 0, values: [] as unknown[],
  effects: new Map<number, { dependencies: unknown[]; cleanup?: () => void }>(),
  pending: [] as Array<() => void> }));
vi.mock("react", async original => ({ ...await original<typeof import("react")>(),
  useRef(initial: unknown) {
    const index = hooks.cursor++;
    hooks.values[index] ??= { current: initial };
    return hooks.values[index];
  },
  useState(initial: unknown) {
    const index = hooks.cursor++;
    if (!(index in hooks.values)) hooks.values[index] = typeof initial === "function" ? (initial as () => unknown)() : initial;
    return [hooks.values[index], (value: unknown) => { hooks.values[index] = typeof value === "function" ? (value as (old: unknown) => unknown)(hooks.values[index]) : value; }];
  },
  useEffect(effect: () => (() => void) | void, dependencies: unknown[]) {
    const index = hooks.cursor++, previous = hooks.effects.get(index);
    if (!previous || dependencies.some((value, entry) => value !== previous.dependencies[entry])) hooks.pending.push(() => {
      previous?.cleanup?.();
      hooks.effects.set(index, { dependencies, cleanup: effect() ?? undefined });
    });
  }
}));

const node = { value: "0", setPointerCapture: vi.fn() };
function base(overrides: Partial<StorageBudgetEditorProps> = {}): StorageBudgetEditorProps {
  return { value: "1.073741824", maximumBytes: 12_345_678_901, requiredBytes: 1, scopeKey: "same-architecture-and-device",
    inputId: "budget", inputAriaLabel: "Storage budget", sliderAriaLabel: "Storage budget slider",
    label: "Budget", onChange: vi.fn(), onEditingChange: vi.fn(), ...overrides };
}
type InputProps = { value: string | number; ref?: { current: unknown }; [key: string]: any };
function render(props: StorageBudgetEditorProps) {
  hooks.cursor = 0;
  const result = StorageBudgetEditor(props) as ReactElement<{ children: ReactElement[] }>;
  const [label, range] = result.props.children;
  const labelChildren = (label!.props as { children: ReactElement[] }).children;
  const valueChildren = (labelChildren[1]!.props as { children: ReactElement[] }).children;
  const input = valueChildren[0] as ReactElement<InputProps>;
  const slider = range as ReactElement<InputProps>;
  node.value = String(slider.props.value); slider.props.ref!.current = node;
  for (const effect of hooks.pending.splice(0)) effect();
  return { result, input: input.props, range: slider.props };
}
function change(range: InputProps, position: number) {
  node.value = String(position); range.onChange({ currentTarget: node });
}
const pointer = (extra = {}) => ({ currentTarget: node, button: 0, isPrimary: true, pointerId: 7, ...extra });

beforeEach(() => {
  hooks.cursor = 0; hooks.values = []; hooks.effects.clear(); hooks.pending = [];
  node.value = "0"; node.setPointerCapture.mockClear();
  vi.stubGlobal("window", new EventTarget());
});
afterEach(() => {
  for (const effect of hooks.effects.values()) effect.cleanup?.();
  hooks.effects.clear(); vi.unstubAllGlobals();
});

it("keeps pointer drafts local, updates both visible controls, freezes capacity and commits once on release", () => {
  const props = base(), capacity = storageBudgetRange(props.maximumBytes, props.requiredBytes);
  let view = render(props);
  view.range.onPointerDown(pointer());
  change(view.range, 900);
  expect(props.onChange).not.toHaveBeenCalled(); expect(props.onEditingChange).toHaveBeenCalledExactlyOnceWith(true);
  view = render({ ...props, maximumBytes: 100_000_000, pending: true });
  expect(view.input.value).toBe("11.11111101"); expect(view.range.max).toBe(capacity.max);
  expect(view.range.value).toBe(900); expect(view.range["aria-valuetext"]).toBe("11.11111101 GB");
  view.range.onPointerUp(pointer());
  expect(props.onChange).toHaveBeenCalledExactlyOnceWith("11.11111101");
  expect(props.onEditingChange).toHaveBeenLastCalledWith(false);
  view.range.onPointerUp(pointer()); view.range.onLostPointerCapture(pointer()); view.range.onBlur();
  expect(props.onChange).toHaveBeenCalledTimes(1); expect(node.setPointerCapture).not.toHaveBeenCalled();
});

it("commits key-repeat drafts only at keyup, but completed accessibility increments and text edits immediately", () => {
  const props = base(); let view = render(props);
  view.range.onKeyDown({ key: "End", currentTarget: node, repeat: false });
  change(view.range, 500); change(view.range, 1000);
  expect(props.onChange).not.toHaveBeenCalled();
  view = render(props); expect(view.input.value).toBe("12.345678901");
  view.range.onKeyUp({ key: "End" });
  expect(props.onChange).toHaveBeenLastCalledWith("12.345678901");
  view = render(props); change(view.range, 250); // AX change has no pointer/key gesture.
  expect(props.onChange).toHaveBeenLastCalledWith("3.086419725");
  view.input.onChange({ currentTarget: { value: "2.000000001" } });
  expect(props.onChange).toHaveBeenLastCalledWith("2.000000001");
  expect(props.onChange).toHaveBeenCalledTimes(3);
});

it("handles outside release and blur without requiring pointer capture or quantizing an untouched cap", () => {
  const props = base(); let view = render(props);
  view.range.onPointerDown(pointer());
  view.range.onPointerUp(pointer());
  expect(props.onChange).not.toHaveBeenCalled(); // Existing byte-exact cap is not on a slider grid point.
  view = render(props); view.range.onPointerDown(pointer()); change(view.range, 1000);
  window.dispatchEvent(Object.assign(new Event("pointerup"), { pointerId: 7 }));
  expect(props.onChange).toHaveBeenCalledExactlyOnceWith("12.345678901");
  view = render(props); view.range.onKeyDown({ key: "ArrowRight", currentTarget: node }); change(view.range, 100);
  view.range.onBlur();
  expect(props.onChange).toHaveBeenLastCalledWith("1.23456789");
  expect(props.onEditingChange).toHaveBeenLastCalledWith(false);
  expect(node.setPointerCapture).not.toHaveBeenCalled();
});

it("discards cancelled, superseded-scope and unmounted drafts and clears the parent's editing guard", () => {
  const props = base(); let view = render(props);
  view.range.onPointerDown(pointer()); change(view.range, 1000); view.range.onPointerCancel(pointer());
  expect(props.onChange).not.toHaveBeenCalled(); expect(props.onEditingChange).toHaveBeenLastCalledWith(false);
  view = render(props); view.range.onPointerDown(pointer()); change(view.range, 800);
  const old = view.range;
  view = render({ ...props, scopeKey: "different-architecture-or-device" });
  expect(view.input.value).toBe(props.value); expect(props.onEditingChange).toHaveBeenLastCalledWith(false);
  change(view.range, 900); // The interrupted old drag cannot become a new AX action.
  old.onPointerUp(pointer());
  expect(props.onChange).not.toHaveBeenCalled();
  view.range.onPointerUp(pointer());
  view.range.onPointerDown(pointer()); change(view.range, 600);
  for (const effect of hooks.effects.values()) effect.cleanup?.(); hooks.effects.clear();
  window.dispatchEvent(Object.assign(new Event("pointerup"), { pointerId: 7 }));
  expect(props.onChange).not.toHaveBeenCalled(); expect(props.onEditingChange).toHaveBeenLastCalledWith(false);
});

it("renders accessible labels, a visible GB suffix and a disabled genuinely empty range", () => {
  const props = base({ maximumBytes: 0, describedBy: "budget-help", valueClassName: "resource-settings-custom-cap__value", invalid: true });
  const view = render(props), html = renderToStaticMarkup(view.result);
  expect(html).toContain('for="budget"'); expect(html).toMatch(/inputmode="decimal"/i);
  expect(html).toContain('aria-label="Storage budget"'); expect(html).toContain('aria-label="Storage budget slider"');
  expect(html).toContain('aria-describedby="budget-help"'); expect(html).toContain('aria-invalid="true"');
  expect(html).toContain('class="resource-settings-custom-cap__value"'); expect(html).toContain('aria-hidden="true">GB</span>');
  expect(html).toContain('disabled=""'); expect(html).toContain('aria-valuetext="Storage capacity unavailable"');
  view.range.onPointerDown(pointer()); change(view.range, 0);
  expect(props.onChange).not.toHaveBeenCalled(); expect(props.onEditingChange).not.toHaveBeenCalled();
});

it("recovers change-only accessibility edits after terminal pointer cancellation, lost capture or window blur", () => {
  const props = base();
  const cancel = [
    (range: InputProps) => range.onPointerCancel(pointer()),
    (range: InputProps) => range.onLostPointerCapture(pointer()),
    () => window.dispatchEvent(new Event("blur"))
  ];
  for (const [index, terminate] of cancel.entries()) {
    let view = render(props);
    view.range.onPointerDown(pointer()); change(view.range, 900);
    terminate(view.range);
    expect(props.onChange).toHaveBeenCalledTimes(index); // Cancelled draft is never submitted.
    expect(props.onEditingChange).toHaveBeenLastCalledWith(false);
    view = render(props); change(view.range, 250); // Independent AX action has no pointer/key pair.
    expect(props.onChange).toHaveBeenCalledTimes(index + 1);
    expect(props.onChange).toHaveBeenLastCalledWith("3.086419725");
  }
});

it("retires superseded input blockers on outside pointer/key release and detaches them on unmount", () => {
  const props = base(); let view = render(props);
  view.range.onPointerDown(pointer()); change(view.range, 900);
  const changedScope = { ...props, scopeKey: "new-physical-owner" };
  view = render(changedScope);
  expect(props.onEditingChange).toHaveBeenLastCalledWith(false);
  change(view.range, 800);
  window.dispatchEvent(Object.assign(new Event("pointerup"), { pointerId: 99 }));
  change(view.range, 700);
  expect(props.onChange).not.toHaveBeenCalled(); // The original pointer is still held.
  window.dispatchEvent(Object.assign(new Event("pointerup"), { pointerId: 7 }));
  change(view.range, 250);
  expect(props.onChange).toHaveBeenCalledExactlyOnceWith("3.086419725");

  view = render(changedScope); view.range.onKeyDown({ key: "End", currentTarget: node, repeat: false });
  change(view.range, 900);
  view = render({ ...changedScope, value: "2.5" }); // External committed-value change retires the old held key.
  change(view.range, 700); expect(props.onChange).toHaveBeenCalledTimes(1);
  window.dispatchEvent(Object.assign(new Event("keyup"), { key: "End" }));
  change(view.range, 250); expect(props.onChange).toHaveBeenCalledTimes(2);

  view.range.onPointerDown(pointer()); change(view.range, 900);
  render({ ...changedScope, value: "3.5" });
  const removed = vi.spyOn(window, "removeEventListener");
  for (const effect of hooks.effects.values()) effect.cleanup?.(); hooks.effects.clear();
  expect(removed.mock.calls.map(call => call[0])).toEqual(expect.arrayContaining(["pointerup", "pointercancel", "blur"]));
  window.dispatchEvent(Object.assign(new Event("pointerup"), { pointerId: 7 }));
  expect(props.onChange).toHaveBeenCalledTimes(2); expect(props.onEditingChange).toHaveBeenLastCalledWith(false);
});
