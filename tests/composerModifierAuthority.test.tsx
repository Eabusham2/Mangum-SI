import { expect, it, vi } from "vitest";
import type { ComponentProps, ReactElement } from "react";
import { ComposerSubmitControl } from "../src/renderer/src/ComposerSubmitControl";

// The display modifier can be stale; the actual click must use its own keys.
vi.mock("react", () => ({ createContext: vi.fn(), useState: () => [true, vi.fn()], useEffect: vi.fn() }));

function setup(overrides: Partial<ComponentProps<typeof ComposerSubmitControl>> = {}) {
  const props = { active: false, stopping: false, hasText: false, canSend: true, canSteer: true,
    onSend: vi.fn(), onSteer: vi.fn(), onPause: vi.fn(), onResume: vi.fn(), onVoiceMode: vi.fn(), ...overrides };
  const controls = (ComposerSubmitControl(props).props.children as (ReactElement<{
    "aria-label": string; disabled: boolean; onClick(event?: { ctrlKey: boolean; metaKey: boolean }): void;
  }> | null)[]).filter(control => control !== null);
  return { controls, props, labels: controls.map(control => control.props["aria-label"]) };
}

it.each(["steer", "queue"] as const)("uses the %s preference and reverses it with either actual click modifier", busyAction => {
  const { controls, props } = setup({ active: true, hasText: true, busyAction });
  expect(controls).toHaveLength(1);
  const ordinary = busyAction === "steer" ? props.onSteer : props.onSend;
  const modified = busyAction === "steer" ? props.onSend : props.onSteer;
  controls[0]!.props.onClick({ ctrlKey: false, metaKey: false });
  expect(ordinary).toHaveBeenCalledOnce(); expect(modified).not.toHaveBeenCalled();
  controls[0]!.props.onClick({ ctrlKey: true, metaKey: false });
  controls[0]!.props.onClick({ ctrlKey: false, metaKey: true });
  expect(modified).toHaveBeenCalledTimes(2);
});

it("opens Voice only for an idle empty draft, and sends an idle draft with text", () => {
  const voice = setup({ voiceMode: true, canSend: false });
  expect(voice.labels).toEqual(["Start voice chat"]);
  expect(voice.controls[0]!.props.disabled).toBe(false);
  voice.controls[0]!.props.onClick({ ctrlKey: false, metaKey: false });
  expect(voice.props.onVoiceMode).toHaveBeenCalledOnce(); expect(voice.props.onSend).not.toHaveBeenCalled();
  const send = setup({ voiceMode: true, hasText: true });
  expect(send.labels).toEqual(["Send message"]);
});

it("shows only Pause for an empty active reply, then Resume plus Voice for a paused empty reply", () => {
  const active = setup({ active: true, voiceMode: true });
  expect(active.labels).toEqual(["Pause current reply"]);
  active.controls[0]!.props.onClick();
  expect(active.props.onPause).toHaveBeenCalledOnce(); expect(active.props.onSend).not.toHaveBeenCalled();
  const paused = setup({ paused: true, voiceMode: true });
  expect(paused.labels).toEqual(["Resume paused reply", "Start voice chat"]);
  paused.controls[0]!.props.onClick(); expect(paused.props.onResume).toHaveBeenCalledOnce();
  expect(setup({ paused: true, hasText: true, voiceMode: true }).labels).toEqual(["Send message"]);
  expect(setup({ active: true, transition: "pausing" }).controls[0]!.props.disabled).toBe(true);
});
