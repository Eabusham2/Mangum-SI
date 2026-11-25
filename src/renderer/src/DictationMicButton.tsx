import { useEffect, useRef, type PointerEvent } from "react";
import { Icon } from "./icons";

export const DICTATION_HOLD_MS = 220;
export interface DictationMicButtonProps {
  active: boolean;
  disabled?: boolean;
  /** False means no request was started (for example unavailable permission). */
  onStart(): void | boolean | Promise<void | boolean>;
  onStop(): void | Promise<void>;
  onCancel?(): void | Promise<void>;
}
interface Gesture { id: number; startedAt: number; started: boolean; target: HTMLButtonElement }
const pointerTime = (event: PointerEvent<HTMLButtonElement>): number => Number.isFinite(event.timeStamp) ? event.timeStamp : performance.now();

/** Gesture UI only. Permission, audio capture and transcript custody belong to
 * the parent's dictation owner; this component never opens a microphone. */
export function DictationMicButton(props: DictationMicButtonProps) {
  const callbacks = useRef(props); callbacks.current = props;
  const wanted = useRef(props.active), previousActive = useRef(props.active), sequence = useRef(0);
  const gesture = useRef<Gesture | undefined>(undefined), suppressClickUntil = useRef(0), heldKey = useRef<string | undefined>(undefined);
  const suppressPointerClick = useRef(false);
  if (props.active !== previousActive.current) { previousActive.current = props.active; wanted.current = props.active; }
  const invoke = (kind: "start" | "stop" | "cancel"): void => {
    wanted.current = kind === "start";
    const request = ++sequence.current;
    const callback = kind === "start" ? callbacks.current.onStart : kind === "stop" ? callbacks.current.onStop : callbacks.current.onCancel ?? callbacks.current.onStop;
    try {
      const result = callback();
      if (kind === "start" && result === false && sequence.current === request) wanted.current = false;
      void Promise.resolve(result).then(value => {
        if (kind === "start" && value === false && sequence.current === request) wanted.current = false;
      }).catch(() => { if (kind === "start" && sequence.current === request) wanted.current = false; });
    }
    catch { if (kind === "start" && sequence.current === request) wanted.current = false; }
  };
  const release = (current: Gesture | undefined): void => {
    if (!current) return;
    try { if (current.target.hasPointerCapture?.(current.id)) current.target.releasePointerCapture(current.id); } catch { /* Capture may already be lost. */ }
  };
  const cancelHeld = (): void => {
    const current = gesture.current;
    if (current || heldKey.current) suppressClickUntil.current = performance.now() + 500;
    gesture.current = undefined; heldKey.current = undefined;
    release(current);
    if (current?.started && wanted.current) invoke("cancel");
  };
  const toggle = (): void => { if (!callbacks.current.disabled) invoke(wanted.current || callbacks.current.active ? "stop" : "start"); };
  useEffect(() => () => {
    const current = gesture.current; gesture.current = undefined; release(current);
    if (wanted.current || callbacks.current.active) invoke("cancel");
  }, []);
  useEffect(() => {
    if (!props.disabled) return;
    const canceledHeld = Boolean(gesture.current?.started && wanted.current);
    cancelHeld();
    if (!canceledHeld && (wanted.current || callbacks.current.active)) invoke("cancel");
  }, [props.disabled]);
  const pointerDown = (event: PointerEvent<HTMLButtonElement>): void => {
    if (callbacks.current.disabled || event.button !== 0 || event.isPrimary === false || gesture.current) return;
    event.preventDefault(); // Keep the message caret; the native button still supports keyboard focus.
    const started = !(wanted.current || callbacks.current.active);
    gesture.current = { id: event.pointerId, startedAt: pointerTime(event), started, target: event.currentTarget };
    suppressPointerClick.current = true;
    suppressClickUntil.current = Number.POSITIVE_INFINITY;
    try { event.currentTarget.setPointerCapture?.(event.pointerId); } catch { /* Cancel/blur still closes a held gesture. */ }
    invoke(started ? "start" : "stop");
  };
  const pointerUp = (event: PointerEvent<HTMLButtonElement>): void => {
    const current = gesture.current;
    if (!current || current.id !== event.pointerId) return;
    gesture.current = undefined; suppressClickUntil.current = performance.now() + 500;
    if (current.started && wanted.current && Math.max(0, pointerTime(event) - current.startedAt) >= DICTATION_HOLD_MS) invoke("stop");
    release(current);
  };
  return <button type="button" className={`composer__dictation-mic${props.active ? " is-active" : ""}`} disabled={props.disabled}
    aria-label={props.active ? "Stop dictation" : "Start dictation"} aria-pressed={props.active}
    title={props.active ? "Stop dictation · click or release a hold" : "Dictate · click to toggle or hold to talk"}
    onPointerDown={pointerDown} onPointerUp={pointerUp}
    onPointerCancel={event => { if (gesture.current?.id === event.pointerId) cancelHeld(); }}
    onLostPointerCapture={event => { if (gesture.current?.id === event.pointerId) cancelHeld(); }}
    onBlur={cancelHeld}
    onClick={event => {
      event.preventDefault();
      if (suppressPointerClick.current && event.detail !== 0) { suppressPointerClick.current = false; suppressClickUntil.current = 0; return; }
      if (suppressClickUntil.current > 0 && performance.now() <= suppressClickUntil.current) { suppressClickUntil.current = 0; return; }
      toggle();
    }}
    onKeyDown={event => {
      if (![" ", "Enter", "Spacebar"].includes(event.key)) return;
      event.preventDefault(); event.stopPropagation();
      if (event.repeat || heldKey.current || callbacks.current.disabled) return;
      heldKey.current = event.key; suppressClickUntil.current = Number.POSITIVE_INFINITY; toggle();
    }}
    onKeyUp={event => {
      if (![" ", "Enter", "Spacebar"].includes(event.key)) return;
      event.preventDefault(); event.stopPropagation(); heldKey.current = undefined; suppressClickUntil.current = performance.now() + 500;
    }}>
    <Icon name="microphone" size={17} />
  </button>;
}
