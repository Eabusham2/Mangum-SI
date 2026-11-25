import React, { useEffect, useRef, useState, type ReactNode } from "react";
import { bytesToStorageGbText, storageBudgetRange, storageGbTextToBytes, type StorageBudgetRange } from "./storageBudgetInput";

export interface StorageBudgetEditorProps {
  /** Parent-owned committed value, not the live slider draft. */
  value: string;
  onChange(value: string): void;
  onEditingChange(editing: boolean): void;
  maximumBytes: number;
  requiredBytes: number;
  scopeKey: string;
  pending?: boolean;
  disabled?: boolean;
  inputId: string;
  inputAriaLabel: string;
  sliderAriaLabel: string;
  describedBy?: string;
  label: ReactNode;
  valueClassName?: string;
  invalid?: boolean;
}

const RANGE_KEYS = new Set(["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "PageUp", "PageDown", "Home", "End"]);
interface BudgetGesture {
  scopeKey: string;
  committedValue: string;
  value: string;
  range: StorageBudgetRange;
  initialPosition: number;
  dirty: boolean;
  kind: "pointer" | "keyboard";
  pointerId?: number;
  notify(editing: boolean): void;
  detach(): void;
}
type InterruptedBudgetGesture = Pick<BudgetGesture, "kind" | "pointerId" | "detach">;

/** Only this storage slider drafts locally. Parent preflight sees one commit
 * when the gesture finishes; ordinary text typing retains its normal debounce.
 * Editing callbacks must block Create/Save while the old plan is still visible. */
export function StorageBudgetEditor(props: StorageBudgetEditorProps) {
  const latest = useRef(props);
  latest.current = props;
  const active = useRef<BudgetGesture | undefined>(undefined);
  const interrupted = useRef<InterruptedBudgetGesture | undefined>(undefined);
  const slider = useRef<HTMLInputElement>(null);
  const [draft, setDraft] = useState<string>();
  const owned = active.current?.scopeKey === props.scopeKey && active.current.committedValue === props.value
    ? active.current : undefined;
  const range = owned?.range ?? storageBudgetRange(props.maximumBytes, props.requiredBytes);
  const displayed = owned && draft !== undefined ? draft : props.value;

  const clearInterruption = () => {
    const previous = interrupted.current;
    interrupted.current = undefined;
    previous?.detach();
  };
  const holdUntilRelease = (gesture: BudgetGesture) => {
    const blocker: InterruptedBudgetGesture = { kind: gesture.kind, pointerId: gesture.pointerId, detach: () => undefined };
    interrupted.current = blocker;
    if (typeof window === "undefined") return;
    const clear = () => { if (interrupted.current === blocker) clearInterruption(); };
    const pointerEnd = (event: PointerEvent) => { if (event.pointerId === blocker.pointerId) clear(); };
    const keyEnd = (event: KeyboardEvent) => { if (RANGE_KEYS.has(event.key)) clear(); };
    if (blocker.kind === "pointer") { window.addEventListener("pointerup", pointerEnd); window.addEventListener("pointercancel", pointerEnd); }
    else window.addEventListener("keyup", keyEnd);
    window.addEventListener("blur", clear);
    blocker.detach = () => {
      if (blocker.kind === "pointer") { window.removeEventListener("pointerup", pointerEnd); window.removeEventListener("pointercancel", pointerEnd); }
      else window.removeEventListener("keyup", keyEnd);
      window.removeEventListener("blur", clear);
    };
  };
  const finish = (commit: boolean, updateDisplay = true, superseded = false) => {
    clearInterruption();
    const gesture = active.current;
    if (!gesture) return;
    active.current = undefined;
    gesture.detach();
    // Only an ownership change can leave the physical input held after the
    // draft is retired. Its blocker must end on the real release, even outside
    // this element. Terminal cancellation never leaves AT changes suppressed.
    if (superseded) holdUntilRelease(gesture);
    const current = latest.current;
    const currentOwner = !current.disabled && gesture.scopeKey === current.scopeKey && gesture.committedValue === current.value;
    let value = gesture.value;
    // Read the final native thumb only for a changed gesture. Merely focusing
    // or clicking the existing thumb must not quantize a byte-exact saved cap.
    if (commit && currentOwner && slider.current) {
      const position = Number(slider.current.value);
      if (Number.isSafeInteger(position) && position >= 0 && position <= gesture.range.max &&
          (gesture.dirty || position !== gesture.initialPosition)) value = bytesToStorageGbText(gesture.range.bytesAt(position));
    }
    if (updateDisplay) setDraft(undefined);
    gesture.notify(false);
    if (commit && currentOwner && value !== current.value) current.onChange(value);
  };

  useEffect(() => {
    const gesture = active.current;
    if (gesture && (props.disabled || gesture.scopeKey !== props.scopeKey || gesture.committedValue !== props.value)) finish(false, true, true);
  }, [props.disabled, props.scopeKey, props.value]);
  useEffect(() => () => { finish(false, false); }, []);

  const start = (kind: BudgetGesture["kind"], initialPosition: number, pointerId?: number) => {
    if (range.disabled || latest.current.disabled || latest.current.scopeKey !== props.scopeKey || latest.current.value !== props.value) return;
    if (active.current) finish(false);
    clearInterruption();
    const gesture: BudgetGesture = { scopeKey: props.scopeKey, committedValue: props.value, value: props.value,
      range, initialPosition, dirty: false, kind, ...(pointerId === undefined ? {} : { pointerId }),
      notify: props.onEditingChange, detach: () => undefined };
    active.current = gesture;
    setDraft(props.value);
    gesture.notify(true);
    // Native range input keeps control of its own thumb: never call
    // setPointerCapture. Temporary window listeners cover release outside it.
    if (typeof window !== "undefined") {
      const up = (event: PointerEvent) => { if (active.current === gesture && event.pointerId === gesture.pointerId) finish(true); };
      const cancel = (event: PointerEvent) => { if (active.current === gesture && event.pointerId === gesture.pointerId) finish(false); };
      const blur = () => { if (active.current === gesture) finish(false); };
      if (kind === "pointer") { window.addEventListener("pointerup", up); window.addEventListener("pointercancel", cancel); }
      window.addEventListener("blur", blur);
      gesture.detach = () => {
        if (kind === "pointer") { window.removeEventListener("pointerup", up); window.removeEventListener("pointercancel", cancel); }
        window.removeEventListener("blur", blur);
      };
    }
  };

  return <>
    <label htmlFor={props.inputId}>
      <span>{props.label}</span>
      <span className={props.valueClassName ?? "storage-budget-input-value"}>
        <input id={props.inputId} type="text" inputMode="decimal" value={displayed} disabled={props.disabled}
          onChange={event => {
            if (latest.current.disabled || latest.current.scopeKey !== props.scopeKey) return;
            finish(false); props.onChange(event.currentTarget.value);
          }}
          aria-label={props.inputAriaLabel} aria-describedby={props.describedBy} aria-invalid={props.invalid || undefined} />
        <span aria-hidden="true">GB</span>
      </span>
    </label>
    <input ref={slider} type="range" min={range.min} max={range.max} step={range.step}
      value={range.positionForBytes(storageGbTextToBytes(displayed) ?? 0) ?? range.max}
      disabled={props.disabled || range.disabled} aria-label={props.sliderAriaLabel} aria-describedby={props.describedBy}
      aria-busy={props.pending || undefined} aria-valuetext={range.disabled ? "Storage capacity unavailable" : `${displayed || "0"} GB`}
      onPointerDown={event => {
        if (event.button === 0 && event.isPrimary !== false) start("pointer", Number(event.currentTarget.value), event.pointerId);
      }}
      onPointerUp={event => {
        if (active.current?.kind === "pointer" && active.current.pointerId === event.pointerId) finish(true);
        else if (interrupted.current?.kind === "pointer" && interrupted.current.pointerId === event.pointerId) clearInterruption();
      }}
      onPointerCancel={event => {
        if (active.current?.kind === "pointer" && active.current.pointerId === event.pointerId) finish(false);
        else if (interrupted.current?.kind === "pointer" && interrupted.current.pointerId === event.pointerId) clearInterruption();
      }}
      onLostPointerCapture={event => {
        if (active.current?.kind === "pointer" && active.current.pointerId === event.pointerId) finish(false);
        else if (interrupted.current?.kind === "pointer" && interrupted.current.pointerId === event.pointerId) clearInterruption();
      }}
      onKeyDown={event => {
        if (RANGE_KEYS.has(event.key) && !active.current && !(event.repeat && interrupted.current?.kind === "keyboard"))
          start("keyboard", Number(event.currentTarget.value));
      }}
      onKeyUp={event => {
        if (RANGE_KEYS.has(event.key) && active.current?.kind === "keyboard") finish(true);
        else if (RANGE_KEYS.has(event.key) && interrupted.current?.kind === "keyboard") clearInterruption();
      }}
      onBlur={() => finish(true)}
      onChange={event => {
        if (range.disabled || interrupted.current || latest.current.disabled || latest.current.scopeKey !== props.scopeKey || latest.current.value !== props.value) return;
        const gesture = active.current;
        const selectedRange = gesture?.scopeKey === props.scopeKey && gesture.committedValue === props.value ? gesture.range : range;
        const value = bytesToStorageGbText(selectedRange.bytesAt(Number(event.currentTarget.value)));
        if (gesture && gesture.scopeKey === props.scopeKey && gesture.committedValue === props.value) {
          gesture.value = value; gesture.dirty = true; setDraft(value);
        } else {
          // Assistive-technology increments need not emit pointer/key events.
          // This change is already a completed action, not a live drag.
          finish(false); props.onChange(value);
        }
      }} />
  </>;
}
