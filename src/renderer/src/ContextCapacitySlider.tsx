import React, { useState } from "react";
import { capacitySliderBounds, nextCapacityMaximum, type CapacityMaximumSnapshot } from "./contextCapacityBounds";
import { capacityGradientStyle, nextCapacityGradient, type CapacityGradientSnapshot } from "./contextCapacityGradient";

/** Same-scope pending history for display only; fresh-plan guards stay outside. */
export function useStableCapacityMaximum(scopeKey: string, maximum: number | undefined, pending: boolean): number | undefined {
  const [snapshot, setSnapshot] = useState<CapacityMaximumSnapshot>(() => nextCapacityMaximum(undefined, scopeKey, maximum, pending));
  const current = nextCapacityMaximum(snapshot, scopeKey, maximum, pending);
  // This is historical state, not an effect-derived copy: invalidate the old
  // resource envelope before a single stale-bound frame can be committed.
  if (current !== snapshot) setSnapshot(current);
  return current.maximum;
}

export interface ContextCapacitySliderProps {
  maximum?: number;
  pending: boolean;
  scopeKey: string;
  minimum: number;
  value: string;
  onChange: (value: string) => void;
  ariaLabel: string;
  describedBy?: string;
  style?: React.CSSProperties;
  className?: string;
  hidden?: boolean;
  /** Unknown independent bounds must not reuse a cached maximum as authority. */
  disabled?: boolean;
}

type Gesture = { scopeKey: string; minimum: number; maximum: number } &
  ({ kind: "pointer"; pointerId: number } | { kind: "keyboard" });
const RANGE_KEYS = new Set(["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "PageUp", "PageDown", "Home", "End"]);

export function ContextCapacitySlider({ maximum, pending, scopeKey, minimum, value, onChange,
  ariaLabel, describedBy, style, className, hidden, disabled = false }: ContextCapacitySliderProps) {
  const stableMaximum = useStableCapacityMaximum(scopeKey, maximum, pending);
  const [gradient, setGradient] = useState<CapacityGradientSnapshot>(() => nextCapacityGradient(undefined, scopeKey, style, pending));
  const baseline = nextCapacityGradient(gradient, scopeKey, style, pending);
  if (baseline !== gradient) setGradient(baseline);
  const bandStyle = capacityGradientStyle(style, baseline.bands);
  const [gesture, setGesture] = useState<Gesture>();
  const ordinary = capacitySliderBounds(minimum, stableMaximum, value);
  const active = !hidden && !disabled && !ordinary.disabled && gesture?.scopeKey === scopeKey && gesture.minimum === ordinary.minimum
    ? gesture : undefined;
  if (gesture && !active) setGesture(undefined);
  const bounds = capacitySliderBounds(minimum, stableMaximum, value, active?.maximum);
  const unavailable = disabled || bounds.disabled;
  const finishPointer = (pointerId: number) => setGesture(current =>
    current?.kind === "pointer" && current.pointerId === pointerId ? undefined : current);
  return <input type="range" className={["memory-capacity-slider", className].filter(Boolean).join(" ")}
    min={bounds.minimum} max={bounds.maximum} step={1} value={bounds.value} disabled={unavailable}
    hidden={hidden} style={bandStyle} aria-label={ariaLabel} aria-describedby={describedBy} aria-busy={pending || undefined}
    aria-valuetext={unavailable ? "Capacity unavailable" : undefined}
    onChange={event => { if (!unavailable) onChange(event.currentTarget.value); }}
    onPointerDown={event => {
      if (unavailable || event.button !== 0) return;
      setGesture({ kind: "pointer", scopeKey, minimum: bounds.minimum, maximum: bounds.maximum, pointerId: event.pointerId });
      // Native range controls own their thumb capture. Capturing the pointer
      // on the outer input here prevents Chromium's native drag from moving it.
    }}
    onPointerUp={event => finishPointer(event.pointerId)}
    onPointerCancel={event => finishPointer(event.pointerId)}
    onLostPointerCapture={event => finishPointer(event.pointerId)}
    onKeyDown={event => {
      if (!unavailable && RANGE_KEYS.has(event.key) && !active) {
        setGesture({ kind: "keyboard", scopeKey, minimum: bounds.minimum, maximum: bounds.maximum });
      }
    }}
    onKeyUp={event => { if (RANGE_KEYS.has(event.key)) setGesture(current => current?.kind === "keyboard" ? undefined : current); }}
    onBlur={() => setGesture(undefined)} />;
}
