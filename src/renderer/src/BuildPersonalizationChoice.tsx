import React from "react";

/** Explicit opt-in, using the builder's existing checkbox/toggle styling. */
export function BuildPersonalizationChoice({ value, disabled, onChange }: {
  value: boolean; disabled?: boolean; onChange(value: boolean): void;
}) {
  return <label className="toggle-row">
    <span><strong>Personalized</strong><small>Include saved About you details and files in initial learning and the model-size estimate.</small></span>
    <input type="checkbox" checked={value} disabled={disabled}
      onChange={event => onChange(event.target.checked)} />
    <i aria-hidden="true"><b /></i>
  </label>;
}
