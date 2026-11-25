import { useId } from "react";
import { TEACH_FACT_CHARACTER_LIMIT } from "../../shared/teaching";
import type { TeachFactState } from "./teachFactControls";
import "./onboarding.css";
import "./pluginManager.css";

export function teachFactCharacterLabel(text: string): string {
  let count = 0;
  for (const _character of text) if (++count > TEACH_FACT_CHARACTER_LIMIT) return `>${TEACH_FACT_CHARACTER_LIMIT}`;
  return String(count);
}

/** Compact existing inline-review styles; cancelling edits never cancels a neural writer. */
export function TeachFactPanel({ state, onChange, onSubmit, onClose }: {
  state: TeachFactState; onChange(text: string): void; onSubmit(): void; onClose(): void;
}) {
  const id = useId();
  if (!state.open) return null;
  return <section className="plugin-approval-review" aria-label="Teach a fact">
    <strong>Teach a fact</strong>
    <p>Add a short fact to current context and learned state. Use Learn for longer material or facts that do not fit the current context.</p>
    <form className="onboarding-profile" onSubmit={event => { event.preventDefault(); onSubmit(); }}>
      <div className="onboarding-profile__fields"><label className="onboarding-profile__notes" htmlFor={id}>
        <span>Fact · {teachFactCharacterLabel(state.text)}/{TEACH_FACT_CHARACTER_LIMIT} characters</span>
        <textarea id={id} rows={3} value={state.text} disabled={state.pending}
          aria-describedby={`${id}-status`} onChange={event => onChange(event.target.value)}
          onKeyDown={event => { if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) { event.preventDefault(); onSubmit(); } }} />
      </label></div>
      <div id={`${id}-status`}>
        {state.pending ? <p role="status">{state.status}</p> : null}
        {state.error ? <p role="alert">{state.error}</p> : null}
      </div>
      <div className="plugin-manager__actions">
        <button type="submit" className="button button--primary" disabled={state.pending || !state.text.trim()}>Teach</button>
        <button type="button" className="button" onClick={onClose}>{state.pending ? "Close" : "Cancel"}</button>
      </div>
    </form>
  </section>;
}
