import type { BrainPersonalizationState } from "./brainPersonalization";

/** Existing inline review styling; no modal or focus capture. */
export function PersonalizationOffer({ state, onLearn, onLater }: {
  state: BrainPersonalizationState;
  onLearn(): void;
  onLater(): void;
}) {
  if (!state.offer && !state.queued) return null;
  return <section className="plugin-approval-review" aria-label="Personal facts learning">
    <strong>{state.queued ? "Personalization queued" : "Refresh personal facts?"}</strong>
    <p>{state.queued ? "Learning will start after the current reply and queued messages finish. Your draft and attachments stay unchanged."
      : <>Teach this brain your current saved About you details and files now? You can also use <code>/repersonalize</code> later.</>}</p>
    {state.error ? <p role="alert">{state.error}</p> : null}
    <div className="plugin-manager__actions">
      {!state.queued ? <button type="button" className="button button--primary" disabled={state.pending} onClick={onLearn}>Learn now</button> : null}
      <button type="button" className="button" onClick={onLater}>Later</button>
    </div>
  </section>;
}
