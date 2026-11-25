import { useEffect, useId, useState } from "react";
import { firstBrainGuideCards, firstGuideCardForStep, guideDelay, type GuidePlayback } from "./firstBrainGuideState";
import "./firstBrainGuide.css";

export function FirstBrainGuide({ step, onStepChange, onDismiss, disabled = false }: {
  step: number;
  onStepChange(step: number): void;
  onDismiss(): void;
  disabled?: boolean;
}) {
  const titleId = useId();
  const [index, setIndex] = useState(() => firstGuideCardForStep(step));
  const [playback, setPlayback] = useState<GuidePlayback>("paused");
  const card = firstBrainGuideCards[index]!;
  useEffect(() => {
    if (firstBrainGuideCards[index]!.step !== step) setIndex(firstGuideCardForStep(step));
  }, [step, index]);
  useEffect(() => {
    const delay = guideDelay(playback);
    if (delay === undefined || disabled || index === firstBrainGuideCards.length - 1) return;
    const timer = window.setTimeout(() => {
      const next = index + 1;
      setIndex(next);
      if (next === firstBrainGuideCards.length - 1) setPlayback("paused");
      onStepChange(firstBrainGuideCards[next]!.step);
    }, delay);
    return () => window.clearTimeout(timer);
  }, [playback, index, onStepChange, disabled]);
  const move = (next: number): void => {
    setPlayback("paused"); setIndex(next); onStepChange(firstBrainGuideCards[next]!.step);
  };
  return <aside className="first-brain-guide" aria-labelledby={titleId}>
    <div className="first-brain-guide__heading">
      <span>FIRST BRAIN GUIDE · {index + 1}/{firstBrainGuideCards.length}</span>
      <button type="button" className="button button--ghost" onClick={onDismiss}>Skip guide</button>
    </div>
    <div aria-live={playback === "fast" ? "off" : "polite"} aria-atomic="true">
      <h3 id={titleId}>{card.title}</h3>
      <p>{card.body}</p>
      <small>Look for: {card.target}</small>
    </div>
    <div className="first-brain-guide__actions" role="group" aria-label="Setup tutorial playback">
      <button type="button" className="button button--secondary" disabled={disabled || index === 0} onClick={() => move(index - 1)}>Previous tip</button>
      <button type="button" className="button button--secondary" disabled={disabled || index === firstBrainGuideCards.length - 1} aria-pressed={playback === "play"}
        onClick={() => setPlayback(playback === "paused" ? "play" : "paused")}>{playback === "paused" ? "Play" : "Pause"}</button>
      <button type="button" className="button button--secondary" disabled={disabled || index === firstBrainGuideCards.length - 1} aria-pressed={playback === "fast"}
        onClick={() => setPlayback(playback === "fast" ? "paused" : "fast")}>Fast play · 4×</button>
      <button type="button" className="button button--primary" disabled={disabled}
        onClick={() => index === firstBrainGuideCards.length - 1 ? onDismiss() : move(index + 1)}>
        {index === firstBrainGuideCards.length - 1 ? "Finish guide" : "Next tip"}
      </button>
    </div>
    {disabled ? <small>The guide waits while your current operation finishes.</small> : null}
  </aside>;
}
