import { useEffect, useRef } from "react";
import type { OnboardingOutcome } from "./onboardingTutorial";
import { Icon } from "./icons";
import diamond from "./assets/mangum/diamond-liquid-glass.svg";

export function MangumHelp({ onClose, onStartSetup }: {
  onClose(outcome: OnboardingOutcome): void;
  onStartSetup(): void;
}) {
  const panel = useRef<HTMLElement>(null);
  const close = useRef(onClose); close.current = onClose;
  useEffect(() => {
    const previous = document.activeElement;
    panel.current?.focus();
    const keyboard = (event: KeyboardEvent): void => {
      if (event.key === "Escape") { event.preventDefault(); close.current("skipped"); }
      if (event.key !== "Tab" || !panel.current) return;
      const items = [...panel.current.querySelectorAll<HTMLElement>('button:not(:disabled), a[href], summary, [tabindex="0"]')];
      const next = event.shiftKey ? items.at(-1) : items[0];
      if (document.activeElement === panel.current || document.activeElement === (event.shiftKey ? items[0] : items.at(-1))) {
        event.preventDefault(); next?.focus();
      }
    };
    document.addEventListener("keydown", keyboard);
    return () => { document.removeEventListener("keydown", keyboard); if (previous instanceof HTMLElement) previous.focus(); };
  }, []);
  return <div className="mangum-modal-backdrop">
    <section ref={panel} tabIndex={-1} className="mangum-help" role="dialog" aria-modal="true" aria-labelledby="mangum-help-title">
      <button className="icon-button mangum-help__close" aria-label="Close help" onClick={() => onClose("skipped")}><Icon name="close" size={18} /></button>
      <img src={diamond} className="mangum-help__logo" alt="" />
      <p className="mangum-kicker">Hello, Mangum.</p>
      <h1 id="mangum-help-title">Make yourself at home.</h1>
      <p>An SI of your own, with room to learn.</p>
      <div className="mangum-help__steps">
        <article><b>1</b><div><h2>Start talking</h2><p>Add your SI and give it a name. Mangum checks your device and handles the setup. Keep the conversation going whenever you come back.</p></div></article>
        <article><b>2</b><div><h2>Make it yours</h2><p>Open About you to add your details, notes or memories from another AI. You choose what to share and when to teach it.</p></div></article>
        <article><b>3</b><div><h2>Teach something new</h2><p>Use Teach to learn from files, folders or websites. A message attachment helps with a task; Teach deliberately adds learning.</p></div></article>
        <article><b>4</b><div><h2>You’re in control</h2><p>Device actions ask for permission. More contains settings, connections and extra controls whenever you need them.</p></div></article>
      </div>
      <details><summary>Can I move my SI to Omni?</summary><p>Yes. Export its current .omni file and import it into either app. Use a complete export, not a local reference. Files can contain personal conversations, so share them carefully.</p></details>
      <details><summary>What should I expect from a new SI?</summary><p>It starts small, not as a pretrained expert. What it learns, your device and the time spent learning affect its abilities. Check important answers; learning is not a guarantee of correctness.</p></details>
      <footer><button className="button button--ghost" onClick={() => onClose("completed")}>Keep exploring</button><button className="button button--primary" onClick={onStartSetup}>Add your SI</button></footer>
    </section>
  </div>;
}
