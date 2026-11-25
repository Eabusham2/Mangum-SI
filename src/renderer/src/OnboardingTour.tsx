import React, { useEffect, useId, useRef, useState } from "react";
import { Icon } from "./icons";
import { OnboardingProfileStep, type OnboardingProfileApi } from "./OnboardingProfileStep";
import {
  DEMO_CHAT_FOLLOWUP, ONBOARDING_EMAIL_URL, ONBOARDING_FEATURES, ONBOARDING_GITHUB_URL,
  ONBOARDING_STEPS, demoChatFrame, nextTutorialStep, tutorialElapsedDelta,
  type OnboardingOutcome, type OnboardingStepId, type TutorialSpeed
} from "./onboardingTutorial";
import "./onboarding.css";

export interface OnboardingTourProps {
  onClose: (outcome: OnboardingOutcome) => void;
  onStartSetup?: () => void;
  profileApi?: OnboardingProfileApi;
  /** Only for a deliberate in-memory preview adapter. Production profile data uses the host bridge. */
  profilePreview?: boolean;
}

function useReducedMotion(): boolean {
  const [reduced, setReduced] = useState(() => typeof window !== "undefined"
    && typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  useEffect(() => {
    if (typeof window.matchMedia !== "function") return;
    const query = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = (): void => setReduced(query.matches);
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);
  return reduced;
}

function TutorialExternalLink({ href, children }: { href: string; children: React.ReactNode }) {
  const [error, setError] = useState("");
  const alive = useRef(true);
  useEffect(() => { alive.current = true; return () => { alive.current = false; }; }, []);
  return <span className="onboarding-external">
    <a className="button" href={href} target={href.startsWith("https:") ? "_blank" : undefined} rel="noopener noreferrer"
      onClick={event => {
        if (!window.omni?.window?.openExternal) return;
        event.preventDefault(); setError("");
        void window.omni.window.openExternal(href).catch(() => {
          if (alive.current) setError("Could not open this link. You can copy its address instead.");
        });
      }}>{children}</a>
    {error ? <span className="onboarding-link-error" role="status">{error}</span> : null}
  </span>;
}

function HomeScene() {
  return <div className="onboarding-home-scene">
    <div className="onboarding-demo-heading"><Icon name="library" size={22} /><strong>Home</strong><span>Example library</span></div>
    <div className="onboarding-library-card">
      <span className="onboarding-brain-icon"><Icon name="brain" size={34} /></span>
      <strong>Your brains, in one place</strong>
      <p>Build a new brain or import a saved .omni brain. Select existing brains to duplicate, export, merge or remove them.</p>
      <span className="onboarding-illustrative-button"><Icon name="plus" size={15} /> Build a brain</span>
    </div>
    <div className="onboarding-callout"><Icon name="info" size={17} /><p>Opening a saved brain asks to load it. Unloading frees active resources while retaining its saved state.</p></div>
  </div>;
}

function SetupScene({ onInteract }: { onInteract: () => void }) {
  const [size, setSize] = useState("Small");
  const [sources, setSources] = useState(["Text", "Images"]);
  const toggleSource = (source: string): void => {
    onInteract(); setSources(previous => previous.includes(source) ? previous.filter(value => value !== source) : [...previous, source]);
  };
  return <div className="onboarding-setup-scene">
    <ol className="onboarding-setup-path">
      {["Name", "Initial learning", "Memory & storage", "Access & review"].map((label, index) => <li key={label}><b>{index + 1}</b>{label}</li>)}
    </ol>
    <div className="onboarding-demo-heading"><Icon name="database" size={21} /><strong>Try a pretend material selection</strong></div>
    <fieldset className="onboarding-choice-group"><legend>Example material size</legend>
      {["Small", "Medium", "Large"].map(value => <button type="button" key={value} aria-pressed={size === value}
        onClick={() => { onInteract(); setSize(value); }}>{value}</button>)}
    </fieldset>
    <fieldset className="onboarding-choice-group"><legend>Combine material types</legend>
      {["Text", "Images", "Audio", "Video", "App & add-ons"].map(value => <button type="button" key={value}
        aria-pressed={sources.includes(value)} onClick={() => toggleSource(value)}>{sources.includes(value) ? <Icon name="check" size={14} /> : <Icon name="plus" size={14} />}{value}</button>)}
    </fieldset>
    <p className="onboarding-demo-status" role="status">{size} example · {sources.length ? sources.join(", ") : "No sample materials selected"}. Nothing downloads in this tour.</p>
    <div className="onboarding-callout"><Icon name="info" size={17} /><p>In real setup, inspect sizes and sources, combine starter materials with your own, and remove unwanted items before building. Removing a source later does not erase already learned knowledge.</p></div>
  </div>;
}

function ResourcesScene({ onInteract }: { onInteract: () => void }) {
  const [mode, setMode] = useState<"auto" | "manual">("auto");
  const [ram, setRam] = useState(60);
  const [context, setContext] = useState("8K");
  const [spill, setSpill] = useState(false);
  const id = useId();
  return <div className="onboarding-resources-scene">
    <div className="onboarding-demo-heading"><Icon name="memory" size={22} /><strong>Practice resource choices</strong><span>Example values · not your hardware</span></div>
    <fieldset className="onboarding-choice-group"><legend>Sizing</legend>
      <button type="button" aria-pressed={mode === "auto"} onClick={() => { onInteract(); setMode("auto"); }}>Auto · start here</button>
      <button type="button" aria-pressed={mode === "manual"} onClick={() => { onInteract(); setMode("manual"); }}>Manual example</button>
    </fieldset>
    {mode === "auto" ? <div className="onboarding-resource-auto"><Icon name="check" size={22} /><p>Auto measures your device and balances the brain, active context, learning scratch and headroom. Leave it on for your first build.</p></div>
      : <div className="onboarding-resource-controls">
        <label htmlFor={`${id}-ram`}><span>RAM share <strong>{ram}%</strong></span><input id={`${id}-ram`} type="range" min="30" max="90" step="5" value={ram}
          onChange={event => { onInteract(); setRam(Number(event.target.value)); }} /><small>A budget for Omni, not a promise that every byte stays physically reserved. Leave room for your operating system.</small></label>
        <label htmlFor={`${id}-context`}><span>Working context</span><select id={`${id}-context`} value={context}
          onChange={event => { onInteract(); setContext(event.target.value); }}><option>4K</option><option>8K</option><option>16K</option></select><small>Current activity in tokens. Larger windows use more resources; they do not automatically make a brain smarter.</small></label>
        <label className="onboarding-check"><input type="checkbox" checked={spill} onChange={event => { onInteract(); setSpill(event.target.checked); }} /><span>Allow storage in this example<small>More capacity for cold state, with slower access than RAM.</small></span></label>
      </div>}
    <dl className="onboarding-resource-glossary">
      <div><dt>RAM / VRAM</dt><dd>Fast active memory. GPU and system memory may be shared or separate.</dd></div>
      <div><dt>Working context</dt><dd>What is held for the current activity. Learning changes retained parameters over time.</dd></div>
      <div><dt>Drive pool</dt><dd>Storage for checkpoints, scratch and cold state. Keep free space for growth.</dd></div>
    </dl>
    <p className="onboarding-demo-status">The real setup checks fit before Build. Use the measured plan and its warnings; these example values are not recommendations for your device.</p>
  </div>;
}

function WorkspaceScene({ onInteract }: { onInteract: () => void }) {
  const [choice, setChoice] = useState("Steer");
  const explanations: Record<string, string> = {
    Attach: "Attach keeps a file available to the current task. It does not immediately start a separate training job.",
    Learn: "Learn explicitly adds material to ongoing learning. Choose sources and review progress in Training & Evolution.",
    Queue: "While a reply is running, Send becomes Queue. A queued message waits for its turn; use Send now or Steer when appropriate.",
    Steer: "Steer gives the active task a new direction. Hold the composer’s modifier shortcut to switch from Queue to Steer; it should not restart the reply.",
    Stop: "Stop ends the active work. It is not delete, undo or erase. Review partial output before continuing.",
    "Best Work": "Best Work explores extra candidate responses on difficult turns. It can use more time and memory; it does not guarantee a correct answer.",
    "Active mode": "Active mode permits continued activity between messages within your existing permissions. It uses resources until stopped or unloaded."
  };
  return <div className="onboarding-workspace-scene">
    <div className="onboarding-mini-chat"><span className="onboarding-bubble onboarding-bubble--user">Help me explore this idea.</span><span className="onboarding-bubble">Working through it…</span>
      <div className="onboarding-fake-composer"><Icon name="plus" size={17} /><span>Message your brain</span><span className="onboarding-illustrative-button">Queue <Icon name="send" size={14} /></span></div></div>
    <div className="onboarding-choice-group" role="group" aria-label="Try chat control explanations">
      {Object.keys(explanations).map(value => <button type="button" key={value} aria-pressed={choice === value}
        onClick={() => { onInteract(); setChoice(value); }}>{value}</button>)}
    </div>
    <div className="onboarding-feature-detail" role="status"><strong>{choice}</strong><p>{explanations[choice]}</p></div>
    <p className="onboarding-demo-status">Pondering can expand above a reply. Tool activity and approvals appear with the conversation rather than in a separate pretend chat.</p>
  </div>;
}

function FeaturesScene({ onInteract }: { onInteract: () => void }) {
  const [selected, setSelected] = useState<(typeof ONBOARDING_FEATURES)[number]["id"]>("addons");
  const feature = ONBOARDING_FEATURES.find(value => value.id === selected) ?? ONBOARDING_FEATURES[0];
  return <div className="onboarding-features-scene">
    <div className="onboarding-features" role="group" aria-label="Explore feature explanations">
      {ONBOARDING_FEATURES.map(value => <button type="button" key={value.id} aria-pressed={selected === value.id}
        onClick={() => { onInteract(); setSelected(value.id); }}><Icon name={value.icon} size={20} /><span>{value.title}</span></button>)}
    </div>
    <div className="onboarding-feature-detail" role="status"><strong>{feature.title}</strong><p>{feature.detail}</p></div>
    <div className="onboarding-callout"><Icon name="settings" size={17} /><p>Appearance changes layout and theme. Settings holds detailed controls. You can ask in chat for supported actions such as learning, scheduling, RAM/context changes and brain merging.</p></div>
  </div>;
}

const SIMULATION_NODES = [
  { x: 55, y: 117, label: "Input" }, { x: 145, y: 58, label: "Context" }, { x: 168, y: 178, label: "Memory" },
  { x: 277, y: 73, label: "Ideas" }, { x: 295, y: 174, label: "Imagination" }, { x: 395, y: 117, label: "Output" }
];
const SIMULATION_EDGES = [[0, 1], [0, 2], [1, 2], [1, 3], [2, 3], [2, 4], [3, 4], [3, 5], [4, 5], [1, 4]];

function SimulationScene({ elapsed, paused, reducedMotion }: { elapsed: number; paused: boolean; reducedMotion: boolean }) {
  const phase = Math.min(3, Math.floor(elapsed / 2300));
  const captions = ["Input enters current working context.", "Connected regions share ideas, memory and sensory activity.",
    "Learning can strengthen or change retained connections over time.", "The same brain forms a response or imagines media."];
  return <div className={`onboarding-simulation${paused ? " is-paused" : ""}${reducedMotion ? " is-reduced" : ""}`}>
    <svg viewBox="0 0 450 240" role="img" aria-label="Illustrative connected regions of one brain, not live neural activity">
      <title>One connected brain · illustrative model simulation</title>
      <ellipse cx="225" cy="120" rx="205" ry="103" className="onboarding-brain-envelope" />
      {SIMULATION_EDGES.map(([a, b], index) => { const start = SIMULATION_NODES[a!]!, end = SIMULATION_NODES[b!]!;
        return <line key={`${a}-${b}`} x1={start.x} y1={start.y} x2={end.x} y2={end.y}
          className={index % 4 === phase ? "is-active" : ""} />; })}
      {SIMULATION_NODES.map((node, index) => <g key={node.label} className={index === phase + 1 ? "is-active" : ""}>
        <circle cx={node.x} cy={node.y} r={index === 0 || index === 5 ? 18 : 25} />
        <text x={node.x} y={node.y + 40} textAnchor="middle">{node.label}</text>
      </g>)}
    </svg>
    <ol className="onboarding-simulation-phases">{captions.map((caption, index) => <li key={caption} aria-current={index === phase ? "step" : undefined}>
      <span>{index + 1}</span>{caption}</li>)}</ol>
    <p className="onboarding-demo-status">Illustration only. No parameters, activity or performance measurements are being read or changed.</p>
  </div>;
}

function ChatScene({ elapsed, reducedMotion }: { elapsed: number; reducedMotion: boolean }) {
  const frame = demoChatFrame(elapsed, reducedMotion);
  return <div className="onboarding-scripted-chat">
    <span className="onboarding-demo-badge">Scripted demo · no model running</span>
    <div className="onboarding-bubble onboarding-bubble--user">Help me turn my notes into a simple plan.</div>
    <div className="onboarding-ponder"><Icon name="sparkles" size={14} />{frame.pondering ? "Pondering a short plan…" : "Pondering complete"}</div>
    <div className="onboarding-bubble onboarding-bubble--assistant" aria-label="Scripted example reply">{frame.reply || <span className="onboarding-cursor" aria-hidden="true">▍</span>}</div>
    {frame.steer ? <div className="onboarding-direction"><strong>Steered</strong> Keep it short, please.</div> : null}
    {frame.queued ? <div className="onboarding-direction"><strong>Queued</strong> What should I attach?</div> : null}
    {frame.followup ? <><div className="onboarding-bubble onboarding-bubble--user">What should I attach?</div><div className="onboarding-bubble">{DEMO_CHAT_FOLLOWUP}</div></> : null}
    <p className="onboarding-demo-status">{frame.complete ? "Demo complete. Your real brain’s responses depend on its learning." : "The text and timing are predetermined for this tutorial."}</p>
  </div>;
}

function CreditsScene({ onStartSetup, onClose, profilePreview }: OnboardingTourProps) {
  return <div className="onboarding-credits">
    <span className="onboarding-brain-icon"><Icon name="brain" size={44} /></span>
    <h3>Developed by Eabusham2 (Eyad Abushama)</h3>
    <p>Questions, ideas or feedback? Get in touch or visit the project.</p>
    <div className="onboarding-credit-links"><TutorialExternalLink href={ONBOARDING_EMAIL_URL}>eabusham2@gmail.com</TutorialExternalLink>
      <TutorialExternalLink href={ONBOARDING_GITHUB_URL}>GitHub <Icon name="arrow" size={15} /></TutorialExternalLink></div>
    {onStartSetup ? <button type="button" className="button button--primary" onClick={() => { onClose("completed"); onStartSetup(); }}>Set up my first brain <Icon name="arrow" size={15} /></button> : null}
    <p className="onboarding-demo-status">The demos did not create a brain or change its settings. {profilePreview ? "About you details saved in this preview stay only in memory until it reloads." : "Any About you details you explicitly saved remain in your local profile."}</p>
  </div>;
}

/** Exported separately so the finite scene content can be checked without mounting any host surface. */
export function OnboardingScene({ step, elapsed = 0, paused = false, reducedMotion = false, onInteract = () => {}, profileApi, profilePreview, onSkipProfile, ...callbacks }: {
  step: OnboardingStepId; elapsed?: number; paused?: boolean; reducedMotion?: boolean; onInteract?: () => void; onSkipProfile?: () => void;
} & OnboardingTourProps) {
  switch (step) {
    case "home": return <HomeScene />;
    case "profile": return <OnboardingProfileStep api={profileApi} preview={profilePreview} onInteract={onInteract} onSkip={onSkipProfile} />;
    case "setup": return <SetupScene onInteract={onInteract} />;
    case "resources": return <ResourcesScene onInteract={onInteract} />;
    case "workspace": return <WorkspaceScene onInteract={onInteract} />;
    case "features": return <FeaturesScene onInteract={onInteract} />;
    case "simulation": return <SimulationScene elapsed={elapsed} paused={paused} reducedMotion={reducedMotion} />;
    case "chat": return <ChatScene elapsed={elapsed} reducedMotion={reducedMotion} />;
    case "credits": return <CreditsScene {...callbacks} profilePreview={profilePreview} />;
  }
}

export function OnboardingTour({ onClose, onStartSetup, profileApi, profilePreview = false }: OnboardingTourProps) {
  const [index, setIndex] = useState(0), [elapsed, setElapsed] = useState(0);
  const [autoAdvance, setAutoAdvance] = useState(false), [paused, setPaused] = useState(false);
  const [speed, setSpeed] = useState<TutorialSpeed>("normal");
  const [visible, setVisible] = useState(() => typeof document === "undefined" || document.visibilityState !== "hidden");
  const reducedMotion = useReducedMotion();
  const modal = useRef<HTMLDialogElement>(null), panel = useRef<HTMLElement>(null), heading = useRef<HTMLHeadingElement>(null);
  const close = useRef(onClose); close.current = onClose;
  const labelId = useId(), descriptionId = useId();
  const step = ONBOARDING_STEPS[index] ?? ONBOARDING_STEPS[0]!;
  const final = index === ONBOARDING_STEPS.length - 1;
  const animateScene = step.id === "simulation" || step.id === "chat";
  const sceneFinished = elapsed >= step.durationMs;
  const currentProfileApi = profileApi ?? (profilePreview || typeof window === "undefined" ? undefined : window.omni?.userProfile);

  useEffect(() => {
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : undefined;
    const node = panel.current;
    // Native modal top-layer ownership makes the rest of the app inert, including pointer input.
    const dialog = modal.current;
    if (dialog && !dialog.open) dialog.showModal();
    heading.current?.focus({ preventScroll: true });
    const keydown = (event: KeyboardEvent): void => {
      if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); close.current("skipped"); return; }
      if (event.key !== "Tab" || !node) return;
      const elements = [...node.querySelectorAll<HTMLElement>("button:not(:disabled), a[href], input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex='0']")]
        .filter(element => !element.hidden && element.getClientRects().length > 0 && element.getAttribute("aria-hidden") !== "true");
      const first = elements[0], last = elements.at(-1), active = document.activeElement;
      if (!first || !last) { event.preventDefault(); node.focus(); }
      else if (event.shiftKey && (active === first || !elements.includes(active as HTMLElement))) { event.preventDefault(); last.focus(); }
      else if (!event.shiftKey && (active === last || !node.contains(active))) { event.preventDefault(); first.focus(); }
    };
    const containFocus = (event: FocusEvent): void => {
      if (node && !node.contains(event.target as Node)) heading.current?.focus({ preventScroll: true });
    };
    document.addEventListener("keydown", keydown, true); document.addEventListener("focusin", containFocus);
    return () => {
      document.removeEventListener("keydown", keydown, true); document.removeEventListener("focusin", containFocus);
      dialog?.close();
      if (previous?.isConnected) previous.focus({ preventScroll: true });
    };
  }, []);

  useEffect(() => {
    const update = (): void => setVisible(document.visibilityState !== "hidden");
    document.addEventListener("visibilitychange", update);
    return () => document.removeEventListener("visibilitychange", update);
  }, []);

  useEffect(() => {
    if (paused || !visible || final || sceneFinished || (!autoAdvance && !animateScene)) return;
    let last = performance.now();
    const timer = window.setInterval(() => {
      const now = performance.now(), delta = tutorialElapsedDelta(now - last, speed); last = now;
      setElapsed(value => Math.min(step.durationMs, value + delta));
    }, 80);
    return () => window.clearInterval(timer);
  }, [paused, visible, final, sceneFinished, autoAdvance, animateScene, speed, step.durationMs]);

  useEffect(() => {
    if (!autoAdvance || paused || final || elapsed < step.durationMs) return;
    setIndex(value => nextTutorialStep(value)); setElapsed(0);
  }, [autoAdvance, paused, final, elapsed, step.durationMs]);

  const navigate = (next: number): void => {
    setIndex(Math.min(Math.max(next, 0), ONBOARDING_STEPS.length - 1)); setElapsed(0);
    // Manual navigation keeps the user in charge; pressing Play/Fast play resumes automatic steps.
    setAutoAdvance(false); setPaused(false);
    heading.current?.focus({ preventScroll: true });
  };
  const pauseForInteraction = (): void => { setAutoAdvance(false); setPaused(true); };
  const play = (nextSpeed: TutorialSpeed): void => { setSpeed(nextSpeed); setAutoAdvance(true); setPaused(false); };

  return <dialog ref={modal} className={`onboarding-backdrop${speed === "fast" ? " is-fast" : ""}`} aria-modal="true" aria-labelledby={labelId} aria-describedby={descriptionId}
    onCancel={event => { event.preventDefault(); onClose("skipped"); }}>
    <section ref={panel} className="onboarding-tour" tabIndex={-1}>
      <header className="onboarding-header"><span className="onboarding-eyebrow"><Icon name="sparkles" size={15} /> Welcome to Omni</span>
        <button className="button button--ghost" type="button" onClick={() => onClose("skipped")}>Skip tutorial</button></header>
      <nav className="onboarding-steps" aria-label="Tutorial steps"><ol>{ONBOARDING_STEPS.map((value, position) => <li key={value.id}>
        <button type="button" aria-current={position === index ? "step" : undefined} onClick={() => navigate(position)} title={value.title}>
          <span>{position < index ? <Icon name="check" size={13} /> : position + 1}</span><span>{value.label}</span></button>
      </li>)}</ol></nav>
      <div className="onboarding-body"><div className="onboarding-intro">
        <span className="onboarding-step-count" role="status" aria-live="polite" aria-atomic="true">{index + 1} of {ONBOARDING_STEPS.length} · {step.label}</span>
        <h2 ref={heading} id={labelId} tabIndex={-1}>{step.title}</h2><p id={descriptionId}>{step.description}</p>
      </div><div className="onboarding-scene" key={step.id}><OnboardingScene step={step.id} elapsed={elapsed} paused={paused}
        reducedMotion={reducedMotion} onInteract={pauseForInteraction} onClose={onClose} onStartSetup={onStartSetup}
        profileApi={currentProfileApi} profilePreview={profilePreview} onSkipProfile={() => navigate(index + 1)} /></div></div>
      <footer className="onboarding-footer"><div className="onboarding-playback" role="group" aria-label="Tutorial playback">
        <button type="button" className="button" disabled={final} onClick={() => autoAdvance && !paused ? setPaused(true) : play("normal")}
          aria-label={autoAdvance && !paused ? "Pause tutorial" : "Play tutorial at normal speed"}>
          <Icon name={autoAdvance && !paused ? "pause" : "play"} size={15} />{autoAdvance && !paused ? "Pause" : "Play"}</button>
        <button type="button" className="button" disabled={final} aria-pressed={autoAdvance && !paused && speed === "fast"} onClick={() => play("fast")}>Fast play <span aria-hidden="true">4×</span></button>
        {animateScene && !autoAdvance ? <button type="button" className="button button--ghost" onClick={() => setPaused(value => !value)}>{paused ? "Resume demo" : "Pause demo"}</button> : null}
      </div><div className="onboarding-navigation"><button type="button" className="button button--ghost" disabled={index === 0} onClick={() => navigate(index - 1)}>Back</button>
        <button type="button" className="button button--primary" onClick={() => final ? onClose("completed") : navigate(index + 1)}>{final ? "Finish" : "Next"}<Icon name="arrow" size={15} /></button></div></footer>
      <div className="onboarding-progress" role="progressbar" aria-label="Tutorial progress" aria-valuemin={0} aria-valuemax={ONBOARDING_STEPS.length} aria-valuenow={index + 1}
        aria-valuetext={`Step ${index + 1} of ${ONBOARDING_STEPS.length}: ${step.label}`}><span style={{ width: `${((index + 1) / ONBOARDING_STEPS.length) * 100}%` }} /></div>
    </section>
  </dialog>;
}
