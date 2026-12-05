import React, { useEffect, useId, useRef, useState } from "react";
import type { LearningTask } from "../../shared/learning";
import type { BuildResourceSelection } from "../../shared/types";
import { MANGUM_GUIDANCE_TEXT, MANGUM_GUIDANCE_VERSION, isMangumGuidanceTask, mangumGuidancePresentation,
  mergeMangumGuidanceTask, runMangumGuidanceLearning, type MangumGuidanceApi } from "./mangumGuidance";
import "./mangumGuidance.css";

export function MangumGuidanceChoice({ value = true, disabled, onChange }: {
  value?: boolean; disabled?: boolean; onChange(value: boolean): void;
}) {
  const description = useId();
  return <div className="mangum-guidance-choice">
    <label className="toggle-row">
      <span><strong>System prompt</strong><small>Train helpful conduct guidance into your SI.</small></span>
      <input type="checkbox" checked={value} disabled={disabled} aria-describedby={description}
        onChange={event => onChange(event.target.checked)} />
      <i aria-hidden="true"><b /></i>
    </label>
    <div id={description} className="mangum-guidance-choice__detail">
      <p>Teaches honesty, privacy, respect for your control and asking permission before consequential actions. This trains the guidance, rather than just adding a chat instruction.</p>
      <p><strong>This cannot be undone by turning the switch off.</strong> Learned changes are persistent and difficult to undo selectively. Restoring an older backup also loses later learning and changes.</p>
      <p>This does not guarantee behavior or safety, establish or rule out consciousness, or replace tool permissions and oversight.</p>
    </div>
    <details><summary>Read guidance v{MANGUM_GUIDANCE_VERSION}</summary><pre>{MANGUM_GUIDANCE_TEXT}</pre></details>
  </div>;
}

export interface MangumImportedGuidanceProps {
  /** Render only after a native import has succeeded; this is the imported library identity, never the origin. */
  brainId: string;
  api?: MangumGuidanceApi;
  /** Called only by an explicit Train/Retry action. Bind the existing lifecycle loader for this imported copy. */
  onPrepare?: () => Promise<void>;
  onDismiss?: () => void;
}

export function MangumImportedGuidance(props: MangumImportedGuidanceProps) {
  return <MangumImportedGuidanceInstance key={props.brainId} {...props} />;
}

function MangumImportedGuidanceInstance({ brainId, api, onPrepare, onDismiss }: MangumImportedGuidanceProps) {
  const [enabled, setEnabled] = useState(true), [task, setTask] = useState<LearningTask>();
  const [busy, setBusy] = useState(false), [scanning, setScanning] = useState(Boolean(api));
  const [error, setError] = useState("");
  const staged = useRef<BuildResourceSelection | undefined>(undefined);
  const owner = useRef(false), alive = useRef(true);
  const status = mangumGuidancePresentation(task);
  const receive = (value: LearningTask): void => {
    if (alive.current) setTask(current => mergeMangumGuidanceTask(current, value, brainId));
  };
  useEffect(() => {
    alive.current = true;
    if (!api) { setScanning(false); return () => { alive.current = false; }; }
    let active = true, unsubscribe = () => {};
    try {
      unsubscribe = api.learning.onEvent(event => { if (active && isMangumGuidanceTask(event.task, brainId)) receive(event.task); });
      void api.learning.list(brainId).then(tasks => {
        if (active) for (const saved of tasks) if (isMangumGuidanceTask(saved, brainId)) receive(saved);
      }).catch(failure => { if (active) setError(messageOf(failure)); }).finally(() => { if (active) setScanning(false); });
    } catch (failure) { setError(messageOf(failure)); setScanning(false); }
    return () => { active = false; alive.current = false; unsubscribe(); };
  }, [api, brainId]);

  const run = async (): Promise<void> => {
    if (!api || !enabled || owner.current) return;
    owner.current = true; setBusy(true); setError("");
    try {
      receive(await runMangumGuidanceLearning({ brainId, api, onPrepare, selection: staged.current,
        onStaged: value => { staged.current = value; } }));
    } catch (failure) { if (alive.current) setError(messageOf(failure)); }
    finally { owner.current = false; if (alive.current) setBusy(false); }
  };
  const control = async (action: "pause" | "stop"): Promise<void> => {
    if (!api || !task || owner.current) return;
    owner.current = true; setBusy(true); setError("");
    try { receive(await api.learning[action](brainId, task.id)); }
    catch (failure) { if (alive.current) setError(messageOf(failure)); }
    finally { owner.current = false; if (alive.current) setBusy(false); }
  };
  const running = task && ["running", "queued"].includes(task.state);
  return <section className="mangum-imported-guidance" aria-label="Optional imported-brain guidance" aria-busy={busy || scanning}>
    <h2>Optional learned guidance</h2>
    <p>Train guidance loads the imported copy and learns into that copy. Your original .omni bundle is not changed. Keep an export made before training if you want a restore point.</p>
    <MangumGuidanceChoice value={enabled} disabled={busy || Boolean(task)} onChange={setEnabled} />
    <p role="status" aria-live="polite">{scanning ? "Checking saved guidance learning…" : status.label}</p>
    {task ? <small>Saved task: {task.id}. You can also review and resume it in Training &amp; Evolution.</small> : null}
    {task?.error ? <p role="alert">{task.error}</p> : null}
    {error ? <p role="alert">{error}</p> : null}
    {!api ? <p>Guidance learning is available in the desktop app.</p> : null}
    <div className="mangum-imported-guidance__actions">
      {!task || status.retryable ? <button type="button" className="button button--primary" disabled={!api || !enabled || busy || scanning}
        onClick={() => void run()}>{busy ? "Preparing guidance…" : task ? "Retry guidance learning" : "Train guidance"}</button> : null}
      {running ? <button type="button" className="button button--secondary" disabled={busy} onClick={() => void control("pause")}>Pause learning</button> : null}
      {task && ["running", "queued", "paused", "waiting"].includes(task.state) ? <button type="button" className="button button--secondary" disabled={busy}
        onClick={() => void control("stop")}>Stop learning</button> : null}
      {onDismiss ? <button type="button" className="button button--secondary" disabled={busy} onClick={onDismiss}>{task ? "Close" : "Later"}</button> : null}
    </div>
    {running ? <p>Closing this offer does not stop learning. Use Pause or Stop to retain progress at the supported safe boundary.</p> : null}
  </section>;
}

function messageOf(failure: unknown): string {
  return failure instanceof Error ? failure.message : "Guidance learning could not finish. Your imported brain and any saved progress remain available.";
}
