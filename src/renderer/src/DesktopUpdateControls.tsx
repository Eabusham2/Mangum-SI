import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import type { DesktopUpdatesApi, DesktopUpdateState } from "../../shared/desktopUpdates";
import { Icon } from "./icons";
import "./onboarding.css";

const actionLabels = {
  check: "Check for updates",
  download: "Download update",
  savePackage: "Save verified package…",
  install: "Install update"
};
const failures = {
  check: "Could not check for updates. Try again.",
  download: "Could not download the update. Check for updates to try again.",
  savePackage: "Could not save the verified package. Try again.",
  install: "Could not start the updater. Try again.",
  setAutomatic: "Could not save the automatic update setting. Try again."
};

function describeUpdate(state?: DesktopUpdateState): string {
  if (!state) return "Reading desktop update settings…";
  if (state.message) return state.message;
  switch (state.phase) {
    case "disabled": return "This installation does not support in-app updates.";
    case "idle": return "Check for a newer version of Omni Studio.";
    case "checking": return "Checking for updates…";
    case "current": return "Omni Studio is up to date.";
    case "available": return "An update is available.";
    case "downloading": return "Downloading the update…";
    case "ready": return state.portableInPlace ? "The verified update is ready for this portable workspace."
      : state.portableCopy ? "The verified update is ready for a new portable copy."
      : state.portablePackage ? "The verified package is ready to save." : "The update is ready to install.";
    case "installing": return "Starting the updater…";
    case "error": return "The update could not proceed. Check for updates to try again.";
  }
}

function UpdateDialog({ id, children, onClose }: { id: string; children: ReactNode; onClose(): void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const heading = useId();
  useEffect(() => {
    const modal = dialog.current;
    const previous = document.activeElement;
    if (modal && !modal.open) modal.showModal();
    return () => {
      modal?.close();
      if (previous instanceof HTMLElement && previous.isConnected) previous.focus({ preventScroll: true });
    };
  }, []);
  return <dialog ref={dialog} id={id} className="onboarding-backdrop desktop-updates-dialog" aria-modal="true" aria-labelledby={heading}
    onCancel={event => { event.preventDefault(); event.stopPropagation(); onClose(); }}
    onClick={event => { if (event.target === event.currentTarget) onClose(); }}>
    <section className="onboarding-tour">
      <header className="onboarding-header">
        <h2 id={heading}>Desktop updates</h2>
        <button type="button" className="button button--ghost" onClick={onClose}><Icon name="close" size={16} />Close</button>
      </header>
      <div className="onboarding-body">{children}</div>
    </section>
  </dialog>;
}

export function DesktopUpdateControls({ api }: { api: DesktopUpdatesApi }) {
  const [state, setState] = useState<DesktopUpdateState>();
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState("");
  const connection = useRef<{ events: number; busy: boolean } | null>(null);
  const id = useId();
  const help = useId();

  useEffect(() => {
    const owner = { events: 0, busy: false };
    connection.current = owner;
    setState(undefined); setBusy(false); setFailure("");
    const unsubscribe = api.onChanged(snapshot => {
      if (connection.current !== owner) return;
      owner.events++;
      setState(snapshot); setFailure("");
    });
    void api.get().then(snapshot => {
      if (connection.current === owner && owner.events === 0) setState(snapshot);
    }).catch(() => {
      if (connection.current === owner && owner.events === 0) setFailure("Could not read desktop update settings. Try checking for updates.");
    });
    return () => { connection.current = null; unsubscribe(); };
  }, [api]);

  const run = async (request: keyof typeof failures, call: () => Promise<DesktopUpdateState>) => {
    const owner = connection.current;
    if (!owner || owner.busy) return;
    const eventsBeforeRequest = owner.events;
    owner.busy = true;
    setBusy(true); setFailure("");
    try {
      const snapshot = await call();
      // The app-wide event stream is authoritative when it advanced during our request.
      if (connection.current === owner && owner.events === eventsBeforeRequest) setState(snapshot);
    } catch {
      if (connection.current === owner) setFailure(failures[request]);
    } finally {
      if (connection.current === owner) {
        owner.busy = false;
        setBusy(false);
      }
    }
  };

  // An IPC failure is not a new Main snapshot. Keep the save action when
  // Main's most recent state still owns an authenticated portable download.
  const readyPortablePackage = state?.phase === "ready" && state.portablePackage === true;
  const phase = failure && !readyPortablePackage ? "error" : state?.phase;
  const action = phase === "available" || phase === "downloading" ? "download" :
    phase === "ready" || phase === "installing" ? (state?.portablePackage && !state.portableInPlace ? "savePackage" : "install") : "check";
  const locked = busy || phase === "checking" || phase === "downloading" || phase === "installing";
  const updateWaiting = phase === "available" || phase === "ready";
  const progress = phase === "downloading" && state?.progress !== undefined && Number.isFinite(state.progress)
    ? Math.min(100, Math.max(0, state.progress)) : undefined;

  return <>
    <button type="button" className="button button--ghost titlebar__global-action desktop-updates-trigger"
      aria-label="Desktop updates" aria-description={updateWaiting ? "An update is available" : undefined}
      title={updateWaiting ? "Desktop updates · Update available" : "Desktop updates"}
      aria-haspopup="dialog" aria-expanded={open} aria-controls={open ? id : undefined} onClick={() => setOpen(true)}>
      <Icon name="download" size={16} /><span>Updates</span>
      {updateWaiting ? <i className="status-dot status-dot--live" aria-hidden="true" /> : null}
    </button>
    {open ? <UpdateDialog id={id} onClose={() => setOpen(false)}>
      {state ? <p>Installed version: <strong>{state.currentVersion}</strong></p> : null}
      {state?.availableVersion ? <p>Update version: <strong>{state.availableVersion}</strong></p> : null}
      <p role={failure || phase === "error" ? "alert" : "status"}>{failure || describeUpdate(state)}</p>
      {phase === "downloading" ? <div>
        <progress aria-label="Update download progress" max={100} value={progress} />
        {progress === undefined ? null : <small>{Math.floor(progress)}%</small>}
      </div> : null}
      {phase === "ready" ? <p>{state?.portableInPlace
        ? "Install in place replaces only the verified application runtime after saving. This portable workspace and its saved files stay at their current paths."
        : state?.portableCopy
          ? "To create a new portable workspace without extracting anything yourself, go to Brain Library → Portable workspace → Create a portable copy and choose the verified update. This copy stays unchanged."
        : state?.portablePackage
          ? "Save and extract the package outside this workspace. Use it to create a new portable workspace from your current saved brain. This copy stays unchanged."
          : "Installing may restart Omni Studio or open your system installer."}</p> : null}
      {state && phase !== "disabled" ? <div className="appearance-notifications">
        <button type="button" role="switch" aria-label="Check for updates automatically" aria-describedby={help}
          aria-checked={state.automatic} disabled={locked} onClick={() => void run("setAutomatic", () => api.setAutomatic(!state.automatic))}>
          <span><strong>Check for updates automatically</strong><small id={help}>Downloads and installations only happen when you ask.</small></span>
          <i aria-hidden="true"><b /></i>
        </button>
      </div> : null}
      {phase !== "disabled" ? <button type="button"
        className={`button button--${action === "check" ? "secondary" : "primary"} desktop-updates-action`}
        disabled={locked || !phase} onClick={() => void run(action, () => api[action]())}>
        {action === "install" && state?.portableInPlace ? "Install in place" : actionLabels[action]}</button> : null}
      {readyPortablePackage && action !== "savePackage" ? <button type="button"
        className="button button--secondary desktop-updates-action" disabled={locked}
        onClick={() => void run("savePackage", () => api.savePackage())}>
        {actionLabels.savePackage}</button> : null}
    </UpdateDialog> : null}
  </>;
}
