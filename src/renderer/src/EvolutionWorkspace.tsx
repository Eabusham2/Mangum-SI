import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState
} from "react";
import type {
  BrainDocument,
  EvolutionCandidate,
  EvolutionRun,
  EvolutionStartRequest,
  ToolPermissionLevel
} from "@shared/types";
import { Icon } from "./icons";
import { napOptionsFromJson, type NapControls } from "./napControls";
import {
  buildEvolutionStartRequest,
  buildConnectedMiniEvolutionStartRequest,
  canApproveEvolution,
  canRollbackEvolution,
  canStopEvolution,
  groupEvolutionRuns
} from "./evolutionView";

interface EvolutionWorkspaceProps {
  brain: BrainDocument;
  objective: string;
  embedded?: boolean;
  nap?: NapControls;
  onOpenPermissions: () => void;
  onToast: (message: string) => void;
}

export function EvolutionTechnicalDetails({ entries }: {
  entries: ReadonlyArray<readonly [string, string]>;
}) {
  const [copyStatus, setCopyStatus] = useState("");
  const mounted = useRef(false);
  const text = entries.map(([label, value]) => `${label}: ${value}`).join("\n");
  const currentText = useRef(text); currentText.current = text;
  useEffect(() => { mounted.current = true; return () => { mounted.current = false; }; }, []);
  useEffect(() => { setCopyStatus(""); }, [text]);
  const copy = async (): Promise<void> => {
    try {
      if (!navigator.clipboard?.writeText) throw new Error("Clipboard access is unavailable. Select the details below to copy them.");
      await navigator.clipboard.writeText(text);
      if (mounted.current && currentText.current === text) setCopyStatus("Details copied.");
    } catch (error) {
      if (mounted.current && currentText.current === text) setCopyStatus(error instanceof Error ? error.message : "Details could not be copied. Select the text below instead.");
    }
  };
  return <details className="evolution-technical-details">
    <summary>Technical details</summary>
    <dl>{entries.map(([label, value]) => <div key={label}><dt>{label}</dt><dd><code>{value}</code></dd></div>)}</dl>
    <button type="button" className="button button--secondary" onClick={() => void copy()}>Copy details</button>
    {copyStatus ? <p role="status">{copyStatus}</p> : null}
  </details>;
}

function relativeTime(value: string): string {
  const delta = Math.max(0, Date.now() - new Date(value).getTime());
  const minutes = Math.round(delta / 60_000);
  if (minutes < 2) return "just now";
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  return `${Math.round(hours / 24)}d ago`;
}

function stateLabel(value: string): string {
  return value.replaceAll("-", " ");
}

function candidateKind(candidate: EvolutionCandidate): string {
  const value = (candidate as EvolutionCandidate & {
    candidateKind?: string;
  }).candidateKind;
  return value ?? "source";
}

function policyCopy(permission: ToolPermissionLevel): string {
  if (permission === "ask") {
    return "Isolated improvement runs may proceed. Evaluation and promotion wait for your explicit review here.";
  }
  if (permission === "auto") {
    return "Passing neural, data, and substrate candidates may promote automatically. Source and architecture promotion still wait for review.";
  }
  if (permission === "full") {
    return "Passing candidates may promote under the immutable evaluator, with exact rollback retained.";
  }
  return "Source changes are off. Existing learning and saved results stay available.";
}

function EvolutionCandidateCard({
  candidate,
  connectedMini,
  permission,
  busyAction,
  onApprove,
  onRollback
}: {
  candidate: EvolutionCandidate;
  connectedMini: boolean;
  permission: ToolPermissionLevel;
  busyAction: string;
  onApprove: (candidate: EvolutionCandidate) => void;
  onRollback: (candidate: EvolutionCandidate) => void;
}) {
  const latestEvaluation = candidate.evaluations.at(-1);
  const miniFactors = candidate.continuationRequest?.weightPatch?.format === "omni-mini-factor-patch";
  const miniInstall = miniFactors || (candidate.continuationRequest?.nap === true && candidate.promotionAvailable === true) ||
    connectedMini && candidateKind(candidate) !== "source" && candidate.promotionAvailable === true;
  const evaluatesInNap = candidate.continuationRequest?.nap === true && candidate.promotionAvailable === false;
  const checksPassed =
    latestEvaluation?.checks.filter((check) => check.passed).length ?? 0;
  const parent = candidate.parentCandidateId
    ? "Refines an earlier candidate"
    : "Based on the original brain";
  const busy = busyAction === candidate.id;

  return (
    <article
      className={`evolution-candidate evolution-candidate--${candidate.state}`}
      data-testid={`evolution-candidate-${candidate.id}`}
    >
      <div className="evolution-candidate__head">
        <span className="evolution-candidate__identity">
          <i><Icon name="pulse" size={15} /></i>
          <span>
            <small>{candidateKind(candidate).toUpperCase()} · G{candidate.generation}</small>
            <strong>{candidate.objective.trim() || "Improvement candidate"}</strong>
          </span>
        </span>
        <em className={`evolution-state evolution-state--${candidate.state}`}>
          <i /> {stateLabel(candidate.state)}
        </em>
      </div>
      <div className="evolution-lineage">
        <span><Icon name="fork" size={13} /> {parent}</span>
        <span>{relativeTime(candidate.updatedAt)}</span>
      </div>
      {latestEvaluation ? (
        <div className="evolution-evaluation">
          <span className={latestEvaluation.passed ? "is-passed" : "is-failed"}>
            <Icon name={latestEvaluation.passed ? "check" : "warning"} size={14} />
            {latestEvaluation.passed ? "Evaluation passed" : "Evaluation failed"}
          </span>
          <span>
            {checksPassed}/{latestEvaluation.checks.length} checks
          </span>
          <details>
            <summary>Measured checks</summary>
            <ul>
              {latestEvaluation.checks.map((check) => (
                <li key={check.name} className={check.passed ? "is-passed" : "is-failed"}>
                  <Icon name={check.passed ? "check" : "close"} size={12} />
                  <span>{check.name}</span>
                  <em>{check.passed ? "pass" : "fail"}</em>
                </li>
              ))}
            </ul>
          </details>
        </div>
      ) : (
        <div className="evolution-evaluation evolution-evaluation--pending">
          <Icon name="activity" size={14} />
          Immutable evaluation has not completed yet.
        </div>
      )}
      <EvolutionTechnicalDetails entries={[
        ["Candidate ID", candidate.id],
        ["Run ID", candidate.runId],
        ["Parent candidate ID", candidate.parentCandidateId ?? "Original brain"],
        ...(latestEvaluation?.diffSha256 ? [["Evaluated change SHA-256", latestEvaluation.diffSha256] as const] : [])
      ]} />
      {candidate.error ? (
        <p className="evolution-candidate__error">
          <Icon name="warning" size={13} /> {candidate.error}
        </p>
      ) : null}
      <div className="evolution-candidate__actions">
        {candidate.installationReceiptPending ? (
          <small>Installation receipt pending. Keep the brain unloaded and refresh to recover it.</small>
        ) : candidate.state === "awaiting-review" && candidate.promotionAvailable === false && latestEvaluation?.passed ? (
          <small>Evaluation passed. Installing this candidate is not available yet.</small>
        ) : null}
        {!candidate.installationReceiptPending && !evaluatesInNap && canApproveEvolution(candidate.state) &&
            !(candidate.promotionAvailable === false && latestEvaluation?.passed) ? (
          <button
            className="button button--primary"
            disabled={Boolean(busyAction)}
            onClick={() => onApprove(candidate)}
          >
            <Icon name={busy ? "activity" : "check"} size={15} />
            <span>
              {busy
                ? miniInstall && latestEvaluation?.passed ? "Installing…" : "Evaluating…"
                : miniInstall && latestEvaluation?.passed
                  ? "Install evaluated candidate"
                  : permission === "ask" && candidate.promotionAvailable !== false && !miniFactors
                    ? "Review, evaluate & promote"
                    : "Evaluate candidate"}
            </span>
          </button>
        ) : null}
        {!candidate.installationReceiptPending && canRollbackEvolution(candidate.state) ? (
          <button
            className="button button--danger"
            disabled={Boolean(busyAction)}
            onClick={() => onRollback(candidate)}
          >
            <Icon name={busy ? "activity" : "archive"} size={15} />
            <span>{busy ? "Rolling back…" : "Roll back exact promotion"}</span>
          </button>
        ) : null}
      </div>
    </article>
  );
}

export function EvolutionWorkspace({
  brain,
  objective,
  embedded = false,
  nap,
  onOpenPermissions,
  onToast
}: EvolutionWorkspaceProps) {
  const [holdoutJson, setHoldoutJson] = useState("");
  const [candidates, setCandidates] = useState<EvolutionCandidate[]>([]);
  const [knownRuns, setKnownRuns] = useState<EvolutionRun[]>([]);
  const [loading, setLoading] = useState(Boolean(window.omni));
  const [starting, setStarting] = useState(false);
  const [busyRun, setBusyRun] = useState("");
  const [busyCandidate, setBusyCandidate] = useState("");
  const [loadError, setLoadError] = useState("");
  const [napDevelopmentJson, setNapDevelopmentJson] = useState("");
  const [napInputError, setNapInputError] = useState("");
  const [miniSource, setMiniSource] = useState({ brainId: brain.id, text: "", layers: "", experts: "", router: "" });
  const connectedMini = brain.config.nativeArchitecture?.formatVersion === 9;
  const miniSourceText = miniSource.brainId === brain.id ? miniSource.text : "";
  const miniSourceDepth = miniSource.brainId === brain.id ? miniSource.layers : "";
  const miniSourceExperts = miniSource.brainId === brain.id ? miniSource.experts : "";
  const miniSourceRouter = miniSource.brainId === brain.id ? miniSource.router : "";
  const permission =
    brain.toolPermissions?.find(
      (entry) => entry.toolId === "source.self-modify"
    )?.level ?? "off";
  const enabled = permission !== "off";
  const runs = useMemo(
    () => groupEvolutionRuns(candidates, nap?.state.run
      ? [nap.state.run, ...knownRuns.filter(run => run.id !== nap.state.run!.id)] : knownRuns),
    [candidates, knownRuns, nap?.state.run]
  );

  const reload = useCallback(async (quiet = false) => {
    if (!window.omni) {
      setLoading(false);
      return;
    }
    if (!quiet) setLoading(true);
    try {
      setCandidates(await window.omni.evolution.listCandidates(brain.id));
      setLoadError("");
    } catch (error) {
      setLoadError(
        error instanceof Error
          ? error.message
          : "Evolution history could not be loaded."
      );
    } finally {
      if (!quiet) setLoading(false);
    }
  }, [brain.id]);

  useEffect(() => {
    setCandidates([]);
    setKnownRuns([]);
    void reload();
    if (!window.omni) return;
    const timer = window.setInterval(() => void reload(true), 5_000);
    return () => window.clearInterval(timer);
  }, [reload]);

  const startNap = async (): Promise<void> => {
    if (!nap || !window.omni || !enabled || starting || nap.state.pending || nap.state.waiting) return;
    setNapInputError("");
    try {
      const options = napOptionsFromJson(brain.id, holdoutJson, napDevelopmentJson);
      await nap.request(options);
    } catch (error) {
      const message = error instanceof Error ? error.message : "Nap evaluation data is invalid.";
      setNapInputError(message); onToast(message);
    }
  };

  const start = async () => {
    if (!objective.trim() || starting || nap?.state.pending || nap?.state.waiting || !enabled) return;
    if (!window.omni) {
      onToast("Evolution requires the packaged local desktop runtime.");
      return;
    }
    setStarting(true);
    try {
      const run = await window.omni.evolution.start(
        connectedMini ? buildConnectedMiniEvolutionStartRequest(brain.id, objective, miniSourceText, Number(miniSourceDepth),
          Number(miniSourceExperts), Number(miniSourceRouter)) : buildEvolutionStartRequest({
          brainId: brain.id,
          objective,
          recursive: true,
          candidateKind: "substrate",
          sourceIds: [],
          geometryHoldouts: holdoutJson.trim()
            ? JSON.parse(holdoutJson) as NonNullable<EvolutionStartRequest["geometryHoldouts"]> : undefined
        })
      );
      setKnownRuns((current) => [
        run,
        ...current.filter((entry) => entry.id !== run.id)
      ]);
      await reload(true);
      onToast(
        run.state === "failed"
          ? run.error ?? "The improvement run failed to start."
          : "Improvement queued in an isolated copy."
      );
    } catch (error) {
      onToast(
        error instanceof Error
          ? error.message
          : "The improvement run could not start."
      );
    } finally {
      setStarting(false);
    }
  };

  const stop = async (runId: string) => {
    if (!window.omni || busyRun) return;
    setBusyRun(runId);
    try {
      const run = await window.omni.evolution.stop(brain.id, runId);
      setKnownRuns((current) => [
        run,
        ...current.filter((entry) => entry.id !== run.id)
      ]);
      await reload(true);
      onToast("Improvement run stopped; its saved results remain available.");
    } catch (error) {
      await reload(true);
      onToast(error instanceof Error ? error.message : "The evolution run could not be stopped.");
    } finally {
      setBusyRun("");
    }
  };

  const approve = async (candidate: EvolutionCandidate) => {
    if (!window.omni || busyCandidate) return;
    setBusyCandidate(candidate.id);
    try {
      const updated = await window.omni.evolution.approve({
        brainId: brain.id,
        candidateId: candidate.id
      });
      await reload(true);
      onToast(
        updated.state === "promoted"
          ? "Improvement passed evaluation and was promoted with rollback available."
          : updated.state === "rejected"
            ? updated.error ?? "The immutable evaluator rejected this candidate."
            : `Improvement is ${stateLabel(updated.state)}.`
      );
    } catch (error) {
      onToast(error instanceof Error ? error.message : "Candidate evaluation failed.");
    } finally {
      setBusyCandidate("");
    }
  };

  const rollback = async (candidate: EvolutionCandidate) => {
    if (!window.omni || busyCandidate) return;
    setBusyCandidate(candidate.id);
    try {
      await window.omni.evolution.rollback({
        brainId: brain.id,
        candidateId: candidate.id
      });
      await reload(true);
      onToast("Restored the exact previous state for this improvement.");
    } catch (error) {
      onToast(error instanceof Error ? error.message : "The candidate could not be rolled back.");
    } finally {
      setBusyCandidate("");
    }
  };

  return (
    <section className={embedded ? "evolution-workspace--embedded" : "content-page evolution-page"} aria-label="Evolution">
      <div className="content-page__title">
        <div>
          <h2>Evolution</h2>
        </div>
        <div className="evolution-policy">
          <span className={`evolution-policy__badge evolution-policy__badge--${permission}`}>
            <i /> {permission} permission
          </span>
          <button className="button button--secondary" onClick={onOpenPermissions}>
            <Icon name="settings" size={15} />
            <span>Permissions</span>
          </button>
        </div>
      </div>

      <div className="evolution-layout">
        <aside className="surface evolution-compose">
          <div className="surface-title">
            <div>
              <h3>Improve from your goal</h3>
              <p>{objective.trim() || "Add an improvement goal in the shared input."}</p>
            </div>
            <Icon name="pulse" size={19} />
          </div>
          <details className="evolution-evaluation-options"><summary>Evaluation data</summary>
          <fieldset className="evolution-geometry">
            <legend>Protected native improvement evaluation</legend>
            <label><span>Real held-out files (JSON declarations)</span><textarea rows={8} value={holdoutJson}
                onChange={(event) => { setHoldoutJson(event.target.value); setNapInputError(""); }}
                placeholder={'{"token":[{"path":"/absolute/text.jsonl","records":20}],"modality":[{"path":"/absolute/heldout.wav","kind":"audio","conditionText":"literal recorded utterance"}],"tool":[{"path":"/absolute/tools.jsonl","records":20}]}'} /></label>
            {nap ? <label title='Separate JSONL files containing {"text":"…"} records, used only for Nap practice checks. Keep final held-out files separate. Leave blank to reuse the saved registration.'>
              <span>Nap practice checks</span><textarea rows={4} value={napDevelopmentJson}
                onChange={event => { setNapDevelopmentJson(event.target.value); setNapInputError(""); }}
                placeholder={'[{"path":"/absolute/nap-practice.jsonl","records":20}]'} />
            </label> : null}
            <small>{connectedMini ? "These declarations register protected data through Nap. The separate improvement action uses the last registered evaluation."
              : "Leave blank to reuse protected evaluation data. Missing evidence cannot authorize promotion."}</small>
          </fieldset>
          </details>
          {connectedMini ? <fieldset className="evolution-geometry">
            <legend>Connected Mini proposal</legend>
            <label><span>Training text (optional)</span>
              <textarea rows={4} value={miniSourceText} onChange={event => setMiniSource({
                brainId: brain.id, text: event.target.value, layers: miniSourceDepth, experts: miniSourceExperts, router: miniSourceRouter
              })} />
            </label>
            <label><span>Append decoder layers (optional)</span>
              <input type="number" min={0} step={1} value={miniSourceDepth} placeholder="0"
                onChange={event => setMiniSource({ brainId: brain.id, text: miniSourceText, layers: event.target.value, experts: miniSourceExperts, router: miniSourceRouter })} />
            </label>
            <label><span>Append experts (optional)</span>
              <input type="number" min={0} step={1} value={miniSourceExperts} placeholder="0"
                onChange={event => setMiniSource({ brainId: brain.id, text: miniSourceText, layers: miniSourceDepth, experts: event.target.value, router: miniSourceRouter })} />
            </label>
            <label><span>Append router neurons (optional)</span>
              <input type="number" min={0} step={1} value={miniSourceRouter} placeholder="0"
                onChange={event => setMiniSource({ brainId: brain.id, text: miniSourceText, layers: miniSourceDepth, experts: miniSourceExperts, router: event.target.value })} />
            </label>
            <small>Blank training text uses actual retained latent replay vectors. If there are none, no candidate is trained. Choose one growth option. New capacity starts with no outward effect; installation still needs your approval.</small>
          </fieldset> : null}
          <div className={`evolution-permission-note evolution-permission-note--${permission}`}>
            <Icon name={enabled ? "info" : "warning"} size={15} />
            <span>
              <strong>
                {`${permission.toUpperCase()} program-change policy`}
              </strong>
              <small>
                {connectedMini && enabled ? "Connected Mini proposals stay isolated until you approve installation." : policyCopy(permission)}
              </small>
            </span>
          </div>
          <button
            className="button button--primary evolution-start"
            disabled={!enabled || !objective.trim() || starting || nap?.state.pending || nap?.state.waiting}
            onClick={() => void start()}
          >
            <Icon name={starting ? "activity" : "play"} size={16} />
            <span>{starting ? "Creating isolated overlay…" : connectedMini ? "Propose an improvement" : "Start improvement run"}</span>
          </button>
          {nap ? <button type="button" className="button button--secondary evolution-start"
            disabled={!enabled || !window.omni || starting || nap.state.pending || nap.state.waiting || Boolean(busyRun) || Boolean(busyCandidate)}
            title="Integrate learned knowledge and evaluate self-generated practice"
            onClick={() => void startNap()}>
            <Icon name={nap.state.pending ? "activity" : "brain"} size={16} />
            <span>{nap.state.pending ? "Starting Nap…" : nap.state.waiting ? "Nap queued" : "Nap"}</span>
          </button> : null}
          {nap?.state.waiting ? <div role="status">
            <p>Nap is waiting for this brain to be ready.</p>
            <button type="button" className="button button--secondary" onClick={() => nap.cancelWait()}>Cancel wait</button>
          </div> : null}
          {nap?.state.pending ? <p role="status">Nap is preparing its isolated candidate. Follow its run below.</p> : null}
          {napInputError || nap?.state.error ? <p role="alert" className="evolution-candidate__error">{napInputError || nap?.state.error}</p> : null}
        </aside>

        <section className="surface evolution-archive">
          <div className="surface-title">
            <div>
              <h2>Runs & candidate lineage</h2>
              <p>
                {runs.length} run{runs.length === 1 ? "" : "s"} ·{" "}
                {candidates.length} candidate{candidates.length === 1 ? "" : "s"}
              </p>
            </div>
            <button
              className="icon-button"
              aria-label="Refresh evolution archive"
              title="Refresh evolution archive"
              disabled={loading}
              onClick={() => void reload()}
            >
              <Icon name="activity" size={15} />
            </button>
          </div>
          {loadError ? (
            <div className="evolution-empty evolution-empty--error">
              <Icon name="warning" size={18} />
              <span><strong>Archive unavailable</strong><small>{loadError}</small></span>
            </div>
          ) : loading ? (
            <div className="evolution-empty">
              <Icon name="activity" size={18} />
              <span><strong>Reading evolution archive</strong><small>Synchronizing isolated worker candidates…</small></span>
            </div>
          ) : runs.length === 0 ? (
            <div className="evolution-empty">
              <Icon name="fork" size={18} />
              <span>
                <strong>No improvement runs yet</strong>
                <small>Start with a measured limitation; the immutable origin stays untouched.</small>
              </span>
            </div>
          ) : (
            <div className="evolution-run-list">
              {runs.map((run) => {
                const displayedState = busyRun === run.id ? "stopping" : run.state;
                return (
                <section className="evolution-run" key={run.id} aria-busy={busyRun === run.id || undefined}>
                  <header>
                    <span>
                      <small>IMPROVEMENT RUN · GENERATION {run.generation}</small>
                      <strong>{run.objective}</strong>
                      <em>
                        Updated {relativeTime(run.updatedAt)}
                      </em>
                    </span>
                    <span>
                      <em
                        className={`evolution-state evolution-state--${displayedState}`}
                        aria-live="polite"
                      >
                        <i /> {stateLabel(displayedState)}
                      </em>
                      {canStopEvolution(run.state) ? (
                        <button
                          className="button button--danger"
                          disabled={Boolean(busyRun)}
                          onClick={() => void stop(run.id)}
                        >
                          <Icon
                            name={busyRun === run.id || run.state === "stopping" ? "activity" : "close"}
                            size={14}
                          />
                          <span>
                            {busyRun === run.id
                              ? "Stopping…"
                              : run.state === "stopping"
                                ? "Retry stop"
                                : "Stop"}
                          </span>
                        </button>
                      ) : null}
                    </span>
                  </header>
                  <div className="evolution-run__candidates">
                    <EvolutionTechnicalDetails entries={[["Run ID", run.id]]} />
                    {run.candidates.map((candidate) => (
                      <EvolutionCandidateCard
                        connectedMini={connectedMini}
                        key={candidate.id}
                        candidate={candidate}
                        permission={permission}
                        busyAction={busyCandidate}
                        onApprove={(value) => void approve(value)}
                        onRollback={(value) => void rollback(value)}
                      />
                    ))}
                    {!run.candidates.length ? (
                      <div className="evolution-empty evolution-empty--compact">
                        Candidate overlay is being prepared.
                      </div>
                    ) : null}
                  </div>
                </section>
                );
              })}
            </div>
          )}
        </section>
      </div>
    </section>
  );
}
