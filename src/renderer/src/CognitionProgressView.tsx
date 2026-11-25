import React, { useState } from "react";
import type { BestWorkBranchProgress, CognitionProgress } from "../../shared/cognition";

const BRANCH_LABELS: Record<BestWorkBranchProgress["state"], string> = {
  queued: "Queued", running: "Working", ready: "Ready for selection", discarded: "Not selected",
  selected: "Selected", failed: "Failed"
};

function BestWorkBranchView({ branch, onSteer }: {
  branch: BestWorkBranchProgress;
  onSteer?: (branchIndex: number, text: string) => Promise<void>;
}) {
  const [direction, setDirection] = useState("");
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const branchName = branch.index === 0 ? "Branch 1 (ordinary)" : `Branch ${branch.index + 1}`;
  const canSteer = onSteer && (branch.state === "queued" || branch.state === "running" || branch.state === "ready");
  return <details className="best-work-branch">
    <summary>{branchName}<span>{BRANCH_LABELS[branch.state]}</span>
      {branch.passes !== undefined ? <span>{branch.passes.toLocaleString()} Ponder {branch.passes === 1 ? "pass" : "passes"}</span> :
        branch.tokens !== undefined ? <span>{branch.tokens.toLocaleString()} tokens</span> : null}</summary>
    {branch.previewTruncated ? <small>Showing the latest part of this draft.</small> : null}
    {branch.text ? <pre className="best-work-branch__text">{branch.text}</pre> :
      <p>{branch.passes !== undefined ? "This branch is thinking without drafting text." : "No draft text yet."}</p>}
    {canSteer ? <form className="best-work-branch__steer" onSubmit={async event => {
      event.preventDefault();
      if (busy || !direction.trim()) return;
      setBusy(true); setNotice("");
      try {
        await onSteer(branch.index, direction.trim());
        setDirection(""); setNotice("Direction sent to this branch.");
      } catch (error) {
        setNotice(error instanceof Error ? error.message : "This branch is no longer accepting directions.");
      } finally { setBusy(false); }
    }}>
      <textarea aria-label={`Direction for ${branchName}`} placeholder="Steer only this branch…"
        value={direction} onChange={event => setDirection(event.target.value)} maxLength={4_096} disabled={busy} rows={2} />
      <button type="submit" className="button button--ghost" disabled={busy || !direction.trim()}>Steer branch</button>
    </form> : null}
    {notice ? <p role="status">{notice}</p> : null}
  </details>;
}

export function BestWorkProgressView({ progress, onSteer }: {
  progress: CognitionProgress;
  onSteer?: (branchIndex: number, text: string) => Promise<void>;
}) {
  const state = progress.active ? "In progress" : progress.stopReason === "resource-pressure" ? "Paused for resources" :
    progress.stopReason === "suspended" ? "Paused" : progress.stopReason === "steered" ? "Steered" :
    progress.stopReason === "failed" ? "Failed" : progress.stopReason === "cancelled" || progress.stopReason === "interrupted" ? "Stopped" : "Finished";
  const count = progress.completedBranches !== undefined && progress.admittedBranches !== undefined
    ? ` ${progress.completedBranches.toLocaleString()}/${progress.admittedBranches.toLocaleString()}` : "";
  const rate = progress.tokensPerSecond ?? (progress.totalCandidateTokens !== undefined && progress.elapsedMs &&
    progress.elapsedMs > 0 ? 1000 * progress.totalCandidateTokens / progress.elapsedMs : undefined);
  return <details className="cognition-progress best-work-progress">
    <summary><strong>Best Work{count}</strong><span>{state}</span>
      {rate !== undefined ? <span title="Tokens per second across all candidate branches">{rate.toLocaleString(undefined, { maximumFractionDigits: 1 })} tok/s</span> : null}</summary>
    {progress.totalCandidateTokens !== undefined ? <p className="best-work-progress__usage">{progress.totalCandidateTokens.toLocaleString()} candidate tokens</p> : null}
    {progress.selectedBranch !== undefined && !progress.active ? <p className="best-work-progress__usage">Selected branch {progress.selectedBranch + 1}</p> : null}
    {progress.branches?.length ? <div className="best-work-progress__branches" aria-label="Best Work candidate branches" aria-live="off">
      {progress.branches.map(branch => <BestWorkBranchView key={branch.index} branch={branch} onSteer={progress.active ? onSteer : undefined} />)}
    </div> : null}
  </details>;
}

export function CognitionProgressView({ progress }: { progress: CognitionProgress }) {
  const label = progress.phase === "ponder" ? "Ponder" : "Best Work";
  const state = progress.active ? "In progress" : progress.stopReason === "resource-pressure" ? "Paused for resources" :
    progress.stopReason === "steered" ? "Steered" : progress.stopReason === "cancelled" ? "Stopped" : "Finished";
  return <details className="cognition-progress">
    <summary>{label}<span>{state}</span></summary>
    <dl>
      {progress.passes !== undefined ? <div><dt>Recurrent passes</dt><dd>{progress.passes.toLocaleString()}</dd></div> : null}
      {progress.completedBranches !== undefined && progress.admittedBranches !== undefined ?
        <div><dt>Branches finished</dt><dd>{progress.completedBranches.toLocaleString()} of {progress.admittedBranches.toLocaleString()}</dd></div> : null}
      {progress.elapsedMs !== undefined ? <div><dt>Measured elapsed</dt><dd>{(progress.elapsedMs / 1000).toFixed(1)}s</dd></div> : null}
      {progress.delta !== undefined ? <div><dt>State change</dt><dd>{progress.delta.toPrecision(3)}</dd></div> : null}
      {progress.selectedAction ? <div><dt>Selected activity</dt><dd>{progress.selectedAction}</dd></div> : null}
      {progress.concurrency ? <div><dt>Execution</dt><dd>{progress.concurrency === "cooperative-interleaved"
        ? "Interleaved on this brain" : progress.concurrency.replaceAll("-", " ")}</dd></div> : null}
      {!progress.active && progress.stopReason ? <div><dt>End reason</dt><dd>{progress.stopReason.replaceAll("-", " ")}</dd></div> : null}
    </dl>
  </details>;
}
