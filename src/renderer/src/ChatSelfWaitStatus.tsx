import { useEffect, useState } from "react";
import type { ClockSelfWaitSummary, ClockWorkspaceApi } from "../../shared/clock";
import type { ActionEvent, ChatStreamEvent } from "../../shared/types";

/** A late tool can save a wait after normal EOS; its genuine saved execution,
 * not synthetic native-stop metadata, explains the quiet empty history row. */
export function completedSelfWaitTurn(event: ActionEvent): string | undefined {
  if (event.state !== "complete" || event.execution?.state !== "complete" || event.action.kind !== "tool" || event.action.toolId !== "studio.schedule"
      || event.execution.toolId !== event.action.toolId || event.execution.action !== event.action.action
      || !["wait", "watch", "watch-update"].includes(event.action.action ?? "") || !event.chatTurnId) return undefined;
  const output = event.execution.output;
  if (!output || typeof output !== "object" || Array.isArray(output)) return undefined;
  const receipt = output as { format?: unknown; selfWait?: { brainId?: unknown; id?: unknown } };
  return receipt.format === "omni-self-wait" && receipt.selfWait?.brainId === event.brainId
    && typeof receipt.selfWait.id === "string" && /^[a-f0-9]{64}$/.test(receipt.selfWait.id) ? event.chatTurnId : undefined;
}

/** A Main-authored scheduled start may open a live display lane. An ID prefix
 * or a tool's prose alone cannot adopt an unknown/internal generation. */
export function isVisibleScheduledWake(event: ChatStreamEvent, brainId: string, activeTurnId: string | null): boolean {
  if (event.brainId !== brainId || activeTurnId || event.type !== "chat-state" || event.state !== "started") return false;
  const wake = event.scheduledWake;
  return !!wake && typeof wake.scheduleId === "string" && /^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/.test(wake.scheduleId)
    && /^[a-f0-9]{64}$/.test(wake.occurrenceId) && event.turnId === `scheduled-${wake.occurrenceId}`
    && (wake.selfWaitId === undefined || /^[a-f0-9]{64}$/.test(wake.selfWaitId));
}

interface WaitSample { brainId: string; wait?: ClockSelfWaitSummary; sampledAt: number; error?: string }

/** One existing clock subscription; seconds are local monotonic display math. */
export function useChatSelfWait(brainId: string, api: Pick<ClockWorkspaceApi, "snapshot" | "onEvent"> | undefined) {
  const [sample, setSample] = useState<WaitSample>({ brainId, sampledAt: 0 });
  const [refresh, setRefresh] = useState(0);
  useEffect(() => {
    let active = true, revision = 0;
    setSample({ brainId, sampledAt: performance.now() });
    if (!api) return;
    const read = () => {
      const current = ++revision;
      void api.snapshot(brainId).then(snapshot => {
        if (!active || current !== revision || snapshot.brainId !== brainId) return;
        setSample({ brainId, wait: snapshot.selfWait, sampledAt: performance.now() });
      }).catch(() => { if (active && current === revision) setSample(previous => ({ ...previous, brainId, error: "Waiting status unavailable" })); });
    };
    const unsubscribe = api.onEvent(event => { if (event.brainId === brainId) read(); });
    const visible = () => { if (document.visibilityState === "visible") read(); };
    document.addEventListener("visibilitychange", visible); read();
    return () => { active = false; unsubscribe(); document.removeEventListener("visibilitychange", visible); };
  }, [brainId, api, refresh]);
  return { ...(sample.brainId === brainId ? sample : { brainId, sampledAt: 0 }), retry: () => setRefresh(value => value + 1) };
}

export function selfWaitDuration(milliseconds: number): string {
  const seconds = Math.max(0, Math.ceil(milliseconds / 1000));
  const days = Math.floor(seconds / 86400), hours = Math.floor(seconds % 86400 / 3600);
  const minutes = Math.floor(seconds % 3600 / 60), tail = seconds % 60;
  return [days ? `${days}d` : "", hours ? `${hours}h` : "", minutes ? `${minutes}m` : "", `${tail}s`].filter(Boolean).join(" ");
}

export function selfWaitLabel(wait: ClockSelfWaitSummary, elapsedMs: number): string | undefined {
  if (wait.state === "continuing") return undefined;
  if (wait.state === "blocked") {
    if (wait.detail) return wait.detail;
    const reason = { load: "waiting for Load", busy: "waiting for current work", permission: "waiting for access",
      shutdown: "waiting for the app", "retained-turn": "waiting for the saved response", review: "review needed" };
    return `Ready to come back · ${wait.waitingFor ? reason[wait.waitingFor] : wait.detail || "waiting for resources"}`;
  }
  if (wait.kind === "trigger" && wait.state === "waiting") return `Triggering itself when ${wait.statusText ?? "the saved condition is met"}`;
  const remaining = Math.max(0, (wait.remainingMs ?? 0) - Math.max(0, elapsedMs));
  if (wait.state === "ready" || remaining === 0) return "Coming back when the saved wakeup is ready…";
  return `Coming back in ${selfWaitDuration(remaining)}`;
}

export function ChatSelfWaitStatus({ wait, sampledAt, error, onRetry }: {
  wait?: ClockSelfWaitSummary; sampledAt: number; error?: string; onRetry(): void;
}) {
  const [now, setNow] = useState(() => performance.now());
  useEffect(() => {
    setNow(performance.now());
    if (!wait || wait.kind !== "timer" || wait.state !== "waiting") return;
    const timer = setInterval(() => setNow(performance.now()), 250);
    return () => clearInterval(timer);
  }, [wait?.id, wait?.kind, wait?.state, sampledAt]);
  if (!wait) return null;
  const label = error ?? selfWaitLabel(wait, now - sampledAt);
  if (!label) return null;
  return <div className="chat-tool-status" role="status" aria-live="off" aria-label="Saved wakeup">
      <p style={{ maxHeight: "6em", overflow: "auto" }}>{label}</p>{error ? <button type="button" onClick={onRetry}>Refresh</button> : null}
  </div>;
}
