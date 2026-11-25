import type { AgentForkLease } from "./agentForkService";
import type { NativeAgentMessageJob } from "../shared/nativeAgents";

/** Async task acceptance, not child completion. The ordinary ToolExecutor owns
 * the original invocation/effect receipt; the coordinator owns the queued task. */
export async function spawnNativeAgent(input: { parentId: string; objective: string; requestId: string },
  dependencies: {
    admit(parentId: string, bytes: number): Promise<void>;
    acquire(parentId: string, signal: AbortSignal): Promise<AgentForkLease>;
    fork(parentId: string, objective: string, signal: AbortSignal): Promise<{ id: string }>;
    queue(parentId: string, childId: string, input: { requestId: string; text: string }, current: () => Promise<void>): Promise<NativeAgentMessageJob>;
    wake(parentId: string): void;
    retain(lease: AgentForkLease): void;
  }, signal: AbortSignal, current: () => Promise<void>) {
  if (typeof input.requestId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(input.requestId)) throw new Error("A stable self-fork request identity is required.");
  if (typeof input.objective !== "string" || !input.objective.trim() || input.objective.includes("\0")) throw new Error("An exact self-fork objective is required.");
  await dependencies.admit(input.parentId, Buffer.byteLength(input.objective) * 8 + 4096);
  signal.throwIfAborted(); await current();
  const lease = await dependencies.acquire(input.parentId, signal);
  let child: { id: string } | undefined;
  let acceptedJob: NativeAgentMessageJob | undefined;
  try {
    signal.throwIfAborted(); await current();
    child = await dependencies.fork(input.parentId, input.objective, signal);
    // Even a simultaneous stop cannot leave a returned saved copy unbound.
    await lease.bindChild(child.id);
    signal.throwIfAborted(); await current();
    const job = await dependencies.queue(input.parentId, child.id, { requestId: input.requestId, text: input.objective }, current);
    acceptedJob = job;
    await lease.release({ closeChild: true });
    let dispatchDeferred = false;
    try { dependencies.wake(input.parentId); } catch { dispatchDeferred = true; }
    return { kind: "native", state: "queued", forkId: child.id, jobId: job.id, requestId: input.requestId,
      message: "Self-fork saved and task queued. Read its job, send messages, and request merge when ready.",
      ...(dispatchDeferred ? { detail: "Task acceptance is confirmed; periodic coordination will attempt dispatch." } : {}) };
  } catch (error) {
    try { await lease.release({ closeChild: Boolean(child) }); }
    catch { dependencies.retain(lease); return { kind: "native", state: "interrupted", forkId: child?.id, jobId: acceptedJob?.id, taskAccepted: Boolean(acceptedJob),
      requestId: input.requestId, message: acceptedJob ? "Task acceptance is confirmed. Fork cleanup is unconfirmed; its resource slot remains held. Inspect the saved job before retrying."
        : "Fork cleanup is unconfirmed; its resource slot remains held. Inspect it before retrying." }; }
    if (acceptedJob && child) return { kind: "native", state: "queued", forkId: child.id, jobId: acceptedJob.id, requestId: input.requestId,
      message: "Self-fork task acceptance is confirmed. Cleanup settled; periodic coordination will attempt dispatch." };
    if (child) return { kind: "native", state: "interrupted", forkId: child.id, requestId: input.requestId,
      message: "A self-fork was saved but task acceptance was not confirmed. Inspect its jobs before retrying; the copy was retained." };
    throw error;
  }
}
