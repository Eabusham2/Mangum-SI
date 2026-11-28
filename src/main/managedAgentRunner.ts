import type { BrainService } from "./brainService";
import type { ChatActionController } from "./chatActionController";
import type { ToolExecutor, AgentChatRunnerContext, AgentChildRunResult } from "./toolExecutor";
import { InstanceContinuationDetachedError } from "./instanceContinuationDetached";
import { AgentChildOutput, AgentParentOutputPending } from "./agentOutputTransfer";

/** Uses the ordinary saved fork, lifecycle and permissioned action controller.
 * No prompt-wrapped foreign model or implicit grant. Only main composes this.
 */
export function managedAgentRunner(dependencies: {
  service: Pick<BrainService, "repository" | "updateConfig" | "loadInstance"> & Partial<Pick<BrainService, "withConnectedMiniAgentBestWork">>;
  actions: Pick<ChatActionController, "send" | "cancel">;
  tools: Pick<ToolExecutor, "cancel">;
  requireRunnable(brainId: string): void;
  /** Refresh the trusted fork's live plugin/MCP tools under the same family RCC. */
  prepareTools?(childId: string, parentId: string, signal: AbortSignal): Promise<void>;
}) {
  const { service, actions, tools } = dependencies;
  return async (brainId: string, objective: string, signal: AbortSignal, turnId: string,
    context?: AgentChatRunnerContext): Promise<AgentChildRunResult> => {
    if (!context || context.parentBrainId === brainId || context.rootBrainId === brainId) throw new Error("Agent execution requires its exact parent and root family.");
    if (context.output) {
      if (!(context.output instanceof AgentChildOutput)) throw new Error("Agent runner has no privately issued child output scope.");
      context.output.requireRunner(brainId, turnId);
    }
    signal.throwIfAborted(); dependencies.requireRunnable(brainId);
    let chatDispatched = false;
    let settleRunner: (() => void) | undefined;
    const cancel = (): void => { actions.cancel(brainId, turnId); tools.cancel(brainId, turnId); };
    signal.addEventListener("abort", cancel, { once: true });
    try {
      const child = await service.repository.get(brainId);
      if (child.config.idleCognition) throw new Error("A spawned agent must not start a separate idle-cognition owner.");
      const connectedMini = child.config.nativeArchitecture?.formatVersion === 9;
      if (connectedMini && !service.withConnectedMiniAgentBestWork) throw new Error("Connected Mini agent branches need their private Main request scope.");
      if (!connectedMini) await service.updateConfig(brainId, { ...child.config, bestWorkEnabled: context.bestWorkEnabled,
        bestWorkExplorationBranches: context.bestWorkExplorationBranches });
      signal.throwIfAborted(); dependencies.requireRunnable(brainId);
      const loaded = await service.loadInstance(brainId);
      signal.throwIfAborted(); dependencies.requireRunnable(brainId);
      if (loaded.brainId !== brainId || loaded.phase !== "loaded" || !loaded.learnedRuntimeResident)
        throw new Error(loaded.error?.message ?? "Agent runtime did not acknowledge its exact load.");
      if (context.output) {
        for (;;) {
          // Settle this same pre-issued immutable write/close ACK even if
          // Stop arrived while RAM review waited. prepareDispatch checks the
          // original NEW-dispatch authority only AFTER that copy is closed.
          try { await context.output.prepareDispatch(); break; }
          catch (error) {
            if (!(error instanceof AgentParentOutputPending) || error.scope !== context.output.scope) throw error;
            await context.output.scope.waitForRecovery(error);
          }
        }
      }
      signal.throwIfAborted(); dependencies.requireRunnable(brainId);
      // The journal can wait for RAM before dispatch. Once dispatch can
      // produce the child result, the parent may not seal a new carry.
      if (context.output?.scope.parentCheckpoint) settleRunner = context.output.beginRunner(brainId, turnId);
      await dependencies.prepareTools?.(brainId, context.parentBrainId, signal);
      signal.throwIfAborted(); dependencies.requireRunnable(brainId);
      chatDispatched = true;
      const send = () => actions.send(brainId, objective, signal, turnId);
      const result = connectedMini ? await service.withConnectedMiniAgentBestWork!(child, context.parentBrainId, turnId,
        context.bestWorkEnabled, context.bestWorkExplorationBranches, send) : await send();
      // Actual synchronous Core registration precedes runner return. A copy
      // failure retains this result; the caller must not repeat actions.send.
      return context.output ? context.output.retainResult(result) : result;
    } catch (error) {
      if (error instanceof InstanceContinuationDetachedError && error.brainId === brainId && error.turnId === turnId)
        return { state: "parked", forkId: brainId, turnId, reason: "Work is saved at its acknowledged pause boundary; it was not cancelled or replayed.",
          ...(error.frontier ? { checkpointId: error.frontier.checkpointId } : {}) };
      // Configuration/load may have awaited while the family was parked. Keep
      // that typed resource disposition; do not falsely cancel peer turns as
      // a generic load failure. Never mask an actual dispatched action failure.
      if (!chatDispatched && !signal.aborted) dependencies.requireRunnable(brainId);
      throw error;
    } finally {
      settleRunner?.();
      signal.removeEventListener("abort", cancel);
      // The tool awaits lease.release({closeChild:true}) after retaining this
      // actual result. A failed unload must not erase a completed child reply.
    }
  };
}
