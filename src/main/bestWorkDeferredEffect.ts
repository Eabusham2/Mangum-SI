import type { StructuredAction } from "../shared/types";
import { bestWorkDeferredAgentProtocol } from "./bestWorkDeferredProtocol";

const nativeId = /^[a-f0-9]{32}$/;
export function isBestWorkDeferredAgent(action: StructuredAction): action is StructuredAction & {
  toolId: "agent.fork"; action: "spawn" | "start";
} {
  return action.source === "brain" && action.bestWorkDeferredResult === true && action.bestWorkInlineResult !== true &&
    bestWorkDeferredAgentProtocol(action) !== undefined;
}

/** Stable tool operands shared by dispatch, terminal retention, and recovery. */
export function bestWorkDeferredAgentArguments(action: StructuredAction): Record<string, unknown> {
  if (!isBestWorkDeferredAgent(action)) throw new Error("Not an exact selected native self-fork.");
  const args = { ...action.arguments };
  for (const field of ["assemblyIds", "assemblyIdPage", "assemblyIdView", "sourceTurnId", "organic"]) delete args[field];
  return args;
}

export type BestWorkDeferredEffect = Readonly<{
  brainId: string; turnId: string; actionId: string; checkpointId: string; inheritedExecutionId?: string;
}>;
const currentEffects = new WeakMap<BestWorkDeferredEffect, { requireCurrent(): void; dispatched: boolean }>();
const dispatchedEffects = new WeakSet<BestWorkDeferredEffect>();

/** Issue only from an exact native suspension, after releasing the brain writer. */
export function issueBestWorkDeferredEffect(value: BestWorkDeferredEffect, requireCurrent: () => void): BestWorkDeferredEffect {
  if (!nativeId.test(value.actionId) || !nativeId.test(value.checkpointId)) throw new Error("Invalid native selected action frontier.");
  if (value.inheritedExecutionId !== undefined && !/^[a-f0-9]{64}$/.test(value.inheritedExecutionId))
    throw new Error("Invalid inherited Best Work action frontier.");
  const effect = Object.freeze({ ...value });
  currentEffects.set(effect, { requireCurrent, dispatched: false });
  return effect;
}

export function requireBestWorkDeferredEffect(effect: BestWorkDeferredEffect, claim = false): void {
  const current = currentEffects.get(effect);
  if (!current || claim && current.dispatched) throw new Error("Best Work action handoff is stale or already dispatched.");
  current.requireCurrent();
  if (claim) {
    current.dispatched = true;
    dispatchedEffects.add(effect);
  }
}

export function requireBestWorkDeferredDispatch(effect: BestWorkDeferredEffect): void {
  // Retaining a genuinely finished result is not permission to run it again.
  // A Stop or host detach can retire dispatch before the terminal receipt arrives.
  if (!dispatchedEffects.has(effect)) throw new Error("The selected Best Work action has not dispatched.");
}

export function retireBestWorkDeferredEffect(effect: BestWorkDeferredEffect): void { currentEffects.delete(effect); }
