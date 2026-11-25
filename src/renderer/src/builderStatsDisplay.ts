import type { ArchitectureChoice, WorkingMemoryResourcePlan } from "../../shared/types";
import { builderPlanMatchesArchitecture } from "./builderArchitecture";

/** At most one metadata-only display plan per architecture. These references
 * are not current-request, model-fit, descriptor or allocation authority. */
export type BuilderStatsHistory = Partial<Record<ArchitectureChoice, WorkingMemoryResourcePlan>>;

function matches(choice: ArchitectureChoice, plan: WorkingMemoryResourcePlan | null | undefined): plan is WorkingMemoryResourcePlan {
  return Boolean(plan && builderPlanMatchesArchitecture(choice, plan.nativeArchitecture?.formatVersion));
}

export function rememberBuilderStats(history: BuilderStatsHistory, choice: ArchitectureChoice,
  plan: WorkingMemoryResourcePlan | null): BuilderStatsHistory {
  if (!matches(choice, plan) || history[choice] === plan) return history;
  return { ...history, [choice]: plan };
}

/** Use only for the top statistics, never Create/Next, settings or submission.
 * A pending/error request may keep the same architecture's last measured
 * numbers visible, clearly marked previous, while its real plan stays null. */
export function builderStatsDisplay(choice: ArchitectureChoice, currentPlan: WorkingMemoryResourcePlan | null,
  history: BuilderStatsHistory): { plan: WorkingMemoryResourcePlan | null; previous: boolean } {
  if (matches(choice, currentPlan)) return { plan: currentPlan, previous: false };
  const previous = history[choice];
  return matches(choice, previous) ? { plan: previous, previous: true } : { plan: null, previous: false };
}
