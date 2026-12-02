import type { WorkingMemoryResourcePlan } from "../shared/types";
import type { SavedMiniConnectedRuntimePlan } from "./miniConnectedRuntimePlan";

/** Main's measured plan supplies authority; persisted percentages do not.
 * An opt-in maximum is still subject to the registry's current fair share.
 * It is not resident memory and does not change the selected neural shape. */
export function runtimeRamAdmission(plan: Pick<WorkingMemoryResourcePlan, "resources" | "context" | "deviceResources">) {
  const resources = plan.resources;
  const ram = plan.deviceResources?.budgets.find(budget => budget.kind === "ram" && budget.deviceId === "ram:system");
  const autoIncrease = ram?.enabled === true && ram.autoIncrease === true;
  const operationMinimum = resources.runtimeOverheadBytes + resources.minimumLayerResidencyBytes
    + plan.context.evidence.selectedContextResidentBytes;
  const minimumBytes = Math.max(operationMinimum,
    autoIncrease && resources.systemRamBaselineBudgetBytes !== undefined ? resources.systemRamBudgetBytes : 0);
  const maximumBytes = autoIncrease ? resources.safeRamPoolBytes : resources.systemRamBudgetBytes;
  const demandBytes = Math.max(minimumBytes, resources.fullFoundationRuntimeBytes
    + plan.context.evidence.selectedContextResidentBytes);
  if (![minimumBytes, maximumBytes, demandBytes].every(value => Number.isSafeInteger(value) && value >= 0)) {
    throw new Error("Runtime RAM admission requires exact measured byte counts.");
  }
  return {
    maximumBytes, minimumBytes, demandBytes, autoIncrease,
    // A manually selected starting percentage with auto-increase enabled is
    // not a manual reservation of the entire physical pool against peers.
    mode: autoIncrease ? "auto" as const : resources.systemRamMode
  };
}

export function connectedMiniRuntimeRamAdmission(plan: Pick<SavedMiniConnectedRuntimePlan, "rcc" | "ramPreference" | "requiredCurrentRamBytes">) {
  const { rcc, ramPreference } = plan;
  const generic = runtimeRamAdmission(rcc);
  const minimumBytes = Math.max(generic.minimumBytes, plan.requiredCurrentRamBytes,
    ramPreference && rcc.resources.systemRamBaselineBudgetBytes !== undefined ? rcc.resources.systemRamBudgetBytes : 0);
  return { maximumBytes: ramPreference ? rcc.resources.safeRamPoolBytes : generic.maximumBytes, minimumBytes,
    demandBytes: Math.max(generic.demandBytes, minimumBytes), mode: ramPreference ? "auto" as const : generic.mode,
    autoIncrease: ramPreference !== undefined };
}
