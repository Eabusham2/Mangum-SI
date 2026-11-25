import type { WorkingMemoryResourcePlan } from "../shared/types";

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
