import type { InstanceLifecycleState } from "../../shared/instanceLifecycle";

export type BrainImportReplacementTarget = { id: string; name: string };

export interface BrainImportReplacementOptions<T extends BrainImportReplacementTarget> {
  target?: BrainImportReplacementTarget;
  activeBrainId?: string;
  lifecycle?: (brainId: string) => Promise<InstanceLifecycleState>;
  /** Opens the existing deletion confirmations; never a silent delete. */
  onReplaceImported?: (document: T, target: BrainImportReplacementTarget) => void | Promise<void>;
}

export async function importBrainWithOptionalReplacement<T extends BrainImportReplacementTarget>(
  runImport: () => Promise<T | null | void>,
  options: BrainImportReplacementOptions<T> = {}
): Promise<{ document: T | null; warning?: string }> {
  const { target, lifecycle, onReplaceImported, activeBrainId } = options;
  const requireIdleTarget = async (): Promise<void> => {
    if (!target || !lifecycle) throw new Error("Replacement requires lifecycle checks and the existing deletion confirmation flow.");
    if (target.id === activeBrainId) throw new Error("Close the active AI before selecting it for replacement.");
    const state = await lifecycle(target.id);
    if (state.brainId !== target.id || state.phase !== "unloaded" || state.learnedRuntimeResident || state.resume ||
        state.explicitResumeRequired || state.pausedJobIds.length || state.waitingFor || state.error ||
        state.inheritedExecutions?.pending || state.inheritedExecutions?.rootMutationHeld || state.inheritedExecutions?.activeExecutionId) {
      throw new Error("The replacement target must be unloaded and idle, with no saved turn or pending work. Close it and finish or stop its saved work first.");
    }
  };
  if (target) {
    if (!onReplaceImported) throw new Error("Replacement requires lifecycle checks and the existing deletion confirmation flow.");
    await requireIdleTarget();
  }

  // Native import owns archive validation, publication and cancellation. It must
  // finish into a fresh identity before an existing identity can be selected for
  // the ordinary exact-name deletion confirmations. This helper cannot delete.
  const document = await runImport() ?? null;
  if (!document || !target) return { document };
  if (document.id === target.id) {
    return { document, warning: "Replacement was not offered because the import did not return a new identity." };
  }
  try {
    await requireIdleTarget();
    await onReplaceImported!(document, target);
    return { document };
  } catch (failure) {
    const detail = failure instanceof Error ? failure.message : String(failure);
    return { document, warning: `${document.name} was imported and kept. ${target.name} was left unchanged. Replacement was not offered: ${detail}` };
  }
}
