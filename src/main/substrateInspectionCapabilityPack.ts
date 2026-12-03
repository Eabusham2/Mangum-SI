import { declaredCatalogLessonPack } from "./catalogLessonPack";
import type { DeclaredCapabilityPack } from "./learningCapabilityPack";

export function declaredSubstrateInspectionCapabilityPack() {
  const row = (action: string, utterance: string, args: Record<string, unknown> = {}): DeclaredCapabilityPack["records"][number] =>
    ({ utterance, kind: "tool", toolId: "brain.substrate", action, arguments: args });
  const bundleId = "selected-bundle", jobId = "selected-transfer-job";
  return declaredCatalogLessonPack("committed-substrate-transfer-1", [
    row("inspect", "Show a page of this brain's committed assembly records. This is saved structure, not a live activity trace.", { entity: "assemblies", stateScope: "committed" }),
    row("export", "Export only the saved assembly I selected and its required linked rows. Use the actual assembly ID returned by inspection.", { selection: { assemblies: ["selected-assembly"] } }),
    row("register-bundle", "Register the sparse bundle attachment I selected for this task, using its actual attachment ID. Registration does not import it.", { attachmentId: "selected-attachment" }),
    row("read", "Read the beginning of the selected registered bundle without applying changes.", { bundleId, offset: 0, maxBytes: 1024 }),
    row("prepare-import", "Preview appending the selected bundle. Report conflicts before requesting approval to apply.", { bundleId, mode: "append" }),
    row("prepare-rollback", "Prepare an inverse preview for the selected completed sparse transfer. A preview alone does not undo anything.", { jobId }),
    row("apply", "Request application of my approved conflict-free plan using the real plan ID and review digest. If the plan or authority changed, do not apply it.", { planId: "reviewed-plan", reviewSha256: "a".repeat(64) }),
    row("status", "Check what actually happened to the selected transfer by its returned job ID.", { jobId }),
    row("list", "List sparse transfer jobs for this brain to find the relevant receipt."),
    row("cancel", "Cancel future work on the selected transfer job. Inspect its status before saying which changes occurred.", { jobId })
  ]);
}
