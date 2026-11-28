/** Saved Mini startup DATA proof. This does not issue readiness or run training. */
import { createHash } from "node:crypto";
import { canonicalNativeJsonMember, omitNativeJsonObjectMember } from "./nativeJsonValues";
import type { SavedMiniRuntimeShape } from "./savedRuntimeShape";
import type { BrainDocument } from "../shared/types";

type Row = Record<string, unknown>;
const fail = (): never => { throw new Error("Mini archive startup receipt does not bind its actual immutable native birth checkpoint."); };
const row = (value: unknown): Row => value && typeof value === "object" && !Array.isArray(value) ? value as Row : fail();
const sha = (value: unknown): value is string => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
const count = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
const digest = (value: string | Buffer) => createHash("sha256").update(value).digest("hex");
// Exact immutable curriculum identities from engine/omni_core/ground_up.py.
const CURRICULA = new Map([
  ["4ac61ceb3f207e41e8858b964473052b87c85376627fa5d3880f9ee2481e13a3", [3, "d77c78a9ee47793ad8e5443791f98b76b6ade8742c4f2501d9a2fe50c1c886bc"] as const],
  ["0bca477744d4e56b93a12dcf5ccd84ec11d83004b1ecf9899e6718df4488bfda", [4, "ee29f9de10b7f6a1231d6d07b7f2a438821c50620a72974b1489221f04912104"] as const],
  ["1580d5513347e2f91ee289e0888d00513e58b19babeaa47681c5de8ea19f0b53", [5, "a34b1c39da6661ab313dbb0d3379b23ba91209f8e8cc8194ff21688698fec3a3"] as const]
]);
const MANIFEST_DYNAMIC = ["sha256", "contentSha256", "originKind", "trainedAt", "randomInitialization", "architectureScale",
  "toolCurriculum", "actionTraining", "modalityTraining", "transientStateReset", "publicCapabilityReadiness", "trainingReceipt",
  "externalWeightFiles", "pretrainedTextCortex", "baseFrozen"];
const RECEIPT_DYNAMIC = ["contentSha256", "contractSha256", "curriculumId", "curriculumSha256", "recordsVisited", "recordGroupsVisited",
  "completeCoverage", "nativeCoreParameterTensors", "changedNativeCoreParameterTensors", "changedNativeCoreTensorNames",
  "parameterChecksumBefore", "parameterChecksumAfter", "parametersChanged", "modalityParameterChecksumBefore", "modalityParameterChecksumAfter",
  "modalityParametersChanged", "imaginationSelectorChecksumBefore", "imaginationSelectorChecksumAfter", "imaginationSelectorParametersChanged",
  "substrateBefore", "substrateAfter", "substrateChanged"];

function without(wire: string, names: readonly string[]): string {
  for (const name of names) wire = omitNativeJsonObjectMember(wire, name);
  return wire; // Member omission preserves the canonical Python numeric lexemes.
}

function startupReceipt(root: Row, raw: string, proof: SavedMiniRuntimeShape, origin: boolean) {
  const manifest = row(root.ground_up_training_manifest), metadata = row(root.config), receipt = row(manifest.trainingReceipt);
  const calibration = row(manifest.publicCapabilityReadiness), initial = row(manifest.randomInitialization), scale = row(manifest.architectureScale);
  const contract = row(manifest.trainingReceiptContract), { shape, hardwareTier, sizing } = proof.descriptor;
  const selected = typeof manifest.sha256 === "string" ? CURRICULA.get(manifest.sha256) : undefined;
  if (!selected) return fail();
  const [revision, receiptContract] = selected;
  const encoded = canonicalNativeJsonMember(raw, "ground_up_training_manifest"), receiptWire = canonicalNativeJsonMember(encoded, "trainingReceipt");
  if (manifest.formatVersion !== 3 || manifest.originKind !== "ground-up" || manifest.id !== `omni-local-capability-curriculum-${revision}` ||
      manifest.sha256 !== digest(without(encoded, MANIFEST_DYNAMIC)) || manifest.contentSha256 !== digest(without(encoded, ["contentSha256"])) ||
      contract.sha256 !== receiptContract || digest(without(receiptWire, RECEIPT_DYNAMIC)) !== receiptContract || receipt.contractSha256 !== receiptContract ||
      receipt.curriculumSha256 !== manifest.sha256 || receipt.curriculumId !== manifest.id ||
      receipt.contentSha256 !== digest(without(receiptWire, ["contentSha256"])) || receipt.completeCoverage !== true ||
      receipt.recordsVisited !== receipt.recordsExpected || receipt.recordsVisited !== manifest.sourceRecords ||
      canonicalNativeJsonMember(receiptWire, "recordGroupsVisited") !== canonicalNativeJsonMember(receiptWire, "recordGroupsExpected")) return fail();
  const changed = receipt.changedNativeCoreTensorNames;
  if (!Array.isArray(changed) || !changed.length || changed.some(name => typeof name !== "string" || name.startsWith("modalities.")) ||
      new Set(changed).size !== changed.length || receipt.changedNativeCoreParameterTensors !== changed.length ||
      !count(receipt.nativeCoreParameterTensors) || receipt.nativeCoreParameterTensors < changed.length ||
      !sha(receipt.parameterChecksumBefore) || !sha(receipt.parameterChecksumAfter) || receipt.parameterChecksumBefore === receipt.parameterChecksumAfter ||
      receipt.parametersChanged !== true || receipt.substrateChanged !== true ||
      receipt.modalityParametersChanged !== false || !sha(receipt.modalityParameterChecksumBefore) || receipt.modalityParameterChecksumBefore !== receipt.modalityParameterChecksumAfter ||
      receipt.imaginationSelectorParametersChanged !== false || !sha(receipt.imaginationSelectorChecksumBefore) ||
      receipt.imaginationSelectorChecksumBefore !== receipt.imaginationSelectorChecksumAfter) return fail();
  const before = row(receipt.substrateBefore), after = row(receipt.substrateAfter), metrics = ["neurons", "assemblies", "synapses"];
  if (Object.keys(before).length !== metrics.length || Object.keys(after).length !== metrics.length ||
      metrics.some(name => !count(before[name]) || !count(after[name]) || Number(after[name]) < Number(before[name])) ||
      !metrics.some(name => Number(after[name]) > Number(before[name]))) return fail();
  if (initial.algorithm !== "mini-littlebit-dual-svid-f16-v1" || initial.seed !== proof.descriptor.constructorPlan.nonModuleLearnedMemory.seed ||
      initial.exactParameterCount !== sizing.logicalWeightCount || initial.parameterChecksum !== receipt.parameterChecksumBefore ||
      scale.nativeArchitectureSha256 !== proof.descriptor.sha256 || scale.hardwareTier !== hardwareTier || scale.dimensions !== shape.dModel ||
      scale.layers !== shape.layers || scale.feedForward !== shape.feedForward || scale.vsaDimensions !== shape.vsaDimensions ||
      scale.routerNeurons !== shape.routerNeurons || scale.denseParameterCount !== sizing.logicalWeightCount ||
      scale.growthCardinalityLimit !== null || scale.growthBoundary !== "live-resource-watermark" ||
      typeof scale.diskStateOffload !== "boolean" || origin && scale.diskStateOffload !== metadata.disk_state_offload ||
      manifest.baseFrozen !== false || manifest.pretrainedTextCortex !== null || !Array.isArray(manifest.externalWeightFiles) || manifest.externalWeightFiles.length ||
      calibration.phase !== "initial-neural-tool-curriculum" || calibration.curriculumVersion !== revision ||
      calibration.toolTrajectoriesTrained !== manifest.toolTrajectories || calibration.negativeExamplesTrained !== manifest.negativeToolExamples ||
      ["capabilityOutcomeVerified", "readinessProbeExecuted", "readinessProbesAreOptimizerInputs", "systemPrompt", "toolDescriptionProse", "rewardModel", "rlhf"]
        .some(key => calibration[key] !== false)) return fail();
  return { checksum: receipt.contentSha256, parameterAfter: receipt.parameterChecksumAfter };
}

export function miniArchiveClaimsBuiltOrigin(origin: BrainDocument): boolean {
  return origin.provenance?.originKind === "ground-up" || origin.readiness.recovery?.foundation.origin === "ground-up";
}

/** Bind the built-in after-training checksum to the actual independent native
 * origin; a later valid current generation cannot be substituted as birth. */
export function assertMiniArchiveBirth(currentRaw: Buffer, originRaw: Buffer,
  current: SavedMiniRuntimeShape, origin: SavedMiniRuntimeShape, required: boolean): void {
  const currentWire = currentRaw.toString("utf8"), originWire = originRaw.toString("utf8");
  const currentRoot = row(JSON.parse(currentWire)), originRoot = row(JSON.parse(originWire));
  if (!required && currentRoot.ground_up_training_manifest == null && originRoot.ground_up_training_manifest == null) return;
  if (digest(currentRaw) !== current.metadataSha256 || digest(originRaw) !== origin.metadataSha256 ||
      current.descriptor.sha256 !== origin.descriptor.sha256 || origin.currentContextTokens !== origin.descriptor.shape.maxSequenceLength) fail();
  const currentReceipt = startupReceipt(currentRoot, currentWire, current, false), originReceipt = startupReceipt(originRoot, originWire, origin, true);
  if (currentReceipt.checksum !== originReceipt.checksum || originReceipt.parameterAfter !== origin.parameterChecksum) fail();
}
