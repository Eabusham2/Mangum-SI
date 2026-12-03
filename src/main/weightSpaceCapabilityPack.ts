import { createHash } from "node:crypto";
import { weightSpaceActionSchemas } from "../shared/weightSpace";
import type { DeclaredCapabilityPack } from "./learningCapabilityPack";

export type WeightLessonFormat = "ternary" | "mini" | "connected-mini";
export function weightLessonFormat(version?: number): WeightLessonFormat {
  return version === 9 ? "connected-mini" : version === 8 ? "mini" : "ternary";
}

/** Versioned declarations, not edits or evidence that any model improved. */
export function declaredWeightSpaceCapabilityPack(format: WeightLessonFormat = "ternary"): DeclaredCapabilityPack {
  const miniFactors = format !== "ternary";
  const schemas: DeclaredCapabilityPack["schemas"] = [{ id: "brain.weights", grant: "auto",
    actions: ["inspect", "propose", "assist", "unlearn", "unlearn-status", "unlearn-stop", "native-status", "native-stop"],
    // The older pack type infers only shorthand properties. This pack uses
    // closed nested JSON Schema; its declared records are schema-validated.
    actionInputSchemas: weightSpaceActionSchemas(miniFactors) as DeclaredCapabilityPack["schemas"][number]["actionInputSchemas"] }];
  const records: DeclaredCapabilityPack["records"] = [
    { utterance: "Inspect my native connections before deciding whether a direct weight edit is justified. Use only returned target identities and checksums. Inventory pages are not connection reads.", kind: "tool", toolId: "brain.weights", action: "inspect", arguments: { offset: 0, count: 128 } },
    { utterance: "Read an actual returned projection's first connection page. Use its real target in place of this illustrative placeholder. Retain its authentic inspectionReceipt; another page is needed for omitted values. A signed receipt can preserve unrelated learning while protecting the exact inspected contacts.", kind: "tool", toolId: "brain.weights", action: "inspect", arguments: { target: "inspected-projection", component: "weight", offset: 0, count: 128 } },
    { utterance: "Propose a direct logical connection edit as an isolated RSI candidate. These owner, target, checksum and receipt values are examples, not authority for a live edit. Copy actual inspection receipts and use the first receipt's observed checksum. The evaluator can preserve subsequent unrelated learning only if all edited contact pages remain unchanged. Never fabricate MACs. Preserve Basic plain ternary and each richer format's strength and resistance. A queued proposal is not an improvement or a promotion.", kind: "evolve", toolId: "brain.weights", action: "propose", arguments: { objective: "Correct a measured repetition defect without losing retained skills", weightPatch: {
      format: "omni-weight-patch", version: 1, brainId: "example-brain", baseParameterChecksum: "0".repeat(64),
      inspectionReceipts: [{ format: "omni-weight-inspection-receipt", version: 1, brainId: "example-brain", ownerEpoch: "actual-live-owner-epoch",
        baseParameterChecksum: "0".repeat(64), target: "inspected-projection", component: "weight", family: "basic-ternary",
        shape: [1, 1], offset: 0, count: 1, valuesSha256: "0".repeat(64), mac: "0".repeat(64) }],
      edits: [{ target: "inspected-projection", component: "weight", offset: 0, values: [{ sign: 0 }] }]
    } } },
    { utterance: "Ask my already configured local or API assistant to inspect a possible defect and propose one direct weight candidate. Authorized selected weights can be sent to that provider. This dedicated session does not give normal helper chat host authority, and it may finish without proposing an edit.", kind: "evolve", toolId: "brain.weights", action: "assist", arguments: { objective: "Investigate a measured repetition defect without losing retained skills", channel: "assistant" } },
    { utterance: "Check the actual weight-editing job returned by a previous proposal. Distinguish queued, evaluated and promoted; never infer improvement from a submitted patch.", kind: "tool", toolId: "brain.weights", action: "native-status", arguments: { jobId: "actual-returned-weight-job" } },
    { utterance: "Stop a weight-editing candidate job using its actual returned identity. Stopping future work does not claim to undo an already completed promotion; use the existing evolution rollback for that.", kind: "tool", toolId: "brain.weights", action: "native-stop", arguments: { jobId: "actual-returned-weight-job" } },
    { utterance: "Attempt to unlearn the topic explicitly selected by the user. First ask Clean chat too? and require an actual user answer, never a timeout assumption. After Yes, privately search actual chat passages, keep unrelated text, replace each removed block once with {cleaned by user request} plus native removed-token count, and collapse the suffix including the deletion request. Identified sources are excluded from automatic history/replay reuse; uncertain old sources are withheld, not silently purged. This same brain privately investigates its own native parameters, proposes evaluated edits, clears active context before a private topic-only recall check, and clears it again afterward. Failed recall is not proof no parameter trace exists. Original files/vaults/other brains/external backups are not silently deleted. The target here is only an example.", kind: "evolve", toolId: "brain.weights", action: "unlearn", arguments: { target: "the fictional sample identifier selected by the user" } },
    { utterance: "Check the actual unlearning job returned by the host. Complete means the recorded workflow finished; not_recalled_in_check is a limited self-report, not proof of erasure. Recalled and inconclusive checks must not be relabelled as nonexistent.", kind: "tool", toolId: "brain.weights", action: "unlearn-status", arguments: { jobId: "actual-returned-unlearning-job" } },
    { utterance: "Stop the current unlearning job with its actual identity. Stop does not undo an already promoted weight candidate or authorize deletion of original files. Context cleanup still follows the current owner and permission boundary.", kind: "tool", toolId: "brain.weights", action: "unlearn-stop", arguments: { jobId: "actual-returned-unlearning-job" } }
  ];
  if (miniFactors) {
    const target = format === "connected-mini" ? "mini.region.0.decoder.example" : "mini.decoder.example";
    // Mini's live editor consumes inspected LittleBit factors, not ternary contacts.
    for (const row of records) {
      if (row.action === "inspect" && row.arguments.target) {
        row.utterance = "Read the factor page for the Mini projection named by the inventory. Use the actual target and checksum; the name below is illustrative.";
        row.arguments = { target, component: "weight", offset: 0, count: 16 };
      } else if (row.action === "propose") {
        row.utterance = "Propose a Mini factor edit only after inspecting the selected projection. Use its returned target, owner, checksum, factor path, index and exact old coefficient. The sample values are not authority to edit a live brain; review the candidate result separately.";
        row.arguments = { objective: "Evaluate a correction to an inspected Mini projection", weightPatch: {
          format: "omni-mini-factor-patch", version: 1, brainId: "example-brain", baseParameterChecksum: "0".repeat(64), target,
          edits: [{ factorPath: 0, factor: "leftSign", factorIndex: 0, expectedValue: -1, value: 1 }]
        } };
      }
    }
  }
  const body = { format: "omni-declared-capability-pack", version: 1,
    id: miniFactors ? `${format}-factor-space-capabilities-1` : "omni-weight-space-capabilities-3", sourceKind: "project-authored-declared-examples",
    executedHostActions: false, preferenceLabels: false, rewardModel: false,
    license: "PolyForm-Noncommercial-1.0.0-or-commercial-license", provenanceUrl: "https://github.com/Eabusham2/Omni-AGI", schemas, records };
  const canonical = (value: unknown): unknown => Array.isArray(value) ? value.map(canonical) : value && typeof value === "object"
    ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, child]) => [key, canonical(child)])) : value;
  return { ...body, sha256: createHash("sha256").update(JSON.stringify(canonical(body))).digest("hex") };
}
