import { createHash } from "node:crypto";
import { chatWorkspaceToolSchemas } from "../shared/chatWorkspaceControls";
import type { DeclaredCapabilityPack } from "./learningCapabilityPack";

/** Declared interface examples, not claims that any settings or merge ran. */
export function declaredWorkspaceControlCapabilityPack(): DeclaredCapabilityPack {
  const hash = "a".repeat(64);
  const records: DeclaredCapabilityPack["records"] = [
    { utterance: "Inspect my current RAM and context settings before changing them.", kind: "tool", toolId: "studio.resources", action: "inspect", arguments: {} },
    { utterance: "Review setting this instance to manual 60 percent RAM without changing its context.", kind: "tool", toolId: "studio.resources", action: "review", arguments: { expectedConfigSha256: hash, patch: { systemRamMode: "manual", systemRamSharePercent: 60 } } },
    { utterance: "Review an exact 8192-token context; do not crop the existing occupied context.", kind: "tool", toolId: "studio.resources", action: "review", arguments: { expectedConfigSha256: hash, patch: { workingMemoryMode: "manual", contextWindowTokens: 8192 } } },
    { utterance: "Apply the RAM/context change I requested using its exact current review; queued is not applied.", kind: "tool", toolId: "studio.resources", action: "apply", arguments: { reviewId: "host-returned-review", expectedConfigSha256: hash } },
    { utterance: "Check whether that queued settings change was actually saved.", kind: "tool", toolId: "studio.resources", action: "status", arguments: { operationId: "host-returned-operation" } },
    { utterance: "Cancel my queued settings change without undoing already saved settings.", kind: "tool", toolId: "studio.resources", action: "cancel", arguments: { operationId: "host-returned-operation" } },
    { utterance: "Inspect the identities available for my requested whole-brain merge.", kind: "tool", toolId: "studio.merge", action: "parents", arguments: {} },
    { utterance: "Prepare the two selected complete brains for my settings and access confirmation; do not claim they are merged.", kind: "tool", toolId: "studio.merge", action: "prepare", arguments: { name: "Merged instance", parents: [
      { brainId: "first-inspected-parent", identitySha256: hash, configSha256: hash },
      { brainId: "second-inspected-parent", identitySha256: hash, configSha256: hash }
    ] } },
    { utterance: "Check the actual operation after I confirm the whole-brain merge in the existing panel.", kind: "tool", toolId: "studio.merge", action: "status", arguments: { reviewId: "host-returned-review" } }
  ];
  const schemas = Object.entries(chatWorkspaceToolSchemas()).map(([id, actionInputSchemas]) => ({
    id, actions: Object.keys(actionInputSchemas), grant: "ask", actionInputSchemas
  // The common pack type predates nested object/array JSON schemas. Keep the
  // exact closed schemas, as the existing Adobe capability pack also does.
  })) as unknown as DeclaredCapabilityPack["schemas"];
  const body = { format: "omni-declared-capability-pack", version: 1, id: "chat-ram-context-whole-merge-1",
    sourceKind: "project-authored-declared-examples", executedHostActions: false, preferenceLabels: false, rewardModel: false,
    license: "PolyForm-Noncommercial-1.0.0-or-commercial-license", provenanceUrl: "https://github.com/Eabusham2/Omni-AGI", schemas, records };
  const canonical = (value: unknown): unknown => Array.isArray(value) ? value.map(canonical) : value && typeof value === "object"
    ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, entry]) => [key, canonical(entry)])) : value;
  return { ...body, sha256: createHash("sha256").update(JSON.stringify(canonical(body))).digest("hex") };
}
