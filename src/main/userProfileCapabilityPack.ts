import { createHash } from "node:crypto";
import { USER_PROFILE_TOOL_ID } from "../shared/userProfile";
import type { DeclaredCapabilityPack } from "./learningCapabilityPack";

/** Generic declared routes only. The user's saved profile is never curriculum. */
export function declaredUserProfileCapabilityPack(): DeclaredCapabilityPack {
  const body = {
    format: "omni-declared-capability-pack", version: 1, id: "explicit-user-profile-read-2",
    sourceKind: "project-authored-declared-examples", executedHostActions: false,
    preferenceLabels: false, rewardModel: false,
    license: "PolyForm-Noncommercial-1.0.0-or-commercial-license",
    provenanceUrl: "https://github.com/Eabusham2/Omni-AGI",
    schemas: [{ id: USER_PROFILE_TOOL_ID, actions: ["get"], grant: "ask",
      actionInputSchemas: { get: { type: "object", properties: {}, required: [], additionalProperties: false } } }],
    records: [
      "Check the optional About you information I explicitly saved.",
      "What name did I ask you to call me in my saved profile?",
      "Look up my saved preferred handle without guessing it from another account.",
      "Check whether I entered a birthday in About you; leave it unknown if absent.",
      "Read the gender I explicitly entered, if any; do not infer it.",
      "Read the optional notes or memory export I explicitly pasted into About you; do not infer anything that is absent.",
      "Inspect the personal file and folder descriptions I explicitly saved. Names and sizes are metadata, not proof that you read or learned their contents."
    ].map(utterance => ({ utterance, kind: "tool", toolId: USER_PROFILE_TOOL_ID, action: "get", arguments: {} }))
  };
  const canonical = (value: unknown): unknown => Array.isArray(value) ? value.map(canonical) : value && typeof value === "object"
    ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, item]) => [key, canonical(item)])) : value;
  return { ...body, sha256: createHash("sha256").update(JSON.stringify(canonical(body))).digest("hex") };
}
