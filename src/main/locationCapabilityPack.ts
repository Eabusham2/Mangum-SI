import { createHash } from "node:crypto";
import type { DeclaredCapabilityPack } from "./learningCapabilityPack";

/** Declared tool semantics, never private device coordinates or invented fixes. */
export function declaredLocationCapabilityPack(): DeclaredCapabilityPack {
  const body = {
    format: "omni-declared-capability-pack", version: 1, id: "permissioned-device-location-1",
    sourceKind: "project-authored-declared-examples", executedHostActions: false,
    preferenceLabels: false, rewardModel: false,
    license: "PolyForm-Noncommercial-1.0.0-or-commercial-license",
    provenanceUrl: "https://github.com/Eabusham2/Omni-AGI",
    schemas: [{ id: "system.location", actions: ["capabilities", "current"], grant: "ask",
      actionInputSchemas: {
        capabilities: { type: "object", properties: {}, required: [], additionalProperties: false },
        current: { type: "object", properties: {
          enableHighAccuracy: { type: "boolean" },
          timeoutMs: { type: "integer", minimum: 1, maximum: 60000 },
          maximumAgeMs: { type: "integer", minimum: 0, maximum: 86400000 }
        }, required: [], additionalProperties: false }
      } }],
    records: [
      { utterance: "Check which device location capability is available without reading my position.", kind: "tool", toolId: "system.location", action: "capabilities", arguments: {} },
      { utterance: "Use the permitted device location service to get my current coordinates and their accuracy.", kind: "tool", toolId: "system.location", action: "current", arguments: {} },
      { utterance: "Request one high-accuracy device location fix; do not guess from my profile or IP address.", kind: "tool", toolId: "system.location", action: "current", arguments: { enableHighAccuracy: true, timeoutMs: 30000, maximumAgeMs: 0 } }
    ]
  };
  const canonical = (value: unknown): unknown => Array.isArray(value) ? value.map(canonical) : value && typeof value === "object"
    ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, item]) => [key, canonical(item)])) : value;
  return { ...body, sha256: createHash("sha256").update(JSON.stringify(canonical(body))).digest("hex") };
}
