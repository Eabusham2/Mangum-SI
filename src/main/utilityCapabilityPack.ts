import { createHash } from "node:crypto";
import { UTILITY_ACTION_INPUT_SCHEMAS } from "../shared/utility";
import type { DeclaredCapabilityPack } from "./learningCapabilityPack";

/** Generic declared actions, not executed receipts or a separate model. */
export function declaredUtilityCapabilityPack(): DeclaredCapabilityPack {
  const schemas: DeclaredCapabilityPack["schemas"] = Object.entries(UTILITY_ACTION_INPUT_SCHEMAS).map(([id, actionInputSchemas]) => ({
    id, actions: Object.keys(actionInputSchemas), grant: "ask", actionInputSchemas
  }));
  const records: DeclaredCapabilityPack["records"] = [
    { utterance: "Calculate this arithmetic expression using the offline calculator.", kind: "tool", toolId: "utility.calculate", action: "evaluate", arguments: { expression: "(12 + 3) * 4" } },
    { utterance: "Evaluate the square root and sine in radians, without executing code.", kind: "tool", toolId: "utility.calculate", action: "evaluate", arguments: { expression: "sqrt(81) + sin(pi / 2)" } },
    { utterance: "Discover the exact case-sensitive unit codes supported by the offline converter.", kind: "tool", toolId: "utility.convert", action: "list", arguments: {} },
    { utterance: "Which data-size units distinguish decimal bytes from binary bytes and bits?", kind: "tool", toolId: "utility.convert", action: "list", arguments: { category: "data" } },
    { utterance: "Convert this explicitly supplied distance from miles to kilometres.", kind: "tool", toolId: "utility.convert", action: "units", arguments: { value: 10, from: "mi", to: "km" } },
    { utterance: "Convert the supplied UTC instant to the named IANA time zone, retaining its actual offset.", kind: "tool", toolId: "utility.convert", action: "time", arguments: { instant: "2030-01-02T15:00:00Z", timeZone: "America/Chicago" } },
    { utterance: "Break this fixed duration into days, hours, minutes, seconds and milliseconds without guessing calendar month lengths.", kind: "tool", toolId: "utility.convert", action: "duration", arguments: { milliseconds: 90061001 } }
  ];
  const body = { format: "omni-declared-capability-pack", version: 1, id: "offline-everyday-utilities-1",
    sourceKind: "project-authored-declared-examples", executedHostActions: false, preferenceLabels: false, rewardModel: false,
    license: "PolyForm-Noncommercial-1.0.0-or-commercial-license", provenanceUrl: "https://github.com/Eabusham2/Omni-AGI", schemas, records };
  const canonical = (value: unknown): unknown => Array.isArray(value) ? value.map(canonical) : value && typeof value === "object"
    ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, child]) => [key, canonical(child)])) : value;
  return { ...body, sha256: createHash("sha256").update(JSON.stringify(canonical(body))).digest("hex") };
}
