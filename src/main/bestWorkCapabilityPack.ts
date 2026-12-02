import { createHash } from "node:crypto";
import type { DeclaredCapabilityPack } from "./learningCapabilityPack";

const toolId = "cognition.best-work";
const description = "During Ponder, call Best Work to explore several private alternatives when useful. Starting and ending this control are learned through the built-in capability lessons. If you are told Best Work is disabled, continue pondering normally. Otherwise continue the work. Call Best Work again to end a manually started search. It also ends when you finish or exit Ponder. Only the selected work can propose an action for execution.";

/** Teach the native Ponder control; it is never registered as a host tool. */
export function declaredBestWorkCapabilityPack(): DeclaredCapabilityPack {
  const records: DeclaredCapabilityPack["records"] = [description,
    "While pondering an uncertain next step, start Best Work, then continue unless it reports being disabled.",
    "While pondering inside a manually started Best Work search, call Best Work again when the alternatives are sufficient, then continue normally."
  ].map(utterance => ({ utterance, kind: "ponder", toolId, action: "toggle", arguments: {} }));
  records.push({ utterance: "Best Work reported being disabled during Ponder. Continue pondering normally without calling Best Work again or asking a host tool to enable it.",
    kind: "ponder", toolId: null, action: null, arguments: {} });
  const body = { format: "omni-declared-capability-pack", version: 1, id: "native-ponder-best-work-control-2",
    sourceKind: "project-authored-declared-examples", executedHostActions: false, preferenceLabels: false, rewardModel: false,
    license: "PolyForm-Noncommercial-1.0.0-or-commercial-license", provenanceUrl: "https://github.com/Eabusham2/Omni-AGI",
    schemas: [{ id: toolId, actions: ["toggle"], grant: "ask", actionInputSchemas: {
      toggle: { type: "object", properties: {}, additionalProperties: false, required: [] }
    } }], records };
  const canonical = (value: unknown): unknown => Array.isArray(value) ? value.map(canonical) : value && typeof value === "object"
    ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, child]) => [key, canonical(child)])) : value;
  return { ...body, sha256: createHash("sha256").update(JSON.stringify(canonical(body))).digest("hex") };
}
