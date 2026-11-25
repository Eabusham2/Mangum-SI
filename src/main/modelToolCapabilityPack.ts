import { createHash } from "node:crypto";
import { MODEL_TOOL_ACTIONS, modelToolActionSchemas, modelToolDelegatedExample, modelToolJavascriptExample } from "../shared/modelToolAuthoring";
import type { DeclaredCapabilityPack } from "./learningCapabilityPack";
import { TOOL_ICON_NAMES } from "../shared/toolIcons";

/** Declared examples are ordinary learning material, never approvals or outcomes. */
export function declaredModelToolCapabilityPack(): DeclaredCapabilityPack {
  const schemas: DeclaredCapabilityPack["schemas"] = [{ id: "studio.tools", actions: [...MODEL_TOOL_ACTIONS], grant: "ask",
    // The legacy pack envelope is inferred from flat schemas; retain the full
    // nested schema here, as the other rich capability packs do.
    actionInputSchemas: modelToolActionSchemas() as unknown as DeclaredCapabilityPack["schemas"][number]["actionInputSchemas"] }];
  const records: DeclaredCapabilityPack["records"] = [
    { utterance: "Make a new typed JavaScript text-statistics tool, present its exact source for human approval, and do not claim it is installed, running or learned before a real receipt. Registration is not a call to its handler.",
      kind: "tool", toolId: "studio.tools", action: "create", arguments: { package: modelToolJavascriptExample() } },
    { utterance: "Create a named date-reader tool using the existing clock capability. Ask the user to approve this exact package; its outer tool and nested clock access remain separately permissioned.",
      kind: "tool", toolId: "studio.tools", action: "create", arguments: { package: modelToolDelegatedExample() } },
    { utterance: `Choose presentation icons while creating a tool: use {kind:"builtin",name} with one of these actual built-in names: ${TOOL_ICON_NAMES.join(", ")}. Or author {kind:"svg",paths:["M4 18V6M9 18V10M14 18V3M19 18V8"]} for a custom monochrome 24x24 vector. A tool and individual actions can choose different icons. Only bounded SVG path data is accepted, never markup, URLs, attributes or executable code. Icons grant no access; source review and ordinary permissions stay unchanged.`,
      kind: "tool", toolId: "studio.tools", action: "create", arguments: { package: modelToolJavascriptExample() } },
    { utterance: "Inspect my own installed model-authored package identities and current access without starting any code. Tool creation also supports the complete existing plugin SDK, including UI, training, native backend and trusted application features; privileged modules stay dormant until their explicit selections.",
      kind: "tool", toolId: "studio.tools", action: "list", arguments: {} },
    { utterance: "Request human review to reactivate my exact installed package after inspecting list. Replace both declared plugin ID and checksum placeholders with the actual host-assigned listed identity; never approve myself or silently restart privileged modules.",
      kind: "tool", toolId: "studio.tools", action: "activate", arguments: { pluginId: "model-text-stats", contentSha256: "a".repeat(64) } }
  ];
  const body = { format: "omni-declared-capability-pack", version: 1, id: "model-tool-maker-2",
    sourceKind: "project-authored-declared-examples", executedHostActions: false, preferenceLabels: false, rewardModel: false,
    license: "PolyForm-Noncommercial-1.0.0-or-commercial-license", provenanceUrl: "https://github.com/Eabusham2/Omni-AGI", schemas, records };
  const canonical = (value: unknown): unknown => Array.isArray(value) ? value.map(canonical) : value && typeof value === "object"
    ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, item]) => [key, canonical(item)])) : value;
  return { ...body, sha256: createHash("sha256").update(JSON.stringify(canonical(body))).digest("hex") };
}
