import { createHash } from "node:crypto";
import { STUDIO_CONFIGURE_TOOL_ID, studioSettingsActionSchemas } from "../shared/studioSettings";
import type { DeclaredCapabilityPack } from "./learningCapabilityPack";

/** Plain declared lessons; no setting, permission, code or connection is changed. */
export function declaredStudioSettingsCapabilityPack(): DeclaredCapabilityPack {
  const records: DeclaredCapabilityPack["records"] = [
    { utterance: "Discover the app settings I can change using my Omni interface settings permission. Do not assume access from the old read-only access inspector.",
      kind: "tool", toolId: STUDIO_CONFIGURE_TOOL_ID, action: "catalog", arguments: {} },
    { utterance: "Inspect the current interface preferences before changing a theme, layout, arrangement, notifications or saved appearance profiles.",
      kind: "tool", toolId: STUDIO_CONFIGURE_TOOL_ID, action: "inspect", arguments: { operation: "interface.get" } },
    { utterance: "Discover exact typed change fields for interface settings. Use the returned current revision; never overwrite a newer human edit.",
      kind: "tool", toolId: STUDIO_CONFIGURE_TOOL_ID, action: "catalog", arguments: { prefix: "interface.", includeSchemas: true } },
    { utterance: "Change the palette using the actual inspected revision. Replace this example revision before dispatch. Other interface preferences stay unchanged.",
      kind: "tool", toolId: STUDIO_CONFIGURE_TOOL_ID, action: "change", arguments: { operation: "interface.update", arguments: { expectedRevision: 1, patch: { appearance: { palette: "graphite" } } } } },
    { utterance: "Open Connected apps for me so I can finish signing in. Do not start sign-in or touch credentials yourself.",
      kind: "tool", toolId: STUDIO_CONFIGURE_TOOL_ID, action: "change", arguments: { operation: "interface.open", arguments: { destination: "connected-apps" } } },
    { utterance: "Show me a short notice inside Omni. Do not send another chat message.",
      kind: "tool", toolId: STUDIO_CONFIGURE_TOOL_ID, action: "change", arguments: { operation: "interface.notify", arguments: { text: "Review the connection in Connected apps." } } },
    { utterance: "Inspect installed plugin settings and discover supported version, source and per-brain module controls. A catalog listing is not activation or approval.",
      kind: "tool", toolId: STUDIO_CONFIGURE_TOOL_ID, action: "catalog", arguments: { prefix: "plugins.", includeSchemas: true } },
    { utterance: "Before changing this brain's runtime or RCC settings, inspect its actual saved configuration. Queue changes at a safe boundary; queued is not applied. Preserve the current architecture and all existing resource and access gates.",
      kind: "tool", toolId: STUDIO_CONFIGURE_TOOL_ID, action: "inspect", arguments: { operation: "brain.inspect" } },
    { utterance: "Check an earlier queued settings operation after the earlier reply has finished. Native inspection and native module changes can wait behind my own turn: finish that turn instead of polling it forever. Queued is not applied, and a saved paused continuation is not discarded to make a setting fit.",
      kind: "tool", toolId: STUDIO_CONFIGURE_TOOL_ID, action: "inspect", arguments: { operation: "brain.operation-status", arguments: { operationId: "actual-host-returned-operation" } } }
  ];
  const body = { format: "omni-declared-capability-pack", version: 1, id: "permissioned-app-settings-1",
    sourceKind: "project-authored-declared-examples", executedHostActions: false, preferenceLabels: false, rewardModel: false,
    license: "PolyForm-Noncommercial-1.0.0-or-commercial-license", provenanceUrl: "https://github.com/Eabusham2/Omni-AGI",
    schemas: [{ id: STUDIO_CONFIGURE_TOOL_ID, actions: Object.keys(studioSettingsActionSchemas()), grant: "ask",
      actionInputSchemas: studioSettingsActionSchemas() }], records };
  const canonical = (value: unknown): unknown => Array.isArray(value) ? value.map(canonical) : value && typeof value === "object"
    ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, item]) => [key, canonical(item)])) : value;
  return { ...body, sha256: createHash("sha256").update(JSON.stringify(canonical(body))).digest("hex") } as unknown as DeclaredCapabilityPack;
}
