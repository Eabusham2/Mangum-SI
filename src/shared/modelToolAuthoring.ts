import type { OmniPluginPackage, PluginCapabilityDeclaration } from "./plugins";
import { toolIconSchema } from "./toolIcons";

export const MODEL_TOOL_ACTIONS = ["create", "activate", "list"] as const;
export type ModelToolAction = typeof MODEL_TOOL_ACTIONS[number];
export interface ModelToolCreateRequest { package: OmniPluginPackage }
export interface ModelToolActivateRequest { pluginId: string; contentSha256: string }
/** Main-owned exact-source review, not a model-authored approval or grant. */
export interface ModelToolReview {
  kind: "model-tool-addition" | "model-tool-activation";
  brainId: string;
  pluginId: string;
  contentSha256: string;
  name: string;
  package: OmniPluginPackage;
  tools: Array<{ id: string; label: string; actions: string[] }>;
  capabilities: PluginCapabilityDeclaration[];
  runtimeModules: Array<{ id: string; label: string; dynamicTools: boolean }>;
  privilegedModules?: Array<{ kind: "backend" | "application"; id: string; label: string }>;
  /** Approval can start sandbox code; the host does not automatically invoke handlers. */
  activationStartsCode: boolean;
}

/** Inert example source. Calling this function never installs or executes it. */
export function modelToolJavascriptExample(): OmniPluginPackage {
  return { format: "omni-plugin-package", formatVersion: 1, manifest: {
    id: "model-text-stats", version: "1.0.0", name: "Text statistics",
    description: "Count code points in supplied text using a new JavaScript tool.",
    author: "Brain-authored example", license: "MIT",
    documentation: "After human approval, the isolated module registers a typed text tool. Its handler runs only when called. It has no host capabilities.",
    capabilities: [], tools: [], panels: [], themes: [], trainingFormats: [],
    runtimeModules: [{ id: "text-tools", title: "Text tools", description: "Register the text statistics tool.",
      events: [], ui: { kinds: [], slots: [] }, dynamicTools: true,
      script: `const runtime = globalThis.omniRuntime;
runtime.onActivate(() => runtime.registerTool({
  id: "text-stats", title: "Text statistics", description: "Count supplied text code points.",
  icon: { kind: "builtin", name: "code" },
  actions: [{ id: "measure", description: "Count text without host access.",
    icon: { kind: "svg", paths: ["M4 18V6M9 18V10M14 18V3M19 18V8"] }, inputSchema: {
    type: "object", properties: { text: { type: "string" } }, required: ["text"], additionalProperties: false
  } }]
}, { measure: ({ text }) => ({ characters: Array.from(text).length }) }));` }]
  } };
}

export function modelToolDelegatedExample(): OmniPluginPackage {
  return { format: "omni-plugin-package", formatVersion: 1, manifest: {
    id: "model-date-reader", version: "1.0.0", name: "Date reader",
    description: "Read the host date through its existing permissioned clock capability.",
    author: "Brain-authored example", license: "MIT", documentation: "A named wrapper, not new host access. Both its own tool permission and system.time permission still apply.",
    capabilities: [{ toolId: "system.time", actions: ["now"], reason: "Read the actual host date and time." }],
    tools: [{ id: "date-reader", title: "Date reader", description: "Read the current host date and time.",
      icon: { kind: "builtin", name: "clock" },
      actions: [{ id: "now", description: "Read the host clock.", inputSchema: { type: "object", additionalProperties: false },
        icon: { kind: "builtin", name: "eye" },
        delegate: { toolId: "system.time", action: "now", arguments: { forward: [] } } }] }],
    panels: [], themes: [], trainingFormats: []
  } };
}

/** Full discovery shape; Main additionally canonicalizes and validates code,
 * capabilities, provenance and resource custody before creating a review. */
export function modelToolActionSchemas(): Record<ModelToolAction, Record<string, unknown>> {
  const text = { type: "string", minLength: 1, pattern: "\\S" };
  const localId = { type: "string", pattern: "^[a-z][a-z0-9-]{0,63}$" };
  const pluginId = { type: "string", pattern: "^[a-z0-9](?:[a-z0-9.-]{0,126}[a-z0-9])?$" };
  const hash = { type: "string", pattern: "^[a-f0-9]{64}$" };
  const object = (properties: Record<string, unknown>, required: string[]) => ({
    type: "object", additionalProperties: false, properties, required
  });
  const strings = { type: "array", uniqueItems: true, items: text };
  const capability = object({ toolId: text, actions: { ...strings, minItems: 1 }, reason: text }, ["toolId", "actions", "reason"]);
  const action = object({ id: text, title: text, description: text, icon: toolIconSchema(),
    inputSchema: { type: "object", description: "Local object-root JSON Schema for this action; no remote references or permission grants." },
    delegate: object({ toolId: text, action: text,
      arguments: object({ forward: { anyOf: [{ const: "all" }, strings] }, constants: { type: "object" } }, ["forward"])
    }, ["toolId", "action", "arguments"])
  }, ["id", "delegate"]);
  const tool = object({ id: localId, title: text, description: text, icon: toolIconSchema(),
    actions: { type: "array", minItems: 1, items: action } }, ["id", "title", "description", "actions"]);
  const runtime = object({ id: localId, title: text, description: text,
    script: { ...text, description: "Immutable sandbox JavaScript. Use globalThis.omniRuntime.onActivate/registerTool for typed local handlers, runtime.call only for declared current host capabilities. No Node or direct filesystem/network access." },
    events: strings, ui: object({ kinds: strings, slots: strings }, ["kinds", "slots"]), dynamicTools: { type: "boolean" }
  }, ["id", "title", "description", "script", "events", "ui", "dynamicTools"]);
  const moduleArray = (description: string) => ({ type: "array", description, items: { type: "object" } });
  const manifest = object({ id: pluginId, version: text, name: text, description: text, author: text, license: text,
    homepage: text, documentation: text, capabilities: { type: "array", items: capability },
    tools: { type: "array", items: tool }, runtimeModules: { type: "array", items: runtime },
    panels: moduleArray("Full SDK static panels: id, title, html and optional css."),
    interactivePanels: moduleArray("Full SDK interactive panels: id, title, html, optional css, script and exact tools/actions."),
    themes: moduleArray("Full SDK themes: id, title and tokens."),
    backendModules: moduleArray("Full native AI backend SDK modules; see trusted-backend-addons.md. Installation does not enable native code: existing explicit per-brain selection remains required."),
    applicationModules: moduleArray("Full trusted Main/Electron application SDK modules; see full-app-plugins.md. Installation leaves privileged modules dormant until their existing explicit selections."),
    trainingModules: moduleArray("Full SDK immutable WASM training parser modules."),
    trainingFormats: moduleArray("Full SDK declared, built-in, WASM or runtime training formats.")
  }, ["id", "version", "name", "description", "author", "license", "documentation", "capabilities", "tools", "panels", "themes", "trainingFormats"]);
  const packageSchema = object({ format: { const: "omni-plugin-package" }, formatVersion: { const: 1 }, manifest, parentSha256: hash },
    ["format", "formatVersion", "manifest"]);
  return {
    create: { ...object({ package: packageSchema }, ["package"]),
      description: "Create any package supported by the existing full plugin SDK: new JavaScript tools, delegated tools, UI, training, native backend or trusted application modules. Exact source needs explicit human review even under Auto/Full. Nothing is installed or run before approval. Reviewed sandbox activation may start registration code; privileged Main/native modules remain dormant until their existing explicit selections. Manual plugin import/pasting is unchanged.",
      examples: [{ package: modelToolJavascriptExample() }, { package: modelToolDelegatedExample() }] },
    activate: { ...object({ pluginId, contentSha256: hash }, ["pluginId", "contentSha256"]),
      description: "Request human review to reactivate one exact installed model-authored package for this brain. Cannot approve itself, replace source, start privileged dormant modules, or bypass Off/current nested permissions." },
    list: { ...object({}, []), description: "Inspect this brain's installed model-authored packages, immutable identities and current access before choosing activation. Listing does not install, approve or run code." }
  };
}
