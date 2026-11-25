import type { OmniPluginPackage } from "../../shared/plugins";
import type { PluginBackendModuleDefinition, PluginBackendSelection } from "../../shared/pluginBackend";

export const PLUGIN_BACKEND_STARTERS = [
  { id: "custom", title: "Custom backend", description: "Editable native Python with direct access to the AI worker and current brain." },
  { id: "branch", title: "Branch settings example", description: "A tick and branch count for the existing same-brain search scheduler." },
  { id: "learning", title: "Learning pause example", description: "A scoped guard for selected learning entrypoints, not a universal no-write guarantee." },
  { id: "recall", title: "Recall experiment", description: "Temporarily suppress one recall path without deleting learned data." }
] as const;
export type PluginBackendStarter = typeof PLUGIN_BACKEND_STARTERS[number]["id"];

export function backendJsonObject(text: string, label = "Settings"): Record<string, unknown> {
  const value: unknown = JSON.parse(text);
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error(`${label} must be a JSON object.`);
  return value as Record<string, unknown>;
}

/** A renderer shape guard only; the host validates IDs, schema and immutable package content. */
export function checkBackendDraftModules(value: unknown): void {
  if (value === undefined) return;
  if (!Array.isArray(value) || value.some(module => !module || typeof module !== "object" || Array.isArray(module) ||
      ["id", "title", "description", "source"].some(key => typeof module[key] !== "string") || module.language !== "python" ||
      !module.settingsSchema || typeof module.settingsSchema !== "object" || Array.isArray(module.settingsSchema) ||
      !module.defaults || typeof module.defaults !== "object" || Array.isArray(module.defaults))) {
    throw new Error("Backend modules need named Python source, a settings schema object and a defaults object.");
  }
}

function starter(kind: PluginBackendStarter, id: string): PluginBackendModuleDefinition {
  const common = { id, language: "python" as const };
  if (kind === "branch") return { ...common, title: "My branch settings", description: "Tune the existing same-brain Best Work search for each request; edit Python for your own algorithm.",
    settingsSchema: { type: "object", properties: {
      search: { type: "boolean", title: "Use branch search" },
      branches: { type: "integer", title: "Exploration branches", minimum: 1, maximum: 16 }
    }, required: ["search", "branches"], additionalProperties: false }, defaults: { search: true, branches: 4 },
    source: `# This changes the existing scheduler; it does not implement a new one.
# Replace or wrap real methods below to build your own branch algorithm.
def on_brain(ctx, brain):
    ctx.patch(brain.config, "best_work_enabled", ctx.settings["search"])
    ctx.patch(brain.config, "best_work_exploration_branches", ctx.settings["branches"])
` };
  if (kind === "learning") return { ...common, title: "Selected learning pause", description: "An editable scoped guard for named learning methods. Other update paths require their own hooks.",
    settingsSchema: { type: "object", properties: { pause: { type: "boolean", title: "Pause selected learning entrypoints" } },
      required: ["pause"], additionalProperties: false }, defaults: { pause: false },
    source: `# This guards these named entrypoints only, not every possible neural write.
# An attempted guarded operation fails explicitly rather than reporting learning.
def on_brain(ctx, brain):
    if not ctx.settings["pause"]:
        return
    def guard(original):
        def blocked(*args, **kwargs):
            raise RuntimeError("Learning paused by this trusted backend add-on")
        return blocked
    for name in ("learn_experience", "_learn_experience_impl", "consolidate_pending_chat_learning", "train"):
        ctx.wrap(brain, name, guard)
` };
  if (kind === "recall") return { ...common, title: "Temporary recall experiment", description: "A dementia-like recall-path experiment, not a medical simulation; no learned data is deleted.",
    settingsSchema: { type: "object", properties: { suppressRecall: { type: "boolean", title: "Suppress this memory-recall path" } },
      required: ["suppressRecall"], additionalProperties: false }, defaults: { suppressRecall: false },
    source: `# Only this recall path is suppressed; learned model knowledge can remain.
# The wrapper returns the cue with no recalled assemblies, without deletion.
def on_brain(ctx, brain):
    if not ctx.settings["suppressRecall"]:
        return
    def transient_recall(original):
        def recall(cue, *args, **kwargs):
            return cue, []
        return recall
    ctx.wrap(brain.memory, "recall_vector", transient_recall)
` };
  return { ...common, title: "My backend module", description: "Describe the worker, model or training behavior this native module changes.",
    settingsSchema: { type: "object", properties: { customMode: { type: "boolean", title: "My custom mode" } }, additionalProperties: false },
    defaults: { customMode: false },
    source: `# Trusted Python: full app-level OS access, not a sandbox.
# These hooks are optional. Saving/importing this source does not run it.
def activate(ctx):
    # ctx.worker and ctx.worker_globals are the actual native worker.
    # Return an optional cleanup callable for request teardown.
    pass

def on_brain(ctx, brain):
    # This is the actual current brain, including brain.model and brain.memory.
    # Use ctx.patch(target, name, value) or ctx.wrap(target, name, factory)
    # for changes whose references should restore after the request.
    pass

def around_request(ctx, call_next):
    # ctx.method, ctx.params and ctx.settings are available here.
    # Replace this with your own inference/training behavior if desired.
    return call_next()
` };
}

export function addPluginBackendStarter(packageValue: OmniPluginPackage, kind: PluginBackendStarter): { packageValue: OmniPluginPackage; moduleId: string } {
  const modules = packageValue.manifest.backendModules ?? [], used = new Set(modules.map(module => module.id));
  let id: string = `backend-${kind}`;
  for (let count = 2; used.has(id); count++) id = `backend-${kind}-${count}`;
  return { moduleId: id, packageValue: { ...packageValue, manifest: { ...packageValue.manifest,
    backendModules: [...modules, starter(kind, id)] } } };
}

export function replacePluginBackendModule(packageValue: OmniPluginPackage, moduleId: string, next: PluginBackendModuleDefinition): OmniPluginPackage {
  const modules = packageValue.manifest.backendModules;
  if (!modules?.some(module => module.id === moduleId)) throw new Error("The selected backend module changed.");
  if (modules.some(module => module.id === next.id && module.id !== moduleId)) throw new Error("That backend module ID already exists.");
  checkBackendDraftModules([next]);
  return { ...packageValue, manifest: { ...packageValue.manifest,
    backendModules: modules.map(module => module.id === moduleId ? next : module) } };
}

export function removePluginBackendModule(packageValue: OmniPluginPackage, moduleId: string): OmniPluginPackage {
  return { ...packageValue, manifest: { ...packageValue.manifest,
    backendModules: packageValue.manifest.backendModules?.filter(module => module.id !== moduleId) } };
}

export function backendDraftSelections(modules: readonly { id: string; defaults?: Record<string, unknown> }[], saved: readonly PluginBackendSelection[] = []): PluginBackendSelection[] {
  return modules.map(module => {
    const existing = saved.find(value => value.moduleId === module.id);
    return { moduleId: module.id, enabled: existing?.enabled === true,
      values: structuredClone(existing?.values ?? module.defaults ?? {}) };
  });
}

export function backendSchemaProperties(module: { settingsSchema?: Record<string, unknown> }): Array<[string, Record<string, unknown>]> {
  const properties = module.settingsSchema?.properties;
  if (!properties || typeof properties !== "object" || Array.isArray(properties)) return [];
  return Object.entries(properties).flatMap(([key, schema]) => schema && typeof schema === "object" && !Array.isArray(schema)
    ? [[key, schema as Record<string, unknown>]] : []);
}
