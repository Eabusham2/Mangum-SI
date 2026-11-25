import type { PluginApplicationModuleDefinition, PluginApplicationSelection } from "../shared/pluginApplication";
import { normalizeBackendSelections, normalizePluginBackendModule } from "./pluginBackendValidation";
import { runtimeKeys, runtimeObject } from "./pluginRuntimeValidation";

/** Share the existing local JSON Schema/default validation, not Python execution. */
export function normalizePluginApplicationModule(value: unknown): PluginApplicationModuleDefinition {
  const row = runtimeObject(value);
  runtimeKeys(row, ["id", "title", "description", "language", "source", "settingsSchema", "defaults"]);
  if (row.language !== "javascript") throw new Error("Application modules require JavaScript.");
  const normalized = normalizePluginBackendModule({ ...row, language: "python",
    settingsSchema: row.settingsSchema ?? { type: "object", additionalProperties: true }, defaults: row.defaults ?? {} });
  return { ...normalized, language: "javascript" };
}

export function normalizeApplicationSelections(modules: readonly PluginApplicationModuleDefinition[], value: unknown): PluginApplicationSelection[] {
  return normalizeBackendSelections(modules.map(module => ({ ...module, language: "python" as const,
    settingsSchema: module.settingsSchema ?? { type: "object", additionalProperties: true }, defaults: module.defaults ?? {} })), value);
}
