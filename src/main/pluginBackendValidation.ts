import { createHash } from "node:crypto";
import type { PluginBackendModuleDefinition, PluginBackendSelection } from "../shared/pluginBackend";
import { compileRuntimeActionInput, runtimeJson, runtimeKeys, runtimeObject } from "./pluginRuntimeValidation";

export const BACKEND_MODULE_MAX_BYTES = 2 * 1024 * 1024;
export const BACKEND_SETTINGS_MAX_BYTES = 256 * 1024;
const LOCAL_ID = /^[a-z][a-z0-9-]{0,63}$/;
const FORBIDDEN_KEYS = new Set(["__proto__", "prototype", "constructor"]);

function text(value: unknown, label: string, bytes: number): string {
  if (typeof value !== "string" || !value.trim() || value.includes("\0") || Buffer.byteLength(value) > bytes)
    throw new Error(`Invalid backend module ${label}.`);
  if (Buffer.from(value, "utf8").toString("utf8") !== value) throw new Error(`Backend module ${label} must be valid UTF-8 text.`);
  return value;
}
function localSchema(value: unknown): Record<string, unknown> {
  const schema = runtimeObject(value);
  if (schema.type !== "object") throw new Error("Backend settings need an object schema.");
  const visit = (item: unknown, depth = 0): void => {
    if (depth > 64) throw new Error("Backend settings schema is too deeply nested.");
    if (typeof item === "boolean") return;
    if (!item || typeof item !== "object" || Array.isArray(item)) throw new Error("Invalid nested backend settings schema.");
    const row = item as Record<string, unknown>;
    if (row.$async !== undefined || row.$id !== undefined || row.id !== undefined)
      throw new Error("Backend settings support synchronous local schemas only.");
    for (const [key, nested] of Object.entries(row)) {
      if (FORBIDDEN_KEYS.has(key) || key.includes("\0")) throw new Error("Unsafe backend settings schema key.");
      if ((key === "$ref" || key === "$dynamicRef" || key === "$recursiveRef") &&
          (typeof nested !== "string" || !nested.startsWith("#")))
        throw new Error("Backend settings schema references must be local.");
      if (["properties", "patternProperties", "$defs", "definitions", "dependentSchemas"].includes(key)) {
        for (const schema of Object.values(runtimeObject(nested))) visit(schema, depth + 1);
      } else if (["allOf", "anyOf", "oneOf", "prefixItems"].includes(key)) {
        if (!Array.isArray(nested)) throw new Error("Invalid backend schema composition.");
        nested.forEach(schema => visit(schema, depth + 1));
      } else if (["additionalProperties", "items", "contains", "not", "if", "then", "else", "propertyNames", "unevaluatedProperties", "unevaluatedItems", "contentSchema"].includes(key)) {
        if (key === "items" && Array.isArray(nested)) nested.forEach(schema => visit(schema, depth + 1));
        else visit(nested, depth + 1);
      }
    }
  };
  const encoded = runtimeJson(schema);
  if (Buffer.byteLength(encoded) > BACKEND_SETTINGS_MAX_BYTES) throw new Error("Backend settings schema is too large.");
  visit(schema);
  compileRuntimeActionInput(schema);
  return JSON.parse(encoded) as Record<string, unknown>;
}
export function backendModuleSourceSha256(source: string): string {
  return createHash("sha256").update(source, "utf8").digest("hex");
}
export function backendSettings(module: PluginBackendModuleDefinition, value: unknown): Record<string, unknown> {
  const object = runtimeObject(value), encoded = runtimeJson(object);
  if (Buffer.byteLength(encoded) > BACKEND_SETTINGS_MAX_BYTES) throw new Error("Backend settings exceed the transfer allowance.");
  const normalized = JSON.parse(encoded) as Record<string, unknown>;
  const validate = compileRuntimeActionInput(module.settingsSchema);
  if (!validate(normalized)) throw new Error(`Backend settings do not match the module's declared schema: ${validate.errors?.[0]?.message ?? "invalid settings"}.`);
  return normalized;
}
export function normalizePluginBackendModule(value: unknown): PluginBackendModuleDefinition {
  const row = runtimeObject(value);
  runtimeKeys(row, ["id", "title", "description", "language", "source", "settingsSchema", "defaults"]);
  if (typeof row.id !== "string" || !LOCAL_ID.test(row.id) || row.language !== "python")
    throw new Error("Backend modules require a local ID and the Python language.");
  const module: PluginBackendModuleDefinition = {
    id: row.id, title: text(row.title, "title", 1024), description: text(row.description, "description", 8192),
    language: "python", source: text(row.source, "source", BACKEND_MODULE_MAX_BYTES).replace(/\r\n?/g, "\n"),
    settingsSchema: localSchema(row.settingsSchema), defaults: {}
  };
  module.defaults = backendSettings(module, row.defaults);
  return module;
}
export function normalizeBackendSelections(modules: readonly PluginBackendModuleDefinition[], value: unknown): PluginBackendSelection[] {
  if (!Array.isArray(value) || value.length !== modules.length) throw new Error("Configure every declared backend module exactly once.");
  const found = new Map<string, PluginBackendSelection>();
  for (const item of value) {
    const row = runtimeObject(item); runtimeKeys(row, ["moduleId", "enabled", "values"]);
    const definition = modules.find(module => module.id === row.moduleId);
    if (!definition || found.has(definition.id) || typeof row.enabled !== "boolean") throw new Error("Unknown, duplicate, or invalid backend module selection.");
    found.set(definition.id, { moduleId: definition.id, enabled: row.enabled, values: backendSettings(definition, row.values) });
  }
  return modules.map(module => found.get(module.id)!);
}
