import { UTILITY_LIMITS, UTILITY_UNITS } from "../shared/utility";

function record(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

const fields = (value: Record<string, unknown>, names: string): boolean => Object.keys(value).sort().join(",") === names;

/** Keep this positive allowlist at both the display and actual dispatch boundary. */
export function companionOfflinePluginDelegate(toolId: string, action: string, args: unknown): boolean {
  if (!record(args)) return false;
  if (toolId === "utility.calculate" && action === "evaluate") {
    return fields(args, "expression") && typeof args.expression === "string" && args.expression.trim().length > 0 &&
      args.expression.length <= UTILITY_LIMITS.expressionCharacters;
  }
  return toolId === "utility.convert" && action === "units" && fields(args, "from,to,value") &&
    typeof args.value === "number" && Number.isFinite(args.value) &&
    UTILITY_UNITS.some(unit => unit.code === args.from) && UTILITY_UNITS.some(unit => unit.code === args.to);
}

/** Projects only the existing Main-issued review for a declarative offline delegate.
 * Never project a plugin package/source, connection, admin, or publishing review. */
export function companionOfflinePluginReview(output: unknown, toolId: string, action: string) {
  if (!record(output) || !fields(output, "contentSha256,kind,outer,permissionSources,pluginId,pluginName,resolved") ||
      output.kind !== "plugin-nested-operation" || typeof output.pluginId !== "string" ||
      !/^[a-z0-9][a-z0-9.-]{0,127}$/.test(output.pluginId) || !toolId.startsWith(`plugin.${output.pluginId}.`) ||
      typeof output.pluginName !== "string" || !output.pluginName.trim() || output.pluginName.length > 256 ||
      /[\r\n\u0000-\u001f\u007f\u202a-\u202e\u2066-\u2069]/u.test(output.pluginName) ||
      typeof output.contentSha256 !== "string" || !/^[a-f0-9]{64}$/.test(output.contentSha256) ||
      !record(output.outer) || !fields(output.outer, "action,toolId") ||
      output.outer.toolId !== toolId || output.outer.action !== action ||
      !record(output.resolved) || !fields(output.resolved, "action,arguments,toolId") ||
      typeof output.resolved.toolId !== "string" || typeof output.resolved.action !== "string" ||
      !companionOfflinePluginDelegate(output.resolved.toolId, output.resolved.action, output.resolved.arguments) ||
      !Array.isArray(output.permissionSources) || output.permissionSources.length !== 2) return undefined;
  const [outer, nested] = output.permissionSources;
  const source = (value: unknown, id: string, inherited: boolean) => record(value) && fields(value, "inherited,level,toolId") &&
    value.toolId === id && value.inherited === inherited && (value.level === "ask" || value.level === "auto" || value.level === "full");
  if (!source(outer, toolId, false) || !source(nested, output.resolved.toolId, true)) return undefined;
  return { plugin: { id: output.pluginId, name: output.pluginName, contentSha256: output.contentSha256 },
    resolved: { toolId: output.resolved.toolId, action: output.resolved.action, arguments: output.resolved.arguments },
    permissionSources: [outer, nested] };
}
