import type { ToolPermissionRecord } from "../shared/types";
import type { ToolDescriptionPage } from "../shared/toolDescriptions";
import { ELEVATION_PERMISSION_ID } from "../shared/elevation";
import { normalizeToolIcon, type ToolIcon } from "../shared/toolIcons";

/** Invalid optional presentation data cannot create or disable a tool action. */
export function registeredToolIcon(value: unknown): ToolIcon | undefined {
  if (value === undefined) return undefined;
  try { return normalizeToolIcon(value); } catch { return undefined; }
}

export function registeredActionIcons(actions: readonly string[], value: unknown): Record<string, ToolIcon> | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const rows: Array<[string, ToolIcon]> = [];
  for (const action of actions) if (Object.hasOwn(value, action)) {
    const icon = registeredToolIcon((value as Record<string, unknown>)[action]);
    if (icon) rows.push([action, icon]);
  }
  return rows.length ? Object.fromEntries(rows) : undefined;
}

/** Labels remain plain text. Bound display metadata without changing schemas. */
export function safeToolActionTitle(value: unknown): string | undefined {
  if (typeof value !== "string") return undefined;
  const text = value.replace(/[\u0000-\u001f\u007f-\u009f\u202a-\u202e\u2066-\u2069]/g, " ")
    .replace(/\s+/gu, " ").trim();
  if (!text) return undefined;
  const points = Array.from(text);
  return points.length > 160 ? `${points.slice(0, 159).join("").trimEnd()}…` : text;
}

export function registeredActionTitles(actions: readonly string[], value: unknown): Record<string, string> | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const rows: Array<[string, string]> = [];
  for (const action of actions) if (Object.hasOwn(value, action)) {
    const title = safeToolActionTitle((value as Record<string, unknown>)[action]);
    if (title) rows.push([action, title]);
  }
  return rows.length ? Object.fromEntries(rows) : undefined;
}

export function describeRegisteredTools(brainId: string, permissions: readonly ToolPermissionRecord[],
  builtins: Readonly<Record<string, readonly string[]>>,
  schemas: ReadonlyMap<string, Record<string, Record<string, unknown>>>,
  external: ReadonlyMap<string, { actions: readonly string[]; actionTitles?: Record<string, string>; icon?: ToolIcon; actionIcons?: Record<string, ToolIcon>; inputSchema?: Record<string, unknown>; actionInputSchemas?: Record<string, Record<string, unknown>> }>): ToolDescriptionPage {
  return { brainId, tools: permissions.map(permission => {
    const declared = builtins[permission.toolId], extension = external.get(permission.toolId);
    const actions = [...(declared ?? extension?.actions ?? [])];
    const actionSchemas = schemas.get(permission.toolId) ?? extension?.actionInputSchemas;
    const explicit = declared ? undefined : registeredActionTitles(actions, extension?.actionTitles);
    const icon = declared ? undefined : registeredToolIcon(extension?.icon);
    const actionIcons = declared ? undefined : registeredActionIcons(actions, extension?.actionIcons);
    const titles = Object.fromEntries(actions.flatMap(action => {
      const title = (explicit && Object.hasOwn(explicit, action) ? explicit[action] : undefined)
        ?? safeToolActionTitle(actionSchemas && Object.hasOwn(actionSchemas, action) ? actionSchemas[action]?.title : undefined)
        ?? (extension && actions.length === 1 ? safeToolActionTitle(extension.inputSchema?.title) : undefined)
        ?? (extension && actions.length === 1 && action === "call" ? safeToolActionTitle(permission.label) : undefined);
      return title ? [[action, title]] : [];
    }));
    return { id: permission.toolId, label: permission.label,
      actions,
      ...(Object.keys(titles).length ? { actionTitles: titles } : {}),
      ...(icon ? { icon } : {}), ...(actionIcons ? { actionIcons } : {}),
      source: declared || permission.toolId === ELEVATION_PERMISSION_ID ? "builtin" : extension ? "external" : "unregistered",
      ...(schemas.has(permission.toolId) ? { actionInputSchemas: structuredClone(schemas.get(permission.toolId)!) }
        : extension?.actionInputSchemas ? { actionInputSchemas: structuredClone(extension.actionInputSchemas) } : {}),
      ...(extension?.inputSchema ? { inputSchema: structuredClone(extension.inputSchema) } : {}) };
  }) };
}
