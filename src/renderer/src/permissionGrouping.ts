import type { ToolPermissionRecord } from "../../shared/types";

export interface PermissionDisplayGroup {
  id: string;
  label: string;
  scope?: string;
  permissions: ToolPermissionRecord[];
  level: ToolPermissionRecord["level"] | "mixed";
  grouped: boolean;
}
const RELATED_PERMISSIONS = [
  { id: "clock", label: "Clock", scope: "Time, stopwatch, alarms & event watches", tools: ["system.time", "studio.stopwatch", "studio.schedule"] },
  { id: "clipboard", label: "Clipboard", scope: "Private brain and computer clipboards", tools: ["studio.clipboard", "system.clipboard"] },
  { id: "web", label: "Web", scope: "Search and page/image reading", tools: ["web.search", "web.fetch"] },
  { id: "maps", label: "Maps", scope: "Map search and display", tools: ["maps.search", "maps.display"] }
] as const;

/** Presentation-only grouping. The existing policy reader canonicalizes exact IDs;
 * grouping never substitutes records, merges grants or writes permissions. */
export function groupToolPermissions(permissions: readonly ToolPermissionRecord[]): PermissionDisplayGroup[] {
  const groups: PermissionDisplayGroup[] = [], related = new Map<string, PermissionDisplayGroup>();
  for (const permission of permissions) {
    const definition = RELATED_PERMISSIONS.find(group => (group.tools as readonly string[]).includes(permission.toolId));
    if (!definition) {
      groups.push({ id: `tool:${permission.toolId}`, label: permission.label, permissions: [permission], level: permission.level, grouped: false });
      continue;
    }
    let group = related.get(definition.id);
    if (!group) {
      group = { id: definition.id, label: definition.label, scope: definition.scope, permissions: [], level: permission.level, grouped: false };
      related.set(definition.id, group); groups.push(group);
    }
    group.permissions.push(permission);
    if (permission.level !== group.permissions[0]?.level) group.level = "mixed";
    group.grouped = group.permissions.length > 1;
  }
  return groups;
}

const TOOL_LABELS: Readonly<Record<string, string>> = {
  "agent.fork": "Agents",
  "system.time": "Date & time",
  "studio.stopwatch": "Stopwatch & output speed",
  "studio.schedule": "Timers, alarms & event watches",
  "studio.clipboard": "This brain’s clipboard",
  "system.clipboard": "Computer clipboard"
};
export function permissionToolLabel(toolId: string, fallback: string): string { return TOOL_LABELS[toolId] ?? fallback; }
export function permissionGroupLevelLabel(level: PermissionDisplayGroup["level"]): string {
  return `${level[0]!.toUpperCase()}${level.slice(1)}`;
}
