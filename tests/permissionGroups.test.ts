import { describe, expect, it } from "vitest";
import catalog from "../tools/catalog.json";
import type { ToolPermissionRecord } from "../src/shared/types";
import { groupToolPermissions, permissionGroupLevelLabel, permissionToolLabel } from "../src/renderer/src/permissionGrouping";

const permission = (toolId: string, level: ToolPermissionRecord["level"]): ToolPermissionRecord => ({
  toolId, level, label: toolId, revision: 3, updatedAt: "2030-01-02T03:04:05Z"
});
describe("permission grouping is presentation, not authority", () => {
  it("uses the real scheduler permission for timers, alarms, self-waits and watches", () => {
    const scheduler = catalog.tools.find(tool => tool.id === "studio.schedule")!;
    expect(Object.keys(scheduler.actions)).toEqual(expect.arrayContaining(["create", "wait", "watch", "signal"]));
    const rows = [permission("system.time", "ask"), permission("studio.stopwatch", "auto"), permission("studio.schedule", "off")];
    const grouped = groupToolPermissions(rows);
    expect(grouped).toHaveLength(1);
    expect(grouped[0]).toMatchObject({ id: "clock", label: "Clock", grouped: true, level: "mixed" });
    expect(grouped[0]?.scope).toContain("event watches");
    expect(grouped[0]?.permissions).toEqual(rows);
    expect(permissionToolLabel("studio.schedule", "Old label")).toBe("Timers, alarms & event watches");
  });

  it.each(["off", "ask", "auto", "full"] as const)("reports a uniform %s without merging or writing its records", level => {
    const rows = [permission("system.time", level), permission("studio.schedule", level)];
    Object.freeze(rows); for (const row of rows) Object.freeze(row);
    const group = groupToolPermissions(rows)[0]!;
    expect(group.level).toBe(level);
    expect(group.permissions[0]).toBe(rows[0]); expect(group.permissions[1]).toBe(rows[1]);
    expect(permissionGroupLevelLabel(group.level)).toBe(`${level[0]!.toUpperCase()}${level.slice(1)}`);
  });

  it("keeps private and computer clipboard grants distinct and labels Mixed compactly", () => {
    const rows = [permission("studio.clipboard", "auto"), permission("system.clipboard", "off")];
    const group = groupToolPermissions(rows)[0]!;
    expect(group.label).toBe("Clipboard"); expect(permissionGroupLevelLabel(group.level)).toBe("Mixed");
    expect(group.permissions.map(row => [row.toolId, row.level])).toEqual([["studio.clipboard", "auto"], ["system.clipboard", "off"]]);
    expect(permissionToolLabel("studio.clipboard", "Old")).toBe("This brain’s clipboard");
    expect(permissionToolLabel("system.clipboard", "Old")).toBe("Computer clipboard");
  });

  it("does not fold GPS, provider calendars, files, elevation or similarly named plugin tools into unrelated groups", () => {
    const ids = ["system.location", "integration.calendar", "system.files", "task.attachments", "system.elevation", "plugin.example.clock", "mcp.example.time", "extension.example"];
    const rows = ids.map(id => permission(id, "off"));
    const groups = groupToolPermissions(rows);
    expect(groups.map(group => group.permissions[0]?.toolId)).toEqual(ids);
    expect(groups.every(group => !group.grouped && group.permissions.length === 1)).toBe(true);
    expect(permissionToolLabel("plugin.example.clock", "User-authored clock")).toBe("User-authored clock");
  });

  it("retains every exact ID and places a category at its first original row without inventing empty headings", () => {
    const rows = [permission("user.info", "ask"), permission("maps.search", "off"), permission("system.location", "ask"),
      permission("maps.display", "full"), permission("web.fetch", "ask"), permission("web.search", "ask")];
    const groups = groupToolPermissions(rows);
    expect(groups.map(group => group.id)).toEqual(["tool:user.info", "maps", "tool:system.location", "web"]);
    expect(groups.flatMap(group => group.permissions).map(row => row.toolId).sort()).toEqual(rows.map(row => row.toolId).sort());
    expect(groupToolPermissions([])).toEqual([]);
    expect(groupToolPermissions([rows[1]!])[0]?.grouped).toBe(false);
  });
});
