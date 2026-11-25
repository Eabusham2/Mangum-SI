/** Synthetic permission rows only; no brain, permission IPC or external action. */
import React, { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { readFileSync } from "node:fs";
import { describe, expect, it, vi } from "vitest";
import type { ToolPermissionRecord } from "../src/shared/types";
import { PermissionGroups } from "../src/renderer/src/PermissionGroups";
import { permissionToolLabel } from "../src/renderer/src/permissionGrouping";

const rows: ToolPermissionRecord[] = [
  { toolId: "system.time", label: "Date & time", level: "ask", updatedAt: "2030-01-02T03:04:05Z" },
  { toolId: "studio.stopwatch", label: "Stopwatch", level: "auto", updatedAt: "2030-01-02T03:04:05Z" },
  { toolId: "studio.schedule", label: "Timers", level: "off", updatedAt: "2030-01-02T03:04:05Z" },
  { toolId: "system.location", label: "GPS", level: "off", updatedAt: "2030-01-02T03:04:05Z" }
];
function elements(node: ReactNode): ReactElement<Record<string, unknown>>[] {
  if (Array.isArray(node)) return node.flatMap(elements);
  if (!isValidElement(node)) return [];
  return [node as ReactElement<Record<string, unknown>>, ...elements((node.props as { children?: ReactNode }).children)];
}
const renderRow = (permission: ToolPermissionRecord) => <div key={permission.toolId} className="permission-row">
  <strong>{permissionToolLabel(permission.toolId, permission.label)}</strong><small>{permission.toolId}</small>
  {(["off", "ask", "auto", "full"] as const).map(level => <button key={level} type="button" aria-pressed={permission.level === level}>{level}</button>)}
</div>;

describe("grouped exact permission controls", () => {
  it("opens the selected tool's Clock category, retains each exact scope and shows Mixed", () => {
    const html = renderToStaticMarkup(<PermissionGroups permissions={rows} selectedTool="studio.schedule" renderPermission={renderRow} />);
    expect(html).toContain('open="" aria-label="Clock permissions"');
    expect(html).toContain("Clock"); expect(html).toContain("Mixed"); expect(html).toContain("event watches");
    for (const row of rows) expect(html).toContain(row.toolId);
    expect(html).toContain("GPS");
    expect((html.match(/<button/g) ?? [])).toHaveLength(rows.length * 4);
    expect(html).not.toMatch(/<summary[^>]*>[\s\S]*?<button[^>]*>[\s\S]*?<\/summary>/);
  });

  it("keeps unrelated selected tools outside Clock and preserves single-tool mutations", () => {
    const change = vi.fn();
    const tree = PermissionGroups({ permissions: rows, selectedTool: "system.location", renderPermission: permission =>
      <button key={permission.toolId} onClick={() => change(permission.toolId, "ask")}>{permission.toolId}</button> });
    const details = elements(tree).find(node => node.type === "details");
    expect(details?.props.open).toBe(false);
    const clockChild = elements(tree).find(node => node.type === "button" && node.props.children === "studio.schedule")!;
    (clockChild.props.onClick as () => void)();
    expect(change).toHaveBeenCalledExactlyOnceWith("studio.schedule", "ask");
    expect(rows.map(row => row.level)).toEqual(["ask", "auto", "off", "off"]);
  });

  it("keeps the real matrix wired to existing exact-ID controls with no category-wide grant operation", () => {
    const app = readFileSync(new URL("../src/renderer/src/App.tsx", import.meta.url), "utf8");
    const workspace = app.slice(app.indexOf("export function ToolsWorkspace("), app.indexOf("export function App("));
    expect(workspace).toContain("<PermissionGroups permissions={visiblePermissions} selectedTool={selectedTool}");
    expect(workspace).toContain("onClick={() => void setPermission(permission.toolId, level)}");
    expect(workspace).toContain("permissionToolLabel(selectedTool, selectedMeta.label)");
    expect(workspace).not.toMatch(/setPermission\(group|setGroupPermission|setPermissionsForGroup/);
  });
});
