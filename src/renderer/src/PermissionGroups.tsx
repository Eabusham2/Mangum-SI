import { Fragment, type ReactNode } from "react";
import type { ToolPermissionRecord } from "../../shared/types";
import { groupToolPermissions, permissionGroupLevelLabel } from "./permissionGrouping";

/** A category has no grant control: each child retains its exact existing row. */
export function PermissionGroups({ permissions, selectedTool, renderPermission }: {
  permissions: readonly ToolPermissionRecord[]; selectedTool: string;
  renderPermission(permission: ToolPermissionRecord): ReactNode;
}) {
  return <div className="permission-list">{groupToolPermissions(permissions).map(group => <Fragment key={group.id}>
    {group.grouped ? <details className="permission-group" open={group.permissions.some(permission => permission.toolId === selectedTool)}
      aria-label={`${group.label} permissions`}>
      <summary style={{ padding: "12px 13px", cursor: "pointer", borderTop: "1px solid var(--border)" }}
        title="Expand to change each permission separately">
        <span className="surface-title" style={{ display: "inline-flex", verticalAlign: "middle", width: "calc(100% - 1.25em)" }}>
          <span><strong>{group.label}</strong><small style={{ display: "block", marginTop: 3, color: "var(--text-4)", fontSize: 10 }}>{group.scope}</small></span>
          <span className="permission-legend" title={group.level === "mixed" ? "Separate permissions have different settings" : "Current setting of every permission shown in this category"}>
            {permissionGroupLevelLabel(group.level)}
          </span>
        </span>
      </summary>
      {group.permissions.map(renderPermission)}
    </details> : group.permissions.map(renderPermission)}
  </Fragment>)}</div>;
}
