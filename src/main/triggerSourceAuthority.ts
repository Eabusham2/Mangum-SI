import { createHash } from "node:crypto";
import type { ToolDescriptionPage } from "../shared/toolDescriptions";
import type { ToolInvocation, ToolPermissionRecord } from "../shared/types";
import { supplementalPermissionIds } from "./toolExecutor";
import type { PluginResolvedInvocation } from "../shared/plugins";
import { triggerCanonical } from "../shared/triggers";

export interface TriggerAuthorityOptions {
  permissions(brainId: string): Promise<ToolPermissionRecord[]>;
  descriptions(brainId: string): Promise<ToolDescriptionPage>;
  mcpIdentity?(brainId: string, toolId: string): Promise<string | undefined>;
  pluginInvocation?(invocation: ToolInvocation): Promise<PluginResolvedInvocation | undefined>;
}

/** No provider call, model access, credential value, cursor or wall clock is hashed. */
export function triggerSourceAuthority(options: TriggerAuthorityOptions) {
  return async (brainId: string, invocation: ToolInvocation): Promise<string> => {
    const snapshot = async () => {
      if (invocation.brainId !== brainId) throw new Error("An event source belongs to another brain.");
      const plugin = await options.pluginInvocation?.(invocation);
      const effective = plugin?.nested ?? invocation;
      if (effective.brainId !== brainId) throw new Error("A nested event source belongs to another brain.");
      const outer = { toolId: invocation.toolId, action: invocation.action };
      const nested = { toolId: effective.toolId, action: effective.action };
      const [permissions, described] = await Promise.all([options.permissions(brainId), options.descriptions(brainId)]);
      if (described.brainId !== undefined && described.brainId !== brainId) throw new Error("Event source descriptions belong to another brain.");
      const descriptor = (toolId: string, action: string) => {
        const value = described.tools.find(tool => tool.id === toolId);
        if (!value || value.source === "unregistered" || !value.actions.includes(action)) throw new Error(`Register the current source tool ${toolId}.${action} first.`);
        return { id: value.id, action, schema: value.actionInputSchemas?.[action] ?? value.inputSchema ?? null };
      };
      const ids = new Set([outer.toolId, nested.toolId, ...supplementalPermissionIds(effective)]);
      const access = [...ids].sort().map(id => {
        const value = permissions.find(row => row.toolId === id);
        if (!value || value.level === "off") throw new Error(`Source access ${id} is Off for this brain.`);
        return { id, level: value.level, revision: value.revision ?? 0, updatedAt: value.updatedAt };
      });
      // Freeze canonical metadata before another awaited dependency can mutate
      // a previously returned descriptor/permission object in place.
      const value = triggerCanonical(JSON.parse(JSON.stringify({ version: 1, brainId,
        outer: descriptor(outer.toolId, outer.action), effective: descriptor(nested.toolId, nested.action), access,
        plugin: plugin ? { id: plugin.pluginId, contentSha256: plugin.contentSha256, capability: plugin.capability } : null })));
      return { value, outer: outer.toolId, nested: nested.toolId };
    };
    const mcp = async (source: { outer: string; nested: string }) => {
      const values = await Promise.all([options.mcpIdentity?.(brainId, source.outer), source.nested === source.outer
        ? undefined : options.mcpIdentity?.(brainId, source.nested)]);
      return triggerCanonical(values.map(value => value ?? null));
    };
    const before = await snapshot(), authority = await mcp(before);
    const after = await snapshot();
    if (before.value !== after.value) throw new Error("The event source authority changed while reading its current metadata.");
    const confirmedAuthority = await mcp(after);
    const final = await snapshot();
    if (before.value !== final.value || authority !== confirmedAuthority) {
      throw new Error("The event source authority changed while reading its current metadata.");
    }
    return createHash("sha256").update(triggerCanonical({ source: before.value, mcp: authority })).digest("hex");
  };
}
