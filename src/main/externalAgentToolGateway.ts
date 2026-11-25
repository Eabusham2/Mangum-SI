import { createHash, randomUUID } from "node:crypto";
import type { BrainConfig, ToolInvocation, ToolPermissionRecord } from "../shared/types";
import type { BrainService } from "./brainService";
import type { ToolExecutor } from "./toolExecutor";
import type { ExternalAgentAuthority, ExternalAgentServiceOptions } from "./externalAgentService";
import type { ExternalAgentToolSchema } from "../shared/externalAgents";

/** Tool-table edits do not replace an agent's execution authority. Each action
 * is still resolved and permission-checked by ToolExecutor at dispatch time. */
export function externalAgentExecutionAuthority(brainId: string,
  config: Pick<BrainConfig, "agentForkEnabled" | "agentMaxConcurrent">,
  permissions: readonly (Pick<ToolPermissionRecord, "toolId" | "level"> & Partial<Pick<ToolPermissionRecord, "revision" | "updatedAt">>)[]): ExternalAgentAuthority {
  const permission = permissions.find(row => row.toolId === "agent.fork");
  const enabled = config.agentForkEnabled === true && !!permission && permission.level !== "off";
  const maxConcurrent = config.agentMaxConcurrent ?? 1;
  return { brainId, epoch: brainId, enabled, maxConcurrent,
    revision: createHash("sha256").update(JSON.stringify({ enabled, maxConcurrent,
      agentPermission: permission ? { level: permission.level, revision: permission.revision ?? 0, updatedAt: permission.updatedAt ?? null } : null
    })).digest("hex") };
}

const schemas: ExternalAgentToolSchema[] = [
  { toolId: "tools", action: "discover", title: "Find Omni tools", description: "List current tool names/actions and permissions, or inspect an exact tool's schemas. Off tools cannot execute.",
    inputSchema: { type: "object", additionalProperties: false, properties: { toolId: { type: "string" }, query: { type: "string" } } } },
  { toolId: "tools", action: "execute", title: "Use an Omni tool", description: "Request an exact discovered action through the parent brain's current permissions. Human approval may be required.",
    inputSchema: { type: "object", additionalProperties: false, required: ["toolId", "action", "arguments"], properties: {
      toolId: { type: "string" }, action: { type: "string" }, arguments: { type: "object", additionalProperties: true } } } }
];

/** One lazy gateway over the same registry and dispatcher as the main brain.
 * No builtin-only list or captured plugin/MCP/model-tool snapshot exists here. */
export function externalAgentToolGateway(service: Pick<BrainService, "describeTools" | "listToolPermissions">,
  tools: Pick<ToolExecutor, "execute">): ExternalAgentServiceOptions["tools"] {
  return {
    discover: async (_id, _agent, signal, current) => { signal.throwIfAborted(); await current(); return structuredClone(schemas); },
    execute: async (request, signal, current) => {
      signal.throwIfAborted(); await current();
      const args = request.call.arguments;
      if (!request.approval && request.call.toolId === "tools" && request.call.action === "discover") {
        if (Object.keys(args).some(key => !["toolId", "query"].includes(key)) || args.toolId !== undefined && typeof args.toolId !== "string" || args.query !== undefined && typeof args.query !== "string") throw new Error("Invalid tool-discovery query.");
        const page = await service.describeTools(request.brainId); await current();
        const query = String(args.query ?? "").toLowerCase();
        const permissions = await service.listToolPermissions(request.brainId); await current();
        const output = page.tools.filter(tool => (!args.toolId || tool.id === args.toolId) && (!query || `${tool.id} ${tool.label}`.toLowerCase().includes(query)))
          .map(tool => ({ id: tool.id, label: tool.label, actions: tool.actions, permission: permissions.find(row => row.toolId === tool.id)?.level ?? "off",
            ...(args.toolId ? { schemas: tool.actionInputSchemas ?? tool.inputSchema } : {}) }));
        return { invocation: { brainId: request.brainId, toolId: "tools", action: "discover", arguments: args },
          result: { id: randomUUID(), toolId: "tools", action: "discover", state: "complete", startedAt: new Date().toISOString(), output } };
      }
      if (!request.approval && (request.call.toolId !== "tools" || request.call.action !== "execute" ||
        Object.keys(args).some(key => !["toolId", "action", "arguments"].includes(key)) || typeof args.toolId !== "string" || typeof args.action !== "string" ||
        !args.arguments || typeof args.arguments !== "object" || Array.isArray(args.arguments))) throw new Error("Choose a discovered tool action.");
      const invocation: ToolInvocation = request.approval
        ? { ...request.approval.invocation, approvalToken: request.approval.token }
        : { brainId: request.brainId, toolId: args.toolId as string, action: args.action as string, arguments: args.arguments as Record<string, unknown> };
      if (invocation.brainId !== request.brainId) throw new Error("A helper cannot change its parent permission owner.");
      const eventId = createHash("sha256").update(`${request.agentId}:${request.turnId}:${request.call.id}`).digest("hex");
      const result = await tools.execute(invocation, undefined, eventId, undefined, { actionEventId: eventId,
        helperAgentId: request.agentId, originAuthority: { revision: `helper:${eventId}`, signal, assertCurrent: current } });
      const { approvalToken: _token, ...exact } = invocation;
      return { invocation: exact, result };
    }
  };
}
