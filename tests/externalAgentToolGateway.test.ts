import { describe, expect, it, vi } from "vitest";
import { externalAgentExecutionAuthority, externalAgentToolGateway } from "../src/main/externalAgentToolGateway";
import type { ExternalAgentToolRequest } from "../src/main/externalAgentService";
import type { ToolDescription } from "../src/shared/toolDescriptions";
import type { ToolExecutionResult, ToolPermissionRecord } from "../src/shared/types";

const time = "2026-11-15T00:00:00.000Z";
const ids = ["system.files", "plugin.example.custom", "mcp.custom-server.inspect", "model-tool.original-name"];
const request = (action: string, args: Record<string, unknown>): ExternalAgentToolRequest => ({ brainId: "parent", agentId: "helper", turnId: "turn",
  call: { id: `call-${action}`, toolId: "tools", action, arguments: args } });
function fixture() {
  const rows: ToolPermissionRecord[] = ids.map((toolId, index) => ({ toolId, label: toolId,
    level: (["auto", "ask", "full", "off"] as const)[index]!, updatedAt: time }));
  const descriptions: ToolDescription[] = ids.map((id, index) => ({ id, label: id, source: index ? "external" : "builtin", actions: ["inspect"],
    actionInputSchemas: { inspect: { type: "object", properties: { input: { type: "string" } }, additionalProperties: false } } }));
  const service = { describeTools: vi.fn(async (brainId: string) => ({ brainId, tools: structuredClone(descriptions) })),
    listToolPermissions: vi.fn(async () => structuredClone(rows)) };
  const execute = vi.fn<Parameters<typeof externalAgentToolGateway>[1]["execute"]>(async invocation => {
    const level = rows.find(row => row.toolId === invocation.toolId)?.level ?? "off";
    const state = level === "off" ? "failed" : level === "ask" ? "approval-required" : "complete";
    return { id: "receipt", toolId: invocation.toolId, action: invocation.action, state, startedAt: time,
      ...(state === "approval-required" ? { approvalToken: "human-only-token" } : {}) } as ToolExecutionResult;
  });
  const gateway = externalAgentToolGateway(service, { execute }), signal = new AbortController().signal, current = vi.fn(async () => undefined);
  return { rows, descriptions, service, execute, gateway, signal, current };
}

describe("external helper's shared Omni tool gateway", () => {
  it("discovers every current tool family lazily, including permissions and exact schemas", async () => {
    const f = fixture();
    const offered = await f.gateway.discover("parent", "helper", f.signal, f.current);
    expect(offered.map(tool => `${tool.toolId}.${tool.action}`)).toEqual(["tools.discover", "tools.execute"]);
    expect(f.service.describeTools).not.toHaveBeenCalled();
    const listed = await f.gateway.execute(request("discover", {}), f.signal, f.current);
    expect(listed.result.output).toEqual(ids.map((id, index) => ({ id, label: id, actions: ["inspect"], permission: f.rows[index]!.level })));
    const exact = await f.gateway.execute(request("discover", { toolId: ids[2] }), f.signal, f.current);
    expect(exact.result.output).toEqual([expect.objectContaining({ id: ids[2], schemas: f.descriptions[2]!.actionInputSchemas })]);
    expect(f.execute).not.toHaveBeenCalled();
  });
  it("delegates builtins, plugins, MCP and model-created tools through the same current permission dispatcher", async () => {
    const f = fixture();
    for (const [index, toolId] of ids.entries()) {
      const outcome = await f.gateway.execute(request("execute", { toolId, action: "inspect", arguments: { input: "visible" } }), f.signal, f.current);
      expect(outcome.result.state).toBe(["complete", "approval-required", "complete", "failed"][index]);
      expect(outcome.invocation).toEqual({ brainId: "parent", toolId, action: "inspect", arguments: { input: "visible" } });
      expect(f.execute).toHaveBeenLastCalledWith(outcome.invocation, undefined, expect.any(String), undefined,
        expect.objectContaining({ originAuthority: expect.objectContaining({ signal: f.signal, assertCurrent: f.current }) }));
    }
  });
  it("sees newly registered tools and permission changes without a new helper session", async () => {
    const f = fixture();
    expect((await f.gateway.execute(request("discover", { query: "newly-added" }), f.signal, f.current)).result.output).toEqual([]);
    f.descriptions.push({ id: "plugin.newly-added", label: "newly-added", actions: ["run"], source: "external", actionInputSchemas: { run: { type: "object" } } });
    f.rows.push({ toolId: "plugin.newly-added", label: "newly-added", level: "ask", updatedAt: time });
    expect((await f.gateway.execute(request("discover", { query: "newly-added" }), f.signal, f.current)).result.output)
      .toEqual([expect.objectContaining({ id: "plugin.newly-added", permission: "ask" })]);
    f.rows[4]!.level = "off";
    const result = await f.gateway.execute(request("execute", { toolId: "plugin.newly-added", action: "run", arguments: {} }), f.signal, f.current);
    expect(result.result.state).toBe("failed");
  });
  it("does not let a helper approve itself, inject host tokens or change its parent", async () => {
    const f = fixture();
    await expect(f.gateway.execute(request("approve", { approvalToken: "forged" }), f.signal, f.current)).rejects.toThrow(/discovered tool/);
    await expect(f.gateway.execute(request("execute", { toolId: ids[0], action: "inspect", arguments: {}, approvalToken: "forged" }), f.signal, f.current)).rejects.toThrow(/discovered tool/);
    const approved = { ...request("execute", {}), approval: { token: "real-host-token", invocation: { brainId: "other", toolId: ids[0]!, action: "inspect", arguments: {} } } };
    await expect(f.gateway.execute(approved, f.signal, f.current)).rejects.toThrow(/parent permission owner/);
    expect(f.execute).not.toHaveBeenCalled();
  });
  it("does not confuse unrelated tool table changes with agent execution revocation", () => {
    const config = { agentForkEnabled: true, agentMaxConcurrent: 2 };
    const permissions: ToolPermissionRecord[] = [{ toolId: "agent.fork", label: "Agents", level: "auto", updatedAt: time }];
    const original = externalAgentExecutionAuthority("parent", config, permissions);
    permissions.push({ toolId: "model-tool.new", label: "New tool", level: "ask", updatedAt: time });
    expect(externalAgentExecutionAuthority("parent", config, permissions)).toEqual(original);
    permissions[1]!.level = "off";
    expect(externalAgentExecutionAuthority("parent", config, permissions)).toEqual(original);
    expect(externalAgentExecutionAuthority("parent", { ...config, agentMaxConcurrent: 3 }, permissions).revision).not.toBe(original.revision);
    permissions[0]!.level = "off";
    expect(externalAgentExecutionAuthority("parent", config, permissions)).toMatchObject({ enabled: false });
    expect(externalAgentExecutionAuthority("parent", config, permissions).revision).not.toBe(original.revision);
    permissions[0]!.level = "auto"; permissions[0]!.revision = 3;
    expect(externalAgentExecutionAuthority("parent", config, permissions).enabled).toBe(true);
    expect(externalAgentExecutionAuthority("parent", config, permissions).revision).not.toBe(original.revision);
    expect(externalAgentExecutionAuthority("parent", { ...config, agentForkEnabled: false }, permissions).enabled).toBe(false);
  });
});
