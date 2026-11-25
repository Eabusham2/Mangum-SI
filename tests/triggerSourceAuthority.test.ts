import { describe, expect, it, vi } from "vitest";
import { triggerSourceAuthority } from "../src/main/triggerSourceAuthority";
import type { ToolDescriptionPage } from "../src/shared/toolDescriptions";
import type { PluginResolvedInvocation } from "../src/shared/plugins";
import type { ToolInvocation, ToolPermissionRecord } from "../src/shared/types";
import { ELEVATION_PERMISSION_ID } from "../src/shared/elevation";

// Inert metadata dependencies only: no tool runs, providers, credentials,
// plugin code, filesystem source, live accounts, or brains are accessed.
const brainId = "fixture-brain";
const invocation = (toolId = "configured.reader", action = "read", args: Record<string, unknown> = {}): ToolInvocation =>
  ({ brainId, toolId, action, arguments: args });
const permission = (toolId: string, level: ToolPermissionRecord["level"] = "ask"): ToolPermissionRecord =>
  ({ toolId, label: "Inert source", level, revision: 3, updatedAt: "2030-01-01T00:00:00Z" });
function fixture() {
  const state: { permissions: ToolPermissionRecord[]; described: ToolDescriptionPage;
    plugin?: PluginResolvedInvocation; mcp: Map<string, string> } = {
    permissions: [permission("configured.reader")], mcp: new Map(),
    described: { brainId, tools: [{ id: "configured.reader", label: "Inert reader", source: "external",
      actions: ["read", "list"], inputSchema: { type: "object" }, actionInputSchemas: {
        read: { type: "object", properties: { cursor: { type: "string" } } }, list: { type: "object" }
      } }] }
  };
  const options = {
    permissions: vi.fn(async (_id: string) => structuredClone(state.permissions)),
    descriptions: vi.fn(async (_id: string) => structuredClone(state.described)),
    mcpIdentity: vi.fn(async (_id: string, toolId: string) => state.mcp.get(toolId)),
    pluginInvocation: vi.fn(async (_call: ToolInvocation) => state.plugin && structuredClone(state.plugin))
  };
  return { state, options, authority: triggerSourceAuthority(options),
    tool: state.described.tools[0]!, grant: state.permissions[0]! };
}
function plugin(f: ReturnType<typeof fixture>, nested = invocation("configured.reader")): ToolInvocation {
  const outer = invocation("plugin.fixture.observe", "call");
  f.state.permissions.push(permission(outer.toolId));
  f.state.described.tools.push({ id: outer.toolId, label: "Fixture wrapper", source: "external", actions: ["call"],
    actionInputSchemas: { call: { type: "object", properties: { cursor: { type: "string" } } } } });
  f.state.plugin = { pluginId: "fixture-plugin", pluginName: "Fixture plugin", contentSha256: "a".repeat(64),
    catalogRevision: 1, instanceRevision: 1, outerToolId: outer.toolId, outerAction: outer.action,
    nested, nestedArgumentsSha256: "b".repeat(64), capability: { toolId: nested.toolId, action: nested.action } };
  return outer;
}

describe("current event trigger source authority", () => {
  it("binds registered action schemas, not cursor/arguments, approval tokens, labels or ordering", async () => {
    const f = fixture();
    const first = await f.authority(brainId, invocation(undefined, undefined, { cursor: "first", query: "inert a" }));
    expect(first).toMatch(/^[a-f0-9]{64}$/);
    f.grant.label = "Cosmetic label"; f.tool.label = "Cosmetic tool label";
    f.tool.inputSchema = { ignoredForActionSpecificSchema: true };
    f.state.permissions.push(permission("unrelated.tool", "off")); f.state.permissions.reverse();
    f.state.described.tools.reverse();
    expect(await f.authority(brainId, { ...invocation(undefined, undefined, { cursor: "next", query: "inert b" }),
      approvalToken: "not-source-authority" })).toBe(first);
    f.tool.actionInputSchemas!.read = { properties: { cursor: { type: "string" } }, type: "object" };
    expect(await f.authority(brainId, invocation())).toBe(first);
    f.tool.actionInputSchemas!.read = { type: "object", properties: { cursor: { type: "number" } } };
    expect(await f.authority(brainId, invocation())).not.toBe(first);
  });

  it("uses fallback input schema and preserves both action and grant revisions", async () => {
    const f = fixture(); delete f.tool.actionInputSchemas;
    const first = await f.authority(brainId, invocation());
    f.tool.inputSchema = { type: "object", required: ["key"] };
    expect(await f.authority(brainId, invocation())).not.toBe(first);
    const schema = await f.authority(brainId, invocation());
    f.grant.revision! += 1; expect(await f.authority(brainId, invocation())).not.toBe(schema);
    const revised = await f.authority(brainId, invocation());
    f.grant.updatedAt = "2030-01-02T00:00:00Z";
    expect(await f.authority(brainId, invocation())).not.toBe(revised);
    const dated = await f.authority(brainId, invocation());
    f.grant.level = "auto"; expect(await f.authority(brainId, invocation())).not.toBe(dated);
    expect(await f.authority(brainId, invocation(undefined, "list"))).not.toBe(await f.authority(brainId, invocation()));
    delete f.grant.revision; expect(await f.authority(brainId, invocation())).toMatch(/^[a-f0-9]{64}$/);
  });

  it("rejects Off/missing grants, unregistered/removed actions, and wrong brain ownership", async () => {
    const f = fixture(); f.grant.level = "off";
    await expect(f.authority(brainId, invocation())).rejects.toThrow(/Off/);
    f.state.permissions = [];
    await expect(f.authority(brainId, invocation())).rejects.toThrow(/Off/);
    f.state.permissions = [permission("configured.reader")]; f.tool.source = "unregistered";
    await expect(f.authority(brainId, invocation())).rejects.toThrow(/Register/);
    f.tool.source = "external"; f.tool.actions = ["list"];
    await expect(f.authority(brainId, invocation())).rejects.toThrow(/Register/);
    await expect(f.authority("foreign-brain", invocation())).rejects.toThrow(/another brain/);
    f.tool.actions = ["read"]; f.state.described.brainId = "foreign-brain";
    await expect(f.authority(brainId, invocation())).rejects.toThrow(/another brain/);
  });

  it("binds stable MCP identity changes without ever using cursor arguments", async () => {
    const f = fixture(); f.state.mcp.set("configured.reader", "inert stable MCP authority");
    const first = await f.authority(brainId, invocation(undefined, undefined, { cursor: "page-a" }));
    expect(await f.authority(brainId, invocation(undefined, undefined, { cursor: "page-b" }))).toBe(first);
    f.state.mcp.set("configured.reader", "inert replaced MCP authority");
    expect(await f.authority(brainId, invocation())).not.toBe(first);
    expect(f.options.mcpIdentity.mock.calls.every(args => args.length === 2 && args[0] === brainId && args[1] === "configured.reader")).toBe(true);
  });

  it("binds outer+nested plugin schemas, both grants, plugin content/capability and nested MCP identity", async () => {
    const f = fixture(), outer = plugin(f);
    f.state.mcp.set("configured.reader", "inert nested MCP authority");
    const first = await f.authority(brainId, outer);
    f.state.plugin!.nested.arguments = { cursor: "page-two", query: "different ordinary operands" };
    f.state.plugin!.nestedArgumentsSha256 = "c".repeat(64);
    f.state.plugin!.catalogRevision++; f.state.plugin!.instanceRevision++;
    expect(await f.authority(brainId, { ...outer, arguments: { cursor: "page-three" } })).toBe(first);
    f.state.plugin!.contentSha256 = "d".repeat(64);
    expect(await f.authority(brainId, outer)).not.toBe(first);
    const changed = await f.authority(brainId, outer);
    f.state.mcp.set("configured.reader", "replaced nested MCP authority");
    expect(await f.authority(brainId, outer)).not.toBe(changed);
    const remote = await f.authority(brainId, outer);
    f.state.plugin!.capability = { toolId: "configured.reader", action: "list" };
    expect(await f.authority(brainId, outer)).not.toBe(remote);
    f.grant.level = "off"; await expect(f.authority(brainId, outer)).rejects.toThrow(/Off/);
    f.grant.level = "ask"; f.state.permissions.find(row => row.toolId === outer.toolId)!.level = "off";
    await expect(f.authority(brainId, outer)).rejects.toThrow(/Off/);
  });

  it("rejects foreign nested plugin owners and unregistered nested actions", async () => {
    const f = fixture(), outer = plugin(f, { ...invocation(), brainId: "foreign-brain" });
    await expect(f.authority(brainId, outer)).rejects.toThrow(/another brain/);
    f.state.plugin!.nested.brainId = brainId; f.tool.actions = [];
    await expect(f.authority(brainId, outer)).rejects.toThrow(/Register/);
  });

  it("requires and binds supplemental access, including permission-sensitive elevated operands", async () => {
    const f = fixture();
    f.tool.id = "user.vault"; f.tool.actions = ["read", "status"];
    f.grant.toolId = "user.vault"; f.tool.actionInputSchemas = { read: { type: "object" }, status: { type: "object" } };
    await expect(f.authority(brainId, invocation("user.vault"))).rejects.toThrow(/system.files.*Off/);
    f.state.permissions.push(permission("system.files"));
    const first = await f.authority(brainId, invocation("user.vault"));
    f.state.permissions.find(row => row.toolId === "system.files")!.revision!++;
    expect(await f.authority(brainId, invocation("user.vault"))).not.toBe(first);
    f.state.permissions.find(row => row.toolId === "system.files")!.level = "off";
    await expect(f.authority(brainId, invocation("user.vault"))).rejects.toThrow(/Off/);
    expect(await f.authority(brainId, invocation("user.vault", "status"))).toMatch(/^[a-f0-9]{64}$/);
    f.tool.id = "system.shell"; f.tool.actions = ["run"]; f.grant.toolId = "system.shell";
    const normal = await f.authority(brainId, invocation("system.shell", "run", { elevated: false }));
    await expect(f.authority(brainId, invocation("system.shell", "run", { elevated: true }))).rejects.toThrow(/Off/);
    f.state.permissions.push(permission(ELEVATION_PERMISSION_ID));
    expect(await f.authority(brainId, invocation("system.shell", "run", { elevated: true }))).not.toBe(normal);
  });

  it("rejects revocation, schema mutation and plugin replacement during an awaited MCP metadata read", async () => {
    for (const kind of ["permission", "schema", "plugin"] as const) {
      const f = fixture(), outer = kind === "plugin" ? plugin(f) : invocation();
      // Deliberately return the same metadata objects too: the first snapshot
      // must already be canonical, not a mutable alias retained until hashing.
      f.options.descriptions.mockImplementation(async () => f.state.described);
      f.options.mcpIdentity.mockImplementationOnce(async () => {
        if (kind === "permission") f.grant.level = "off";
        if (kind === "schema") f.tool.actionInputSchemas!.read = { type: "object", required: ["new-field"] };
        if (kind === "plugin") f.state.plugin!.contentSha256 = "e".repeat(64);
        return undefined;
      });
      await expect(f.authority(brainId, outer)).rejects.toThrow(/Off|changed/);
    }
  });

  it("rechecks metadata after the final MCP identity await, and rejects changing identities themselves", async () => {
    const f = fixture(); let calls = 0;
    f.options.mcpIdentity.mockImplementation(async () => {
      if (++calls === 2) f.grant.level = "off";
      return "same inert identity";
    });
    await expect(f.authority(brainId, invocation())).rejects.toThrow(/Off|changed/);
    const g = fixture(); calls = 0;
    g.options.mcpIdentity.mockImplementation(async () => `inert authority-${++calls}`);
    await expect(g.authority(brainId, invocation())).rejects.toThrow(/changed/);
  });
});
