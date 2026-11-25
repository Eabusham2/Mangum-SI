/** Presentation-only registry joins: no brain, worker, provider or permission change. */
import { describe, expect, it, vi } from "vitest";
import { BrainService, type ExternalToolSchema } from "../src/main/brainService";
import { describeRegisteredTools, safeToolActionTitle } from "../src/main/toolDescriptions";
import { PluginService } from "../src/main/pluginService";
import { publishPluginRuntimeTools } from "../src/main/pluginRuntimeHost";
import { McpClientService } from "../src/main/mcpClient";
import type { BrainDocument, McpToolSummary, ToolPermissionRecord } from "../src/shared/types";
import type { PluginRuntimePublishedTool } from "../src/shared/pluginRuntime";

const permission = (toolId: string, label = "Registered tool"): ToolPermissionRecord => ({ toolId, label, level: "off", updatedAt: "2026-11-15T00:00:00Z" });
describe("human tool-action presentation metadata", () => {
  it("prefers real action titles, then per-action schema titles without adding actions or grants", () => {
    const grants = [permission("plugin.fixture.reader")];
    const source: ExternalToolSchema = { id: grants[0]!.toolId, actions: ["read", "write"],
      actionTitles: { read: "Read a note", notDeclared: "Never expose this invented action" },
      actionInputSchemas: { read: { title: "Lower priority title" }, write: { title: "Save the note" } } };
    const before = structuredClone(source);
    const page = describeRegisteredTools("owner", grants, {}, new Map(), new Map([[source.id, source]]));
    expect(page.tools[0]).toMatchObject({ actions: ["read", "write"], actionTitles: { read: "Read a note", write: "Save the note" } });
    expect(page.tools[0]).not.toHaveProperty("grant"); expect(grants[0]!.level).toBe("off");
    expect(page.tools[0]!.actionTitles).not.toHaveProperty("notDeclared");
    page.tools[0]!.actionTitles!.read = "Changed in renderer";
    expect(source).toEqual(before);
  });
  it("uses declared builtin schema names and single external call labels only as display fallbacks", () => {
    const permissions = [permission("system.fixture", "Built-in fixture"), permission("mcp.titled", "MCP permission label"),
      permission("mcp.untitled", "Human remote tool"), permission("unregistered", "Not executable")];
    const page = describeRegisteredTools("owner", permissions, { "system.fixture": ["inspect"] },
      new Map([["system.fixture", { inspect: { title: "Inspect its state" } }]]), new Map([
        ["mcp.titled", { actions: ["call"], inputSchema: { title: "Search workspace notes" } }],
        ["mcp.untitled", { actions: ["call"] }]
      ]));
    expect(page.tools.map(tool => tool.actionTitles)).toEqual([
      { inspect: "Inspect its state" }, { call: "Search workspace notes" }, { call: "Human remote tool" }, undefined
    ]);
    expect(page.tools[3]!.actions).toEqual([]);
  });
  it("bounds plain-text titles by Unicode points, strips control formatting and ignores non-text metadata", () => {
    expect(safeToolActionTitle("  Read\n\u202Enote\u2069\t")).toBe("Read note");
    expect(safeToolActionTitle(null)).toBeUndefined(); expect(safeToolActionTitle("\n\0\t")).toBeUndefined();
    const title = safeToolActionTitle("🧠".repeat(200))!;
    expect(Array.from(title)).toHaveLength(160); expect(title.endsWith("…")).toBe(true);
    const source = { actions: ["read"], actionTitles: { read: 7 as unknown as string, hidden: "Not a real action" } };
    expect(describeRegisteredTools("owner", [permission("external.fixture")], {}, new Map(), new Map([["external.fixture", source]])).tools[0])
      .not.toHaveProperty("actionTitles");
  });
  it("stores only safe declared presentation titles and excludes them from the neural schemas", () => {
    const externalToolSchemas = new Map<string, ExternalToolSchema>();
    const facade = { externalToolSchemas } as unknown as BrainService;
    const schema: ExternalToolSchema = { id: "extension.fixture", actions: ["read"], inputSchema: { type: "object", properties: {} } };
    BrainService.prototype.registerExternalToolSchemas.call(facade, [schema]);
    const brain = { toolPermissions: [{ ...permission(schema.id), level: "auto" }] } as unknown as BrainDocument;
    const before = BrainService.prototype.neuralToolSchemas.call(facade, brain);
    BrainService.prototype.registerExternalToolSchemas.call(facade, [{ ...schema, actionTitles: { read: "Read\n\u202Enote", hidden: "Not registered" } }]);
    expect(externalToolSchemas.get(schema.id)!.actionTitles).toEqual({ read: "Read note" });
    expect(BrainService.prototype.neuralToolSchemas.call(facade, brain)).toEqual(before);
    expect(JSON.stringify(before)).not.toContain("actionTitles");
  });
  it("propagates static plugin action titles without altering the package or schema fields", async () => {
    const registerExternalToolSchemas = vi.fn();
    const packageValue = { manifest: { tools: [{ id: "reader", actions: [{ id: "read", title: "Read note", inputSchema: { type: "object" } }] }] } };
    const facade = { catalog: { list: async () => [{ enabled: true, pluginId: "fixture.plugin", activeContentSha256: "a".repeat(64) }],
      package: async () => packageValue }, brain: { registerExternalToolSchemas, unregisterExternalToolSchemas: vi.fn() },
      registeredSchemas: new Set(), registered: new Map() };
    await (PluginService.prototype as unknown as { syncSchemas(this: unknown): Promise<void> }).syncSchemas.call(facade);
    expect(registerExternalToolSchemas).toHaveBeenCalledWith([expect.objectContaining({ id: "plugin.fixture.plugin.reader", actionTitles: { read: "Read note" } })]);
    expect(packageValue.manifest.tools[0]!.actions[0]!.inputSchema).toEqual({ type: "object" });
  });
  it("publishes dynamic action schema titles/descriptions without changing immutable runtime identities", async () => {
    const id = `extension.${"a".repeat(64)}`, hash = "b".repeat(64);
    const tool: PluginRuntimePublishedTool = { toolId: id, sourceSha256: hash,
      schema: { id, actions: ["read", "write"], pluginRuntimeSourceSha256: hash },
      definition: { id: "local", title: "My app tool", description: "A custom tool", actions: [
        { id: "read", description: "Read stored notes", inputSchema: { type: "object", title: "Review notes" } },
        { id: "write", description: "Save a note", inputSchema: { type: "object" } }
      ] } };
    const original = structuredClone(tool), service = { registerExternalToolSchemas: vi.fn(), ensureToolPermission: vi.fn(async () => []) };
    await publishPluginRuntimeTools(service, "owner", [tool]);
    expect(service.registerExternalToolSchemas).toHaveBeenCalledWith([expect.objectContaining({ actionTitles: { read: "Review notes", write: "Save a note" } })]);
    expect(tool).toEqual(original);
    expect(tool.schema).not.toHaveProperty("actionTitles");
  });
  it("retains actual MCP remote tool titles/names for call activity without contacting the provider", () => {
    const registerExternalToolSchemas = vi.fn(), facade = { brain: { registerExternalToolSchemas } };
    const tools: McpToolSummary[] = [{ id: "mcp.fixture.named", actions: ["call"], title: "Search Adobe assets", remoteName: "asset_search", inputSchema: { type: "object" } },
      { id: "mcp.fixture.remote", actions: ["call"], remoteName: "list_notes", inputSchema: { type: "object" } }];
    (McpClientService.prototype as unknown as { registerSchemas(this: unknown, tools: readonly McpToolSummary[]): void }).registerSchemas.call(facade, tools);
    expect(registerExternalToolSchemas).toHaveBeenCalledWith([
      expect.objectContaining({ actionTitles: { call: "Search Adobe assets" } }), expect.objectContaining({ actionTitles: { call: "list_notes" } })
    ]);
  });
});
