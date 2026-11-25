import { describe, expect, it } from "vitest";
import { BrainService, type ExternalToolSchema } from "../src/main/brainService";
import { DEFAULT_TOOL_PERMISSIONS } from "../src/main/brainRepository";
import catalog from "../tools/catalog.json";
import type { BrainDocument, ToolPermissionRecord } from "../src/shared/types";

/** Real catalog projection only; no BrainService constructor or model runs. */
function fixture() {
  const externalToolSchemas = new Map<string, ExternalToolSchema>();
  const permissions: ToolPermissionRecord[] = [...new Map([
    ...DEFAULT_TOOL_PERMISSIONS,
    ...catalog.tools.filter(tool => !["studio.settings", "studio.question"].includes(tool.id)).map(tool => ({ toolId: tool.id, label: tool.id, level: "ask" as const, updatedAt: "2026-11-15T12:00:00Z" }))
  ].map(row => [row.toolId, { ...row, level: "ask" as const }])).values()];
  const owner = { listToolPermissions: async () => permissions, externalToolSchemas } as unknown as BrainService;
  return { externalToolSchemas, permissions,
    describe: () => BrainService.prototype.describeTools.call(owner, "fixture"),
    neural: () => BrainService.prototype.neuralToolSchemas.call(owner, { id: "fixture", toolPermissions: permissions } as BrainDocument) };
}
describe("agent/native permission-table tool coverage", () => {
  it("advertises every executable catalog action to normal brains and self-forks", async () => {
    const f = fixture(), description = await f.describe(), neural = f.neural();
    for (const tool of catalog.tools) {
      // These reversible local routes are advertised separately, not external grants.
      if (["studio.settings", "studio.question"].includes(tool.id)) continue;
      const described = description.tools.find(row => row.id === tool.id);
      expect(described?.source, tool.id).toBe("builtin");
      expect(described?.actions, tool.id).toEqual(expect.arrayContaining(Object.keys(tool.actions)));
      expect(neural.find(row => row.id === tool.id)?.actions, tool.id).toEqual(expect.arrayContaining(Object.keys(tool.actions)));
    }
    expect(description.tools.filter(row => row.source === "unregistered" && row.id !== "system.elevation")).toEqual([]);
  });
  it("exposes live plugin, MCP and model-created actions from the same registry without family filters", async () => {
    const f = fixture();
    for (const id of ["plugin.user.custom", "mcp.fixture.tool", "extension.model-created"]) {
      f.permissions.push({ toolId: id, label: id, level: "ask", updatedAt: "2026-11-15T12:00:00Z" });
      f.externalToolSchemas.set(id, { id, actions: ["call"], inputSchema: { type: "object", properties: { value: { type: "string" } } } });
      expect((await f.describe()).tools.find(row => row.id === id)).toMatchObject({ source: "external", actions: ["call"] });
      expect(f.neural().find(row => row.id === id)).toMatchObject({ grant: "ask", actions: ["call"] });
    }
    f.permissions.find(row => row.toolId === "extension.model-created")!.level = "off";
    expect(f.neural().some(row => row.id === "extension.model-created")).toBe(false);
    f.externalToolSchemas.delete("plugin.user.custom");
    expect(f.neural().some(row => row.id === "plugin.user.custom")).toBe(false);
  });
});
