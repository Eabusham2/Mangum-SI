import { describe, expect, it, vi } from "vitest";
import catalog from "../tools/catalog.json";
import { MODEL_TOOL_ACTIONS, modelToolActionSchemas } from "../src/shared/modelToolAuthoring";
import { BrainService } from "../src/main/brainService";
import { DEFAULT_TOOL_PERMISSIONS } from "../src/main/brainRepository";

describe("model tool maker current registry (no brain load)", () => {
  it("registers the three real actions with the existing default Ask tool permission", () => {
    const declaration = catalog.tools.find(tool => tool.id === "studio.tools")!;
    expect(declaration.label).toBe("Tool maker");
    expect(declaration.defaultGrant).toBe("ask");
    expect(Object.keys(declaration.actions)).toEqual([...MODEL_TOOL_ACTIONS]);
    expect(DEFAULT_TOOL_PERMISSIONS.find(permission => permission.toolId === "studio.tools"))
      .toMatchObject({ label: "Tool maker", level: "ask" });
    expect(Object.keys(declaration.actions)).not.toEqual(expect.arrayContaining(["approve", "grant"]));
  });

  it("exposes the full create schema through the metadata reader without loading a brain", async () => {
    const listToolPermissions = vi.fn(async () => [{ toolId: "studio.tools", label: "Tool maker", level: "ask" as const, updatedAt: "2030-01-01T00:00:00Z" }]);
    const service = { listToolPermissions, externalToolSchemas: new Map(), engine: {
      request() { throw new Error("No engine requests allowed"); }
    } };
    const result = await BrainService.prototype.describeTools.call(service as unknown as BrainService, "fixture");
    expect(listToolPermissions).toHaveBeenCalledExactlyOnceWith("fixture");
    expect(result.tools[0]).toMatchObject({ id: "studio.tools", source: "builtin", actions: [...MODEL_TOOL_ACTIONS],
      actionInputSchemas: modelToolActionSchemas() });
  });
});
