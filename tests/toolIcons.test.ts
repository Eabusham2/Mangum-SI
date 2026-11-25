/** Inert icon validation/registration; no brain, activation or network. */
import { describe, expect, it, vi } from "vitest";
import { normalizeToolIcon, TOOL_ICON_NAMES, type ToolIcon } from "../src/shared/toolIcons";
import { canonicalPluginPackage } from "../src/main/pluginCatalog";
import { validateRuntimeTool, runtimeJson, runtimeHash } from "../src/main/pluginRuntimeValidation";
import { BrainService, type ExternalToolSchema } from "../src/main/brainService";
import { describeRegisteredTools } from "../src/main/toolDescriptions";
import { PluginService } from "../src/main/pluginService";
import { publishPluginRuntimeTools } from "../src/main/pluginRuntimeHost";
import type { BrainDocument } from "../src/shared/types";
import type { PluginRuntimePublishedTool } from "../src/shared/pluginRuntime";
import type { OmniPluginPackage } from "../src/shared/plugins";

const builtin: ToolIcon = { kind: "builtin", name: "code" };
const custom: ToolIcon = { kind: "svg", paths: ["M4 18V6M9 18V10M14 18V3M19 18V8"] };
const packageValue = (): OmniPluginPackage => ({ format: "omni-plugin-package", formatVersion: 1, manifest: {
  id: "fixture.icons", version: "1.0.0", name: "Icon fixture", description: "Inert icon fixture", author: "Test", license: "MIT", documentation: "Icon fixture.",
  capabilities: [{ toolId: "system.time", actions: ["now"], reason: "Read the clock" }],
  tools: [{ id: "clock", title: "Clock", description: "Read the clock", actions: [{ id: "read", title: "Read clock",
    delegate: { toolId: "system.time", action: "now", arguments: { forward: [] } }, inputSchema: { type: "object" } }] }],
  panels: [], themes: [], trainingFormats: [] } });
const runtime = () => ({ id: "fixture", title: "Local tool", description: "Inert definition", actions: [
  { id: "run", description: "Run locally", inputSchema: { type: "object" } }
] });

describe("safe authored tool glyph data", () => {
  it("accepts all real shared built-in names", () => {
    expect(new Set(TOOL_ICON_NAMES).size).toBe(42);
    for (const name of TOOL_ICON_NAMES) expect(normalizeToolIcon({ kind: "builtin", name })).toEqual({ kind: "builtin", name });
  });
  it("accepts bounded path commands and clones path arrays", () => {
    const paths = ["  M4 18\nV6 M9 18V10  ", "M20 12a8 8 0 1 1-16 0a8 8 0 0 1 16 0", "M1 1C2 2 3 3 4 4S5 5 6 6Q7 7 8 8T9 9Z"];
    const icon = normalizeToolIcon({ kind: "svg", paths });
    expect(icon).toEqual({ kind: "svg", paths: ["M4 18 V6 M9 18V10", paths[1], paths[2]] });
    if (icon.kind === "svg") icon.paths[0] = "M0 0";
    expect(paths[0]).toContain("\n");
  });
  it.each([
    null, { kind: "builtin", name: "unknown" }, { kind: "url", url: "https://example.invalid/icon.svg" },
    { kind: "svg", paths: ["<svg onload='x'>"] }, { kind: "svg", paths: ["M0 0"], onload: "x" },
    { kind: "svg", paths: ["M0 0"], viewBox: "0 0 24 24" }, { kind: "svg", paths: ["url(https://example.invalid)"] },
    { kind: "svg", paths: ["M0 0LInfinity 2"] }, { kind: "svg", paths: ["M0 0L1e309 2"] },
    { kind: "svg", paths: ["L0 0"] }, { kind: "svg", paths: ["M0 0C1 2"] }, { kind: "svg", paths: ["M0 0A2 2 0 2 0 4 4"] },
    { kind: "svg", paths: ["M0 0A-2 2 0 1 0 4 4"] }, { kind: "svg", paths: ["M4000 0l1000 0"] },
    { kind: "svg", paths: ["M0 0L5000 2"] }, { kind: "svg", paths: [",M0 0"] }, { kind: "svg", paths: ["M,0 0"] },
    { kind: "svg", paths: ["M0 0,"] }, { kind: "svg", paths: ["M0,,0"] }, { kind: "svg", paths: [] }, { kind: "svg", paths: Array(1) },
    { kind: "svg", paths: Array.from({ length: 17 }, () => "M0 0") }, { kind: "svg", paths: ["M0 0" + " ".repeat(4096)] },
    { kind: "svg", paths: Array.from({ length: 16 }, () => "M0 0" + "L1 1".repeat(300)) }
  ])("rejects executable, malformed or unbounded icon data %#", icon => {
    expect(() => normalizeToolIcon(icon)).toThrow(/Tool icons require/);
  });
  it("preserves old package hashes and binds newly authored tool/action icons", () => {
    const value = packageValue(), old = canonicalPluginPackage(value);
    expect(old.json).toBe(runtimeJson(value)); expect(old.package.manifest.tools[0]).not.toHaveProperty("icon");
    value.manifest.tools[0]!.icon = builtin; value.manifest.tools[0]!.actions[0]!.icon = custom;
    const authored = canonicalPluginPackage(value);
    expect(authored.sha256).not.toBe(old.sha256);
    expect(authored.package.manifest.tools[0]).toMatchObject({ icon: builtin, actions: [{ icon: custom }] });
    expect(canonicalPluginPackage(JSON.parse(authored.json)).sha256).toBe(authored.sha256);
    value.manifest.tools[0]!.icon = { kind: "url", url: "https://bad.invalid" } as unknown as ToolIcon;
    expect(() => canonicalPluginPackage(value)).toThrow(/Tool icons require/);
  });
  it("validates optional runtime icons before registration and preserves old definition hashes", () => {
    const old = runtime(), normalized = validateRuntimeTool(old);
    expect(normalized).toEqual(old); expect(runtimeHash(runtimeJson(normalized))).toBe(runtimeHash(runtimeJson(old)));
    const authored = { ...old, icon: builtin, actions: [{ ...old.actions[0]!, icon: custom }] };
    expect(validateRuntimeTool(authored)).toEqual(authored);
    expect(() => validateRuntimeTool({ ...authored, icon: { kind: "builtin", name: "script" } })).toThrow();
    expect(() => validateRuntimeTool({ ...authored, actions: [{ ...authored.actions[0]!, icon: { kind: "svg", paths: ["javascript:x"] } }] })).toThrow();
  });
  it("exposes only declared safe action icons and keeps them out of neural schemas", () => {
    const map = new Map<string, ExternalToolSchema>(), facade = { externalToolSchemas: map } as unknown as BrainService;
    const schema: ExternalToolSchema = { id: "extension.fixture", actions: ["run"], inputSchema: { type: "object" } };
    const permission = { toolId: schema.id, label: "My tool", level: "auto" as const, updatedAt: "2026-11-15T00:00:00Z" };
    const brain = { toolPermissions: [permission] } as unknown as BrainDocument;
    BrainService.prototype.registerExternalToolSchemas.call(facade, [schema]);
    const before = BrainService.prototype.neuralToolSchemas.call(facade, brain);
    BrainService.prototype.registerExternalToolSchemas.call(facade, [{ ...schema, icon: builtin, actionIcons: { run: custom, invented: builtin } }]);
    expect(BrainService.prototype.neuralToolSchemas.call(facade, brain)).toEqual(before);
    const description = describeRegisteredTools("owner", [permission], {}, new Map(), map).tools[0]!;
    expect(description.icon).toEqual(builtin); expect(description.actionIcons).toEqual({ run: custom });
    const action = description.actionIcons!.run!; if (action.kind === "svg") action.paths[0] = "M0 0";
    expect(map.get(schema.id)!.actionIcons!.run).toEqual(custom); expect(permission.level).toBe("auto");
  });
  it("propagates static and runtime icons without adding authority or changing published neural schemas", async () => {
    const value = packageValue(); value.manifest.tools[0]!.icon = builtin; value.manifest.tools[0]!.actions[0]!.icon = custom;
    const registerExternalToolSchemas = vi.fn();
    const facade = { catalog: { list: async () => [{ enabled: true, pluginId: "fixture.icons", activeContentSha256: "a".repeat(64) }], package: async () => value },
      brain: { registerExternalToolSchemas, unregisterExternalToolSchemas: vi.fn() }, registeredSchemas: new Set(), registered: new Map() };
    await (PluginService.prototype as unknown as { syncSchemas(this: unknown): Promise<void> }).syncSchemas.call(facade);
    expect(registerExternalToolSchemas).toHaveBeenCalledWith([expect.objectContaining({ icon: builtin, actionIcons: { read: custom } })]);
    const id = `extension.${"a".repeat(64)}`, source = "b".repeat(64);
    const published: PluginRuntimePublishedTool = { toolId: id, sourceSha256: source,
      schema: { id, actions: ["run"], pluginRuntimeSourceSha256: source },
      definition: validateRuntimeTool({ ...runtime(), icon: custom, actions: [{ ...runtime().actions[0]!, icon: builtin }] }) };
    const host = { registerExternalToolSchemas: vi.fn(), ensureToolPermission: vi.fn(async () => []) };
    await publishPluginRuntimeTools(host, "owner", [published]);
    expect(host.registerExternalToolSchemas).toHaveBeenCalledWith([expect.objectContaining({ icon: custom, actionIcons: { run: builtin } })]);
    expect(published.schema).not.toHaveProperty("icon"); expect(published.schema).not.toHaveProperty("actionIcons");
  });
});
