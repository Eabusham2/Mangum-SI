import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { describeRegisteredTools, safeToolActionTitle } from "../src/main/toolDescriptions";
import { defaultToolAction, ToolActionPicker } from "../src/renderer/src/ToolActionPicker";
import { DEFAULT_CONFIG, type ToolPermissionRecord, type BrainDocument, type McpToolSummary } from "../src/shared/types";
import { BrainService, type ExternalToolSchema } from "../src/main/brainService";
import { PluginService } from "../src/main/pluginService";
import { publishPluginRuntimeTools } from "../src/main/pluginRuntimeHost";
import { McpClientService } from "../src/main/mcpClient";
import type { PluginRuntimePublishedTool } from "../src/shared/pluginRuntime";
import { normalizeToolIcon, TOOL_ICON_NAMES, type ToolIcon } from "../src/shared/toolIcons";
import { canonicalPluginPackage } from "../src/main/pluginCatalog";
import { validateRuntimeTool, runtimeJson, runtimeHash } from "../src/main/pluginRuntimeValidation";
import type { OmniPluginPackage } from "../src/shared/plugins";

describe("registered tool descriptions never become a permission grant", () => {
  const permissions: ToolPermissionRecord[] = [
    { toolId: "runtime.vm", label: "Virtual machine", level: "off", updatedAt: "2026-10-13T00:00:00Z" },
    { toolId: "mcp.example.read", label: "Registered external read", level: "ask", updatedAt: "2026-10-13T00:00:00Z" },
    { toolId: "removed.tool", label: "Removed tool", level: "off", updatedAt: "2026-10-13T00:00:00Z" }
  ];
  it("describes Off builtins and registered external actions without mutating current authority", () => {
    const required: string[] = [], fields = { capabilities: { type: "object", properties: {}, required } };
    const external = { actions: ["call"], inputSchema: { type: "object", properties: { query: { type: "string" } } } };
    const page = describeRegisteredTools("brain-a", permissions, { "runtime.vm": ["create", "capabilities"] }, new Map([["runtime.vm", fields]]), new Map([["mcp.example.read", external]]));
    expect(page.brainId).toBe("brain-a"); expect(page.tools.map(tool => tool.source)).toEqual(["builtin", "external", "unregistered"]);
    expect(permissions[0].level).toBe("off"); expect(page.tools[2].actions).toEqual([]);
    (page.tools[0].actionInputSchemas!.capabilities.required as string[]).push("changed");
    expect(required).toEqual([]); page.tools[1].actions.push("extra"); expect(external.actions).toEqual(["call"]);
  });
  it("chooses a real no-operand inspection action, not an invented empty action or mutation", () => {
    const description = { id: "runtime.vm", label: "VM", source: "builtin" as const, actions: ["create", "status", "capabilities"], actionInputSchemas: {
      status: { required: ["environmentId"] }, capabilities: { required: [] } } };
    expect(defaultToolAction(description)).toBe("capabilities"); expect(defaultToolAction({ ...description, actions: [] })).toBe("");
  });
  it("renders declared choices but does not materialize a large schema until expansion", () => {
    const html = renderToStaticMarkup(<ToolActionPicker description={{ id: "runtime.vm", label: "VM", source: "builtin", actions: ["capabilities", "create"], actionInputSchemas: { create: { properties: { privateFixture: { description: "Only after expansion" } } } } }} action="create" disabled={false} onChange={() => { throw new Error("Unexpected action"); }} />);
    expect(html).toContain("<select"); expect(html).toContain("capabilities"); expect(html).toContain("Declared action fields"); expect(html).not.toContain("Only after expansion");
  });
  it("uses declared action titles in the picker while retaining the exact protocol value", () => {
    const html = renderToStaticMarkup(<ToolActionPicker description={{ id: "plugin.notes.files", label: "Notes", source: "external", actions: ["read_note"],
      actionTitles: { read_note: "Read note" } }} action="read_note" disabled={false} onChange={() => {}} />);
    expect(html).toContain('value="read_note"'); expect(html).toContain(">Read note</option>");
  });
});

/** Presentation-only registry joins: no brain, worker, provider or permission change. */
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
  it("publishes only safe declared titles and icons without changing grants or neural schemas", () => {
    const externalToolSchemas = new Map<string, ExternalToolSchema>();
    const facade = { externalToolSchemas } as unknown as BrainService;
    const schema: ExternalToolSchema = { id: "extension.fixture", actions: ["read"], inputSchema: { type: "object", properties: {} } };
    BrainService.prototype.registerExternalToolSchemas.call(facade, [schema]);
    const grant = { ...permission(schema.id), level: "auto" as const };
    const brain = { config: DEFAULT_CONFIG, toolPermissions: [grant] } as BrainDocument;
    const before = BrainService.prototype.neuralToolSchemas.call(facade, brain);
    BrainService.prototype.registerExternalToolSchemas.call(facade, [{
      ...schema, actionTitles: { read: "Read\n\u202Enote", hidden: "Not registered" },
      icon: builtin, actionIcons: { read: custom, invented: builtin }
    }]);
    const description = describeRegisteredTools("owner", [grant], {}, new Map(), externalToolSchemas).tools[0]!;
    expect(description).toMatchObject({ icon: builtin, actionTitles: { read: "Read note" }, actionIcons: { read: custom } });
    expect(description.actionTitles).not.toHaveProperty("hidden");
    expect(description.actionIcons).not.toHaveProperty("invented");
    const icon = description.actionIcons!.read!;
    if (icon.kind === "svg") icon.paths[0] = "M0 0";
    expect(externalToolSchemas.get(schema.id)!.actionIcons!.read).toEqual(custom);
    expect(externalToolSchemas.get(schema.id)!.actionTitles).toEqual({ read: "Read note" });
    expect(grant.level).toBe("auto");
    expect(BrainService.prototype.neuralToolSchemas.call(facade, brain)).toEqual(before);
    expect(JSON.stringify(before)).not.toMatch(/actionTitles|actionIcons/);
  });
  it("propagates static plugin action titles and icons without changing the action schema", async () => {
    const value = packageValue();
    const tool = value.manifest.tools[0]!;
    tool.icon = builtin;
    tool.actions[0]!.icon = custom;
    const registerExternalToolSchemas = vi.fn();
    const facade = {
      catalog: {
        list: async () => [{ enabled: true, pluginId: "fixture.icons", activeContentSha256: "a".repeat(64) }],
        package: async () => value
      },
      brain: { registerExternalToolSchemas, unregisterExternalToolSchemas: vi.fn() },
      registeredSchemas: new Set(), registered: new Map()
    };
    await (PluginService.prototype as unknown as { syncSchemas(this: unknown): Promise<void> }).syncSchemas.call(facade);
    expect(registerExternalToolSchemas).toHaveBeenCalledWith([expect.objectContaining({
      id: "plugin.fixture.icons.clock", actionTitles: { read: "Read clock" }, icon: builtin, actionIcons: { read: custom }
    })]);
    expect(tool.actions[0]!.inputSchema).toEqual({ type: "object" });
  });
  it("publishes dynamic action titles and icons without changing immutable runtime identities", async () => {
    const id = `extension.${"a".repeat(64)}`, hash = "b".repeat(64);
    const tool: PluginRuntimePublishedTool = {
      toolId: id, sourceSha256: hash,
      schema: { id, actions: ["read", "write"], pluginRuntimeSourceSha256: hash },
      definition: validateRuntimeTool({
        id: "local", title: "My app tool", description: "A custom tool", icon: custom, actions: [
          { id: "read", description: "Read stored notes", inputSchema: { type: "object", title: "Review notes" }, icon: builtin },
          { id: "write", description: "Save a note", inputSchema: { type: "object" } }
        ]
      })
    };
    const original = structuredClone(tool);
    const service = { registerExternalToolSchemas: vi.fn(), ensureToolPermission: vi.fn(async () => []) };
    await publishPluginRuntimeTools(service, "owner", [tool]);
    expect(service.registerExternalToolSchemas).toHaveBeenCalledWith([expect.objectContaining({
      actionTitles: { read: "Review notes", write: "Save a note" }, icon: custom, actionIcons: { read: builtin }
    })]);
    expect(tool).toEqual(original);
    for (const metadata of ["actionTitles", "icon", "actionIcons"]) expect(tool.schema).not.toHaveProperty(metadata);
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

/** Inert icon validation/registration; no brain, activation or network. */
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
});

describe("read-only current tool action metadata", () => {
  it("uses the permission metadata reader without loading a brain, querying a provider or granting Off tools", async () => {
    const listToolPermissions = vi.fn(async () => [{ toolId: "runtime.vm", label: "VM", level: "off" as const, updatedAt: "2026-10-13T00:00:00Z" }]);
    const get = vi.fn(async () => ({ config: DEFAULT_CONFIG }));
    const service = { repository: { get }, listToolPermissions, externalToolSchemas: new Map(),
      engine: { request() { throw new Error("No worker request allowed"); } } };
    const page = await BrainService.prototype.describeTools.call(service as unknown as BrainService, "brain-a");
    expect(get).toHaveBeenCalledExactlyOnceWith("brain-a", false);
    expect(listToolPermissions).toHaveBeenCalledExactlyOnceWith("brain-a");
    expect(page).toMatchObject({ brainId: "brain-a", tools: [{ id: "runtime.vm", source: "builtin", actions: expect.arrayContaining(["capabilities"]) }] });
    expect(page.tools[0]).not.toHaveProperty("grant");
  });
});
