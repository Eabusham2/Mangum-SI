import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PluginCatalog } from "../src/main/pluginCatalog";
import { PluginService } from "../src/main/pluginService";
import { ModelToolService, ModelToolPublicationError } from "../src/main/modelToolService";
import { modelToolDelegatedExample, modelToolJavascriptExample } from "../src/shared/modelToolAuthoring";
import { pluginToolId, type OmniPluginPackage } from "../src/shared/plugins";
import { runtimeHash, runtimeJson } from "../src/main/pluginRuntimeValidation";
import type { PluginRuntimeActivationRequest, PluginRuntimePublishedTool, PluginRuntimeSession } from "../src/shared/pluginRuntime";
import type { ToolPermissionRecord } from "../src/shared/types";

// Real temporary catalog/policy metadata; runtime/code/brain/provider work is
// deliberately inert. No authored JavaScript/Python/Main code is executed.
const roots: string[] = [];
afterEach(async () => { vi.restoreAllMocks(); for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
type Result = { pluginId: string; contentSha256: string; registeredToolIds: string[]; enabled: boolean; instanceEnabled: boolean;
  activeSource: boolean; runtimeModules: Array<{ id: string; registration: string; registeredToolIds: string[] }> };
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-model-tool-service-")); roots.push(root);
  const catalog = new PluginCatalog(join(root, "catalog"));
  let revision = 1;
  const records = new Map<string, ToolPermissionRecord[]>([["brain", [{ toolId: "studio.tools", label: "Tool maker", level: "ask", revision,
    updatedAt: "2030-01-01T00:00:00Z" }]]]);
  const schemas = new Map<string, unknown>();
  const permissions = vi.fn(async (id: string) => structuredClone(records.get(id) ?? []));
  const ensure = vi.fn(async (id: string, toolId: string, level: "ask", _request: string, label: string) => {
    const rows = records.get(id) ?? [];
    if (!rows.some(row => row.toolId === toolId)) rows.push({ toolId, level, label, revision: ++revision, updatedAt: "2030-01-01T00:00:00Z" });
    records.set(id, rows); return structuredClone(rows);
  });
  const brain = { listToolPermissions: permissions, setToolPermission: vi.fn(async () => { throw new Error("Model path must not rewrite grants"); }),
    registerExternalToolSchemas: vi.fn((values: Array<{ id: string }>) => values.forEach(value => schemas.set(value.id, value))),
    unregisterExternalToolSchemas: vi.fn((ids: string[]) => ids.forEach(id => schemas.delete(id))) };
  const plugins = new PluginService(catalog, brain as never); await plugins.initialize();
  const sessions: PluginRuntimeSession[] = [], published = new Map<string, PluginRuntimePublishedTool>();
  const runtime = {
    activate: vi.fn(async (request: PluginRuntimeActivationRequest): Promise<PluginRuntimeSession> => {
      const entry = (await catalog.list()).find(row => row.pluginId === request.pluginId)!;
      const access = (await catalog.instance(request.brainId, request.pluginId))!;
      expect(request.expectedCatalogRevision).toBe(entry.revision); expect(request.expectedInstanceRevision).toBe(access.revision);
      const session: PluginRuntimeSession = { format: "omni-plugin-runtime-session", version: 1, ...request,
        sessionId: `inert-session-${sessions.length}`, state: "active", catalogRevision: entry.revision,
        instanceRevision: access.revision, startedAt: "2030-01-01T00:00:00Z" };
      sessions.push(session);
      if (request.moduleId === "text-tools") {
        const definition = { id: "inert-tool", title: "Inert tool", description: "Fixture registration only",
          actions: [{ id: "read", description: "Inert result", inputSchema: { type: "object" } }] };
        const toolId = `extension.${runtimeHash(runtimeJson({ brainId: request.brainId, pluginId: request.pluginId,
          moduleId: request.moduleId, contentSha256: request.contentSha256, definition }))}`;
        published.set(toolId, { toolId, definition, sourceSha256: "a".repeat(64),
          schema: { id: toolId, actions: ["read"], pluginRuntimeSourceSha256: "a".repeat(64) } });
        await ensure(request.brainId, toolId, "ask", "fixture-publish", definition.title);
      }
      return structuredClone(session);
    }),
    list: vi.fn(async (_id: string, _page?: { afterRowid?: number }) => ({ sessions: structuredClone(sessions), total: sessions.length })),
    stop: vi.fn(async (_id: string, sessionId: string) => {
      const session = sessions.find(row => row.sessionId === sessionId)!; session.state = "stopped"; published.clear(); return structuredClone(session);
    }),
    hasTool: vi.fn((id: string) => published.has(id)), describeTool: vi.fn((id: string) => published.get(id))
  };
  const checkResources = vi.fn(async (_id: string, _bytes: number, _purpose: string) => undefined);
  const reserveWrite = vi.fn(async (_root: string, _bytes: number) => undefined);
  const options = { plugins, runtime, brainRoot: async (id: string) => join(root, id), checkResources, reserveWrite, permissions, ensurePermission: ensure };
  const service = new ModelToolService(options), current = vi.fn(async () => undefined);
  const execute = (action: string, args: Record<string, unknown>, signal = new AbortController().signal) =>
    service.execute("brain", action, args, "fixture-request", signal, current);
  return { root, catalog, plugins, runtime, service, options, records, schemas, brain, ensure, current, execute, checkResources, reserveWrite, sessions };
}

describe("reviewed model tool additions through the existing package runtime", () => {
  it("prepares inert deterministic brain-owned immutable source and never installs before approval", async () => {
    const f = await fixture(), input = modelToolDelegatedExample();
    const before = JSON.stringify(input);
    const review = await f.service.prepare("brain", { package: input });
    expect(await f.catalog.list()).toEqual([]); expect(f.runtime.activate).not.toHaveBeenCalled();
    expect(review.kind).toBe("model-tool-addition"); expect(review.pluginId).not.toBe(input.manifest.id);
    expect(review.package.manifest.version).toBe("1.0.0"); expect(review.activationStartsCode).toBe(false);
    expect((await f.service.prepare("brain", { package: review.package })).pluginId).toBe(review.pluginId);
    expect((await f.service.prepare("other-brain", { package: input })).pluginId).not.toBe(review.pluginId);
    expect(JSON.stringify(input)).toBe(before);
  });

  it("publishes delegated tools as Ask without raising existing Off or underlying host access", async () => {
    const f = await fixture(), input = modelToolDelegatedExample();
    const review = await f.service.prepare("brain", { package: input });
    const id = pluginToolId(review.pluginId, input.manifest.tools[0]!.id);
    f.records.get("brain")!.push({ toolId: id, label: "User Off", level: "off", revision: 7, updatedAt: "2030-01-01T00:00:00Z" },
      { toolId: "system.time", label: "Host clock", level: "off", revision: 8, updatedAt: "2030-01-01T00:00:00Z" });
    const result = await f.execute("create", { package: input }) as Result;
    expect(result.registeredToolIds).toEqual([id]); expect(f.schemas.has(id)).toBe(true);
    expect(f.records.get("brain")!.find(row => row.toolId === id)?.level).toBe("off");
    expect(f.records.get("brain")!.find(row => row.toolId === "system.time")?.level).toBe("off");
    expect(f.brain.setToolPermission).not.toHaveBeenCalled(); expect(f.runtime.activate).not.toHaveBeenCalled();
    expect(f.checkResources).toHaveBeenCalled(); expect(f.reserveWrite).toHaveBeenCalled(); expect(f.current.mock.calls.length).toBeGreaterThan(5);
  });

  it("accepts the full existing SDK while keeping privileged modules unselected and reporting actual dynamic registration", async () => {
    const f = await fixture(), input = modelToolJavascriptExample();
    input.manifest.panels.push({ id: "inert-panel", title: "Inert UI", html: "<p>Inert UI</p>" });
    input.manifest.themes.push({ id: "inert-theme", title: "Inert theme", tokens: { "--inert-color": "#123456" } });
    input.manifest.trainingFormats.push({ id: "inert-format", title: "Inert format", description: "Declaration only",
      extensions: ["inert"], mediaTypes: ["application/x-inert"], parser: "declaration-only" });
    input.manifest.backendModules = [{ id: "inert-native", title: "Inert native declaration", description: "Never executed",
      language: "python", source: "raise RuntimeError('must remain dormant')", settingsSchema: { type: "object", additionalProperties: false }, defaults: {} }];
    input.manifest.applicationModules = [{ id: "inert-main", title: "Inert Main declaration", description: "Never executed",
      language: "javascript", source: "throw new Error('must remain dormant');" }];
    input.manifest.runtimeModules!.push({ id: "pending-tools", title: "No tools yet", description: "May publish later",
      script: "globalThis.omniRuntime.onActivate(() => undefined);", dynamicTools: true, events: ["clock.tick"],
      ui: { kinds: ["panel"], slots: ["tools"] } });
    const review = await f.service.prepare("brain", { package: input });
    expect(review.activationStartsCode).toBe(true); expect(review.privilegedModules?.map(row => row.kind)).toEqual(["backend", "application"]);
    const result = await f.execute("create", { package: input }) as Result & { privilegedModulesStarted: boolean; nativeLearningWaited: boolean;
      installedFeatures: { panels: unknown[]; themes: unknown[]; trainingFormats: unknown[] } };
    expect(result.privilegedModulesStarted).toBe(false); expect(result.nativeLearningWaited).toBe(false);
    expect(result.installedFeatures.panels).toHaveLength(1); expect(result.installedFeatures.themes).toHaveLength(1);
    expect(result.installedFeatures.trainingFormats).toHaveLength(1);
    expect(f.runtime.activate.mock.calls.map(([request]) => request.moduleId)).toEqual(["text-tools", "pending-tools"]);
    expect(result.registeredToolIds).toHaveLength(1); expect(result.registeredToolIds[0]).toMatch(/^extension\.[a-f0-9]{64}$/);
    expect(result.runtimeModules.find(row => row.id === "text-tools")?.registration).toBe("observed");
    expect(result.runtimeModules.find(row => row.id === "pending-tools")?.registration).toBe("pending-or-no-tools-published");
    expect(result.runtimeModules.find(row => row.id === "pending-tools")?.registeredToolIds).toEqual([]);
    const installed = await f.catalog.package(result.pluginId, result.contentSha256);
    expect(installed.manifest.trainingFormats).toHaveLength(1); expect(installed.manifest.panels).toHaveLength(1);
    expect(installed.manifest.backendModules?.[0]?.source).toContain("must remain dormant");
  });

  it("never adopts a manual collision or another brain's private model-package marker", async () => {
    const f = await fixture(), input = modelToolDelegatedExample();
    const review = await f.service.prepare("brain", { package: input });
    await f.catalog.install(review.package, "manual fixture");
    await expect(f.execute("create", { package: input })).rejects.toThrow(/manual|another publication/);
    expect(await f.catalog.ownsModelTool("brain", review.pluginId, review.contentSha256)).toBe(false);
    await expect(f.service.prepare("other", { pluginId: review.pluginId, contentSha256: review.contentSha256 }, "activate")).rejects.toThrow(/does not own/);
    expect(f.runtime.activate).not.toHaveBeenCalled();
  });

  it("preserves disabled access on repeated create and requires enabled exact-owned revisions for activate", async () => {
    const f = await fixture(), input = modelToolJavascriptExample();
    const result = await f.execute("create", { package: input }) as Result;
    const access = (await f.catalog.instance("brain", result.pluginId))!;
    const entry = (await f.catalog.list()).find(row => row.pluginId === result.pluginId)!;
    await f.plugins.setModelToolInstanceAccess({ ...access, enabled: false, requestId: "user-off" },
      { catalogRevision: entry.revision, instanceRevision: access.revision });
    const calls = f.runtime.activate.mock.calls.length;
    const repeated = await f.execute("create", { package: input }) as Result;
    expect(repeated.instanceEnabled).toBe(false); expect(f.runtime.activate).toHaveBeenCalledTimes(calls);
    await expect(f.execute("activate", { pluginId: result.pluginId, contentSha256: result.contentSha256 })).rejects.toThrow(/already be enabled/);
  });

  it("lists an old immutable owned package as stale after a user edit rather than blocking other packages", async () => {
    const f = await fixture();
    const first = await f.execute("create", { package: modelToolDelegatedExample() }) as Result;
    const second = await f.execute("create", { package: modelToolJavascriptExample() }) as Result;
    const value = await f.catalog.package(first.pluginId, first.contentSha256);
    value.manifest.version = "2.0.0"; value.manifest.description = "Explicit newer user edit";
    const edited = await f.plugins.edit(first.pluginId, first.contentSha256, value);
    await f.plugins.activate(first.pluginId, edited.contentSha256);
    const listed = await f.execute("list", {}) as { packages: Array<Result & { state: string }> };
    expect(listed.packages).toHaveLength(2);
    expect(listed.packages.find(row => row.pluginId === first.pluginId)).toMatchObject({ activeSource: false,
      state: "superseded-by-user-edit", registeredToolIds: [] });
    expect(listed.packages.find(row => row.pluginId === second.pluginId)?.activeSource).toBe(true);
  });

  it("retains an actual installation receipt if schema synchronization fails after the catalog transaction", async () => {
    const f = await fixture(), input = modelToolDelegatedExample();
    vi.spyOn(f.plugins, "installModelTool").mockImplementationOnce(async (brain, value, label) => {
      await f.catalog.installModelTool(brain, value, label); throw new Error("inert post-commit schema failure");
    });
    const error = await f.execute("create", { package: input }).catch(value => value as ModelToolPublicationError);
    expect(error).toBeInstanceOf(ModelToolPublicationError);
    expect((error as ModelToolPublicationError).output).toMatchObject({ installed: true, complete: false });
    expect(await f.catalog.modelTools("brain")).toHaveLength(1); expect(f.runtime.activate).not.toHaveBeenCalled();
  });

  it("checks Stop/current authority between publication awaits and closes only its exact new instance slot", async () => {
    const f = await fixture(), input = modelToolDelegatedExample();
    const stop = new AbortController();
    f.ensure.mockImplementationOnce(async () => { stop.abort(new Error("fixture stopped")); return []; });
    const error = await f.execute("create", { package: input }, stop.signal).catch(value => value as ModelToolPublicationError);
    expect(error).toBeInstanceOf(ModelToolPublicationError);
    const marker = (await f.catalog.modelTools("brain"))[0]!;
    expect((await f.catalog.instance("brain", marker.pluginId))?.enabled).toBe(false);
    expect(f.runtime.activate).not.toHaveBeenCalled();
  });
});
