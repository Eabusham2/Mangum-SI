/** Actual Main/catalog/delegation join with inert permissions and clock. No brain, VM, authored code or provider. */
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PluginCatalog } from "../src/main/pluginCatalog";
import { PluginService } from "../src/main/pluginService";
import { ModelToolService } from "../src/main/modelToolService";
import { ToolExecutor } from "../src/main/toolExecutor";
import { ClockService } from "../src/main/clockService";
import { modelToolDelegatedExample } from "../src/shared/modelToolAuthoring";
import { pluginToolId } from "../src/shared/plugins";
import type { BrainService, RuntimeJobManager } from "../src/main/brainService";
import type { ToolInvocation, ToolPermissionLevel, ToolPermissionRecord } from "../src/shared/types";

const brainId = "publication-owner", at = "2026-11-18T10:00:00.000Z";
const roots: string[] = [], executors: ToolExecutor[] = [], pluginsToSettle: PluginService[] = [];
afterEach(async () => {
  for (const executor of executors.splice(0)) executor.cancel(brainId);
  for (const plugins of pluginsToSettle.splice(0)) await plugins.settleSemanticLearning();
  for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true });
});
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-model-tool-publication-")); roots.push(root);
  const brainDirectory = (id: string) => join(root, id); await mkdir(brainDirectory(brainId));
  let revision = 0;
  const permissions = new Map<string, ToolPermissionRecord>();
  const listeners = new Set<Parameters<BrainService["onToolPermissionChanged"]>[0]>();
  const schemas = new Map<string, unknown>();
  const list = async () => structuredClone([...permissions.values()]);
  const setPermission = (toolId: string, level: ToolPermissionLevel) => {
    const row: ToolPermissionRecord = { toolId, label: toolId, level, revision: ++revision, updatedAt: at };
    permissions.set(toolId, row); for (const listener of listeners) listener({ brainId, toolId, level, revision }); return row;
  };
  setPermission("studio.tools", "full"); setPermission("system.time", "full");
  const authority = {
    registerExternalToolSchemas: vi.fn<BrainService["registerExternalToolSchemas"]>(values => { for (const value of values) schemas.set(value.id, structuredClone(value)); }),
    unregisterExternalToolSchemas: vi.fn<BrainService["unregisterExternalToolSchemas"]>(ids => { for (const id of ids) schemas.delete(id); }),
    listToolPermissions: vi.fn<BrainService["listToolPermissions"]>(list),
    setToolPermission: vi.fn<BrainService["setToolPermission"]>(async (_owner, id, level) => { setPermission(id, level); return list(); })
  };
  const service = { ...authority, repository: { brainDirectory },
    onToolPermissionChanged: (listener: Parameters<BrainService["onToolPermissionChanged"]>[0]) => { listeners.add(listener); return () => { listeners.delete(listener); }; },
    authorizeInlineImagination: vi.fn(async () => undefined), queueCompletedToolExecution: vi.fn(async () => undefined)
  } as unknown as BrainService;
  const catalog = new PluginCatalog(join(root, "plugins")), plugins = new PluginService(catalog, authority); pluginsToSettle.push(plugins); await plugins.initialize();
  const runtime = { activate: vi.fn(async () => { throw new Error("Delegated fixture must never start authored code"); }),
    stop: vi.fn(async () => { throw new Error("No authored session exists"); }), list: vi.fn(async () => ({ sessions: [], total: 0 })),
    hasTool: vi.fn(() => false), describeTool: vi.fn(() => undefined) };
  const authoring = new ModelToolService({ plugins, runtime, brainRoot: brainDirectory,
    checkResources: vi.fn(async () => undefined), reserveWrite: vi.fn(async () => undefined), permissions: list,
    ensurePermission: async (_owner, id, level, _request, label) => { if (!permissions.has(id)) { const row = setPermission(id, level); row.label = label; } return list(); } });
  const clock = new ClockService({ brainDirectory: async id => brainDirectory(id),
    source: { wallMs: () => Date.parse(at), monotonicMs: () => 0, sessionId: "inert-fixed-clock" },
    authority: async () => ({ enabled: true, revision: "a".repeat(64) }), loaded: async () => false, busy: () => false, admissionOpen: () => true,
    turnStatus: async () => ({ state: "absent" }), wake: async () => { throw new Error("No native wake in this fixture"); },
    notify: () => { throw new Error("No notification in this fixture"); } });
  const clockExecute = vi.spyOn(clock, "execute");
  const executor = new ToolExecutor(service, {} as RuntimeJobManager, undefined,
    { execute: vi.fn(async () => { throw new Error("No device input in this fixture"); }) }, undefined, undefined, plugins);
  executors.push(executor); executor.setClockService(clock); executor.setModelToolService(authoring);
  vi.spyOn(executor as unknown as { audit(): Promise<void> }, "audit").mockResolvedValue(undefined);
  return { root, catalog, plugins, runtime, permissions, schemas, executor, clockExecute, setPermission };
}

describe("host-only approved model tool publication", () => {
  it("adds an Ask permission/schema only after approval, then enforces both custom and delegated permissions", async () => {
    const f = await fixture(), invocation: ToolInvocation = { brainId, toolId: "studio.tools", action: "create", arguments: { package: modelToolDelegatedExample() } };
    const pending = await f.executor.execute(invocation);
    expect(pending.state).toBe("approval-required"); expect(await f.catalog.list()).toEqual([]);
    expect(f.schemas.size).toBe(0); expect(f.clockExecute).not.toHaveBeenCalled();
    const added = await f.executor.execute({ ...invocation, approvalToken: pending.approvalToken });
    expect(added.state, added.error).toBe("complete");
    const publication = added.output as { pluginId: string; contentSha256: string; registeredToolIds: string[]; privilegedModulesStarted: boolean };
    const id = pluginToolId(publication.pluginId, "date-reader");
    expect(publication.registeredToolIds).toEqual([id]); expect(publication.privilegedModulesStarted).toBe(false);
    expect(f.permissions.get(id)?.level).toBe("ask"); expect(f.schemas.has(id)).toBe(true);
    expect(await f.catalog.ownsModelTool(brainId, publication.pluginId, publication.contentSha256)).toBe(true);
    expect(f.runtime.activate).not.toHaveBeenCalled(); expect(f.clockExecute).not.toHaveBeenCalled();
    const use: ToolInvocation = { brainId, toolId: id, action: "now", arguments: {} }, ask = await f.executor.execute(use);
    expect(ask.state).toBe("approval-required"); expect(f.clockExecute).not.toHaveBeenCalled();
    const used = await f.executor.execute({ ...use, approvalToken: ask.approvalToken });
    expect(used.state, used.error).toBe("complete"); expect(used.output).toMatchObject({ utc: at }); expect(f.clockExecute).toHaveBeenCalledTimes(1);
    f.setPermission(id, "off");
    expect(await f.executor.execute(use)).toMatchObject({ state: "failed" });
    const again = await f.executor.execute(invocation);
    expect(again.state).toBe("approval-required");
    expect(await f.executor.execute({ ...invocation, approvalToken: again.approvalToken })).toMatchObject({ state: "complete" });
    expect(f.permissions.get(id)?.level).toBe("off"); // Re-adding never resets a human choice.
    f.setPermission(id, "full"); f.setPermission("system.time", "off");
    expect(await f.executor.execute(use)).toMatchObject({ state: "failed" }); expect(f.clockExecute).toHaveBeenCalledTimes(1);
  });

  it("publishes through a real manual plugin delegate without global catalog revision self-invalidation", async () => {
    const f = await fixture(), target = modelToolDelegatedExample(), wrapper = modelToolDelegatedExample();
    wrapper.manifest.id = "manual-creator-wrapper"; wrapper.manifest.name = "Manual creation wrapper";
    wrapper.manifest.capabilities = [{ toolId: "studio.tools", actions: ["create"], reason: "Request exact human Add review." }];
    wrapper.manifest.tools = [{ id: "author", title: "Request addition", description: "Delegate an approved tool addition.", actions: [{ id: "create",
      inputSchema: { type: "object", additionalProperties: false }, delegate: { toolId: "studio.tools", action: "create", arguments: { forward: [], constants: { package: target } } } }] }];
    const installed = await f.plugins.installPackage(wrapper), enabled = await f.plugins.setEnabled(wrapper.manifest.id, true, installed.contentSha256, installed.entry.revision);
    const outerId = pluginToolId(wrapper.manifest.id, "author");
    await f.plugins.setInstanceAccess({ brainId, pluginId: wrapper.manifest.id, contentSha256: installed.contentSha256, enabled: true,
      capabilities: [{ toolId: "studio.tools", actions: ["create"], enabled: true }], toolPermissions: [{ toolId: outerId, level: "full" }], requestId: "enable-wrapper" });
    const outer: ToolInvocation = { brainId, toolId: outerId, action: "create", arguments: {} }, pending = await f.executor.execute(outer);
    expect(pending).toMatchObject({ state: "approval-required", output: { kind: "model-tool-addition", pluginReview: { resolved: { toolId: "studio.tools" } } } });
    expect(await f.catalog.list()).toHaveLength(1);
    const added = await f.executor.execute({ ...outer, approvalToken: pending.approvalToken });
    expect(added.state, added.error).toBe("complete"); expect(await f.catalog.list()).toHaveLength(2);
    expect((await f.catalog.list()).find(entry => entry.pluginId === wrapper.manifest.id)?.revision).toBe(enabled.revision);
    expect(f.runtime.activate).not.toHaveBeenCalled(); expect(f.clockExecute).not.toHaveBeenCalled();
  });
});
