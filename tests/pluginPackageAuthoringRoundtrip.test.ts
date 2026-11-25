/** Real package/storage operations only: no plugin code, AI worker or brain is run. */
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PluginCatalog, canonicalPluginPackage } from "../src/main/pluginCatalog";
import { addPluginBackendStarter, PLUGIN_BACKEND_STARTERS } from "../src/renderer/src/pluginBackendDraft";
import { addApplicationStarter, APPLICATION_STARTERS } from "../src/renderer/src/pluginApplicationDraft";
import { addPluginModuleStarter, newPluginAuthoringPackage, PLUGIN_MODULE_STARTERS,
  readPluginAuthoringPackage } from "../src/renderer/src/pluginModuleDraft";
import { IPC } from "../src/shared/ipc";
import type { OmniApi } from "../src/shared/types";

const bridge = vi.hoisted(() => ({ expose: vi.fn(), on: vi.fn(), off: vi.fn(), invoke: vi.fn() }));
vi.mock("electron", () => ({
  contextBridge: { exposeInMainWorld: bridge.expose },
  ipcRenderer: { on: bridge.on, removeListener: bridge.off, invoke: bridge.invoke },
  webUtils: { getPathForFile: vi.fn() }
}));
import "../src/preload/index";

function combinedPackage() {
  let value = newPluginAuthoringPackage();
  for (const starter of PLUGIN_MODULE_STARTERS) value = addPluginModuleStarter(value, starter.id).packageValue;
  for (const starter of PLUGIN_BACKEND_STARTERS) value = addPluginBackendStarter(value, starter.id).packageValue;
  for (const starter of APPLICATION_STARTERS) value = addApplicationStarter(value, starter.id).packageValue;
  // Any accidental execution during authoring, import or export must fail this check.
  value.manifest.runtimeModules![0]!.script = 'throw new Error("Package source must remain inert while editing or sharing.");';
  value.manifest.backendModules![0]!.source = 'raise RuntimeError("Package source must remain inert while editing or sharing.")';
  value.manifest.applicationModules![0]!.source = 'throw new Error("Application source must remain inert while editing or sharing.");';
  return value;
}

describe("manual plugin creation, paste and package sharing", () => {
  const directories: string[] = [];
  afterEach(async () => {
    await Promise.all(directories.splice(0).map(directory => rm(directory, { recursive: true, force: true })));
    bridge.invoke.mockClear();
  });

  async function store() {
    const directory = await mkdtemp(join(tmpdir(), "omni-plugin-authoring-roundtrip-"));
    directories.push(directory);
    const catalog = new PluginCatalog(join(directory, "plugins"));
    await catalog.initialize();
    return { directory, catalog };
  }

  it("round trips pasted complete packages with every app starter without executing source", async () => {
    const { directory, catalog } = await store();
    const pasted = readPluginAuthoringPackage(JSON.stringify(combinedPackage(), null, 2));
    const installed = await catalog.install(pasted, "Pasted plugin package");
    expect(installed.entry.enabled).toBe(false);
    expect(installed.package.manifest.runtimeModules).toHaveLength(PLUGIN_MODULE_STARTERS.length);
    expect(installed.package.manifest.backendModules).toHaveLength(PLUGIN_BACKEND_STARTERS.length);
    expect(installed.package.manifest.applicationModules).toHaveLength(APPLICATION_STARTERS.length);
    const file = join(directory, "my-plugin.omni-plugin");
    await catalog.exportFile(installed.entry.pluginId, file, installed.contentSha256);

    const destination = new PluginCatalog(join(directory, "another-installation"));
    await destination.initialize();
    const imported = await destination.importFile(file);
    expect(imported.contentSha256).toBe(installed.contentSha256);
    expect(imported.package).toEqual(installed.package);
    expect(imported.entry.enabled).toBe(false);
    expect(await destination.instance("some-brain", imported.entry.pluginId)).toBeNull();
    expect(canonicalPluginPackage(JSON.parse(await readFile(file, "utf8"))).sha256).toBe(installed.contentSha256);
  });

  it("exports the edited version explicitly without replacing or starting the active version", async () => {
    const { directory, catalog } = await store();
    const first = await catalog.install(combinedPackage(), "Plugin maker");
    const draft = structuredClone(first.package);
    draft.manifest.version = "1.1.0";
    draft.manifest.name = "My edited plugin";
    const edited = await catalog.edit(first.entry.pluginId, first.contentSha256,
      readPluginAuthoringPackage(JSON.stringify(draft)));
    expect(edited.entry.activeContentSha256).toBe(first.contentSha256);
    expect(edited.package.parentSha256).toBe(first.contentSha256);
    expect(edited.entry.enabled).toBe(false);
    const file = join(directory, "edited.omni-plugin");
    await catalog.exportFile(edited.entry.pluginId, file, edited.contentSha256);
    const reimported = await catalog.importFile(file);
    expect(reimported.contentSha256).toBe(edited.contentSha256);
    expect(reimported.package.manifest.name).toBe("My edited plugin");
    expect(reimported.package.parentSha256).toBe(first.contentSha256);
    expect((await catalog.list())[0]!.activeContentSha256).toBe(first.contentSha256);
  });

  it("routes file import, pasted packages, edits and exports through the existing typed preload API", async () => {
    const api = bridge.expose.mock.calls.find(([name]) => name === "omni")?.[1] as OmniApi;
    const pasted = readPluginAuthoringPackage(JSON.stringify(combinedPackage()));
    const hash = "a".repeat(64);
    await api.plugins.installFile();
    await api.plugins.installPackage(pasted, "Pasted package");
    await api.plugins.edit("my.plugin", hash, pasted);
    await api.plugins.exportFile("my.plugin", hash);
    expect(bridge.invoke.mock.calls).toEqual([
      [IPC.plugins.installFile],
      [IPC.plugins.installPackage, pasted, "Pasted package"],
      [IPC.plugins.edit, "my.plugin", hash, pasted],
      [IPC.plugins.exportFile, "my.plugin", hash]
    ]);
  });
});
