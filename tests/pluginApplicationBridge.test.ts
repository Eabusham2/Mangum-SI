/** Shipped bridge/startup joins only. No window, enabled module, engine or brain. */
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { webcrypto } from "node:crypto";
import { runInNewContext } from "node:vm";
import { build } from "esbuild";
import { describe, expect, it, vi } from "vitest";
import { IPC } from "../src/shared/ipc";
import { REMOTE_HOST_RPC_CHANNELS } from "../src/main/remoteHostGateway";
import type { PluginApplicationApi } from "../src/shared/pluginApplication";
import { PluginApplicationService } from "../src/main/pluginApplicationService";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

describe("full application extension joins", () => {
  it("executes the actual preload with explicit identity-bound application calls and no eager code execution", async () => {
    const output = await build({ entryPoints: [resolve("src/preload/index.ts")], bundle: true, write: false,
      platform: "browser", format: "cjs", external: ["electron"], logLevel: "silent" });
    const source = output.outputFiles![0]!.text;
    const expose = (main: boolean) => {
      const exposed: Record<string, unknown> = {}, invoke = vi.fn(async () => null);
      const electron = { contextBridge: { exposeInMainWorld: (name: string, value: unknown) => { exposed[name] = value; } },
        ipcRenderer: { invoke, on: vi.fn(), removeListener: vi.fn(), send: vi.fn() }, webUtils: { getPathForFile: vi.fn() } };
      runInNewContext(source, { require: (name: string) => { expect(name).toBe("electron"); return electron; },
        process: { isMainFrame: main, argv: [] }, crypto: webcrypto, navigator: { geolocation: { watchPosition: vi.fn(), clearWatch: vi.fn() } },
        window: { addEventListener: vi.fn() }, console: { error: vi.fn(), warn: vi.fn() } }, { timeout: 1000 });
      return { api: (exposed.omni as { pluginApplication?: PluginApplicationApi } | undefined)?.pluginApplication, exposed, invoke };
    };
    const host = expose(true), hash = "a".repeat(64);
    expect(host.invoke).not.toHaveBeenCalled();
    const configuration = { pluginId: "local.extension", contentSha256: hash, expectedRevision: 0, selections: [] };
    const action = { pluginId: "local.extension", contentSha256: hash, moduleId: "main", action: "connect", args: { host: "owned" } };
    await host.api!.inspect("local.extension", hash); await host.api!.configure(configuration); await host.api!.invoke(action);
    await host.api!.revoke("local.extension", hash, 1); await host.api!.reset!({ expectedRecoveryToken: hash });
    expect(host.invoke.mock.calls).toEqual([[IPC.pluginApplication.inspect, "local.extension", hash], [IPC.pluginApplication.configure, configuration],
      [IPC.pluginApplication.invoke, action], [IPC.pluginApplication.revoke, "local.extension", hash, 1], [IPC.pluginApplication.reset, { expectedRecoveryToken: hash }]]);
    expect(expose(false).exposed).toEqual({});
  });
  it("binds actual app services after hosting is ready and before the first bootstrap window", async () => {
    const source = await readFile(resolve("src/main/index.ts"), "utf8");
    const hosting = source.indexOf("remoteHostingRuntime = await initializeRemoteHosting"), application = source.indexOf("pluginApplicationRuntime = new PluginApplicationService"),
      window = source.indexOf("mainWindow = await createWindow();", application);
    expect(hosting).toBeGreaterThan(0); expect(application).toBeGreaterThan(hosting); expect(window).toBeGreaterThan(application);
    expect(source).toContain('join(deviceDataRoot, "application-addons", "settings.json")');
    for (const key of ["engine, brains: service", "remoteHosting: remoteHostingRuntime?.service", "resources: resourcePlanner", "windows: BrowserWindow"])
      expect(source.slice(application, window)).toContain(key);
    expect(source).toContain('app.on("browser-window-created", created)');
    expect(source).toContain("await pluginApplicationRuntime?.close()");
    expect(source).toContain("registerPluginApplicationIpc({ ipc: ipcMain, requireTrustedSender, service: pluginApplicationRuntime })");
    for (const channel of Object.values(IPC.pluginApplication)) expect(REMOTE_HOST_RPC_CHANNELS.has(channel)).toBe(true);
  });
  it("does not load globally enabled package source at startup when no application modules were selected", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-application-off-"));
    const plugins = { list: vi.fn(async () => []), package: vi.fn(async () => { throw new Error("Dormant source must not be loaded"); }), onEvent: vi.fn(() => () => {}) };
    const host = new PluginApplicationService({ plugins, statePath: join(root, "private", "settings.json"), services: {} });
    try { await host.initialize(); expect(plugins.list).not.toHaveBeenCalled(); expect(plugins.package).not.toHaveBeenCalled(); }
    finally { await host.close(); await rm(root, { recursive: true, force: true }); }
  });
});
