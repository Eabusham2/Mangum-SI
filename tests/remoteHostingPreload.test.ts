import { afterEach, describe, expect, it, vi } from "vitest";
import { IPC } from "../src/shared/ipc";
import type { OmniApi } from "../src/shared/types";
import { REMOTE_HOST_CLIENT_ARGUMENT } from "../src/shared/remoteHosting";
const bridge = vi.hoisted(() => ({ expose: vi.fn(), invoke: vi.fn(async () => undefined), on: vi.fn(), removeListener: vi.fn(), location: vi.fn(() => vi.fn()) }));
vi.mock("electron", () => ({ contextBridge: { exposeInMainWorld: bridge.expose },
  ipcRenderer: { invoke: bridge.invoke, on: bridge.on, removeListener: bridge.removeListener }, webUtils: { getPathForFile: vi.fn() } }));
vi.mock("../src/preload/locationBridge", () => ({ installLocationBridge: bridge.location }));
const originalArgs = process.argv, mainFrame = Object.getOwnPropertyDescriptor(process, "isMainFrame");
afterEach(() => {
  process.argv = originalArgs;
  if (mainFrame) Object.defineProperty(process, "isMainFrame", mainFrame); else delete (process as unknown as Record<string, unknown>).isMainFrame;
  vi.unstubAllGlobals(); vi.clearAllMocks(); vi.resetModules();
});
async function load(hosted: boolean): Promise<OmniApi> {
  process.argv = [...originalArgs, ...(hosted ? [REMOTE_HOST_CLIENT_ARGUMENT] : [])];
  Object.defineProperty(process, "isMainFrame", { configurable: true, value: true });
  vi.stubGlobal("window", { addEventListener: vi.fn() }); vi.stubGlobal("navigator", { geolocation: {} });
  await import("../src/preload/index"); return bridge.expose.mock.calls.find(call => call[0] === "omni")![1] as OmniApi;
}
describe("host-bound existing renderer bridge (no Electron or brain)", () => {
  it("preserves direct local brain/resource/window calls and existing local sensor adapter", async () => {
    const api = await load(false);
    await api.brain.get("local-owner"); await api.catalog.hardwareProfile(); await api.window.platform();
    expect(bridge.invoke.mock.calls).toEqual([[IPC.brain.get, "local-owner"], [IPC.catalog.hardwareProfile], [IPC.window.platform]]);
    expect(bridge.location).toHaveBeenCalledOnce();
  });
  it("routes every hosted operational call to its immutable main-owned transport, not local compute", async () => {
    const api = await load(true); const plan = { brainId: "server-owner" } as Parameters<OmniApi["catalog"]["resourcePlan"]>[0];
    await api.brain.get("server-owner"); await api.catalog.hardwareProfile(); await api.catalog.resourcePlan(plan);
    expect(bridge.invoke.mock.calls).toEqual([[IPC.remoteHosting.invoke, IPC.brain.get, ["server-owner"]],
      [IPC.remoteHosting.invoke, IPC.catalog.hardwareProfile, []], [IPC.remoteHosting.invoke, IPC.catalog.resourcePlan, [plan]]]);
    expect(bridge.location).not.toHaveBeenCalled();
  });
  it("keeps native window controls and private-profile management on the connecting desktop", async () => {
    const api = await load(true); await api.window.platform(); await api.remoteHosting!.context(); await api.remoteHosting!.list();
    expect(bridge.invoke.mock.calls).toEqual([[IPC.remoteHosting.window, IPC.window.platform, []], [IPC.remoteHosting.context], [IPC.remoteHosting.list]]);
  });
  it("uses existing event channels and explicitly unsubscribes without changing a remote job", async () => {
    const api = await load(true), listener = vi.fn(); const stop = api.remoteHosting!.onConnection!(listener);
    const wrapped = bridge.on.mock.calls.find(call => call[0] === IPC.remoteHosting.connection)![1];
    wrapped({}, { connected: false, hostName: "Server" }); expect(listener).toHaveBeenCalledWith({ connected: false, hostName: "Server" });
    stop(); expect(bridge.removeListener).toHaveBeenCalledWith(IPC.remoteHosting.connection, wrapped); expect(bridge.invoke).not.toHaveBeenCalled();
  });
});
