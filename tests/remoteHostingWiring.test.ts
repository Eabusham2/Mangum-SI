import { readFileSync } from "node:fs";
import { describe, expect, it, vi } from "vitest";
import { createRemoteHostWindow } from "../src/main/remoteHostWindow";
import { PLUGIN_INTERACTIVE_PANEL_SCHEME } from "../src/shared/pluginInteractivePanels";

const protocolAdapters = vi.hoisted(() => new Map<string, (request: Request) => Promise<Response>>());
vi.mock("electron", async () => {
  const { EventEmitter } = await import("node:events");
  return {
    BrowserWindow: class extends EventEmitter {
      webContents = Object.assign(new EventEmitter(), { id: 42, setWindowOpenHandler: vi.fn() });
    },
    session: { fromPartition: () => ({
      protocol: { handle: (scheme: string, handler: (request: Request) => Promise<Response>) => protocolAdapters.set(scheme, handler) },
      setPermissionRequestHandler: vi.fn(), setPermissionCheckHandler: vi.fn(),
      webRequest: { onHeadersReceived: vi.fn() }
    }) },
    shell: { openExternal: vi.fn() }
  };
});

const main = readFileSync("src/main/index.ts", "utf8"), app = readFileSync("src/renderer/src/App.tsx", "utf8");
describe("full remote RCC production composition", () => {
  it("filters browser headers at every real hosted protocol adapter without opening a window or connection", async () => {
    protocolAdapters.clear();
    const response = new Response("fixture", { status: 206, headers: { "content-range": "bytes 0-6/10" } });
    const protocol = vi.fn(async () => response);
    await createRemoteHostWindow({
      profile: { id: "inert-host", name: "Inert host", endpoint: "https://host.invalid", revision: 1, hasCredential: true },
      context: { mode: "remote" }, client: { protocol }, preloadPath: "/inert/preload.cjs", rendererFile: "/inert/index.html"
    });
    const allowed = { range: "bytes=0-6", "if-none-match": '"fixture-etag"',
      "if-modified-since": "Mon, 26 Oct 2026 00:00:00 GMT", accept: "image/*" };
    const headers = new Headers({ Range: allowed.range, "If-None-Match": allowed["if-none-match"],
      "IF-MODIFIED-SINCE": allowed["if-modified-since"], ACCEPT: allowed.accept,
      "User-Agent": "Mozilla/5.0 Electron", "Accept-Language": "en-US", "Sec-Fetch-Mode": "no-cors",
      Referer: "file:///private/local/index.html", Cookie: "local-session=private", Authorization: "Bearer local-private" });
    for (const scheme of ["omni-media", "omni-mcp-app", "omni-plugin-panel", PLUGIN_INTERACTIVE_PANEL_SCHEME, "omni-html-artifact"]) {
      const request = new Request(`${scheme}://owned/fixture`, { headers });
      await expect(protocolAdapters.get(scheme)!(request)).resolves.toBe(response);
      expect(protocol).toHaveBeenLastCalledWith({ url: request.url, method: "GET", headers: allowed });
    }
    expect(protocol).toHaveBeenCalledTimes(5);
    expect(response.status).toBe(206); expect(response.headers.get("content-range")).toBe("bytes 0-6/10");
    expect(headers.get("authorization")).toBe("Bearer local-private"); // Caller input is not mutated.
  });

  it("captures real service/protocol boundaries only in explicitly requested full-host mode", () => {
    expect(main).toContain("if (remoteServerRequested) remoteHostRegistry.install(ipcMain)");
    expect(main.indexOf("remoteHostProtocols.install(session.defaultSession.protocol)")).toBeLessThan(main.indexOf("installSecurityPolicy(mediaArtifacts)"));
    expect(main).toContain('window.once("ready-to-show", () => { if (!remoteServerRequested) window.show(); })');
    const setup = main.slice(main.indexOf("remoteHostingRuntime = await initializeRemoteHosting"));
    expect(setup.indexOf("prepareCopy:")).toBeLessThan(setup.indexOf("mainWindow = await createWindow()"));
    expect(setup).toContain('repository.exportBundle(brainId, destination, "current", operation.hooks');
    expect(setup.slice(0, setup.indexOf("mainWindow = await createWindow()"))).not.toContain("flushNeuralCheckpoint");
  });
  it("reuses the existing GUI, showing hosting beside each brain's normal RCC controls", () => {
    expect(app).toContain('<RemoteHostingControls brainId={brain.id} page="rcc"');
    expect(app).toContain('<RemoteHostingControls page="build"'); expect(app).toContain('<RemoteHostingControls page="library"');
    expect(app).toContain('openBrain(brain, focusedSession(tabsRef.current).id, context.page === "rcc" ? "settings" : "chat")');
    expect(app).toContain("Work may continue there.");
    const window = readFileSync("src/main/remoteHostWindow.ts", "utf8");
    expect(window).toContain("preload: options.preloadPath"); expect(window).toContain("contextIsolation: true, sandbox: true, nodeIntegration: false");
    expect(window).toContain("setWindowOpenHandler(() => ({ action: \"deny\" }))");
    expect(window).toContain("additionalArguments: [REMOTE_HOST_CLIENT_ARGUMENT]");
  });
  it("keeps hosting admissions fenced through shutdown and restores them when shutdown is held", () => {
    const quit = main.slice(main.indexOf('app.on("before-quit"'));
    expect(quit.indexOf("remoteHostingRuntime?.holdAdmissions()")).toBeLessThan(quit.indexOf("await storageOperationRuntime?.cancelAllAndWait()"));
    expect(quit).toContain("releaseRemoteHostingAdmission?.()");
    expect(quit.indexOf("await remoteHostingRuntime?.close()")).toBeGreaterThan(quit.indexOf("await checkpointLearningBeforeQuit("));
    const wiring = readFileSync("src/main/remoteHostingMain.ts", "utf8");
    expect(wiring).toContain('safeStorage.getSelectedStorageBackend() !== "basic_text"');
    expect(wiring).toContain("if (!service.owns(event.sender.id))"); expect(wiring).toContain("frameUrl: event.senderFrame?.url");
  });
});
