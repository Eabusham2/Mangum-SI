import { expect, it, vi } from "vitest";
const state = vi.hoisted(() => ({ windows: [] as Array<Record<string, any>> }));
vi.mock("electron", async () => {
  const { EventEmitter } = await import("node:events");
  class Window extends EventEmitter {
    destroyed = false;
    webContents = Object.assign(new EventEmitter(), { setWindowOpenHandler: vi.fn(), session: { setPermissionRequestHandler: vi.fn(), setPermissionCheckHandler: vi.fn() } });
    loadURL = vi.fn(async () => undefined);
    constructor(readonly options: unknown) { super(); state.windows.push(this); }
    isDestroyed() { return this.destroyed; }
    destroy() { this.destroyed = true; this.emit("closed"); }
  }
  return { BrowserWindow: Window };
});

it("keeps Adobe login separate from Studio, has no preload/Node, and intercepts only the exact HTTPS callback before network navigation", async () => {
  const { authorizeCreativeCloudAccount } = await import("../src/main/creativeCloudAuthWindow");
  const redirectUri = "https://owned.example.invalid/adobe/callback", signal = new AbortController().signal;
  const pending = authorizeCreativeCloudAccount({ authorizationUrl: "https://ims-na1.adobelogin.com/ims/authorize/v2?client_id=explicit-client&state=fixture", redirectUri, signal });
  const window = state.windows.at(-1)!; expect(window.options.webPreferences).toMatchObject({ sandbox: true, contextIsolation: true, nodeIntegration: false, webSecurity: true, devTools: false });
  expect(window.options.webPreferences).not.toHaveProperty("preload"); expect(window.options.webPreferences.partition).not.toMatch(/^persist:/);
  expect(window.webContents.setWindowOpenHandler.mock.calls[0][0]()).toEqual({ action: "deny" });
  const denied = vi.fn(); window.webContents.session.setPermissionRequestHandler.mock.calls[0][0]({}, "media", denied); expect(denied).toHaveBeenCalledWith(false);
  const event = { preventDefault: vi.fn() }, callback = `${redirectUri}?code=never-sent-to-callback-host&state=fixture`;
  window.webContents.emit("will-redirect", event, callback, false, true); expect(await pending).toBe(callback); expect(event.preventDefault).toHaveBeenCalledOnce(); expect(window.destroyed).toBe(true);
});

it("rejects invented endpoints and cancels a waiting sign-in without starting account operations", async () => {
  const { authorizeCreativeCloudAccount } = await import("../src/main/creativeCloudAuthWindow");
  await expect(authorizeCreativeCloudAccount({ authorizationUrl: "https://evil.invalid/login", redirectUri: "https://owned.example.invalid/callback", signal: new AbortController().signal })).rejects.toThrow(/Adobe's authorization/);
  const controller = new AbortController(), pending = authorizeCreativeCloudAccount({ authorizationUrl: "https://ims-na1.adobelogin.com/ims/authorize/v2?client_id=explicit", redirectUri: "https://owned.example.invalid/callback", signal: controller.signal });
  const rejected = expect(pending).rejects.toThrow(/cancelled/); controller.abort(); await rejected; expect(state.windows.at(-1)!.destroyed).toBe(true);
});
