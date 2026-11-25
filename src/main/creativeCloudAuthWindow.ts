import { BrowserWindow } from "electron";
import { randomUUID } from "node:crypto";

/** A user-opened OAuth window, never an agent browser, embedded tool or preload. */
export async function authorizeCreativeCloudAccount(input: {
  authorizationUrl: string;
  redirectUri: string;
  signal: AbortSignal;
  parent?: BrowserWindow;
}): Promise<string> {
  const authorization = new URL(input.authorizationUrl), redirect = new URL(input.redirectUri);
  if (authorization.origin !== "https://ims-na1.adobelogin.com" || authorization.pathname !== "/ims/authorize/v2" || authorization.username || authorization.password ||
    redirect.protocol !== "https:" || redirect.username || redirect.password || redirect.hash || redirect.search)
    throw new Error("Creative Cloud sign-in requires Adobe's authorization endpoint and an exact registered HTTPS redirect.");
  input.signal.throwIfAborted();
  const window = new BrowserWindow({ width: 560, height: 740, title: "Connect Creative Cloud", ...(input.parent ? { parent: input.parent } : {}),
    autoHideMenuBar: true, webPreferences: { partition: `omni-adobe-oauth-${randomUUID()}`, sandbox: true, contextIsolation: true, nodeIntegration: false, webSecurity: true, devTools: false } });
  window.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  window.webContents.session.setPermissionRequestHandler((_contents, _permission, callback) => callback(false));
  window.webContents.session.setPermissionCheckHandler(() => false);
  const result = new Promise<string>((resolve, reject) => {
    let settled = false;
    const finish = (failure?: Error, value?: string): void => {
      if (settled) return; settled = true; input.signal.removeEventListener("abort", aborted);
      if (!window.isDestroyed()) window.destroy();
      if (failure) reject(failure); else resolve(value!);
    };
    const aborted = (): void => finish(new Error("Creative Cloud sign-in was cancelled."));
    input.signal.addEventListener("abort", aborted, { once: true });
    if (input.signal.aborted) { aborted(); return; }
    window.once("closed", () => finish(new Error("Creative Cloud sign-in was closed.")));
    const navigate = (event: { preventDefault(): void }, value: string, isMainFrame = true): void => {
      let target: URL; try { target = new URL(value); } catch { event.preventDefault(); return; }
      if (target.origin === redirect.origin && target.pathname === redirect.pathname) {
        // Intercept before a network request can send the code to the callback
        // site. Main's OAuth service still checks exact state/code/issuer.
        event.preventDefault(); if (isMainFrame) finish(undefined, target.href); return;
      }
      if (target.protocol !== "https:") event.preventDefault();
    };
    window.webContents.on("will-navigate", (event, url) => navigate(event, url));
    window.webContents.on("will-redirect", (event, url, _inPlace, isMainFrame) => navigate(event, url, isMainFrame));
    window.webContents.once("did-fail-load", (_event, code, _description, _url, isMainFrame) => {
      if (isMainFrame && code !== -3) finish(new Error("Adobe sign-in could not be loaded."));
    });
    void window.loadURL(authorization.href).catch(() => finish(new Error("Adobe sign-in could not be opened.")));
  });
  return result;
}
