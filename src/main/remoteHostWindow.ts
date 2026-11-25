import { BrowserWindow, session, shell, type OpenDialogOptions, type SaveDialogOptions, type MessageBoxOptions } from "electron";
import { randomUUID } from "node:crypto";
import { pathToFileURL } from "node:url";
import { PLUGIN_INTERACTIVE_PANEL_SCHEME } from "../shared/pluginInteractivePanels";
import type { RemoteHostProfile, RemoteHostingContext } from "../shared/remoteHosting";
import { REMOTE_HOST_CLIENT_ARGUMENT } from "../shared/remoteHosting";
import { IPC } from "../shared/ipc";
import { installStudioBackNavigation } from "./studioBackNavigation";
import type { HostedStudioView } from "./remoteHostingService";
import type { RemoteHostClient } from "./remoteHostClient";

const schemes = ["omni-media", "omni-mcp-app", "omni-plugin-panel", PLUGIN_INTERACTIVE_PANEL_SCHEME, "omni-html-artifact"];
const protocolReadHeaders = new Set(["range", "if-none-match", "if-modified-since", "accept"]);

/** Same renderer/preload, but a distinct main-owned transport and browser session. */
export async function createRemoteHostWindow(options: {
  profile: RemoteHostProfile;
  context: RemoteHostingContext;
  client: Pick<RemoteHostClient, "protocol">;
  preloadPath: string;
  rendererFile: string;
  rendererUrl?: string;
}): Promise<HostedStudioView & { window: BrowserWindow }> {
  const browserSession = session.fromPartition(`omni-hosted-${randomUUID()}`);
  for (const scheme of schemes) browserSession.protocol.handle(scheme, request => options.client.protocol({
    url: request.url, method: request.method,
    // Forward only the gateway's declared read headers, never ambient browser
    // credentials, navigation metadata or User-Agent/Sec-Fetch headers.
    headers: Object.fromEntries([...request.headers].filter(([name]) => protocolReadHeaders.has(name.toLowerCase()))) }));
  browserSession.setPermissionRequestHandler((_contents, _permission, callback) => callback(false));
  browserSession.setPermissionCheckHandler(() => false);
  const allowedUrl = options.rendererUrl ?? pathToFileURL(options.rendererFile).href;
  browserSession.webRequest.onHeadersReceived((details, callback) => {
    let renderer = false;
    try { const url = new URL(details.url), expected = new URL(allowedUrl); renderer = url.protocol === "file:" || url.origin === expected.origin; } catch { /* invalid */ }
    if (!renderer || details.resourceType === "subFrame") { callback({ responseHeaders: details.responseHeaders }); return; }
    const development = options.rendererUrl ? ` ${new URL(options.rendererUrl).origin} ws://${new URL(options.rendererUrl).host}` : "";
    const policy = ["default-src 'self'", "base-uri 'none'", "object-src 'none'", `frame-src ${schemes.filter(value => value !== "omni-media").map(value => `${value}:`).join(" ")}`,
      "form-action 'none'", options.rendererUrl ? "script-src 'self' 'unsafe-inline'" : "script-src 'self'", "style-src 'self' 'unsafe-inline'",
      "img-src 'self' data: blob: omni-media:", "media-src 'self' data: blob: omni-media:", "font-src 'self' data:", "worker-src 'self' blob:", `connect-src 'self'${development}`].join("; ");
    callback({ responseHeaders: { ...details.responseHeaders, "Content-Security-Policy": [policy], "X-Content-Type-Options": ["nosniff"], "Referrer-Policy": ["no-referrer"] } });
  });
  const window = new BrowserWindow({ width: 1480, height: 940, minWidth: 360, minHeight: 480, show: false,
    title: `Omni — ${options.profile.name}`, backgroundColor: "#08080d", autoHideMenuBar: true,
    ...(process.platform === "darwin" ? { titleBarStyle: "hiddenInset" as const, trafficLightPosition: { x: 14, y: 15 } }
      : process.platform === "win32" ? { titleBarStyle: "hidden" as const, titleBarOverlay: { color: "#08080d", symbolColor: "#f5f3fa", height: 46 } } : {}),
    webPreferences: { preload: options.preloadPath, session: browserSession, additionalArguments: [REMOTE_HOST_CLIENT_ARGUMENT],
      contextIsolation: true, sandbox: true, nodeIntegration: false, nodeIntegrationInWorker: false, nodeIntegrationInSubFrames: false,
      webSecurity: true, allowRunningInsecureContent: false, backgroundThrottling: false, navigateOnDragDrop: false, safeDialogs: true } });
  const disposeBackNavigation = installStudioBackNavigation(window);
  window.once("closed", disposeBackNavigation);
  window.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  window.webContents.on("will-navigate", (event, url) => { if (url.split("#")[0] !== allowedUrl.split("#")[0]) event.preventDefault(); });
  window.webContents.on("will-attach-webview", event => event.preventDefault());
  window.webContents.on("will-frame-navigate", event => {
    if (event.isMainFrame) return;
    try { if (!schemes.includes(new URL(event.url).protocol.slice(0, -1))) event.preventDefault(); } catch { event.preventDefault(); }
  });
  return {
    id: window.webContents.id, window,
    load: async () => {
      if (options.rendererUrl) await window.loadURL(options.rendererUrl); else await window.loadFile(options.rendererFile);
      window.show();
    },
    send: (channel, ...args) => { if (!window.isDestroyed() && !window.webContents.isDestroyed()) window.webContents.send(channel, ...args); },
    close: () => { if (!window.isDestroyed()) window.destroy(); },
    onClosed: listener => window.once("closed", listener),
    command: async (channel, args) => {
      if (window.isDestroyed()) throw new Error("The hosted window is closed.");
      switch (channel) {
        case IPC.window.minimize: window.minimize(); return;
        case IPC.window.maximize: if (window.isMaximized()) window.unmaximize(); else window.maximize(); return window.isMaximized();
        case IPC.window.isMaximized: return window.isMaximized();
        case IPC.window.close: window.close(); return;
        case IPC.window.platform: return process.platform;
        case IPC.window.openExternal: {
          const url = new URL(String(args[0])); if (!["http:", "https:", "mailto:"].includes(url.protocol) || url.username || url.password) throw new Error("That external URL is not allowed.");
          await shell.openExternal(url.href); return;
        }
        case IPC.window.setAppearance: {
          const input = args[0] as Record<string, unknown> | undefined;
          if (!input || input.schemaVersion !== 1 || !["system", "light", "dark"].includes(String(input.mode)) ||
              !["light", "dark"].includes(String(input.resolvedColorScheme)) || !["standard", "classic", "expressive", "glass"].includes(String(input.layout)))
            throw new Error("The native appearance request is invalid.");
          const backgroundColor = input.resolvedColorScheme === "light" ? "#f4f3f0" : "#08080d", symbolColor = input.resolvedColorScheme === "light" ? "#1d1c23" : "#f5f3fa";
          window.setBackgroundColor(backgroundColor);
          if (process.platform === "win32") {
            window.setTitleBarOverlay({ color: input.layout === "glass" ? `${backgroundColor}cc` : backgroundColor, symbolColor, height: 46 });
            window.setBackgroundMaterial(input.layout === "glass" ? "acrylic" : "mica");
          }
          return { ...input, backgroundColor, symbolColor };
        }
        case IPC.window.touchBarUpdate: return { supported: false, accepted: false };
        case IPC.window.revealDataFolder: throw new Error("This brain's files are on its server. Use that server's file tools or export a copy.");
        default: throw new Error("This native window operation is unavailable in a hosted view.");
      }
    }
  };
}

/** These types are exported solely to keep native picker adapters typed at startup. */
export type RemoteNativeDialogOptions = OpenDialogOptions | SaveDialogOptions | MessageBoxOptions;
