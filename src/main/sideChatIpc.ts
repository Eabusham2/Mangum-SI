import { randomUUID } from "node:crypto";
import { BrowserWindow, screen, type IpcMain, type IpcMainInvokeEvent, type Point } from "electron";
import { IPC } from "../shared/ipc";
import type { SideChatDecision, SideChatDock, SideChatWindowDrag, SideChatWindowDragPhase } from "../shared/sideChat";
import type { SideChatService } from "./sideChatService";

export function registerSideChatIpc(options: {
  ipc: IpcMain; service: SideChatService; requireMain(event: IpcMainInvokeEvent): void;
  main(): BrowserWindow | undefined; renderer: string; preload: string;
}) {
  interface DetachedWindow {
    window: BrowserWindow; url: string; parentId: string;
    drag?: { cursor: Point; x: number; y: number; moved: boolean };
    drop?: { id: string; draft?: string };
  }
  const windows = new Map<string, DetachedWindow>();
  const { service } = options;
  const registered: string[] = [];
  function register<T extends unknown[]>(channel: string, callback: (event: IpcMainInvokeEvent, ...args: T) => unknown) {
    options.ipc.handle(channel, callback); registered.push(channel);
  }
  const detachedSender = (event: IpcMainInvokeEvent, id: string) => {
    const side = windows.get(id);
    if (side && !side.window.isDestroyed() && event.sender === side.window.webContents &&
      event.senderFrame === event.sender.mainFrame && event.senderFrame?.url === side.url) return side;
    return undefined;
  };
  const owner = (event: IpcMainInvokeEvent, id: string) => {
    if (!detachedSender(event, id)) options.requireMain(event);
  };
  const sendDragEvent = (message: SideChatWindowDrag) => {
    const main = options.main();
    if (main && !main.isDestroyed()) main.webContents.send(IPC.sideChat.windowDragEvent, message);
  };
  const dockBack = (id: string, draft?: string, dock?: SideChatDock) => {
    service.setDetached(id, false, draft, dock);
    const side = windows.get(id); windows.delete(id);
    if (side && !side.window.isDestroyed()) side.window.destroy();
    const main = options.main(); if (main && !main.isDestroyed()) main.focus();
  };
  register(IPC.sideChat.open, (event, parentId: string, draft?: string) => {
    options.requireMain(event); return service.open(parentId, draft);
  });
  register(IPC.sideChat.current, (event, parentId: string) => { options.requireMain(event); return service.current(parentId); });
  register(IPC.sideChat.get, (event, id: string) => { owner(event, id); return service.get(id); });
  register(IPC.sideChat.send, (event, id: string, text: string) => { owner(event, id); return service.send(id, text); });
  register(IPC.sideChat.finish, (event, id: string, decision: SideChatDecision) => { owner(event, id); return service.finish(id, decision); });
  register(IPC.sideChat.detach, async (event, id: string, draft?: string) => {
    options.requireMain(event);
    const snapshot = service.get(id);
    const active = windows.get(id)?.window;
    if (active && !active.isDestroyed()) { active.focus(); return; }
    const url = new URL(options.renderer); url.hash = `side-chat=${id}`;
    const parent = options.main();
    const window = new BrowserWindow({ title: snapshot.title, width: 540, height: 620, minWidth: 320, minHeight: 300,
      ...(parent && !parent.isDestroyed() ? { parent } : {}), show: false, autoHideMenuBar: true,
      webPreferences: { preload: options.preload, sandbox: true, contextIsolation: true, nodeIntegration: false,
        webSecurity: true, allowRunningInsecureContent: false, navigateOnDragDrop: false } });
    const entry: DetachedWindow = { window, url: url.href, parentId: snapshot.parentId };
    windows.set(id, entry);
    window.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
    window.webContents.on("will-navigate", event => event.preventDefault());
    window.webContents.on("will-attach-webview", event => event.preventDefault());
    window.on("close", event => {
      event.preventDefault();
      if (!window.webContents.isDestroyed()) window.webContents.send(IPC.sideChat.closeRequest, id);
    });
    window.on("closed", () => {
      if (windows.get(id) !== entry) return;
      windows.delete(id);
      sendDragEvent({ id, parentId: entry.parentId });
      try { service.setDetached(id, false); } catch { /* session already retired */ }
    });
    try {
      service.setDetached(id, true, draft);
      await window.loadURL(entry.url);
      if (!window.isDestroyed()) window.show();
    } catch (error) {
      if (!window.isDestroyed()) window.destroy();
      throw error;
    }
  });
  register(IPC.sideChat.dockBack, (event, id: string, draft?: string) => {
    owner(event, id);
    dockBack(id, draft);
  });
  register(IPC.sideChat.windowDrag, (event, id: string, phase: SideChatWindowDragPhase, draft?: string) => {
    const side = detachedSender(event, id);
    if (!side) throw new Error("Only this popped-out side chat can move its window.");
    const base = { id, parentId: side.parentId };
    if (phase === "cancel") { side.drag = undefined; side.drop = undefined; sendDragEvent(base); return; }
    if (phase !== "start" && phase !== "move" && phase !== "end") throw new Error("Invalid side chat window drag phase.");
    const cursor = screen.getCursorScreenPoint();
    if (phase === "start") {
      const [x = 0, y = 0] = side.window.getPosition();
      side.drag = { cursor, x, y, moved: false }; side.drop = undefined;
      sendDragEvent(base); return;
    }
    const drag = side.drag;
    if (!drag) return;
    if (phase === "end") side.drag = undefined;
    const dx = cursor.x - drag.cursor.x, dy = cursor.y - drag.cursor.y;
    if (!drag.moved && Math.abs(dx) + Math.abs(dy) < 5) return;
    drag.moved = true;
    side.window.setPosition(drag.x + dx, drag.y + dy);
    const main = options.main();
    if (!main || main.isDestroyed() || main.isMinimized() || !main.isVisible()) { sendDragEvent(base); return; }
    const bounds = main.getContentBounds(), zoom = main.webContents.getZoomFactor();
    const x = cursor.x - bounds.x, y = cursor.y - bounds.y;
    if (x < 0 || y < 0 || x > bounds.width || y > bounds.height) { sendDragEvent(base); return; }
    const dropId = phase === "end" ? randomUUID() : undefined;
    if (dropId) side.drop = { id: dropId, draft };
    sendDragEvent({ ...base, x: x / zoom, y: y / zoom, ...(dropId ? { dropId } : {}) });
  });
  register(IPC.sideChat.windowDrop, (event, id: string, dropId: string, dock: SideChatDock) => {
    options.requireMain(event);
    const side = windows.get(id);
    if (!side?.drop || side.drop.id !== dropId || (dock !== "left" && dock !== "right" && dock !== "bottom"))
      throw new Error("This side chat drop is no longer active.");
    const { draft } = side.drop;
    side.drop = undefined;
    dockBack(id, draft, dock);
  });
  const unsubscribe = service.subscribe(snapshot => {
    const main = options.main();
    if (main && !main.isDestroyed()) main.webContents.send(IPC.sideChat.change, snapshot);
    const side = windows.get(snapshot.id);
    if (side && !side.window.isDestroyed()) {
      if (snapshot.state === "closed") { windows.delete(snapshot.id); side.window.destroy(); }
      else side.window.webContents.send(IPC.sideChat.change, snapshot);
    }
  });
  return () => {
    unsubscribe(); registered.forEach(channel => options.ipc.removeHandler(channel));
    const pending = [...windows.values()]; windows.clear();
    for (const { window } of pending) if (!window.isDestroyed()) window.destroy();
  };
}
