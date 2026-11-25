import { EventEmitter } from "node:events";
import { beforeEach, expect, it, vi } from "vitest";
import type { IpcMain, IpcMainInvokeEvent } from "electron";
import { IPC } from "../src/shared/ipc";
import { SideChatService } from "../src/main/sideChatService";
import { registerSideChatIpc } from "../src/main/sideChatIpc";

const desktop = vi.hoisted(() => ({ cursor: { x: 0, y: 0 } }));

// Stand in only for the OS windows and cursor. Run the actual IPC registration
// and session service, including the rehost that preserves the current draft.
vi.mock("electron", async () => {
  const { EventEmitter } = await import("node:events");
  class BrowserWindow extends EventEmitter {
    static last?: BrowserWindow;
    destroyed = false;
    position = [700, 100];
    messages: unknown[][] = [];
    webContents = Object.assign(new EventEmitter(), {
      mainFrame: { url: "" }, isDestroyed: () => this.destroyed, getZoomFactor: () => 2,
      send: (...message: unknown[]) => this.messages.push(message), setWindowOpenHandler: () => undefined
    });
    constructor() { super(); BrowserWindow.last = this; }
    loadURL(url: string) { this.webContents.mainFrame.url = url; return Promise.resolve(); }
    destroy() { this.destroyed = true; this.emit("closed"); }
    isDestroyed() { return this.destroyed; }
    isMinimized() { return false; }
    isVisible() { return true; }
    getPosition() { return this.position; }
    setPosition(x: number, y: number) { this.position = [x, y]; }
    getContentBounds() { return { x: 300, y: 200, width: 800, height: 600 }; }
    show() {}
    focus() {}
  }
  return { BrowserWindow, screen: { getCursorScreenPoint: () => ({ ...desktop.cursor }) } };
});

async function fixture() {
  const { BrowserWindow } = await import("electron");
  type Window = InstanceType<typeof BrowserWindow> & { messages: unknown[][] };
  const main = new BrowserWindow() as Window;
  const handlers = new Map<string, (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown>();
  const ipc = Object.assign(new EventEmitter(), { handle: handlers.set.bind(handlers), removeHandler: handlers.delete.bind(handlers) }) as unknown as IpcMain;
  const service = new SideChatService({ parent: async () => ({ directory: "/unused", name: "Parent" }),
    start: async () => { throw new Error("Dragging must not start a different fork"); }, admit: async () => undefined, checkDisk: async () => undefined });
  const source = (window: Window) => ({ sender: window.webContents, senderFrame: window.webContents.mainFrame }) as IpcMainInvokeEvent;
  const dispose = registerSideChatIpc({ ipc, service, requireMain: event => {
    if (event.sender !== main.webContents) throw new Error("Main renderer required");
  }, main: () => main, renderer: "file:///preview.html", preload: "/unused" });
  const { id } = await service.open("parent", "original draft");
  const invoke = (sender: Window, channel: string, ...args: unknown[]) => {
    expect(handlers.has(channel), `handler for ${channel}`).toBe(true);
    return handlers.get(channel)!(source(sender), ...args);
  };
  await invoke(main, IPC.sideChat.detach, id);
  const side = (BrowserWindow as typeof BrowserWindow & { last: Window }).last;
  return { main, side, invoke, service, id, dispose };
}

beforeEach(() => { desktop.cursor = { x: 750, y: 140 }; });

it("moves the detached window, previews at the zoomed workspace, and docks that same chat on drop", async () => {
  const { main, side, invoke, service, id, dispose } = await fixture();
  try {
    const drag = "omni:side-chat:window-drag", event = "omni:side-chat:window-drag-event";
    invoke(side, drag, id, "start");
    desktop.cursor = { x: 350, y: 300 };
    invoke(side, drag, id, "move");
    expect(side.getPosition()).toEqual([300, 260]);
    expect(main.messages.at(-1)).toEqual([event, { id, parentId: "parent", x: 25, y: 50 }]);
    desktop.cursor = { x: 356, y: 308 };
    invoke(side, drag, id, "end", "draft typed in the detached chat");
    const proposal = main.messages.at(-1)?.[1] as { dropId: string };
    expect(proposal).toMatchObject({ id, x: 28, y: 54, dropId: expect.any(String) });
    expect(() => invoke(side, "omni:side-chat:window-drop", id, proposal.dropId, "left")).toThrow("Main renderer required");
    invoke(main, "omni:side-chat:window-drop", id, proposal.dropId, "left");
    expect(service.get(id)).toMatchObject({ id, detached: false, dock: "left", draft: "draft typed in the detached chat" });
    expect(side.isDestroyed()).toBe(true);
  } finally { dispose(); }
});

it("clears the preview without rehosting on cancel or a drop away from the main window", async () => {
  const { main, side, invoke, service, id, dispose } = await fixture();
  try {
    const drag = "omni:side-chat:window-drag";
    invoke(side, drag, id, "start");
    desktop.cursor = { x: 330, y: 300 };
    invoke(side, drag, id, "move");
    invoke(side, drag, id, "cancel");
    expect(main.messages.at(-1)?.[1]).toEqual({ id, parentId: "parent" });
    invoke(side, drag, id, "start");
    desktop.cursor = { x: 150, y: 300 };
    invoke(side, drag, id, "end", "keep in pop-out");
    expect(main.messages.at(-1)?.[1]).toEqual({ id, parentId: "parent" });
    expect(service.get(id).detached).toBe(true);
    expect(side.isDestroyed()).toBe(false);
  } finally { dispose(); }
});
