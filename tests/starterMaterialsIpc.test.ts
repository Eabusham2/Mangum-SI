import { EventEmitter } from "node:events";
import type { IpcMain, IpcMainInvokeEvent, WebContents } from "electron";
import { describe, expect, it, vi } from "vitest";
import { registerStarterMaterialsIpc } from "../src/main/starterMaterialsIpc";
import type { StarterMaterialsService } from "../src/main/starterMaterials";
import { IPC } from "../src/shared/ipc";
import { readFile } from "node:fs/promises";
import { join } from "node:path";

describe("starter material trusted IPC ownership", () => {
  function fixture() {
    const handlers = new Map<string, (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown>();
    const ipc = { handle: (channel: string, listener: (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown) => { handlers.set(channel, listener); },
      removeHandler: (channel: string) => { handlers.delete(channel); } } as Pick<IpcMain, "handle" | "removeHandler">;
    const service = { catalog: vi.fn(async () => []), attach: vi.fn(async (_owner: number, _request: unknown, publish: (event: unknown) => void) => {
      publish({ requestId: "request-1" }); return { id: "selected-1" };
    }), cancel: vi.fn(() => true), cancelOwner: vi.fn(), close: vi.fn() };
    const sender = Object.assign(new EventEmitter(), { id: 51, isDestroyed: () => false, send: vi.fn() }) as unknown as WebContents;
    const event = { sender } as IpcMainInvokeEvent, trust = vi.fn();
    const dispose = registerStarterMaterialsIpc({ ipc, requireTrustedSender: trust, service: service as unknown as StarterMaterialsService });
    return { handlers, service, event, sender, trust, dispose };
  }
  it("scopes attachment, progress and cancel to the invoking window and requires trust", async () => {
    const f = fixture(), request = { requestId: "request-1", materialId: "reading", tier: "small" };
    await f.handlers.get(IPC.starterMaterials.attach)!(f.event, request);
    expect(f.trust).toHaveBeenCalledWith(f.event);
    expect(f.service.attach).toHaveBeenCalledWith(51, request, expect.any(Function));
    expect(f.sender.send).toHaveBeenCalledWith(IPC.starterMaterials.progress, { requestId: "request-1" });
    f.handlers.get(IPC.starterMaterials.cancel)!(f.event, "request-1");
    expect(f.service.cancel).toHaveBeenCalledWith(51, "request-1");
    f.trust.mockImplementationOnce(() => { throw new Error("untrusted"); });
    expect(() => f.handlers.get(IPC.starterMaterials.catalog)!(f.event)).toThrow("untrusted");
    expect(f.service.catalog).not.toHaveBeenCalled(); f.dispose();
  });
  it("cancels the owner on main-frame navigation or close and removes handlers at shutdown", async () => {
    const f = fixture(); await f.handlers.get(IPC.starterMaterials.attach)!(f.event, {});
    f.sender.emit("did-start-navigation", {}, "https://new", false, false); expect(f.service.cancelOwner).not.toHaveBeenCalled();
    f.sender.emit("did-start-navigation", {}, "https://new", false, true); expect(f.service.cancelOwner).toHaveBeenCalledWith(51);
    f.sender.emit("destroyed"); expect(f.service.cancelOwner).toHaveBeenCalledTimes(2);
    f.dispose(); expect(f.handlers.size).toBe(0); expect(f.service.close).toHaveBeenCalledOnce();
  });
  it("rejects extra operands and exposes preload through production startup without training dispatch", async () => {
    const f = fixture(); expect(() => f.handlers.get(IPC.starterMaterials.catalog)!(f.event, "extra")).toThrow("no arguments");
    expect(() => f.handlers.get(IPC.starterMaterials.attach)!(f.event)).toThrow("one request");
    expect(() => f.handlers.get(IPC.starterMaterials.cancel)!(f.event)).toThrow("one request id"); f.dispose();
    const preload = await readFile(join(process.cwd(), "src/preload/index.ts"), "utf8"), startup = await readFile(join(process.cwd(), "src/main/index.ts"), "utf8");
    expect(preload).toContain("attach: request => invoke(IPC.starterMaterials.attach, request)");
    expect(preload).toContain("ipcRenderer.removeListener(IPC.starterMaterials.progress, wrapped)");
    expect(startup).toContain("disposeStarterMaterialsIpc = registerStarterMaterialsIpc");
    expect(startup).toContain("safeFetch(url, init, 3, { beforeRequest })");
  });
});
