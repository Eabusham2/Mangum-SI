import type { IpcMain, IpcMainInvokeEvent } from "electron";
import { describe, expect, it, vi } from "vitest";
import { RemoteHostRegistry, RemoteHostProtocolRegistry } from "../src/main/remoteHostRegistry";

describe("full-host existing service adapter", () => {
  it("calls the actual registered handler with its frame and arguments, preserving local dispatch", async () => {
    const local = new Map<string, (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown>();
    const ipc = { handle: (name: string, fn: (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown) => { if (local.has(name)) throw new Error("duplicate"); local.set(name, fn); },
      removeHandler: (name: string) => { local.delete(name); } } as Pick<IpcMain, "handle" | "removeHandler">;
    const registry = new RemoteHostRegistry(); registry.install(ipc);
    const event = {} as IpcMainInvokeEvent, handler = vi.fn((_event, value) => ({ owner: value }));
    ipc.handle("brain", handler);
    expect(await registry.invoke(event, "brain", ["exact-owner"])).toEqual({ owner: "exact-owner" });
    expect(handler).toHaveBeenCalledWith(event, "exact-owner"); expect(local.get("brain")!(event, "local-owner")).toEqual({ owner: "local-owner" });
    expect(() => ipc.handle("brain", vi.fn())).toThrow("duplicate");
    expect(await registry.invoke(event, "brain", ["still-original"])).toEqual({ owner: "still-original" });
    ipc.removeHandler("brain"); await expect(registry.invoke(event, "brain", [])).rejects.toThrow("does not provide"); registry.close();
    ipc.handle("later", handler); await expect(registry.invoke(event, "later", [])).rejects.toThrow("does not provide");
  });
  it("preserves existing permission errors rather than falling back to a local replacement", async () => {
    const registry = new RemoteHostRegistry(), ipc = { handle: vi.fn(), removeHandler: vi.fn() } as unknown as Pick<IpcMain, "handle" | "removeHandler">;
    registry.install(ipc); const denied = new Error("current permission denied");
    ipc.handle("mutate", () => { throw denied; });
    await expect(registry.invoke({} as IpcMainInvokeEvent, "mutate", [])).rejects.toBe(denied); registry.close();
  });
  it("serves only actually installed capability protocol handlers", async () => {
    const registry = new RemoteHostProtocolRegistry(), protocol = { handle: vi.fn() };
    registry.install(protocol);
    protocol.handle("omni-media", vi.fn(async request => new Response(`verified:${request.headers.get("range")}`)));
    expect(await (await registry.response(new Request("omni-media://lease", { headers: { range: "bytes=0-3" } }))).text()).toBe("verified:bytes=0-3");
    expect((await registry.response(new Request("file:///private/unowned"))).status).toBe(404); registry.close();
  });
});
