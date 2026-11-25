import type { IpcMain, IpcMainInvokeEvent } from "electron";
import { describe, expect, it, vi } from "vitest";
import { registerPluginBackendIpc } from "../src/main/pluginBackendIpc";
import { IPC } from "../src/shared/ipc";

function fixture() {
  const handlers = new Map<string, (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown>();
  const ipc = { handle: (name: string, handler: (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown) => { handlers.set(name, handler); }, removeHandler: (name: string) => { handlers.delete(name); } } as Pick<IpcMain, "handle" | "removeHandler">;
  const snapshot = { brainId: "brain", pluginId: "fixture.backend", contentSha256: "a".repeat(64), revision: 1, selections: [], nativeCodeApproved: false, nativeCodeApprovalRequired: true, effective: false };
  const service = { inspect: vi.fn(async () => snapshot), configure: vi.fn(async () => snapshot), revoke: vi.fn(async () => snapshot) };
  const requireTrustedSender = vi.fn(), event = {} as IpcMainInvokeEvent;
  const dispose = registerPluginBackendIpc({ ipc, requireTrustedSender, service });
  return { handlers, service, requireTrustedSender, event, dispose, snapshot };
}
describe("native backend human-only settings IPC", () => {
  it("checks the trusted frame before every inspect/configure/revoke and removes all handlers", async () => {
    const f = fixture(), identity = [f.snapshot.brainId, f.snapshot.pluginId, f.snapshot.contentSha256], request = { ...f.snapshot, expectedRevision: 1, approveNativeCode: true };
    await f.handlers.get(IPC.pluginBackend.inspect)!(f.event, ...identity);
    await f.handlers.get(IPC.pluginBackend.configure)!(f.event, request);
    await f.handlers.get(IPC.pluginBackend.revoke)!(f.event, ...identity, 1);
    expect(f.service.inspect).toHaveBeenCalledExactlyOnceWith(...identity); expect(f.service.configure).toHaveBeenCalledExactlyOnceWith(request); expect(f.service.revoke).toHaveBeenCalledExactlyOnceWith(...identity, 1);
    f.requireTrustedSender.mockImplementation(() => { throw new Error("foreign frame"); });
    for (const channel of Object.values(IPC.pluginBackend)) expect(() => f.handlers.get(channel)!(f.event)).toThrow(/foreign frame/);
    expect(f.requireTrustedSender).toHaveBeenCalledTimes(6); expect(f.service.configure).toHaveBeenCalledOnce(); f.dispose(); expect(f.handlers.size).toBe(0);
  });
  it("rejects incomplete, extra, invalid-hash or nonrevision-bound native approval requests", () => {
    const f = fixture(), identity = [f.snapshot.brainId, f.snapshot.pluginId, f.snapshot.contentSha256];
    expect(() => f.handlers.get(IPC.pluginBackend.inspect)!(f.event, ...identity, "extra")).toThrow(/inspection/);
    expect(() => f.handlers.get(IPC.pluginBackend.inspect)!(f.event, "brain", "fixture.backend", "not-hash")).toThrow(/checksum/);
    expect(() => f.handlers.get(IPC.pluginBackend.configure)!(f.event)).toThrow(/one exact/);
    expect(() => f.handlers.get(IPC.pluginBackend.configure)!(f.event, {}, {})).toThrow(/one exact/);
    expect(() => f.handlers.get(IPC.pluginBackend.revoke)!(f.event, ...identity, -1)).toThrow(/revision/);
    expect(f.service.configure).not.toHaveBeenCalled(); f.dispose();
  });
});
