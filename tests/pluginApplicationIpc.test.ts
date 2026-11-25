import type { IpcMain, IpcMainInvokeEvent } from "electron";
import { describe, expect, it, vi } from "vitest";
import { registerPluginApplicationIpc } from "../src/main/pluginApplicationIpc";
import { IPC } from "../src/shared/ipc";

function fixture() {
  const handlers = new Map<string, (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown>();
  const ipc = { handle: (id: string, callback: (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown) => handlers.set(id, callback),
    removeHandler: (id: string) => handlers.delete(id) } as Pick<IpcMain, "handle" | "removeHandler">;
  const snapshot = { pluginId: "fixture", contentSha256: "a".repeat(64), revision: 1, selections: [], effective: false };
  const service = { inspect: vi.fn(async () => snapshot), configure: vi.fn(async () => snapshot), invoke: vi.fn(async () => ({ custom: true })),
    revoke: vi.fn(async () => snapshot), reset: vi.fn(async () => ({ backupPath: "/private/recovery.json" })) };
  const trust = vi.fn(), event = {} as IpcMainInvokeEvent;
  const dispose = registerPluginApplicationIpc({ ipc, service, requireTrustedSender: trust });
  return { handlers, service, trust, event, dispose, snapshot };
}
describe("trusted application module bridge", () => {
  it("checks sender authority on every action and after asynchronous results", async () => {
    const f = fixture(), hash = "a".repeat(64);
    await expect(f.handlers.get(IPC.pluginApplication.inspect)!(f.event, "fixture", hash)).resolves.toEqual(f.snapshot);
    await expect(f.handlers.get(IPC.pluginApplication.configure)!(f.event, { pluginId: "fixture" })).resolves.toEqual(f.snapshot);
    await expect(f.handlers.get(IPC.pluginApplication.invoke)!(f.event, { action: "custom" })).resolves.toEqual({ custom: true });
    await expect(f.handlers.get(IPC.pluginApplication.revoke)!(f.event, "fixture", hash, 1)).resolves.toEqual(f.snapshot);
    await expect(f.handlers.get(IPC.pluginApplication.reset)!(f.event, { expectedRecoveryToken: hash })).resolves.toEqual({ backupPath: "/private/recovery.json" });
    expect(f.trust).toHaveBeenCalledTimes(10);
    f.trust.mockImplementation(() => { throw new Error("Untrusted Studio frame"); });
    for (const channel of Object.values(IPC.pluginApplication)) expect(() => f.handlers.get(channel)!(f.event)).toThrow(/Untrusted/);
    f.dispose(); expect(f.handlers.size).toBe(0);
  });
  it("requires exact identities/counts and suppresses stale asynchronous delivery", async () => {
    const f = fixture(), hash = "a".repeat(64);
    expect(() => f.handlers.get(IPC.pluginApplication.inspect)!(f.event, "fixture", "not-a-hash")).toThrow(/checksum/);
    expect(() => f.handlers.get(IPC.pluginApplication.configure)!(f.event, {}, {})).toThrow(/one/);
    expect(() => f.handlers.get(IPC.pluginApplication.invoke)!(f.event)).toThrow(/one/);
    expect(() => f.handlers.get(IPC.pluginApplication.revoke)!(f.event, "fixture", hash, -1)).toThrow(/revision/);
    f.service.invoke.mockImplementation(async () => { f.trust.mockImplementation(() => { throw new Error("Revoked frame"); }); return { custom: true }; });
    await expect(f.handlers.get(IPC.pluginApplication.invoke)!(f.event, {})).rejects.toThrow(/Revoked/);
    f.dispose();
  });
});
