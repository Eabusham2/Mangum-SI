import { describe, expect, it, vi } from "vitest";
import type { IpcMainInvokeEvent } from "electron";
import { registerAppSettingsIpc } from "../src/main/appSettingsIpc";
import { IPC } from "../src/shared/ipc";
import type { AppSettingsSnapshot, AppSettingsUpdateRequest } from "../src/shared/appSettings";
import { DEFAULT_APPEARANCE } from "../src/renderer/src/appearance";
import { DEFAULT_APPEARANCE_WORKSPACE } from "../src/renderer/src/appearanceWorkspace";

const snapshot = (): AppSettingsSnapshot => ({ revision: 1, initialized: true, appearance: { ...DEFAULT_APPEARANCE }, workspace: { ...DEFAULT_APPEARANCE_WORKSPACE, profiles: [] } });
describe("trusted interface settings IPC", () => {
  it("validates the human bridge, rechecks its sender at commit and removes handlers/listeners", async () => {
    const handlers = new Map<string, (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown>();
    const ipc = { handle: vi.fn((channel: string, handler: (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown) => { handlers.set(channel, handler); }),
      removeHandler: vi.fn((channel: string) => { handlers.delete(channel); }) };
    let trusted = true, changed!: (value: AppSettingsSnapshot) => void;
    const requireTrustedSender = vi.fn(() => { if (!trusted) throw new Error("Not trusted"); });
    const stop = vi.fn(), broadcast = vi.fn();
    const service = { get: vi.fn(async () => snapshot()), initializeLegacy: vi.fn(async () => snapshot()),
      update: vi.fn(async (_request: AppSettingsUpdateRequest, guard?: () => void | Promise<void>) => { await guard?.(); return snapshot(); }),
      onChanged: vi.fn((listener: (value: AppSettingsSnapshot) => void) => { changed = listener; return stop; }) };
    const dispose = registerAppSettingsIpc({ ipc, requireTrustedSender, service, broadcast }), event = {} as IpcMainInvokeEvent;
    expect(await handlers.get(IPC.appSettings.get)!(event)).toEqual(snapshot());
    expect(() => handlers.get(IPC.appSettings.get)!(event, {})).toThrow(/no arguments/);
    expect(() => handlers.get(IPC.appSettings.update)!(event, { expectedRevision: 1, requestId: "known", patch: { engine: {} } })).toThrow(/unknown/);
    expect(service.update).not.toHaveBeenCalled();
    await handlers.get(IPC.appSettings.update)!(event, { expectedRevision: 1, requestId: "known", patch: { appearance: { mode: "dark" } } });
    expect(service.update).toHaveBeenCalledOnce();
    service.update.mockImplementationOnce(async (_request, guard) => { trusted = false; await guard?.(); return snapshot(); });
    await expect(handlers.get(IPC.appSettings.update)!(event, { expectedRevision: 1, requestId: "revoked", patch: {} })).rejects.toThrow(/Not trusted/);
    changed(snapshot()); expect(broadcast).toHaveBeenCalledExactlyOnceWith(snapshot());
    dispose(); expect(stop).toHaveBeenCalledOnce(); expect(handlers.size).toBe(0);
  });
});
