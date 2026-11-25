import type { IpcMainInvokeEvent } from "electron";
import { describe, expect, it, vi } from "vitest";
import { IPC } from "../src/shared/ipc";
import { registerCalendarIpc } from "../src/main/calendarIpc";

describe("Calendar trusted-settings IPC", () => {
  function fixture() {
    const callbacks = new Map<string, (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown>();
    const ipc = { handle: vi.fn((channel: string, callback: (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown) => { callbacks.set(channel, callback); }), removeHandler: vi.fn((channel: string) => { callbacks.delete(channel); }) };
    const service = { list: vi.fn(async () => []), save: vi.fn(async value => value), connect: vi.fn(async () => ({})), cancelConnect: vi.fn(async () => undefined), disconnect: vi.fn(async () => ({})), remove: vi.fn(async () => undefined) };
    const requireTrustedSender = vi.fn((event: IpcMainInvokeEvent) => { if ((event as unknown as { trusted: boolean }).trusted !== true) throw new Error("Untrusted sender"); });
    const dispose = registerCalendarIpc({ ipc: ipc as never, service: service as never, requireTrustedSender });
    return { callbacks, ipc, service, dispose, call: (channel: string, args: unknown[] = [], trusted = true) => callbacks.get(channel)!({ trusted } as never, ...args) };
  }
  it("checks sender trust before any list/save/login or credential access", () => {
    const f = fixture(); for (const channel of Object.values(IPC.calendars)) expect(() => f.call(channel, [], false)).toThrow(/Untrusted/);
    for (const value of Object.values(f.service)) expect(value).not.toHaveBeenCalled();
  });
  it("requires exact arity and revision binding on every connection mutation", async () => {
    const f = fixture(); expect(() => f.call(IPC.calendars.connect, ["id"])).toThrow(/revision/); expect(() => f.call(IPC.calendars.connect, ["id", 0])).toThrow(/integer/);
    expect(() => f.call(IPC.calendars.list, [{}])).toThrow(/no arguments/); expect(() => f.call(IPC.calendars.save, [{}, "extra"])).toThrow(/one trusted/);
    await f.call(IPC.calendars.connect, ["connection", 2]); expect(f.service.connect).toHaveBeenCalledWith("connection", 2);
    await f.call(IPC.calendars.cancelConnect, ["connection"]); expect(f.service.cancelConnect).toHaveBeenCalledWith("connection");
  });
  it("unregisters every owned handler", () => { const f = fixture(); expect(f.callbacks.size).toBe(6); f.dispose(); expect(f.callbacks.size).toBe(0); });
});
