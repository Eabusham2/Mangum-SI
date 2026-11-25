/** Native-picker/bridge contracts only; no user files, brain or training. */
import type { IpcMain, IpcMainInvokeEvent } from "electron";
import { describe, expect, it, vi } from "vitest";
import { registerUserProfileIpc } from "../src/main/userProfileIpc";
import { IPC } from "../src/shared/ipc";
import type { UserProfileAttachment } from "../src/shared/userProfile";

const attachments: UserProfileAttachment[] = [{ id: "staged-file", name: "About me.pdf", kind: "file", fileCount: 1, bytes: 100 }];
function fixture() {
  const handlers = new Map<string, (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown>();
  const ipc = { handle: (name: string, handler: (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown) => handlers.set(name, handler),
    removeHandler: (name: string) => { handlers.delete(name); } } as Pick<IpcMain, "handle" | "removeHandler">;
  const trust = vi.fn(), select = vi.fn<NonNullable<Parameters<typeof registerUserProfileIpc>[0]["selectPersonalMaterial"]>>(async () => ({ attachments, skippedFileCount: 0 }));
  const discard = vi.fn(async (_request: { ids: string[] }) => undefined);
  const service = { get: vi.fn(), save: vi.fn(), clear: vi.fn() };
  const dispose = registerUserProfileIpc({ ipc, service, requireTrustedSender: trust, selectPersonalMaterial: select, discardPersonalMaterial: discard });
  const event = { sender: { id: 1 } } as IpcMainInvokeEvent;
  return { trust, select, discard, service, dispose, event,
    call: (channel: string, ...args: unknown[]) => handlers.get(channel)!(event, ...args),
    other: (channel: string, ...args: unknown[]) => handlers.get(channel)!({ sender: { id: 2 } } as IpcMainInvokeEvent, ...args) };
}

describe("personal file/folder native picker bridge", () => {
  it("returns private attachment metadata only and never saves or learns on selection", async () => {
    const f = fixture();
    await expect(f.call(IPC.userProfile.attachPersonalMaterial, { selection: "files", requestId: "own-picker" })).resolves.toEqual({ kind: "attached", attachments, skippedFileCount: 0 });
    expect(f.select).toHaveBeenCalledWith("files", f.event, expect.any(AbortSignal));
    expect(f.service.save).not.toHaveBeenCalled(); expect(f.service.clear).not.toHaveBeenCalled(); f.dispose();
  });

  it("rejects arbitrary paths, unknown selections and untrusted frames before any file access", () => {
    const f = fixture();
    for (const request of [{ selection: "files", path: "/not-picker-approved" }, { selection: "everything" },
      { selection: "folders", requestId: "../outside" }])
      expect(() => f.call(IPC.userProfile.attachPersonalMaterial, request)).toThrow();
    f.trust.mockImplementation(() => { throw new Error("untrusted frame"); });
    for (const channel of [IPC.userProfile.attachPersonalMaterial, IPC.userProfile.cancelPersonalMaterial, IPC.userProfile.discardPersonalMaterial])
      expect(() => f.call(channel, {})).toThrow("untrusted frame");
    expect(f.select).not.toHaveBeenCalled(); expect(f.discard).not.toHaveBeenCalled(); f.dispose();
  });

  it("deduplicates only its exact pending request and cancellation never targets another request or window", async () => {
    const f = fixture(); let finish!: (value: { attachments: UserProfileAttachment[]; skippedFileCount: number }) => void;
    let signal!: AbortSignal;
    f.select.mockImplementationOnce(async (_kind, _event, owned) => { signal = owned; return new Promise(resolve => { finish = resolve; }); });
    const pending = f.call(IPC.userProfile.attachPersonalMaterial, { selection: "folders", requestId: "picker-one" });
    expect(f.call(IPC.userProfile.attachPersonalMaterial, { selection: "folders", requestId: "picker-one" })).toBe(pending);
    expect(f.call(IPC.userProfile.attachPersonalMaterial, { selection: "files", requestId: "picker-two" })).toMatchObject({ kind: "failed" });
    f.other(IPC.userProfile.cancelPersonalMaterial, { requestId: "picker-one" });
    f.call(IPC.userProfile.cancelPersonalMaterial, { requestId: "picker-two" }); expect(signal.aborted).toBe(false);
    f.call(IPC.userProfile.cancelPersonalMaterial, { requestId: "picker-one" }); expect(signal.aborted).toBe(true);
    finish({ attachments, skippedFileCount: 0 }); await expect(pending).resolves.toEqual({ kind: "cancelled" });
    expect(f.discard).toHaveBeenCalledExactlyOnceWith({ ids: [attachments[0]!.id] }); f.dispose();
  });

  it("discards only staged copies if the originating frame loses trust after the picker completes", async () => {
    const f = fixture();
    f.select.mockImplementationOnce(async () => { f.trust.mockImplementation(() => { throw new Error("revoked"); }); return { attachments, skippedFileCount: 0 }; });
    const result = await f.call(IPC.userProfile.attachPersonalMaterial, { selection: "files" });
    expect(result).toMatchObject({ kind: "failed" }); expect(JSON.stringify(result)).not.toContain(attachments[0]!.name);
    expect(f.discard).toHaveBeenCalledWith({ ids: [attachments[0]!.id] }); expect(f.service.save).not.toHaveBeenCalled(); f.dispose();
  });

  it("sanitizes filesystem failures and supports explicit staged cleanup without path grants", async () => {
    const f = fixture(); f.select.mockRejectedValueOnce(new Error("ENOENT /PRIVATE/source/name"));
    const result = await f.call(IPC.userProfile.attachPersonalMaterial, { selection: "files" });
    expect(result).toMatchObject({ kind: "failed" }); expect(JSON.stringify(result)).not.toContain("/PRIVATE");
    expect(() => f.call(IPC.userProfile.discardPersonalMaterial, { ids: ["staged-file"], path: "/PRIVATE" })).toThrow();
    await f.call(IPC.userProfile.discardPersonalMaterial, { ids: ["staged-file"] });
    expect(f.discard).toHaveBeenCalledWith({ ids: ["staged-file"] }); f.dispose();
  });
});
