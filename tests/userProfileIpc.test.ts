import type { IpcMain, IpcMainInvokeEvent } from "electron";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { describe, expect, it, vi } from "vitest";
import { registerUserProfileIpc } from "../src/main/userProfileIpc";
import { IPC } from "../src/shared/ipc";
import type { UserProfileVaultImport, UserProfileAiExportImport } from "../src/shared/userProfile";

describe("explicit trusted profile form IPC", () => {
  function fixture(selectObsidianVault?: () => Promise<UserProfileVaultImport | null>, checkResources?: (textUnits: number) => Promise<void>,
    selectAiExports?: () => Promise<UserProfileAiExportImport | null>) {
    const handlers = new Map<string, (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown>();
    const ipc = { handle: (name: string, handler: (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown) => { handlers.set(name, handler); },
      removeHandler: (name: string) => { handlers.delete(name); } } as Pick<IpcMain, "handle" | "removeHandler">;
    const empty = { revision: 0, fields: {} }, service = { get: vi.fn(async () => empty), save: vi.fn(async (_value: unknown) => empty), clear: vi.fn(async (_value: unknown) => empty) };
    const event = { sender: { id: 7 } } as IpcMainInvokeEvent, trust = vi.fn(), dispose = registerUserProfileIpc({ ipc, service, requireTrustedSender: trust, selectObsidianVault, checkResources, selectAiExports });
    return { handlers, service, event, trust, dispose };
  }
  it("uses trusted sender checks for every read/write/clear and removes all handlers", async () => {
    const f = fixture(), save = { expectedRevision: 0, fields: { preferredName: "Entered", notes: "\n  pasted memory 🌌\r\n\tverbatim\n" } }, clear = { expectedRevision: 1 };
    await f.handlers.get(IPC.userProfile.get)!(f.event);
    await f.handlers.get(IPC.userProfile.save)!(f.event, save);
    await f.handlers.get(IPC.userProfile.clear)!(f.event, clear);
    expect(f.trust).toHaveBeenCalledTimes(3); expect(f.service.save).toHaveBeenCalledExactlyOnceWith(save);
    expect(f.service.clear).toHaveBeenCalledExactlyOnceWith(clear);
    f.trust.mockImplementation(() => { throw new Error("untrusted frame"); });
    for (const channel of Object.values(IPC.userProfile)) expect(() => f.handlers.get(channel)!(f.event, {})).toThrow(/untrusted frame/);
    expect(f.service.get).toHaveBeenCalledOnce(); expect(f.service.save).toHaveBeenCalledOnce(); expect(f.service.clear).toHaveBeenCalledOnce();
    f.dispose(); expect(f.handlers.size).toBe(0);
  });
  it("requires exact form requests and connects the existing preload/startup paths outside brain roots", async () => {
    const f = fixture();
    expect(() => f.handlers.get(IPC.userProfile.get)!(f.event, {})).toThrow(/no arguments/);
    expect(() => f.handlers.get(IPC.userProfile.save)!(f.event)).toThrow(/one request/);
    expect(() => f.handlers.get(IPC.userProfile.clear)!(f.event, {}, {})).toThrow(/one revision-bound/);
    expect(() => f.handlers.get(IPC.userProfile.importObsidianVault)!(f.event, { path: "/not-a-picker-grant" })).toThrow(/no path or arguments/);
    f.dispose();
    const startup = await readFile(join(process.cwd(), "src/main/index.ts"), "utf8"), preload = await readFile(join(process.cwd(), "src/preload/index.ts"), "utf8");
    expect(startup).toContain('new UserProfileService(join(app.getPath("userData"), "user-profile"), undefined, userProfileResources, userProfileAttachments)');
    expect(startup).toContain('new UserProfileAttachmentStore(join(app.getPath("userData"), "user-profile"), userProfileResources)');
    expect(startup).toContain("tools.setUserProfileService(userProfile)");
    expect(startup).toContain("registerUserProfileIpc({ ipc: ipcMain, requireTrustedSender, service: userProfile,");
    expect(startup).toContain('title: "Import Obsidian vault notes · choose the vault folder", properties: ["openDirectory"]');
    expect(startup).toContain("readObsidianVault(selectedDirectory, userProfileResources)");
    expect(startup).toContain("new UserProfileResources(profileAdmission");
    expect(preload).toContain("get: () => invoke(IPC.userProfile.get)");
    expect(preload).toContain("save: request => invoke(IPC.userProfile.save, request)");
    expect(preload).toContain("clear: request => invoke(IPC.userProfile.clear, request)");
    expect(preload).toContain("importObsidianVault: () => invoke(IPC.userProfile.importObsidianVault)");
    expect(preload).toContain("checkResources: request => invoke(IPC.userProfile.checkResources, request)");
    expect(preload).toContain("importAiExports: () => invoke(IPC.userProfile.importAiExports)");
    expect(startup).toContain('properties: ["openFile", "multiSelections"]');
    expect(startup).toContain("readAiInterfaceExports(selection.filePaths, userProfileResources)");
  });
  it("imports multiple AI exports through one native picker without saving or accepting renderer paths", async () => {
    let finish!: (value: UserProfileAiExportImport) => void;
    const select = vi.fn(() => new Promise<UserProfileAiExportImport>(resolve => { finish = resolve; }));
    const f = fixture(undefined, undefined, select), invoke = f.handlers.get(IPC.userProfile.importAiExports)!;
    expect(() => invoke(f.event, ["/not-a-picker-grant.zip"])).toThrow(/no path or arguments/);
    const first = invoke(f.event), second = invoke(f.event);
    expect(first).toBe(second); expect(select).toHaveBeenCalledOnce();
    const data: UserProfileAiExportImport = { text: "Historical conversations", sourceNames: ["ChatGPT.zip", "Claude.zip"],
      archiveCount: 2, conversationCount: 3, messageCount: 8, skippedFileCount: 2 };
    finish(data); await expect(first).resolves.toEqual({ ...data, kind: "imported" });
    expect(f.service.get).not.toHaveBeenCalled(); expect(f.service.save).not.toHaveBeenCalled(); expect(f.service.clear).not.toHaveBeenCalled();
    f.dispose();
  });
  it("keeps AI export cancellations and errors private, and rejects results after sender revocation", async () => {
    const cancel = fixture(undefined, undefined, async () => null);
    await expect(cancel.handlers.get(IPC.userProfile.importAiExports)!(cancel.event)).resolves.toEqual({ kind: "cancelled" });
    const failure = fixture(undefined, undefined, async () => { throw new Error("PRIVATE-HISTORY /secret/location"); });
    const failed = await failure.handlers.get(IPC.userProfile.importAiExports)!(failure.event);
    expect(failed).toMatchObject({ kind: "failed" }); expect(JSON.stringify(failed)).not.toMatch(/PRIVATE|secret/);
    const revoked = fixture(undefined, undefined, async () => {
      revoked.trust.mockImplementation(() => { throw new Error("untrusted frame"); });
      return { text: "PRIVATE-HISTORY", sourceNames: ["Secret.zip"], archiveCount: 1, conversationCount: 1, messageCount: 2, skippedFileCount: 0 };
    });
    const result = await revoked.handlers.get(IPC.userProfile.importAiExports)!(revoked.event);
    expect(result).toMatchObject({ kind: "failed" }); expect(JSON.stringify(result)).not.toContain("PRIVATE-HISTORY");
    for (const f of [cancel, failure, revoked]) { expect(f.service.save).not.toHaveBeenCalled(); f.dispose(); }
  });
  it("opens one native selection per sender, returns draft data only, and never saves or teaches", async () => {
    let finish!: (value: UserProfileVaultImport) => void;
    const select = vi.fn(() => new Promise<UserProfileVaultImport>(resolve => { finish = resolve; })), f = fixture(select);
    const invoke = f.handlers.get(IPC.userProfile.importObsidianVault)!;
    const first = invoke(f.event), second = invoke(f.event);
    expect(first).toBe(second); expect(select).toHaveBeenCalledOnce();
    const data = { vaultName: "Example vault", text: "## Notes.md\n---\naliases: [Example]\n---\nLinks to [[Other note]].",
      noteCount: 1, skippedFileCount: 2, excludedDirectoryCount: 1 };
    finish(data);
    await expect(first).resolves.toEqual({ ...data, kind: "imported" });
    expect(f.service.get).not.toHaveBeenCalled(); expect(f.service.save).not.toHaveBeenCalled(); expect(f.service.clear).not.toHaveBeenCalled();
    f.dispose(); expect(f.handlers.size).toBe(0);
  });
  it("cancels safely, hides raw filesystem errors and rechecks sender trust after reading", async () => {
    const cancel = fixture(async () => null);
    await expect(cancel.handlers.get(IPC.userProfile.importObsidianVault)!(cancel.event)).resolves.toEqual({ kind: "cancelled" });
    const failure = fixture(async () => { throw new Error("PRIVATE-VAULT-CONTENT /secret/location"); });
    const failed = await failure.handlers.get(IPC.userProfile.importObsidianVault)!(failure.event);
    expect(failed).toMatchObject({ kind: "failed" });
    expect(JSON.stringify(failed)).not.toMatch(/PRIVATE|secret/);
    const revoked = fixture(async () => {
      revoked.trust.mockImplementation(() => { throw new Error("untrusted frame"); });
      return { vaultName: "Secret", text: "PRIVATE-NOTE", noteCount: 1, skippedFileCount: 0, excludedDirectoryCount: 0 };
    });
    const result = await revoked.handlers.get(IPC.userProfile.importObsidianVault)!(revoked.event);
    expect(result).toMatchObject({ kind: "failed" }); expect(JSON.stringify(result)).not.toContain("PRIVATE-NOTE");
    for (const f of [cancel, failure, revoked]) { expect(f.service.save).not.toHaveBeenCalled(); f.dispose(); }
  });
  it("preflights large authored text against resources without sending its contents or imposing a text quota", async () => {
    const check = vi.fn(async () => undefined), f = fixture(undefined, check), invoke = f.handlers.get(IPC.userProfile.checkResources)!;
    await expect(invoke(f.event, { textUnits: 5_000_000 })).resolves.toEqual({ allowed: true });
    expect(check).toHaveBeenCalledWith(5_000_000);
    for (const args of [[], [{ textUnits: -1 }], [{ textUnits: 1, text: "PRIVATE-NOTES" }]])
      expect(() => invoke(f.event, ...args)).toThrow();
    check.mockRejectedValueOnce(new Error("PRIVATE-RESOURCE-DETAIL"));
    const result = await invoke(f.event, { textUnits: 5_000_000 });
    expect(result).toMatchObject({ allowed: false });
    expect(JSON.stringify(result)).toContain("RCC"); expect(JSON.stringify(result)).not.toContain("PRIVATE");
    expect(f.service.save).not.toHaveBeenCalled(); f.dispose();
  });
});
