import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { IpcMain, IpcMainInvokeEvent } from "electron";
import { afterEach, describe, expect, it, vi } from "vitest";
import { registerUserProfileIpc } from "../src/main/userProfileIpc";
import { IPC } from "../src/shared/ipc";
import { ToolExecutor } from "../src/main/toolExecutor";
import { BrainService, type RuntimeJobManager } from "../src/main/brainService";
import { declaredLinkedVaultCapabilityPack, linkedVaultActionSchemas } from "../src/main/linkedVaultCapabilityPack";
import { initialCapabilityCurriculumPacks } from "../src/main/initialCapabilityCurriculum";
import type { LinkedObsidianVaultService } from "../src/main/linkedObsidianVault";
import type { ToolInvocation, ToolPermissionRecord } from "../src/shared/types";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const status = { linked: true, vaultName: "Notes", eligible: true, enabled: true, autoSync: true, revision: 4 };
function bridge() {
  const handlers = new Map<string, (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown>();
  const ipc = { handle: (name: string, handler: (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown) => handlers.set(name, handler),
    removeHandler: (name: string) => { handlers.delete(name); } } as Pick<IpcMain, "handle" | "removeHandler">;
  const linkedVault = { status: vi.fn(async () => status), link: vi.fn(async () => status), unlink: vi.fn(async () => ({ ...status, linked: false })),
    setEnabled: vi.fn(async () => status), setAutoSync: vi.fn(async () => status) };
  const trust = vi.fn(), select = vi.fn(async (): Promise<string | null> => "/native-picked-vault"), event = { sender: { id: 1 } } as IpcMainInvokeEvent;
  const dispose = registerUserProfileIpc({ ipc, service: { get: vi.fn(), save: vi.fn(), clear: vi.fn() },
    requireTrustedSender: trust, linkedVault, selectLinkedVault: select });
  const call = (key: keyof typeof IPC.userProfile, ...args: unknown[]) => handlers.get(IPC.userProfile[key])!(event, ...args);
  return { call, dispose, handlers, linkedVault, trust, select };
}

describe("linked vault trusted settings bridge", () => {
  it("uses only native selection, keeps status content-free and validates exact checkbox operands", async () => {
    const f = bridge();
    expect(() => f.call("linkObsidianVault", "/forged/path")).toThrow(/native folder picker/);
    expect(f.select).not.toHaveBeenCalled();
    await expect(f.call("linkObsidianVault")).resolves.toEqual({ kind: "linked", status });
    expect(f.linkedVault.link).toHaveBeenCalledExactlyOnceWith("/native-picked-vault");
    await f.call("vaultStatus", "brain"); expect(f.linkedVault.status).toHaveBeenCalledWith("brain");
    await f.call("setVaultAccess", { brainId: "brain", enabled: true });
    expect(f.linkedVault.setEnabled).toHaveBeenCalledExactlyOnceWith("brain", true);
    for (const request of [{ brainId: "../brain", enabled: true }, { brainId: "brain", enabled: 1 },
      { brainId: "brain", enabled: true, path: "/forged" }]) expect(() => f.call("setVaultAccess", request)).toThrow();
    f.dispose(); expect(f.handlers.size).toBe(0);
  });
  it("checks trust before every operation, handles cancellation and hides private path failures", async () => {
    const f = bridge(); f.select.mockResolvedValueOnce(null);
    await expect(f.call("linkObsidianVault")).resolves.toEqual({ kind: "cancelled" });
    f.select.mockRejectedValueOnce(new Error("/private-vault-path"));
    const result = await f.call("linkObsidianVault");
    expect(result).toMatchObject({ kind: "failed" }); expect(JSON.stringify(result)).not.toContain("/private");
    f.trust.mockImplementation(() => { throw new Error("untrusted"); });
    for (const key of ["vaultStatus", "linkObsidianVault", "unlinkObsidianVault", "setVaultAccess", "setVaultAutoSync"] as const)
      expect(() => f.call(key)).toThrow("untrusted");
    f.dispose();
  });
  it("sets only the global auto-sync checkbox through its exact trusted request", async () => {
    const f = bridge();
    await f.call("setVaultAutoSync", { enabled: false });
    expect(f.linkedVault.setAutoSync).toHaveBeenCalledExactlyOnceWith(false);
    expect(f.linkedVault.setEnabled).not.toHaveBeenCalled();
    for (const args of [[], [{ enabled: 1 }], [{ enabled: true, brainId: "not-a-global-setting" }], [{ enabled: true }, {}]])
      expect(() => f.call("setVaultAutoSync", ...args)).toThrow();
    f.dispose();
  });
});

async function toolFixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-vault-tool-")); roots.push(root);
  const brainDirectory = join(root, "inert-brain"); await mkdir(brainDirectory);
  let epoch = "link-1";
  const permissions: ToolPermissionRecord[] = ["user.vault", "system.files"].map(toolId => ({ toolId, label: toolId, level: "auto", revision: 1, updatedAt: "now" }));
  const host = { repository: { brainDirectory: () => brainDirectory }, listToolPermissions: async () => permissions,
    authorizeInlineImagination: async () => undefined } as unknown as BrainService;
  const executor = new ToolExecutor(host, {} as RuntimeJobManager);
  const vault = { status: vi.fn(async () => status), accessRevision: vi.fn(async () => epoch),
    read: vi.fn(async (_id: string, _path?: string, check?: () => Promise<void>) => { await check?.(); return { path: "Note.md", text: "PRIVATE_VAULT_NOTE_PAYLOAD", sha256: "a".repeat(64), revision: 4 }; }),
    write: vi.fn(async (_id: string, _request: unknown, check?: () => Promise<void>) => { await check?.(); return { path: "Note.md", sha256: "b".repeat(64), revision: 5 }; }) };
  executor.setLinkedVault(vault as unknown as LinkedObsidianVaultService);
  vi.spyOn(executor as unknown as { audit(...args: unknown[]): Promise<void> }, "audit").mockResolvedValue(undefined);
  const invocation: ToolInvocation = { brainId: "inert-brain", toolId: "user.vault", action: "read", arguments: { path: "Note.md" } };
  return { executor, vault, invocation, permissions, setEpoch: () => { epoch = "link-2"; }, completed: vi.fn(async () => undefined) };
}

describe("linked vault native dispatch without any engine", () => {
  it("ANDs file permissions, permits the explicitly linked Auto scope and rechecks before returning text", async () => {
    const f = await toolFixture(); f.permissions[1]!.level = "off";
    expect((await f.executor.execute(f.invocation, undefined, undefined, f.completed)).state).toBe("failed");
    expect(f.vault.read).not.toHaveBeenCalled();
    f.permissions[1]!.level = "auto";
    expect(await f.executor.execute(f.invocation, undefined, undefined, f.completed)).toMatchObject({ state: "complete", output: { text: "PRIVATE_VAULT_NOTE_PAYLOAD" } });
    f.vault.read.mockImplementationOnce(async (_id, _path, check) => {
      f.permissions[1]!.level = "off"; await check?.(); return { path: "Note.md", text: "hidden", sha256: "a".repeat(64), revision: 4 };
    });
    const revoked = await f.executor.execute(f.invocation, undefined, undefined, f.completed);
    expect(revoked.state).toBe("failed"); expect(revoked.output).toBeUndefined();
  });
  it("binds Ask approval to the link/access epoch, and requires hash-checked writes", async () => {
    const f = await toolFixture(); f.permissions[1]!.level = "ask";
    const challenge = await f.executor.execute(f.invocation, undefined, undefined, f.completed);
    expect(challenge.state).toBe("approval-required"); f.setEpoch();
    expect((await f.executor.execute({ ...f.invocation, approvalToken: challenge.approvalToken }, undefined, undefined, f.completed)).state).toBe("approval-required");
    expect(f.vault.read).not.toHaveBeenCalled();
    f.permissions[1]!.level = "auto";
    const write = { ...f.invocation, action: "write", arguments: { path: "Note.md", text: "replacement", expectedHash: "a".repeat(64) } };
    const writeReview = await f.executor.execute(write, undefined, undefined, f.completed);
    expect(writeReview.state).toBe("approval-required");
    expect((await f.executor.execute({ ...write, approvalToken: writeReview.approvalToken }, undefined, undefined, f.completed)).state).toBe("complete");
    expect(f.vault.write).toHaveBeenCalledOnce();
    f.permissions[0]!.level = "full"; f.permissions[1]!.level = "full";
    expect((await f.executor.execute({ ...write, arguments: { path: "Note.md", text: "replacement" } }, undefined, undefined, f.completed)).state).toBe("failed");
    expect(f.vault.write).toHaveBeenCalledOnce();
  });
  it("publishes exact closed schemas and teaches public routes without vault contents", async () => {
    const f = await toolFixture();
    const page = await BrainService.prototype.describeTools.call({ listToolPermissions: async () => f.permissions, externalToolSchemas: new Map() }, "brain");
    expect(page.tools.find(tool => tool.id === "user.vault")?.actionInputSchemas).toEqual(linkedVaultActionSchemas());
    const pack = declaredLinkedVaultCapabilityPack();
    expect(initialCapabilityCurriculumPacks().find(item => item.id === pack.id)?.sha256).toBe(pack.sha256);
    expect(JSON.stringify(pack)).not.toContain("PRIVATE_VAULT_NOTE_PAYLOAD");
  });
});

describe("loaded-only vault encoding policy boundary", () => {
  it("keeps ordinary callers on pretrain, and uses encode only for the explicit loaded option", async () => {
    const request = vi.fn(async (_method: string, _params: Record<string, unknown>) => { throw new Error("inert request boundary; no engine"); });
    const host = { repository: { get: vi.fn(async () => ({})), trainingSourceByContentHash: vi.fn(async () => undefined), brainDirectory: () => "/inert-not-opened" },
      engine: { request }, preflightStart: vi.fn(), requireInstanceLoaded: vi.fn() };
    const prototype = BrainService.prototype as unknown as {
      learnStructuredExperienceUnlocked(id: string, experience: { content: string; name: string; sourceLabel: string }, signal?: AbortSignal,
        admission?: { loadedOnly: true; beforeAdmission?: () => Promise<void>; policy?: "encode" }): Promise<unknown>;
    };
    const experience = { content: '{"text":"inert source"}', name: "Note", sourceLabel: "vault" };
    await expect(prototype.learnStructuredExperienceUnlocked.call(host, "inert", experience)).rejects.toThrow("inert request boundary");
    expect(request.mock.calls[0]?.[1]).toMatchObject({ policy: "pretrain" });
    const beforeAdmission = vi.fn(async () => undefined);
    await expect(prototype.learnStructuredExperienceUnlocked.call(host, "inert", experience, undefined,
      { loadedOnly: true, beforeAdmission, policy: "encode" })).rejects.toThrow("inert request boundary");
    expect(request.mock.calls[1]?.[1]).toMatchObject({ policy: "encode" });
    expect(host.preflightStart).toHaveBeenCalledOnce(); expect(beforeAdmission).toHaveBeenCalledOnce();
    expect(host.requireInstanceLoaded).toHaveBeenCalledTimes(2);
  });
});
