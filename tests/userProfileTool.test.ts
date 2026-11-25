import { mkdir, mkdtemp, readFile, readdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ToolExecutor } from "../src/main/toolExecutor";
import { BrainService, type RuntimeJobManager } from "../src/main/brainService";
import { DEFAULT_TOOL_PERMISSIONS } from "../src/main/brainRepository";
import { UserProfileService } from "../src/main/userProfileService";
import { declaredUserProfileCapabilityPack } from "../src/main/userProfileCapabilityPack";
import { initialCapabilityCurriculumPacks } from "../src/main/initialCapabilityCurriculum";
import type { BrainDocument, ToolInvocation, ToolPermissionRecord } from "../src/shared/types";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-user-info-tool-")); roots.push(root);
  const brainDirectory = join(root, "fixture-brain"); await mkdir(brainDirectory);
  const profile = new UserProfileService(join(root, "installation-profile"));
  await profile.save({ expectedRevision: 0, fields: { preferredName: "Explicit private label" } });
  let permission: ToolPermissionRecord = { toolId: "user.info", label: "About you", level: "ask", revision: 1, updatedAt: "2026-10-25T12:00:00.000Z" };
  const host = { repository: { brainDirectory: () => brainDirectory }, listToolPermissions: async () => [permission],
    authorizeInlineImagination: async () => undefined } as unknown as BrainService;
  const executor = new ToolExecutor(host, {} as RuntimeJobManager);
  const read = vi.spyOn(profile, "getUserInfo"); executor.setUserProfileService(profile);
  vi.spyOn(executor as unknown as { audit(...args: unknown[]): Promise<void> }, "audit").mockResolvedValue(undefined);
  const invocation: ToolInvocation = { brainId: "fixture-brain", toolId: "user.info", action: "get", arguments: {} };
  return { profile, host, executor, invocation, read, brainDirectory, completed: vi.fn(async () => undefined),
    permission(level: ToolPermissionRecord["level"]) { permission = { ...permission, level, revision: (permission.revision ?? 0) + 1 }; } };
}
describe("permissioned get-user-info native tool without model execution", () => {
  it("honors Off and exact one-use Ask; explicit successful reads follow normal result retention", async () => {
    const f = await fixture(); f.permission("off");
    expect((await f.executor.execute(f.invocation, undefined, undefined, f.completed)).state).toBe("failed");
    expect(f.read).not.toHaveBeenCalled();
    f.permission("ask"); const challenge = await f.executor.execute(f.invocation, undefined, undefined, f.completed);
    expect(challenge.state).toBe("approval-required"); expect(f.read).not.toHaveBeenCalled();
    const approved = { ...f.invocation, approvalToken: challenge.approvalToken };
    const result = await f.executor.execute(approved, undefined, "profile-read-request", f.completed);
    expect(result).toMatchObject({ state: "complete", output: { fields: { preferredName: "Explicit private label" },
      source: "explicit-user-profile", scope: "this-installation" } });
    expect(f.read).toHaveBeenCalledOnce(); expect(f.completed).toHaveBeenCalledExactlyOnceWith(result);
    expect((await f.executor.execute(approved, undefined, undefined, f.completed)).state).toBe("approval-required");
    const intentDirectory = join(f.brainDirectory, "engine", "operational-tool-intents");
    const files = await readdir(intentDirectory); expect(files).toHaveLength(1);
    expect(await readFile(join(intentDirectory, files[0]!), "utf8")).not.toContain("Explicit private label");
  });
  it("rechecks policy after the local read and never returns a payload through a revoked grant", async () => {
    const f = await fixture(); f.permission("auto");
    f.read.mockImplementationOnce(async () => {
      const result = await f.profile.get(); f.permission("off");
      return { ...result, source: "explicit-user-profile", scope: "this-installation" };
    });
    const result = await f.executor.execute(f.invocation, undefined, undefined, f.completed);
    expect(f.read).toHaveBeenCalledOnce();
    expect(result.state).toBe("failed"); expect(result.output).toBeUndefined();
    expect(JSON.stringify(result)).not.toContain("Explicit private label");
  });
  it("returns the complete pasted notes through the permissioned tool without truncating or teaching the export", async () => {
    const f = await fixture();
    const notes = '\n  # Memory export 🌌\r\n\t{"facts":["explicitly supplied"],"ideas":["未整理"]}\n'.repeat(1024);
    await f.profile.save({ expectedRevision: 1, fields: { notes } });
    f.permission("auto");
    const result = await f.executor.execute(f.invocation, undefined, "notes-read-request", f.completed);
    expect(result).toMatchObject({ state: "complete", output: { revision: 2, fields: { notes }, source: "explicit-user-profile" } });
    expect(f.read).toHaveBeenCalledOnce();
    expect(JSON.stringify(declaredUserProfileCapabilityPack())).not.toContain("explicitly supplied");
    const intentDirectory = join(f.brainDirectory, "engine", "operational-tool-intents");
    for (const name of await readdir(intentDirectory)) {
      expect(await readFile(join(intentDirectory, name), "utf8")).not.toContain("explicitly supplied");
    }
  });
  it("does not read through a missing grant or invent any fields for an explicitly cleared profile", async () => {
    const missing = await fixture(); missing.host.listToolPermissions = async () => [];
    const refused = await missing.executor.execute(missing.invocation, undefined, undefined, missing.completed);
    expect(refused.state).toBe("failed"); expect(refused.output).toBeUndefined(); expect(missing.read).not.toHaveBeenCalled();
    const empty = await fixture(); await empty.profile.clear({ expectedRevision: 1 }); empty.permission("auto");
    await expect(empty.executor.execute(empty.invocation, undefined, undefined, empty.completed)).resolves.toMatchObject({
      state: "complete", output: { revision: 2, fields: {}, source: "explicit-user-profile" }
    });
    expect(empty.read).toHaveBeenCalledOnce();
  });
  it("offers no model write/clear operation and rejects operands instead of expanding the read", async () => {
    const f = await fixture(); f.permission("auto");
    for (const invocation of [{ ...f.invocation, action: "save" }, { ...f.invocation, action: "clear" },
      { ...f.invocation, arguments: { path: "/not-a-profile-source" } }]) {
      const result = await f.executor.execute(invocation, undefined, undefined, f.completed);
      expect(result.state).toBe("failed"); expect(result.error).toMatch(/only a read with no arguments/);
    }
    expect(f.read).not.toHaveBeenCalled();
  });
  it("declares the closed native schema and generic learned routes without personal profile injection", async () => {
    expect(DEFAULT_TOOL_PERMISSIONS.find(tool => tool.toolId === "user.info")?.level).toBe("ask");
    const host = { listToolPermissions: async () => [{ toolId: "user.info", level: "ask", label: "About you", updatedAt: "now" }],
      externalToolSchemas: new Map() } as unknown as BrainService;
    const description = await BrainService.prototype.describeTools.call(host, "fixture-brain");
    expect(description.tools).toEqual([expect.objectContaining({ id: "user.info", actions: ["get"],
      actionInputSchemas: { get: { type: "object", properties: {}, required: [], additionalProperties: false } } })]);
    const pack = declaredUserProfileCapabilityPack();
    expect(pack.schemas).toEqual([{ id: "user.info", actions: ["get"], grant: "ask",
      actionInputSchemas: { get: { type: "object", properties: {}, required: [], additionalProperties: false } } }]);
    expect(pack.records.every(record => record.toolId === "user.info" && record.action === "get" && Object.keys(record.arguments).length === 0)).toBe(true);
    expect(pack.sha256).toBe(declaredUserProfileCapabilityPack().sha256);
    const service = await readFile(join(process.cwd(), "src/main/userProfileService.ts"), "utf8");
    expect(service).not.toMatch(/BrainRepository|fetch\(|clipboard|homedir\(|userInfo\(/);
    const teaching = await readFile(join(process.cwd(), "src/main/brainService.ts"), "utf8");
    expect(initialCapabilityCurriculumPacks().find(value => value.id === pack.id)?.sha256).toBe(pack.sha256);
    expect(teaching.includes("const [pack, ...supplements] = initialCapabilityCurriculumPacks();")).toBe(true);
    expect(teaching.includes("this.commitSupplementaryCapabilities(brainId, supplement, signal, authorize)")).toBe(true);
  });
  it("publishes the model schema for new and existing brains while retaining an explicit Off choice", async () => {
    const host = { externalToolSchemas: new Map(), repository: { toolPermissionSnapshot: vi.fn(async () => ({ records: [] })) } } as unknown as BrainService;
    const existing = await BrainService.prototype.listToolPermissions.call(host, "saved-existing-brain");
    expect(existing.find(tool => tool.toolId === "user.info")).toMatchObject({ label: "About you", level: "ask" });
    for (const permissions of [undefined, existing, DEFAULT_TOOL_PERMISSIONS]) {
      const schemas = BrainService.prototype.neuralToolSchemas.call(host, { toolPermissions: permissions } as BrainDocument);
      expect(schemas.find(schema => schema.id === "user.info")).toMatchObject({ actions: ["get"], grant: "ask",
        actionInputSchemas: { get: { type: "object", properties: {}, required: [], additionalProperties: false } } });
      expect(JSON.stringify(schemas)).not.toContain("Explicit private label");
    }
    const disabled = BrainService.prototype.neuralToolSchemas.call(host, { toolPermissions: [{
      toolId: "user.info", label: "About you", level: "off", updatedAt: "2026-10-25T12:00:00.000Z"
    }] } as BrainDocument);
    expect(disabled.some(schema => schema.id === "user.info")).toBe(false);
  });
});
