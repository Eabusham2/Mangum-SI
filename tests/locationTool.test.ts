import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import Ajv from "ajv";
import { ToolExecutor } from "../src/main/toolExecutor";
import { BrainService, type RuntimeJobManager } from "../src/main/brainService";
import { DEFAULT_TOOL_PERMISSIONS } from "../src/main/brainRepository";
import { LocationService } from "../src/main/locationService";
import { declaredLocationCapabilityPack } from "../src/main/locationCapabilityPack";
import type { ToolInvocation, ToolPermissionRecord, BrainDocument } from "../src/shared/types";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-location-tools-")); roots.push(root);
  const directory = join(root, "synthetic-owner"); await mkdir(directory);
  let permission: ToolPermissionRecord = { toolId: "system.location", label: "Location / GPS", level: "ask", revision: 1, updatedAt: "2026-10-25T00:00:00Z" };
  const host = { repository: { brainDirectory: () => directory }, listToolPermissions: async () => [permission], authorizeInlineImagination: async () => undefined } as unknown as BrainService;
  const executor = new ToolExecutor(host, {} as RuntimeJobManager);
  vi.spyOn(executor as unknown as { audit(...args: unknown[]): Promise<void> }, "audit").mockResolvedValue(undefined);
  const current = vi.fn(async () => ({ coords: { latitude: 12, longitude: 34, accuracy: 25 }, timestamp: 1700000000000 }));
  const location = new LocationService({ host: { current, capabilities: vi.fn() }, authorize: async () => undefined }); executor.setLocationService(location);
  const invocation: ToolInvocation = { brainId: "synthetic-owner", toolId: "system.location", action: "current", arguments: {} };
  return { executor, current, invocation, permission(level: ToolPermissionRecord["level"]) { permission = { ...permission, level, revision: (permission.revision ?? 0) + 1 }; } };
}

describe("native location-tool policy and schema; no engine or live device location", () => {
  it("honors Off, exact single-use Ask and normal completed-result retention", async () => {
    const f = await fixture(), retained = vi.fn(async () => undefined);
    f.permission("off"); expect((await f.executor.execute(f.invocation)).state).toBe("failed"); expect(f.current).not.toHaveBeenCalled();
    f.permission("ask"); const approval = await f.executor.execute(f.invocation);
    expect(approval.state).toBe("approval-required"); expect(f.current).not.toHaveBeenCalled();
    const approved = { ...f.invocation, approvalToken: approval.approvalToken };
    const result = await f.executor.execute(approved, undefined, undefined, retained);
    expect(result).toMatchObject({ state: "complete", output: { format: "omni-location", coords: { accuracy: 25 } } });
    expect(f.current).toHaveBeenCalledOnce(); expect(retained).toHaveBeenCalledExactlyOnceWith(result);
    expect((await f.executor.execute(approved)).state).toBe("approval-required");
  });
  it("does not expose a fix when permission changes during device access", async () => {
    const f = await fixture(); f.permission("auto");
    f.current.mockImplementationOnce(async () => { f.permission("off"); return { coords: { latitude: 12, longitude: 34, accuracy: 25 }, timestamp: 1700000000000 }; });
    const result = await f.executor.execute(f.invocation); expect(result.state).toBe("failed"); expect(result.output).toBeUndefined();
  });
  it("publishes the native tool with a bounded closed schema, Ask default, and no location in curriculum", async () => {
    expect(DEFAULT_TOOL_PERMISSIONS.find(row => row.toolId === "system.location")?.level).toBe("ask");
    const host = { externalToolSchemas: new Map() } as unknown as BrainService;
    const schemas = BrainService.prototype.neuralToolSchemas.call(host, { toolPermissions: DEFAULT_TOOL_PERMISSIONS } as BrainDocument);
    const location = schemas.find(schema => schema.id === "system.location");
    expect(location).toMatchObject({ actions: ["capabilities", "current"], grant: "ask" });
    const validate = new Ajv().compile(location!.actionInputSchemas!.current!);
    expect(validate({})).toBe(true); expect(validate({ timeoutMs: 60001 })).toBe(false);
    expect(validate({ watch: true })).toBe(false);
    const disabled = BrainService.prototype.neuralToolSchemas.call(host, { toolPermissions: [{ toolId: "system.location", label: "Location", level: "off", updatedAt: "now" }] } as BrainDocument);
    expect(disabled.some(schema => schema.id === "system.location")).toBe(false);
    const pack = declaredLocationCapabilityPack(); expect(pack.executedHostActions).toBe(false);
    expect(pack.sha256).toBe(declaredLocationCapabilityPack().sha256);
    for (const row of pack.records) expect(new Ajv().compile(location!.actionInputSchemas![row.action!]!)(row.arguments)).toBe(true);
    expect(schemas.find(schema => schema.id === "maps.search")?.actions).toContain("reverse");
  });
});
