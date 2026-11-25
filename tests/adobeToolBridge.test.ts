import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import Ajv from "ajv";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DEFAULT_TOOL_PERMISSIONS } from "../src/main/brainRepository";
import { BrainService, type RuntimeJobManager } from "../src/main/brainService";
import { AdobeDocumentEffectError, type AdobeDocumentService } from "../src/main/adobeDocumentService";
import type { CreativeCloudService } from "../src/main/creativeCloudService";
import type { AdobeDocumentJob } from "../src/shared/adobeDocuments";
import { adobeToolSchemas, declaredAdobeCapabilityPack } from "../src/main/adobeCapabilityPack";
import { ToolExecutor } from "../src/main/toolExecutor";
import { IntegrationResources } from "../src/main/integrationResources";
import type { ToolInvocation, ToolPermissionLevel } from "../src/shared/types";
import catalog from "../tools/catalog.json";

// Real permission/dispatch/resource composition with inert adapters; no brain,
// account sign-in, provider request, shell, engine, or neural training exists.
describe("Adobe host/tool composition", () => {
  const brainId = "adobe-policy-fixture";
  let root: string, executor: ToolExecutor, changed: ((event: { brainId: string; toolId: string }) => void) | undefined;
  let permissions: Map<string, { level: ToolPermissionLevel; revision: number }>;
  let pdf: Pick<AdobeDocumentService, "execute">, cloud: Pick<CreativeCloudService, "execute">;
  let resources: IntegrationResources, release: ReturnType<typeof vi.fn>;
  const invocation = (action = "submit", args: Record<string, unknown> = {}): ToolInvocation => ({
    brainId, toolId: "adobe.document", action, arguments: args
  });
  const policy = (toolId: string, level: ToolPermissionLevel): void => {
    permissions.set(toolId, { level, revision: (permissions.get(toolId)?.revision ?? 0) + 1 });
    changed?.({ brainId, toolId });
  };
  beforeEach(async () => {
    root = await mkdtemp(join(tmpdir(), "omni-adobe-tool-fixture-")); await mkdir(join(root, brainId));
    permissions = new Map(["adobe.document", "adobe.creative-cloud", "web.fetch", "system.files"].map(id => [id, { level: "full", revision: 1 }]));
    const service = { repository: { brainDirectory: () => join(root, brainId) },
      listToolPermissions: async () => [...permissions].map(([toolId, row]) => ({ toolId, label: toolId, ...row, updatedAt: "2026-10-20T00:00:00Z" })),
      onToolPermissionChanged: (listener: typeof changed) => { changed = listener; },
      authorizeInlineImagination: async () => undefined, queueCompletedToolExecution: async () => undefined
    } as unknown as BrainService;
    release = vi.fn(async () => undefined);
    resources = new IntegrationResources({ admitTransfer: async () => ({ release }) });
    const execute: AdobeDocumentService["execute"] = async (id, _action, _args, _request, _signal, context) => {
      await context.assertCurrent(); await resources.admit(id, 100, "inert result");
      return { state: "complete", inert: true };
    };
    pdf = { execute: vi.fn(execute) }; cloud = { execute: vi.fn(execute) };
    executor = new ToolExecutor(service, {} as RuntimeJobManager);
    executor.setAdobeServices(pdf, cloud, resources);
    vi.spyOn(executor as unknown as { audit(): Promise<void> }, "audit").mockResolvedValue(undefined);
  });
  afterEach(async () => { executor.cancel(brainId); await rm(root, { recursive: true, force: true }); });

  it("publishes both Ask-default native actions with exact structured schemas and declared-only examples", () => {
    const schemas = BrainService.prototype.neuralToolSchemas.call({ externalToolSchemas: new Map() } as unknown as BrainService,
      { toolPermissions: DEFAULT_TOOL_PERMISSIONS } as never);
    const pack = declaredAdobeCapabilityPack(), ajv = new Ajv({ strict: false });
    expect(pack.executedHostActions).toBe(false);
    for (const schema of adobeToolSchemas()) {
      expect(DEFAULT_TOOL_PERMISSIONS.find(row => row.toolId === schema.id)?.level).toBe("ask");
      expect(schemas.find(row => row.id === schema.id)).toMatchObject({ ...schema, grant: "ask" });
      expect(Object.keys(catalog.tools.find(row => row.id === schema.id)!.actions).sort()).toEqual([...schema.actions].sort());
      for (const action of schema.actions) expect(pack.records.some(row => row.toolId === schema.id && row.action === action)).toBe(true);
    }
    for (const record of pack.records) {
      const schema = pack.schemas.find(row => row.id === record.toolId)!;
      expect(ajv.compile(schema.actionInputSchemas[record.action!]!)(record.arguments)).toBe(true);
    }
  });
  it("cannot submit through disabled web access even with Full Adobe access", async () => {
    policy("web.fetch", "off");
    expect(await executor.execute(invocation())).toMatchObject({ state: "failed", error: expect.stringContaining("web.fetch") });
    expect(pdf.execute).not.toHaveBeenCalled();
  });
  it("shows the exact required web capability, not administrator consent, and consumes an exact Ask approval", async () => {
    policy("web.fetch", "ask");
    const pending = await executor.execute(invocation(), undefined, "adobe-ask");
    expect(pending).toMatchObject({ state: "approval-required", output: { kind: "connected-app-access",
      permissionSources: [{ toolId: "adobe.document", level: "full" }, { toolId: "web.fetch", level: "ask" }] } });
    expect(pending.output).not.toHaveProperty("osConsentRequired");
    expect(pdf.execute).not.toHaveBeenCalled();
    expect(await executor.execute({ ...invocation(), approvalToken: pending.approvalToken }, undefined, "adobe-ask")).toMatchObject({ state: "complete", output: { inert: true } });
    expect(release).toHaveBeenCalledOnce();
  });
  it("revocation invalidates pending approval and is rechecked inside the adapter", async () => {
    policy("web.fetch", "ask"); const pending = await executor.execute(invocation());
    policy("web.fetch", "off"); policy("web.fetch", "ask");
    expect(await executor.execute({ ...invocation(), approvalToken: pending.approvalToken })).toMatchObject({ state: "approval-required" });
    policy("web.fetch", "full"); let effect = false;
    vi.mocked(pdf.execute).mockImplementation(async (_id, _action, _args, _request, _signal, context) => {
      policy("web.fetch", "off"); await context.assertCurrent(); effect = true; return {};
    });
    expect(await executor.execute(invocation())).toMatchObject({ state: "failed" }); expect(effect).toBe(false);
  });
  it("local retained reviews do not accidentally acquire web/file authority; import does require file access", async () => {
    policy("web.fetch", "off"); policy("system.files", "off");
    expect(await executor.execute(invocation("list"))).toMatchObject({ state: "complete" });
    expect(await executor.execute(invocation("import", { path: join(root, "external.pdf") }))).toMatchObject({ state: "failed", error: expect.stringContaining("system.files") });
    expect(pdf.execute).toHaveBeenCalledOnce();
  });
  it("read-only remote Auto is not relabeled elevated or Ask, but writes still need exact approval", async () => {
    policy("web.fetch", "auto");
    const read: ToolInvocation = { brainId, toolId: "adobe.creative-cloud", action: "libraries", arguments: {} };
    expect(await executor.execute(read)).toMatchObject({ state: "complete" });
    expect(await executor.execute({ ...read, action: "create-library" })).toMatchObject({ state: "approval-required", output: { kind: "connected-app-access" } });
    expect(cloud.execute).toHaveBeenCalledOnce();
  });
  it("preserves actual unknown provider effects instead of presenting Stop as an undo", async () => {
    vi.mocked(pdf.execute).mockImplementation(async () => {
      executor.cancel(brainId);
      throw new AdobeDocumentEffectError("Provider acknowledgement is unknown.", { id: "retained-job", state: "outcome-unknown", cloudWorkMayContinue: true, automaticRetry: false } as AdobeDocumentJob);
    });
    expect(await executor.execute(invocation())).toMatchObject({ state: "failed", dispatchStarted: true,
      error: "Provider acknowledgement is unknown.", output: { state: "outcome-unknown", cloudWorkMayContinue: true, automaticRetry: false } });
  });
});
