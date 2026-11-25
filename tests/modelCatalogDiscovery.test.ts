import { afterEach, expect, it, vi } from "vitest";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ApiTeacherModelDiscoveryService } from "../src/main/apiTeacherModelDiscovery";
import { ExternalAdviceService } from "../src/main/externalAdviceService";
import { ModelCatalogService } from "../src/main/modelCatalogService";
import { APP_MODEL_CONNECTIONS_ID } from "../src/shared/externalAdvice";
const json = (value: unknown): Response => new Response(JSON.stringify(value), { headers: { "content-type": "application/json" } });
const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });

it("retains the complete live provider result if private catalog admission rejects it", async () => {
  const secret = "fixture-owned-key", models = Array.from({ length: 205 }, (_, index) => ({ id: `inert-${index}` }));
  const discovery = new ApiTeacherModelDiscoveryService({ get: async () => secret }, vi.fn<typeof fetch>(async () => json({ data: models })));
  discovery.setModelCatalogRecorder(async () => { throw new Error("Private catalog byte reserve exceeded"); });
  const result = await discovery.discover({ provider: "openai", requestId: "full-live-list" });
  expect(result.models.map(row => row.id)).toEqual(models.map(row => row.id)); expect(result.complete).toBe(true);
  expect(result.catalogWarning).toContain("saving its observation failed"); expect(result.catalogWarning).toContain("byte reserve");
  expect(result.generationCompatibilityVerified).toBe(false); discovery.close();
});

it("retains successful teacher observations only under the current credential/cancellation fence", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-model-observation-fixture-")); roots.push(root);
  const catalog = new ModelCatalogService({ root: join(root, "catalog"), assertAdviceOwner: async () => undefined, admitWrite: async () => undefined });
  const discovery = new ApiTeacherModelDiscoveryService({ get: async () => "inert-key" }, vi.fn<typeof fetch>(async () => json({ data: [{ id: "observed-inert" }] })));
  discovery.setModelCatalogRecorder((result, guard) => catalog.observeTeacher(result, guard));
  await discovery.discover({ provider: "openai", requestId: "current" });
  expect(await catalog.page({ owner: "teacher", provider: "openai" })).toMatchObject({ total: 1, entries: [{ id: "observed-inert", observations: [{ requestId: "current" }] }] });
  discovery.setModelCatalogRecorder(async (result, guard) => {
    discovery.credentialChanged("openai"); await catalog.observeTeacher(result, guard);
  });
  await expect(discovery.discover({ provider: "openai", requestId: "retired" })).rejects.toThrow("credential changed");
  expect((await catalog.page({ owner: "teacher", provider: "openai" })).revision).toBe(1);
  catalog.close(); discovery.close();
});

it("records advice results in the exact brain/channel/provider/endpoint without provider dispatch or context", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-advice-observation-fixture-")); roots.push(root); await mkdir(join(root, "owner"));
  const secrets = { get: vi.fn(async () => undefined), has: vi.fn(async () => false), set: vi.fn(async () => "encrypted" as const), remove: vi.fn(async () => false), persistence: () => "session" as const };
  const client = { stream: vi.fn(async () => { throw new Error("No provider/model execution is allowed"); }) };
  const advice = new ExternalAdviceService(client, secrets, { deviceDirectory: join(root, "device"), brainRoot: () => join(root, "owner"),
    authority: async (brainId, channel) => ({ brainId, channel, enabled: false, revision: 1, ownerEpoch: "inert" }), admitWrite: async () => undefined,
    selectContext: async () => { throw new Error("No user context requested"); }, discoveryFetch: vi.fn<typeof fetch>(async () => json({ models: [{ name: "local-inert:latest" }] })) });
  const catalog = new ModelCatalogService({ root: join(root, "catalog"), assertAdviceOwner: async () => undefined, admitWrite: async () => undefined });
  const current = await advice.settings("one");
  const settings = await advice.configure("one", { channel: "reviewer", expectedRevision: current.revision,
    configuration: { enabled: false, provider: "ollama", endpoint: "http://127.0.0.1:19999/v1", model: "", maxOutputTokens: 50, context: { includeActivity: false, includeTask: false, maxCharacters: 0 } } });
  advice.setModelCatalogRecorder((result, guard) => catalog.observeAdvice(result, guard));
  await advice.discoverModels("one", { channel: "reviewer", requestId: "metadata-only", expectedSettingsRevision: settings.revision, expectedCredentialRevision: 0 });
  const scope = { owner: "advice" as const, brainId: "one", channel: "reviewer" as const, provider: "ollama" as const, endpoint: "http://127.0.0.1:19999/v1" };
  expect(await catalog.page(scope)).toMatchObject({ total: 1, entries: [{ id: "local-inert:latest", observations: [{ sourceEndpoint: "http://127.0.0.1:19999/api/tags" }] }] });
  expect((await catalog.page({ ...scope, brainId: "two" })).total).toBe(0); expect((await catalog.page({ ...scope, channel: "assistant" })).total).toBe(0);
  expect(client.stream).not.toHaveBeenCalled(); expect(secrets.get).not.toHaveBeenCalled();
  advice.close(); catalog.close();
});

it("retains app-wide model choices from explicit metadata discovery without opening a brain", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-app-model-observation-fixture-")); roots.push(root);
  const neverBrain = vi.fn(async (): Promise<never> => { throw new Error("App-wide model setup must not open a brain"); });
  const neverContext = vi.fn(async (): Promise<never> => { throw new Error("No user context requested"); });
  const neverAuthority = vi.fn(async (): Promise<never> => { throw new Error("App-wide setup grants no brain authority"); });
  const secrets = { get: vi.fn(async () => undefined), has: vi.fn(async () => false), set: vi.fn(async () => "encrypted" as const), remove: vi.fn(async () => false), persistence: () => "session" as const };
  const client = { stream: vi.fn(async () => { throw new Error("No model execution is allowed"); }) };
  const advice = new ExternalAdviceService(client, secrets, { deviceDirectory: join(root, "device"), brainRoot: neverBrain,
    authority: neverAuthority, admitWrite: neverBrain, admitDeviceWrite: async () => undefined,
    selectContext: neverContext, discoveryFetch: vi.fn<typeof fetch>(async () => json({ models: [{ name: "shared-inert:latest" }] })) });
  const catalog = new ModelCatalogService({ root: join(root, "catalog"), assertAdviceOwner: neverBrain, admitWrite: async () => undefined });
  advice.setModelCatalogRecorder((result, guard) => result.brainId === APP_MODEL_CONNECTIONS_ID
    ? catalog.observeConnections(result, guard) : catalog.observeAdvice(result, guard));
  const current = await advice.globalSettings();
  const settings = await advice.configureGlobal({ channel: "assistant", expectedRevision: current.revision,
    configuration: { enabled: false, provider: "ollama", endpoint: "http://127.0.0.1:19999/v1", model: "", maxOutputTokens: 50,
      context: { includeActivity: false, includeTask: false, maxCharacters: 0 } } });
  await advice.discoverGlobalModels({ channel: "assistant", requestId: "app-metadata", expectedSettingsRevision: settings.revision, expectedCredentialRevision: 0 });
  expect(await catalog.page({ owner: "connections", channel: "assistant", provider: "ollama", endpoint: "http://127.0.0.1:19999/v1" }))
    .toMatchObject({ total: 1, entries: [{ id: "shared-inert:latest", observations: [{ requestId: "app-metadata" }] }] });
  expect(neverBrain).not.toHaveBeenCalled(); expect(neverContext).not.toHaveBeenCalled(); expect(neverAuthority).not.toHaveBeenCalled();
  expect(client.stream).not.toHaveBeenCalled(); advice.close(); catalog.close();
});
