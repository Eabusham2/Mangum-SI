/** Mock HTTP + tiny SQLite journals only. No account, model, engine or neural learning. */
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiTeacherTrainingService } from "../src/main/teacherTraining";
import { ApiTeacherStore, apiTeacherSha256, validateApiTeacherJob } from "../src/main/apiTeacherStore";
import { ApiTeacherModelDiscoveryService } from "../src/main/apiTeacherModelDiscovery";
import { apiTeacherHttpRequest, apiTeacherResponseText } from "../src/main/apiTeacherProviders";
import { modelProviderCredentialSlot } from "../src/main/modelProviderCredentials";
import { MODEL_PROVIDERS, modelProviderEndpoint } from "../src/shared/modelProviders";
import type { ApiTeacherProvider } from "../src/shared/types";

const remoteCheck = vi.hoisted(() => vi.fn(async (_url: URL) => "public"));
vi.mock("../src/main/brainService", () => ({ assertSafeRemoteUrl: remoteCheck }));
const roots: string[] = [], services: ApiTeacherTrainingService[] = [];
afterEach(async () => {
  for (const service of services.splice(0)) await service.close();
  for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true });
  remoteCheck.mockReset(); remoteCheck.mockResolvedValue("public");
});
const json = (value: unknown) => new Response(JSON.stringify(value), { headers: { "content-type": "application/json" } });
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-teacher-connections-")); roots.push(root);
  const values = new Map<string, string>();
  const secrets = { get: vi.fn(async (id: string) => values.get(id)),
    set: vi.fn(async (id: string, key: string) => { values.set(id, key); }),
    remove: vi.fn(async (id: string) => { values.delete(id); }), persistence: () => "encrypted" as const };
  const fetcher = vi.fn<typeof fetch>(async () => json({ choices: [{ message: { content: "synthetic lesson" } }] }));
  const learn = vi.fn(async (brainId: string, input: { content: string }) => ({ brain: { id: brainId }, source: {
    id: "source-a", name: "teacher", kind: "text", bytes: Buffer.byteLength(input.content), learnedIdeas: 1,
    learnedConcepts: 1, learnedSynapses: 1, learnedParameterSteps: 1, parametersChanged: true,
    importedAt: new Date().toISOString(), rawTextRetained: false, contentHash: apiTeacherSha256(input.content), policy: "pretrain"
  }, warnings: [] }));
  const service = new ApiTeacherTrainingService({ preflightStart: async () => undefined, learnStructuredExperience: learn } as never,
    secrets as never, { brainRoot: async () => root, admitWrite: async () => undefined }, fetcher);
  services.push(service); return { service, root, values, secrets, fetcher, learn };
}
async function complete(service: ApiTeacherTrainingService, id: string) {
  await vi.waitFor(async () => expect((await service.list("brain-a")).find(job => job.id === id)?.state).toBe("complete"), { timeout: 3_000 });
}

describe("registry-backed API teacher connections", () => {
  it("preserves an opaque absolute MLX model path through inventory, durable submission and the actual HTTP body", async () => {
    const value = await fixture(), path = `/Users/example/Models/${"long-model-directory/".repeat(12)}Qwen Local`;
    value.fetcher.mockResolvedValueOnce(json({ data: [{ id: path }] }));
    const listed = await value.service.discoverModels({ provider: "mlx-lm", requestId: "mlx-path-inventory" });
    expect(listed.models).toMatchObject([{ provider: "mlx-lm", id: path }]);
    const job = await value.service.start({ brainId: "brain-a", requestId: "mlx-path-submit", provider: "mlx-lm", model: path, prompts: ["question"] });
    await complete(value.service, job.id);
    expect(JSON.parse(String(value.fetcher.mock.calls[1]?.[1]?.body)).model).toBe(path);
    expect(JSON.parse(value.learn.mock.calls[0]![1].content).teacher.model).toBe(path);
    expect(() => apiTeacherHttpRequest("openai", { model: path, prompt: "question", maxOutputTokens: 12, credential: "unused" })).toThrow();
    expect(() => apiTeacherHttpRequest("ollama", { model: path, prompt: "question", maxOutputTokens: 12 })).toThrow();
  });
  it("uses every optional local preset as a real selected compatible HTTP endpoint, with no implicit credential", () => {
    const definitions = MODEL_PROVIDERS.filter(value => value.teacher && value.kind === "local" && value.key === "optional");
    expect(definitions.map(value => value.id)).toEqual(expect.arrayContaining(["tensorfold", "prismml", "bitnet", "mlx-lm", "lm-studio", "omlx"]));
    for (const definition of definitions) {
      const provider = definition.id as ApiTeacherProvider, endpoint = "http://127.0.0.1:4321/selected/v1";
      const input = { model: "selected-model", prompt: "explicit lesson", maxOutputTokens: 23, endpoint };
      const request = apiTeacherHttpRequest(provider, input);
      expect(request.url).toBe(`${endpoint}/chat/completions`); expect(request.headers).not.toHaveProperty("authorization");
      expect(request.body).toMatchObject({ model: input.model, stream: false, max_tokens: 23 });
      expect(apiTeacherHttpRequest(provider, { ...input, credential: "fixture-key" }).headers.authorization).toBe("Bearer fixture-key");
      expect(apiTeacherResponseText(provider, { choices: [{ message: { content: " learned text " } }] })).toBe("learned text");
      expect(() => apiTeacherHttpRequest(provider, { ...input, endpoint: "https://not-local.example/v1" })).toThrow(/loopback/i);
    }
  });

  it("uses documented z.ai chat generation while keeping manual model IDs and unsupported inventory honest", async () => {
    const request = apiTeacherHttpRequest("zai", { model: "glm-fixture", prompt: "lesson", maxOutputTokens: 32, credential: "fixture-glm-key" });
    expect(request).toMatchObject({ url: "https://api.z.ai/api/paas/v4/chat/completions", headers: { authorization: "Bearer fixture-glm-key" }, body: { max_tokens: 32 } });
    expect(apiTeacherResponseText("zai", { choices: [{ message: { content: "answer" } }] })).toBe("answer");
    const fetcher = vi.fn<typeof fetch>();
    const discovery = new ApiTeacherModelDiscoveryService({ get: vi.fn(async () => "unused-key") }, fetcher);
    await expect(discovery.discover({ provider: "zai", requestId: "zai-manual" })).rejects.toThrow(/not supported.*manually/i);
    expect(fetcher).not.toHaveBeenCalled();
  });

  it.each(["lm-studio", "openai-compatible-local", "openai-compatible-remote"] as const)("binds %s keys, retries and durable provenance to the selected endpoint", async provider => {
    const value = await fixture(), remote = provider === "openai-compatible-remote";
    const first = remote ? "https://first.example/v1" : "http://127.0.0.1:4321/v1";
    const second = remote ? "https://second.example/v1" : "http://127.0.0.1:4322/v1";
    await value.service.saveCredential({ provider, endpoint: first + "/", apiKey: "private-endpoint-a" });
    expect(await value.service.status({ provider, endpoint: first })).toMatchObject([{ endpoint: first, configured: true, keyHint: "••••nt-a" }]);
    expect((await value.service.status({ provider, endpoint: second }))[0]?.keyHint).toBeUndefined();
    const input = { brainId: "brain-a", requestId: `first-${provider}`, provider, endpoint: second, model: "model-a", prompts: ["question"] };
    const job = await value.service.start(input); await complete(value.service, job.id);
    expect(String(value.fetcher.mock.calls[0]?.[0])).toBe(`${second}/chat/completions`);
    expect(new Headers(value.fetcher.mock.calls[0]?.[1]?.headers).has("authorization")).toBe(false);
    await expect(value.service.start({ ...input, endpoint: first })).rejects.toThrow(/retry changed its exact request/i);
    const next = await value.service.start({ ...input, requestId: `second-${provider}`, endpoint: first }); await complete(value.service, next.id);
    expect(new Headers(value.fetcher.mock.calls[1]?.[1]?.headers).get("authorization")).toBe("Bearer private-endpoint-a");
    expect(JSON.parse(value.learn.mock.calls[1]![1].content).teacher).toMatchObject({ provider, endpoint: first });
    expect(value.learn.mock.calls[1]?.[1].content).not.toContain("private-endpoint-a");
    const store = await ApiTeacherStore.open(value.root, "brain-a", async () => undefined, { create: false });
    try {
      const saved = store!.job(next.id); expect(saved.endpoint).toBe(first);
      expect(() => validateApiTeacherJob({ ...saved, endpoint: `${first}/chat/completions` }, "brain-a")).toThrow();
      expect(() => validateApiTeacherJob({ ...saved, endpoint: undefined }, "brain-a")).toThrow(/lost its selected endpoint/);
      await expect(store!.updateJob(next.id, { endpoint: second }, "unsafe-endpoint-swap")).rejects.toThrow(/immutable/);
    } finally { store?.close(); }
    await value.service.removeCredential(provider, second);
    expect((await value.service.status({ provider, endpoint: first }))[0]?.keyHint).toBe("••••nt-a");
    await value.service.removeCredential(provider, first);
    expect((await value.service.status({ provider, endpoint: first }))[0]?.keyHint).toBeUndefined();
  });

  it("discovers the chosen local endpoint and forwards only that endpoint's optional key", async () => {
    const value = await fixture(), provider = "openai-compatible-local", endpoint = "http://127.0.0.1:5432/v1";
    await value.service.saveCredential({ provider, endpoint, apiKey: "local-discovery-key" });
    value.fetcher.mockImplementation(async () => json({ data: [{ id: "local-model" }] }));
    const first = await value.service.discoverModels({ provider, endpoint, requestId: "local-models-a" });
    expect(first).toMatchObject({ sourceEndpoint: `${endpoint}/models`, models: [{ provider, id: "local-model" }], generationCompatibilityVerified: false });
    expect(new Headers(value.fetcher.mock.calls[0]?.[1]?.headers).get("authorization")).toBe("Bearer local-discovery-key");
    await value.service.discoverModels({ provider, endpoint: "http://127.0.0.1:5433/v1", requestId: "local-models-b" });
    expect(new Headers(value.fetcher.mock.calls[1]?.[1]?.headers).has("authorization")).toBe(false);
  });

  it("reuses shared scoped credential IDs for other local catalogs and checks custom HTTPS before dispatch", async () => {
    const endpoint = modelProviderEndpoint("lm-studio", "http://127.0.0.1:5432/v1")!;
    const id = `teacher:${modelProviderCredentialSlot("lm-studio", endpoint)}`;
    const reader = { get: vi.fn(async (key: string) => key === id ? "scoped-key" : undefined) };
    const fetcher = vi.fn<typeof fetch>(async () => json({ object: "list", data: [{ id: "actual-listed-model" }] }));
    await new ApiTeacherModelDiscoveryService(reader, fetcher).discover({ provider: "lm-studio", endpoint, requestId: "scoped-models" });
    expect(reader.get).toHaveBeenCalledWith(id); expect(new Headers(fetcher.mock.calls[0]?.[1]?.headers).get("authorization")).toBe("Bearer scoped-key");
    remoteCheck.mockRejectedValueOnce(new Error("reserved address"));
    const remote = new ApiTeacherModelDiscoveryService(reader, fetcher);
    await expect(remote.discover({ provider: "openai-compatible-remote", endpoint: "https://blocked.example/v1", requestId: "blocked-models" })).rejects.toThrow(/reserved address/);
    expect(fetcher).toHaveBeenCalledTimes(1);
    expect(remoteCheck).toHaveBeenCalledWith(new URL("https://blocked.example/v1/models"));
  });
});
