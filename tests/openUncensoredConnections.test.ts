/** Synthetic protocol fixtures only; no keys, installed CLI, network or brains. */
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
vi.mock("../src/main/brainService", () => ({ assertSafeRemoteUrl: vi.fn(async () => undefined) }));
import { ExternalAdviceClient, type ExternalAdviceClientRequest } from "../src/main/externalAdviceClient";
import { ExternalAgentClient } from "../src/main/externalAgentClient";
import { ApiTeacherModelDiscoveryService } from "../src/main/apiTeacherModelDiscovery";
import { API_TEACHER_PROVIDERS, apiTeacherHttpRequest, apiTeacherResponseText } from "../src/main/apiTeacherProviders";
import { ModelCatalogService } from "../src/main/modelCatalogService";
import { ExternalAdviceService } from "../src/main/externalAdviceService";
import { modelProviderCredentialSlot } from "../src/main/modelProviderCredentials";
import { MODEL_PROVIDERS, isCliModelProvider, modelProviderEndpoint, modelProviderModelId } from "../src/shared/modelProviders";
import { modelCatalogId, modelCatalogLabel } from "../src/shared/modelCatalog";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const chatUrl = "https://api.openuncensored.com/v1/chat/completions";
const modelsUrl = "https://api.openuncensored.com/v1/models";
const syntheticKey = "ou-synthetic-test-only-key";
function events(choices: unknown[]): Response {
  return new Response(`data: ${JSON.stringify({ id: "fixture-response", choices })}\n\ndata: [DONE]\n\n`, { headers: { "content-type": "text/event-stream" } });
}

describe("OpenUncensored joins the existing model connections", () => {
  it("uses authenticated fixed chat streaming and refuses ordinary helper tool calls", async () => {
    const fetcher = vi.fn<typeof fetch>(async () => events([{ delta: { content: "fixture answer" }, finish_reason: "stop" }]));
    const client = new ExternalAdviceClient(fetcher);
    const request = { provider: "openuncensored" as const, model: "fixture-model", text: "visible task", maxOutputTokens: 64, credential: syntheticKey };
    await expect(client.stream(request, () => undefined, new AbortController().signal)).resolves.toMatchObject({ text: "fixture answer" });
    expect(fetcher.mock.calls[0]![0]).toBe(chatUrl);
    expect(new Headers(fetcher.mock.calls[0]![1]?.headers).get("authorization")).toBe(`Bearer ${syntheticKey}`);
    expect(JSON.parse(String(fetcher.mock.calls[0]![1]?.body))).toMatchObject({ model: "fixture-model", stream: true, max_tokens: 64 });
    await expect(client.stream({ ...request, credential: undefined }, () => undefined, new AbortController().signal)).rejects.toThrow(/credential/);
    await expect(client.stream({ ...request, endpoint: "https://another.example/v1" }, () => undefined, new AbortController().signal)).rejects.toThrow(/cannot be overridden/);
    expect(fetcher).toHaveBeenCalledTimes(1);
    fetcher.mockImplementationOnce(async () => events([{ delta: { tool_calls: [{ function: { name: "unapproved" } }] }, finish_reason: "tool_calls" }]));
    await expect(client.stream(request, () => undefined, new AbortController().signal)).rejects.toThrow(/cannot request host tools/);
  });

  it("supports structured agent tool proposals only for declared host actions", async () => {
    const fetcher = vi.fn<typeof fetch>(async () => events([{ delta: { tool_calls: [{ index: 0, id: "provider-call", function: { name: "omni_0", arguments: "{}" } }] }, finish_reason: "tool_calls" }]));
    const client = new ExternalAgentClient({ fetch: fetcher });
    const result = await client.turn({ provider: "openuncensored", model: "fixture-model", text: "", maxOutputTokens: 64, credential: syntheticKey }, {
      messages: [{ role: "user", content: "Read the clock." }],
      tools: [{ toolId: "clock", action: "now", inputSchema: { type: "object", properties: {} } }]
    }, new AbortController().signal);
    expect(fetcher.mock.calls[0]![0]).toBe(chatUrl);
    expect(new Headers(fetcher.mock.calls[0]![1]?.headers).get("authorization")).toBe(`Bearer ${syntheticKey}`);
    expect(result).toMatchObject({ complete: true, toolCalls: [{ id: "provider-call", toolId: "clock", action: "now", arguments: {} }] });
    expect(JSON.parse(String(fetcher.mock.calls[0]![1]?.body)).tools[0].function.name).toBe("omni_0");
  });

  it("uses the same teacher HTTP protocol without granting teacher text tool authority", () => {
    const request = apiTeacherHttpRequest("openuncensored", { model: "fixture-model", prompt: "A small lesson", maxOutputTokens: 64, credential: syntheticKey });
    expect(API_TEACHER_PROVIDERS).toContain("openuncensored");
    expect(request).toMatchObject({ url: chatUrl, headers: { authorization: `Bearer ${syntheticKey}` }, body: { model: "fixture-model", stream: false } });
    expect(apiTeacherResponseText("openuncensored", { choices: [{ message: { content: "A completed lesson" } }] })).toBe("A completed lesson");
    expect(() => apiTeacherResponseText("openuncensored", { choices: [{ message: { content: "not authority", tool_calls: [{ id: "tool" }] } }] })).toThrow(/not tool instructions/);
  });

  it("discovers exact model IDs and retains separate teacher/advice catalog observations", async () => {
    const fetcher = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ object: "list", data: [{ id: "fixture-model", object: "model", owned_by: "fixture" }] }), { headers: { "content-type": "application/json" } }));
    const discovery = new ApiTeacherModelDiscoveryService({ get: async id => id === "teacher:openuncensored" ? syntheticKey : undefined }, fetcher);
    const result = await discovery.discover({ provider: "openuncensored", requestId: "fixture-list" });
    expect(fetcher.mock.calls[0]![0]).toBe(modelsUrl);
    expect(new Headers(fetcher.mock.calls[0]![1]?.headers).get("authorization")).toBe(`Bearer ${syntheticKey}`);
    expect(result).toMatchObject({ provider: "openuncensored", sourceEndpoint: modelsUrl, complete: true, generationCompatibilityVerified: false, models: [{ id: "fixture-model" }] });
    expect(JSON.stringify(result)).not.toContain(syntheticKey);
    const root = await mkdtemp(join(tmpdir(), "omni-openuncensored-catalog-")); roots.push(root);
    const catalog = new ModelCatalogService({ root, assertAdviceOwner: async () => undefined, admitWrite: async () => undefined });
    try {
      await catalog.observeTeacher(result, async () => undefined);
      await catalog.observeAdvice({ ...result, brainId: "one", channel: "assistant", settingsRevision: 1, credentialRevision: 1 }, async () => undefined);
      for (const scope of [{ owner: "teacher" as const, provider: "openuncensored" as const }, { owner: "advice" as const, provider: "openuncensored" as const, brainId: "one", channel: "assistant" as const }]) {
        expect((await catalog.page(scope)).entries[0]).toMatchObject({ id: "fixture-model", observations: [{ sourceEndpoint: modelsUrl }] });
      }
    } finally { catalog.close(); discovery.close(); }
  });

  it("captures only the selected private key in a saved remote helper session", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-openuncensored-helper-")); roots.push(root);
    const brain = join(root, "brain-metadata"); await mkdir(brain);
    const secrets = new Map<string, string>();
    const agentTurn = vi.fn(async (_request: ExternalAdviceClientRequest) => ({ text: "answer", toolCalls: [], complete: true }));
    const service = new ExternalAdviceService({ stream: vi.fn(async () => ({ text: "unused" })) }, {
      get: async id => secrets.get(id), has: async id => secrets.has(id), set: async (id, key) => { secrets.set(id, key); return "session"; },
      remove: async id => secrets.delete(id), persistence: () => "session"
    }, { deviceDirectory: join(root, "device"), brainRoot: () => brain,
      authority: async (brainId, channel) => ({ brainId, channel, enabled: true, revision: 1, ownerEpoch: "fixture-owner" }),
      selectContext: async () => { throw new Error("No native context selection in agent port"); }, admitWrite: async () => undefined, agentTurn });
    try {
      await service.saveCredential({ provider: "openuncensored", credential: syntheticKey });
      const saved = await service.settings("one");
      await service.configure("one", { channel: "assistant", expectedRevision: saved.revision, configuration: { enabled: true, provider: "openuncensored", model: "fixture-model", maxOutputTokens: 64, context: { includeTask: false, includeActivity: false, maxCharacters: 0 } } });
      const session = await service.openAgentSession("one");
      expect(session).toMatchObject({ kind: "api", localResidentBytes: 0, provider: "openuncensored" });
      expect(JSON.stringify(session)).not.toContain(syntheticKey);
      await session.turn({ messages: [{ role: "user", content: "visible task" }], tools: [] }, new AbortController().signal);
      expect(agentTurn.mock.calls[0]?.[0]).toMatchObject({ provider: "openuncensored", credential: syntheticKey });
      expect(modelProviderCredentialSlot("openuncensored")).toBe("openuncensored");
      await session.close();
    } finally { service.close(); }
  });

  it("recognizes OpenCode as CLI-only and retains exactly one custom option per transport", () => {
    expect(isCliModelProvider("opencode-cli")).toBe(true);
    expect(() => modelProviderEndpoint("opencode-cli", "https://another.example/v1")).toThrow(/do not accept an HTTP/);
    expect(API_TEACHER_PROVIDERS).not.toContain("opencode-cli");
    for (const id of ["opencode-cli", "openuncensored", "openai-compatible-local", "openai-compatible-remote"]) expect(MODEL_PROVIDERS.filter(provider => provider.id === id)).toHaveLength(1);
  });

  it("rejects pasted ou- credentials as model identifiers, catalog labels or discovery metadata", async () => {
    const accidentalKey = "ou-fixture-unconfigured-secret-123456";
    expect(() => modelProviderModelId("openuncensored", accidentalKey)).toThrow(/not an API credential/);
    expect(() => modelCatalogId(accidentalKey, "openuncensored")).toThrow(/not a key/);
    expect(() => modelCatalogLabel(`Model ${accidentalKey}`)).toThrow(/without credentials/);
    const fetcher = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ object: "list", data: [{ id: "fixture-model", owned_by: accidentalKey }] }), { headers: { "content-type": "application/json" } }));
    const discovery = new ApiTeacherModelDiscoveryService({ get: async () => syntheticKey }, fetcher);
    const metadataFailure = discovery.discover({ provider: "openuncensored", requestId: "fixture-bad-metadata" });
    await expect(metadataFailure).rejects.toThrow(/owner.*invalid/);
    await expect(metadataFailure).rejects.not.toThrow(accidentalKey);
    fetcher.mockImplementationOnce(async () => new Response(JSON.stringify({ error: { message: `Invalid ${accidentalKey}` } }), { status: 401, headers: { "content-type": "application/json" } }));
    const remoteFailure = discovery.discover({ provider: "openuncensored", requestId: "fixture-bad-provider-error" });
    await expect(remoteFailure).rejects.toThrow(/\[REDACTED\]/);
    await expect(remoteFailure).rejects.not.toThrow(accidentalKey);
    discovery.close();
  });
});
