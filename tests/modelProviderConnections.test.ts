import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ExternalAdviceClient, externalAdviceRequestEndpoint, type ExternalAdviceClientRequest } from "../src/main/externalAdviceClient";
import { ExternalAdviceService, validateExternalAdviceConfiguration, type ExternalAdviceDeviceAuthority } from "../src/main/externalAdviceService";
import { modelProviderCredentialSlot } from "../src/main/modelProviderCredentials";
import { MODEL_PROVIDERS, modelProviderEndpoint, modelProviderModelId, providerSupportsModelDiscovery } from "../src/shared/modelProviders";
import { normalizeModelCatalogScope } from "../src/shared/modelCatalog";
import { ModelCatalogService } from "../src/main/modelCatalogService";
import type { ExternalAdviceChannelConfiguration } from "../src/shared/externalAdvice";
import type { ExternalAgentModelTurnInput } from "../src/shared/externalAgents";
import type { CliModelClientRequest } from "../src/shared/cliModels";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const stream = () => new Response('data: {"id":"fixture","choices":[{"delta":{"content":"compatible answer"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
  { headers: { "content-type": "text/event-stream" } });
const request = (provider: ExternalAdviceClientRequest["provider"]): ExternalAdviceClientRequest => ({ provider, model: "chosen-model", text: "visible task", maxOutputTokens: 64 });

describe("real compatible-provider routes, not installation claims", () => {
  it.each(MODEL_PROVIDERS.filter(provider => provider.kind === "local" && provider.id !== "ollama").map(provider => [provider.id] as const))(
    "streams %s through its exact configurable loopback API", async provider => {
      const fetcher = vi.fn<typeof fetch>(async () => stream());
      const result = await new ExternalAdviceClient(fetcher).stream({ ...request(provider), endpoint: "http://127.0.0.1:9998/custom/v1" }, () => undefined, new AbortController().signal);
      expect(result.text).toBe("compatible answer");
      expect(fetcher.mock.calls[0]![0]).toBe("http://127.0.0.1:9998/custom/v1/chat/completions");
      expect(new Headers(fetcher.mock.calls[0]![1]?.headers).has("authorization")).toBe(false);
      expect(JSON.parse(String(fetcher.mock.calls[0]![1]?.body)).model).toBe("chosen-model");
    });
  it("uses the official GLM general endpoint with only its selected key", async () => {
    const fetcher = vi.fn<typeof fetch>(async () => stream());
    await new ExternalAdviceClient(fetcher).stream({ ...request("zai"), model: "glm-5.3", credential: "synthetic-zai-key" }, () => undefined, new AbortController().signal);
    expect(fetcher.mock.calls[0]![0]).toBe("https://api.z.ai/api/paas/v4/chat/completions");
    expect(new Headers(fetcher.mock.calls[0]![1]?.headers).get("authorization")).toBe("Bearer synthetic-zai-key");
    expect(providerSupportsModelDiscovery("zai")).toBe(false);
  });
  it("validates custom HTTPS before dispatch and never follows a credential redirect", async () => {
    const fetcher = vi.fn<typeof fetch>(async () => stream()), validateNetwork = vi.fn(async () => undefined);
    const custom = { ...request("openai-compatible-remote"), endpoint: "https://models.example.test/api/v1", credential: "custom-key" };
    await new ExternalAdviceClient(fetcher, { validateNetwork }).stream(custom, () => undefined, new AbortController().signal);
    expect(validateNetwork).toHaveBeenCalledTimes(1);
    expect(fetcher.mock.calls[0]![0]).toBe("https://models.example.test/api/v1/chat/completions");
    expect(fetcher.mock.calls[0]![1]?.redirect).toBe("error");
    const blocked = vi.fn<typeof fetch>();
    await expect(new ExternalAdviceClient(blocked, { validateNetwork: async () => { throw new Error("Private network denied"); } })
      .stream(custom, () => undefined, new AbortController().signal)).rejects.toThrow(/Private network denied/);
    expect(blocked).not.toHaveBeenCalled();
    const redirected = new ExternalAdviceClient((async () => new Response(null, { status: 302, headers: { location: "https://different.example.test" } })) as typeof fetch, { validateNetwork });
    await expect(redirected.stream(custom, () => undefined, new AbortController().signal)).rejects.toThrow(/redirect/);
    for (const endpoint of ["http://public.example/v1", "https://localhost/v1", "https://user:private@public.example/v1", "https://public.example/v1?key=secret"]) {
      expect(() => modelProviderEndpoint("openai-compatible-remote", endpoint)).toThrow();
    }
  });
  it("keeps CLI authentication/executables out of HTTP and delegates only explicit CLI requests", async () => {
    const fetcher = vi.fn<typeof fetch>(), cli = { stream: vi.fn(async (_request: CliModelClientRequest, _onDelta: (text: string) => void | Promise<void>, _signal: AbortSignal) => ({ text: "CLI answer" })) };
    const client = new ExternalAdviceClient(fetcher, { cliClient: cli });
    await expect(client.stream({ ...request("codex-cli"), cliExecutable: "/inert/codex", localResidentBytes: 0 }, () => undefined, new AbortController().signal)).resolves.toEqual({ text: "CLI answer" });
    expect(cli.stream.mock.calls[0]![0]).toMatchObject({ provider: "codex-cli", executable: "/inert/codex", localResidentBytes: 0 });
    expect(fetcher).not.toHaveBeenCalled();
    await expect(client.stream({ ...request("claude-cli"), credential: "not-allowed" }, () => undefined, new AbortController().signal)).rejects.toThrow(/CLI authentication/);
    expect(() => externalAdviceRequestEndpoint(request("codex-cli"))).toThrow(/do not use HTTP/);
  });
  it("admits the private owner before fetch and holds the lease until failed-stream cancellation joins", async () => {
    const order: string[] = [];
    let joined!: () => void, cancelling!: () => void;
    const cancellation = new Promise<void>(resolve => { joined = resolve; });
    const started = new Promise<void>(resolve => { cancelling = resolve; });
    const release = vi.fn(() => { order.push("release"); });
    const fetcher = vi.fn<typeof fetch>(async (_url, init) => {
      expect(order).toEqual(["admit:brain-resource-owner"]);
      expect(JSON.parse(String(init?.body))).not.toHaveProperty("brainId");
      order.push("fetch");
      return new Response(new ReadableStream<Uint8Array>({
        start(controller) { controller.enqueue(new TextEncoder().encode("data: invalid-json\n\n")); },
        async cancel() { order.push("cancel"); cancelling(); await cancellation; order.push("joined"); }
      }), { headers: { "content-type": "text/event-stream" } });
    });
    const client = new ExternalAdviceClient(fetcher, { acquireResources: async (value, signal) => {
      signal.throwIfAborted(); order.push(`admit:${value.brainId}`); return { release };
    } });
    const result = client.stream({ ...request("lm-studio"), brainId: "brain-resource-owner" }, () => undefined, new AbortController().signal);
    const failed = expect(result).rejects.toThrow(/invalid JSON/);
    await started;
    expect(release).not.toHaveBeenCalled();
    joined(); await failed;
    expect(order).toEqual(["admit:brain-resource-owner", "fetch", "cancel", "joined", "release"]);
    expect(release).toHaveBeenCalledOnce();
  });
  it("releases late admissions on cancellation without starting HTTP or CLI transports", async () => {
    for (const selected of ["lm-studio", "codex-cli"] as const) {
      const controller = new AbortController(), release = vi.fn(), fetcher = vi.fn<typeof fetch>();
      const cli = { stream: vi.fn(async () => ({ text: "must not run" })) };
      const client = new ExternalAdviceClient(fetcher, { cliClient: cli, acquireResources: async () => {
        controller.abort(new Error("owner changed while admitting")); return { release };
      } });
      await expect(client.stream({ ...request(selected), brainId: "brain-late-owner" }, () => undefined, controller.signal))
        .rejects.toThrow(/owner changed/);
      expect(fetcher).not.toHaveBeenCalled(); expect(cli.stream).not.toHaveBeenCalled(); expect(release).toHaveBeenCalledOnce();
    }
  });
  it("scopes new configurable keys to normalized endpoints and preserves existing fixed slots", () => {
    expect(modelProviderCredentialSlot("openai")).toBe("openai");
    expect(modelProviderCredentialSlot("openrouter")).toBe("openrouter");
    expect(modelProviderCredentialSlot("lm-studio", "http://localhost:1234/v1/")).toBe(modelProviderCredentialSlot("lm-studio", "http://localhost:1234/v1"));
    expect(modelProviderCredentialSlot("openai-compatible-remote", "https://one.example/v1")).not.toBe(modelProviderCredentialSlot("openai-compatible-remote", "https://two.example/v1"));
    expect(() => modelProviderCredentialSlot("openai-compatible-remote")).toThrow();
    expect(modelProviderModelId("mlx-lm", "/Users/example/models/Qwen local")).toContain("Qwen local");
    expect(() => modelProviderModelId("openai", "/Users/example/models/Qwen local")).toThrow();
  });
});

const emptyTurn: ExternalAgentModelTurnInput = { messages: [{ role: "user", content: "Do a job" }], tools: [] };
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-provider-session-")); roots.push(root); const brain = join(root, "metadata-owner"); await mkdir(brain);
  const keys = new Map<string, string>(), authority: ExternalAdviceDeviceAuthority = { brainId: "one", channel: "assistant", enabled: true, ownerEpoch: "fixture-owner", revision: 1 };
  const secretStore = { get: vi.fn(async (id: string) => keys.get(id)), has: vi.fn(async (id: string) => keys.has(id)),
    set: vi.fn(async (id: string, value: string) => { keys.set(id, value); return "session" as const; }), remove: vi.fn(async (id: string) => keys.delete(id)), persistence: () => "session" as const };
  const agentTurn = vi.fn(async (_request: ExternalAdviceClientRequest, _input: ExternalAgentModelTurnInput, _signal: AbortSignal,
    onDelta?: (delta: string) => void | Promise<void>) => { await onDelta?.("agent answer"); return { text: "agent answer", toolCalls: [], complete: true }; });
  const service = new ExternalAdviceService({ stream: vi.fn(async () => ({ text: "unused" })) }, secretStore, {
    deviceDirectory: join(root, "device"), brainRoot: async owner => { const path = owner === "one" ? brain : join(root, `metadata-${owner}`); await mkdir(path, { recursive: true }); return path; },
    authority: async (owner, channel) => ({ ...authority, brainId: owner, channel }), admitWrite: async () => undefined,
    selectContext: async () => { throw new Error("Agent port must not invoke advisory context selection"); }, agentTurn });
  const configure = async (patch: Partial<ExternalAdviceChannelConfiguration>) => {
    const saved = await service.settings("one");
    return service.configure("one", { channel: "assistant", expectedRevision: saved.revision, configuration: { enabled: true, provider: "lm-studio", model: "Qwen",
      maxOutputTokens: 64, context: { includeTask: false, includeActivity: false, maxCharacters: 0 }, ...patch } });
  };
  return { service, keys, agentTurn, authority, configure, root };
}
describe("saved model connection agent port", () => {
  it("uses only the key for the captured custom endpoint; never returns keys on the session", async () => {
    const f = await fixture(), first = "https://one.example/v1", second = "https://two.example/v1";
    await f.service.saveCredential({ provider: "openai-compatible-remote", endpoint: first, credential: "private-endpoint-one-key" });
    await f.configure({ provider: "openai-compatible-remote", endpoint: first });
    const one = await f.service.openAgentSession("one"); await one.turn(emptyTurn, new AbortController().signal);
    expect(f.agentTurn.mock.calls[0]![0]).toMatchObject({ endpoint: first, credential: "private-endpoint-one-key" });
    expect(JSON.stringify(one)).not.toContain("private-endpoint-one-key");
    await f.configure({ provider: "openai-compatible-remote", endpoint: second });
    await expect(one.assertCurrent()).rejects.toThrow();
    const two = await f.service.openAgentSession("one"); await two.turn(emptyTurn, new AbortController().signal);
    expect(f.agentTurn.mock.calls[1]![0]).not.toHaveProperty("credential");
    await f.service.saveCredential({ provider: "openai-compatible-remote", endpoint: second, credential: "private-endpoint-two-key" });
    const status = await f.service.credentialStatus();
    expect(status).toContainEqual(expect.objectContaining({ endpoint: first, configured: true }));
    expect(status).toContainEqual(expect.objectContaining({ endpoint: second, configured: true }));
    f.service.close();
  });
  it("requires current device authority, binds manual local reservation without inventing measurements, and closes on config changes", async () => {
    const f = await fixture(); await f.configure({});
    const unknown = await f.service.openAgentSession("one"); expect(unknown.kind).toBe("local"); expect(unknown.localResidentBytes).toBeNull();
    const key = unknown.resourceKey;
    await f.configure({ localResidentBytes: 512 * 1024 ** 2 });
    await expect(unknown.assertCurrent()).rejects.toThrow();
    const reserved = await f.service.openAgentSession("one"); expect(reserved.localResidentBytes).toBe(512 * 1024 ** 2); expect(reserved.resourceKey).toBe(key);
    f.authority.enabled = false; await expect(reserved.turn(emptyTurn, new AbortController().signal)).rejects.toThrow(/authority/);
    expect(f.agentTurn).not.toHaveBeenCalled();
    expect(() => validateExternalAdviceConfiguration({ enabled: true, provider: "openai", model: "fixed", localResidentBytes: 1024,
      maxOutputTokens: 64, context: { includeTask: false, includeActivity: false, maxCharacters: 0 } })).toThrow(/reservation|byte count/);
    f.service.close();
  });
  it("reserves CLI process overhead independently and treats API weights as remote", async () => {
    const f = await fixture(); await f.configure({ provider: "codex-cli", localResidentBytes: 0 });
    const cli = await f.service.openAgentSession("one");
    expect(cli.localResidentBytes).toBe(512 * 1024 ** 2); expect(cli.kind).toBe("cli"); expect(cli.resourceKey).toBeUndefined();
    await f.configure({ provider: "openai-compatible-remote", endpoint: "https://models.example/v1" });
    const api = await f.service.openAgentSession("one"); expect(api.localResidentBytes).toBe(0); expect(api.kind).toBe("api");
    f.service.close();
  });
  it("does not cancel a different endpoint's agent when adding or rotating another endpoint key", async () => {
    const f = await fixture(), first = "https://one.example/v1", second = "https://two.example/v1";
    await f.service.saveCredential({ provider: "openai-compatible-remote", endpoint: first, credential: "endpoint-one-key" });
    await f.configure({ provider: "openai-compatible-remote", endpoint: first });
    const one = await f.service.openAgentSession("one"), saved = await f.service.settings("two");
    await f.service.configure("two", { channel: "assistant", expectedRevision: saved.revision, configuration: { ...saved.assistant,
      enabled: true, provider: "openai-compatible-remote", model: "chosen", endpoint: second } });
    const two = await f.service.openAgentSession("two");
    await f.service.saveCredential({ provider: "openai-compatible-remote", endpoint: second, credential: "endpoint-two-key" });
    await expect(one.assertCurrent()).resolves.toBeUndefined(); await expect(two.assertCurrent()).rejects.toThrow();
    f.service.close();
  });
  it("keeps scoped catalog records separate, including real local path identifiers", async () => {
    const f = await fixture(), catalog = new ModelCatalogService({ root: join(f.root, "catalog"), assertAdviceOwner: async () => undefined, admitWrite: async () => undefined });
    const scope = normalizeModelCatalogScope({ owner: "advice", brainId: "one", channel: "assistant", provider: "mlx-lm", endpoint: "http://127.0.0.1:8888/v1" });
    await catalog.save({ scope, expectedRevision: 0, id: "/Users/example/models/Qwen local" });
    expect((await catalog.page(scope)).entries[0]!.id).toBe("/Users/example/models/Qwen local");
    expect((await catalog.page({ ...scope, endpoint: "http://127.0.0.1:9999/v1" })).entries).toEqual([]);
    catalog.close(); f.service.close();
  });
});
