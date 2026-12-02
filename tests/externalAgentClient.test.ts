/** Provider wire fixtures only: no DNS, live provider, installed CLI or brain. */
import { beforeEach, describe, expect, it, vi, type Mock } from "vitest";
const network = vi.hoisted(() => vi.fn(async (_url: URL) => undefined));
vi.mock("../src/main/brainService", () => ({ assertSafeRemoteUrl: network }));
import { ExternalAgentClient, type ExternalAgentClientOptions } from "../src/main/externalAgentClient";
import type { ExternalAdviceClientRequest } from "../src/main/externalAdviceClient";
import { ExternalAgentContextOverflow, type ExternalAgentModelTurnInput } from "../src/shared/externalAgents";

const input = (): ExternalAgentModelTurnInput => ({
  messages: [{ role: "system", content: "Only use declared host actions." }, { role: "user", content: "Read the clock and inspect a file." }],
  tools: [
    { toolId: "plugin.fixture-clock", action: "read:now", title: "Clock", inputSchema: { type: "object", properties: { zone: { type: "string" } } } },
    { toolId: "files.read", action: "read", title: "Read", inputSchema: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } }
  ]
});
function request(provider: ExternalAdviceClientRequest["provider"]): ExternalAdviceClientRequest {
  return { provider, model: "exact-model", text: "Not used for structured turns", maxOutputTokens: 4096,
    ...(["ollama", "mlx-lm", "lm-studio", "codex-cli", "claude-cli"].includes(provider) ? {} : { credential: "fixture-key" }) };
}
function sse(events: unknown[], suffix = ""): Response {
  const data = events.map(value => `data: ${typeof value === "string" ? value : JSON.stringify(value)}\n\n`).join("") + suffix;
  const bytes = new TextEncoder().encode(data);
  return new Response(new ReadableStream<Uint8Array>({ start(controller) {
    // Splits JSON, SSE boundaries and multibyte text without fabricating a
    // provider completion receipt at end-of-stream.
    for (let at = 0; at < bytes.length; at += 13) controller.enqueue(bytes.slice(at, at + 13));
    controller.close();
  } }), { headers: { "content-type": "text/event-stream" } });
}
const body = (fetcher: Mock<typeof fetch>, call = 0) => JSON.parse(fetcher.mock.calls[call]![1]!.body as string);
const compatibleCall = (finish = "tool_calls") => [
  { id: "provider-request", choices: [{ delta: { content: "Inspecting…", tool_calls: [
    { index: 0, id: "call-clock", function: { name: "omni_", arguments: '{"zone":' } },
    { index: 1, id: "call-file", function: { name: "omni_1", arguments: '{"path":' } }
  ] } }] },
  { choices: [{ delta: { tool_calls: [
    { index: 0, function: { name: "0", arguments: '"UTC"}' } }, { index: 1, function: { arguments: '"safe.txt"}' } }
  ] }, finish_reason: finish }] }, "[DONE]"
];
beforeEach(() => { network.mockReset(); network.mockResolvedValue(undefined); });

describe("external helper provider-native tool transport", () => {
  it("uses the installation switch for loopback framing without changing tool proposals or provider operands", async () => {
    const readAccelerationEnabled = vi.fn<() => Promise<boolean>>().mockResolvedValueOnce(false).mockResolvedValueOnce(true);
    const fetcher = vi.fn<typeof fetch>(async () => sse(compatibleCall()));
    const client = new ExternalAgentClient({ fetch: fetcher, readAccelerationEnabled });
    const signal = new AbortController().signal;
    const off = await client.turn(request("ollama"), input(), signal);
    expect(await client.turn(request("ollama"), input(), signal)).toEqual(off);
    expect(off.toolCalls).toHaveLength(2);
    expect(body(fetcher, 1)).toEqual(body(fetcher));
    expect(readAccelerationEnabled).toHaveBeenCalledTimes(2);
  });

  it.each([false, true])("does not deliver already buffered events after Stop with Acceleration %s", async accelerated => {
    const cancel = new AbortController(), stopped = new Error("Fixture stopped the helper");
    const events = [{ choices: [{ delta: { content: "first" } }] }, { choices: [{ delta: { content: "stale" }, finish_reason: "stop" }] }];
    // One transport chunk contains both events: a check only before read() misses the second.
    const response = new Response(events.map(event => `data: ${JSON.stringify(event)}\n\n`).join(""));
    const client = new ExternalAgentClient({ fetch: vi.fn(async () => response), readAccelerationEnabled: async () => accelerated });
    const delivered: string[] = [];
    await expect(client.turn(request("ollama"), input(), cancel.signal, async delta => {
      delivered.push(delta);
      cancel.abort(stopped);
    })).rejects.toBe(stopped);
    expect(delivered).toEqual(["first"]);
  });

  it("cancels a pending HTTP body read on Stop without waiting for the next provider byte", async () => {
    const abort = new AbortController(), stopped = new Error("Fixture stopped a stalled helper");
    let notifyPull!: () => void, source!: ReadableStreamDefaultController<Uint8Array>, didSettle = false;
    const pull = new Promise<void>(resolve => { notifyPull = resolve; });
    const cancel = vi.fn();
    const unread = new ReadableStream<Uint8Array>({ start: controller => { source = controller; }, pull: notifyPull, cancel }, { highWaterMark: 0 });
    const client = new ExternalAgentClient({ fetch: vi.fn(async () => new Response(unread)) });
    const result = client.turn(request("ollama"), input(), abort.signal).then(value => {
      didSettle = true; return value;
    }, error => { didSettle = true; return error; });
    await pull;
    abort.abort(stopped);
    try {
      await vi.waitFor(() => expect(didSettle).toBe(true), { timeout: 800 });
      expect(await result).toBe(stopped);
      expect(cancel).toHaveBeenCalledExactlyOnceWith(stopped);
    } finally {
      if (!didSettle) { source.close(); await result; }
    }
  });

  it("does not authorize a completed CLI proposal if its final visible callback stops the turn", async () => {
    const abort = new AbortController(), stopped = new Error("Fixture stopped the CLI helper");
    const client = new ExternalAgentClient({ cli: { stream: async (_selected, emit) => {
      await emit(JSON.stringify({ text: "Proposed", complete: true,
        toolCalls: [{ id: "cancelled-call", toolId: "plugin.fixture-clock", action: "read:now", arguments: {} }] }));
    } } });
    await expect(client.turn(request("codex-cli"), input(), abort.signal, () => abort.abort(stopped))).rejects.toBe(stopped);
  });

  it("reports an explicit provider context refusal but never classifies ordinary HTTP errors as rollover", async () => {
    const fetcher = vi.fn<typeof fetch>()
      .mockResolvedValueOnce(Response.json({ error: { code: "context_length_exceeded" } }, { status: 400 }))
      .mockResolvedValueOnce(Response.json({ error: { code: "invalid_api_key" } }, { status: 401 }));
    const client = new ExternalAgentClient({ fetch: fetcher });
    const signal = new AbortController().signal;
    await expect(client.turn(request("openai"), input(), signal)).rejects.toBeInstanceOf(ExternalAgentContextOverflow);
    await expect(client.turn(request("openai"), input(), signal)).rejects.toThrow("HTTP 401");
  });
  it("maps parallel OpenRouter fragments to exact opaque host actions and preserves call IDs on replay", async () => {
    const fetcher = vi.fn<typeof fetch>(async () => sse(compatibleCall())), client = new ExternalAgentClient({ fetch: fetcher }), delta = vi.fn();
    const result = await client.turn(request("openrouter"), input(), new AbortController().signal, delta);
    expect(result).toMatchObject({ text: "Inspecting…", complete: true, providerRequestId: "provider-request", toolCalls: [
      { id: "call-clock", toolId: "plugin.fixture-clock", action: "read:now", arguments: { zone: "UTC" } },
      { id: "call-file", toolId: "files.read", action: "read", arguments: { path: "safe.txt" } }
    ] });
    expect(delta).toHaveBeenCalledExactlyOnceWith("Inspecting…");
    expect(body(fetcher)).toMatchObject({ provider: { allow_fallbacks: false }, model: "exact-model", tools: [
      { function: { name: "omni_0" } }, { function: { name: "omni_1" } }
    ] });
    const next = input(); next.messages.push({ role: "assistant", content: result.text, toolCalls: result.toolCalls },
      { role: "tool", content: "Actual host receipt", toolCallId: "call-clock" });
    await client.turn(request("openrouter"), next, new AbortController().signal);
    expect(body(fetcher, 1).messages.at(-1)).toEqual({ role: "tool", content: "Actual host receipt", tool_call_id: "call-clock" });
    expect(body(fetcher, 1).messages.at(-2).tool_calls[0]).toMatchObject({ id: "call-clock", function: { name: "omni_0" } });
  });
  it.each(["ollama", "mlx-lm", "lm-studio"] as const)("uses %s loopback tool protocol without requiring or forwarding an unrelated key", async provider => {
    const fetcher = vi.fn<typeof fetch>(async () => sse(compatibleCall())), client = new ExternalAgentClient({ fetch: fetcher });
    const result = await client.turn(request(provider), input(), new AbortController().signal);
    expect(result.toolCalls).toHaveLength(2);
    expect(new URL(fetcher.mock.calls[0]![0] as string).hostname).toBe("127.0.0.1");
    expect(fetcher.mock.calls[0]![1]!.headers).not.toHaveProperty("authorization"); expect(body(fetcher).tools[0].function.name).toBe("omni_0");
  });
  it("handles OpenAI Responses native function-call deltas and replays outputs by call_id", async () => {
    const fetcher = vi.fn<typeof fetch>(async () => sse([
      { type: "response.output_item.added", output_index: 0, item: { type: "function_call", call_id: "response-call", name: "omni_1", arguments: "" } },
      { type: "response.function_call_arguments.delta", output_index: 0, delta: '{"path":"x"}' },
      { type: "response.completed", response: { id: "response-id", status: "completed" } }
    ]));
    const client = new ExternalAgentClient({ fetch: fetcher as typeof fetch });
    const result = await client.turn(request("openai"), input(), new AbortController().signal);
    expect(result).toMatchObject({ toolCalls: [{ id: "response-call", toolId: "files.read", action: "read", arguments: { path: "x" } }], complete: true });
    expect(body(fetcher)).toMatchObject({ tools: [{ type: "function", name: "omni_0" }, { type: "function", name: "omni_1" }], store: false });
    const next = input(); next.messages.push({ role: "assistant", content: "", toolCalls: result.toolCalls }, { role: "tool", content: "file bytes", toolCallId: "response-call" });
    await client.turn(request("openai"), next, new AbortController().signal);
    expect(body(fetcher, 1).input.at(-2)).toMatchObject({ type: "function_call", call_id: "response-call", name: "omni_1" });
    expect(body(fetcher, 1).input.at(-1)).toEqual({ type: "function_call_output", call_id: "response-call", output: "file bytes" });
  });
  it("handles Anthropic input_json_delta and replays exact tool_use/tool_result blocks", async () => {
    const fetcher = vi.fn<typeof fetch>(async () => sse([
      { type: "content_block_start", index: 0, content_block: { type: "tool_use", id: "anthropic-call", name: "omni_0", input: {} } },
      { type: "content_block_delta", index: 0, delta: { type: "input_json_delta", partial_json: '{"zone":' } },
      { type: "content_block_delta", index: 0, delta: { type: "input_json_delta", partial_json: '"UTC"}' } },
      { type: "message_delta", delta: { stop_reason: "tool_use" } }, { type: "message_stop" }
    ]));
    const client = new ExternalAgentClient({ fetch: fetcher as typeof fetch }), result = await client.turn(request("anthropic"), input(), new AbortController().signal);
    expect(result).toMatchObject({ toolCalls: [{ id: "anthropic-call", toolId: "plugin.fixture-clock", action: "read:now", arguments: { zone: "UTC" } }], complete: true });
    const next = input(); next.messages.push({ role: "assistant", content: "", toolCalls: result.toolCalls }, { role: "tool", content: "actual time", toolCallId: "anthropic-call" });
    await client.turn(request("anthropic"), next, new AbortController().signal);
    expect(body(fetcher, 1)).toMatchObject({ system: "Only use declared host actions." });
    expect(body(fetcher, 1).messages.at(-2).content[0]).toEqual({ type: "tool_use", id: "anthropic-call", name: "omni_0", input: { zone: "UTC" } });
    expect(body(fetcher, 1).messages.at(-1).content[0]).toEqual({ type: "tool_result", tool_use_id: "anthropic-call", content: "actual time" });
  });
  it("preserves Gemini thought signatures at the original function-call part on the next turn", async () => {
    const signature = "opaque-signature-not-instructions";
    const fetcher = vi.fn<typeof fetch>(async () => sse([{ candidates: [{ content: { parts: [
      { thought: true, text: "private reasoning" }, { functionCall: { id: "gemini-call", name: "omni_0", args: { zone: "UTC" } }, thoughtSignature: signature }
    ] }, finishReason: "STOP" }] }]));
    const client = new ExternalAgentClient({ fetch: fetcher as typeof fetch }), result = await client.turn(request("gemini"), input(), new AbortController().signal);
    expect(result.text).not.toContain("private reasoning"); expect(result.toolCalls[0]).toMatchObject({ id: "gemini-call", providerMetadata: { thoughtSignature: signature } });
    const next = input(); next.messages.push({ role: "assistant", content: "", toolCalls: result.toolCalls }, { role: "tool", content: "time receipt", toolCallId: "gemini-call" });
    await client.turn(request("gemini"), next, new AbortController().signal);
    expect(body(fetcher, 1).contents.at(-2).parts[0]).toMatchObject({ functionCall: { name: "omni_0", args: { zone: "UTC" } }, thoughtSignature: signature });
    expect(body(fetcher, 1).contents.at(-1).parts[0].functionResponse).toMatchObject({ name: "omni_0", response: { result: "time receipt" } });
  });
  it.each([
    ["openrouter", compatibleCall("length")],
    ["openrouter", compatibleCall("content_filter")],
    ["openai", [{ type: "response.output_item.added", item: { type: "function_call", call_id: "partial", name: "omni_0", arguments: "{}" } }, { type: "response.incomplete" }]],
    ["gemini", [{ candidates: [{ content: { parts: [{ functionCall: { name: "omni_0", args: {} } }] }, finishReason: "SAFETY" }] }]]
  ] as const)("retains partial text but exposes no executable calls for limited/refused %s streams", async (provider, events) => {
    const fetcher = vi.fn<typeof fetch>(async () => sse(events as unknown as unknown[]));
    const result = await new ExternalAgentClient({ fetch: fetcher as typeof fetch }).turn(request(provider), input(), new AbortController().signal);
    expect(result.complete).toBe(false); expect(result.toolCalls).toEqual([]);
  });
  it("requires a provider terminal receipt, rejects truncated events, and never promotes a partial tool prefix", async () => {
    for (const response of [
      sse([{ choices: [{ delta: { tool_calls: [{ index: 0, id: "partial", function: { name: "omni_0", arguments: "{}" } }] } }] }]),
      sse([], 'data: {"choices":['),
      sse(["[DONE]"])
    ]) {
      const fetcher = vi.fn<typeof fetch>(async () => response);
      await expect(new ExternalAgentClient({ fetch: fetcher as typeof fetch }).turn(request("openrouter"), input(), new AbortController().signal)).rejects.toThrow(/incomplete event|completed-turn receipt/);
    }
  });
  it("never marks a Responses refusal as successful or exposes its earlier tool prefix", async () => {
    const fetcher = vi.fn<typeof fetch>(async () => sse([
      { type: "response.output_item.added", output_index: 0, item: { type: "function_call", call_id: "pre-refusal", name: "omni_0", arguments: "{}" } },
      { type: "response.refusal.delta", delta: "I cannot complete that request." },
      { type: "response.completed", response: { status: "completed", output: [{ type: "message", content: [{ type: "refusal", refusal: "I cannot complete that request." }] }] } }
    ]));
    const result = await new ExternalAgentClient({ fetch: fetcher }).turn(request("openai"), input(), new AbortController().signal);
    expect(result.complete).toBe(false); expect(result.toolCalls).toEqual([]);
    expect(result.text).toContain("cannot complete");
  });
  it("rejects unadvertised names, invalid arguments, repeated IDs and provider errors", async () => {
    for (const response of [
      sse([{ choices: [{ delta: { tool_calls: [{ index: 0, id: "bad", function: { name: "files.read", arguments: "{}" } }] }, finish_reason: "tool_calls" }] }]),
      sse([{ choices: [{ delta: { tool_calls: [{ index: 0, id: "bad", function: { name: "omni_0", arguments: "[]" } }] }, finish_reason: "tool_calls" }] }]),
      sse([{ choices: [{ delta: { tool_calls: [0, 1].map(index => ({ index, id: "same", function: { name: `omni_${index}`, arguments: "{}" } })) }, finish_reason: "tool_calls" }] }]),
      sse([{ error: { message: "provider-side error" } }])
    ]) {
      await expect(new ExternalAgentClient({ fetch: vi.fn<typeof fetch>(async () => response) }).turn(request("openrouter"), input(), new AbortController().signal)).rejects.toThrow();
    }
  });
  it("obeys cancellation before a request and during streaming", async () => {
    const fetcher = vi.fn<typeof fetch>(async () => sse(compatibleCall())), client = new ExternalAgentClient({ fetch: fetcher });
    const before = new AbortController(); before.abort(new Error("Cancelled before request"));
    await expect(client.turn(request("openrouter"), input(), before.signal)).rejects.toThrow(/Cancelled before request/); expect(fetcher).not.toHaveBeenCalled();
    const during = new AbortController();
    await expect(client.turn(request("openrouter"), input(), during.signal, () => { during.abort(new Error("Cancelled during stream")); })).rejects.toThrow(/Cancelled during stream/);
    expect(fetcher.mock.calls[0]![1]!.signal!.aborted).toBe(true);
  });
  it("uses custom public HTTPS only after network validation and refuses private or redirected destinations", async () => {
    const fetcher = vi.fn<typeof fetch>(async () => sse(compatibleCall())), client = new ExternalAgentClient({ fetch: fetcher });
    await client.turn({ ...request("openai-compatible-remote"), endpoint: "https://public-model.invalid/v1" }, input(), new AbortController().signal);
    expect(network).toHaveBeenCalledOnce(); expect(network.mock.calls[0]![0].hostname).toBe("public-model.invalid");
    expect(fetcher.mock.calls[0]).toEqual(["https://public-model.invalid/v1/chat/completions", expect.objectContaining({ redirect: "error" })]);
    network.mockRejectedValueOnce(new Error("Resolved private address"));
    await expect(client.turn({ ...request("openai-compatible-remote"), endpoint: "https://private-resolver.invalid/v1" }, input(), new AbortController().signal)).rejects.toThrow(/private address/);
    await expect(client.turn({ ...request("openai-compatible-remote"), endpoint: "https://127.0.0.1/v1" }, input(), new AbortController().signal)).rejects.toThrow();
    expect(fetcher).toHaveBeenCalledOnce();
  });
  it("requests strict CLI JSON proposals and maps only advertised parent actions", async () => {
    const proposal = { text: "Need clock", toolCalls: [{ id: "cli-call", toolId: "plugin.fixture-clock", action: "read:now", arguments: { zone: "UTC" } }], complete: true };
    const cli = { stream: vi.fn<NonNullable<ExternalAgentClientOptions["cli"]>["stream"]>(async (_request, onDelta) => { await onDelta(JSON.stringify(proposal)); }) }, fetcher = vi.fn<typeof fetch>(), delta = vi.fn();
    const client = new ExternalAgentClient({ fetch: fetcher, cli });
    expect(await client.turn(request("codex-cli"), input(), new AbortController().signal, delta)).toEqual(proposal);
    expect(cli.stream.mock.calls[0]![0]).toMatchObject({ provider: "codex-cli", outputSchema: { additionalProperties: false, required: ["text", "toolCalls", "complete"] } });
    expect(cli.stream.mock.calls[0]![0].text).toContain("do not execute native CLI tools");
    expect(delta).toHaveBeenCalledExactlyOnceWith("Need clock"); expect(fetcher).not.toHaveBeenCalled();
    cli.stream.mockImplementationOnce(async (_request, onDelta) => { await onDelta(JSON.stringify({ ...proposal, complete: false })); });
    expect(await client.turn(request("codex-cli"), input(), new AbortController().signal)).toMatchObject({ complete: false, toolCalls: [] });
    cli.stream.mockImplementationOnce(async (_request, onDelta) => { await onDelta(JSON.stringify({ ...proposal, toolCalls: [{ ...proposal.toolCalls[0], toolId: "not-offered" }] })); });
    await expect(client.turn(request("claude-cli"), input(), new AbortController().signal)).rejects.toThrow(/unadvertised/);
  });
});
