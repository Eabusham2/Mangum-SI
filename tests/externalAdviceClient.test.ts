import { describe, expect, it, vi } from "vitest";
import { ExternalAdviceClient } from "../src/main/externalAdviceClient";

const encoder = new TextEncoder();
function eventStream(events: string[], init: ResponseInit = {}): Response {
  return new Response(new ReadableStream<Uint8Array>({
    start(controller) { for (const event of events) controller.enqueue(encoder.encode(event)); controller.close(); }
  }), { status: 200, headers: { "content-type": "text/event-stream", ...(init.headers ?? {}) } });
}

describe("external advice provider streaming client", () => {
  it("changes only Omni's framing for a fragmented loopback model stream", async () => {
    const readAccelerationEnabled = vi.fn<() => Promise<boolean>>().mockResolvedValueOnce(false).mockResolvedValueOnce(true);
    const tape = encoder.encode(': keepalive\r\n\r\ndata: {"id":"loopback",\r\ndata: "choices":[{"delta":{"content":"Déjà 🪁"},"finish_reason":"stop"}]}\r\n\r\ndata: [DONE]');
    const fetcher = vi.fn<typeof fetch>(async () => new Response(new ReadableStream<Uint8Array>({
      start(controller) { for (let i = 0; i < tape.length; i += 3) controller.enqueue(tape.slice(i, i + 3)); controller.close(); }
    }), { headers: { "content-type": "text/event-stream" } }));
    const client = new ExternalAdviceClient(fetcher, { readAccelerationEnabled });
    const input = { provider: "ollama" as const, model: "test", text: "ask", maxOutputTokens: 42 };
    const one = vi.fn(), two = vi.fn();
    const off = await client.stream(input, one, new AbortController().signal);
    expect(await client.stream(input, two, new AbortController().signal)).toEqual(off);
    expect(off.text).toBe("Déjà 🪁");
    expect(two.mock.calls).toEqual(one.mock.calls);
    expect(fetcher.mock.calls[0]?.[1]?.body).toBe(fetcher.mock.calls[1]?.[1]?.body);
    expect(readAccelerationEnabled).toHaveBeenCalledTimes(2);
  });

  it.each([false, true])("preserves the loopback event byte limit with Acceleration %s", async accelerated => {
    const fetcher = vi.fn<typeof fetch>(async () => eventStream(["data: ", "é".repeat(300_000), "é".repeat(300_000)]));
    const client = new ExternalAdviceClient(fetcher, { readAccelerationEnabled: async () => accelerated });
    const delta = vi.fn();
    await expect(client.stream({ provider: "ollama", model: "test", text: "ask", maxOutputTokens: 42 },
      delta, new AbortController().signal)).rejects.toThrow(/event exceeded 1 MiB/);
    expect(delta).not.toHaveBeenCalled();
  });

  it.each([false, true])("stops between text parts of one loopback event with Acceleration %s", async accelerated => {
    const stop = new AbortController(), reason = new Error("stopped after first text part"), deltas: string[] = [];
    const fetcher = vi.fn<typeof fetch>(async () => eventStream([
      'data: {"id":"loopback","choices":[{"index":0,"delta":{"content":"first"},"finish_reason":null},{"index":1,"delta":{"content":"late"},"finish_reason":"stop"}]}\r\n\r\n',
      'data: [DONE]\r\n\r\n'
    ]));
    const client = new ExternalAdviceClient(fetcher, { readAccelerationEnabled: async () => accelerated });

    await expect(client.stream({ provider: "ollama", model: "test", text: "ask", maxOutputTokens: 42 }, delta => {
      deltas.push(delta);
      if (delta === "first") stop.abort(reason);
    }, stop.signal)).rejects.toBe(reason);
    expect(deltas).toEqual(["first"]);
  });

  it.each([false, true])("does not complete if Stop arrives during final stream cleanup with Acceleration %s", async accelerated => {
    const stop = new AbortController(), reason = new Error("stopped during final cleanup"), deltas: string[] = [];
    let beginCleanup!: () => void, finishCleanup!: () => void;
    const cleanupStarted = new Promise<void>(resolve => { beginCleanup = resolve; });
    const cleanupFinished = new Promise<void>(resolve => { finishCleanup = resolve; });
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode('data: {"id":"loopback","choices":[{"delta":{"content":"final"},"finish_reason":"stop"}]}\r\n\r\ndata: [DONE]\r\n\r\n'));
      },
      cancel() { beginCleanup(); return cleanupFinished; }
    });
    const fetcher = vi.fn<typeof fetch>(async () => new Response(body, { headers: { "content-type": "text/event-stream" } }));
    const client = new ExternalAdviceClient(fetcher, { readAccelerationEnabled: async () => accelerated });

    const attempt = client.stream({ provider: "ollama", model: "test", text: "ask", maxOutputTokens: 42 },
      delta => { deltas.push(delta); }, stop.signal);
    await Promise.race([cleanupStarted, attempt]);
    stop.abort(reason);
    finishCleanup();
    await expect(attempt).rejects.toBe(reason);
    expect(deltas).toEqual(["final"]);
    expect(body.locked).toBe(false);
  });

  it("admits app-wide helper text without including the admission scope in the provider request", async () => {
    let admitted = false, released = false;
    const fetcher = vi.fn<typeof fetch>(async (_url, init) => {
      expect(admitted).toBe(true);
      expect(JSON.parse(String(init?.body))).toEqual({ model: "helper-model", input: "public catalog", max_output_tokens: 256, stream: true, store: false });
      return eventStream(['data: {"type":"response.output_text.delta","delta":"ranked"}\n\n', 'data: {"type":"response.completed"}\n\n']);
    });
    const client = new ExternalAdviceClient(fetcher, { acquireResources: async request => {
      expect(request.scope).toBe("app-assistant"); expect(request.brainId).toBeUndefined();
      admitted = true; return { release: () => { released = true; } };
    } });
    await expect(client.stream({ scope: "app-assistant", provider: "openai", model: "helper-model", text: "public catalog",
      maxOutputTokens: 256, credential: "synthetic-wire-key" }, () => undefined, new AbortController().signal)).resolves.toMatchObject({ text: "ranked" });
    expect(released).toBe(true);
  });

  it("refuses app-wide helper requests without an explicit resource-admission port", async () => {
    const fetcher = vi.fn<typeof fetch>(async () => new Response(null, { status: 500 }));
    await expect(new ExternalAdviceClient(fetcher).stream({ scope: "app-assistant", provider: "openai", model: "helper-model", text: "public catalog",
      maxOutputTokens: 256, credential: "synthetic-wire-key" }, () => undefined, new AbortController().signal)).rejects.toThrow(/resource admission/i);
    expect(fetcher).not.toHaveBeenCalled();
  });

  it("does not return installed CLI advice if Stop arrives during its final resource release", async () => {
    const stop = new AbortController(), reason = new Error("stopped during CLI lease release");
    const fetcher = vi.fn<typeof fetch>();
    const release = vi.fn(() => stop.abort(reason));
    const client = new ExternalAdviceClient(fetcher, { acquireResources: async () => ({ release }),
      cliClient: { stream: async () => ({ text: "finished CLI fixture" }) } });
    await expect(client.stream({ scope: "app-assistant", provider: "codex-cli", model: "helper-model", text: "public catalog",
      maxOutputTokens: 256 }, () => undefined, stop.signal)).rejects.toBe(reason);
    expect(release).toHaveBeenCalledOnce();
    expect(fetcher).not.toHaveBeenCalled();
  });

  it("streams the exact selected Groq hosted model through its fixed authenticated endpoint", async () => {
    const fetcher = vi.fn<typeof fetch>(async () => eventStream([
      'data: {"id":"groq-request","choices":[{"delta":{"content":"hosted "}}]}\n\n',
      'data: {"id":"groq-request","choices":[{"delta":{"content":"advice"},"finish_reason":"stop"}]}\n\n',
      "data: [DONE]\n\n"
    ]));
    const result = await new ExternalAdviceClient(fetcher).stream({ provider: "groq", model: "explicit-model",
      text: "visible context", maxOutputTokens: 123, credential: "gsk_fixture_1234567890" }, () => undefined, new AbortController().signal);
    expect(result).toEqual({ text: "hosted advice", providerRequestId: "groq-request", finishReason: "stop" });
    expect(fetcher).toHaveBeenCalledTimes(1);
    const [url, request] = fetcher.mock.calls[0]!;
    expect(url).toBe("https://api.groq.com/openai/v1/chat/completions");
    expect(request).toMatchObject({ method: "POST", redirect: "manual", headers: { authorization: "Bearer gsk_fixture_1234567890" } });
    expect(JSON.parse(String(request!.body))).toEqual({ model: "explicit-model", messages: [{ role: "user", content: "visible context" }], max_completion_tokens: 123, stream: true });
    expect(String(request!.body)).not.toContain("tools");
    await expect(new ExternalAdviceClient(fetcher).stream({ provider: "groq", model: "explicit-model",
      endpoint: "https://elsewhere.invalid", text: "ask", maxOutputTokens: 10, credential: "gsk_fixture_1234567890" }, () => undefined, new AbortController().signal)).rejects.toThrow(/cannot be overridden/);
    expect(fetcher).toHaveBeenCalledTimes(1);
  });

  it("redacts Groq keys in failures and refuses hosted tool calls instead of executing them", async () => {
    const key = "gsk_fixture_1234567890", otherKey = "gsk_unconfigured_0987654321";
    const failed = new ExternalAdviceClient((async () => new Response(JSON.stringify({ error: { message: `bad ${key} ${otherKey}` } }), { status: 401 })) as typeof fetch);
    const attempt = failed.stream({ provider: "groq", model: "explicit-model", text: "ask", maxOutputTokens: 10, credential: key }, () => undefined, new AbortController().signal);
    await expect(attempt).rejects.toThrow(/\[REDACTED\]/);
    await expect(attempt).rejects.not.toThrow(key);
    await expect(attempt).rejects.not.toThrow(otherKey);
    const tools = new ExternalAdviceClient((async () => eventStream([
      'data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"shell"}}]}}]}\n\n'
    ])) as typeof fetch);
    await expect(tools.stream({ provider: "groq", model: "explicit-model", text: "ask", maxOutputTokens: 10,
      credential: key }, () => undefined, new AbortController().signal)).rejects.toThrow(/cannot request host tools/);
  });

  it("streams OpenAI Responses text with store disabled and no tools", async () => {
    const fetcher = vi.fn<typeof fetch>(async (_url, _init) => eventStream([
      'event: response.created\ndata: {"type":"response.created","response":{"id":"resp-1"}}\n\n',
      'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"hel"}\n\n',
      'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"lo"}\n\n',
      'event: response.completed\ndata: {"type":"response.completed","response":{"id":"resp-1","status":"completed"}}\n\n'
    ]));
    const deltas: string[] = [];
    const result = await new ExternalAdviceClient(fetcher as typeof fetch).stream({ provider: "openai", model: "manual-model",
      text: "visible request", maxOutputTokens: 321, credential: "synthetic-openai-secret" }, delta => { deltas.push(delta); }, new AbortController().signal);
    expect(result).toEqual({ text: "hello", providerRequestId: "resp-1", finishReason: "completed" });
    expect(deltas).toEqual(["hel", "lo"]);
    const [url, init] = fetcher.mock.calls[0]!;
    expect(url).toBe("https://api.openai.com/v1/responses");
    expect((init!.headers as Record<string, string>).authorization).toBe("Bearer synthetic-openai-secret");
    expect(JSON.parse(String(init!.body))).toEqual({ model: "manual-model", input: "visible request", max_output_tokens: 321, stream: true, store: false });
    expect(String(init!.body)).not.toContain("tools");
  });

  it("parses Anthropic text events while ignoring ping and refusing tool blocks", async () => {
    const fetcher = vi.fn<typeof fetch>(async () => eventStream([
      'event: message_start\ndata: {"type":"message_start","message":{"id":"msg-1"}}\n\n',
      'event: ping\ndata: {"type":"ping"}\n\n',
      'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"review"}}\n\n',
      'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n\n',
      'event: message_stop\ndata: {"type":"message_stop"}\n\n'
    ]));
    const result = await new ExternalAdviceClient(fetcher as typeof fetch).stream({ provider: "anthropic", model: "manual-model",
      text: "proposal", maxOutputTokens: 40, credential: "synthetic-anthropic-secret" }, () => undefined, new AbortController().signal);
    expect(result).toEqual({ text: "review", providerRequestId: "msg-1", finishReason: "end_turn" });
    const [, init] = fetcher.mock.calls[0]!;
    expect(init!.headers).toMatchObject({ "x-api-key": "synthetic-anthropic-secret", "anthropic-version": "2023-06-01" });

    const toolClient = new ExternalAdviceClient((async () => eventStream([
      'event: content_block_start\ndata: {"type":"content_block_start","content_block":{"type":"tool_use","name":"shell"}}\n\n'
    ])) as typeof fetch);
    await expect(toolClient.stream({ provider: "anthropic", model: "manual-model", text: "no tools", maxOutputTokens: 40,
      credential: "synthetic-anthropic-secret" }, () => undefined, new AbortController().signal)).rejects.toThrow(/cannot request host tools/);
  });

  it("uses Gemini SSE text parts and an exact manual model resource", async () => {
    const fetcher = vi.fn<typeof fetch>(async () => eventStream([
      'data: {"responseId":"gem-1","candidates":[{"content":{"parts":[{"text":"one"}]}}]}\n\n',
      'data: {"responseId":"gem-1","candidates":[{"content":{"parts":[{"text":" two"}]},"finishReason":"STOP"}]}\n\n'
    ]));
    const result = await new ExternalAdviceClient(fetcher as typeof fetch).stream({ provider: "gemini", model: "models/user-selected",
      text: "visible", maxOutputTokens: 55, credential: "synthetic-gemini-secret" }, () => undefined, new AbortController().signal);
    expect(result).toEqual({ text: "one two", providerRequestId: "gem-1", finishReason: "STOP" });
    const [url, init] = fetcher.mock.calls[0]!;
    expect(url).toBe("https://generativelanguage.googleapis.com/v1beta/models/user-selected:streamGenerateContent?alt=sse");
    expect((init!.headers as Record<string, string>)["x-goog-api-key"]).toBe("synthetic-gemini-secret");
  });

  it("supports OpenRouter and explicit loopback OpenAI-compatible streams without fallback", async () => {
    const fetcher = vi.fn<typeof fetch>(async () => eventStream([
      'data: {"id":"chat-1","choices":[{"delta":{"content":"local text"},"finish_reason":"stop"}]}\n\n',
      "data: [DONE]\n\n"
    ]));
    const client = new ExternalAdviceClient(fetcher as typeof fetch);
    await expect(client.stream({ provider: "openrouter", model: "vendor/manual", text: "ask", maxOutputTokens: 20,
      credential: "synthetic-router-secret" }, () => undefined, new AbortController().signal)).resolves.toMatchObject({ text: "local text" });
    expect(fetcher.mock.calls[0]![0]).toBe("https://openrouter.ai/api/v1/chat/completions");
    expect(JSON.parse(String(fetcher.mock.calls[0]![1]!.body))).toMatchObject({ model: "vendor/manual", max_completion_tokens: 20,
      provider: { allow_fallbacks: false }, stream: true });
    expect((fetcher.mock.calls[0]![1]!.headers as Record<string, string>)["x-openrouter-cache"]).toBe("false");

    await expect(client.stream({ provider: "openai-compatible-local", model: "local-manual", endpoint: "http://127.0.0.1:8899/v1",
      text: "ask", maxOutputTokens: 20 }, () => undefined, new AbortController().signal)).resolves.toMatchObject({ text: "local text" });
    expect(fetcher.mock.calls[1]![0]).toBe("http://127.0.0.1:8899/v1/chat/completions");
    expect((fetcher.mock.calls[1]![1]!.headers as Record<string, string>).authorization).toBeUndefined();
    await expect(client.stream({ provider: "openai-compatible-local", model: "local-manual", endpoint: "http://example.com/v1",
      text: "ask", maxOutputTokens: 20 }, () => undefined, new AbortController().signal)).rejects.toThrow(/loopback/);
    expect(fetcher).toHaveBeenCalledTimes(2);
  });

  it("redacts provider errors, rejects redirects, and aborts a pending stream", async () => {
    const secret = "synthetic-sensitive-credential";
    const failed = new ExternalAdviceClient((async () => new Response(JSON.stringify({ error: { message: `bad ${secret}` } }), {
      status: 401, headers: { "content-type": "application/json" }
    })) as typeof fetch);
    const failure = failed.stream({ provider: "openai", model: "manual-model", text: "ask", maxOutputTokens: 10, credential: secret },
      () => undefined, new AbortController().signal);
    await expect(failure).rejects.toThrow("bad [REDACTED]"); await expect(failure).rejects.not.toThrow(secret);

    const redirected = new ExternalAdviceClient((async () => new Response(null, { status: 302, headers: { location: "https://example.com/login" } })) as typeof fetch);
    await expect(redirected.stream({ provider: "openai", model: "manual-model", text: "ask", maxOutputTokens: 10, credential: secret },
      () => undefined, new AbortController().signal)).rejects.toThrow(/redirect/);

    const controller = new AbortController();
    const pending = new ExternalAdviceClient((async (_url, init) => eventStream([
      'data: {"type":"response.output_text.delta","delta":"first"}\n\n'
    ])) as typeof fetch).stream({ provider: "openai", model: "manual-model", text: "ask", maxOutputTokens: 10, credential: secret },
      () => { controller.abort(new Error("cancelled fixture")); }, controller.signal);
    await expect(pending).rejects.toThrow(/cancelled fixture/);
  });

  it("refuses cumulative text beyond the explicit output-byte budget", async () => {
    const chunk = "x".repeat(900_000);
    const events = Array.from({ length: 5 }, () => `data: ${JSON.stringify({ id: "bounded", choices: [{ delta: { content: chunk }, finish_reason: null }] })}\n\n`);
    const client = new ExternalAdviceClient((async () => eventStream(events)) as typeof fetch);
    await expect(client.stream({ provider: "openrouter", model: "vendor/manual", text: "ask", maxOutputTokens: 65_536,
      credential: "synthetic-router-secret" }, () => undefined, new AbortController().signal)).rejects.toThrow(/4 MiB output budget/);
  });

  it("times out the actual pending stream while retaining already delivered deltas", async () => {
    const partial: string[] = [];
    const client = new ExternalAdviceClient((async () => new Response(new ReadableStream<Uint8Array>({
      start(controller) { controller.enqueue(encoder.encode('data: {"type":"response.output_text.delta","delta":"partial"}\n\n')); }
    }), { status: 200, headers: { "content-type": "text/event-stream" } })) as typeof fetch, { timeoutMs: 20 });
    await expect(client.stream({ provider: "openai", model: "manual-model", text: "ask", maxOutputTokens: 10,
      credential: "synthetic-openai-secret" }, delta => { partial.push(delta); }, new AbortController().signal)).rejects.toThrow(/timed out after 20 ms/);
    expect(partial).toEqual(["partial"]);
  });
});
