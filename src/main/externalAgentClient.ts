import type { ExternalAgentModelMessage, ExternalAgentModelTurnInput, ExternalAgentModelTurnResult,
  ExternalAgentToolCall, ExternalAgentToolSchema } from "../shared/externalAgents";
import { ExternalAgentContextOverflow } from "../shared/externalAgents";
import { externalAdviceRequestEndpoint, validateExternalAdviceRequestNetwork, type ExternalAdviceClientRequest } from "./externalAdviceClient";
import { isCliModelProvider, modelProvider } from "../shared/modelProviders";
import { TransportLineBuffer } from "./transportLineBuffer";

export interface ExternalAgentClientOptions {
  fetch?: typeof fetch;
  timeoutMs?: number;
  readAccelerationEnabled?(): Promise<boolean>;
  cli?: { stream(request: ExternalAdviceClientRequest & { outputSchema?: Record<string, unknown> },
    onDelta: (text: string) => void | Promise<void>, signal: AbortSignal): Promise<unknown> };
}
type Row = Record<string, any>;
const MAX_WIRE_BYTES = 16 * 1024 * 1024;
function contextFailure(value: unknown): boolean {
  if (typeof value !== "string") return false;
  return /\b(?:context_length_exceeded|context_window_exceeded|prompt_too_long|input_too_long)\b|\b(?:prompt (?:is )?too long|too many input tokens)\b|(?:context (?:length|window)|input token count|prompt length)[^.!?\n]{0,120}(?:exceed|too (?:long|large)|limit|maximum)/i.test(value);
}
async function refusedForContext(response: Response): Promise<boolean> {
  if (!response.body || ![400, 413, 422].includes(response.status)) { await response.body?.cancel(); return false; }
  if (response.status === 413) { await response.body.cancel(); return true; }
  const reader = response.body.getReader(), decoder = new TextDecoder();
  let size = 0, error = "";
  try {
    while (size < 65_536) {
      const { value, done } = await reader.read();
      if (done) break;
      const count = Math.min(value.length, 65_536 - size);
      error += decoder.decode(value.subarray(0, count), { stream: true }); size += count;
    }
    return contextFailure(error + decoder.decode());
  } finally { await reader.cancel().catch(() => undefined); }
}
function row(value: unknown, label = "Model response"): Row {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error(`${label} must be an object.`);
  return value as Row;
}
const functionName = (index: number) => `omni_${index}`;
function indexOfTool(tools: ExternalAgentToolSchema[], call: ExternalAgentToolCall): number {
  const index = tools.findIndex(tool => tool.toolId === call.toolId && tool.action === call.action);
  if (index < 0) throw new Error("The model requested an unadvertised tool action.");
  return index;
}
function toolCall(tools: ExternalAgentToolSchema[], id: unknown, name: unknown, args: unknown): ExternalAgentToolCall {
  const index = typeof name === "string" && /^omni_\d+$/.test(name) ? Number(name.slice(5)) : -1;
  const tool = tools[index];
  if (!tool || typeof id !== "string" || !id || id.length > 200) throw new Error("The model returned an invalid tool identity.");
  const parsed = typeof args === "string" ? JSON.parse(args || "{}") : args;
  return { id, toolId: tool.toolId, action: tool.action, arguments: row(parsed, "Tool arguments") };
}
function compatibleMessages(input: ExternalAgentModelTurnInput) {
  return input.messages.map(message => ({ role: message.role, content: message.content,
    ...(message.toolCallId ? { tool_call_id: message.toolCallId } : {}),
    ...(message.toolCalls?.length ? { tool_calls: message.toolCalls.map(call => ({ id: call.id, type: "function",
      function: { name: functionName(indexOfTool(input.tools, call)), arguments: JSON.stringify(call.arguments) } })) } : {}) }));
}
function anthropicMessages(input: ExternalAgentModelTurnInput) {
  return input.messages.filter(message => message.role !== "system").map(message => ({
    role: message.role === "tool" ? "user" : message.role,
    content: message.role === "tool" ? [{ type: "tool_result", tool_use_id: message.toolCallId, content: message.content }]
      : [...(message.content ? [{ type: "text", text: message.content }] : []),
        ...(message.toolCalls ?? []).map(call => ({ type: "tool_use", id: call.id,
          name: functionName(indexOfTool(input.tools, call)), input: call.arguments }))]
  }));
}
function geminiMessages(input: ExternalAgentModelTurnInput) {
  const calls = new Map(input.messages.flatMap(message => message.toolCalls ?? []).map(call => [call.id, call]));
  return input.messages.filter(message => message.role !== "system").map(message => {
    const original = message.toolCallId ? calls.get(message.toolCallId) : undefined;
    if (message.role === "tool" && !original) throw new Error("The Gemini tool result has no original call.");
    return { role: message.role === "assistant" ? "model" : "user", parts: message.role === "tool"
      ? [{ functionResponse: { name: functionName(indexOfTool(input.tools, original!)), response: { result: message.content } } }]
      : [...(message.content ? [{ text: message.content }] : []), ...(message.toolCalls ?? []).map(call => ({
        functionCall: { name: functionName(indexOfTool(input.tools, call)), args: call.arguments },
        ...(call.providerMetadata?.thoughtSignature ? { thoughtSignature: call.providerMetadata.thoughtSignature } : {}) }))] };
  });
}
function responsesMessages(input: ExternalAgentModelTurnInput): unknown[] {
  return input.messages.flatMap((message): unknown[] => message.role === "tool"
    ? [{ type: "function_call_output", call_id: message.toolCallId, output: message.content }]
    : [...(message.content ? [{ role: message.role, content: message.content }] : []),
      ...(message.toolCalls ?? []).map(call => ({ type: "function_call", call_id: call.id,
        name: functionName(indexOfTool(input.tools, call)), arguments: JSON.stringify(call.arguments) }))]);
}
function wireBody(request: ExternalAdviceClientRequest, input: ExternalAgentModelTurnInput): Row {
  const functions = input.tools.map((tool, index) => ({ name: functionName(index), description: tool.description ?? tool.title ?? `${tool.toolId}.${tool.action}`,
    parameters: tool.inputSchema }));
  if (request.provider === "openai") return { model: request.model, input: responsesMessages(input), stream: true, store: false,
    max_output_tokens: request.maxOutputTokens, tools: functions.map(tool => ({ type: "function", ...tool })) };
  if (request.provider === "anthropic") return { model: request.model, messages: anthropicMessages(input),
    system: input.messages.filter(message => message.role === "system").map(message => message.content).join("\n"),
    stream: true, max_tokens: request.maxOutputTokens, tools: functions.map(({ parameters, ...tool }) => ({ ...tool, input_schema: parameters })) };
  if (request.provider === "gemini") return { contents: geminiMessages(input),
    systemInstruction: { parts: input.messages.filter(message => message.role === "system").map(message => ({ text: message.content })) },
    generationConfig: { maxOutputTokens: request.maxOutputTokens }, tools: [{ functionDeclarations: functions }] };
  return { model: request.model, messages: compatibleMessages(input), stream: true,
    ...(request.provider === "openrouter" || request.provider === "groq" ? { max_completion_tokens: request.maxOutputTokens } : { max_tokens: request.maxOutputTokens }),
    ...(request.provider === "openrouter" ? { provider: { allow_fallbacks: false } } : {}),
    tools: functions.map(tool => ({ type: "function", function: tool })) };
}
const cliSchema: Row = { type: "object", additionalProperties: false, required: ["text", "toolCalls", "complete"], properties: {
  text: { type: "string" }, complete: { type: "boolean" }, toolCalls: { type: "array", items: { type: "object", additionalProperties: false,
    required: ["id", "toolId", "action", "arguments"], properties: { id: { type: "string" }, toolId: { type: "string" },
      action: { type: "string" }, arguments: { type: "object", additionalProperties: true } } } } } };

/** Structured foreign-model transport. It has no tool executor or brain writer. */
export class ExternalAgentClient {
  constructor(private readonly options: ExternalAgentClientOptions = {}) {}
  async turn(request: ExternalAdviceClientRequest, input: ExternalAgentModelTurnInput, signal: AbortSignal,
    onDelta?: (text: string) => void | Promise<void>): Promise<ExternalAgentModelTurnResult> {
    signal.throwIfAborted();
    if (isCliModelProvider(request.provider)) {
      if (!this.options.cli) throw new Error("The installed CLI connection is unavailable.");
      let output = "";
      const prompt = `Return only the requested JSON object. Use the listed tool actions through toolCalls; do not execute native CLI tools.\n${JSON.stringify(input)}`;
      if (Buffer.byteLength(prompt) > MAX_WIRE_BYTES) throw new ExternalAgentContextOverflow();
      try {
        await this.options.cli.stream({ ...request, outputSchema: cliSchema, text: prompt }, delta => {
          signal.throwIfAborted();
          output += delta; if (Buffer.byteLength(output) > MAX_WIRE_BYTES) throw new Error("CLI agent output exceeds the admitted transfer envelope.");
        }, signal);
      } catch (error) {
        if (!signal.aborted && !output && error instanceof Error && contextFailure(error.message)) throw new ExternalAgentContextOverflow();
        throw error;
      }
      signal.throwIfAborted();
      const value = row(JSON.parse(output));
      if (typeof value.text !== "string" || typeof value.complete !== "boolean" || !Array.isArray(value.toolCalls)) throw new Error("The CLI did not return a structured agent turn.");
      const calls = value.toolCalls.map((value: unknown) => {
        const call = row(value), index = indexOfTool(input.tools, call as ExternalAgentToolCall);
        return toolCall(input.tools, call.id, functionName(index), call.arguments);
      });
      if (value.text) await onDelta?.(value.text);
      signal.throwIfAborted();
      return { text: value.text, toolCalls: value.complete ? calls : [], complete: value.complete };
    }
    const url = externalAdviceRequestEndpoint(request);
    await validateExternalAdviceRequestNetwork(request, signal);
    const headers: Record<string, string> = { "content-type": "application/json", accept: "text/event-stream" };
    if (request.credential) {
      if (/[\r\n\0]/.test(request.credential)) throw new Error("The configured model credential is invalid.");
      if (request.provider === "anthropic") headers["x-api-key"] = request.credential;
      else if (request.provider === "gemini") headers["x-goog-api-key"] = request.credential;
      else headers.authorization = `Bearer ${request.credential}`;
    }
    if (request.provider === "anthropic") headers["anthropic-version"] = "2023-06-01";
    const serialized = JSON.stringify(wireBody(request, input));
    if (Buffer.byteLength(serialized) > MAX_WIRE_BYTES) throw new ExternalAgentContextOverflow();
    const timeout = AbortSignal.timeout(this.options.timeoutMs ?? 600_000), combined = AbortSignal.any([signal, timeout]);
    const accelerated = modelProvider(request.provider).kind === "local" &&
      await Promise.resolve().then(() => this.options.readAccelerationEnabled?.()).then(enabled => enabled === true, () => false);
    combined.throwIfAborted();
    const response = await (this.options.fetch ?? fetch)(url, { method: "POST", headers, body: serialized, redirect: "error", signal: combined });
    if (!response.ok) {
      if (await refusedForContext(response)) throw new ExternalAgentContextOverflow();
      throw new Error(`The helper provider returned HTTP ${response.status}.`);
    }
    if (!response.body) throw new Error("The helper provider returned no response stream.");
    let text = "", finishReason = "", providerRequestId: string | undefined;
    const calls = new Map<number, { id: string; name: string; args: string }>();
    const directCalls: ExternalAgentToolCall[] = [];
    let sawTerminal = false, refused = false;
    const append = async (delta: unknown) => {
      combined.throwIfAborted();
      if (typeof delta === "string" && delta) {
        text += delta;
        await onDelta?.(delta);
        combined.throwIfAborted();
      }
    };
    const accept = async (value: Row) => {
      combined.throwIfAborted();
      if (value.error || value.type === "error") {
        if (!text && !calls.size && !directCalls.length && contextFailure(JSON.stringify(value.error ?? value))) throw new ExternalAgentContextOverflow();
        throw new Error("The helper provider reported a generation error.");
      }
      providerRequestId ??= typeof value.id === "string" ? value.id : value.response?.id;
      if (request.provider === "anthropic") {
        const index = Number(value.index ?? 0);
        if (value.type === "content_block_start" && value.content_block?.type === "tool_use") calls.set(index,
          { id: value.content_block.id, name: value.content_block.name, args: "" });
        if (value.type === "content_block_delta") {
          if (value.delta?.type === "text_delta") await append(value.delta.text);
          else if (value.delta?.type === "input_json_delta") { const call = calls.get(index); if (!call) throw new Error("Tool arguments arrived without a tool call."); call.args += value.delta.partial_json; }
        }
        if (value.type === "message_delta") finishReason = value.delta?.stop_reason ?? finishReason;
        if (value.type === "message_stop") sawTerminal = true;
      } else if (request.provider === "openai") {
        const index = Number(value.output_index ?? 0);
        if (value.type === "response.output_text.delta") await append(value.delta);
        if (value.type === "response.refusal.delta") { refused = true; await append(value.delta); }
        if (value.type === "response.output_item.added" && value.item?.type === "function_call") calls.set(index,
          { id: value.item.call_id, name: value.item.name, args: value.item.arguments ?? "" });
        if (value.type === "response.function_call_arguments.delta") { const call = calls.get(index); if (!call) throw new Error("Tool arguments arrived without a tool call."); call.args += value.delta; }
        if (value.type === "response.completed" || value.type === "response.incomplete") {
          sawTerminal = true; finishReason = value.type === "response.completed" ? "stop" : "length";
          for (const item of value.response?.output ?? []) for (const part of item.content ?? []) if (part.type === "refusal") {
            if (!refused) await append(part.refusal); refused = true;
          }
        }
        if (value.type === "response.failed") throw new Error("The helper provider failed to finish its response.");
      } else if (request.provider === "gemini") {
        const candidate = value.candidates?.[0];
        for (const part of candidate?.content?.parts ?? []) {
          if (!part.thought) await append(part.text);
          if (part.functionCall) {
            const call = toolCall(input.tools, part.functionCall.id ?? `gemini-${directCalls.length}`, part.functionCall.name, part.functionCall.args);
            if (typeof part.thoughtSignature === "string") call.providerMetadata = { thoughtSignature: part.thoughtSignature };
            directCalls.push(call);
          }
        }
        if (candidate?.finishReason) { finishReason = candidate.finishReason; sawTerminal = true; }
      } else {
        const choice = value.choices?.[0];
        await append(choice?.delta?.content);
        for (const fragment of choice?.delta?.tool_calls ?? []) {
          if (!Number.isSafeInteger(fragment.index) || fragment.index < 0) throw new Error("Invalid streamed tool index.");
          const call = calls.get(fragment.index) ?? { id: "", name: "", args: "" };
          if (fragment.id) call.id = fragment.id;
          if (fragment.function?.name) call.name += fragment.function.name;
          if (fragment.function?.arguments) call.args += fragment.function.arguments;
          calls.set(fragment.index, call);
        }
        if (choice?.finish_reason) { finishReason = choice.finish_reason; sawTerminal = true; }
      }
    };
    const reader = response.body.getReader(), decoder = new TextDecoder();
    let cancellation: Promise<void> | undefined;
    const cancelReader = () => cancellation ??= reader.cancel(combined.reason).catch(() => undefined);
    const abortRead = () => { void cancelReader(); };
    combined.addEventListener("abort", abortRead, { once: true });
    const framing = accelerated ? new TransportLineBuffer() : undefined;
    const fields = accelerated ? new TransportLineBuffer() : undefined;
    let firstUnfinished = "", hasData = false;
    let buffered = "", total = 0;
    try {
      for (;;) {
        combined.throwIfAborted(); const chunk = await reader.read();
        combined.throwIfAborted();
        if (chunk.done) break;
        total += chunk.value.byteLength; if (total > MAX_WIRE_BYTES) throw new Error("The helper stream exceeded its admitted transfer envelope.");
        const decoded = decoder.decode(chunk.value, { stream: true });
        if (framing && fields) {
          for (const { text } of framing.push(decoded)) {
            const line = text.endsWith("\r") ? text.slice(0, -1) : text;
            if (!line) {
              const data = fields.take();
              firstUnfinished = ""; hasData = false;
              if (data && data !== "[DONE]") await accept(row(JSON.parse(data)));
              continue;
            }
            firstUnfinished ||= line.trimStart()[0] ?? "";
            if (!line.startsWith("data:")) continue;
            if (hasData) fields.append("\n");
            hasData = true;
            fields.append(line.slice(5).trimStart());
          }
          continue;
        }
        buffered += decoded;
        let boundary: RegExpExecArray | null;
        while ((boundary = /\r?\n\r?\n/.exec(buffered))) {
          const event = buffered.slice(0, boundary.index); buffered = buffered.slice(boundary.index + boundary[0].length);
          const data = event.split(/\r?\n/).filter(line => line.startsWith("data:")).map(line => line.slice(5).trimStart()).join("\n");
          if (!data || data === "[DONE]") continue;
          await accept(row(JSON.parse(data)));
        }
      }
      const unfinishedHead = framing ? firstUnfinished || framing.take().trimStart()[0] : buffered.trim()[0];
      if (unfinishedHead && unfinishedHead !== ":") throw new Error("The helper stream ended in an incomplete event.");
      if (!sawTerminal) throw new Error("The helper stream ended without a completed-turn receipt.");
    } finally {
      combined.removeEventListener("abort", abortRead);
      await cancelReader();
      reader.releaseLock();
    }
    combined.throwIfAborted();
    const limited = !["stop", "tool_calls", "function_call", "end_turn", "tool_use", "STOP", "stop_sequence"].includes(finishReason);
    // A valid prefix is not an authorized complete action proposal. Never
    // dispatch calls from a refused/limited response, even when JSON parses.
    if (limited || refused) return { text, toolCalls: [], finishReason: refused ? "refusal" : finishReason, complete: false, ...(providerRequestId ? { providerRequestId } : {}) };
    const toolCalls = [...calls.values()].map(call => toolCall(input.tools, call.id, call.name, call.args)).concat(directCalls);
    if (new Set(toolCalls.map(call => call.id)).size !== toolCalls.length) throw new Error("The helper repeated a tool call identity.");
    return { text, toolCalls, finishReason, complete: true, ...(providerRequestId ? { providerRequestId } : {}) };
  }
}
