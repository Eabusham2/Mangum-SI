import type { ExternalAgentService } from "./externalAgentService";
import { isAgentContextPolicy } from "../shared/externalAgents";

/** Stop waiting without implicitly cancelling the independent worker. */
export function awaitAgentTask<T>(operation: Promise<T>, signal: AbortSignal): Promise<T> {
  return new Promise((resolve, reject) => {
    const abort = () => { signal.removeEventListener("abort", abort); reject(signal.reason); };
    operation.then(value => { signal.removeEventListener("abort", abort); if (!signal.aborted) resolve(value); }, error => {
      signal.removeEventListener("abort", abort); reject(error);
    });
    if (signal.aborted) abort(); else signal.addEventListener("abort", abort, { once: true });
  });
}

/** Model-facing results never disclose one-use human approval tokens. */
export function externalAgentToolResult(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(externalAgentToolResult);
  if (!value || typeof value !== "object") return value;
  return Object.fromEntries(Object.entries(value).filter(([key]) => !["approvalToken", "pendingApproval", "reviewToken", "parentContext"].includes(key))
    .map(([key, child]) => [key, externalAgentToolResult(child)]));
}
export async function executeExternalAgentCommand(agents: ExternalAgentService, brainId: string, action: string,
  args: Record<string, unknown>, signal: AbortSignal, assertCurrent: () => Promise<void>, sourceAgent?: string): Promise<unknown> {
  signal.throwIfAborted(); await assertCurrent(); signal.throwIfAborted();
  const allowed: Record<string, string[]> = { start: ["objective", "channel", "requestId", "contextPolicy"], list: [], status: ["agentId"], read: ["agentId"], wait: ["agentId"],
    send: ["agentId", "text", "requestId"], steer: ["agentId", "text", "requestId"], continue: ["agentId", "requestId"], stop: ["agentId"] };
  if (!allowed[action] || Object.keys(args).some(key => !allowed[action]!.includes(key))) throw new Error("Unknown helper-agent action or operand.");
  const id = typeof args.agentId === "string" ? args.agentId : "";
  const requestId = typeof args.requestId === "string" ? args.requestId : crypto.randomUUID();
  let result: unknown;
  switch (action) {
    case "start": {
      const policy = args.contextPolicy;
      if (policy !== undefined && policy !== "none" && !isAgentContextPolicy(policy)) throw new Error("Unknown helper context policy.");
      // Bind creation to the calling tool's authority. The admitted helper can then
      // outlive this tool call, under its own continuously checked parent grants.
      let launching: (() => Promise<void>) | undefined = assertCurrent;
      try {
        result = await agents.start(brainId, { requestId, objective: args.objective as string, contextPolicy: policy,
          connection: { channel: args.channel === undefined ? "assistant" : args.channel as "assistant" | "reviewer" } },
          () => launching?.() ?? Promise.resolve(), sourceAgent);
      } finally { launching = undefined; }
      break;
    }
    case "list": result = await agents.list(brainId); break;
    case "status": result = (await agents.list(brainId)).find(agent => agent.id === id); if (!result) throw new Error("That helper agent does not belong to this brain."); break;
    case "read": result = await agents.history(brainId, id); break;
    case "wait": result = await awaitAgentTask(agents.wait(brainId, id), signal); break;
    case "send": case "steer": result = await agents[action](brainId, id, { requestId, text: args.text as string }); break;
    case "continue": result = await agents.continue(brainId, id, { requestId }); break;
    case "stop": result = await agents.cancel(brainId, id); break;
  }
  return externalAgentToolResult(result);
}
