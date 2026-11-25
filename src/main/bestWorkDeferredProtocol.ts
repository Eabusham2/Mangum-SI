type DeferredAgentForkProtocol = readonly ["agent.fork", "spawn" | "start"];

// Internal neural readout copied into the original proposal; not batch tool
// operands. Main strips this provenance before dispatching the real request.
const startArguments = new Set([
  "objective", "workers", "bestWorkEnabled", "assemblyIds", "assemblyIdPage", "assemblyIdView", "sourceTurnId", "organic"
]);

/** Match the native checkpoint protocol, not host authorization or a result. */
export function bestWorkDeferredAgentProtocol(action: unknown, argumentsValue?: unknown): DeferredAgentForkProtocol | undefined {
  if (action === null || typeof action !== "object" || Array.isArray(action)) return;
  const proposal = action as Record<string, unknown>;
  if (proposal.kind !== "agent" || proposal.toolId !== "agent.fork") return;
  const rawArguments = argumentsValue === undefined ? proposal.arguments : argumentsValue;
  if (rawArguments === null || typeof rawArguments !== "object" || Array.isArray(rawArguments)) return;
  const args = rawArguments as Record<string, unknown>;
  const objective = args.objective;
  if (typeof objective !== "string" || objective.includes("\0") || !objective.trim()) return;
  if (proposal.action === "spawn" && (args.backend == null || args.backend === "native")) return ["agent.fork", "spawn"];
  if (proposal.action !== "start" || Object.keys(args).some(key => !startArguments.has(key)) ||
      !objective.replace(/[\u001c-\u001f\u0085]/gu, "").trim() || /[\ud800-\udfff]/u.test(objective)) return;
  if (Object.hasOwn(args, "workers") && (typeof args.workers !== "number" || !Number.isSafeInteger(args.workers) || args.workers < 1) ||
      Object.hasOwn(args, "bestWorkEnabled") && typeof args.bestWorkEnabled !== "boolean") return;
  return ["agent.fork", "start"];
}
