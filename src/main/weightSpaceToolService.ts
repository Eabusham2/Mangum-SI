import { createHash } from "node:crypto";
import type { HostActionOriginAuthority } from "../shared/hostActionAuthority";
import type { NativeCandidateToolJob } from "../shared/nativeCandidateTool";
import { nativeCandidateToolRequest, nativeCandidateArgumentsJson } from "../shared/nativeCandidateTool";
import { validateWeightInspection, type WeightInspectionRequest } from "../shared/weightSpace";
import type { NativeCandidateToolService } from "./nativeCandidateToolService";
import type { AwaitNativeCandidateReplyCommit } from "./learningExecutionContext";

export interface WeightSpaceAssistOperation {
  brainId: string;
  objective: string;
  channel: "assistant" | "reviewer";
  requestId: string;
  signal: AbortSignal;
  requireCurrent(): Promise<void>;
  admit(bytes: number): Promise<void>;
  inspect(arguments_: WeightInspectionRequest): Promise<Record<string, unknown>>;
  propose(arguments_: Record<string, unknown>): Promise<NativeCandidateToolJob>;
}

export interface WeightSpaceToolDependencies {
  candidates: Pick<NativeCandidateToolService, "execute">;
  job(brainId: string, jobId: string): Promise<NativeCandidateToolJob>;
  assertOwner(brainId: string): Promise<void>;
  assertLoadedBoundary(brainId: string): Promise<void>;
  checkResources(brainId: string, bytes: number, purpose: string): Promise<void>;
  inspect(brainId: string, arguments_: WeightInspectionRequest, requestId: string,
    signal: AbortSignal, requireCurrent: () => Promise<void>): Promise<Record<string, unknown>>;
  assist?(operation: WeightSpaceAssistOperation): Promise<unknown>;
}

const identity = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
function checkedIdentity(value: string, label: string): void {
  if (typeof value !== "string" || identity.exec(value)?.[0] !== value) throw new Error(`Invalid ${label}.`);
}
function derivedRequestId(requestId: string, suffix: string): string {
  return createHash("sha256").update(`${requestId}\0${suffix}`).digest("hex");
}

/** A single permissioned interface for native RSI and selected helper models.
 * Helper text never becomes a host grant or arbitrary Python execution. Each
 * read independently acquires the actual loaded owner; proposals use the
 * existing candidate controller, evaluator, promotion and rollback lifecycle. */
export class WeightSpaceToolService {
  constructor(private readonly dependencies: WeightSpaceToolDependencies) {}

  async execute(brainId: string, action: string, arguments_: Record<string, unknown>, requestId: string,
    signal: AbortSignal, authority?: HostActionOriginAuthority, awaitReplyCommit?: AwaitNativeCandidateReplyCommit): Promise<unknown> {
    checkedIdentity(brainId, "weight owner"); checkedIdentity(requestId, "weight request");
    if (!authority) throw new Error("Weight editing requires the current main-owned permission/origin scope.");
    const original = { revision: authority.revision, signal: authority.signal, assertCurrent: authority.assertCurrent };
    const raw = JSON.parse(nativeCandidateArgumentsJson(arguments_)) as Record<string, unknown>;
    const requireCurrent = async (): Promise<void> => {
      signal.throwIfAborted(); original.signal.throwIfAborted();
      if (authority.revision !== original.revision || authority.signal !== original.signal || authority.assertCurrent !== original.assertCurrent)
        throw new Error("The weight-editing authority changed.");
      await original.assertCurrent.call(authority);
      await this.dependencies.assertOwner(brainId);
      signal.throwIfAborted(); original.signal.throwIfAborted();
      if (authority.revision !== original.revision || authority.signal !== original.signal || authority.assertCurrent !== original.assertCurrent)
        throw new Error("The weight-editing authority changed during admission.");
    };
    await requireCurrent();
    if (action === "native-status" || action === "native-stop") {
      if (Object.keys(raw).length !== 1 || typeof raw.jobId !== "string") throw new Error("Weight job status/Stop requires only an exact jobId.");
      checkedIdentity(raw.jobId, "weight job");
      const job = await this.dependencies.job(brainId, raw.jobId);
      if (job.brainId !== brainId || job.candidateKind !== "weights") throw new Error("This job is not a weight-editing candidate for the selected brain.");
      await requireCurrent();
      return this.dependencies.candidates.execute(brainId, action, raw, requestId, signal, authority);
    }
    const inspect = async (input: WeightInspectionRequest): Promise<Record<string, unknown>> => {
      const request = validateWeightInspection(input);
      await requireCurrent();
      // This is a transfer-page reservation, not a total-model limit. The
      // worker separately admits the exact native scratch and parameter read.
      await this.dependencies.checkResources(brainId, 65_536 + (request.count ?? 128) * 256, "Weight inspection page");
      await requireCurrent(); await this.dependencies.assertLoadedBoundary(brainId); await requireCurrent();
      // Main's chat writer is held across generation. Acquiring it here would
      // wait behind the very reply awaiting this tool. The loaded supervisor
      // uses the existing cooperative neural boundary during chat, or the
      // normal same-owner serial slot when idle; it never reads on stdin.
      const result = await this.dependencies.inspect(brainId, request, derivedRequestId(requestId, nativeCandidateArgumentsJson({ ...request })),
        signal, async () => { await requireCurrent(); await this.dependencies.assertLoadedBoundary(brainId); await requireCurrent(); });
      await requireCurrent();
      if (!result || result.brainId !== brainId || result.format !== "omni-weight-inspection" || result.version !== 1 ||
          typeof result.baseParameterChecksum !== "string" || !/^[a-f0-9]{64}$/.test(result.baseParameterChecksum))
        throw new Error("The native weight inspection did not return its exact owner and parameter checksum.");
      if (request.baseParameterChecksum && request.baseParameterChecksum !== result.baseParameterChecksum)
        throw new Error("The brain weights changed during the selected inspection.");
      return result;
    };
    const propose = async (input: Record<string, unknown>): Promise<NativeCandidateToolJob> => {
      const copied = JSON.parse(nativeCandidateArgumentsJson(input)) as Record<string, unknown>;
      if (copied.candidateKind !== undefined && copied.candidateKind !== "weights") throw new Error("Weight editing cannot invoke another candidate kind.");
      const request = { ...copied, candidateKind: "weights", recursive: copied.recursive ?? true };
      nativeCandidateToolRequest(brainId, request);
      await requireCurrent();
      return this.dependencies.candidates.execute(brainId, "propose", request,
        derivedRequestId(requestId, "weight-proposal"), signal, authority, ...(awaitReplyCommit ? [awaitReplyCommit] as const : []));
    };
    if (action === "inspect") return inspect(raw);
    if (action === "propose") return propose(raw);
    if (action === "assist") {
      if (Object.keys(raw).some(key => !["objective", "channel"].includes(key)) ||
          typeof raw.objective !== "string" || !raw.objective.trim() || raw.objective.includes("\0") ||
          raw.channel !== undefined && !["assistant", "reviewer"].includes(String(raw.channel)))
        throw new Error("Weight assistance requires an objective and an optional configured assistant/reviewer channel.");
      if (!this.dependencies.assist) throw new Error("The selected local/API helper is unavailable.");
      await requireCurrent(); await this.dependencies.assertLoadedBoundary(brainId);
      // Do not hold the brain writer across network calls. Every inspected
      // page is separately serialized, and its checksum pins the eventual edit.
      return this.dependencies.assist({ brainId, objective: raw.objective, channel: (raw.channel ?? "assistant") as "assistant" | "reviewer",
        requestId, signal, requireCurrent, inspect, propose,
        admit: async bytes => { await requireCurrent(); await this.dependencies.checkResources(brainId, bytes, "Weight-programming helper transcript"); await requireCurrent(); } });
    }
    throw new Error("Unknown weight-editing operation.");
  }
}
