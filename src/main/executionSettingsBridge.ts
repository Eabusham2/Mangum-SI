import type { BrainRepository } from "./brainRepository";
import type { BrainDocument } from "../shared/types";
import type { ChatWorkspaceControlService } from "./chatWorkspaceControlService";
import type { BrainSettingsOperationDescriptor } from "./brainSettingsBridge";
import type { DecoderExecutionApi } from "../shared/decoderExecution";
import type { CachedDecoderExecutionApi } from "../shared/cachedDecoderExecution";
import type { NativeOperationAutoApi } from "../shared/nativeOperationAuto";
import type { RegionalExecutionApi } from "../shared/regionalExecution";
import type { HostActionOriginAuthority } from "../shared/hostActionAuthority";
import { resourceConfigurationHash } from "./resourceConfigurationGuard";
import { withExecutionSettingsAuthority } from "./executionSettingsAuthority";

export interface ExecutionSettingsBridgeDependencies {
  repository: { get(...args: Parameters<BrainRepository["get"]>): Promise<Pick<BrainDocument, "id" | "config">> };
  workspaceControls: Pick<ChatWorkspaceControlService, "queueDeferredSettingsOperation">;
  decoderExecution?: DecoderExecutionApi;
  cachedDecoderExecution?: CachedDecoderExecutionApi;
  nativeOperationAuto?: NativeOperationAutoApi;
  regionalExecution?: RegionalExecutionApi;
}
type Provider = "decoderExecution" | "cachedDecoderExecution" | "nativeOperationAuto" | "regionalExecution";
interface Definition { id: string; label: string; provider: Provider; method: string; properties: Record<string, unknown>; required: string[]; readonly?: boolean }
const id = { type: "string", minLength: 1, maxLength: 256 }, hash = { type: "string", pattern: "^[a-f0-9]{64}$" };
const acknowledge = { acknowledgeCudaCpuTileFallback: { const: true } }, review = { reviewId: id, samplesPerCandidate: { type: "integer", minimum: 3 } }, stop = { operationId: id };
const definitions: readonly Definition[] = [
  { id: "decoder-execution.capture-next", label: "Capture the next normal decoder input", provider: "decoderExecution", method: "captureNext", properties: acknowledge, required: [] },
  { id: "decoder-execution.prepare", label: "Prepare decoder device comparison", provider: "decoderExecution", method: "prepare", properties: {}, required: [] },
  { id: "decoder-execution.calibrate", label: "Measure reviewed decoder routes", provider: "decoderExecution", method: "calibrate", properties: review, required: ["reviewId"] },
  { id: "decoder-execution.apply", label: "Use a measured decoder proposal", provider: "decoderExecution", method: "apply", properties: { proposalId: id, proposalSha256: hash }, required: ["proposalId", "proposalSha256"] },
  { id: "decoder-execution.status", label: "Read decoder execution status", provider: "decoderExecution", method: "status", properties: {}, required: [], readonly: true },
  { id: "decoder-execution.stop", label: "Stop selected decoder measurement", provider: "decoderExecution", method: "stop", properties: stop, required: [] },
  { id: "cached-decoder-execution.prepare", label: "Prepare retained-decoder comparison", provider: "cachedDecoderExecution", method: "prepare", properties: acknowledge, required: [] },
  { id: "cached-decoder-execution.arm", label: "Arm a reviewed retained-decoder comparison", provider: "cachedDecoderExecution", method: "arm", properties: review, required: ["reviewId"] },
  { id: "cached-decoder-execution.status", label: "Read retained-decoder status", provider: "cachedDecoderExecution", method: "status", properties: {}, required: [], readonly: true },
  { id: "cached-decoder-execution.stop", label: "Stop selected retained-decoder comparison", provider: "cachedDecoderExecution", method: "stop", properties: stop, required: [] },
  { id: "native-operation-auto.prepare", label: "Prepare automatic native placement", provider: "nativeOperationAuto", method: "prepare", properties: acknowledge, required: [] },
  { id: "native-operation-auto.arm", label: "Arm reviewed automatic native placement", provider: "nativeOperationAuto", method: "arm", properties: review, required: ["reviewId"] },
  { id: "native-operation-auto.status", label: "Read native placement status", provider: "nativeOperationAuto", method: "status", properties: {}, required: [], readonly: true },
  { id: "native-operation-auto.plans", label: "Read qualified native placement plans", provider: "nativeOperationAuto", method: "plans", properties: { after: { type: "string" }, limit: { type: "integer", minimum: 1, maximum: 128 } }, required: [], readonly: true },
  { id: "native-operation-auto.stop", label: "Stop selected automatic placement", provider: "nativeOperationAuto", method: "stop", properties: stop, required: [] },
  { id: "regional-execution.prepare", label: "Review saved manual regional routes", provider: "regionalExecution", method: "prepare", properties: { start: { type: "integer", minimum: 0 }, count: { type: "integer", minimum: 1, maximum: 256 } }, required: [] },
  { id: "regional-execution.status", label: "Read manual regional status", provider: "regionalExecution", method: "status", properties: {}, required: [], readonly: true },
  { id: "regional-execution.activate", label: "Activate a reviewed manual regional route", provider: "regionalExecution", method: "activate", properties: { reviewId: id }, required: ["reviewId"] },
  { id: "regional-execution.deactivate", label: "Deactivate selected manual regional routes", provider: "regionalExecution", method: "deactivate", properties: { epoch: { type: "string", minLength: 1 } }, required: [] }
];
const HASH = /^[a-f0-9]{64}$/, OWNER = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/, ID = /^[A-Za-z0-9][A-Za-z0-9:._-]{0,255}$/;
function definition(operation: string): Definition { const value = definitions.find(item => item.id === operation); if (!value) throw new Error("Unknown native execution setting."); return value; }
function argumentsFor(value: unknown, op: Definition): Record<string, unknown> {
  const allowed = ["expectedConfigSha256", ...Object.keys(op.properties)];
  if (!value || typeof value !== "object" || Array.isArray(value) || ![Object.prototype, null].includes(Object.getPrototypeOf(value)) ||
      Reflect.ownKeys(value).some(key => typeof key !== "string" || !allowed.includes(key)))
    throw new Error("Native execution settings accept declared intent only, never owner paths, topology or caller authority.");
  const args = value as Record<string, unknown>;
  if (typeof args.expectedConfigSha256 !== "string" || !HASH.test(args.expectedConfigSha256)) throw new Error("Inspect current brain settings before reviewing native execution.");
  for (const key of op.required) if (args[key] === undefined) throw new Error(`Native execution needs its actual ${key}.`);
  for (const key of ["reviewId", "proposalId", "operationId"]) if (args[key] !== undefined && (typeof args[key] !== "string" || !ID.test(args[key] as string))) throw new Error(`Invalid native ${key}.`);
  if (args.proposalSha256 !== undefined && (typeof args.proposalSha256 !== "string" || !HASH.test(args.proposalSha256))) throw new Error("A measured proposal checksum is required.");
  if (args.acknowledgeCudaCpuTileFallback !== undefined && args.acknowledgeCudaCpuTileFallback !== true) throw new Error("CUDA packed-CPU fallback requires explicit acknowledgement.");
  for (const [key, minimum, maximum] of [["samplesPerCandidate", 3, Number.MAX_SAFE_INTEGER], ["start", 0, Number.MAX_SAFE_INTEGER], ["count", 1, 256], ["limit", 1, 128]] as const)
    if (args[key] !== undefined && (!Number.isSafeInteger(args[key]) || Number(args[key]) < minimum || Number(args[key]) > maximum)) throw new Error(`Invalid native ${key}.`);
  for (const key of ["epoch", "after"]) if (args[key] !== undefined && (typeof args[key] !== "string" || !(args[key] as string).length || (args[key] as string).includes("\0"))) throw new Error(`Invalid native ${key}.`);
  return structuredClone(args);
}

/** Model discovery performs no engine RPC. Invocation later uses the same
 * genuine current-owner/review/resource APIs as the visible Advanced controls. */
export class ExecutionSettingsBridge {
  constructor(private readonly dependencies: ExecutionSettingsBridgeDependencies) {}
  operations(): BrainSettingsOperationDescriptor[] {
    return definitions.map(op => ({ id: op.id, label: op.label, mutates: !op.readonly, requiresHumanReview: !op.readonly,
      inputSchema: { type: "object", additionalProperties: false, properties: { expectedConfigSha256: hash, ...op.properties }, required: ["expectedConfigSha256", ...op.required] } }));
  }
  async prepare(brainId: string, operation: string, value: unknown): Promise<unknown> {
    if (!OWNER.test(brainId)) throw new Error("Invalid native settings brain owner.");
    const op = definition(operation), args = argumentsFor(value, op), brain = await this.dependencies.repository.get(brainId, false);
    if (brain.id !== brainId) throw new Error("The native settings metadata owner changed.");
    if (resourceConfigurationHash(brain.config) !== args.expectedConfigSha256) throw new Error("Brain settings changed after inspection.");
    return { brainId, operation, arguments: args, requiresExplicitlyLoadedBrain: true,
      ...(this.dependencies[op.provider] ? {} : { manualStep: "Open Advanced execution in this app. Its native control service is unavailable in this runtime." }) };
  }
  async execute(brainId: string, operation: string, value: unknown, _requestId: string, signal: AbortSignal, authority: HostActionOriginAuthority): Promise<unknown> {
    const current = async () => { signal.throwIfAborted(); authority.signal.throwIfAborted(); await authority.assertCurrent(); signal.throwIfAborted(); authority.signal.throwIfAborted(); };
    await current();
    const prepared = await this.prepare(brainId, operation, value) as { arguments: Record<string, unknown>; manualStep?: string };
    await current();
    if (prepared.manualStep) return { state: "blocked", applied: false, requiresUserAction: true, detail: prepared.manualStep, modelLoadedByAction: false };
    const op = definition(operation), args = prepared.arguments;
    const { expectedConfigSha256, ...parameters } = args;
    return this.dependencies.workspaceControls.queueDeferredSettingsOperation(brainId,
      { expectedConfigSha256: String(expectedConfigSha256), settingOperation: operation, notifySettingsApplied: !op.readonly }, signal, authority, guard => withExecutionSettingsAuthority(guard, async () => {
        const api = this.dependencies[op.provider];
        if (!api) throw new Error("The native execution service became unavailable.");
        const method = (api as unknown as Record<string, unknown>)[op.method];
        if (typeof method !== "function") throw new Error("The registered native execution method is unavailable.");
        // Method names come only from the static table; brainId is supplied by
        // Main, never from JSON. Existing APIs validate every real review ID.
        return Reflect.apply(method, api, op.method === "status" ? [brainId] : [{ ...parameters, brainId }]);
      }));
  }
}
