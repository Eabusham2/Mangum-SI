import { createHash } from "node:crypto";
import type { HostActionOriginAuthority } from "../shared/hostActionAuthority";
import type { StudioSettingsReview } from "../shared/studioSettings";
import { compileRuntimeActionInput } from "./pluginRuntimeValidation";
import type { AppSettingsDomainChange } from "../shared/appSettings";

export interface StudioSettingsContext {
  brainId: string;
  requestId: string;
  signal: AbortSignal;
  requireCurrent(): Promise<void>;
  authority?: HostActionOriginAuthority;
}
export interface StudioSettingsOperation {
  id: string;
  label: string;
  description?: string;
  scope?: "brain" | "installation";
  mutates: boolean;
  requiresHumanReview?: boolean;
  inputSchema: Record<string, unknown>;
  /** Stable revision/settings/source data only, never clock or resource samples. */
  prepare?(context: StudioSettingsContext, args: Record<string, unknown>): Promise<unknown>;
  execute(context: StudioSettingsContext, args: Record<string, unknown>): Promise<unknown>;
}
const OPERATION_ID = /^[a-z][a-z0-9]*(?:[.-][a-z0-9]+)*$/;
function object(value: unknown): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Settings operands must be an object.");
  return value as Record<string, unknown>;
}
function keys(value: Record<string, unknown>, allowed: readonly string[]): void {
  if (Object.keys(value).some(key => !allowed.includes(key))) throw new Error("This settings action contains undeclared fields.");
}
function canonical(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(canonical);
  return value && typeof value === "object" ? Object.fromEntries(Object.entries(value)
    .sort(([left], [right]) => left < right ? -1 : left > right ? 1 : 0).map(([key, item]) => [key, canonical(item)])) : value;
}
export function studioSettingsReviewFingerprint(review: StudioSettingsReview): string {
  return createHash("sha256").update(JSON.stringify(canonical(review))).digest("hex");
}

/** Main-owned allowlist of real app services. It is not arbitrary IPC, JS,
 * filesystem access, a permission grant, or a replacement for source review. */
export class StudioSettingsService {
  private revision = 0;
  private eventSequence = 0;
  private readonly listeners = new Set<(event: AppSettingsDomainChange) => void>();
  private readonly operations = new Map<string, { operation: StudioSettingsOperation; validate?: ReturnType<typeof compileRuntimeActionInput> }>();
  constructor(private readonly options: { admit?(brainId: string, bytes: number, purpose: string): Promise<void> } = {}) {}
  onChanged(listener: (event: AppSettingsDomainChange) => void): () => void {
    this.listeners.add(listener); return () => { this.listeners.delete(listener); };
  }
  notifyChanged(brainId: string, operation: string): void {
    const selected = this.operations.get(operation)?.operation;
    const event: AppSettingsDomainChange = { brainId, operation, scope: selected?.scope ?? "brain", sequence: ++this.eventSequence };
    for (const listener of this.listeners) try { listener(structuredClone(event)); } catch { /* Display observers do not change a committed outcome. */ }
  }
  register(operation: StudioSettingsOperation): void {
    if (!OPERATION_ID.test(operation.id) || this.operations.has(operation.id) || !operation.label.trim() ||
        typeof operation.mutates !== "boolean" || typeof operation.execute !== "function")
      throw new Error("Invalid or duplicate registered settings operation.");
    this.operations.set(operation.id, { operation: { ...operation, inputSchema: structuredClone(operation.inputSchema) } });
    this.revision++;
  }
  private resolve(action: string, input: Record<string, unknown>) {
    keys(input, ["operation", "arguments"]);
    if (typeof input.operation !== "string" || !OPERATION_ID.test(input.operation)) throw new Error("Choose an exact settings operation from catalog.");
    const selected = this.operations.get(input.operation);
    if (!selected) throw new Error("That settings operation is not registered on this installation. Inspect catalog; no change was made.");
    if (action !== "inspect" && action !== "change" || selected.operation.mutates !== (action === "change"))
      throw new Error("Use inspect for a read-only operation and change for an actual settings mutation.");
    const args = structuredClone(input.arguments === undefined ? {} : object(input.arguments));
    const validate = selected.validate ?? (selected.validate = compileRuntimeActionInput(selected.operation.inputSchema));
    if (!validate(args)) throw new Error("Settings operands do not match this operation's declared fields. Inspect catalog with includeSchemas first.");
    return { ...selected, args };
  }
  async prepare(brainId: string, action: string, input: Record<string, unknown>, signal: AbortSignal,
    requireCurrent: () => Promise<void>): Promise<StudioSettingsReview | undefined> {
    if (action !== "change") return undefined;
    const { operation, args } = this.resolve(action, input), revision = this.revision;
    const current = async () => { signal.throwIfAborted(); await requireCurrent(); signal.throwIfAborted(); };
    await current();
    await this.options.admit?.(brainId, Buffer.byteLength(JSON.stringify(args)) * 8 + 65536, "prepare app settings change");
    const context: StudioSettingsContext = { brainId, requestId: "settings-review", signal, requireCurrent: current };
    const before = operation.prepare ? await operation.prepare(context, args) : null;
    await this.options.admit?.(brainId, Buffer.byteLength(JSON.stringify(before ?? null)) * 8 + 65536, "review app settings metadata");
    await current();
    if (revision !== this.revision) throw new Error("Available app settings changed while preparing this request. Inspect again.");
    return { kind: "omni-settings-review", brainId, operation: operation.id, label: operation.label, registryRevision: revision,
      requiresHumanReview: operation.requiresHumanReview === true, requested: structuredClone(args), current: structuredClone(before) };
  }
  async execute(brainId: string, action: string, input: Record<string, unknown>, requestId: string,
    signal: AbortSignal, requireCurrent: () => Promise<void>, authority?: HostActionOriginAuthority): Promise<unknown> {
    const current = async () => { signal.throwIfAborted(); await requireCurrent(); signal.throwIfAborted(); };
    await current();
    if (action === "catalog") {
      keys(input, ["prefix", "includeSchemas"]);
      if (input.prefix !== undefined && typeof input.prefix !== "string" || input.includeSchemas !== undefined && typeof input.includeSchemas !== "boolean")
        throw new Error("Invalid settings catalog selection.");
      const prefix = typeof input.prefix === "string" ? input.prefix : "";
      return { format: "omni-settings-catalog", registryRevision: this.revision,
        operations: [...this.operations.values()].map(value => value.operation).filter(value => value.id.startsWith(prefix)).map(operation => ({
          id: operation.id, label: operation.label, ...(operation.description ? { description: operation.description } : {}),
          scope: operation.scope ?? "brain", mutates: operation.mutates, requiresHumanReview: operation.requiresHumanReview === true,
          ...(input.includeSchemas === true ? { inputSchema: structuredClone(operation.inputSchema) } : {})
        })), sourceCreationTool: "studio.tools", credentialEntry: "trusted-settings-forms-only", grantsChanged: false };
    }
    const { operation, args } = this.resolve(action, input);
    await this.options.admit?.(brainId, Buffer.byteLength(JSON.stringify(args)) * 8 + 65536, "apply app settings operands");
    await current();
    // The operation owns its commit/CAS barrier. A completed mutation is never
    // rewritten as 'no effect' by a cancellation or deliberate self-disable after it.
    const result = await operation.execute({ brainId, requestId, signal, requireCurrent: current, authority }, args);
    if (!operation.mutates) await current();
    else {
      const receipt = result && typeof result === "object" ? result as Record<string, unknown> : undefined;
      const queued = receipt?.format === "omni-chat-resource-operation" && ["queued", "applying"].includes(String(receipt.state));
      if (!queued && receipt?.allowed !== false && receipt?.requiresUserAction !== true && receipt?.settingsChanged !== false) this.notifyChanged(brainId, operation.id);
    }
    return result;
  }
}
