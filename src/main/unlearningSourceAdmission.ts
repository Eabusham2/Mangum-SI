/** Main-owned source-cleanup scope. No exported JSON can construct this grant. */
const ISSUE = Symbol("unlearning-source-cleanup-admission");
interface Custody {
  brainId: string;
  operationId: string;
  token: string;
  child: object;
  requireCurrent(): Promise<void>;
  closed: boolean;
}
const scopes = new WeakMap<UnlearningSourceAdmission, Custody>();
const METHODS = new Set(["weight_unlearning_sources", "weight_unlearning_count_tokens", "weight_unlearning_prepare_sources",
  "weight_unlearning_apply", "weight_program", "weight_clear_context", "connected_mini_factor"]);

/** The cue is held only by the current Main job, never in candidate operands. */
export interface ConnectedMiniRecallOperand {
  readonly operationId: string;
  readonly targetSha256: string;
  readonly topic: string;
}
export interface ConnectedMiniRecallGrant {
  readonly operand: ConnectedMiniRecallOperand;
  readonly admission: UnlearningSourceAdmission;
}

export class UnlearningSourceAdmission {
  constructor(key: symbol) {
    if (key !== ISSUE) throw new Error("Source cleanup requires an actual Main-issued scope.");
  }
  close(): void { const scope = scopes.get(this); if (scope) scope.closed = true; }
  toJSON(): never { throw new Error("Private source cleanup authority is not portable data."); }
}

/** Called by the supervisor only after its same-child begin RPC actually ACKs. */
export function issueUnlearningSourceAdmission(input: { brainId: string; operationId: string; token: string },
  child: object, requireCurrent: () => Promise<void>): UnlearningSourceAdmission {
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(input.brainId) || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(input.operationId) ||
      !/^[a-f0-9]{64}$/.test(input.token) || !child || typeof child !== "object" || typeof requireCurrent !== "function")
    throw new Error("Invalid native source-cleanup admission.");
  const result = new UnlearningSourceAdmission(ISSUE);
  scopes.set(result, { ...input, child, requireCurrent, closed: false }); return result;
}

export async function privateUnlearningTransportParameters(admission: UnlearningSourceAdmission, child: object,
  method: string, params: Record<string, unknown>): Promise<Record<string, unknown>> {
  const scope = admission instanceof UnlearningSourceAdmission ? scopes.get(admission) : undefined;
  if (!scope || scope.closed || scope.child !== child || params.brainId !== scope.brainId || !METHODS.has(method) ||
      Object.hasOwn(params, "__unlearningOperationToken")) throw new Error("The source-cleanup request lost its exact private owner or method.");
  if (method === "connected_mini_factor" && (params.unlearningRecall as ConnectedMiniRecallOperand | undefined)?.operationId !== scope.operationId)
    throw new Error("The Connected Mini factor check has another source cleanup operation.");
  await scope.requireCurrent();
  if (scope.closed || scope.child !== child) throw new Error("The source-cleanup scope ended before dispatch.");
  return { ...params, __unlearningOperationToken: scope.token };
}
