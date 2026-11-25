import type { EvolutionRun, EvolutionStartRequest, OmniApi } from "../../shared/types";
import { validateNapRequest } from "../../shared/nap";
import { conciseUiMessage } from "./uiPresentation";
import type { ChatWorkspaceActivitySnapshot } from "./chatWorkspaceActivity";

/** Explicit app command only; ordinary prose and undeclared focus arguments stay chat. */
export function isNapCommand(text: string): boolean {
  return text.trim().toLowerCase() === "/nap";
}

export type NapStartOptions = Pick<EvolutionStartRequest, "geometryHoldouts" | "napDevelopment">;

function finalHoldouts(value: unknown): NonNullable<EvolutionStartRequest["geometryHoldouts"]> {
  const record = (value: unknown, keys: string[], label: string): Record<string, unknown> => {
    if (!value || typeof value !== "object" || Array.isArray(value)
      || Object.keys(value).sort().join(",") !== [...keys].sort().join(",")) throw new Error(`${label} has an invalid declaration.`);
    return value as Record<string, unknown>;
  };
  const path = (value: unknown): string => {
    if (typeof value !== "string" || !value.trim() || value.includes("\0")) throw new Error("Final evaluation files need their exact source paths.");
    return value;
  };
  const categories = record(value, ["token", "modality", "tool"], "Final evaluation data");
  const entries = (name: string): unknown[] => {
    if (!Array.isArray(categories[name]) || !categories[name].length) throw new Error(`Final ${name} checks need at least one file.`);
    return categories[name];
  };
  const counted = (name: string) => entries(name).map(value => {
    const row = record(value, ["path", "records"], `Final ${name} check`);
    if (!Number.isSafeInteger(row.records) || Number(row.records) < 1) throw new Error(`Final ${name} checks need positive exact record counts.`);
    return { path: path(row.path), records: Number(row.records) };
  });
  const modality = entries("modality").map(value => {
    const row = record(value, ["path", "kind", "conditionText"], "Final modality check");
    if (!["image", "audio", "video"].includes(String(row.kind)) || typeof row.conditionText !== "string"
      || !row.conditionText.trim() || row.conditionText.includes("\0")) throw new Error("Final modality checks need a media kind and recorded condition text.");
    return { path: path(row.path), kind: row.kind as "image" | "audio" | "video", conditionText: row.conditionText };
  });
  return { token: counted("token"), modality, tool: counted("tool") };
}

/** Detach exact operator declarations before any asynchronous wait or IPC. */
export function napStartRequest(brainId: string, options: NapStartOptions = {}): EvolutionStartRequest {
  if (!options || typeof options !== "object" || Array.isArray(options)
    || Object.keys(options).some(key => key !== "geometryHoldouts" && key !== "napDevelopment")) throw new Error("Unsupported Nap evaluation option.");
  const request: EvolutionStartRequest = { brainId, objective: "Nap", candidateKind: "neural", nap: true, recursive: false };
  if (options.geometryHoldouts !== undefined) request.geometryHoldouts = finalHoldouts(options.geometryHoldouts);
  if (options.napDevelopment !== undefined) request.napDevelopment = structuredClone(options.napDevelopment);
  validateNapRequest(request);
  return request;
}

export function napOptionsFromJson(brainId: string, holdouts: string, development: string): NapStartOptions {
  const parse = (text: string, label: string): unknown => {
    try { return JSON.parse(text); }
    catch { throw new Error(`${label} must be valid JSON.`); }
  };
  const request = napStartRequest(brainId, {
    ...(holdouts.trim() ? { geometryHoldouts: parse(holdouts, "Final evaluation data") as NapStartOptions["geometryHoldouts"] } : {}),
    ...(development.trim() ? { napDevelopment: parse(development, "Nap practice checks") as NapStartOptions["napDevelopment"] } : {})
  });
  return {
    ...(request.geometryHoldouts !== undefined ? { geometryHoldouts: request.geometryHoldouts } : {}),
    ...(request.napDevelopment !== undefined ? { napDevelopment: request.napDevelopment } : {})
  };
}

export function napWaitsForCurrentWork(activity: ChatWorkspaceActivitySnapshot, loaded: boolean): boolean {
  return !loaded || activity.turnActive || activity.queuedMessages > 0 || activity.queuedJobs > 0
    || activity.runningJobs > 0 || (activity.postReplyWork ?? 0) > 0
    || activity.phase === "reply-complete-learning" || activity.phase === "action-result-learning";
}

export interface NapRunState {
  waiting: boolean;
  pending: boolean;
  error: string;
  run?: EvolutionRun;
}

export interface NapControls {
  state: NapRunState;
  request(options?: NapStartOptions): Promise<boolean>;
  setBusy(busy: boolean): void;
  cancelWait(): void;
}

/** Presentation-only owner. No timers, startup checks, automatic learning or promotion. */
export class NapRunController {
  private state: NapRunState = { waiting: false, pending: false, error: "" };
  private readonly listeners = new Set<() => void>();
  private waitingResult?: (accepted: boolean) => void;
  private waitingRequest?: EvolutionStartRequest;

  constructor(readonly brainId: string, private readonly api: Pick<OmniApi["evolution"], "start"> | undefined,
    private readonly notify: (message: string) => void, private busy = false) {}

  getSnapshot = (): NapRunState => this.state;
  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => { this.listeners.delete(listener); };
  };
  private update(value: Partial<NapRunState>): void {
    this.state = { ...this.state, ...value };
    for (const listener of this.listeners) listener();
  }

  request = async (options?: NapStartOptions): Promise<boolean> => {
    if (this.state.pending || this.state.waiting) return false;
    let request: EvolutionStartRequest;
    try { request = napStartRequest(this.brainId, options); }
    catch (failure) {
      const error = conciseUiMessage(failure, "Nap evaluation data is invalid.");
      this.update({ error }); this.notify(error); return false;
    }
    if (!this.api) {
      const error = "Nap requires the current desktop runtime.";
      this.update({ error }); this.notify(error); return false;
    }
    if (this.busy) {
      const result = new Promise<boolean>(resolve => { this.waitingResult = resolve; });
      this.waitingRequest = request;
      this.update({ waiting: true, error: "" });
      this.notify("Nap queued until this brain is ready. Current work and drafts are unchanged.");
      return result;
    }
    return this.start(request);
  };

  setBusy = (busy: boolean): void => {
    this.busy = busy;
    if (busy || !this.state.waiting || !this.waitingResult || !this.waitingRequest) return;
    const resolve = this.waitingResult;
    const request = this.waitingRequest;
    this.waitingResult = undefined;
    this.waitingRequest = undefined;
    this.update({ waiting: false });
    void this.start(request).then(resolve);
  };

  cancelWait = (notify = true): void => {
    if (!this.state.waiting || !this.waitingResult) return;
    const resolve = this.waitingResult;
    this.waitingResult = undefined;
    this.waitingRequest = undefined;
    this.update({ waiting: false });
    resolve(false);
    if (notify) this.notify("Nap wait cancelled; no Nap work was started.");
  };

  private start = async (request: EvolutionStartRequest): Promise<boolean> => {
    if (!this.api) return false;
    this.update({ pending: true, error: "" });
    try {
      const run = await this.api.start(request);
      if (run.brainId !== this.brainId || typeof run.id !== "string" || !run.id) {
        throw new Error("Nap was not confirmed for this brain. Check its improvement history before retrying.");
      }
      this.update({ pending: false, run });
      if (run.state === "failed") {
        const error = conciseUiMessage(run.error, "Nap could not finish. Its saved results remain in improvement history.");
        this.update({ error }); this.notify(error); return false;
      }
      this.notify(run.state === "promoted" ? "Nap passed evaluation and was promoted with rollback available."
        : run.state === "rejected" ? "Nap was rejected by evaluation; the previous brain remains in use."
          : run.state === "awaiting-review" ? "Nap is ready for review in Training & Evolution."
            : "Follow Nap in Training & Evolution.");
      return true;
    } catch (failure) {
      const error = conciseUiMessage(failure, "Nap could not start. Your draft and files stay here.");
      this.update({ pending: false, error }); this.notify(error); return false;
    }
  };
}
