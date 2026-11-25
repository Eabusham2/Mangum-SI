import type { BuildResourceSelection } from "../../shared/types";
import type { StarterMaterial, StarterMaterialProgress, StarterMaterialsApi } from "../../shared/starterMaterials";
import { conciseUiMessage } from "./uiPresentation";

export type StarterMaterialTier = StarterMaterial["tiers"][number]["id"];
export interface StarterMaterialChoice { materialId: string; tier: StarterMaterialTier }
export interface StarterMaterialQueueState {
  busy: boolean;
  cancelling: boolean;
  completed: number;
  total: number;
  materialId?: string;
  progress?: StarterMaterialProgress;
  errors: Record<string, string>;
  notice: string;
}
export const EMPTY_STARTER_MATERIAL_QUEUE: StarterMaterialQueueState = {
  busy: false, cancelling: false, completed: 0, total: 0, errors: {}, notice: ""
};

interface QueueRun {
  cancelled: boolean;
  requestId?: string;
  choice?: StarterMaterialChoice;
}

/** Owns only source preparation. It cannot create, load or train a brain. */
export class StarterMaterialAttachmentQueue {
  private run: QueueRun | undefined;
  private disposed = false;
  private state: StarterMaterialQueueState = { ...EMPTY_STARTER_MATERIAL_QUEUE, errors: {} };
  private readonly unsubscribe: () => void;

  constructor(private readonly options: {
    api: StarterMaterialsApi;
    discardResource(selectionId: string): Promise<boolean>;
    onReady(selection: BuildResourceSelection): void;
    onState(state: StarterMaterialQueueState): void;
    requestId?: () => string;
  }) {
    this.unsubscribe = options.api.onProgress(event => {
      const run = this.run;
      if (!run || run.cancelled || this.disposed || event.requestId !== run.requestId ||
          event.materialId !== run.choice?.materialId || event.tier !== run.choice.tier) return;
      this.publish({ progress: event });
    });
  }

  private publish(patch: Partial<StarterMaterialQueueState>): void {
    this.state = { ...this.state, ...patch };
    if (!this.disposed) this.options.onState({ ...this.state, errors: { ...this.state.errors } });
  }

  private async discard(selection: BuildResourceSelection): Promise<void> {
    try { await this.options.discardResource(selection.id); }
    catch (error) {
      this.publish({ errors: { ...this.state.errors, cleanup: conciseUiMessage(error,
        "A cancelled source could not be detached. Review selected materials before learning.") } });
    }
  }

  async start(choices: readonly StarterMaterialChoice[]): Promise<void> {
    if (this.disposed || this.run || choices.length === 0) return;
    // One material is one selection: do not prepare duplicates or mix its size tiers.
    const unique = [...new Map(choices.map(choice => [choice.materialId, { ...choice }])).values()];
    const run: QueueRun = { cancelled: false };
    this.run = run;
    this.publish({ busy: true, cancelling: false, completed: 0, total: unique.length,
      materialId: undefined, progress: undefined, errors: {}, notice: "" });
    try {
      for (const choice of unique) {
        if (run.cancelled || this.disposed) break;
        run.choice = choice;
        run.requestId = (this.options.requestId ?? (() => globalThis.crypto.randomUUID()))();
        this.publish({ materialId: choice.materialId, progress: undefined });
        let selection: BuildResourceSelection | undefined;
        try {
          selection = await this.options.api.attach({ ...choice, requestId: run.requestId });
          if (run.cancelled || this.disposed || this.run !== run) {
            await this.discard(selection);
            break;
          }
          if (!selection.id || selection.starterMaterial?.id !== choice.materialId ||
              selection.starterMaterial.tier !== choice.tier) {
            throw new Error("The returned material does not match this selection. It was not added.");
          }
          this.options.onReady(selection);
          selection = undefined;
          this.publish({ completed: this.state.completed + 1 });
        } catch (error) {
          if (selection) await this.discard(selection);
          if (!run.cancelled && !this.disposed) {
            this.publish({ errors: { ...this.state.errors, [choice.materialId]: conciseUiMessage(error,
              "This material could not be prepared. Your other sources are unchanged.") } });
          }
        } finally { run.requestId = undefined; run.choice = undefined; }
      }
    } finally {
      if (this.run === run) this.run = undefined;
      this.publish({ busy: false, cancelling: false, materialId: undefined, progress: undefined,
        notice: run.cancelled
          ? `Preparation cancelled. ${this.state.completed ? "Materials already added are kept; you can remove them before learning." : "No materials were added."}`
          : this.state.completed
            ? `${this.state.completed} material${this.state.completed === 1 ? "" : "s"} ready to learn. Training has not started.`
            : "No materials were added. Retry or choose your own sources." });
    }
  }

  async cancel(): Promise<void> {
    const run = this.run;
    if (!run || run.cancelled || this.disposed) return;
    // Mark cancelled before IPC so a simultaneous successful response cannot attach.
    run.cancelled = true;
    this.publish({ cancelling: true, notice: "Cancelling material preparation…" });
    if (!run.requestId) return;
    try { await this.options.api.cancel(run.requestId); }
    catch (error) {
      if (this.run === run) this.publish({ errors: { ...this.state.errors, cancellation: conciseUiMessage(error,
        "Cancellation could not be confirmed. Waiting for preparation to stop; its result will not be added.") } });
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.unsubscribe();
    const run = this.run;
    if (!run) return;
    run.cancelled = true;
    if (run.requestId) void this.options.api.cancel(run.requestId).catch(() => undefined);
  }
}
