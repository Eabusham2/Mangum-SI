import type { UserProfileApi } from "../../shared/userProfile";
import type { RuntimeJob } from "../../shared/types";
import { conciseUiMessage } from "./uiPresentation";

export function isPersonalizationCommand(text: string): boolean {
  const command = text.trim();
  return command === "/personalize" || command === "/repersonalize";
}
export interface BrainPersonalizationState {
  offer: boolean;
  queued: boolean;
  pending: boolean;
  error?: string;
  activeJobId?: string;
}
type PersonalizationApi = Pick<UserProfileApi, "checkPersonalization" | "personalize">;

/** Transient presentation only. Main owns the durable once-per-profile offer.
 * Opening checks never learn, and explicit learning never enters chat/steer.
 */
export class BrainPersonalizationController {
  private state: BrainPersonalizationState = { offer: false, queued: false, pending: false };
  private listeners = new Set<() => void>();
  private opened = false;
  private busy = false;
  private checkPending?: Promise<void>;
  private intentVersion = 0;
  private terminalJobs = new Map<string, RuntimeJob["state"]>();
  constructor(readonly brainId: string, private readonly api: PersonalizationApi | undefined,
    private readonly notify: (message: string) => void) {}
  getSnapshot = (): BrainPersonalizationState => this.state;
  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => { this.listeners.delete(listener); };
  };
  private update(change: Partial<BrainPersonalizationState>): void {
    this.state = { ...this.state, ...change };
    for (const listener of this.listeners) listener();
  }
  setOpen(opened: boolean): void {
    if (!opened) { this.opened = false; return; }
    if (this.opened) return;
    this.opened = true;
    // The controller and its in-flight result survive StrictMode subscriber
    // cleanup/re-attachment, so a consumed true offer cannot be discarded.
    if (this.checkPending || !this.api?.checkPersonalization) return;
    const intentVersion = this.intentVersion;
    this.checkPending = Promise.resolve().then(() => this.api!.checkPersonalization!(this.brainId)).then(status => {
      if (intentVersion !== this.intentVersion || this.state.pending || this.state.activeJobId || this.state.queued) return;
      if (!status.hasFacts) this.update({ offer: false });
      else if (status.shouldPrompt) this.update({ offer: true, error: undefined });
    }).catch(error => {
      if (this.opened) this.notify(conciseUiMessage(error, "Personal facts could not be checked."));
    }).finally(() => { this.checkPending = undefined; });
  }
  setBusy(busy: boolean): void {
    this.busy = busy;
    if (!busy && this.state.queued && !this.state.pending && !this.state.activeJobId) void this.start();
  }
  later = (): void => { this.intentVersion += 1; this.update({ offer: false, queued: false, error: undefined }); };
  request = (): void => {
    if (!this.api?.personalize) {
      this.update({ offer: true, error: "Profile learning requires the current desktop runtime." });
      this.notify("Profile learning requires the current desktop runtime.");
      return;
    }
    if (this.state.pending || this.state.activeJobId) { this.notify("Personal facts are already being learned."); return; }
    if (this.state.queued) { this.notify("Personalization is already queued after this conversation."); return; }
    this.intentVersion += 1;
    if (this.busy) {
      this.update({ offer: false, queued: true, error: undefined });
      this.notify("Personalization queued after this reply and its queued messages. Your draft and files stay here.");
      return;
    }
    void this.start();
  };
  observeJob(job: Pick<RuntimeJob, "id" | "brainId" | "state">): void {
    if (job.brainId !== this.brainId || !["complete", "failed", "cancelled"].includes(job.state)) return;
    this.terminalJobs.set(job.id, job.state);
    if (this.terminalJobs.size > 128) this.terminalJobs.delete(this.terminalJobs.keys().next().value!);
    if (this.state.activeJobId === job.id) this.update({ activeJobId: undefined,
      ...(job.state === "complete" ? {} : { offer: true, error: "Personal-facts learning did not finish. You can retry when this brain is available." }) });
  }
  private async start(): Promise<void> {
    if (!this.api?.personalize || this.state.pending || this.state.activeJobId) return;
    this.update({ offer: false, queued: false, pending: true, error: undefined });
    try {
      const result = await this.api.personalize(this.brainId);
      const terminal = result.jobId ? this.terminalJobs.get(result.jobId) : undefined;
      if (terminal === "failed" || terminal === "cancelled") {
        const error = "Personal-facts learning did not finish. You can retry when this brain is available.";
        this.update({ pending: false, activeJobId: undefined, offer: true, error });
        this.notify(error);
        return;
      }
      this.update({ pending: false, activeJobId: result.state === "started" && result.jobId && !this.terminalJobs.has(result.jobId) ? result.jobId : undefined });
      this.notify(result.state === "empty" ? "No saved About you details or files to learn." : "Personalization learning started. Follow its training progress here.");
    } catch (error) {
      const message = conciseUiMessage(error, "Personal facts could not be learned. Try again when this brain is available.");
      this.update({ offer: true, queued: false, pending: false, error: message });
      this.notify(message);
    }
  }
}
