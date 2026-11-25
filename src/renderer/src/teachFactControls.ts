import { validateShortFact, type TeachFactResult, type TeachingApi } from "../../shared/teaching";
import { conciseUiMessage } from "./uiPresentation";

export function teachCommand(value: string): { fact: string } | undefined {
  const command = value.trimStart();
  if (command.trim() === "/teach") return { fact: "" };
  if (command.startsWith("/teach") && /\s/u.test(command[6] ?? "")) return { fact: command.slice(6).replace(/^\s+/u, "") };
  return undefined;
}
export interface TeachFactState { open: boolean; text: string; pending: boolean; error: string; status: string }

/** UI-owned attempt identity; Main owns completed context+weight mutation.
 * Retry the same exact fact with its original UUID after an uncertain failure.
 */
export class TeachFactController {
  private state: TeachFactState = { open: false, text: "", pending: false, error: "", status: "" };
  private listeners = new Set<() => void>();
  private attempt?: { text: string; requestId: string };
  private command?: string;
  constructor(readonly brainId: string, private readonly api: TeachingApi | undefined,
    private readonly completed: (result: TeachFactResult, command?: string) => void,
    private readonly notify: (message: string) => void,
    private readonly newRequestId = (): string => globalThis.crypto.randomUUID()) {}
  getSnapshot = (): TeachFactState => this.state;
  subscribe = (listener: () => void): (() => void) => { this.listeners.add(listener); return () => { this.listeners.delete(listener); }; };
  private update(value: Partial<TeachFactState>): void {
    this.state = { ...this.state, ...value };
    for (const listener of this.listeners) listener();
  }
  openForm(text?: string, command?: string): void {
    if (this.state.pending) { this.update({ open: true }); return; }
    if (text !== undefined) this.setText(text);
    this.command = command;
    this.update({ open: true });
  }
  close = (): void => { this.update({ open: false }); };
  setText = (text: string): void => {
    if (this.state.pending) return;
    if (text === this.state.text) return;
    if (this.attempt?.text !== text) this.attempt = undefined;
    this.update({ text, error: "", status: "" });
  };
  submit = async (waitingForCurrentWork = false): Promise<void> => {
    if (this.state.pending) { this.update({ open: true }); this.notify("A fact is already being taught. Your other draft is unchanged."); return; }
    this.update({ open: true, error: "", status: "" });
    let text: string;
    try { text = validateShortFact(this.state.text); }
    catch (error) { this.update({ error: conciseUiMessage(error, "Use Learn for material that is too large for Teach.") }); return; }
    if (!this.api) { this.update({ error: "Teach requires the current desktop runtime." }); return; }
    let attempt: { text: string; requestId: string };
    try {
      this.attempt ??= { text, requestId: this.newRequestId() };
      attempt = this.attempt;
    } catch { this.update({ error: "A teaching request could not be prepared. Keep the fact here and retry." }); return; }
    const command = this.command;
    this.update({ pending: true, status: waitingForCurrentWork ? "Teaching after current work…" : "Teaching fact…" });
    let result: TeachFactResult;
    try {
      result = await this.api.teach({ brainId: this.brainId, text: attempt.text, requestId: attempt.requestId });
      if (result.brain.id !== this.brainId || result.receipt.brainId !== this.brainId || result.receipt.requestId !== attempt.requestId
        || result.receipt.format !== "omni-teach-fact-receipt" || result.receipt.version !== 1 || result.receipt.committed !== true)
        throw new Error("Teaching completion was not confirmed for this exact fact. Keep it here and retry.");
    } catch (error) {
      this.update({ open: true, pending: false, status: "", error: conciseUiMessage(error, "The fact could not be taught. Keep it here and retry, or use Learn.") });
      return;
    }
    this.attempt = undefined;
    this.update({ open: false, text: "", pending: false, error: "", status: "Fact taught." });
    try { this.completed(result, command); }
    catch { this.notify("The fact was taught, but its display could not refresh. Reopen this brain to refresh the view."); return; }
    this.notify("Fact taught to this brain’s context and learned state.");
  };
}
