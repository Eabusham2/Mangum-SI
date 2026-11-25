import type {
  LiveVoiceRecognitionAdapter,
  LiveVoiceRecognitionError,
  LiveVoiceRecognitionHandlers,
  LiveVoiceRecognitionSession
} from "../../shared/liveVoice";

export type DictationMode = "draft" | "send";

export interface DictationState {
  phase: "idle" | "listening" | "stopping";
  mode?: DictationMode;
  starting: boolean;
  finalText: string;
  interimText: string;
  transcript: string;
  error?: string;
}

export interface DictationControllerOptions {
  recognition: LiveVoiceRecognitionAdapter;
  onUpdate(state: Readonly<DictationState>): void;
  /** Only recognition's normal onEnd delivers text; never timeout or cancel. */
  onComplete(text: string, mode: DictationMode): void;
  finalizationTimeoutMs?: number;
}

interface DictationRun {
  mode: DictationMode;
  session?: LiveVoiceRecognitionSession;
  finalParts: string[];
  interim: string;
  stopping: boolean;
  stopIssued: boolean;
  timeout?: ReturnType<typeof setTimeout>;
}

function cleanText(value: string): string {
  return value.replace(/\s+/g, " ").trim();
}

function recognitionError(error: LiveVoiceRecognitionError): string {
  switch (error.code.toLowerCase()) {
    case "not-allowed":
    case "notallowederror":
    case "securityerror":
      return "Microphone permission was not granted.";
    case "service-not-allowed":
      return "The platform speech recognition service is unavailable.";
    case "audio-capture":
    case "notfounderror":
    case "devicesnotfounderror":
      return "No available microphone was found.";
    case "network":
      return "Speech recognition could not connect. Try again.";
    case "no-speech":
      return "No speech was detected. Try again.";
    case "aborted":
      return "Dictation stopped before recognition finished.";
    default:
      return "Speech recognition failed. Try again.";
  }
}

/**
 * Explicit, one-session STT. It neither restarts recognition nor talks to a
 * brain. Newly finalized adapter chunks are appended once; interim hypotheses
 * replace one another. On normal end, interim is a fallback only when there
 * were no final chunks, avoiding duplicated or stale hypotheses after a final.
 */
export class DictationController {
  private run?: DictationRun;
  private disposed = false;
  private readonly timeoutMs: number;
  private state: DictationState = {
    phase: "idle", starting: false, finalText: "", interimText: "", transcript: ""
  };

  constructor(private readonly options: DictationControllerOptions) {
    const timeout = options.finalizationTimeoutMs ?? 2_000;
    if (!Number.isFinite(timeout) || timeout <= 0) throw new Error("Dictation finalization timeout must be positive.");
    this.timeoutMs = timeout;
  }

  snapshot(): Readonly<DictationState> {
    return { ...this.state };
  }

  /** Invoke directly from the microphone/shortcut gesture. */
  start(mode: DictationMode = "draft"): void {
    if (this.disposed || this.run) return;
    if (!this.options.recognition.available) {
      this.state = { ...this.state, error: "Speech recognition is unavailable in this app build." };
      this.publish();
      return;
    }
    const run: DictationRun = { mode, finalParts: [], interim: "", stopping: false, stopIssued: false };
    this.run = run;
    this.state = {
      phase: "listening", mode, starting: true, finalText: "", interimText: "", transcript: ""
    };
    this.publish();
    // A consumer may cancel while handling the state update.
    if (!this.current(run)) return;
    const handlers: LiveVoiceRecognitionHandlers = {
      onSpeechStart: () => {},
      onInterim: transcript => {
        if (!this.current(run)) return;
        run.interim = cleanText(transcript);
        this.updateTranscript(run);
      },
      onFinal: result => {
        if (!this.current(run)) return;
        const transcript = cleanText(result.transcript);
        if (transcript) {
          run.finalParts.push(transcript);
          run.interim = "";
        }
        this.updateTranscript(run);
      },
      onError: error => this.fail(run, recognitionError(error)),
      onEnd: () => this.complete(run)
    };
    try {
      // Do not defer start: browser microphone permission needs the gesture.
      const session = this.options.recognition.start(handlers);
      if ("then" in session) {
        void Promise.resolve(session).then(
          value => this.attach(run, value),
          error => this.fail(run, recognitionError({ code: error instanceof Error ? error.name : "start-failed" }))
        );
      } else this.attach(run, session);
    } catch (error) {
      this.fail(run, recognitionError({ code: error instanceof Error ? error.name : "start-failed" }));
    }
  }

  stop(): void {
    const run = this.run;
    if (!run || run.stopping || this.disposed) return;
    run.stopping = true;
    this.state = { ...this.state, phase: "stopping" };
    run.timeout = setTimeout(() => {
      this.fail(run, "Dictation did not finish in time. Captured text is still available.");
    }, this.timeoutMs);
    this.publish();
    if (this.current(run)) this.stopSession(run);
  }

  /** Keep captured text available, but never complete/send a cancelled run. */
  cancel(): void {
    const run = this.run;
    if (!run || this.disposed) return;
    this.retire(run);
    this.state = { ...this.state, phase: "idle", starting: false, mode: undefined, error: undefined };
    this.abort(run.session);
    this.publish();
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    const run = this.run;
    if (run) {
      this.retire(run);
      this.abort(run.session);
    }
  }

  private current(run: DictationRun): boolean {
    return !this.disposed && this.run === run;
  }

  private attach(run: DictationRun, session: LiveVoiceRecognitionSession): void {
    if (!this.current(run)) {
      this.abort(session);
      return;
    }
    run.session = session;
    this.state = { ...this.state, starting: false };
    this.publish();
    if (this.current(run) && run.stopping) this.stopSession(run);
  }

  private stopSession(run: DictationRun): void {
    if (!run.session || run.stopIssued) return;
    run.stopIssued = true;
    try { run.session.stop(); }
    catch { this.fail(run, "Dictation could not finish. Captured text is still available."); }
  }

  private updateTranscript(run: DictationRun): void {
    const finalText = run.finalParts.join(" ");
    this.state = { ...this.state, finalText, interimText: run.interim, transcript: [finalText, run.interim].filter(Boolean).join(" ") };
    this.publish();
  }

  private complete(run: DictationRun): void {
    if (!this.current(run)) return;
    const text = run.finalParts.length ? run.finalParts.join(" ") : run.interim;
    this.retire(run);
    this.state = { ...this.state, phase: "idle", mode: undefined, starting: false, transcript: text, error: undefined };
    this.publish();
    if (!this.disposed) this.options.onComplete(text, run.mode);
  }

  private fail(run: DictationRun, error: string): void {
    if (!this.current(run)) return;
    this.retire(run);
    this.state = { ...this.state, phase: "idle", mode: undefined, starting: false, error };
    // Retire before abort; some adapters synchronously emit onEnd on abort.
    this.abort(run.session);
    this.publish();
  }

  private retire(run: DictationRun): void {
    if (run.timeout !== undefined) clearTimeout(run.timeout);
    if (this.run === run) this.run = undefined;
  }

  private abort(session?: LiveVoiceRecognitionSession): void {
    try { session?.abort(); } catch { /* Already-ended recognition needs no recovery. */ }
  }

  private publish(): void {
    if (!this.disposed) this.options.onUpdate(this.snapshot());
  }
}
