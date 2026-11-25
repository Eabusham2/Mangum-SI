/** Prompt-free job presentation. None of these events creates a human turn. */
export interface IdleSpeechPresentation {
  sequence: number;
  utf8Bytes: number;
  outputTokens: number;
  sha256: string;
}

interface IdleSpeechStreamBase {
  id: string;
  brainId: string;
  /** Existing stream carrier, equal to jobId; not an accepted human turn. */
  turnId: string;
  jobId: string;
  traceId: string;
  requestId: string;
  sequence: number;
  createdAt: string;
  promptFree: true;
}

export type IdleSpeechStreamEvent = IdleSpeechStreamBase & (
  | { type: "idle-speech-start"; presentation: IdleSpeechPresentation }
  | { type: "idle-speech-prefix"; utf8Offset: number; delta: string; publishedUtf8Bytes: number; prefixSha256: string; complete: boolean }
  | { type: "idle-speech-token"; utf8Offset: number; delta: string; outputTokens: number }
  | { type: "idle-speech-state"; state: "complete" | "steered" | "paused" | "failed"; durable?: boolean }
);
