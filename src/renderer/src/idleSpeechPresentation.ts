import type { IdleSpeechStreamEvent } from "../../shared/idleSpeechStream";

export interface IdleSpeechView {
  jobId: string;
  traceId: string;
  requestId: string;
  sequence: number;
  utf8Bytes: number;
  outputTokens: number;
  content: string;
  state: "speaking" | "restoring" | "complete" | "steered" | "paused" | "failed";
  durable?: boolean;
  reconstruction?: { content: string; utf8Bytes: number; expectedBytes: number };
}

const bytes = (value: string): number => new TextEncoder().encode(value).length;

/** Reconstruction replaces the same job's view; it is not new token output. */
export function applyIdleSpeechEvent(current: Record<string, IdleSpeechView>, event: IdleSpeechStreamEvent): Record<string, IdleSpeechView> {
  const old = current[event.jobId];
  if (event.type === "idle-speech-start") {
    if (old && old.traceId !== event.traceId) return current;
    const restoring = event.presentation.utf8Bytes > 0;
    return { ...current, [event.jobId]: { jobId: event.jobId, traceId: event.traceId, requestId: event.requestId,
      sequence: event.presentation.sequence, utf8Bytes: event.presentation.utf8Bytes,
      outputTokens: event.presentation.outputTokens, content: old?.content ?? "", state: restoring ? "restoring" : "speaking",
      ...(restoring ? { reconstruction: { content: "", utf8Bytes: 0, expectedBytes: event.presentation.utf8Bytes } } : {}) } };
  }
  if (!old || old.traceId !== event.traceId || old.requestId !== event.requestId) return current;
  if (event.type === "idle-speech-prefix") {
    const prefix = old.reconstruction;
    if (!prefix || event.sequence !== old.sequence || event.utf8Offset !== prefix.utf8Bytes ||
        event.publishedUtf8Bytes !== prefix.expectedBytes || event.complete && event.delta !== "") return current;
    const content = prefix.content + event.delta, size = prefix.utf8Bytes + bytes(event.delta);
    if (size > prefix.expectedBytes || event.complete && size !== prefix.expectedBytes) return current;
    if (!event.complete) return { ...current, [event.jobId]: { ...old, reconstruction: { ...prefix, content, utf8Bytes: size } } };
    const { reconstruction: _hydrated, ...rest } = old;
    return { ...current, [event.jobId]: { ...rest, content, state: "speaking" } };
  }
  if (event.type === "idle-speech-token") {
    if (old.reconstruction || event.sequence !== old.sequence + 1 || event.utf8Offset !== old.utf8Bytes ||
        event.outputTokens <= old.outputTokens) return current;
    return { ...current, [event.jobId]: { ...old, content: old.content + event.delta, state: "speaking",
      sequence: event.sequence, utf8Bytes: old.utf8Bytes + bytes(event.delta), outputTokens: event.outputTokens } };
  }
  if ((event.state === "complete" || event.state === "steered") && old.utf8Bytes === 0 && !old.content && !old.reconstruction) {
    const next = { ...current }; delete next[event.jobId]; return next;
  }
  return { ...current, [event.jobId]: { ...old, state: event.state, ...(event.durable === undefined ? {} : { durable: event.durable }) } };
}

export function retireCommittedIdleSpeech(current: Record<string, IdleSpeechView>, messageIds: ReadonlySet<string>): Record<string, IdleSpeechView> {
  const retained = Object.entries(current).filter(([jobId]) => !messageIds.has(jobId));
  return retained.length === Object.keys(current).length ? current : Object.fromEntries(retained);
}
