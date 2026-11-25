import type { ActionEvent } from "./types";

export const VOICE_TRANSCRIPT_TOOL = "studio.voice-transcript";
export const VOICE_TRANSCRIPT_ACTION = "save";
export const VOICE_TRANSCRIPT_DESCRIPTION = "Only during a native raw-audio call: before replying aloud, write down the caller's current utterance as heard and save it here. Do not answer, summarize, translate or fill in unheard words in the transcript.";
const maxText = 16_384;
export const voiceTranscriptActionSchema = { type: "object", description: VOICE_TRANSCRIPT_DESCRIPTION, additionalProperties: false,
  properties: { text: { type: "string", minLength: 1, maxLength: maxText, description: "The words heard in the current raw microphone clip." } },
  required: ["text"] };

export interface VoiceTranscriptSource {
  brainId: string;
  turnId: string;
  utteranceId: string;
  inputSha256: string;
}
export interface VoiceTranscriptReceipt extends VoiceTranscriptSource {
  format: "omni-voice-transcript";
  version: 1;
  text: string;
}

export function checkedVoiceTranscriptText(text: unknown): string | undefined {
  return typeof text === "string" && text.length <= maxText && !!text.trim() &&
    !/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]|[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/u.test(text) ? text : undefined;
}

export function voiceTranscriptFromAction(event: ActionEvent, expected?: VoiceTranscriptSource): VoiceTranscriptReceipt | undefined {
  if (event.state !== "complete" || event.cancellationRequested || !event.neuralActionId ||
    event.action.source !== "brain" || event.action.kind !== "tool" || event.action.toolId !== VOICE_TRANSCRIPT_TOOL ||
    event.action.action !== VOICE_TRANSCRIPT_ACTION || event.execution?.state !== "complete" ||
    event.execution.toolId !== VOICE_TRANSCRIPT_TOOL || event.execution.action !== VOICE_TRANSCRIPT_ACTION) return undefined;
  const receipt = event.execution.output as Partial<VoiceTranscriptReceipt> | undefined;
  if (!receipt || receipt.format !== "omni-voice-transcript" || receipt.version !== 1 ||
    !event.brainId || !event.chatTurnId || receipt.brainId !== event.brainId || receipt.turnId !== event.chatTurnId ||
    typeof receipt.utteranceId !== "string" || !receipt.utteranceId || typeof receipt.inputSha256 !== "string" ||
    !/^[a-f0-9]{64}$/.test(receipt.inputSha256) || !checkedVoiceTranscriptText(receipt.text) ||
    receipt.text !== event.action.arguments.text) return undefined;
  if (expected && (receipt.brainId !== expected.brainId || receipt.turnId !== expected.turnId ||
    receipt.utteranceId !== expected.utteranceId || receipt.inputSha256 !== expected.inputSha256)) return undefined;
  return receipt as VoiceTranscriptReceipt;
}
