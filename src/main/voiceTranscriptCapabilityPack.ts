import { createHash } from "node:crypto";
import { automationCanonical } from "./automationFormat";
import type { DeclaredCapabilityPack } from "./learningCapabilityPack";
import { VOICE_TRANSCRIPT_ACTION, VOICE_TRANSCRIPT_DESCRIPTION, VOICE_TRANSCRIPT_TOOL,
  voiceTranscriptActionSchema } from "../shared/voiceTranscript";

/** Declared call-protocol lessons, not recordings or recognition-quality evidence. */
export function declaredVoiceTranscriptCapabilityPack(): DeclaredCapabilityPack {
  const examples = [
    [`${VOICE_TRANSCRIPT_DESCRIPTION} Example heard words: 'Please read the notes.'`, "Please read the notes."],
    ["In a native call you hear the user say 'Could we move it to Friday?' Before speaking, save their question, not your answer.", "Could we move it to Friday?"],
    ["In a native call you hear 'Sí, mañana, a las nueve.' Before replying aloud, save the words in the language spoken. Do not translate.", "Sí, mañana, a las nueve."],
    ["In a native call you hear 'Wait, no—that one.' Before speaking, write down that correction without expanding it or guessing the object.", "Wait, no—that one."]
  ] as const;
  const body = { format: "omni-declared-capability-pack", version: 1, id: "native-call-transcript-before-speech-1",
    sourceKind: "project-authored-declared-examples", executedHostActions: false, preferenceLabels: false, rewardModel: false,
    license: "PolyForm-Noncommercial-1.0.0-or-commercial-license", provenanceUrl: "https://github.com/Eabusham2/Omni-AGI",
    schemas: [{ id: VOICE_TRANSCRIPT_TOOL, actions: [VOICE_TRANSCRIPT_ACTION], grant: "auto",
      actionInputSchemas: { [VOICE_TRANSCRIPT_ACTION]: voiceTranscriptActionSchema } }],
    records: examples.map(([utterance, text]) => ({ utterance, kind: "tool", toolId: VOICE_TRANSCRIPT_TOOL,
      action: VOICE_TRANSCRIPT_ACTION, arguments: { text } })) };
  return { ...body, sha256: createHash("sha256").update(automationCanonical(body)).digest("hex") };
}
