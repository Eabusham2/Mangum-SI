import type { UserQuestionRecord, UserQuestionsApi } from "../../shared/userQuestions";

export function nativeUnlearningConsentAnswer(text: string): "yes" | "no" | undefined {
  const answer = text.trim().toLowerCase();
  return answer === "yes" || answer === "no" ? answer : undefined;
}

export function pendingNativeUnlearningConsent(record: UserQuestionRecord, brainId: string): boolean {
  return record.format === "omni-user-question" && record.version === 1 && record.brainId === brainId &&
    record.status === "pending" && !record.suspended && record.explicitResponseRequired === true &&
    record.deliveryPolicy === "native-unlearning-consent" && record.source?.kind === "host" &&
    record.prompt === "Clean chat too?" && record.mode === "single" && !record.allowOther &&
    record.minSelections === 1 && record.maxSelections === 1 && record.options.length === 2 &&
    record.options.some(option => option.id === "yes") && record.options.some(option => option.id === "no");
}

/** Only a fresh exact composer control answer, never queued text, Steer,
 * attachments, a timeout/default, or an ordinary neural chat submission. */
export async function respondToNativeUnlearningConsent(input: {
  brainId: string; text: string; freshDirectSend: boolean; hasAttachments: boolean; attachmentBusy: boolean;
  api?: Pick<UserQuestionsApi, "list" | "respond">; current(): boolean;
}): Promise<boolean> {
  const answer = nativeUnlearningConsentAnswer(input.text);
  if (!answer || !input.freshDirectSend || input.hasAttachments || input.attachmentBusy || !input.api || !input.current()) return false;
  const records = await input.api.list(input.brainId, { status: "pending" });
  if (!input.current()) return true; // Retired send never falls through to another brain's chat.
  if (records.some(record => record.brainId !== input.brainId)) throw new Error("Cleanup questions belong to another instance.");
  const pending = records.filter(record => pendingNativeUnlearningConsent(record, input.brainId));
  if (!pending.length) return false;
  if (pending.length !== 1) throw new Error("Choose the exact cleanup question in Questions before replying.");
  const question = pending[0]!;
  const result = await input.api.respond({ brainId: input.brainId, questionId: question.id, response: { optionIds: [answer] } });
  if (result.brainId !== input.brainId || result.id !== question.id || result.status !== "answered" ||
      result.requestSha256 !== question.requestSha256 || result.explicitResponseRequired !== true || result.deliveryPolicy !== "native-unlearning-consent" ||
      result.resolution?.source !== "user" || result.resolution.response?.optionIds?.length !== 1 ||
      result.resolution.response.optionIds[0] !== answer)
    throw new Error("The cleanup answer was not confirmed for the exact question. Your draft is retained.");
  return true;
}
