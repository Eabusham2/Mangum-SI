import { utf8InputTokenCount } from "../../shared/chatInput";

const compact = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 });

export function compactMessageTokens(count: number): string {
  if (!Number.isSafeInteger(count) || count < 0) throw new Error("A message token count must be an exact nonnegative integer.");
  return count < 1000 ? String(count) : compact.format(count);
}

/** Current native ByteTokenizer text tokens, without speaker/BOS/EOS framing,
 * attachments, hidden cognition or separate tool payloads. No word estimate. */
export function messageTokenPresentation(content: string) {
  return countedMessageTokenPresentation(utf8InputTokenCount(content));
}

export function countedMessageTokenPresentation(count: number) {
  const noun = count === 1 ? "token" : "tokens";
  return { count, label: `${compactMessageTokens(count)} ${noun}`,
    exactLabel: `Message text: ${count.toLocaleString("en")} ${noun}` };
}

export interface StreamedReplyText {
  readonly text: string;
  readonly tokenCount: number;
  readonly lastUnit: number;
}

export const EMPTY_STREAMED_REPLY: StreamedReplyText = { text: "", tokenCount: 0, lastUnit: -1 };

/** A resumed reply supplies the already-displayed prefix once. */
export function startStreamedReply(text: string): StreamedReplyText {
  return appendStreamedReply(EMPTY_STREAMED_REPLY, text);
}

export function appendStreamedReply(previous: StreamedReplyText, delta: string): StreamedReplyText {
  if (!delta) return previous;
  const first = delta.charCodeAt(0);
  // Isolated surrogates each counted as a 3-byte replacement. A newly
  // joined pair is one 4-byte scalar, so the combined count is two less.
  const joinedPair = previous.lastUnit >= 0xd800 && previous.lastUnit <= 0xdbff && first >= 0xdc00 && first <= 0xdfff;
  return { text: previous.text + delta, tokenCount: previous.tokenCount + utf8InputTokenCount(delta) - (joinedPair ? 2 : 0),
    lastUnit: delta.charCodeAt(delta.length - 1) };
}
