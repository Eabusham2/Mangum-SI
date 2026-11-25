import { useMemo } from "react";
import { countedMessageTokenPresentation, messageTokenPresentation } from "./messageTokens";

/** Reuse counts on unrelated chat updates without encoding a second text copy. */
export function MessageTokenCount({ content, count }: { content: string; count?: never } | { count: number; content?: never }) {
  const presentation = useMemo(() => count === undefined
    ? messageTokenPresentation(content ?? "") : countedMessageTokenPresentation(count), [content, count]);
  return <span className="message__token-count" data-message-tokens={presentation.count}
    aria-label={presentation.exactLabel} title={presentation.exactLabel}>{presentation.label}</span>;
}
