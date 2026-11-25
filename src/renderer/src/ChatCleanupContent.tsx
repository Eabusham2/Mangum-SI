import { Fragment } from "react";
import type { ChatCleanupPresentation } from "./chatCleanupPresentation";

export function ChatCleanupContent({ presentation }: { presentation: ChatCleanupPresentation }) {
  if (presentation.invalid) return <span role="alert">Cleaned content is unavailable.</span>;
  return <>{presentation.parts.map((part, index) => part.kind === "text"
    ? <Fragment key={`text-${index}`}>{part.text}</Fragment>
    : <span className="chat-cleanup-marker" key={part.id}>
        <span>{part.placeholder}</span>{" "}<small>{part.removedTokens.toLocaleString()} tokens removed</small>
      </span>)}</>;
}

/** Host metadata, not a fabricated human or brain utterance. */
export function ChatCleanupNote({ presentation }: { presentation: ChatCleanupPresentation }) {
  return <article className="chat-cleanup-note" role="note" aria-label="Chat cleaned by user request">
    <ChatCleanupContent presentation={presentation} />
  </article>;
}
