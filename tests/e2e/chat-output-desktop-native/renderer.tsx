import { useCallback, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import type { ChatOutputDesktopReceipt } from "../../../src/shared/chatOutputDesktop";
import type { ChatResult, ChatStreamEvent } from "../../../src/shared/types";
import { useDesktopChatCopyAdoption } from "../../../src/renderer/src/useDesktopChatCopyAdoption";

interface FixtureApi {
  chat: { acknowledgeOutputCopy(receipt: ChatOutputDesktopReceipt): Promise<void> };
  onCommittedReply(listener: (event: ChatStreamEvent) => void): () => void;
  onTerminalRequest(listener: () => void): () => void;
  terminal(): Promise<ChatResult>;
  ready(): Promise<void>;
  rendererFailure(error: unknown): Promise<void>;
}

declare global { interface Window { desktopOutputFixture: FixtureApi } }

interface VisibleCopy { receipt: ChatOutputDesktopReceipt; kind: "early" | "terminal"; text: string }

function NativeDesktopOutputFixture() {
  const api = window.desktopOutputFixture;
  const adopt = useDesktopChatCopyAdoption(api.chat);
  const [copies, setCopies] = useState<VisibleCopy[]>([]);
  const present = useCallback((copy: VisibleCopy) => {
    setCopies(current => current.some(value => value.receipt.sinkId === copy.receipt.sinkId) ? current : [...current, copy]);
    adopt({ desktopOutputCopy: copy.receipt });
  }, [adopt]);

  useEffect(() => {
    let current = true;
    const removeStream = api.onCommittedReply(event => {
      if (event.type !== "chat-reply-committed" || !event.desktopOutputCopy) return;
      present({ receipt: event.desktopOutputCopy, kind: "early", text: event.brainMessage.content });
    });
    const removeTerminal = api.onTerminalRequest(() => {
      void api.terminal().then(result => {
        if (!current || !result.desktopOutputCopy) return;
        present({ receipt: result.desktopOutputCopy, kind: "terminal", text: result.brainMessage.content });
      }).catch(error => api.rendererFailure(error));
    });
    void api.ready().catch(error => api.rendererFailure(error));
    return () => { current = false; removeTerminal(); removeStream(); };
  }, [api, present]);

  return <main aria-label="Hidden native desktop output fixture">
    {copies.map(copy => <article key={copy.receipt.sinkId} data-desktop-sink={copy.receipt.sinkId}
      data-copy-kind={copy.kind}>
      <h1>{copy.kind === "early" ? "Committed stream copy" : "Terminal result copy"}</h1>
      <p>{copy.text}</p>
    </article>)}
  </main>;
}

const root = document.getElementById("root");
if (!root) throw new Error("Hidden native desktop output fixture has no root.");
createRoot(root).render(<NativeDesktopOutputFixture />);
