import { contextBridge, ipcRenderer } from "electron";
import { DesktopChatStreamRouter } from "../../../src/preload/chatStreamRouter";
import { checkedChatOutputDesktopReceipt, type ChatOutputDesktopReceipt } from "../../../src/shared/chatOutputDesktop";
import type { ChatResult, ChatStreamEvent } from "../../../src/shared/types";

const channels = {
  acknowledge: "omni-fixture:desktop-output-acknowledge",
  stream: "omni-fixture:desktop-output-stream",
  terminal: "omni-fixture:desktop-output-terminal",
  terminalRequest: "omni-fixture:desktop-output-terminal-request",
  ready: "omni-fixture:desktop-output-ready",
  rendererFailure: "omni-fixture:desktop-output-renderer-failure"
} as const;

function committedInDom(receipt: Readonly<ChatOutputDesktopReceipt>): { committed: boolean; text: string } {
  const node = [...document.querySelectorAll<HTMLElement>("[data-desktop-sink]")]
    .find(value => value.dataset.desktopSink === receipt.sinkId);
  return { committed: Boolean(node?.isConnected), text: node?.textContent ?? "" };
}

async function acknowledgeOutputCopy(value: unknown): Promise<void> {
  const receipt = checkedChatOutputDesktopReceipt(value);
  const dom = committedInDom(receipt);
  await ipcRenderer.invoke(channels.acknowledge, { receipt, domCommitted: dom.committed, domText: dom.text,
    rendererNowMs: performance.now() });
}

function unwrapTerminal(value: unknown): ChatResult {
  const row = value as { format?: unknown; version?: unknown; result?: unknown; receipt?: unknown };
  if (!row || row.format !== "omni-desktop-chat-result" || row.version !== 1 || !row.result || typeof row.result !== "object") {
    throw new Error("Hidden native fixture received an invalid terminal desktop envelope.");
  }
  const receipt = checkedChatOutputDesktopReceipt(row.receipt);
  const result = row.result as ChatResult;
  if (result.brain?.id !== receipt.brainId) throw new Error("Terminal desktop copy changed its brain owner.");
  return { ...result, desktopOutputCopy: receipt };
}

const router = new DesktopChatStreamRouter(acknowledgeOutputCopy, error => {
  void ipcRenderer.invoke(channels.rendererFailure, error instanceof Error ? `${error.name}: ${error.message}` : String(error));
});
ipcRenderer.on(channels.stream, (_event, value: ChatStreamEvent) => router.receive(value));

contextBridge.exposeInMainWorld("desktopOutputFixture", {
  chat: { acknowledgeOutputCopy },
  onCommittedReply(listener: (event: ChatStreamEvent) => void): () => void {
    return router.subscribe(listener, { brainId: "brain", committedReplies: true });
  },
  onTerminalRequest(listener: () => void): () => void {
    const wrapped = () => listener();
    ipcRenderer.on(channels.terminalRequest, wrapped);
    return () => ipcRenderer.removeListener(channels.terminalRequest, wrapped);
  },
  terminal(): Promise<ChatResult> { return ipcRenderer.invoke(channels.terminal).then(unwrapTerminal); },
  ready(): Promise<void> { return ipcRenderer.invoke(channels.ready); },
  rendererFailure(error: unknown): Promise<void> {
    return ipcRenderer.invoke(channels.rendererFailure, error instanceof Error ? `${error.name}: ${error.message}` : String(error));
  }
});
