export const SIDE_CHAT_TOOL = "studio.side-chat";
export interface SideChatTurn { id: string; input: string; output: string; at: string }
export interface SideChatRetainedTurn { id: string; tokens: number[] }
export type SideChatDecision = "close" | "merge";
export type SideChatDock = "left" | "right" | "bottom";
export type SideChatWindowDragPhase = "start" | "move" | "end" | "cancel";
export type SideChatWindowDrag = { id: string; parentId: string } &
  ({ x: number; y: number; dropId?: string } | { x?: never; y?: never; dropId?: never });
export interface SideChatSnapshot {
  id: string; parentId: string; title: string; createdAt: string; draft: string;
  turns: SideChatTurn[]; retainedTurnIds: string[];
  state: "open" | "sending" | "closing" | "merging" | "closed";
  detached: boolean; dock?: SideChatDock; mergePending?: true; mergeUnconfirmed?: true; error?: string;
}
export interface SideChatApi {
  open(parentId: string, firstQuestion?: string): Promise<SideChatSnapshot>;
  get(id: string): Promise<SideChatSnapshot>;
  current(parentId: string): Promise<SideChatSnapshot | undefined>;
  send(id: string, text: string): Promise<SideChatSnapshot>;
  finish(id: string, decision: SideChatDecision): Promise<void>;
  detach(id: string, draft?: string): Promise<void>;
  dockBack(id: string, draft?: string): Promise<void>;
  dragWindow(id: string, phase: SideChatWindowDragPhase, draft?: string): Promise<void>;
  dropWindow(id: string, dropId: string, dock: SideChatDock): Promise<void>;
  onWindowDrag(listener: (event: SideChatWindowDrag) => void): () => void;
  onChange(listener: (snapshot: SideChatSnapshot) => void): () => void;
  onCloseRequest(listener: (id: string) => void): () => void;
}
export const isSideChatForkId = (id: string): boolean =>
  /^sidechat-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/.test(id);

export function sideChatCommand(text: string): { question: string } | undefined {
  const match = /^\/(?:ask|side)(?:\s+([\s\S]*))?$/.exec(text.trim());
  return match ? { question: (match[1] ?? "").trim() } : undefined;
}
