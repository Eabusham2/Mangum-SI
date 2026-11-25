import type { CognitionProgress } from "../../shared/cognition";
import type { ReplyPiece } from "./chatReplyProjection";

type EpisodeProgress = CognitionProgress & { phase: "best-work"; episodeId: string };
const MAX_SESSION_EPISODES = 32; // Bounded view-only history; drafts are not saved to chat.

export interface ChatBestWorkEpisode {
  turnId: string;
  offset: number;
  sequence: number;
  progress: EpisodeProgress;
}

export function isBestWorkEpisode(progress: CognitionProgress): progress is EpisodeProgress {
  return progress.phase === "best-work" && progress.episodeId !== undefined;
}

export function updateChatBestWorkEpisodes(current: ChatBestWorkEpisode[], turnId: string,
  offset: number, sequence: number, progress: EpisodeProgress): ChatBestWorkEpisode[] {
  const index = current.findIndex(row => row.turnId === turnId && row.progress.episodeId === progress.episodeId);
  if (index < 0) return [...current, { turnId, offset, sequence, progress }].slice(-MAX_SESSION_EPISODES);
  const prior = current[index]!;
  // The resume stream can continue an interrupted episode. Other terminal
  // episodes are closed even if a stale active event arrives after selection.
  const resumed = !prior.progress.active && progress.active;
  if (resumed && !["interrupted", "suspended", "resource-pressure"].includes(prior.progress.stopReason ?? "")) return current;
  const next = { ...prior.progress, ...progress };
  if (resumed) delete next.stopReason;
  return current.map((row, position) => position === index ? { ...row, progress: next } : row);
}

export function retireChatBestWorkEpisodes(current: ChatBestWorkEpisode[], turnId: string): ChatBestWorkEpisode[] {
  if (!current.some(row => row.turnId === turnId && row.progress.active)) return current;
  return current.map(row => row.turnId === turnId && row.progress.active
    ? { ...row, progress: { ...row.progress, active: false, stopReason: "interrupted" } } : row);
}

export type BestWorkReplyPiece = ReplyPiece | { kind: "best-work"; episode: ChatBestWorkEpisode };

/** The private search is a presentation marker, never part of the public text or receipts. */
export function insertBestWorkReplyPieces(content: string, pieces: ReplyPiece[],
  episodes: readonly ChatBestWorkEpisode[], actionSequences?: ReadonlyMap<string, number>): BestWorkReplyPiece[] {
  if (episodes.length === 0) return pieces;
  const ordered = episodes.map(episode => {
    let offset = Math.max(0, Math.min(episode.offset, content.length));
    const before = content.charCodeAt(offset - 1), after = content.charCodeAt(offset);
    if (before >= 0xd800 && before <= 0xdbff && after >= 0xdc00 && after <= 0xdfff) offset--;
    return { offset, episode };
  }).sort((a, b) => a.offset - b.offset || a.episode.sequence - b.episode.sequence);
  const result: BestWorkReplyPiece[] = [];
  let index = 0;
  const addText = (start: number, end: number): void => {
    if (end > start) result.push({ kind: "text", start, end, text: content.slice(start, end) });
  };
  const addEpisode = (): void => { result.push({ kind: "best-work", episode: ordered[index++]!.episode }); };
  for (const piece of pieces) {
    if (piece.kind === "action") {
      const sequence = actionSequences?.get(piece.event.id) ?? Number.POSITIVE_INFINITY;
      while (index < ordered.length) {
        const { offset, episode } = ordered[index]!;
        if (offset > piece.offset || offset === piece.offset && episode.sequence > sequence) break;
        addEpisode();
      }
      result.push(piece);
    } else {
      let start = piece.start;
      // A marker at the end of the text can share that boundary with an
      // action; defer it until we know their order in the same turn stream.
      while (index < ordered.length && ordered[index]!.offset < piece.end) {
        const offset = ordered[index]!.offset;
        addText(start, offset); addEpisode(); start = Math.max(start, offset);
      }
      addText(start, piece.end);
    }
  }
  while (index < ordered.length) addEpisode();
  return result;
}
