export const CHAT_CLEANED_PLACEHOLDER = "{cleaned by user request}";

export interface ChatCleanupMarker {
  format: "omni-chat-cleanup-marker";
  version: 1;
  operationId: string;
  blocks: Array<{
    id: string;
    /** Half-open Unicode-codepoint offsets in the cleaned content. */
    start: number;
    end: number;
    removedTokens: number;
    placeholder: typeof CHAT_CLEANED_PLACEHOLDER;
    kind: "span" | "suffix";
  }>;
  tokenizerFingerprint: string;
  countingBasis: "sum-native-encode-removed-text-no-special-tokens";
  presentationOnly: true;
}

export interface NativeUnlearningSourceSelection {
  store: "host-message" | "host-trace" | "host-action" | "host-evidence" | "activity-journal" |
    "native-message" | "native-trace" | "native-action";
  id: string;
  logicalId: string;
  /** Actual store-owned turn lineage, never generated selection text. */
  turnId?: string;
  sha256: string;
  /** Only this exact sanitized payload may reuse the stable logical identity. */
  replacementSha256?: string;
  spans?: Array<{ start: number; end: number; textSha256: string; placeholder?: boolean }>;
  suppress?: true;
  /** Uncertain source stays visible/stored, but cannot feed automatic learning. */
  eligibilityOnly?: true;
  collapseGroupId?: string;
}
export interface NativeUnlearningSourceCutoffs {
  hostConversation?: { headSequence: number; headSha256: string; suffixStartSequence?: number };
  nativeConversation?: { headSequence: number; headSha256: string; suffixStartSequence?: number };
  nativeReplay?: { maxSequence: number; checkpointSha256: string; count: number };
  nativeReplaySources?: Array<{ sourceId: string; maxSequence: number; checkpointSha256: string; count: number }>;
}
export interface UnlearningSourceFenceSnapshot {
  format: "omni-unlearning-source-fence";
  version: 1;
  brainId: string;
  /** Policy revision is stable while the two stores finish this selection. */
  revision: number;
  statusRevision: number;
  operationId: string;
  state: "selecting" | "committing" | "complete" | "blocked";
  chatConsent: "pending" | "accepted" | "declined";
  selected: NativeUnlearningSourceSelection[];
  cutoffs: NativeUnlearningSourceCutoffs;
  selectionSha256: string;
  hostClean: boolean;
  nativeClean: boolean;
  unknownReplayState: "none" | "unresolved" | "resolved";
  createdAt: string;
  updatedAt: string;
}

export interface ChatCleanupReceipt {
  format: "omni-chat-cleanup-receipt";
  version: 1;
  brainId: string;
  operationId: string;
  removedTokens: number;
  replacedBlocks: number;
  removedMessages: number;
  tokenizerFingerprint: string;
  countingBasis: ChatCleanupMarker["countingBasis"];
  sourceFenceRevision: number;
  selectionSha256: string;
  committed: true;
}

/** Main-owned invalidation notice, carrying no removed text. */
export interface ChatCleanupCommittedEvent {
  format: "omni-chat-cleanup-committed";
  version: 1;
  brainId: string;
  operationId: string;
  receipt: ChatCleanupReceipt;
  removedTurnIds: string[];
  removedActionIds: string[];
  affectedMessageIds: string[];
}

/** Locate validated codepoint ranges without copying a whole long transcript to an array. */
export function codePointOffsets(text: string, ranges: ReadonlyArray<{ start: number; end: number }>): Array<{ start: number; end: number }> {
  let previous = 0;
  const wanted = new Set<number>();
  for (const range of ranges) {
    if (!Number.isSafeInteger(range.start) || !Number.isSafeInteger(range.end) || range.start < previous || range.end <= range.start)
      throw new Error("Cleanup spans must be ordered, disjoint Unicode-codepoint ranges.");
    previous = range.end; wanted.add(range.start); wanted.add(range.end);
  }
  const offsets = new Map<number, number>();
  let point = 0, offset = 0;
  if (wanted.has(0)) offsets.set(0, 0);
  for (const character of text) {
    const code = character.codePointAt(0)!;
    if (code >= 0xD800 && code <= 0xDFFF) throw new Error("Cleanup text must be valid Unicode.");
    offset += character.length; point += 1;
    if (wanted.has(point)) offsets.set(point, offset);
  }
  return ranges.map(range => {
    const start = offsets.get(range.start), end = offsets.get(range.end);
    if (start === undefined || end === undefined) throw new Error("Cleanup span exceeds its exact source text.");
    return { start, end };
  });
}
