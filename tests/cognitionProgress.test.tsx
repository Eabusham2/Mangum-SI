import React from "react";
import { describe, expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { normalizeCognitionProgress } from "../src/shared/cognition";
import { normalizeChatEngineEvent } from "../src/main/brainService";
import { advanceChatGenerationPhase } from "../src/renderer/src/chatGenerationLifecycle";
import { BestWorkProgressView, CognitionProgressView } from "../src/renderer/src/CognitionProgressView";
import { insertBestWorkReplyPieces, isBestWorkEpisode, retireChatBestWorkEpisodes, updateChatBestWorkEpisodes } from "../src/renderer/src/chatBestWorkProgress";
import { splitPublicReplyAtActions } from "../src/renderer/src/chatReplyProjection";
import type { ActionEvent } from "../src/shared/types";

describe("live native cognition", () => {
  it("keeps progress and cognition completion separate from reply completion", () => {
    for (const active of [true, false]) {
      const progress = normalizeCognitionProgress({ phase: "ponder", active, passes: 8,
        elapsedMs: 720, delta: .03, selectedAction: "talk", schedulerYield: true });
      expect(progress).toBeDefined();
      expect(normalizeChatEngineEvent({ type: "chat-cognition", brainId: "b", sequence: 3, data: progress }, "b"))
        .toEqual({ type: "chat-cognition", sequence: 3, progress });
      expect(advanceChatGenerationPhase("responding", {
        type: "chat-cognition", brainId: "b", turnId: "t", id: "c", sequence: 3,
        createdAt: "2026-10-07T00:00:00Z", progress: progress!
      })).toBe("responding");
    }
  });
  it("rejects invalid measurements and never forwards made-up reply flags", () => {
    for (const patch of [{ passes: -1 }, { elapsedMs: Infinity }, { delta: NaN },
      { selectedAction: "execute anything" }, { concurrency: "parallel-gpu" },
      { admittedBranches: 2, completedBranches: 3 }, { active: "yes" }]) {
      expect(normalizeCognitionProgress({ phase: "ponder", ...patch })).toBeUndefined();
    }
    expect(normalizeCognitionProgress({ phase: "best-work", branch: 2, admittedBranches: 4,
      concurrency: "cooperative-interleaved", replyComplete: true, toolPermissions: "full" }))
      .toEqual({ phase: "best-work", active: true, branch: 2, admittedBranches: 4, concurrency: "cooperative-interleaved" });
  });
  it("uses an expandable non-narrative activity receipt", () => {
    const html = renderToStaticMarkup(<CognitionProgressView progress={{ phase: "ponder", active: false,
      passes: 0, stopReason: "resource-pressure" }} />);
    expect(html).toContain("<details");
    expect(html).not.toContain("<details open");
    expect(html).toContain("resource pressure");
    expect(html).toContain("Recurrent passes");
  });
});

describe("mid-reply Best Work progress", () => {
  const search = { phase: "best-work", episodeId: "owned.episode-1", active: true,
    admittedBranches: 2, completedBranches: 0, totalCandidateTokens: 48, elapsedMs: 2000,
    concurrency: "serial-acceleration-off",
    branches: [{ index: 0, state: "running", text: "<script>draft only</script>", tokens: 32 },
      { index: 1, state: "queued", tokens: 16 }] } as const;
  const steer = async () => { throw new Error("Rendering should never send steering"); };

  it("forwards scoped drafts, admission, and aggregate work; does not accept effects", () => {
    const progress = normalizeCognitionProgress({ ...search, action: { kind: "run" },
      branches: [{ ...search.branches[0], toolCall: { kind: "execute" } }, search.branches[1]] });
    expect(progress).toEqual(search);
    expect(normalizeChatEngineEvent({ type: "chat-cognition", brainId: "b", sequence: 1, data: search }, "b"))
      .toEqual({ type: "chat-cognition", sequence: 1, progress });
    expect(normalizeCognitionProgress({ ...search, episodeId: "unowned episode" })).toBeUndefined();
    expect(normalizeCognitionProgress({ ...search, branches: [search.branches[0], search.branches[0]] })).toBeUndefined();
    expect(normalizeCognitionProgress({ ...search, branches: [{ index: 0, state: "run-tool" }] })).toBeUndefined();
    const long = { ...search, branches: [{ ...search.branches[0], text: `🍎${"a".repeat(8191)}` }] };
    expect(normalizeCognitionProgress(long)?.branches?.[0]).toMatchObject({ text: "a".repeat(8191), previewTruncated: true });
  });

  it("shows active branch details, private text safely, and measured aggregate tokens per second", () => {
    const progress = normalizeCognitionProgress(search)!;
    const html = renderToStaticMarkup(<BestWorkProgressView progress={progress} onSteer={steer} />);
    expect(html).toContain("Best Work 0/2");
    expect(html).toContain("24 tok/s");
    expect(html).toContain("48 candidate tokens");
    expect(html).toContain("Direction for Branch 1 (ordinary)");
    expect(html).toContain("Direction for Branch 2");
    expect(html).toContain("&lt;script&gt;draft only&lt;/script&gt;");
    const complete = renderToStaticMarkup(<BestWorkProgressView progress={{ ...progress,
      active: false, completedBranches: 2, selectedBranch: 1 }} onSteer={steer} />);
    expect(complete).toContain("Best Work 2/2");
    expect(complete).toContain("Selected branch 2");
    expect(complete).not.toContain("Steer branch");
  });

  it("shows latent Ponder progress without inventing draft text", () => {
    const latent = { ...search, totalCandidateTokens: 0,
      branches: [{ index: 0, state: "running", passes: 3 }] } as const;
    const stream = normalizeChatEngineEvent({ type: "chat-cognition", brainId: "b", sequence: 1, data: latent }, "b");
    if (stream?.type !== "chat-cognition") throw new Error("Missing Ponder branch progress");
    const html = renderToStaticMarkup(<BestWorkProgressView progress={stream.progress} onSteer={steer} />);
    expect(html).toContain("3 Ponder passes");
    expect(html).toContain("This branch is thinking without drafting text.");
    expect(html).not.toContain("best-work-branch__text");
    expect(normalizeCognitionProgress({ ...latent, branches: [{ ...latent.branches[0], passes: -1 }] })).toBeUndefined();
  });

  it("preserves the public prefix and exact continuation around stable markers", () => {
    const active = normalizeCognitionProgress(search)!;
    if (!isBestWorkEpisode(active)) throw new Error("Missing episode owner");
    const complete = { ...active, active: false, completedBranches: 2, selectedBranch: 0 };
    const first = updateChatBestWorkEpisodes([], "turn", 7, 2, active);
    const ended = updateChatBestWorkEpisodes(first, "turn", 18, 3, complete);
    expect(ended[0]?.offset).toBe(7);
    expect(ended[0]?.sequence).toBe(2);
    expect(updateChatBestWorkEpisodes(ended, "turn", 48, 4, active)).toBe(ended);
    expect(retireChatBestWorkEpisodes(first, "different turn")).toBe(first);
    expect(retireChatBestWorkEpisodes(first, "turn")[0]?.progress.active).toBe(false);
    const content = "Before 🧠 after";
    const base = splitPublicReplyAtActions(content, [], new Map()).pieces;
    const pieces = insertBestWorkReplyPieces(content, base, ended);
    expect(pieces.map(row => row.kind === "text" ? row.text : row.kind)).toEqual(["Before ", "best-work", "🧠 after"]);
    expect(pieces.filter(row => row.kind === "text").map(row => row.text).join("")).toBe(content);
    const action = { id: "selected-tool" } as ActionEvent;
    const withSelectedAction = splitPublicReplyAtActions(content, [action], new Map([[action.id, 7]])).pieces;
    expect(insertBestWorkReplyPieces(content, withSelectedAction, ended).map(row => row.kind))
      .toEqual(["text", "best-work", "action", "text"]);
  });

  it.each(["Beforeafter", ""])("uses first stream sequence for tied cards, including an action-only reply (%j)", content => {
    const active = normalizeCognitionProgress(search)!;
    if (!isBestWorkEpisode(active)) throw new Error("Missing episode owner");
    const offset = content ? 6 : 0;
    const first = updateChatBestWorkEpisodes([], "turn", offset, 2, active);
    const second = updateChatBestWorkEpisodes(first, "turn", offset, 7, { ...active, episodeId: "owned.episode-2" });
    const completed = updateChatBestWorkEpisodes(second, "turn", content.length, 10,
      { ...active, active: false, completedBranches: 2, selectedBranch: 0 });
    const earlier = { id: "earlier" } as ActionEvent;
    const selected = { id: "selected" } as ActionEvent;
    const ordering = new Map([[earlier.id, 4], [selected.id, 8]]);
    const { pieces } = splitPublicReplyAtActions(content, [selected, earlier],
      new Map([[earlier.id, offset], [selected.id, offset]]), ordering);
    const projected = insertBestWorkReplyPieces(content, pieces, completed, ordering);
    const expectedCards = ["owned.episode-1", "earlier", "owned.episode-2", "selected"];
    expect(projected.map(piece => piece.kind === "text" ? piece.text
      : piece.kind === "action" ? piece.event.id : piece.episode.progress.episodeId))
      .toEqual(content ? ["Before", ...expectedCards, "after"] : expectedCards);
    expect(projected.flatMap(piece => piece.kind === "text" ? [piece.text] : []).join("")).toBe(content);
  });
});
