import { describe, expect, it, vi } from "vitest";
import { nativeContextMeasurement, contextObservation, latestContextObservation } from "../src/shared/liveContextTelemetry";
import { acceptOwnedContext, ownedContextObservation, type LiveContextOwner } from "../src/main/liveContextOwner";
import { normalizeChatEngineEvent } from "../src/main/brainService";
import type { NeuralChatStreamEvent } from "../src/main/brainService";
import { ChatActionController } from "../src/main/chatActionController";
import { workspaceTelemetryDelta, workspaceTelemetryPresentation } from "../src/renderer/src/workspaceTelemetryPresentation";
import type { WorkspaceSnapshot, ChatResult, ChatStreamEvent } from "../src/shared/types";

const at = "2026-10-22T20:00:00.000Z", now = Date.parse(at);
const payload = { format: "omni-live-context-v1", tokenCount: 927, capacityTokens: 100_000_000, attentionEpoch: 2, observedAt: at };
const sample = (sequence = 1, turnId = "turn", brainId = "brain") => nativeContextMeasurement(payload, brainId, turnId, sequence)!;
const owner = (turnId = "turn", brainId = "brain"): LiveContextOwner => ({ brainId, turnId, chatDispatched: true, outputEnded: false });
const saved = (): WorkspaceSnapshot => ({ brainId: "brain", queriedAt: at,
  contextWindow: { capacityTokens: 2048, tokenCount: 14, tokenHash: "saved-not-live", sensorySlots: 0, extended: false, updatedAt: at },
  latentWorkspace: { capacity: 10, occupancy: 2, items: [], evictions: 0, rehearsals: 0 },
  liquidState: { dimensions: 10, mean: 0, norm: 0 }, hiddenBehavioralPrompt: false, rawLongTermTextInjected: false });

describe("actual native context observations", () => {
  it("forwards counters without speech/tool effects and suppresses them after output ownership ends", async () => {
    const result: ChatResult = { brain: { messages: [] } as unknown as ChatResult["brain"],
      humanMessage: { id: "human", role: "human", content: "input", turnId: "turn", createdAt: at },
      brainMessage: { id: "reply", role: "brain", content: "reply", turnId: "turn", createdAt: at },
      trace: { id: "trace" } as ChatResult["trace"], proposedActions: [] };
    const service = { chat: vi.fn(async (_id: string, _input: string, _signal: AbortSignal | undefined, emit?: (event: NeuralChatStreamEvent) => void) => {
      emit?.({ type: "chat-context", sequence: 1, context: sample() });
      emit?.({ type: "chat-phase", sequence: 2, phase: "reply-complete-learning", replyComplete: true, turnCommitted: false, learning: true, saving: true });
      emit?.({ type: "chat-context", sequence: 3, context: sample(3) });
      return result;
    }), recordConversationActions: vi.fn(async () => undefined), learnStructuredExperience: vi.fn(async () => ({})) };
    const tools = { execute: vi.fn(), cancel: vi.fn(() => 0) }, seen: ChatStreamEvent[] = [];
    const controller = new ChatActionController(service, tools, { start: vi.fn() });
    controller.on("stream", event => seen.push(event));
    await controller.send("brain", "input", undefined, "turn");
    expect(seen.filter(event => event.type === "chat-context")).toHaveLength(1);
    expect(seen.find(event => event.type === "chat-context")).toMatchObject({ brainId: "brain", turnId: "turn", context: sample() });
    expect(seen.some(event => event.type === "chat-token")).toBe(false);
    expect(tools.execute).not.toHaveBeenCalled(); expect(service.learnStructuredExperience).not.toHaveBeenCalled();
  });

  it("requires exact stream/brain ownership and scalar-only normalized payload", () => {
    const event = { type: "chat-context", brainId: "brain", streamId: "turn", sequence: 2, data: payload };
    expect(normalizeChatEngineEvent(event, "brain", { turnId: "turn", input: "" })).toMatchObject({ type: "chat-context", context: { tokenCount: 927, nativeSequence: 2 } });
    expect(normalizeChatEngineEvent(event, "brain")).toBeUndefined();
    expect(normalizeChatEngineEvent({ ...event, streamId: "other" }, "brain", { turnId: "turn", input: "" })).toBeUndefined();
    expect(normalizeChatEngineEvent({ ...event, brainId: undefined }, "brain", { turnId: "turn", input: "" })).toBeUndefined();
    expect(normalizeChatEngineEvent({ ...event, data: { ...payload, privatePonder: "not public" } }, "brain", { turnId: "turn", input: "" })).toBeUndefined();
  });
  it.each([{ tokenCount: -1 }, { tokenCount: 1.5 }, { tokenCount: true }, { tokenCount: 100_000_001 }, { capacityTokens: 0 }, { attentionEpoch: -1 }, { observedAt: "not a date" }])("rejects invalid measurement %j", patch => {
    expect(nativeContextMeasurement({ ...payload, ...patch }, "brain", "turn", 1)).toBeUndefined();
  });
  it("accepts only the same live owner object, increasing sequence and non-regressing epoch", () => {
    const current = owner();
    expect(acceptOwnedContext(current, current, sample(4))).toBe(true);
    expect(acceptOwnedContext(current, current, sample(3))).toBe(false);
    expect(acceptOwnedContext(current, owner(), sample(5))).toBe(false);
    expect(acceptOwnedContext(current, current, sample(5, "other"))).toBe(false);
    expect(acceptOwnedContext(current, current, { ...sample(5), attentionEpoch: 1 })).toBe(false);
    expect(acceptOwnedContext(current, current, { ...sample(5), tokenCount: 0, attentionEpoch: 3 })).toBe(true);
  });
  it("retires live proof for Stop, steering, output end, detached ownership and queued work", () => {
    const aborted = new AbortController(); aborted.abort();
    for (const change of [{ inputSignal: aborted.signal }, { steerSuccessor: "next" }, { outputEnded: true }, { detached: new Error("detached") }, { chatDispatched: false }]) {
      const current = { ...owner(), ...change, contextMeasurement: sample() };
      expect(acceptOwnedContext(current, current, sample(2))).toBe(false);
      expect(ownedContextObservation("brain", [current], now)).toBeUndefined();
    }
  });
  it("isolates per-brain/turn readings and refuses ambiguous simultaneous owners", () => {
    const first = { ...owner(), contextMeasurement: sample() };
    const foreign = { ...owner("turn", "other"), contextMeasurement: sample(5, "turn", "other") };
    expect(ownedContextObservation("brain", [first, foreign], now)?.measurement.nativeSequence).toBe(1);
    expect(ownedContextObservation("brain", [first, owner("next")], now)).toBeUndefined();
  });
  it("marks old or future-dated proof stale rather than extrapolating values", () => {
    expect(contextObservation(sample(), now + 3001).state).toBe("stale");
    expect(contextObservation(sample(), now - 1).state).toBe("stale");
    expect(contextObservation(sample(), now + 2999).measurement.tokenCount).toBe(927);
  });
  it("keeps newer current stream readings against a late saved-workspace response", () => {
    expect(latestContextObservation("brain", "turn", contextObservation(sample(1), now), contextObservation(sample(4), now), now)?.measurement.nativeSequence).toBe(4);
    expect(latestContextObservation("brain", "new-turn", undefined, contextObservation(sample(4), now), now)).toBeUndefined();
    expect(latestContextObservation("brain", null, contextObservation(sample(4), now), undefined, now)).toBeUndefined();
  });
  it("uses live exact window counts without replacing the committed hash or learning deltas", () => {
    const workspace = { ...saved(), contextObservation: contextObservation(sample(), now) };
    const shown = workspaceTelemetryPresentation({ workspace, activeTurnId: "turn", currentExperience: "responding", nowMs: now });
    expect(shown.contextText).toBe("927 / 100,000,000 context tokens · Live");
    expect(shown.contextAriaLabel).toContain("exact memory-data tokens");
    expect(workspace.contextWindow.tokenCount).toBe(14); expect(workspace.contextWindow.tokenHash).toBe("saved-not-live");
    expect(workspaceTelemetryDelta(saved(), workspace)?.temporaryTokens).toBe(0);
  });
  it("falls back honestly when proof is stale, missing, belongs to old turn or output ended", () => {
    const workspace = { ...saved(), contextObservation: contextObservation(sample(), now) };
    for (const input of [{ currentExperience: "responding" as const, activeTurnId: "turn", nowMs: now + 4000 },
      { currentExperience: "responding" as const, activeTurnId: "next", nowMs: now },
      { currentExperience: "idle" as const, activeTurnId: null, nowMs: now }]) {
      const shown = workspaceTelemetryPresentation({ workspace, ...input });
      expect(shown.contextText).toContain("14 / 2,048 temporary tokens · Saved"); expect(shown.contextText).not.toContain("· Live");
    }
    expect(workspaceTelemetryPresentation({ workspace: saved(), currentExperience: "responding" }).contextText).toContain("live reading unavailable");
  });
  it("shows the saved Fresh zero only at the idle boundary, not as current context during another reply", () => {
    const workspace = saved();
    workspace.contextWindow = { ...workspace.contextWindow, tokenCount: 0, recentTokenCount: 0 };
    workspace.freshAttentionBoundary = { messagesPreserved: 3 } as NonNullable<WorkspaceSnapshot["freshAttentionBoundary"]>;
    expect(workspaceTelemetryPresentation({ workspace, currentExperience: "idle" }).freshAttentionText).toContain("0 temporary tokens");
    expect(workspaceTelemetryPresentation({ workspace, currentExperience: "responding", activeTurnId: "next" }).freshAttentionText).toBeUndefined();
  });
});
