import { describe, expect, it, vi } from "vitest";
import { readFileSync } from "node:fs";
import type { UserQuestionRecord, UserQuestionResponse } from "../src/shared/userQuestions";
import { nativeUnlearningConsentAnswer, respondToNativeUnlearningConsent } from "../src/renderer/src/nativeUnlearningConsent";

function question(): UserQuestionRecord {
  return { format: "omni-user-question", version: 1, id: "actual-question", brainId: "brain-one", requestId: "actual-request", kind: "task-choice",
    prompt: "Clean chat too?", mode: "single", options: [{ id: "yes", label: "Yes" }, { id: "no", label: "No" }],
    minSelections: 1, maxSelections: 1, allowOther: false, source: { kind: "host", turnId: "actual-turn", actionId: "actual-job" },
    requestSha256: "a".repeat(64), explicitResponseRequired: true, deliveryPolicy: "native-unlearning-consent", status: "pending",
    createdAt: "now", updatedAt: "now", timeout: { enabled: false, seconds: 1200, policyRevision: "policy" } };
}
function fixture(text = "yes", records: UserQuestionRecord[] = [question()]) {
  const list = vi.fn(async () => records);
  const respond = vi.fn(async (request: { brainId: string; questionId: string; response: UserQuestionResponse }): Promise<UserQuestionRecord> => ({
    ...question(), id: request.questionId, status: "answered", resolution: { id: "answer", source: "user", resolvedAt: "later",
      response: request.response, authority: "task-choice-only", permissionsGranted: false } }));
  const input = { brainId: "brain-one", text, freshDirectSend: true, hasAttachments: false, attachmentBusy: false,
    api: { list, respond }, current: () => true };
  return { input, list, respond };
}

describe("exact fresh composer cleanup consent (components only)", () => {
  it.each(["yes", " YES ", "no", "No"])("answers %s through the actual question API without a normal chat turn", async text => {
    const f = fixture(text);
    expect(await respondToNativeUnlearningConsent(f.input)).toBe(true);
    expect(f.list).toHaveBeenCalledWith("brain-one", { status: "pending" });
    expect(f.respond).toHaveBeenCalledWith({ brainId: "brain-one", questionId: "actual-question",
      response: { optionIds: [text.trim().toLowerCase()] } });
  });

  it.each(["yes please", "no!", "y", "yes\nno", "", "explain yes"])("does not consume non-exact reply %s", async text => {
    const f = fixture(text); expect(await respondToNativeUnlearningConsent(f.input)).toBe(false); expect(f.list).not.toHaveBeenCalled();
  });

  it.each(["queued-or-steer", "attachments", "attachment-preparation"])("does not reinterpret %s as destructive consent", async kind => {
    const f = fixture();
    if (kind === "queued-or-steer") f.input.freshDirectSend = false;
    if (kind === "attachments") f.input.hasAttachments = true;
    if (kind === "attachment-preparation") f.input.attachmentBusy = true;
    expect(await respondToNativeUnlearningConsent(f.input)).toBe(false); expect(f.list).not.toHaveBeenCalled();
  });

  it.each(["resolved", "suspended", "ordinary-question", "timer-only", "model-question", "other-prompt"])
  ("does not consume %s as current cleanup consent", async kind => {
    const row = question();
    if (kind === "resolved") row.status = "answered";
    if (kind === "suspended") row.suspended = { reason: "copied-instance", fromBrainId: "other", copiedAt: "past" };
    if (kind === "ordinary-question") delete row.deliveryPolicy;
    if (kind === "timer-only") delete row.explicitResponseRequired;
    if (kind === "model-question") row.source = { kind: "brain" };
    if (kind === "other-prompt") row.prompt = "A different question";
    const f = fixture("yes", [row]); expect(await respondToNativeUnlearningConsent(f.input)).toBe(false); expect(f.respond).not.toHaveBeenCalled();
  });

  it("does not guess between two pending cleanup questions", async () => {
    const f = fixture("yes", [question(), { ...question(), id: "second" }]);
    await expect(respondToNativeUnlearningConsent(f.input)).rejects.toThrow("exact cleanup question"); expect(f.respond).not.toHaveBeenCalled();
  });

  it("retains control ownership after navigation and refuses a foreign question list", async () => {
    const f = fixture(); let current = true; f.input.current = () => current;
    f.list.mockImplementation(async () => { current = false; return [question()]; });
    expect(await respondToNativeUnlearningConsent(f.input)).toBe(true); expect(f.respond).not.toHaveBeenCalled();
    const foreign = fixture("yes", [{ ...question(), brainId: "other-brain" }]);
    await expect(respondToNativeUnlearningConsent(foreign.input)).rejects.toThrow("another instance");
  });

  it("fails closed on a response error or a timeout/default receipt instead of falling through to neural chat", async () => {
    const f = fixture(); f.respond.mockRejectedValueOnce(new Error("answer not saved"));
    await expect(respondToNativeUnlearningConsent(f.input)).rejects.toThrow("answer not saved");
    const original = f.respond.getMockImplementation()!;
    f.respond.mockImplementation(async request => { const saved = await original(request); saved.resolution!.source = "timeout"; return saved; });
    await expect(respondToNativeUnlearningConsent(f.input)).rejects.toThrow("not confirmed");
  });

  it("runs the fresh control intercept before ordinary send, queue and resource/load gates", () => {
    const source = readFileSync(new URL("../src/renderer/src/App.tsx", import.meta.url), "utf8");
    const submit = source.slice(source.indexOf("const submitOrdinaryTurn ="), source.indexOf("const discardQueuedTurns ="));
    expect(submit.indexOf("respondToNativeUnlearningConsent")).toBeLessThan(submit.indexOf("queueCurrentTurn()"));
    expect(submit.indexOf("respondToNativeUnlearningConsent")).toBeLessThan(submit.indexOf("void send()"));
    expect(submit).toContain("clearSubmittedChatDraft(current, text)");
    expect(submit).not.toContain("setOptimisticHumans"); expect(submit).not.toContain("persistDeliveryReceipt");
    expect(nativeUnlearningConsentAnswer(" yes ")).toBe("yes");
  });
});
