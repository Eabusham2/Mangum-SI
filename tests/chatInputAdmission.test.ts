import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { chatInputCapacity, cleanChatInput, utf8InputTokenCount } from "../src/shared/chatInput";
import { chatInputHash, receivedChatInput } from "../src/main/chatInputReceipt";

describe("user chat input admission", () => {
  it("accepts the complete originally selected Mini regional receipt, never a generic empty afterimage", () => {
    const expected = { turnId: "joined-turn", input: "hi", miniRegionIds: ["mini-region-0", "mini-region-1"] };
    const admissions = expected.miniRegionIds.map(regionId => ({ regionId, assemblyId: `${regionId}/${"a".repeat(24)}` }));
    const receipt = { committed: true, turnId: expected.turnId, inputSha256: chatInputHash(expected.input),
      humanMessageId: "observed-human", afterimageId: "", createdAt: "2026-11-26T12:00:00Z", attentionEpoch: 0,
      miniRegionalAdmissions: admissions };
    expect(receivedChatInput(receipt, expected).inputReceipt.miniRegionalAdmissions).toEqual(admissions);
    expect(() => receivedChatInput(receipt, { turnId: expected.turnId, input: expected.input })).toThrow(/durable task\/turn binding/);
    expect(() => receivedChatInput({ ...receipt, miniRegionalAdmissions: [admissions[0]] }, expected)).toThrow(/durable task\/turn binding/);
    expect(() => receivedChatInput({ ...receipt, miniRegionalAdmissions: [...admissions].reverse() }, expected)).toThrow(/durable task\/turn binding/);
  });
  it("preserves full Unicode text above the removed 100,000-character ceiling", () => {
    const text = "ordinary experience مرحبا ".repeat(6_000);
    expect(text.length).toBeGreaterThan(100_000);
    expect(cleanChatInput(text)).toBe(text.trim());
  });

  it("keeps the existing empty-input and NUL normalization boundary", () => {
    expect(cleanChatInput("  hello\0 world  ")).toBe("hello world");
    expect(() => cleanChatInput("\0 \n ")).toThrow("cannot be empty");
  });

  it("uses actual UTF-8 boundary cost, not old context occupancy or character counts", () => {
    for (const text of ["hello", "مرحبا", "中文🙂", "\ud800", "\u0000\t"]) {
      expect(utf8InputTokenCount(text)).toBe(new TextEncoder().encode(text).length);
    }
    const payload = "中文🙂";
    const required = utf8InputTokenCount(payload) + 3;
    expect(chatInputCapacity(payload, required).fits).toBe(true);
    expect(chatInputCapacity(payload, required - 1).fits).toBe(false);
    expect(chatInputCapacity(payload, NaN).fits).toBe(false);
    expect(chatInputCapacity("a".repeat(150_000), 200_000).fits).toBe(true);
  });

  it("blocks Send, Queue and Steer before receipts while retaining the large draft", () => {
    const app = readFileSync(new URL("../src/renderer/src/App.tsx", import.meta.url), "utf8");
    for (const [start, end, sideEffect] of [
      ["const send = async (", "const approvePendingTool = async", "taskAttachmentDraft.take()"],
      ["const steerCurrentTurn =", "const queueCurrentTurn =", "persistDeliveryReceipt("],
      ["const queueCurrentTurn =", "const isLearnCommand =", "clearSubmittedChatDraft("]
    ] as const) {
      const handler = app.slice(app.indexOf(start), app.indexOf(end));
      const admission = handler.indexOf("chatInputCapacity(");
      expect(admission, `${start} must check capacity`).toBeGreaterThanOrEqual(0);
      expect(handler.indexOf("!capacity.fits"), `${start} must reject before ${sideEffect}`).toBeGreaterThan(admission);
      expect(handler.indexOf(sideEffect), `${start} must retain its draft until admission`).toBeGreaterThan(handler.indexOf("!capacity.fits"));
    }
    const host = readFileSync(new URL("../src/main/brainService.ts", import.meta.url), "utf8");
    const chat = host.slice(host.indexOf("  async chat("), host.indexOf("  async chatUnlocked("));
    expect(chat.indexOf("chatInputCapacity(")).toBeGreaterThanOrEqual(0);
    expect(chat.indexOf("chatInputCapacity(")).toBeLessThan(chat.indexOf("claimForeground"));
  });
});
