import { describe, expect, it } from "vitest";
import { checkedChatOutputDelivery, checkedChatOutputReceipt, checkedChatOutputRetry, chatOutputDeliveryKey,
  sameChatOutputDelivery, type ChatOutputDelivery } from "../src/shared/chatOutputDelivery";

const target: ChatOutputDelivery = { format: "omni-chat-result-delivery", version: 1, brainId: "chat-fixture",
  originalRequestId: "actual-wire-id-not-logical-turn", originalMethod: "chat", turnId: "logical-turn",
  inputSha256: "a".repeat(64), executionId: null, turnReceiptSha256: "b".repeat(64), parentSha256: "c".repeat(64),
  resultSha256: "d".repeat(64) };

describe("ordinary output closed source identity, never a capability", () => {
  it("keeps actual raw RPC and logical turn distinct and preserves explicit inherited source identity", () => {
    const checked = checkedChatOutputDelivery(target, target.brainId);
    expect(checked.originalRequestId).not.toBe(checked.turnId); expect(Object.isFrozen(checked)).toBe(true);
    expect(sameChatOutputDelivery(checked, target)).toBe(true);
    expect(chatOutputDeliveryKey({ ...target })).toBe(chatOutputDeliveryKey(checked));
    expect(checkedChatOutputDelivery({ ...target, originalMethod: "resume_chat" }).originalMethod).toBe("resume_chat");
    expect(checkedChatOutputDelivery({ ...target, originalMethod: "resume_inherited_chat", executionId: "actual-root-entry" }).executionId).toBe("actual-root-entry");
  });

  it("refuses missing resume hash, local-only or ambiguous source fields, idle metadata and extra grant flags", () => {
    const { inputSha256: _missing, ...withoutHash } = target;
    for (const invalid of [withoutHash, { ...target, inputSha256: "" }, { ...target, version: true },
      { ...target, originalMethod: "idle_cycle" }, { ...target, executionId: "not-an-inherited-call" },
      { ...target, originalMethod: "resume_inherited_chat" }, { ...target, executionId: undefined },
      { ...target, parentSha256: "local-participant-is-not-root" }, { ...target, committed: true },
      { ...target, allowed: true }, { ...target, brainId: "other" }]) {
      expect(() => checkedChatOutputDelivery(invalid, target.brainId)).toThrow(/original request\/turn\/root/);
    }
  });

  it("binds exact retry and Main host receipts to the same immutable original body identity", () => {
    const result = { chatDelivery: { ...target }, actions: [{ kind: "tool", actionId: "e".repeat(32) }] };
    // Pending native proposals remain in the immutable body; source/intent
    // reconciliation decides their fate, not this schema reader.
    expect(checkedChatOutputRetry({ ...target, format: "omni-chat-result-delivery-ack", result }, target)).toBe(result);
    expect(() => checkedChatOutputRetry({ ...target, format: "omni-chat-result-delivery-ack",
      result: { ...result, chatDelivery: { ...target, resultSha256: "f".repeat(64) } } }, target)).toThrow(/another original/);
    checkedChatOutputReceipt({ ...target, format: "omni-chat-result-delivery-receipt-ack", retired: true }, target);
    expect(() => checkedChatOutputReceipt({ ...target, format: "omni-chat-result-delivery-receipt-ack", retired: false }, target)).toThrow(/Main receipt/);
    expect(() => checkedChatOutputReceipt({ ...target, format: "omni-chat-result-delivery-receipt-ack", retired: true,
      sinkDelivered: true }, target)).toThrow(/Main receipt/);
  });

  it("never coerces an object into an original-method source claim", () => {
    let calls = 0;
    expect(() => checkedChatOutputDelivery({ ...target, originalMethod: { toString() { calls++; return "chat"; } } }))
      .toThrow(/original request\/turn\/root/);
    expect(calls).toBe(0);
  });
});
