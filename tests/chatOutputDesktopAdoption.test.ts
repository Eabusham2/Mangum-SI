/** Presentation queue/protocol controls only, not native WebContents,
 * real React commit, process observation or full delivery acceptance. */
import { describe, expect, it, vi } from "vitest";
import { DesktopChatCopyAdoptions } from "../src/renderer/src/useDesktopChatCopyAdoption";
import { checkedChatOutputDesktopReceipt, type ChatOutputDesktopReceipt } from "../src/shared/chatOutputDesktop";
import { acknowledgeDesktopChatCopy, publishDesktopChatResult } from "../src/main/chatOutputDesktopSink";
import type { ChatResult } from "../src/shared/types";

const receipt = (id = "sink"): ChatOutputDesktopReceipt => ({ format: "omni-desktop-chat-copy", version: 1,
  sinkId: id, nonce: "nonce", brainId: "brain", turnId: "turn", resultSha256: "a".repeat(64) });
const result = (id = "sink") => ({ desktopOutputCopy: receipt(id) });

describe("desktop output adoption presentation components", () => {
  it("stages normal copies without ACK until the caller's actual commit boundary and deduplicates concurrent ACK", async () => {
    let release!: () => void;
    const acknowledgeOutputCopy = vi.fn(() => new Promise<void>(resolve => { release = resolve; }));
    const queue = new DesktopChatCopyAdoptions({ acknowledgeOutputCopy });
    expect(queue.stage(result())).toBe(1); expect(acknowledgeOutputCopy).not.toHaveBeenCalled();
    queue.committed(); queue.committed();
    expect(acknowledgeOutputCopy).toHaveBeenCalledTimes(1);
    const completed = queue.acknowledge("sink"); release(); await completed;
    queue.committed(); expect(acknowledgeOutputCopy).toHaveBeenCalledTimes(1);
  });

  it("retains failed adoption for a finite later retry using the same receipt without regenerating output", async () => {
    const acknowledgeOutputCopy = vi.fn().mockRejectedValueOnce(new Error("ACK lost")).mockResolvedValue(undefined), notice = vi.fn();
    const queue = new DesktopChatCopyAdoptions({ acknowledgeOutputCopy }, notice);
    queue.stage(result()); await queue.acknowledge("sink");
    expect(acknowledgeOutputCopy).toHaveBeenCalledTimes(1); expect(notice).toHaveBeenCalledTimes(1);
    await Promise.resolve(); expect(acknowledgeOutputCopy).toHaveBeenCalledTimes(1); // No timer/poll loop.
    await queue.acknowledge("sink");
    expect(acknowledgeOutputCopy.mock.calls[0]![0]).toEqual(acknowledgeOutputCopy.mock.calls[1]![0]);
    queue.committed(); expect(acknowledgeOutputCopy).toHaveBeenCalledTimes(2);
  });

  it("crosses explicit discard on unmount and on a late received result, without synthesizing receipts for legacy output", async () => {
    const acknowledgeOutputCopy = vi.fn(async (_receipt: ChatOutputDesktopReceipt) => undefined), queue = new DesktopChatCopyAdoptions({ acknowledgeOutputCopy });
    queue.stage({}); queue.stage(result("first")); queue.close();
    await queue.acknowledge("first");
    queue.discard(result("late")); await queue.acknowledge("late");
    expect(acknowledgeOutputCopy.mock.calls.map(call => (call[0] as ChatOutputDesktopReceipt).sinkId)).toEqual(["first", "late"]);
    queue.open(); queue.stage(result("new")); expect(acknowledgeOutputCopy).toHaveBeenCalledTimes(2);
  });

  it("refuses a reused sink with a different nonce rather than dropping its original pending copy", async () => {
    const acknowledgeOutputCopy = vi.fn(async () => undefined), queue = new DesktopChatCopyAdoptions({ acknowledgeOutputCopy });
    queue.stage(result());
    expect(() => queue.stage({ desktopOutputCopy: { ...receipt(), nonce: "foreign" } })).toThrow(/exact receipt/);
    await queue.acknowledge("sink"); expect(acknowledgeOutputCopy).toHaveBeenCalledWith(receipt());
  });

  it("keeps the scalar receipt closed and never accepts allocation or policy fields", () => {
    expect(Object.isFrozen(checkedChatOutputDesktopReceipt(receipt()))).toBe(true);
    for (const bad of [{ ...receipt(), bytes: 1 }, { ...receipt(), version: true }, { ...receipt(), resultSha256: "bad" },
      { ...receipt(), nonce: "" }]) expect(() => checkedChatOutputDesktopReceipt(bad)).toThrow(/Invalid desktop/);
  });

  it("does not mint a Main sink from a renderer-shaped receipt or a result without actual private custody", async () => {
    const shaped = result() as unknown as ChatResult;
    expect(await publishDesktopChatResult({} as never, shaped)).toBe(shaped);
    await expect(acknowledgeDesktopChatCopy({ sender: {} } as never, receipt())).rejects.toThrow(/No actual pending/);
  });
});
