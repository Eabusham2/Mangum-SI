import { describe, expect, it } from "vitest";
import { createTextFrameBatcher } from "../src/renderer/src/chatStreaming";
import { appendStreamedReply, EMPTY_STREAMED_REPLY, startStreamedReply } from "../src/renderer/src/messageTokens";

function fixture(limit?: number) {
  const callbacks = new Map<number, () => void>(), commits: string[] = [];
  let next = 0;
  const batcher = createTextFrameBatcher(delta => commits.push(delta), callback => {
    const id = ++next; callbacks.set(id, () => { callbacks.delete(id); callback(); }); return id;
  }, id => { callbacks.delete(id); }, limit);
  return { batcher, callbacks, commits, frame() { const first = callbacks.values().next().value; first?.(); } };
}
describe("ordinary output does not inherit readable-speed pacing", () => {
  it("publishes a large received burst in one frame by default without changing any bytes", () => {
    const { batcher, callbacks, commits, frame } = fixture(); const burst = "Observed output 😀\n".repeat(1000);
    for (let index = 0; index < burst.length; index += 500) batcher.push(burst.slice(index, index + 500));
    expect(callbacks.size).toBe(1); expect(commits).toEqual([]); frame();
    expect(commits).toEqual([burst]); expect(callbacks.size).toBe(0);
  });
  it("keeps explicitly requested pacing independent and never splits a surrogate pair", () => {
    const { batcher, commits, frame } = fixture(2); batcher.push("a😀bc"); frame();
    expect(commits).toEqual(["a😀"]); frame(); expect(commits).toEqual(["a😀", "bc"]);
  });
  it("flushes a paced suffix immediately on the terminal boundary and clears its scheduled work", () => {
    const { batcher, callbacks, commits, frame } = fixture(2); batcher.push("abcdef"); frame(); batcher.flush();
    expect(commits).toEqual(["ab", "cdef"]); expect(callbacks.size).toBe(0);
    batcher.push("new"); batcher.reset(); expect(callbacks.size).toBe(0); expect(commits.join("")).toBe("abcdef");
  });
  it("refuses invalid pacing budgets instead of scheduling a never-draining loop", () => {
    for (const limit of [0, -1, NaN, Number.NEGATIVE_INFINITY]) expect(() => fixture(limit)).toThrow();
  });
  it("keeps the badge on the actual committed text through resume, terminal flush and reset", () => {
    let reply = startStreamedReply("Resumed: \ud83d"), pending: (() => void) | undefined;
    const batcher = createTextFrameBatcher(delta => { reply = appendStreamedReply(reply, delta); }, callback => {
      pending = callback; return 1;
    }, () => { pending = undefined; });
    batcher.push("\ude00!");
    expect(reply.tokenCount).toBe(Buffer.byteLength("Resumed: \ud83d", "utf8"));
    pending?.();
    expect(reply.text).toBe("Resumed: 😀!");
    expect(reply.tokenCount).toBe(Buffer.byteLength(reply.text, "utf8"));
    batcher.push(" 🧠"); batcher.flush();
    expect(reply.text).toBe("Resumed: 😀! 🧠");
    expect(reply.tokenCount).toBe(Buffer.byteLength(reply.text, "utf8"));
    batcher.push("unpublished"); batcher.reset(); reply = EMPTY_STREAMED_REPLY;
    expect(pending).toBeUndefined();
    expect(reply).toMatchObject({ text: "", tokenCount: 0 });
  });
});
