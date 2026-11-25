import { createHash } from "node:crypto";
import { describe, expect, it } from "vitest";
import { canonicalArrayValueRanges, canonicalObjectFieldRange, tryCanonicalChatRootSpans } from "../src/main/canonicalJsonRanges";

describe("admitted canonical JSON byte spans, not reserialized source proofs", () => {
  it("shares an exact raw traversal while leaving selected duplicates to the original checks", () => {
    const raw = Buffer.from('{"trace":{"score":1.0},"message":"a \\" quoted","ignored":2,"ignored":3,"humanMessage":[[],{}],"turnReceipt":"€𐐀"}');
    const spans = tryCanonicalChatRootSpans(raw)!;
    expect(spans).toBeDefined();
    for (const name of ["turnReceipt", "humanMessage", "message", "trace"] as const)
      expect(spans[name]).toEqual(canonicalObjectFieldRange(raw, name));
    const duplicate = Buffer.from(raw.toString("utf8").slice(0, -1) + ',"m\\u0065ssage":0}');
    expect(tryCanonicalChatRootSpans(duplicate)).toBeUndefined();
    expect(() => canonicalObjectFieldRange(duplicate, "message")).toThrow(/repeats/);
    expect(tryCanonicalChatRootSpans(raw.subarray(0, raw.length - 1))).toBeUndefined();
  });

  it("preserves original float lexemes and escaped/multibyte strings in exact selected fields", () => {
    const raw = Buffer.from('{"a":"escaped \\\" trace: { ] €𐐀","receipt":{"number":1.0,"text":"\\u0061\\n"},"z":[0,{},[]]}');
    JSON.parse(raw.toString("utf8"));
    const range = canonicalObjectFieldRange(raw, "receipt")!;
    expect(raw.subarray(range.start, range.end).toString("utf8")).toBe('{"number":1.0,"text":"\\u0061\\n"}');
    const original = createHash("sha256").update(raw.subarray(range.start, range.end)).digest("hex");
    const reencoded = createHash("sha256").update(JSON.stringify(JSON.parse(raw.subarray(range.start, range.end).toString("utf8")))).digest("hex");
    expect(original).not.toBe(reencoded); expect(canonicalObjectFieldRange(raw, "absent")).toBeUndefined();
  });

  it("iterates array source spans without decoding or copying large nested values", () => {
    const raw = Buffer.from('{"receipts":[{"nested":["{]\\\\\\\"",[1,2]]},1.0,true,null,"€",[]]}');
    const parsed = JSON.parse(raw.toString("utf8"));
    const spans = [...canonicalArrayValueRanges(raw, canonicalObjectFieldRange(raw, "receipts")!)];
    expect(spans.map(span => JSON.parse(raw.subarray(span.start, span.end).toString("utf8")))).toEqual(parsed.receipts);
    expect(raw.subarray(spans[1]!.start, spans[1]!.end).toString()).toBe("1.0");
  });

  it("uses exact nested boundaries and refuses duplicate selected fields, invalid ranges and incomplete containers", () => {
    const raw = Buffer.from('{"a":{"receipt":{"v":1.0}},"receipt":false}');
    const outer = canonicalObjectFieldRange(raw, "receipt")!;
    expect(raw.subarray(outer.start, outer.end).toString()).toBe("false");
    const nested = canonicalObjectFieldRange(raw, "receipt", canonicalObjectFieldRange(raw, "a"))!;
    expect(raw.subarray(nested.start, nested.end).toString()).toBe('{"v":1.0}');
    expect(() => canonicalObjectFieldRange(Buffer.from('{"a":0,"a":1}'), "a")).toThrow(/repeats/);
    expect(() => canonicalObjectFieldRange(raw, "a", { start: -1, end: 4 })).toThrow(/range/);
    expect(() => canonicalObjectFieldRange(Buffer.from('{"a":[1,2'), "a")).toThrow(/ended/);
    expect([...canonicalArrayValueRanges(Buffer.from("[]"), { start: 0, end: 2 })]).toEqual([]);
  });
});
