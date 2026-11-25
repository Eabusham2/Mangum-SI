import { describe, expect, it } from "vitest";
import { canonicalNativeJsonMember } from "../src/main/nativeJsonValues";

describe("selected native descriptor wire identity", () => {
  it("preserves native numeric lexemes while sorting and compacting only JSON structure", () => {
    expect(canonicalNativeJsonMember('{"other": "value", "selected": { "z": 1.0, "a": [0.125, -0.0, 1e-07] }}', "selected"))
      .toBe('{"a":[0.125,-0.0,1e-07],"z":1.0}');
  });
  it("keeps user strings and uses Unicode code-point ordering like the native writer", () => {
    const input = JSON.stringify({ selected: { "𐀀": "keep spaces 1.0", "": '"quoted"' } });
    expect(canonicalNativeJsonMember(input, "selected"))
      .toBe(JSON.stringify({ "": '"quoted"', "𐀀": "keep spaces 1.0" }));
  });
  it("refuses duplicate keys, missing members and non-object roots", () => {
    expect(() => canonicalNativeJsonMember('{"selected":1,"selected":2}', "selected")).toThrow(/duplicate/);
    expect(() => canonicalNativeJsonMember('{"selected":{"a":1,"a":2}}', "selected")).toThrow(/duplicate/);
    expect(() => canonicalNativeJsonMember('{"other":1}', "selected")).toThrow(/absent/);
    expect(() => canonicalNativeJsonMember('[1]', "selected")).toThrow(/object/);
  });
});
