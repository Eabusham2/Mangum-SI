import { describe, expect, it } from "vitest";
import { UltraNativeHostTreeWire } from "../src/main/ultraNativeTreeWire";

const manifest = (activity: string, metadata = '["d",[["gain",["f",1.0]],["negative",["f",-0.0]],["literal",["s","1.0 user text"]]]]') =>
  `{"tree":["d",[["metadata",${metadata}],["revision",["i","3"]],["activity",${activity}]]]}`;

describe("native typed host wire", () => {
  it("preserves Python float lexemes when recovering canonical metadata", () => {
    const source = new UltraNativeHostTreeWire(manifest('["t",[]]'));
    expect(source.json("metadata")).toBe('{"gain":1.0,"literal":"1.0 user text","negative":-0.0}');
    expect(source.value("metadata").literal).toBe("1.0 user text");
  });
  it("retains tuple/list/int/float/blob distinctions in unchanged host fields", () => {
    const original = new UltraNativeHostTreeWire(manifest('["t",[["i","1"],["f",1.0],["x","' + "a".repeat(64) + '"]]]'));
    for (const wire of [
      '["l",[["i","1"],["f",1.0],["x","' + "a".repeat(64) + '"]]]',
      '["t",[["f",1.0],["f",1.0],["x","' + "a".repeat(64) + '"]]]',
      '["t",[["i","1"],["f",1.0],["x","' + "b".repeat(64) + '"]]]',
    ]) {
      const changed = new UltraNativeHostTreeWire(manifest(wire));
      expect(() => original.unchanged(changed)).toThrow(/typed host/);
    }
  });
  it("allows dictionary insertion order without allowing value or tuple rewrites", () => {
    const a = new UltraNativeHostTreeWire(manifest('["d",[["α",["f",1.0]],["b",["i","2"]]]]'));
    const b = new UltraNativeHostTreeWire(manifest('["d",[["b",["i","2"]],["α",["f",1.0]]]]'));
    expect(() => a.unchanged(b)).not.toThrow();
    const c = new UltraNativeHostTreeWire(manifest('["d",[["b",["i","2"]],["α",["f",1]]]]'));
    expect(() => a.unchanged(c)).toThrow(/typed host/);
  });
});
