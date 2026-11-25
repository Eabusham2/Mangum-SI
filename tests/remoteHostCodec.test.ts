import { describe, expect, it } from "vitest";
import { decodeRemoteHostValue, encodeRemoteHostValue } from "../src/shared/remoteHostCodec";
describe("bounded structured remote IPC codec", () => {
  it("roundtrips packet bytes and preserves normal JSON/undefined without mutating input", () => {
    const value = { sessionId: "inert-capture", data: new Uint8Array([0, 1, 127, 255]), nested: [false, null, { optional: undefined }] };
    const decoded = decodeRemoteHostValue(JSON.parse(JSON.stringify(encodeRemoteHostValue(value))));
    expect(decoded).toEqual(value);
    expect((decoded as typeof value).data).toBeInstanceOf(Uint8Array);
    expect((decoded as typeof value).data).not.toBe(value.data);
    expect(encodeRemoteHostValue({ ordinary: ["a", 5] })).toEqual({ ordinary: ["a", 5] });
  });
  it("escapes literal user tag-shaped objects instead of reinterpreting them", () => {
    const value = { literal: { $omniRemote: "bytes-v1", base64: "AQ==" }, custom: { $omniRemote: "my-custom-mode" } };
    expect(decodeRemoteHostValue(JSON.parse(JSON.stringify(encodeRemoteHostValue(value))))).toEqual(value);
  });
  it("rejects malformed base64, unknown tags, duplicate escaped keys and prototype keys", () => {
    for (const value of [
      { $omniRemote: "bytes-v1", base64: "AQ" }, { $omniRemote: "bytes-v1", base64: "AB==" },
      { $omniRemote: "bytes-v1", base64: "AQ==", extra: true }, { $omniRemote: "unknown" },
      { $omniRemote: "object-v1", entries: [["same", 1], ["same", 2]] },
      { $omniRemote: "object-v1", entries: [["__proto__", {}]] }, JSON.parse('{"constructor":1}'),
    ]) expect(() => decodeRemoteHostValue(value)).toThrow(/invalid/);
  });
  it("bounds binary allocation, depth, text and node count before uncontrolled decoding", () => {
    expect(() => decodeRemoteHostValue({ $omniRemote: "bytes-v1", base64: "AAAA" }, { maximumDecodedBytes: 1 })).toThrow();
    expect(() => encodeRemoteHostValue(new Uint8Array(3), { maximumDecodedBytes: 2 })).toThrow();
    expect(() => encodeRemoteHostValue({ a: { b: 1 } }, { maximumDepth: 1 })).toThrow();
    expect(() => encodeRemoteHostValue([1, 2, 3], { maximumNodes: 2 })).toThrow();
    expect(() => encodeRemoteHostValue("long", { maximumTextBytes: 2 })).toThrow();
    const cyclic: unknown[] = []; cyclic.push(cyclic); expect(() => encodeRemoteHostValue(cyclic)).toThrow();
    expect(() => encodeRemoteHostValue(Number.NaN)).toThrow();
  });
});
