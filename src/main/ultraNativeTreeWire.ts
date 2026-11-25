/** Native Store tree comparison without erasing float/int/tuple/byte tags.
 * JavaScript parse/stringify cannot recover Python's 1.0, -0.0 or large ints.
 */
class NumberWire { constructor(readonly wire: string) {} }
type Value = null | boolean | string | NumberWire | Value[] | Map<string, Value>;
const compare = (a: string, b: string): number => {
  const left = Array.from(a, char => char.codePointAt(0)!), right = Array.from(b, char => char.codePointAt(0)!);
  for (let index = 0; index < Math.min(left.length, right.length); index += 1) if (left[index] !== right[index]) return left[index]! - right[index]!;
  return left.length - right.length;
};

function parse(text: string): Value {
  JSON.parse(text);
  let offset = 0, count = 0;
  const space = (): void => { while (offset < text.length && /\s/.test(text[offset]!)) offset += 1; };
  const quoted = (): string => {
    const start = offset++;
    while (offset < text.length) {
      const char = text[offset++];
      if (char === "\\") offset += 1;
      else if (char === '"') return JSON.parse(text.slice(start, offset));
    }
    throw new Error("Native Store wire string is incomplete.");
  };
  const value = (depth: number): Value => {
    if (depth > 128 || ++count > 4_000_000) throw new Error("Native Store wire exceeds its admitted metadata bounds.");
    space();
    if (text[offset] === '"') return quoted();
    if (text[offset] === "{") {
      offset += 1; space(); const fields = new Map<string, Value>();
      while (text[offset] !== "}") {
        const key = quoted(); space(); offset += 1;
        if (fields.has(key)) throw new Error("Native Store wire has duplicate fields.");
        fields.set(key, value(depth + 1)); space();
        if (text[offset] !== ",") break;
        offset += 1; space();
      }
      offset += 1; return fields;
    }
    if (text[offset] === "[") {
      offset += 1; space(); const values: Value[] = [];
      while (text[offset] !== "]") {
        values.push(value(depth + 1)); space();
        if (text[offset] !== ",") break;
        offset += 1;
      }
      offset += 1; return values;
    }
    const start = offset;
    while (offset < text.length && !/[\s,}\]]/.test(text[offset]!)) offset += 1;
    const wire = text.slice(start, offset);
    if (wire === "null") return null;
    if (wire === "true" || wire === "false") return wire === "true";
    if (!Number.isFinite(Number(wire))) throw new Error("Native Store wire has a nonfinite number.");
    return new NumberWire(wire);
  };
  const result = value(0); space();
  if (offset !== text.length) throw new Error("Native Store wire has trailing metadata.");
  return result;
}

function dictionary(node: Value): Map<string, Value> {
  if (!Array.isArray(node) || node.length !== 2 || node[0] !== "d" || !Array.isArray(node[1])) throw new Error("Native host needs a typed dictionary.");
  const fields = new Map<string, Value>();
  for (const pair of node[1]) {
    if (!Array.isArray(pair) || pair.length !== 2 || typeof pair[0] !== "string" || fields.has(pair[0])) throw new Error("Native host has duplicate typed fields.");
    fields.set(pair[0], pair[1]!);
  }
  return fields;
}

function typed(node: Value, json = false): string {
  if (!Array.isArray(node) || !node.length || typeof node[0] !== "string") throw new Error("Native host has no typed node.");
  const [tag, item] = node;
  if (tag === "n" && node.length === 1) return json ? "null" : '["n"]';
  if (node.length !== 2) throw new Error("Native host has unclosed typed fields.");
  if (tag === "d") {
    const fields = dictionary(node), keys = [...fields.keys()].sort(compare);
    return json ? `{${keys.map(key => `${JSON.stringify(key)}:${typed(fields.get(key)!, true)}`).join(",")}}` :
      `["d",[${keys.map(key => `[${JSON.stringify(key)},${typed(fields.get(key)!)}]`).join(",")}]]`;
  }
  if ((tag === "l" || tag === "t") && Array.isArray(item)) {
    const values = `[${item.map(field => typed(field, json)).join(",")}]`;
    return json ? values : `[${JSON.stringify(tag)},${values}]`;
  }
  let wire: string;
  if (tag === "i" && typeof item === "string" && /^(?:0|-?[1-9][0-9]*)$/.test(item)) wire = json ? item : JSON.stringify(item);
  else if (tag === "f" && item instanceof NumberWire) wire = item.wire;
  else if (tag === "s" && typeof item === "string" || tag === "b" && typeof item === "boolean") wire = JSON.stringify(item);
  else if (tag === "x" && typeof item === "string" && /^[a-f0-9]{64}$/.test(item) && !json) wire = JSON.stringify(item);
  else throw new Error("Native JSON metadata cannot decode a byte/unknown typed node.");
  return json ? wire : `[${JSON.stringify(tag)},${wire}]`;
}

export class UltraNativeHostTreeWire {
  private readonly fields: Map<string, Value>;
  constructor(manifestText: string) {
    const manifest = parse(manifestText);
    if (!(manifest instanceof Map) || !manifest.has("tree")) throw new Error("Native Store manifest has no source-owned tree.");
    this.fields = dictionary(manifest.get("tree")!);
  }
  json(name: string): string {
    const value = this.fields.get(name);
    if (value === undefined) throw new Error("Native Store metadata field is absent.");
    return typed(value, true);
  }
  value(name: string): any { return JSON.parse(this.json(name)); }
  integer(name: string): number {
    const item = this.fields.get(name);
    if (!Array.isArray(item) || item.length !== 2 || item[0] !== "i" || typeof item[1] !== "string" ||
        !Number.isSafeInteger(Number(item[1]))) throw new Error("Native host frontier requires its exact safe integer tag.");
    return Number(item[1]);
  }
  unchanged(other: UltraNativeHostTreeWire): void {
    const keys = [...this.fields.keys()].sort(compare), next = [...other.fields.keys()].sort(compare);
    if (JSON.stringify(keys) !== JSON.stringify(next)) throw new Error("Metadata-only Stop changed host schema.");
    for (const key of keys) if (!["metadata", "revision"].includes(key) && typed(this.fields.get(key)!) !== typed(other.fields.get(key)!)) {
      throw new Error(`Metadata-only Stop changed typed host state: ${key}.`);
    }
  }
}
