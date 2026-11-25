/** Targeted JSON value replacement without changing native numeric lexemes.
 * Python checkpoint hashes distinguish 1.0 from 1; parse/stringify is unsafe.
 * Replacements address structural paths, never arbitrary user text matches.
 */
export function rewriteNativeJsonValues(text: string, replacements: ReadonlyMap<string, string>): string {
  JSON.parse(text); // Full JSON syntax validation before positional traversal.
  const edits: Array<{ start: number; end: number; value: string }> = [];
  const found = new Set<string>();
  let cursor = 0;
  const whitespace = (): void => { while (cursor < text.length && /\s/.test(text[cursor]!)) cursor += 1; };
  const string = (): string => {
    const start = cursor++;
    while (cursor < text.length) {
      const char = text[cursor++];
      if (char === "\\") cursor += 1;
      else if (char === '"') return JSON.parse(text.slice(start, cursor)) as string;
    }
    throw new Error("Native JSON has an incomplete string.");
  };
  const value = (path: string[]): void => {
    whitespace();
    const start = cursor;
    if (text[cursor] === "{") {
      cursor += 1; whitespace(); const keys = new Set<string>();
      while (text[cursor] !== "}") {
        const key = string();
        if (keys.has(key)) throw new Error("Native JSON contains duplicate keys.");
        keys.add(key); whitespace(); cursor += 1; value([...path, key]); whitespace();
        if (text[cursor] !== ",") break;
        cursor += 1; whitespace();
      }
      cursor += 1;
    } else if (text[cursor] === "[") {
      cursor += 1; whitespace(); let index = 0;
      while (text[cursor] !== "]") {
        value([...path, String(index++)]); whitespace();
        if (text[cursor] !== ",") break;
        cursor += 1;
      }
      cursor += 1;
    } else if (text[cursor] === '"') string();
    else while (cursor < text.length && !/[\s,}\]]/.test(text[cursor]!)) cursor += 1;
    const key = JSON.stringify(path), replacement = replacements.get(key);
    if (replacement !== undefined) { JSON.parse(replacement); edits.push({ start, end: cursor, value: replacement }); found.add(key); }
  };
  value([]); whitespace();
  if (cursor !== text.length || found.size !== replacements.size) throw new Error("Native JSON replacement path is unavailable.");
  const sorted = edits.sort((a, b) => a.start - b.start);
  for (let index = 1; index < sorted.length; index += 1) if (sorted[index]!.start < sorted[index - 1]!.end) throw new Error("Native JSON replacement paths overlap.");
  for (const edit of sorted.reverse()) text = text.slice(0, edit.start) + edit.value + text.slice(edit.end);
  return text;
}

/** Remove one top-level field while preserving native numeric/string bytes. */
export function omitNativeJsonObjectMember(text: string, member: string): string {
  rewriteNativeJsonValues(text, new Map()); // Full syntax and duplicate-key guard.
  let cursor = 0;
  const whitespace = (): void => { while (/\s/.test(text[cursor] ?? "") && cursor < text.length) cursor += 1; };
  const quoted = (): string => {
    const start = cursor++;
    while (cursor < text.length) {
      const char = text[cursor++];
      if (char === "\\") cursor += 1;
      else if (char === '"') return JSON.parse(text.slice(start, cursor));
    }
    throw new Error("Native JSON string is incomplete.");
  };
  const value = (): void => {
    whitespace();
    if (text[cursor] === '"') { quoted(); return; }
    if (text[cursor] === "{" || text[cursor] === "[") {
      const closing = text[cursor++] === "{" ? "}" : "]";
      whitespace();
      while (text[cursor] !== closing) {
        if (closing === "}") { quoted(); whitespace(); cursor += 1; }
        value(); whitespace();
        if (text[cursor] !== ",") break;
        cursor += 1; whitespace();
      }
      cursor += 1; return;
    }
    while (cursor < text.length && !/[\s,}\]]/.test(text[cursor]!)) cursor += 1;
  };
  whitespace();
  if (text[cursor++] !== "{") throw new Error("Native JSON field omission requires an object.");
  const fields: string[] = []; let removed = false;
  whitespace();
  while (text[cursor] !== "}") {
    const start = cursor, key = quoted(); whitespace(); cursor += 1; value();
    const end = cursor;
    if (key === member) removed = true;
    else fields.push(text.slice(start, end));
    whitespace();
    if (text[cursor] !== ",") break;
    cursor += 1; whitespace();
  }
  if (!removed) throw new Error("Native JSON field omission path is unavailable.");
  return `{${fields.join(",")}}`;
}

/** Canonical selected native JSON without rounding numbers or changing 1.0.
 * The independently saved descriptor uses Python's sorted, compact UTF-8 JSON.
 * Parsing and then stringifying its parent metadata cannot recover that wire
 * identity. Only this selected member is returned, never a scanned directory.
 */
export function canonicalNativeJsonValues(text: string, paths: readonly (readonly string[])[]): ReadonlyMap<string, string> {
  JSON.parse(text);
  const targets = new Set(paths.map(path => JSON.stringify(path)));
  const matches = (path: readonly string[]): boolean => targets.has(JSON.stringify(path));
  let cursor = 0, nodes = 0;
  const selected = new Map<string, string>();
  const whitespace = (): void => { while (/\s/.test(text[cursor] ?? "") && cursor < text.length) cursor += 1; };
  const quoted = (): string => {
    const start = cursor++;
    while (cursor < text.length) {
      const char = text[cursor++];
      if (char === "\\") cursor += 1;
      else if (char === '"') return JSON.parse(text.slice(start, cursor)) as string;
    }
    throw new Error("Native JSON string is incomplete.");
  };
  const compare = (left: string, right: string): number => {
    const a = Array.from(left, char => char.codePointAt(0)!), b = Array.from(right, char => char.codePointAt(0)!);
    for (let index = 0; index < Math.min(a.length, b.length); index += 1) if (a[index] !== b[index]) return a[index]! - b[index]!;
    return a.length - b.length;
  };
  const value = (depth: number, path: string[] = []): string => {
    if (depth > 128 || ++nodes > 1_000_000) throw new Error("Native JSON exceeds its admitted closed metadata bounds.");
    whitespace();
    if (text[cursor] === '"') return JSON.stringify(quoted());
    if (text[cursor] === "{") {
      cursor += 1; whitespace(); const fields = new Map<string, string>();
      while (text[cursor] !== "}") {
        const key = quoted(); whitespace(); cursor += 1;
        if (fields.has(key)) throw new Error("Native JSON contains duplicate keys.");
        const next = [...path, key], encoded = value(depth + 1, next); fields.set(key, encoded);
        if (matches(next)) selected.set(JSON.stringify(next), encoded);
        whitespace(); if (text[cursor] !== ",") break;
        cursor += 1; whitespace();
      }
      cursor += 1;
      return `{${[...fields.keys()].sort(compare).map(key => `${JSON.stringify(key)}:${fields.get(key)}`).join(",")}}`;
    }
    if (text[cursor] === "[") {
      cursor += 1; whitespace(); const items: string[] = [];
      while (text[cursor] !== "]") {
        const next = [...path, String(items.length)], encoded = value(depth + 1, next);
        items.push(encoded); if (matches(next)) selected.set(JSON.stringify(next), encoded);
        whitespace();
        if (text[cursor] !== ",") break;
        cursor += 1;
      }
      cursor += 1; return `[${items.join(",")}]`;
    }
    const start = cursor;
    while (cursor < text.length && !/[\s,}\]]/.test(text[cursor]!)) cursor += 1;
    return text.slice(start, cursor);
  };
  whitespace();
  if (text[cursor] !== "{") throw new Error("Native selected metadata requires an object.");
  value(0); whitespace();
  if (cursor !== text.length || selected.size !== targets.size) throw new Error("Native selected metadata field is absent.");
  return selected;
}

export function canonicalNativeJsonMember(text: string, member: string | readonly string[]): string {
  const path = typeof member === "string" ? [member] : [...member];
  return canonicalNativeJsonValues(text, [path]).get(JSON.stringify(path))!;
}
