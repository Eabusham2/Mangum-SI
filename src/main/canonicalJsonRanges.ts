/** Exact byte spans over ALREADY validated UTF8 JSON under actual admission.
 * No payload decoding, normalization, field reserialization or source grant.
 */
export interface JsonByteRange { start: number; end: number }
const space = (value: number | undefined) => value === 32 || value === 9 || value === 10 || value === 13;
function nonspace(body: Buffer, position: number, end: number): number {
  while (position < end && space(body[position])) position++;
  return position;
}
function stringEnd(body: Buffer, start: number, end: number): number {
  if (body[start] !== 34) throw new Error("Exact JSON key/string span has no opening quote.");
  let escaped = false;
  for (let position = start + 1; position < end; position++) {
    const byte = body[position]!;
    if (escaped) escaped = false;
    else if (byte === 92) escaped = true;
    else if (byte === 34) return position + 1;
  }
  throw new Error("Exact JSON string span ended before its closing quote.");
}
function valueEnd(body: Buffer, start: number, end: number): number {
  if (start >= end) throw new Error("Exact JSON value span is empty.");
  if (body[start] === 34) return stringEnd(body, start, end);
  if (body[start] === 123 || body[start] === 91) {
    let depth = 0;
    for (let position = start; position < end; position++) {
      const byte = body[position]!;
      if (byte === 34) position = stringEnd(body, position, end) - 1;
      else if (byte === 123 || byte === 91) depth++;
      else if (byte === 125 || byte === 93) { if (--depth === 0) return position + 1; }
    }
    throw new Error("Exact JSON container span ended before its closing boundary.");
  }
  let position = start;
  while (position < end && !space(body[position]) && ![44, 125, 93].includes(body[position]!)) position++;
  if (position === start) throw new Error("Exact JSON scalar span is empty.");
  return position;
}
function bounds(body: Buffer, range?: JsonByteRange): JsonByteRange {
  const value = range ?? { start: 0, end: body.length };
  if (!Buffer.isBuffer(body) || !Number.isSafeInteger(value.start) || !Number.isSafeInteger(value.end) ||
      value.start < 0 || value.end > body.length || value.start >= value.end) throw new Error("Exact JSON byte range is invalid.");
  return value;
}

export function canonicalObjectFieldRange(body: Buffer, name: string, range?: JsonByteRange): JsonByteRange | undefined {
  const { start, end } = bounds(body, range);
  let position = nonspace(body, start, end), selected: JsonByteRange | undefined;
  if (body[position++] !== 123) throw new Error("Exact JSON field lookup needs an object boundary.");
  position = nonspace(body, position, end);
  if (body[position] === 125) return undefined;
  while (position < end) {
    const keyEnd = stringEnd(body, position, end);
    const key: unknown = JSON.parse(body.subarray(position, keyEnd).toString("utf8"));
    position = nonspace(body, keyEnd, end);
    if (body[position++] !== 58) throw new Error("Exact JSON field has no colon boundary.");
    position = nonspace(body, position, end);
    const finish = valueEnd(body, position, end);
    if (key === name) {
      if (selected) throw new Error("Exact JSON source repeats the selected field.");
      selected = { start: position, end: finish };
    }
    position = nonspace(body, finish, end);
    if (body[position] === 125) {
      if (nonspace(body, position + 1, end) !== end) throw new Error("Exact JSON object has trailing source bytes.");
      return selected;
    }
    if (body[position++] !== 44) throw new Error("Exact JSON object has no separator boundary.");
    position = nonspace(body, position, end);
  }
  throw new Error("Exact JSON object source ended before its closing boundary.");
}

export function* canonicalArrayValueRanges(body: Buffer, range: JsonByteRange): Generator<JsonByteRange> {
  const { start, end } = bounds(body, range);
  let position = nonspace(body, start, end);
  if (body[position++] !== 91) throw new Error("Exact JSON element lookup needs an array boundary.");
  position = nonspace(body, position, end);
  if (body[position] === 93) return;
  while (position < end) {
    const finish = valueEnd(body, position, end);
    yield { start: position, end: finish };
    position = nonspace(body, finish, end);
    if (body[position] === 93) {
      if (nonspace(body, position + 1, end) !== end) throw new Error("Exact JSON array has trailing source bytes.");
      return;
    }
    if (body[position++] !== 44) throw new Error("Exact JSON array has no separator boundary.");
    position = nonspace(body, position, end);
  }
  throw new Error("Exact JSON array source ended before its closing boundary.");
}

type ChatRootSpans = Readonly<Record<"turnReceipt" | "humanMessage" | "message" | "trace", JsonByteRange>>;

/** Advisory only for the guarded synchronous host proof. Any uncertainty
 * keeps the original ordered single-key error checks. */
export function tryCanonicalChatRootSpans(body: Buffer): ChatRootSpans | undefined {
  try {
    const { start, end } = bounds(body);
    let position = nonspace(body, start, end);
    if (body[position++] !== 123) return;
    position = nonspace(body, position, end);
    let turnReceipt: JsonByteRange | undefined, humanMessage: JsonByteRange | undefined;
    let message: JsonByteRange | undefined, trace: JsonByteRange | undefined;
    while (position < end) {
      const keyEnd = stringEnd(body, position, end);
      const key: unknown = JSON.parse(body.subarray(position, keyEnd).toString("utf8"));
      position = nonspace(body, keyEnd, end);
      if (body[position++] !== 58) return;
      position = nonspace(body, position, end);
      const finish = valueEnd(body, position, end);
      if (key === "turnReceipt") {
        if (turnReceipt) return;
        turnReceipt = { start: position, end: finish };
      } else if (key === "humanMessage") {
        if (humanMessage) return;
        humanMessage = { start: position, end: finish };
      } else if (key === "message") {
        if (message) return;
        message = { start: position, end: finish };
      } else if (key === "trace") {
        if (trace) return;
        trace = { start: position, end: finish };
      }
      position = nonspace(body, finish, end);
      if (body[position] === 125) {
        if (!turnReceipt || !humanMessage || !message || !trace || nonspace(body, position + 1, end) !== end) return;
        return { turnReceipt, humanMessage, message, trace };
      }
      if (body[position++] !== 44) return;
      position = nonspace(body, position, end);
    }
  } catch {
    // Do not reorder or normalize a legacy parser/selected-field failure.
    return;
  }
}
