import { TransportLineBuffer } from "./transportLineBuffer";

/** Keep only the possible delimiter prefix (at most three ASCII characters)
 * for the next search. Pending bounds include it until the delimiter closes. */
class LocalTeacherFrameBuffer {
  private readonly frame = new TransportLineBuffer();
  private suffix = "";
  get pendingBytes(): number { return this.frame.pendingBytes + this.suffix.length; }
  *push(decoded: string): Generator<{ text: string; bytes: number }> {
    const input = this.suffix + decoded, delimiter = /\r?\n\r?\n/g;
    let cursor = 0, match: RegExpExecArray | null;
    this.suffix = "";
    while ((match = delimiter.exec(input))) {
      const rest = input.slice(cursor, match.index), bytes = this.frame.pendingBytes + Buffer.byteLength(rest);
      cursor = delimiter.lastIndex;
      yield { text: this.frame.take(rest), bytes };
    }
    const rest = input.slice(cursor);
    const length = rest.endsWith("\r\n\r") ? 3 : rest.endsWith("\r\n") || rest.endsWith("\n\r") ? 2
      : rest.endsWith("\r") || rest.endsWith("\n") ? 1 : 0;
    this.suffix = rest.slice(rest.length - length);
    if (rest.length > length) this.frame.append(rest.slice(0, rest.length - length));
  }
  take(tail: string): string {
    const text = this.frame.take(this.suffix + tail);
    this.suffix = "";
    return text;
  }
}

/** Raw llama-server completion deltas, not a chat/template or console parser. */
export class LocalTeacherSse {
  private readonly decoder = new TextDecoder("utf-8", { fatal: true });
  private readonly framing?: LocalTeacherFrameBuffer;
  private pending = "";
  private terminal?: Record<string, unknown>;
  private bytes = 0;
  constructor(private readonly maximumContent: number, private readonly maximumFrame: number,
    private readonly append: (bytes: Buffer) => Promise<void>, acceleratedFraming = false) {
    if (acceleratedFraming) this.framing = new LocalTeacherFrameBuffer();
  }
  get contentBytes(): number { return this.bytes; }
  private *baselineFrames(decoded: string): Generator<{ text: string; bytes: number }> {
    this.pending += decoded;
    for (;;) {
      const match = /\r?\n\r?\n/.exec(this.pending); if (!match) break;
      const event = this.pending.slice(0, match.index); this.pending = this.pending.slice(match.index + match[0].length);
      yield { text: event, bytes: Buffer.byteLength(event) };
    }
  }
  async push(chunk: Uint8Array): Promise<void> {
    const decoded = this.decoder.decode(chunk, { stream: true });
    for (const frame of this.framing ? this.framing.push(decoded) : this.baselineFrames(decoded)) {
      if (frame.bytes > this.maximumFrame) throw new Error("Teacher SSE frame exceeds the admitted parse envelope.");
      const event = frame.text;
      const parts = event.split(/\r?\n/).filter(line => line.startsWith("data:")).map(line => line.slice(5).replace(/^ /, ""));
      if (!parts.length) continue;
      if (this.terminal) throw new Error("Teacher emitted data after its terminal completion frame.");
      const data = JSON.parse(parts.join("\n")) as Record<string, unknown>;
      if (!data || Array.isArray(data) || data.error || typeof data.content !== "string" || typeof data.stop !== "boolean")
        throw new Error("Teacher SSE content/terminal schema is invalid.");
      if (data.truncated === true) throw new Error("Teacher reported a truncated prompt/context; no clipped example is eligible.");
      // Current verified llama-server streaming final frames have no content.
      // Refuse an aggregate/unknown variant instead of duplicating its answer.
      if (data.stop && data.content !== "") throw new Error("Teacher terminal-content semantics are unsupported; no content was guessed or stripped.");
      for (const point of data.content) if (point.length === 1 && point.charCodeAt(0) >= 0xd800 && point.charCodeAt(0) <= 0xdfff)
        throw new Error("Teacher emitted invalid Unicode; no replacement bytes were learned.");
      const bytes = Buffer.from(data.content);
      if (this.bytes + bytes.length > this.maximumContent) throw new Error("Teacher output exceeded its explicit byte envelope; retained prefix is not a complete source.");
      await this.append(bytes); this.bytes += bytes.length;
      if (data.stop) this.terminal = data;
    }
    if ((this.framing?.pendingBytes ?? Buffer.byteLength(this.pending)) > this.maximumFrame)
      throw new Error("Teacher SSE frame exceeds the admitted parse envelope.");
  }
  finish(): Record<string, unknown> {
    const tail = this.decoder.decode();
    this.pending += this.framing ? this.framing.take(tail) : tail;
    if (this.pending.trim()) throw new Error("Teacher SSE ended with an incomplete frame.");
    if (!this.terminal || !this.bytes) throw new Error("Teacher did not provide complete nonempty generated content.");
    return this.terminal;
  }
}
