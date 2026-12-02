/** Frames decoded UTF-8 without re-reading the previous fragments on every
 * chunk. Callers own decoding, cancellation, and their existing wire limits. */
export class TransportLineBuffer {
  private slabs: string[] = [];
  private tail = "";
  private tailBytes = 0;
  pendingBytes = 0;

  *push(decoded: string): Generator<{ text: string; bytes: number }> {
    let cursor = 0, newline: number;
    while ((newline = decoded.indexOf("\n", cursor)) >= 0) {
      const suffix = decoded.slice(cursor, newline);
      const bytes = this.pendingBytes + Buffer.byteLength(suffix);
      const text = this.take(suffix);
      cursor = newline + 1;
      yield { text, bytes };
    }
    if (cursor < decoded.length) this.append(decoded.slice(cursor));
  }

  append(text: string): void {
    const bytes = Buffer.byteLength(text);
    this.pendingBytes += bytes;
    if (bytes >= 8192) {
      this.compactTail();
      this.slabs.push(text);
      return;
    }
    this.tail += text;
    this.tailBytes += bytes;
    if (this.tailBytes >= 8192) this.compactTail();
  }

  private compactTail(): void {
    if (!this.tail) return;
    // TextDecoder supplies whole Unicode scalars. Compact small ropes once
    // instead of retaining a node for every tiny network chunk or recounting
    // all prior UTF-8 bytes on each append.
    this.slabs.push(Buffer.from(this.tail, "utf8").toString("utf8"));
    this.tail = "";
    this.tailBytes = 0;
  }

  take(suffix = ""): string {
    const text = this.slabs.length ? this.slabs.join("") + this.tail + suffix : this.tail + suffix;
    this.slabs = [];
    this.tail = "";
    this.tailBytes = this.pendingBytes = 0;
    return text;
  }
}
