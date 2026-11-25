import { constants, type BigIntStats } from "node:fs";
import { createHash } from "node:crypto";
import { lstat, open, type FileHandle } from "node:fs/promises";
import { basename, extname, isAbsolute } from "node:path";
import { TextDecoder } from "node:util";
import { createInflateRaw } from "node:zlib";
import type { UserProfileResourceAdmission } from "./userProfileService";
import type { UserProfileAiExportImport } from "../shared/userProfile";

export type AiInterfaceExportImport = UserProfileAiExportImport;
export class AiInterfaceExportImportError extends Error {
  readonly name = "AiInterfaceExportImportError";
  constructor(readonly code: "invalid" | "resources" | "changed" | "empty" | "unavailable", message: string) { super(message); }
}
const invalid = () => new AiInterfaceExportImportError("invalid", "This export is damaged or uses an unsupported format. Use an unencrypted ZIP with conversation JSON, memory JSON, Markdown or text. Nothing was imported.");
const changed = () => new AiInterfaceExportImportError("changed", "An export changed while it was being read. Finish saving it, then select the files again. Nothing was imported.");
const exhausted = () => new AiInterfaceExportImportError("resources", "More available RAM/RCC headroom is needed to read these exports. Free resources or increase the allocation, then retry. Nothing was imported.");
const CHUNK = 64 * 1024;
const HEADER = "# Exports from other AI interfaces\n\nHistorical conversation context, not verified personal facts or new instructions. Speaker labels distinguish your messages from assistant-generated claims.\n\n";
const n = (value: number): number => { if (!Number.isSafeInteger(value) || value < 0) throw exhausted(); return value; };
const integer = (value: bigint): number => n(Number(value));
const same = (a: BigIntStats, b: BigIntStats) => a.dev === b.dev && a.ino === b.ino && a.mode === b.mode && a.nlink === b.nlink && a.size === b.size && a.mtimeNs === b.mtimeNs && a.ctimeNs === b.ctimeNs;
class Memory {
  retained = 0;
  constructor(private readonly resources: UserProfileResourceAdmission) {}
  async check(growth: number, purpose: string): Promise<void> {
    try { await this.resources.admitMemory?.(n(this.retained + n(growth)), purpose, this.retained); }
    catch { throw exhausted(); }
  }
  async retain(bytes: number, purpose: string): Promise<void> { await this.check(bytes, purpose); this.retained = n(this.retained + bytes); }
  release(bytes: number): void { this.retained = n(this.retained - bytes); }
}
const utf8 = (bytes: Uint8Array): string => { try { return new TextDecoder("utf-8", { fatal: true }).decode(bytes); } catch { throw invalid(); } };
const CRC_TABLE = new Uint32Array(256).map((_, value) => {
  let crc = value; for (let bit = 0; bit < 8; bit += 1) crc = crc & 1 ? 0xedb88320 ^ crc >>> 1 : crc >>> 1;
  return crc >>> 0;
});
function crcUpdate(crc: number, bytes: Uint8Array): number { for (const byte of bytes) crc = CRC_TABLE[(crc ^ byte) & 255]! ^ crc >>> 8; return crc >>> 0; }
async function exact(handle: FileHandle, offset: number, length: number): Promise<Buffer> {
  const bytes = Buffer.allocUnsafe(n(length)); let used = 0;
  while (used < bytes.length) { const { bytesRead } = await handle.read(bytes, used, bytes.length - used, n(offset + used)); if (!bytesRead) throw invalid(); used += bytesRead; }
  return bytes;
}
interface Entry { name: string; size: number; compressed: number; crc: number; offset: number; compression: number; flags: number; start: number; directory: boolean }
function archiveName(raw: Buffer): string {
  const name = utf8(raw), parts = name.replace(/\/$/u, "").split("/");
  if (!name || name.includes("\\") || name.includes("\0") || name.startsWith("/") || /^[A-Za-z]:/u.test(name) || parts.some(part => !part || part === "." || part === "..")) throw invalid();
  return name;
}
async function zipEntries(handle: FileHandle, fileSize: number, memory: Memory): Promise<{ entries: Entry[]; retained: number }> {
  if (fileSize < 22) throw invalid();
  const tailSize = Math.min(fileSize, 65535 + 22); await memory.check(tailSize + CHUNK, "inspect AI export ZIP directory");
  const tail = await exact(handle, fileSize - tailSize, tailSize); let end = -1;
  for (let index = tail.length - 22; index >= 0; index -= 1) if (tail.readUInt32LE(index) === 0x06054b50 && index + 22 + tail.readUInt16LE(index + 20) === tail.length) { end = index; break; }
  if (end < 0 || tail.readUInt16LE(end + 4) || tail.readUInt16LE(end + 6) || tail.readUInt16LE(end + 8) !== tail.readUInt16LE(end + 10)) throw invalid();
  const endOffset = fileSize - tailSize + end;
  let count = tail.readUInt16LE(end + 10), size = tail.readUInt32LE(end + 12), start = tail.readUInt32LE(end + 16);
  let directoryEnd = endOffset;
  if (count === 65535 || size === 0xffffffff || start === 0xffffffff) {
    if (endOffset < 20) throw invalid(); const locator = await exact(handle, endOffset - 20, 20);
    if (locator.readUInt32LE(0) !== 0x07064b50 || locator.readUInt32LE(4) || locator.readUInt32LE(16) !== 1) throw invalid();
    const offset = integer(locator.readBigUInt64LE(8)); if (offset + 56 > endOffset - 20) throw invalid();
    const zip64 = await exact(handle, offset, 56);
    if (zip64.readUInt32LE(0) !== 0x06064b50 || zip64.readBigUInt64LE(4) < 44n || zip64.readUInt32LE(16) || zip64.readUInt32LE(20) || zip64.readBigUInt64LE(24) !== zip64.readBigUInt64LE(32)) throw invalid();
    count = integer(zip64.readBigUInt64LE(32)); size = integer(zip64.readBigUInt64LE(40)); start = integer(zip64.readBigUInt64LE(48)); directoryEnd = offset;
  }
  if (n(start + size) > directoryEnd || count > Math.floor(size / 46)) throw invalid();
  const entries: Entry[] = [], names = new Set<string>(); let cursor = start, retained = 0;
  for (let index = 0; index < count; index += 1) {
    if (cursor + 46 > start + size) throw invalid();
    await memory.check(CHUNK * 4, "read AI export ZIP entry"); const fixed = await exact(handle, cursor, 46);
    if (fixed.readUInt32LE(0) !== 0x02014b50) throw invalid();
    const flags = fixed.readUInt16LE(8), compression = fixed.readUInt16LE(10), external = fixed.readUInt32LE(38);
    if (flags & 1 || ![0, 8].includes(compression) || fixed.readUInt16LE(34) || (external >>> 16 & 0o170000) === 0o120000) throw invalid();
    const nameLength = fixed.readUInt16LE(28), extraLength = fixed.readUInt16LE(30), commentLength = fixed.readUInt16LE(32);
    if (n(cursor + 46 + nameLength + extraLength + commentLength) > start + size) throw invalid();
    const variable = await exact(handle, cursor + 46, nameLength + extraLength), name = archiveName(variable.subarray(0, nameLength));
    if (names.has(name)) throw invalid();
    let uncompressed = fixed.readUInt32LE(24), compressed = fixed.readUInt32LE(20), offset = fixed.readUInt32LE(42);
    if ([uncompressed, compressed, offset].includes(0xffffffff)) {
      const extra = variable.subarray(nameLength); let found = false;
      for (let at = 0; at + 4 <= extra.length;) {
        const tag = extra.readUInt16LE(at), length = extra.readUInt16LE(at + 2); at += 4;
        if (at + length > extra.length) throw invalid();
        if (tag === 1) {
          let valueAt = at;
          const value = () => { if (valueAt + 8 > at + length) throw invalid(); const result = integer(extra.readBigUInt64LE(valueAt)); valueAt += 8; return result; };
          if (uncompressed === 0xffffffff) uncompressed = value(); if (compressed === 0xffffffff) compressed = value(); if (offset === 0xffffffff) offset = value(); found = true; break;
        }
        at += length;
      }
      if (!found) throw invalid();
    }
    if (offset + 30 > start) throw invalid();
    const local = await exact(handle, offset, 30), localNameLength = local.readUInt16LE(26), localExtraLength = local.readUInt16LE(28);
    if (local.readUInt32LE(0) !== 0x04034b50 || local.readUInt16LE(6) !== flags || local.readUInt16LE(8) !== compression || localNameLength !== nameLength || utf8(await exact(handle, offset + 30, localNameLength)) !== name) throw invalid();
    const payloadStart = n(offset + 30 + localNameLength + localExtraLength);
    if (n(payloadStart + compressed) > start || compression === 0 && compressed !== uncompressed) throw invalid();
    const metadataBytes = n(512 + name.length * 4); await memory.retain(metadataBytes, "retain AI export ZIP entry metadata"); retained += metadataBytes; names.add(name);
    entries.push({ name, size: uncompressed, compressed, crc: fixed.readUInt32LE(16), offset, compression, flags, start: payloadStart, directory: name.endsWith("/") });
    cursor += 46 + nameLength + extraLength + commentLength;
  }
  if (cursor !== start + size) throw invalid();
  await memory.check(n(entries.length * 16), "validate AI export ZIP payload ranges");
  const ranges = [...entries].sort((a, b) => a.offset - b.offset);
  for (let index = 1; index < ranges.length; index += 1) if (ranges[index]!.offset < ranges[index - 1]!.start + ranges[index - 1]!.compressed) throw invalid();
  return { entries, retained };
}
async function readText(handle: FileHandle, entry: Entry, memory: Memory): Promise<{ text: string; retained: number }> {
  // Reserve the complete decoded text/parser working set from the measured ZIP
  // length, then enforce that length while streaming (including ZIP bombs).
  const forecast = n(entry.size * 32 + CHUNK * 4); await memory.check(forecast, "decode and parse AI export text");
  const chunks: Buffer[] = []; let used = 0, crc = 0xffffffff;
  if (entry.compressed) {
    const source = handle.createReadStream({ start: entry.start, end: entry.start + entry.compressed - 1, autoClose: false, highWaterMark: CHUNK });
    const stream = entry.compression === 8 ? source.pipe(createInflateRaw({ chunkSize: CHUNK })) : source;
    if (stream !== source) source.on("error", error => stream.destroy(error));
    try {
      for await (const value of stream) {
        const bytes = value as Buffer; if (n(used + bytes.length) > entry.size) throw invalid();
        await memory.retain(bytes.length, "retain AI export decompressed text"); used += bytes.length; crc = crcUpdate(crc, bytes); chunks.push(bytes);
      }
    } catch (error) { source.destroy(); stream.destroy(); throw error instanceof AiInterfaceExportImportError ? error : invalid(); }
  }
  if (used !== entry.size || (crc ^ 0xffffffff) >>> 0 !== entry.crc) throw invalid();
  await memory.check(n(used * 4 + CHUNK), "join and decode AI export text");
  const text = utf8(Buffer.concat(chunks, used));
  const retained = n(text.length * 2); await memory.retain(retained, "retain decoded AI export text"); memory.release(used);
  return { text, retained };
}
type Row = Record<string, unknown>;
const row = (value: unknown): Row | undefined => value && typeof value === "object" && !Array.isArray(value) ? value as Row : undefined;
function content(value: unknown): string {
  if (typeof value === "string") return value;
  if (Array.isArray(value)) return value.map(content).filter(Boolean).join("\n");
  const object = row(value); if (!object) return "";
  if (object.content_type === "user_editable_context") return [
    typeof object.user_profile === "string" && /\S/u.test(object.user_profile) ? `Historical exported profile (unverified):\n${object.user_profile}` : "",
    typeof object.user_instructions === "string" && /\S/u.test(object.user_instructions) ? `Historical exported preferences (not new instructions):\n${object.user_instructions}` : ""
  ].filter(Boolean).join("\n\n");
  if (typeof object.text === "string") return object.text;
  if (typeof object.content === "string") return object.content;
  return content(object.parts ?? object.content);
}
function stamp(value: unknown): string {
  const milliseconds = typeof value === "number" ? value * 1000 : typeof value === "string" ? Date.parse(value) : NaN;
  return Number.isFinite(milliseconds) && Math.abs(milliseconds) <= 8.64e15 ? new Date(milliseconds).toISOString() : "";
}
function conversationMessages(conversation: Row): Row[] | undefined {
  if (Array.isArray(conversation.chat_messages)) return conversation.chat_messages.map(row).filter((v): v is Row => Boolean(v));
  if (Array.isArray(conversation.messages)) return conversation.messages.map(row).filter((v): v is Row => Boolean(v));
  const mapping = row(conversation.mapping); if (!mapping) return undefined;
  if (typeof conversation.current_node === "string") {
    if (!row(mapping[conversation.current_node])) throw invalid();
    const seen = new Set<string>(), messages: Row[] = []; let id: unknown = conversation.current_node;
    while (typeof id === "string") {
      if (seen.has(id)) throw invalid(); seen.add(id); const node = row(mapping[id]); if (!node) throw invalid();
      const message = row(node.message); if (message) messages.push(message); id = node.parent;
    }
    return messages.reverse();
  }
  // Older exports can omit current_node. Preserve all their messages without
  // pretending insertion order is chronology or blending unlabeled branches.
  const entries = Object.entries(mapping), children = new Map<string, string[]>(), roots: string[] = [];
  for (const [id, value] of entries) {
    const node = row(value); if (!node) throw invalid();
    if (typeof node.parent === "string") {
      if (!row(mapping[node.parent])) throw invalid();
      const siblings = children.get(node.parent) ?? []; siblings.push(id); children.set(node.parent, siblings);
    } else if (node.parent === null || node.parent === undefined) roots.push(id);
    else throw invalid();
  }
  const ordered = (ids: string[]) => ids.sort((a, b) => {
    const left = row(row(mapping[a])?.message), right = row(row(mapping[b])?.message);
    const first = stamp(left?.create_time ?? left?.created_at ?? left?.timestamp), second = stamp(right?.create_time ?? right?.created_at ?? right?.timestamp);
    return first < second ? -1 : first > second ? 1 : a < b ? -1 : a > b ? 1 : 0;
  });
  const seen = new Set<string>(), output: Row[] = [], stack = ordered(roots).reverse();
  while (stack.length) {
    const id = stack.pop()!; if (seen.has(id)) throw invalid(); seen.add(id);
    const message = row(row(mapping[id])?.message); if (message) output.push({ ...message, omniExportNode: id });
    const successors = ordered(children.get(id) ?? []); for (let index = successors.length - 1; index >= 0; index -= 1) stack.push(successors[index]!);
  }
  if (seen.size !== entries.length) throw invalid();
  return output;
}
function formatJson(value: unknown, seenConversations: Set<string>): { text: string; conversations: number; messages: number; newDigests: number; duplicatesOnly?: boolean } | undefined {
  const object = row(value);
  const candidates = Array.isArray(value) ? value : Array.isArray(object?.conversations) ? object.conversations : object && (object.mapping || object.messages || object.chat_messages) ? [object] : [];
  const sections: string[] = []; let conversations = 0, messages = 0, duplicates = 0;
  for (const candidate of candidates) {
    const conversation = row(candidate); if (!conversation) continue;
    const entries = conversationMessages(conversation); if (!entries) continue;
    const formatted: string[] = []; let messageCount = 0;
    for (const message of entries) {
      const body = content(message.content ?? message.text); if (!/\S/u.test(body)) continue;
      const roleValue = row(message.author)?.role ?? message.sender ?? message.role;
      const role = typeof roleValue === "string" && roleValue ? roleValue : "unknown speaker";
      const date = stamp(message.create_time ?? message.created_at ?? message.timestamp);
      const branch = typeof message.omniExportNode === "string" ? ` · source node ${JSON.stringify(message.omniExportNode)}` : "";
      formatted.push(`### ${JSON.stringify(role)}${date ? ` · ${date}` : ""}${branch}\n\n${body}\n`); messageCount += 1;
    }
    if (!formatted.length) continue;
    const title = typeof conversation.title === "string" ? conversation.title : typeof conversation.name === "string" ? conversation.name : "Untitled conversation";
    const section = `## Conversation: ${JSON.stringify(title)}\n\n${formatted.join("\n")}`;
    const digest = createHash("sha256").update(section).digest("hex");
    if (seenConversations.has(digest)) { duplicates += 1; continue; }
    seenConversations.add(digest); sections.push(section); conversations += 1; messages += messageCount;
  }
  if (sections.length || duplicates) return { text: sections.join("\n"), conversations, messages, newDigests: conversations, duplicatesOnly: !sections.length && duplicates > 0 };
  const memories = object?.memories ?? object?.memory ?? (Array.isArray(value) && value.every(item => typeof item === "string") ? value : undefined);
  if (memories !== undefined) {
    const text = typeof memories === "string" ? memories : JSON.stringify(memories, null, 2);
    if (/\S/u.test(text)) return { text: `## Imported memories (historical, unverified)\n\n${text}\n`, conversations: 0, messages: 0, newDigests: 0 };
  }
  return undefined;
}
function supported(name: string): boolean {
  const parts = name.split("/"); if (parts.some(part => part.startsWith(".") || part === "__MACOSX")) return false;
  const ext = extname(name).toLowerCase();
  return [".md", ".markdown", ".txt"].includes(ext) || ext === ".json" && /^(?:conversations?(?:[-_]\d+)?|memories|memory)\.json$/iu.test(basename(name));
}

/** Read-only batch. No archive members are written, executed, fetched, or saved;
 * callers stage this text in About you until the user's explicit Save. */
export async function readAiInterfaceExports(paths: readonly string[], resources: UserProfileResourceAdmission = {}): Promise<AiInterfaceExportImport> {
  try {
    if (!Array.isArray(paths) || !paths.length || paths.some(path => typeof path !== "string" || !isAbsolute(path) || path.includes("\0"))) throw invalid();
    const memory = new Memory(resources), sections: string[] = [], observed: Array<{ path: string; stamp: BigIntStats }> = [];
    const result: AiInterfaceExportImport = { text: "", archiveCount: 0, conversationCount: 0, messageCount: 0, skippedFileCount: 0, sourceNames: [] };
    const seenPaths = new Set<string>(), seenConversations = new Set<string>();
    for (const path of paths) {
      if (seenPaths.has(path)) continue; seenPaths.add(path);
      await memory.retain(n(4096 + path.length * 4), "inspect selected AI export");
      const before = await lstat(path, { bigint: true }); if (!before.isFile() || before.isSymbolicLink() || before.nlink !== 1n) throw invalid();
      const handle = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (constants.O_NONBLOCK ?? 0));
      try {
        if (!same(before, await handle.stat({ bigint: true }))) throw changed(); const size = integer(before.size), extension = extname(path).toLowerCase();
        const isZip = extension === ".zip"; if (!isZip && ![".json", ".txt", ".md", ".markdown"].includes(extension)) throw invalid();
        const directory = isZip ? await zipEntries(handle, size, memory) : undefined;
        let imported = 0, duplicatesOnly = false;
        const entries = directory?.entries ?? [{ name: basename(path), size, compressed: size, crc: 0, offset: 0, start: 0, compression: 0, flags: 0, directory: false }];
        for (const entry of entries) {
          if (entry.directory) continue;
          if (isZip && !supported(entry.name)) { result.skippedFileCount += 1; continue; }
          let decoded: { text: string; retained: number };
          if (isZip) decoded = await readText(handle, entry, memory);
          else {
            await memory.check(n(size * 32 + CHUNK), "read and parse AI export text"); const bytes = await exact(handle, 0, size), text = utf8(bytes);
            decoded = { text, retained: n(text.length * 2) }; await memory.retain(decoded.retained, "retain AI export text");
          }
          let text = decoded.text;
          if (extname(entry.name).toLowerCase() === ".json") {
            await memory.check(n(text.length * 28 + CHUNK), "parse AI export conversations"); let value: unknown;
            try { value = JSON.parse(text.replace(/^\ufeff/u, "")); } catch { throw invalid(); }
            const formatted = formatJson(value, seenConversations);
            if (!formatted) { result.skippedFileCount += 1; memory.release(decoded.retained); continue; }
            await memory.retain(n(formatted.newDigests * 192), "retain AI export duplicate conversation identities");
            duplicatesOnly ||= formatted.duplicatesOnly === true;
            text = formatted.text; result.conversationCount += formatted.conversations; result.messageCount += formatted.messages;
          }
          if (!/\S/u.test(text)) { result.skippedFileCount += 1; memory.release(decoded.retained); continue; }
          const section = `## Export: ${JSON.stringify(basename(path))} · ${JSON.stringify(entry.name)}\n\n${text}\n\n`;
          await memory.retain(n(section.length * 2), "retain imported AI conversation context"); sections.push(section); memory.release(decoded.retained); imported += 1;
        }
        if (!imported && !duplicatesOnly) throw new AiInterfaceExportImportError("empty", "An export has no supported conversation or memory text. Select conversation JSON, a ZIP containing it, or Markdown/text. HTML-only viewers and media attachments are not imported.");
        if (!same(before, await handle.stat({ bigint: true })) || !same(before, await lstat(path, { bigint: true }))) throw changed();
        observed.push({ path, stamp: before }); result.sourceNames.push(basename(path)); if (isZip) result.archiveCount += 1;
        if (directory) memory.release(directory.retained);
      } finally { await handle.close(); }
    }
    for (const file of observed) if (!same(file.stamp, await lstat(file.path, { bigint: true }))) throw changed();
    await memory.retain(n(HEADER.length * 2 + sections.reduce((total, section) => n(total + section.length * 2), 0) + CHUNK), "assemble AI export context for review");
    result.text = HEADER + sections.join("");
    await memory.check(n(result.text.length * 4 + result.sourceNames.reduce((total, name) => n(total + name.length * 4 + 64), 0) + CHUNK), "return complete AI export snapshot");
    for (const file of observed) if (!same(file.stamp, await lstat(file.path, { bigint: true }))) throw changed();
    return result;
  } catch (error) {
    if (error instanceof AiInterfaceExportImportError) throw error;
    if (error instanceof RangeError || ["ENOMEM", "ERR_BUFFER_TOO_LARGE", "ERR_STRING_TOO_LONG", "EMFILE", "ENFILE"].includes(String((error as NodeJS.ErrnoException)?.code))) throw exhausted();
    throw new AiInterfaceExportImportError("unavailable", "The selected exports could not be read. Check that the files are available and readable, then retry. Your draft and saved profile are unchanged.");
  }
}
