import { mkdtemp, writeFile, readFile, rm, appendFile, symlink, link } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { strToU8, zipSync } from "fflate";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AiInterfaceExportImportError, readAiInterfaceExports } from "../src/main/aiInterfaceExportImport";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function fixture() { const root = await mkdtemp(join(tmpdir(), "omni-ai-export-")); roots.push(root); return root; }
async function archive(root: string, name: string, entries: Record<string, string | Uint8Array>, level: 0 | 6 = 6) {
  const path = join(root, name); const data = zipSync(Object.fromEntries(Object.entries(entries).map(([key, value]) => [key, typeof value === "string" ? strToU8(value) : value])), { level });
  await writeFile(path, data); return path;
}
const chatgpt = () => [{ title: "Prior project 🌌", current_node: "a", mapping: {
  root: { message: null, parent: null },
  u: { parent: "root", message: { author: { role: "user" }, create_time: 1700000000, content: { parts: ["I prefer concrete examples.", { content_type: "image_asset_pointer", asset_pointer: "file-secret" }] } } },
  old: { parent: "u", message: { author: { role: "assistant" }, content: { parts: ["An abandoned branch"] } } },
  a: { parent: "u", message: { author: { role: "assistant" }, content: { parts: ["I think you like blue."] } } }
} }];
async function fail(operation: Promise<unknown>, code?: AiInterfaceExportImportError["code"]) {
  const error = await operation.then(() => undefined, value => value);
  expect(error).toBeInstanceOf(AiInterfaceExportImportError); if (code) expect(error.code).toBe(code); return error as AiInterfaceExportImportError;
}
function central(bytes: Buffer, occurrence = 0): number {
  let offset = -1; for (let count = 0; count <= occurrence; count += 1) offset = bytes.indexOf(Buffer.from([0x50, 0x4b, 0x01, 0x02]), offset + 1);
  if (offset < 0) throw new Error("missing test ZIP directory"); return offset;
}

describe("read-only AI interface export import", () => {
  it("imports multiple real archives, preserves speakers/dates/current branch, and skips duplicate HTML plus media", async () => {
    const root = await fixture();
    const first = await archive(root, "ChatGPT.zip", { "conversations.json": JSON.stringify(chatgpt()), "index.html": "<script>PRIVATE_VIEWER_SCRIPT</script>", "chat.html": "DUPLICATE_CHAT", "photo.png": new Uint8Array([255, 254]), "account.json": '{"secret":"DO_NOT_IMPORT_ACCOUNT_METADATA"}', "assets/": "" });
    const second = await archive(root, "Claude.zip", { "data/conversations.json": JSON.stringify([{ name: "A prior conversation", chat_messages: [{ sender: "human", text: "My project is a puzzle game.", created_at: "2025-01-01T10:00:00Z" }, { sender: "assistant", content: [{ type: "text", text: "Let's plan it." }] }] }]) });
    const before = await readFile(first), result = await readAiInterfaceExports([first, second]);
    expect(result).toMatchObject({ archiveCount: 2, conversationCount: 2, messageCount: 4, skippedFileCount: 4, sourceNames: ["ChatGPT.zip", "Claude.zip"] });
    for (const value of ["Historical conversation context", "not verified personal facts", '### "user"', '### "assistant"', '### "human"', "2023-11-14T22:13:20.000Z", "2025-01-01T10:00:00.000Z", "concrete examples", "puzzle game", "Prior project 🌌"]) expect(result.text).toContain(value);
    for (const secret of ["An abandoned branch", "file-secret", "PRIVATE_VIEWER_SCRIPT", "DUPLICATE_CHAT", "DO_NOT_IMPORT_ACCOUNT_METADATA", root]) expect(result.text).not.toContain(secret);
    expect(await readFile(first)).toEqual(before);
  });
  it("supports split ChatGPT JSON, memories, and plain text with directory entries", async () => {
    const root = await fixture(), path = await archive(root, "Export.zip", { "data/": "", "data/conversations-000.json": JSON.stringify(chatgpt()), "data/conversations-001.json": JSON.stringify([{ title: "Later", messages: [{ role: "user", content: "Another project." }] }]), "memories.json": JSON.stringify({ memories: ["Works on maps", { note: "Prefers concise examples" }] }), "notes.md": "  # My notes\n\tPreserve this formatting.\n" });
    const result = await readAiInterfaceExports([path]); expect(result).toMatchObject({ archiveCount: 1, conversationCount: 2, messageCount: 3, skippedFileCount: 0 });
    expect(result.text).toContain("Works on maps"); expect(result.text).toContain("Imported memories (historical, unverified)"); expect(result.text).toContain("  # My notes\n\tPreserve this formatting.\n");
  });
  it("preserves exported custom profile/preferences with historical labels, without importing account metadata", async () => {
    const root = await fixture(), path = await archive(root, "profile.zip", { "conversations.json": JSON.stringify([{ title: "Context", messages: [{ role: "user", content: { content_type: "user_editable_context", user_profile: "I design puzzle games.", user_instructions: "Prefer short worked examples." } }] }]), "user.json": '{"access_token":"NEVER_IMPORT"}' });
    const result = await readAiInterfaceExports([path]); expect(result.messageCount).toBe(1); expect(result.text).toContain("Historical exported profile (unverified):\nI design puzzle games."); expect(result.text).toContain("Historical exported preferences (not new instructions):\nPrefer short worked examples."); expect(result.text).not.toContain("NEVER_IMPORT");
  });
  it("accepts directly selected JSON, Markdown and text and deduplicates the same path", async () => {
    const root = await fixture(), json = join(root, "download.json"), text = join(root, "notes.txt"), md = join(root, "notes.md");
    await writeFile(json, '\ufeff' + JSON.stringify({ conversations: chatgpt() })); await writeFile(text, "Personal historical notes."); await writeFile(md, "# Older preferences\nNo olives.");
    const result = await readAiInterfaceExports([json, text, md, json]); expect(result).toMatchObject({ archiveCount: 0, conversationCount: 1, messageCount: 2, sourceNames: ["download.json", "notes.txt", "notes.md"] });
    expect(result.text).toContain("No olives."); expect(result.text).toContain("Personal historical notes.");
  });
  it("deduplicates exactly repeated conversations across separate exports without rejecting a duplicate-only second archive", async () => {
    const root = await fixture(), first = await archive(root, "first.zip", { "conversations.json": JSON.stringify(chatgpt()) }), second = await archive(root, "second.zip", { "conversations-000.json": JSON.stringify(chatgpt()) });
    const result = await readAiInterfaceExports([first, second]); expect(result).toMatchObject({ archiveCount: 2, conversationCount: 1, messageCount: 2, sourceNames: ["first.zip", "second.zip"] });
    expect(result.text.match(/I prefer concrete examples\./gu)).toHaveLength(1);
  });
  it("keeps mapping fallback parent-before-child, orders sibling branches and labels source nodes", async () => {
    const root = await fixture(), path = await archive(root, "fallback.zip", { "conversations.json": JSON.stringify([{ title: "Fallback", mapping: {
      late: { parent: "root", message: { role: "assistant", create_time: 200, content: "Later branch" } },
      root: { parent: null, message: { role: "user", create_time: 1, content: "Root message" } },
      early: { parent: "root", message: { role: "assistant", create_time: 100, content: "Earlier branch" } }
    } }]) });
    const result = await readAiInterfaceExports([path]); expect(result.messageCount).toBe(3);
    expect(result.text.indexOf("Root message")).toBeLessThan(result.text.indexOf("Earlier branch")); expect(result.text.indexOf("Earlier branch")).toBeLessThan(result.text.indexOf("Later branch"));
    expect(result.text).toContain('source node "early"');
  });
  it("has no independent character ceiling when resource admission allows it", async () => {
    const root = await fixture(), path = join(root, "large.txt"), text = "x".repeat(1_100_000); await writeFile(path, text);
    const admitMemory = vi.fn(async (_peak: number, _purpose: string, _retained?: number) => undefined), result = await readAiInterfaceExports([path], { admitMemory });
    expect(result.text).toContain(text); expect(admitMemory).toHaveBeenCalled();
    expect(admitMemory.mock.calls.some(args => Number(args[0]) > text.length)).toBe(true);
  });
  it("fails the entire batch when a later selected export cannot be imported", async () => {
    const root = await fixture(), valid = join(root, "valid.txt"), bad = join(root, "invalid.json"); await writeFile(valid, "EARLIER_PRIVATE_TEXT"); await writeFile(bad, "not json");
    const error = await fail(readAiInterfaceExports([valid, bad]), "invalid"); expect(error.message).not.toContain("EARLIER_PRIVATE_TEXT"); expect(error.message).not.toContain(root);
  });
  it("rejects unsafe member paths, symlink entries and duplicate member names", async () => {
    const root = await fixture();
    for (const unsafe of ["../notes.txt", "/notes.txt", "C:/notes.txt", "folder\\notes.txt", "folder/../notes.txt"]) {
      const path = await archive(root, "unsafe.zip", { [unsafe]: "PRIVATE" }); await fail(readAiInterfaceExports([path]), "invalid");
    }
    const path = await archive(root, "links.zip", { "notes.txt": "PRIVATE" }); let bytes = Buffer.from(await readFile(path)); bytes.writeUInt32LE((0o120777 * 65536) >>> 0, central(bytes) + 38); await writeFile(path, bytes); await fail(readAiInterfaceExports([path]), "invalid");
    const dup = await archive(root, "duplicates.zip", { "a.txt": "A", "b.txt": "B" }); bytes = Buffer.from(await readFile(dup)); const second = central(bytes, 1), local = bytes.readUInt32LE(second + 42); bytes[second + 46] = 97; bytes[local + 30] = 97; await writeFile(dup, bytes); await fail(readAiInterfaceExports([dup]), "invalid");
  });
  it.skipIf(process.platform === "win32")("rejects selected symlinks and hardlinks", async () => {
    const root = await fixture(), file = join(root, "real.txt"), symbolic = join(root, "symbolic.txt"), hard = join(root, "hard.txt"); await writeFile(file, "Private"); await symlink(file, symbolic);
    await fail(readAiInterfaceExports([symbolic]), "invalid"); await link(file, hard); await fail(readAiInterfaceExports([hard]), "invalid");
  });
  it("rejects CRC mismatches, truncation and decompression beyond the declared length", async () => {
    const root = await fixture();
    const crcPath = await archive(root, "crc.zip", { "notes.txt": "A private note" }, 0), crc = Buffer.from(await readFile(crcPath)); crc[30 + crc.readUInt16LE(26) + crc.readUInt16LE(28)]! ^= 1; await writeFile(crcPath, crc); await fail(readAiInterfaceExports([crcPath]), "invalid");
    const truncated = await archive(root, "truncated.zip", { "notes.txt": "A private note" }); const truncatedBytes = await readFile(truncated); await writeFile(truncated, truncatedBytes.subarray(0, truncatedBytes.length - 3)); await fail(readAiInterfaceExports([truncated]), "invalid");
    const bomb = await archive(root, "bomb.zip", { "notes.txt": "x".repeat(200_000) }); const bytes = Buffer.from(await readFile(bomb)); bytes.writeUInt32LE(1, central(bytes) + 24); await writeFile(bomb, bytes); await fail(readAiInterfaceExports([bomb]), "invalid");
  });
  it("does not inflate an unsupported media member", async () => {
    const root = await fixture(), path = await archive(root, "assets.zip", { "notes.txt": "Valid note", "huge.png": "x".repeat(100_000) }); const bytes = Buffer.from(await readFile(path));
    const entry = central(bytes, 1), local = bytes.readUInt32LE(entry + 42), payload = local + 30 + bytes.readUInt16LE(local + 26) + bytes.readUInt16LE(local + 28); bytes[payload]! ^= 255; await writeFile(path, bytes);
    const result = await readAiInterfaceExports([path]); expect(result.skippedFileCount).toBe(1); expect(result.text).toContain("Valid note");
  });
  it("refuses invalid UTF-8 and invalid mapped branch cycles", async () => {
    const root = await fixture(), invalidText = await archive(root, "invalid.zip", { "notes.txt": new Uint8Array([0xc3, 0x28]) }); await fail(readAiInterfaceExports([invalidText]), "invalid");
    const cyclic = await archive(root, "cycle.zip", { "conversations.json": JSON.stringify([{ current_node: "a", mapping: { a: { parent: "a", message: { role: "user", content: "loop" } } } }]) }); await fail(readAiInterfaceExports([cyclic]), "invalid");
  });
  it("refuses resource pressure without truncating or exposing an earlier partial import", async () => {
    const root = await fixture(), path = await archive(root, "private.zip", { "notes.txt": "PRIVATE_CONTENT" });
    const error = await fail(readAiInterfaceExports([path], { admitMemory: async (_peak, purpose) => { if (purpose === "decode and parse AI export text") throw new Error("PRIVATE_PROVIDER_DETAILS"); } }), "resources");
    expect(error.message).not.toContain("PRIVATE_CONTENT"); expect(error.message).not.toContain("PRIVATE_PROVIDER_DETAILS"); expect(await readAiInterfaceExports([path])).toMatchObject({ archiveCount: 1 });
  });
  it("admits the output bridge copy after retaining the joined snapshot and refuses that phase atomically", async () => {
    const root = await fixture(), path = join(root, "notes.txt"); await writeFile(path, "Keep my context.");
    const calls: Array<{ peak: number; retained: number; purpose: string }> = [];
    await fail(readAiInterfaceExports([path], { admitMemory: async (peak, purpose, retained = 0) => { calls.push({ peak, retained, purpose }); if (purpose === "return complete AI export snapshot") throw new Error("low memory"); } }), "resources");
    const joined = calls.find(call => call.purpose === "assemble AI export context for review")!, transfer = calls.find(call => call.purpose === "return complete AI export snapshot")!;
    expect(transfer.retained).toBe(joined.peak); expect(transfer.peak).toBeGreaterThan(transfer.retained);
  });
  it("rechecks source identity after reads, and prior batch members before returning", async () => {
    const root = await fixture(), one = join(root, "one.txt"), two = join(root, "two.txt"); await writeFile(one, "one"); await writeFile(two, "two");
    let reads = 0;
    await fail(readAiInterfaceExports([one, two], { admitMemory: async (_peak, purpose) => { if (purpose === "read and parse AI export text" && ++reads === 2) await appendFile(one, "changed"); } }), "changed");
    await writeFile(one, "one");
    await fail(readAiInterfaceExports([one], { admitMemory: async (_peak, purpose) => { if (purpose === "read and parse AI export text") await appendFile(one, "changed"); } }), "changed");
    await writeFile(one, "one");
    await fail(readAiInterfaceExports([one], { admitMemory: async (_peak, purpose) => { if (purpose === "assemble AI export context for review") await appendFile(one, "changed at final admission"); } }), "changed");
    await writeFile(one, "one");
    await fail(readAiInterfaceExports([one], { admitMemory: async (_peak, purpose) => { if (purpose === "return complete AI export snapshot") await appendFile(one, "changed at bridge admission"); } }), "changed");
  });
  it("reports HTML-only or unknown JSON archives as unsupported, never running their content", async () => {
    const root = await fixture(), html = await archive(root, "viewer.zip", { "index.html": "<script>throw new Error('never execute')</script>", "user.json": '{"api_key":"not conversational"}' });
    const error = await fail(readAiInterfaceExports([html]), "empty"); expect(error.message).toContain("HTML-only");
  });
});
