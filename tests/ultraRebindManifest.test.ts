/** Bounded metadata transport only; no engine or neural owners. */
import { createHash } from "node:crypto";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { afterEach, expect, it, vi } from "vitest";
import { consumeUltraRebindManifest, type UltraRebindFileManifest } from "../src/main/ultraRebindManifest";
const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function fixture(lines: string[], suffix = "\n") {
  const root = await mkdtemp(join(tmpdir(), "omni-native-file-transport-")); roots.push(root);
  const raw = Buffer.from(lines.join("\n") + suffix), path = ".ultra-stage-receipt.jsonl" as const;
  await writeFile(join(root, path), raw);
  const descriptor: UltraRebindFileManifest = { path, bytes: raw.length, sha256: createHash("sha256").update(raw).digest("hex"), entries: lines.length };
  return { root, descriptor };
}

it("consumes a multi-chunk inventory with one bounded entry at a time, then retires only transport", async () => {
  const lines = Array.from({ length: 2000 }, (_, index) => JSON.stringify({ path: `retained/${String(index).padStart(6, "0")}`, bytes: index, sha256: "a".repeat(64) }));
  const { root, descriptor } = await fixture(lines), admit = vi.fn();
  await writeFile(join(root, "brain.json"), "must remain");
  const visit = vi.fn(async (value: any) => String(value.path));
  const result = await consumeUltraRebindManifest(root, descriptor, visit, { admit });
  expect(descriptor.bytes).toBeGreaterThan(65536); expect(result.names.size).toBe(2000); expect(visit).toHaveBeenCalledTimes(2000);
  expect(admit).toHaveBeenCalledWith(expect.any(Number), expect.stringContaining("streamed transport"));
  await result.dispose();
  await expect(readFile(join(root, descriptor.path))).rejects.toMatchObject({ code: "ENOENT" });
  expect(await readFile(join(root, "brain.json"), "utf8")).toBe("must remain");
});

it("rejects bad order, missing newline, oversized entries and a changed SHA", async () => {
  for (const [lines, suffix] of [[['{"path":"b"}', '{"path":"a"}'], "\n"], [['{"path":"a"}'], ""],
    [[JSON.stringify({ path: "a".repeat(300000) })], "\n"]] as Array<[string[], string]>) {
    const { root, descriptor } = await fixture(lines, suffix);
    await expect(consumeUltraRebindManifest(root, descriptor, async (value: any) => value.path, {})).rejects.toThrow();
    expect((await readFile(join(root, descriptor.path))).length).toBe(descriptor.bytes);
  }
  const { root, descriptor } = await fixture(['{"path":"a"}']); descriptor.sha256 = "f".repeat(64);
  await expect(consumeUltraRebindManifest(root, descriptor, async (value: any) => value.path, {})).rejects.toThrow(/seal/);
});

it("stops a cancelled stream without consuming or retiring remaining entries", async () => {
  const { root, descriptor } = await fixture(Array.from({ length: 10000 }, (_, index) => JSON.stringify({ path: String(index).padStart(8, "0") })));
  const controller = new AbortController(), visited: string[] = [];
  await expect(consumeUltraRebindManifest(root, descriptor, async (value: any) => {
    visited.push(value.path); controller.abort(new Error("copy cancelled")); return value.path;
  }, { signal: controller.signal })).rejects.toThrow("copy cancelled");
  expect(visited).toHaveLength(1);
  expect((await readFile(join(root, descriptor.path))).length).toBe(descriptor.bytes);
});
