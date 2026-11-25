/** Fake streamed transport and temporary bytes only; no real network or brain import. */
import { createHash } from "node:crypto";
import { mkdtemp, readFile, readdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { downloadNativeBrainBundle } from "../src/main/nativeBrainUrlImport";
import type { BrainStorageOperationHooks, BrainStorageProgressUpdate } from "../src/main/brainStorageOperations";
let root: string;
beforeEach(async () => { root = await mkdtemp(join(tmpdir(), "omni-url-import-")); });
afterEach(async () => { await rm(root, { recursive: true, force: true }); });
const sha = (value: string) => createHash("sha256").update(value).digest("hex");
function setup(response: Response, controller = new AbortController()) {
  const checkpoint = vi.fn(async (_update?: BrainStorageProgressUpdate) => undefined), checkDisk = vi.fn(async (_directory: string, _bytes: number) => ({}));
  return { root, fetch: vi.fn(async () => response), validateFinalUrl: vi.fn(async () => undefined),
    operation: { signal: controller.signal, checkpoint, checkDisk } as unknown as BrainStorageOperationHooks,
    checkpoint, checkDisk };
}
it("streams actual bytes and checksum through the owned storage progress before native validation", async () => {
  const deps = setup(new Response("archive-fixture-bytes", { headers: { "content-length": "21" } }));
  const result = await downloadNativeBrainBundle({ url: "https://example.org/brain.omni", expectedSha256: sha("archive-fixture-bytes") }, deps);
  expect(await readFile(result.path, "utf8")).toBe("archive-fixture-bytes");
  expect(deps.validateFinalUrl).toHaveBeenCalledOnce();
  expect(deps.checkpoint).toHaveBeenLastCalledWith(expect.objectContaining({ phase: "verifying-download", logicalBytesCompleted: 21, logicalBytesTotal: 21 }));
  expect(deps.checkDisk).toHaveBeenCalled();
});
it("reports unknown decoded totals honestly rather than trusting compressed wire Content-Length", async () => {
  const deps = setup(new Response("decoded bytes", { headers: { "content-encoding": "gzip", "content-length": "2" } }));
  const result = await downloadNativeBrainBundle({ url: "https://example.org/download" }, deps);
  expect(await readFile(result.path, "utf8")).toBe("decoded bytes");
  expect(deps.checkpoint.mock.calls.some(([value]) => (value as { phase: string; logicalBytesTotal: number }).phase === "downloading" && (value as { logicalBytesTotal: number }).logicalBytesTotal === 0)).toBe(true);
});
it("removes failed spools on checksum or declared-length mismatch without calling them imported", async () => {
  await expect(downloadNativeBrainBundle({ url: "https://example.org/bad", expectedSha256: "a".repeat(64) }, setup(new Response("bytes")))).rejects.toThrow("checksum");
  expect(await readdir(root)).toEqual([]);
  await expect(downloadNativeBrainBundle({ url: "https://example.org/bad" }, setup(new Response("bytes", { headers: { "content-length": "90" } })))).rejects.toThrow("byte length");
  expect(await readdir(root)).toEqual([]);
});
it("stops a pending streamed read promptly and removes only its own partial spool", async () => {
  const controller = new AbortController(), cancelled = vi.fn(); let pull!: () => void;
  const stream = new ReadableStream<Uint8Array>({ pull() { pull?.(); return new Promise<void>(() => {}); }, cancel: cancelled });
  const deps = setup(new Response(stream), controller);
  const reachedRead = new Promise<void>(resolve => { pull = resolve; });
  const promise = downloadNativeBrainBundle({ url: "https://example.org/pending" }, deps);
  await reachedRead; controller.abort(new Error("Stop import"));
  await expect(promise).rejects.toThrow("Stop import"); expect(cancelled).toHaveBeenCalled();
  expect(await readdir(root)).toEqual([]);
});
it("rejects unsafe schemes, malformed checksums and refused final URLs without publishing a spool", async () => {
  const deps = setup(new Response("unused"));
  await expect(downloadNativeBrainBundle({ url: "file:///private/brain.omni" }, deps)).rejects.toThrow("HTTP");
  await expect(downloadNativeBrainBundle({ url: "https://example.org/brain", expectedSha256: "bad" }, deps)).rejects.toThrow("64");
  expect(deps.fetch).not.toHaveBeenCalled();
  deps.validateFinalUrl.mockRejectedValueOnce(new Error("private redirect rejected"));
  await expect(downloadNativeBrainBundle({ url: "https://example.org/brain" }, deps)).rejects.toThrow("private redirect");
  expect(await readdir(root)).toEqual([]);
});
it("readmits a large chunk that crosses the previously checked byte window", async () => {
  const large = new Uint8Array(5 * 1024 * 1024);
  const response = new Response(new ReadableStream<Uint8Array>({ start(controller) {
    controller.enqueue(new Uint8Array([1])); controller.enqueue(large); controller.close();
  } }));
  const deps = setup(response);
  const result = await downloadNativeBrainBundle({ url: "https://example.org/large-chunk" }, deps);
  const spoolChecks = deps.checkDisk.mock.calls.filter(([directory]) => directory !== root);
  expect(spoolChecks.map(([, bytes]) => bytes)).toEqual([4 * 1024 * 1024, large.byteLength]);
  expect((await readFile(result.path)).length).toBe(large.byteLength + 1);
});
