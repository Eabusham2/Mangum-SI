import * as files from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import type { IncomingMessage, ServerResponse } from "node:http";
import { afterEach, expect, it, vi } from "vitest";
import { MobileGateway } from "../src/main/mobileGateway";

vi.mock("node:fs/promises", async original => ({ ...await original<typeof import("node:fs/promises")>() }));

const roots: string[] = [];
afterEach(async () => { vi.restoreAllMocks(); for (const root of roots.splice(0)) await files.rm(root, { recursive: true, force: true }); });
async function invoke(chunks: Buffer[], options: { shortWrites?: boolean; refuseAfter?: number; zeroWrite?: boolean } = {}) {
  const root = await files.mkdtemp(join(tmpdir(), "omni-mobile-write-contract-")); roots.push(root);
  let diskReads = 0; const received: Buffer[] = [];
  const rawOpen = files.open;
  if (options.shortWrites || options.zeroWrite) vi.spyOn(files, "open").mockImplementation(async (...args: Parameters<typeof files.open>) => {
    const file = await rawOpen(...args); const rawWrite = file.write.bind(file);
    file.write = (async (buffer: Uint8Array, offset: number, length: number) => options.zeroWrite
      ? { bytesWritten: 0, buffer } : rawWrite(buffer, offset, Math.min(7, length))) as typeof file.write;
    return file;
  });
  const repository = { root, get: async () => ({ readiness: { state: "ready" }, config: { architectureChoice: "standard" } }) };
  const service = { ingestPaths: async (_owner: string, paths: string[]) => { received.push(await files.readFile(paths[0]!)); return []; } };
  const gateway = new MobileGateway(repository as never, service as never, {} as never, () => false, async () => {
    diskReads++;
    return { diskTotalBytes: 256 * 1024 ** 3, diskFreeBytes: diskReads > (options.refuseAfter ?? Infinity) ? 4 * 1024 ** 2 : 30 * 1024 ** 3 };
  });
  const request = { headers: { "x-omni-filename": "inert.bin" }, async *[Symbol.asyncIterator]() { yield* chunks; } };
  const response = { writeHead: vi.fn(), end: vi.fn() };
  const run = (gateway as unknown as { ingestExperience(request: IncomingMessage, response: ServerResponse, id: string): Promise<void> })
    .ingestExperience(request as unknown as IncomingMessage, response as unknown as ServerResponse, "synthetic-owner");
  return { run, root, received, response, reads: () => diskReads };
}
it("writes every byte before hashing/reporting or passing the upload to its real consumer boundary", async () => {
  const chunks = [Buffer.from("first short disk write"), Buffer.from("second complete input")];
  const result = await invoke(chunks, { shortWrites: true }); await result.run;
  expect(result.received).toEqual([Buffer.concat(chunks)]);
  expect(result.response.writeHead).toHaveBeenCalledWith(201, expect.anything());
  expect(await files.readdir(join(result.root, ".mobile-staging"))).toEqual([]);
});
it("readmits a large incoming chunk before it can exceed the prior unknown-length window", async () => {
  const result = await invoke([Buffer.alloc(1), Buffer.alloc(5 * 1024 ** 2)], { refuseAfter: 1 });
  await expect(result.run).rejects.toThrow("storage reserve");
  expect(result.reads()).toBe(2); expect(result.received).toEqual([]);
  expect(await files.readdir(join(result.root, ".mobile-staging"))).toEqual([]);
});
it("zero-progress disk writes cannot be called complete or ingested", async () => {
  const result = await invoke([Buffer.from("not written")], { zeroWrite: true });
  await expect(result.run).rejects.toThrow("no progress"); expect(result.received).toEqual([]);
  expect(await files.readdir(join(result.root, ".mobile-staging"))).toEqual([]);
});
